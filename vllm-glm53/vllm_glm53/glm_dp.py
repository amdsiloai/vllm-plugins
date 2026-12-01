"""Data-parallel attention for prefill: every rank runs the whole attention block (all heads, the indexer) for its
own rows, so nothing in attention is replicated and seam A needs no reduce-scatter.

The attention weights are tensor-parallel in vLLM (q_b_proj and the absorbed W_UK / W_UV by heads, o_proj by its
input); `replicate(model)` gathers each rank's shards once after vLLM's weight post-processing (before the KV cache is
sized, so the memory is accounted for) into full copies used only by the prefill path:

    attn._glm_dp = SimpleNamespace(q_b=<q_b_proj with all heads>, o=<o_proj with the full input>,
                                   W_UK_T=[heads, P, L], W_UV=[heads, L, V], heads=H)

q_b / o are shallow copies of vLLM's linear modules with the gathered weight / weight_scale, so the same quantized
GEMM path (Fp8 block: fp8_linear.apply_weights(layer, x)) runs them. GLM_DP_CHECK=1 compares them with the TP path
on the first step (logged).
"""

import copy
import os
from types import SimpleNamespace

_DP = os.environ.get("GLM_SP_DP", "0") == "1"
_BMH = os.environ.get("GLM_DCP_BMH", "1") == "1" and os.environ.get("GLM_DCP", "0") == "1"


def _dcp_on():
    try:
        from vllm.distributed import get_dcp_group

        return get_dcp_group().world_size > 1
    except Exception:  # noqa: BLE001 (no DCP group: not a DCP server)
        return False


def _gather(t, dim, group):
    """the TP shards of t concatenated along dim in rank order"""
    import torch

    parts = [torch.empty_like(t) for _ in range(group.world_size)]
    torch.distributed.all_gather(parts, t.contiguous(), group=group.device_group)
    return torch.cat(parts, dim=dim)


def _full_linear(mod, dim, group):
    """a shallow-copied quantized linear module whose weight (and block scales) cover the whole dim"""
    import torch

    f = copy.copy(mod)
    f._parameters = dict(mod._parameters)
    for name in ("weight", "weight_scale", "weight_scale_inv"):
        p = mod._parameters.get(name)
        if p is None:
            continue
        f._parameters[name] = torch.nn.Parameter(_gather(p.data, dim, group), requires_grad=False)
    for attr, idx in (("output_size_per_partition", 0), ("input_size_per_partition", 1)):
        if hasattr(mod, attr) and (dim == idx):
            setattr(f, attr, getattr(mod, attr) * group.world_size)
    return f


def replicate(model):
    """the full attention weights of every decoder layer (logged once: the extra bytes per GPU)"""
    import torch
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer

    tp = get_tp_group()
    extra = 0
    bmh = _BMH and _dcp_on()
    heads = None
    for layer in model.modules():
        if not isinstance(layer, DeepseekV32DecoderLayer):
            continue
        a = layer.self_attn
        d = SimpleNamespace(heads=a.num_local_heads * tp.world_size)
        d.q_b = _full_linear(a.q_b_proj, 0, tp)        # ColumnParallel: out = heads x (nope + rope)
        d.o = _full_linear(a.o_proj, 1, tp)            # RowParallel: in = heads x v
        d.W_UK_T = _gather(a.W_UK_T, 0, tp)            # [heads, P, L]
        d.W_UV = _gather(a.W_UV, 0, tp)                # [heads, L, V]
        ts = [d.q_b.weight, d.o.weight, d.W_UK_T, d.W_UV]
        heads = d.heads
        if bmh:
            # DCP's 64-head decode matmuls (kernels/linear/dbmh.py): W_UK_T stored P-contiguous (vLLM's own layout,
            # the same logical tensor) and kv_b_proj's FP8 rows + block scales over all heads (W_UV from FP8)
            d.W_UK_T = d.W_UK_T.permute(2, 0, 1).contiguous().permute(1, 2, 0)
            kv = a.kv_b_proj
            ws = getattr(kv, "weight_scale", None)
            ws = getattr(kv, "weight_scale_inv", None) if ws is None else ws
            w = getattr(kv, "weight", None)
            if (w is not None and ws is not None and w.dtype == torch.float8_e4m3fn and ws.dtype == torch.float32
                    and tuple(w.shape) == (a.num_local_heads * 448, 512) and (a.num_local_heads * 448) % 128 == 0
                    and ws.dim() == 2 and ws.shape[1] == 4):
                d.kv_b_w = _gather(w.data, 0, tp)
                d.kv_b_s = _gather(ws.data, 0, tp)
                ts += [d.kv_b_w, d.kv_b_s]
        a._glm_dp = d
        for t in ts:
            extra += t.numel() * t.element_size()
    torch.cuda.synchronize()
    if bmh and heads:                                   # built before any graph capture
        from .kernels.linear import dbmh

        dbmh.kernel("uk", N=heads)
        dbmh.kernel("uv", N=heads)
        if os.environ.get("GLM_DCP_UKQ", "1") == "1":            # fused_q folded into dbmh_uk (none built in a capture)
            from .kernels.dcp import fqp

            dbmh.kernel("uk", N=heads, q8=True)
            from .kernels.linear import dbg

            if dbg.supported(512, heads):
                dbg.prepare(heads)                               # (its 257-512-row variants)
            fqp.kernel_fqi()
    return extra


def install():
    """replicate after vLLM's post-load weight processing (the loader's call, looked up at call time)"""
    from vllm.model_executor.model_loader import base_loader

    orig = base_loader.process_weights_after_loading
    if getattr(orig, "_glm_dp", False):
        return

    def process_weights_after_loading(model, model_config, target_device):
        orig(model, model_config, target_device)
        from vllm.models.deepseek_v32.amd.model import DeepseekV32Model

        kinds = (DeepseekV32Model,)
        try:                                   # the MTP draft model's layer too (GLM_SP_MTP)
            from vllm.models.deepseek_v32.amd.mtp import DeepseekV32MultiTokenPredictor

            kinds += (DeepseekV32MultiTokenPredictor,)
        except ImportError:
            pass
        inner = next((m for m in model.modules() if isinstance(m, kinds)), None)
        if inner is not None:
            n = replicate(inner)
            from vllm.logger import init_logger

            init_logger("vllm.glm").info("glm dp: full attention weights replicated, +%.2f GiB per GPU", n / 2**30)

    process_weights_after_loading._glm_dp = True
    base_loader.process_weights_after_loading = process_weights_after_loading
