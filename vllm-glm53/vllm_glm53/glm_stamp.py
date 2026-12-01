"""GLM_STAMP=<dir> (diagnostic: unprofiled decode attribution; the torch profiler doubles a graph-replayed decode
step): in-graph timestamps (asm/stamp.py: one lane writes {id, s_memrealtime} to a ring, ~1.6-1.9 µs a
stamp) at fixed points of every decoder layer, launched on the current stream so they land in vLLM's FULL decode
graphs (the deepseek_v32 ROCm model runs eager: no Dynamo in the way). Stamp id = 32 * i + k, i = the layer's
layer_idx (the target's layers 0 .. 77, the MTP draft layer 78: its 3 passes a step are the step's tail), k:

  coarse (default)          0 layer entry, 1 after the input all-reduce + RMSNorm (the previous layer's MLP all-reduce),
                            11 after self_attn (o_proj included), 12 after the post-attention all-reduce + RMSNorm,
                            13 after the MLP / MoE
  GLM_STAMP_FINE=1 adds     2 after fused_qkv_a_proj, 3 after the indexer's wk + weights projection, 4 / 10 around
                            _fused_attention, 5 after _compute_ql_nope (q_b + W_UK), 6 / 7 around _run_indexer, 8 / 9
                            around _compute_uv_out (W_UV); inside our DCP decode path (glm_dcp): 14 after norm-rope,
                            5 after the q_b + W_UK of all heads (QREP), 6 after the indexer's q, 7 after our indexer,
                            15 after the query gather, 16 after the sparse MLA, 9 after W_UV (W_UV first), 17 after
                            the combine; inside its decode indexer: 18 after the logits, 19 after the local top-k,
                            20 after pack, 21 after the score all-gather (dcomm sg), 22 after the global top-k, 23
                            after convert

Points a path doesn't pass (our DCP / decode hooks replace some methods) are simply absent. Every rank keeps its own
ring (2^16 stamps: ~45-60 decode steps at 79 layers); a side thread copies it to <dir>/<tag>-rank<r>.pt (a side-stream
copy: the compute stream is never synced) for each new <dir>/req-<tag> file. A dump is the raw int32 ring;
asm/stamp.py's decode() turns it into (id, t in µs) in ticket order.
"""

import os
import types

DIR = os.environ.get("GLM_STAMP", "")
FINE = os.environ.get("GLM_STAMP_FINE", "0") == "1"
MASK = (1 << 16) - 1
ENTRY, AR_IN, QKV_A, IDX_WK, FUSED, QL_NOPE, IDX0, IDX1, UV0, UV1, FUSED_END, ATTN_END, AR_POST, MLP_END = range(14)
NORM_ROPE, QG, MLA_END, CB_END = range(14, 18)      # inside our DCP decode path (glm_dcp._fused_attention_dcp, FINE)
IX_LOG, IX_TOPK, IX_PACK, IX_SG, IX_SEL, IX_CONV = range(18, 24)   # inside its decode indexer (_decode_indexer_own, dmerge)
STRIDE = 32                                         # ids per layer
ON = bool(DIR) and FINE                             # glm_dcp's inline points: one bool test when off
_st = {"kern": None, "ring": None, "n": 0, "norm": {}}


def _log(msg):
    from vllm.logger import init_logger

    init_logger("vllm.glm").info("glm stamp: %s", msg)


def _ring():
    if _st["kern"] is None:
        import threading

        import torch

        from .asm import stamp
        from .asm.kmod import Kernel

        k = stamp.source("glm_stamp")
        _st["kern"] = Kernel(k["name"], k["src"], k["ka"])
        _st["ring"] = torch.zeros(16 + 4 * (MASK + 1), dtype=torch.int32, device="cuda")
        threading.Thread(target=_dumper, args=(torch.cuda.current_device(),), daemon=True).start()
        _log(f"on ({'fine' if FINE else 'coarse'}), dumps in {DIR}")
    return _st["kern"], _st["ring"]


def _dumper(dev):
    """<dir>/req-<tag> (made after this server started) -> <dir>/<tag>-rank<r>.pt, once per tag."""
    import time

    import torch
    import torch.distributed as dist

    t0, done = time.time(), set()
    side = torch.cuda.Stream(device=dev)
    while True:
        time.sleep(0.2)
        try:
            reqs = [f[4:] for f in os.listdir(DIR) if f.startswith("req-")]
        except OSError:
            continue
        for tag in reqs:
            if tag in done:
                continue
            done.add(tag)
            if os.path.getmtime(os.path.join(DIR, "req-" + tag)) < t0:
                continue
            r = dist.get_rank() if dist.is_initialized() else dev
            with torch.cuda.device(dev), torch.cuda.stream(side):
                host = _st["ring"].to("cpu", non_blocking=False)
            torch.save(host, os.path.join(DIR, f"{tag}-rank{r}.pt"))


def _point(i, k):
    kern, ring = _ring()
    kern(1, 64, ring=ring, id=STRIDE * i + k, mask=MASK)


def point(attn, k):
    """an inline point of our own attention code (glm_dcp), on the layer's attention module"""
    i = getattr(attn, "_glm_stamp_i", None)
    if i is not None:
        _point(i, k)


def _after(obj, name, i, k, k0=None):
    """obj.name (an instance attribute from now on): stamp k0 before (if given) and k after the call."""
    fn = getattr(obj, name, None)
    if fn is None or not callable(fn):
        return
    if hasattr(fn, "forward") and hasattr(fn, "_modules"):     # a child nn.Module: torch only takes modules there
        obj, name, fn = fn, "forward", fn.forward

    def wrapped(*args, **kwargs):
        if k0 is not None:
            _point(i, k0)
        out = fn(*args, **kwargs)
        _point(i, k)
        return out

    setattr(obj, name, wrapped)


def _wrap_layer(layer, i):
    attn, mlp = layer.self_attn, layer.mlp
    attn._glm_stamp_i = i
    _st["norm"][id(layer.input_layernorm)] = (i, AR_IN)
    _st["norm"][id(layer.post_attention_layernorm)] = (i, AR_POST)
    _after(attn, "forward", i, ATTN_END)
    _after(mlp, "forward", i, MLP_END)
    if FINE:
        _after(getattr(attn, "fused_qkv_a_proj", None), "forward", i, QKV_A)
        idx = getattr(attn, "indexer", None)
        if idx is not None:
            _after(idx, "wk_weights_proj", i, IDX_WK)
        _after(attn, "_fused_attention", i, FUSED_END, FUSED)
        _after(attn, "_compute_ql_nope", i, QL_NOPE)
        _after(attn, "_run_indexer", i, IDX1, IDX0)
        _after(attn, "_compute_uv_out", i, UV1, UV0)


def install():
    from vllm.models.deepseek_v32.amd import model as m

    if not DIR:
        return
    os.makedirs(DIR, exist_ok=True)
    lf = m.DeepseekV32DecoderLayer.forward
    if getattr(lf, "_glm_stamp", False):
        return

    def forward(self, positions, hidden_states, residual):
        if not hasattr(self, "_glm_stamp_i"):
            i = getattr(self, "layer_idx", None)       # the target's 0 .. 77, the MTP layer 78
            if i is None:                              # (else first-forward order, past any layer index)
                i = 1000 + _st["n"]
                _st["n"] += 1
            self._glm_stamp_i = i
            _wrap_layer(self, i)
        _point(self._glm_stamp_i, ENTRY)
        return lf(self, positions, hidden_states, residual)

    forward._glm_stamp = True
    m.DeepseekV32DecoderLayer.forward = forward
    ar = m.fused_allreduce_rms_norm

    def fused_allreduce_rms_norm(hidden_states, residual, norm):
        out = ar(hidden_states, residual, norm)
        p = _st["norm"].get(id(norm))
        if p is not None:
            _point(*p)
        return out

    m.fused_allreduce_rms_norm = fused_allreduce_rms_norm
    _log(f"installed ({'fine' if FINE else 'coarse'})")
