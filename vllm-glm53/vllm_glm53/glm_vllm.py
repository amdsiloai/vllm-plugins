"""vLLM general plugin: GLM-5.3 (`glm_moe_dsa`, served by vllm/models/deepseek_v32 on ROCm) prefill kernels.

With no feature enabled it loads, checks that the vLLM internals the hooks override still look as expected, logs
what it found and the model's layer structure once built, and changes nothing.

The layer stays thin so an in-tree move stays easy: kernels and runners go into their own modules next
to this file; this file only checks the internals and installs hooks.

Internals check: every entry of EXPECTED (a vLLM function / method and the parameter names our hooks rely on) is
compared with the running vLLM at register time. A mismatch is logged as an error; once a feature hooks something,
a mismatch in what that feature hooks refuses to install it (never run silently wrong on a changed vLLM).

Features (each refuses to install when the internals it relies on changed):
- GLM_PIPE=S (>= 1; 1 = unsplit control): the prefill sub-batch pipeline, glm_pipe.py (env there).
- GLM_SP_DP=1 (with GLM_PIPE_SP=1): data-parallel attention for prefill: the attention weights replicated after
  loading (glm_dp.py), the SP path runs each rank's rows through the whole attention block (glm_sp._layer_dp).
- GLM_DCP=1: decode context parallelism in the attention (glm_dcp.py), active where the impl runs DCP > 1.
- GLM_DEC_IDX=1: the decode indexer by our kernels (paged logits + top-2048, glm_dec.py).
- GLM_DEC_LIN=1: the decode FP8 linears by our kernels for <= 256 rows (GEMV <= 16, split-K 17-64, dpg 33-256;
  257-512: aiter on the producers' pre-quantized rows; glm_declin.py).
- GLM_DEC_BMM=1: the MLA absorption matmuls (W_UK / W_UV) of decode by our kernels, <= GLM_DEC_BMM_MAX rows (128)
  (glm_declin.py).
- GLM_DEC_MLA=1: the decode sparse MLA by our kernel, <= 16 rows (glm_decmla.py).
- GLM_DEC_MOE=1: the decode MoE (router, top-8, experts) by our kernels, <= GLM_DEC_MOE_MAX rows (32; production
  16), TP; 17-128 rows our routing + aiter's experts (GLM_DEC_MOE_AUX) (glm_decmoe.py).
- GLM_AR8=1: the decode all-reduce + residual + RMSNorm by our kernel at TP8, <= GLM_AR8_MAX rows (128) (glm_ar.py).
- GLM_MTP_ARGMAX=1 (optional, not in the stack): get_top_tokens on the ROCm MTP draft model, so `"use_local_argmax_reduction": true` in the
  speculative config takes greedy draft tokens by a vocab-parallel argmax instead of all-gathered logits (glm_mtp.py).
- GLM_STAMP=<dir> (GLM_STAMP_FINE=1): in-graph timestamps per decoder layer, unprofiled decode attribution
  (glm_stamp.py).
- GLM_PADQ=1: the sparse MLA's q head padding (8 -> 16, vLLM's repeat_interleave) as a Triton copy, glm_ops.py.
- GLM_GEMM_TUNED=1: aiter's FP8 blockscale GEMM configs for GLM-5.3's shapes (configs/a8w8_blockscale_<recipe>.csv:
  fp8tp8, mxfp4tp4, mxfp4tp8): one private table (aiter's shipped rows, duplicate keys dropped, + ours) in
  ~/.cache/glm_vllm, AITER_CONFIG_GEMM_A8W8_BLOCKSCALE pointed at it (unless set). Never "aiter's:ours": aiter then
  rewrites its own shipped csv in site-packages.

Called by vllm_glm53.register (the package's entry point).
Env: GLM_PLUGIN=0 disables everything.
"""

import inspect
import os

_LOG = None

# (module, attribute path, parameter names in order, without self, keyword-only ones as "*name"): the deepseek_v32
# ROCm path
EXPECTED = [
    ("vllm.models.deepseek_v32.amd.model", "DeepseekV32DecoderLayer.forward", ("positions", "hidden_states", "residual")),
    ("vllm.models.deepseek_v32.amd.model", "DeepseekV32Model.forward",
     ("input_ids", "positions", "intermediate_tensors", "inputs_embeds")),
    ("vllm.models.deepseek_v32.amd.model", "fused_allreduce_rms_norm", ("hidden_states", "residual", "norm")),
    ("vllm.models.deepseek_v32.amd.rocm", "DeepseekV32MLAAttention.forward", ("positions", "hidden_states")),
    ("vllm.models.deepseek_v32.amd.rocm", "DeepseekV32MLAAttention._fused_attention",
     ("positions", "q_c", "kv_c", "k_pe", "index_k", "index_weights", "output")),
    ("vllm.models.deepseek_v32.amd.rocm", "DeepseekV32MLAAttention._run_indexer",
     ("q_c", "index_q_fp8", "index_k", "index_weights_out")),
    ("vllm.models.deepseek_v32.amd.rocm", "DeepseekV32MLAAttention._compute_ql_nope", ("q_c",)),
    ("vllm.models.deepseek_v32.amd.rocm", "DeepseekV32MLAAttention._compute_uv_out", ("attn_out", "output", "num_actual")),
    ("vllm.model_executor.layers.layernorm", "RMSNorm.forward_native", ("x", "residual")),
    ("vllm.distributed.device_communicators.pynccl", "PyNcclCommunicator.all_reduce",
     ("in_tensor", "out_tensor", "op", "stream")),
    ("vllm.v1.attention.backends.mla.rocm_aiter_mla", "AiterMLAHelper.get_mla_padded_q",
     ("num_heads", "q", "target_heads")),
    ("vllm.distributed.parallel_state", "init_distributed_environment",
     ("world_size", "rank", "distributed_init_method", "local_rank", "backend", "timeout")),
    ("vllm.v1.attention.ops.rocm_aiter_mla_sparse", "rocm_fp8_paged_mqa_logits",
     ("q_fp8", "kv_cache_fp8", "weights", "context_lens", "block_tables", "schedule_metadata", "max_model_len",
      "*compress_ratio", "*cache_layout")),
    ("vllm.v1.attention.ops.rocm_aiter_mla_sparse", "_decode_logits_workspace", ("num_rows", "max_model_len")),
    ("vllm._aiter_ops", "rocm_aiter_ops.indexer_top_k_decode",
     ("logits", "next_n", "seq_lens", "topk_indices", "topk_tokens", "*stable", "*values")),
    ("vllm.model_executor.kernels.linear.scaled_mm.aiter", "AiterFp8BlockScaledMMKernel.apply_weights",
     ("layer", "x", "bias", "kwargs")),
    ("vllm.model_executor.models.deepseek_v2", "DeepseekV2MoE.forward", ("hidden_states", "already_sequence_parallel")),
    ("vllm._aiter_ops", "rocm_aiter_ops.mla_decode_fwd",
     ("q", "kv_buffer", "o", "sm_scale", "qo_indptr", "max_seqlen_qo", "kv_indptr", "kv_indices", "kv_last_page_lens",
      "logit_cap", "q_scale", "kv_scale", "work_meta_data", "work_indptr", "work_info_set", "reduce_indptr",
      "reduce_final_map", "reduce_partial_map", "causal")),
    ("vllm.v1.attention.backends.mla.sparse_utils", "triton_filter_and_convert_dcp_index",
     ("req_id", "block_table", "token_indices", "dcp_size", "dcp_rank", "cp_kv_cache_interleave_size", "BLOCK_SIZE",
      "BLOCK_STRIDE_ROWS", "NUM_TOPK_TOKENS", "BLOCK_N", "return_valid_counts", "compact_valid_to_front")),
    ("vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse", "_compact_dcp_indices", ("indices", "counts")),
    ("vllm.v1.attention.backends.mla.sparse_utils", "flat_kv_row_view", ("kv_cache", "block_size")),
    ("vllm.models.deepseek_v32.amd.mtp", "DeepseekV32MTP.forward", ("input_ids", "positions", "hidden_states",
                                                                      "intermediate_tensors", "inputs_embeds",
                                                                      "spec_step_idx")),
    ("vllm.models.deepseek_v32.amd.mtp", "DeepseekV32MultiTokenPredictor.compute_logits",
     ("hidden_states", "spec_step_idx")),
    ("vllm.model_executor.layers.logits_processor", "LogitsProcessor.get_top_tokens",
     ("lm_head", "hidden_states", "embedding_bias")),
]
# what each feature relies on (keys of EXPECTED as "module:path")
NEEDS = {
    "padq": ["vllm.v1.attention.backends.mla.rocm_aiter_mla:AiterMLAHelper.get_mla_padded_q"],
    "dec_bmm": ["vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._compute_ql_nope",
                "vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._compute_uv_out"],
    "dec_lin": ["vllm.model_executor.kernels.linear.scaled_mm.aiter:AiterFp8BlockScaledMMKernel.apply_weights"],
    "dec_mla": ["vllm._aiter_ops:rocm_aiter_ops.mla_decode_fwd"],
    "dec_moe": ["vllm.model_executor.models.deepseek_v2:DeepseekV2MoE.forward"],
    "dec_idx": ["vllm.v1.attention.ops.rocm_aiter_mla_sparse:rocm_fp8_paged_mqa_logits",
                "vllm.v1.attention.ops.rocm_aiter_mla_sparse:_decode_logits_workspace",
                "vllm._aiter_ops:rocm_aiter_ops.indexer_top_k_decode",
                "vllm.models.deepseek_v32.amd.mtp:DeepseekV32MTP.forward"],
    "dcp": ["vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._fused_attention",
            "vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._run_indexer",
            "vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._compute_ql_nope",
            "vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._compute_uv_out",
            "vllm.v1.attention.backends.mla.sparse_utils:triton_filter_and_convert_dcp_index",
            "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse:_compact_dcp_indices",
            "vllm.v1.attention.backends.mla.sparse_utils:flat_kv_row_view"],
    "mtp_argmax": ["vllm.models.deepseek_v32.amd.mtp:DeepseekV32MultiTokenPredictor.compute_logits",
                   "vllm.model_executor.layers.logits_processor:LogitsProcessor.get_top_tokens"],
    "ar8": ["vllm.models.deepseek_v32.amd.model:fused_allreduce_rms_norm"],
    "stamp": ["vllm.models.deepseek_v32.amd.model:DeepseekV32DecoderLayer.forward",
              "vllm.models.deepseek_v32.amd.model:fused_allreduce_rms_norm"],
    "pipe": ["vllm.models.deepseek_v32.amd.model:DeepseekV32Model.forward",
             "vllm.models.deepseek_v32.amd.rocm:DeepseekV32MLAAttention._fused_attention",
             "vllm.model_executor.layers.layernorm:RMSNorm.forward_native",
             "vllm.distributed.device_communicators.pynccl:PyNcclCommunicator.all_reduce",
             "vllm.distributed.parallel_state:init_distributed_environment"],
}


def _log():
    global _LOG
    if _LOG is None:
        from vllm.logger import init_logger

        _LOG = init_logger("vllm.glm")
    return _LOG


def _resolve(modname: str, path: str):
    import importlib

    obj = importlib.import_module(modname)
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def check_internals() -> dict[str, str]:
    """{"module:path": problem} for every EXPECTED entry that doesn't match the running vLLM (empty: all match)."""
    bad = {}
    for modname, path, params in EXPECTED:
        key = f"{modname}:{path}"
        try:
            fn = _resolve(modname, path)
            got = tuple(("*" if p.kind == p.KEYWORD_ONLY else "") + n            # *name: keyword-only
                        for n, p in inspect.signature(fn).parameters.items() if n != "self")
        except Exception as e:  # noqa: BLE001 (any failure is a mismatch to report)
            bad[key] = f"{type(e).__name__}: {e}"
            continue
        if got != params:
            bad[key] = f"parameters {got}, expected {params}"
    return bad


def _layer_report(model) -> str:
    """One line on what this vLLM built: full / shared indexer layers, dense / MoE FFNs, attention geometry."""
    from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer

    layers = [m for m in model.layers if isinstance(m, DeepseekV32DecoderLayer)]
    full = [m.layer_idx for m in layers if m.self_attn.indexer is not None]
    dense = [m.layer_idx for m in layers if type(m.mlp).__name__ != "DeepseekV2MoE"]
    a = layers[0].self_attn if layers else None
    moe = next((m.mlp for m in layers if type(m.mlp).__name__ == "DeepseekV2MoE"), None)
    cfg = getattr(getattr(moe, "experts", None), "moe_config", None)
    return (f"{len(layers)} decoder layers; full-indexer layers ({len(full)}): {full}; dense FFN: {dense}; "
            f"heads/rank {getattr(a, 'num_local_heads', '?')}, kv_cache_dtype {getattr(a, 'kv_cache_dtype', '?')}; "
            f"topk buffer {tuple(model.topk_indices_buffer.shape)}; "
            f"experts/rank {getattr(cfg, 'num_local_experts', '?')} (global {getattr(cfg, 'num_experts', '?')}), "
            f"fused shared-expert layers {len(getattr(model, 'fused_shared_expert_layers', ()) or ())}")


def _install_report() -> None:
    """Log the built model's structure (TP rank 0): wraps DeepseekV32Model.__init__, behaviour unchanged."""
    from vllm.models.deepseek_v32.amd import model as m

    orig = m.DeepseekV32Model.__init__
    if getattr(orig, "_glm", False):
        return

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() == 0:
            try:
                _log().info("glm: %s", _layer_report(self))
            except Exception as e:  # noqa: BLE001 (a report must never take the server down)
                _log().warning("glm: layer report failed: %s: %s", type(e).__name__, e)

    __init__._glm = True
    m.DeepseekV32Model.__init__ = __init__


def _install_gemm_configs() -> None:
    """GLM_GEMM_TUNED=1: the private merged blockscale GEMM table, written atomically (every process of the server
    registers the plugin; the content is the same for all)."""
    import tempfile

    import aiter
    import pandas as pd

    env = "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE"
    d = os.path.join(os.path.expanduser("~"), ".cache", "glm_vllm")
    out = os.path.join(d, "a8w8_blockscale_glm.csv")
    if os.environ.get(env) == out:        # built by the parent process (the API server registers first)
        return
    if os.environ.get(env):
        _log().info("glm: %s already set (%s): GLM_GEMM_TUNED leaves it", env, os.environ[env])
        return
    import glob

    # our rows per recipe (configs/a8w8_blockscale_<recipe>.csv: fp8tp8, mxfp4tp4, mxfp4tp8), one union: they agree
    # on every shared shape key
    ours = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs",
                                         "a8w8_blockscale_*.csv")))
    shipped = os.path.join(os.path.dirname(aiter.__file__), "configs", "a8w8_blockscale_tuned_gemm.csv")
    key = ["gfx", "cu_num", "M", "N", "K"]
    a = pd.read_csv(shipped, dtype=str, keep_default_na=False)
    o = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in ours], ignore_index=True)
    o = o[[c for c in a.columns if c in o.columns]]
    m = pd.concat([a.drop_duplicates(key, keep="first"), o], ignore_index=True).drop_duplicates(key, keep="last")
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".csv")
    with os.fdopen(fd, "w") as f:
        m.to_csv(f, index=False)
    os.replace(tmp, out)
    os.environ[env] = out
    _log().info("glm: %s = %s (%d rows, %d ours)", env, out, len(m), len(o))


def register():
    if os.environ.get("GLM_PLUGIN", "1") == "0":
        return
    pipe = int(os.environ.get("GLM_PIPE", "0") or 0) >= 1
    if pipe:
        from . import glm_pipe

        glm_pipe.static_queues()        # before this process (or its children) initializes HIP
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return
    bad = check_internals()
    for k, v in bad.items():
        _log().error("glm: vLLM internals changed: %s: %s", k, v)
    hooked = []
    features = [("report", _install_report)]
    if os.environ.get("GLM_GEMM_TUNED", "0") == "1":
        features.insert(0, ("gemm_configs", _install_gemm_configs))
    if pipe:
        from . import glm_pipe

        features.append(("pipe", glm_pipe.install))
    if os.environ.get("GLM_PADQ", "0") == "1":
        from . import glm_ops

        features.append(("padq", glm_ops.install_padq))
    if pipe and os.environ.get("GLM_SP_DP", "0") == "1":
        from . import glm_dp

        features.append(("dp_weights", glm_dp.install))
    if os.environ.get("GLM_DCP", "0") == "1":
        from . import glm_dcp

        features.append(("dcp", glm_dcp.install))
    if os.environ.get("GLM_DEC_IDX", "0") == "1":
        from . import glm_dec

        features.append(("dec_idx", glm_dec.install))
    if os.environ.get("GLM_DEC_LIN", "0") == "1":
        from . import glm_declin

        features.append(("dec_lin", glm_declin.install))
    if os.environ.get("GLM_DEC_BMM", "0") == "1":
        from . import glm_declin

        features.append(("dec_bmm", glm_declin.install_bmm))
    if os.environ.get("GLM_DEC_MLA", "0") == "1":
        from . import glm_decmla

        features.append(("dec_mla", glm_decmla.install))
    if os.environ.get("GLM_DEC_MOE", "0") == "1":
        from . import glm_decmoe

        features.append(("dec_moe", glm_decmoe.install))
    if os.environ.get("GLM_AR8", "0") == "1":
        from . import glm_ar

        features.append(("ar8", glm_ar.install))
    if os.environ.get("GLM_MTP_ARGMAX", "0") == "1":
        from . import glm_mtp

        features.append(("mtp_argmax", glm_mtp.install))
    if os.environ.get("GLM_STAMP"):
        from . import glm_stamp

        features.append(("stamp", glm_stamp.install))
    for name, fn in features:
        broken = [k for k in NEEDS.get(name, []) if k in bad]
        if broken:
            _log().error("glm: %s NOT installed: vLLM internals it relies on changed: %s", name, ", ".join(broken))
            continue
        try:
            fn()
            hooked.append(name)
        except Exception as e:  # noqa: BLE001 (the plugin must not take the server down)
            _log().warning("glm: %s not installed: %s: %s", name, type(e).__name__, e)
    _log().info("glm: plugin registered (pid %d): internals %s; hooks: %s; kernels: none", os.getpid(),
                "as expected" if not bad else f"{len(bad)} MISMATCHES", ", ".join(hooked) or "none")
