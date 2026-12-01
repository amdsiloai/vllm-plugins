"""GLM_DEC_MLA=1: the decode sparse MLA by our kernel (kernels/mla/dmla_asm.py): one launch in place of aiter's asm
`mla_a8w8_qh16_qseqlen1` + its reduce (vLLM's `rocm_aiter_ops.mla_decode_fwd` from the sparse backend's
`_forward_mla`), for small row counts (rows x splits <= the kernel's MAX_ACTIVE: GLM_DEC_MLA_MAX rows, default 16).
Conditions (else vLLM's): one query per row (max_seqlen_qo 1), fp8 q [R, 16, 576] and fp8 cache rows of 576, no
logit cap, causal. The q / kv scales are read by the kernel from vLLM's tensors (no host sync). Class-level, so the
FULL decode graphs capture it; the kernel is built at the first eligible call outside a capture (until then, and
for calls during a capture before that, vLLM's).
"""

import os
import sys

_MAX = int(os.environ.get("GLM_DEC_MLA_MAX", "16"))
_st = {"ours": 0, "vllm": 0, "ready": False, "warned": set()}
_mod = {}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def _dmla():
    if not _mod:
        from .kernels.mla import dmla_asm

        _mod["dmla"] = dmla_asm
    return _mod["dmla"]


def _count(ours, why=None):
    _st["ours" if ours else "vllm"] += 1
    if why and why not in _st["warned"]:
        _st["warned"].add(why)
        _log().info("glm dec_mla: vLLM's for %s", why)
    n = _st["ours"] + _st["vllm"]
    if n & (n - 1) == 0 and n >= 64:
        _log().info("glm dec_mla: calls ours %d, vLLM's %d", _st["ours"], _st["vllm"])


def install():
    import torch
    from vllm._aiter_ops import rocm_aiter_ops

    orig = rocm_aiter_ops.mla_decode_fwd
    if getattr(orig, "_glm", False):
        return
    dm = _dmla()

    def why_not(q, kv_buffer, o, max_seqlen_qo, kv_indptr, kv_indices, logit_cap, causal):
        R = q.shape[0]
        if R == 0 or R > _MAX or (R << dm.slog_for(R)) > dm.MAX_ACTIVE or dm.slog_for(R) < 2:
            return None if R == 0 else "rows"
        if max_seqlen_qo != 1 or logit_cap or not causal:
            return "args"
        if q.dtype != torch.float8_e4m3fn or tuple(q.shape[1:]) != (dm.H, dm.ROW) or q.stride(2) != 1 \
                or q.stride(1) != dm.ROW:
            return "q"
        if kv_buffer.dtype != torch.float8_e4m3fn or kv_buffer.shape[-1] != dm.ROW or kv_buffer.stride(-1) != 1:
            return "kv"
        if o.dtype != torch.bfloat16 or tuple(o.shape[1:]) != (dm.H, dm.D) or o.stride(2) != 1 or o.stride(1) != dm.D \
                or o.shape[0] < R:
            return "out"
        if kv_indptr is None or kv_indices is None or kv_indptr.dtype != torch.int32 or kv_indices.dtype != torch.int32:
            return "indices"
        return ""

    def mla_decode_fwd(q, kv_buffer, o, sm_scale, qo_indptr, max_seqlen_qo, kv_indptr=None, kv_indices=None,
                       kv_last_page_lens=None, logit_cap=0.0, q_scale=None, kv_scale=None, *args, **kwargs):
        why = why_not(q, kv_buffer, o, max_seqlen_qo, kv_indptr, kv_indices, logit_cap, kwargs.get("causal", True))
        if why == "" and not _st["ready"]:
            if torch.cuda.is_current_stream_capturing():
                why = "a capture before the kernel was built"
            else:
                dm.kernel()
                _st["ready"] = True
        if why == "":
            for x in (q_scale, kv_scale):
                if x is not None and (not torch.is_tensor(x) or x.dtype != torch.float32 or x.numel() != 1):
                    why = "scales"
        if why != "":
            if why is not None:
                _count(False, why)
            return orig(q, kv_buffer, o, sm_scale, qo_indptr, max_seqlen_qo, kv_indptr, kv_indices,
                        kv_last_page_lens, logit_cap, q_scale, kv_scale, *args, **kwargs)
        _count(True)
        dm.fwd(q, kv_buffer, kv_indptr, kv_indices, sm_scale, q_scale, kv_scale, o)

    mla_decode_fwd._glm = True
    rocm_aiter_ops.mla_decode_fwd = staticmethod(mla_decode_fwd)
