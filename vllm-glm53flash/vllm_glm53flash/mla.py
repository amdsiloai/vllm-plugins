"""GLM53F_MLA=1: the MLA sparse prefill of GLM-5.3-Flash by aiter's OPUS kernel. vLLM routes sparse prefill to OPUS on
gfx950 only with an attention sink; this model has none, so it runs vLLM's Triton kernel
(`_sparse_attn_prefill_ragged_kernel`). aiter's `mla_sparse_prefill` with no sink is faster on the same inputs, with the
same error against fp32. "No sink" is passed as a sink of -1e30 per head (`_nosink`).

The hook wraps `rocm_sparse_attn_prefill` (where the MLA backend imports it too) and takes the calls OPUS serves
the same way vLLM's own OPUS path does (bf16 latent KV, D 512, no rope part, ragged indices, MIN_QUERIES or more
queries, output laid out like q); everything else goes to vLLM's function.

GLM53F_MLA_OWN=1: calls with 64 or 32 heads (head stride 512) and GLM53F_MLA_OWN_MIN (default 2048) or more queries go
to our own kernel (kernels/smla.py) instead of OPUS.
"""

import os

MIN_QUERIES = int(os.environ.get("GLM53F_MLA_MIN", "1024"))   # vLLM's gfx950 OPUS crossover
OPS = "vllm.v1.attention.ops.rocm_aiter_mla_sparse"
BACKEND = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
PARAMS = ("q", "kv", "indices", "topk_length", "scale", "head_dim", "nope_head_dim", "rope_head_dim", "attn_sink",
          "output", "ragged_indices", "ragged_indptr", "kv_cache_dtype")
OWN = os.environ.get("GLM53F_MLA_OWN", "0") == "1"
OWN_MIN = int(os.environ.get("GLM53F_MLA_OWN_MIN", "2048"))
# smla under data parallelism: "eager" (default): eager calls only, indices and indptr clamped into their tensors (dummy
# / capture batches carried out-of-range metadata: faults at DP8); "1": also under capture; "0": OPUS under DP
OWN_DP = os.environ.get("GLM53F_MLA_OWN_DP", "eager")
OWN_DP_MIN = int(os.environ.get("GLM53F_MLA_OWN_DP_MIN", "1024"))   # "eager": query rows a call needs (above captures)
OWN_HEADS = (64, 32)                    # heads per rank smla takes (16 heads: OPUS)
DUMP = os.environ.get("GLM53F_MLA_DUMP", "")       # debug: save an own call's inputs (unique kv rows), rank-tagged
DUMP_AT = int(os.environ.get("GLM53F_MLA_DUMP_AT", "1"))   # which own call (1 = the first, i.e. warmup)
DUMP_Q = int(os.environ.get("GLM53F_MLA_DUMP_Q", "256"))   # queries to keep (from the call's last query back)
stats = {"own": 0, "opus": 0, "vllm": 0}
OWN_LOG = [int(os.environ.get("GLM53F_MLA_OWN_LOG", "0"))]     # debug: log the first n own calls' shapes
# 1: clamp idx into the KV rows; dp (default): only under data parallelism, where calls on DP's dummy batches carry
# out-of-range indices (glm53f_smla faulted during CUDA-graph capture); 0: never; zero / ptr: debug
OWN_CLAMP = os.environ.get("GLM53F_MLA_OWN_CLAMP", "dp")


def ours(q, kv, attn_sink, output, rope_head_dim, ragged_indices, ragged_indptr, kv_cache_dtype) -> bool:
    import torch

    return (attn_sink is None and ragged_indices is not None and ragged_indptr is not None
            and kv_cache_dtype in ("auto", "bfloat16") and rope_head_dim == 0
            and q.dim() == 3 and q.shape[0] >= MIN_QUERIES and q.shape[-1] == 512 and q.dtype == torch.bfloat16
            and kv.dim() == 3 and kv.shape[1] == 1 and kv.shape[-1] == 512 and kv.dtype == q.dtype
            and output.shape == q.shape and output.dtype == q.dtype and output.stride() == q.stride()
            and q.stride(-1) == 1 and kv.stride(-1) == 1)


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        ops, be = importlib.import_module(OPS), importlib.import_module(BACKEND)
        got = tuple(inspect.signature(ops.rocm_sparse_attn_prefill).parameters)
        ok = got == PARAMS and be.rocm_sparse_attn_prefill is ops.rocm_sparse_attn_prefill
        if not ok:
            log.error("glm53flash: rocm_sparse_attn_prefill takes %s (expected %s) or the MLA backend no longer "
                      "imports it", got, PARAMS)
        from aiter.ops.mla_sparse_prefill import mla_sparse_prefill  # noqa: F401
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MLA hook internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    import torch
    from aiter.ops.mla_sparse_prefill import mla_sparse_prefill

    check = [int(os.environ.get("GLM53F_MLA_CHECK", "0"))]
    skip = [int(os.environ.get("GLM53F_MLA_CHECK_SKIP", "0"))]     # calls before the first checked one
    only_own = os.environ.get("GLM53F_MLA_CHECK_OWN", "0") == "1"    # check own-kernel calls only
    ops, be = importlib.import_module(OPS), importlib.import_module(BACKEND)
    orig = ops.rocm_sparse_attn_prefill
    if getattr(orig, "_glm53f", False):
        return

    def rocm_sparse_attn_prefill(q, kv, indices, topk_length, scale, head_dim, nope_head_dim, rope_head_dim,
                                 attn_sink, output, ragged_indices=None, ragged_indptr=None, kv_cache_dtype="auto"):
        if ours(q, kv, attn_sink, output, rope_head_dim, ragged_indices, ragged_indptr, kv_cache_dtype):
            k2 = kv.squeeze(1)
            idx = ragged_indices.to(torch.int32).contiguous()
            ptr = ragged_indptr.to(torch.int32).contiguous()
            own = (OWN and q.shape[1] in OWN_HEADS and q.stride(1) == 512 and q.shape[0] >= OWN_MIN
                   and ptr.numel() == q.shape[0] + 1)         # smla reads ptr[0..T]
            dp = own and _dp_size() > 1
            if dp and OWN_DP == "eager" and (q.shape[0] < OWN_DP_MIN or k2.shape[0] == 0):
                # graph capture's eager warm-up (<= the capture sizes) carries dummy metadata too: it faulted
                # intermittently at startup; real prefill calls are far larger
                own = False
            if dp and (OWN_DP == "0" or (OWN_DP == "eager" and torch.cuda.is_current_stream_capturing())):
                # under DP, smla faulted on dummy / capture batches with clamped indices alone (DP8, at startup and in
                # FULL capture; a faulted rank hangs the DP group): OPUS takes the captured ones
                own = False
            if own:
                from .kernels.smla import smla
                if OWN_LOG[0] > 0:                          # debug: host-side shape of own calls
                    OWN_LOG[0] -= 1
                    log.info("glm53flash MLA own call: T %d H %d nnz %d ptr %d kv %s / %s q %s capturing %s",
                             q.shape[0], q.shape[1], idx.numel(), ptr.numel(), tuple(k2.shape), tuple(k2.stride()),
                             tuple(q.stride()), torch.cuda.is_current_stream_capturing())
                    if not torch.cuda.is_current_stream_capturing():
                        e = int(ptr[-1].item())
                        log.info("glm53flash MLA own call: ptr[0] %d ptr[-1] %d; idx[:ptr[-1]] min %d max %d; storage "
                                 "%d B from offset %d", int(ptr[0].item()), e, int(idx[:e].min().item()) if e else -1,
                                 int(idx[:e].max().item()) if e else -1, k2.untyped_storage().nbytes(),
                                 k2.storage_offset() * k2.element_size())
                if OWN_CLAMP == "1" or (OWN_CLAMP == "dp" and _dp_size() > 1):    # rows clamped into the KV tensor
                    idx = idx.clamp(0, k2.shape[0] - 1)
                    if dp:                                  # and every query's range into idx
                        ptr = ptr.clamp(0, idx.numel())
                elif OWN_CLAMP == "zero":                   # debug: every key row 0
                    idx = torch.zeros_like(idx)
                elif OWN_CLAMP == "ptr":                    # debug: ptr rebuilt as 2048 keys per query
                    ptr = torch.arange(ptr.numel(), dtype=torch.int32, device=ptr.device) * 2048
                    idx = torch.zeros_like(idx)
                smla(q, k2, idx, ptr, float(scale), output)
                _count("own", log)
                if DUMP and stats["own"] == DUMP_AT and not torch.cuda.is_current_stream_capturing():
                    T0 = max(0, q.shape[0] - DUMP_Q)           # the last queries (the long prompt's end), unique rows
                    b, e = int(ptr[T0].item()), int(ptr[-1].item())
                    rows, inv = torch.unique(idx[b:e].long(), return_inverse=True)
                    from . import tpinfo

                    path = tpinfo.tagged(DUMP)              # <name>.dp<d>-tp<t>.<ext> with more than one GPU
                    tpinfo.save({"q": q[T0:].cpu(), "kv": k2[rows].cpu(), "idx": inv.to(torch.int32).cpu(),
                                 "ptr": (ptr[T0:] - b).cpu(), "scale": float(scale), "out": output[T0:].cpu(),
                                 "T": q.shape[0], "nnz": idx.numel(), "idx_min": int(idx.min().item()),
                                 "idx_max": int(idx.max().item()),
                                 "kv_shape": tuple(k2.shape), "kv_stride": tuple(k2.stride()),
                                 "q_stride": tuple(q.stride())}, path)
                    log.info("glm53flash MLA: own call %d dumped to %s", DUMP_AT, path)
            else:
                mla_sparse_prefill(q, k2, idx, ptr, k2[:1], idx[:0], torch.zeros_like(ptr), _nosink(q), float(scale),
                                   out=output)
                _count("opus", log)
            if only_own and not own:
                pass
            elif skip[0] > 0:
                skip[0] -= 1
            elif check[0] > 0 and not torch.cuda.is_current_stream_capturing():
                check[0] -= 1
                ref = torch.empty_like(output)
                orig(q, kv, indices, topk_length, scale, head_dim, nope_head_dim, rope_head_dim, attn_sink, ref,
                     ragged_indices, ragged_indptr, kv_cache_dtype)
                d = (output.float() - ref.float())
                log.info("glm53flash MLA check T %d H %d nnz %d kv %s: rel err vs vLLM %.3e, max abs %.3e, |ref| max "
                         "%.3e, nan %d / ref %d", q.shape[0], q.shape[1], idx.numel(), tuple(kv.shape),
                         (d.norm() / ref.float().norm().clamp_min(1e-30)).item(), d.abs().max().item(),
                         ref.float().abs().max().item(), int(torch.isnan(output).sum().item()),
                         int(torch.isnan(ref).sum().item()))
            return None
        _count("vllm", log)
        return orig(q, kv, indices, topk_length, scale, head_dim, nope_head_dim, rope_head_dim, attn_sink, output,
                    ragged_indices, ragged_indptr, kv_cache_dtype)

    rocm_sparse_attn_prefill._glm53f = True
    ops.rocm_sparse_attn_prefill = rocm_sparse_attn_prefill
    be.rocm_sparse_attn_prefill = rocm_sparse_attn_prefill
    log.info("glm53flash: MLA sparse prefill by aiter OPUS (no sink) from %d queries%s", MIN_QUERIES,
             f", own kernel from {OWN_MIN}" if OWN else "")


def _nosink(q):
    """attn_sink of -1e30 per head: no sink (exp(-1e30) = 0). aiter's OPUS tile for <= 32 heads (16mx1_16nx4, v0.35.0
    image) writes zeros with attn_sink=None; with this sink it matches fp32 like smla (rel 2.3e-3 at 16 / 32 /
    64 heads, 1 to 4096 queries, split-K auto / 1 / 4)"""
    k = (q.shape[1], q.device)
    if k not in _SINK:
        import torch

        _SINK[k] = torch.full((q.shape[1],), -1e30, dtype=torch.float32, device=q.device)
    return _SINK[k]


_SINK = {}


def _dp_size():
    if _DP[0] is None:
        from vllm.distributed import parallel_state as ps

        _DP[0] = ps.get_dp_group().world_size if ps._DP is not None else 1
    return _DP[0]


_DP = [None]


def _count(k, log):
    stats[k] += 1
    n = stats["own"] + stats["opus"] + stats["vllm"]
    if n & (n - 1) == 0 and n >= 16:
        log.info("glm53flash MLA prefill: calls own %d, OPUS %d, vLLM's %d", stats["own"], stats["opus"],
                 stats["vllm"])
