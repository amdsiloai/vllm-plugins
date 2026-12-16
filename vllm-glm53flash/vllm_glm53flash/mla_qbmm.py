"""GLM53F_MLA_QBMM=1: the MLA query absorb bmm (q_nope [N 64, B, P 256] x W_UK_T [64, 256, L 512], written into the
token-major [B, 64, 512] query) by aiter's Triton batched bf16 GEMM with a tuned tiling instead of torch.bmm
(hipBLASLt) for GLM53F_MLA_QBMM_MIN..MAX rows (default 16000..16384; bitwise equal to torch.bmm at 16384).

This rewrites the default branch of vLLM's `MLAAttention._prepare_mqa_query` (no head padding, no fp8 query concat):
`torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))` -> `_glm53f_qbmm(...)` with the same operands, so
the query stays the token-major contiguous [B, N, L] tensor GLM53F_MLA_NOCOPY uses in place. Other calls (other rows,
other dtypes / strides) go to torch.bmm. GLM53F_MLA_QBMM_CHECK=n compares the first n eager calls with torch.bmm.
"""

import os

MOD = "vllm.model_executor.layers.attention.mla_attention"
OLD = "torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))"
NEW = "_glm53f_qbmm(mqa_q_nope, W_UK_T, mqa_ql_nope.transpose(0, 1))"
# the row window the Triton GEMM takes (torch.bmm outside it)
MIN = int(os.environ.get("GLM53F_MLA_QBMM_MIN", "16000"))
MAX = int(os.environ.get("GLM53F_MLA_QBMM_MAX", "16384"))
# (BLOCK_SIZE_M, N, K, num_warps, num_stages, matrix_instr_nonkdim, GROUP_SIZE_M): tuned for this shape
TILE = (128, 128, 64, 8, 2, 32, 4)
stats = {"ours": 0, "torch": 0}
_cfg = {}


def _config(K):
    if K not in _cfg:
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import _get_config

        bm, bn, bk, nw, ns, nk, gm = TILE
        c0, _ = _get_config(16384, 512, K, B=64)
        c = dict(c0, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, num_warps=nw, num_stages=ns,
                 matrix_instr_nonkdim=nk, waves_per_eu=0, NUM_KSPLIT=1, SPLITK_BLOCK_SIZE=K)
        if "GROUP_SIZE_M" in c0:
            c["GROUP_SIZE_M"] = gm
        _cfg[K] = c
    return _cfg[K]


def supported(a, w, out) -> bool:
    import torch

    return (a.dtype == w.dtype == out.dtype == torch.bfloat16 and a.dim() == w.dim() == out.dim() == 3
            and MIN <= a.shape[1] <= MAX and a.stride(2) == 1 and w.stride(2) == 1 and out.stride(2) == 1
            and a.shape[0] == w.shape[0] == out.shape[0] and a.shape[2] == w.shape[1]
            and out.shape[1] == a.shape[1] and out.shape[2] == w.shape[2])


def qbmm(a, w, out):
    """out[n] = a[n] @ w[n] for a (N, B, P), w (N, P, L), out (N, B, L) (views of token-major tensors)."""
    from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16

    batched_gemm_bf16(a, w.transpose(1, 2), dtype=out.dtype, YQ=out, config=dict(_config(a.shape[2])))
    return out


def _make(log):
    import torch

    check = [int(os.environ.get("GLM53F_MLA_QBMM_CHECK", "0"))]

    def _glm53f_qbmm(a, w, out):
        if not supported(a, w, out):
            stats["torch"] += 1
            return torch.bmm(a, w, out=out)
        stats["ours"] += 1
        if check[0] > 0 and not torch.cuda.is_current_stream_capturing():
            check[0] -= 1
            ref = torch.bmm(a, w)
            qbmm(a, w, out)
            d = out.float() - ref.float()
            log.info("glm53flash: MLA_QBMM check rows %d: rel %.2e, max %.2e", a.shape[1],
                     (d.norm() / ref.float().norm().clamp_min(1e-30)).item(), d.abs().max().item())
            return out
        return qbmm(a, w, out)

    return _glm53f_qbmm


def _patched_source(log):
    import importlib
    import inspect
    import textwrap

    m = importlib.import_module(MOD)
    src = textwrap.dedent(inspect.getsource(m.MLAAttention._prepare_mqa_query))
    # the default branch: the only bmm writing a transposed fresh (B, N, L) buffer
    if (src.count(OLD) != 1 or "mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))\n" not in src
            or not src.startswith("def _prepare_mqa_query(") or "super()" in src):
        log.error("glm53flash: MLA_QBMM: MLAAttention._prepare_mqa_query changed (%d matches)", src.count(OLD))
        return None
    return src.replace(OLD, NEW, 1)


def check_internals(log) -> bool:
    try:
        if _patched_source(log) is None:
            return False
        from aiter.ops.triton.gemm.batched import batched_gemm_bf16 as b  # noqa: F401

        _config(256)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MLA_QBMM internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    C = m.MLAAttention
    if getattr(C._prepare_mqa_query, "_glm53f", False):
        return
    src = _patched_source(log)
    g = m.__dict__
    g["_glm53f_qbmm"] = _make(log)
    loc = {}
    exec(compile(src, f"<glm53flash mla_qbmm: {MOD}._prepare_mqa_query>", "exec"), g, loc)
    fn = loc["_prepare_mqa_query"]
    fn._glm53f = True
    C._prepare_mqa_query = fn
    log.info("glm53flash: MLA query absorb bmm by aiter's Triton batched GEMM for %d..%d rows (GLM53F_MLA_QBMM)", MIN, MAX)
