"""GLM53F_MHC_BF16=1: the mHC pre GEMM (24 x 16384 fp32 `hc_*_fn` against the 4-stream residual) at the bf16 MFMA
rate with aiter's packed hi/lo weights.

aiter's `mhc_pre_gemm_sqrsum` multiplies the bf16 residual by the fp32 `fn` with fp32 MFMAs. aiter already has the
bf16 path (`w_preshuffle_bf16=1`: `fn` split into hi = bf16(fn), lo = bf16(fn - hi), `hi*x + lo*x` per product, fp32
accumulation) but vLLM never passes it. This wraps aiter's module globals `mhc_pre_gemm_sqrsum` (and, with
GLM53F_MHC_BF16_FUSED=1, the small-M fused `mhc_fused_post_pre_gemm_sqrsum`) to pass the packed `fn`, packed once per
weight tensor outside CUDA-graph capture (a capture before the first eager call keeps the fp32 path).
Not bitwise: post/comb mixes rel ~2e-7, layer input rel ~4e-5 (bf16 rounding flips) at the op.
"""

import os

_cache = {}     # fn.data_ptr() -> (fn, packed)


def check_internals(log) -> bool:
    try:
        import inspect

        import aiter.ops.mhc as am

        src = inspect.getsource(am)
        for s in ("def mhc_pre_gemm_sqrsum(\n    out: Tensor,\n    sqrsum: Tensor,\n    x: Tensor,\n    fn: Tensor,\n"
                  "    tile_k: int = 128,  # 64 or 128\n    w_preshuffle_bf16: int = 0,",
                  "    fn: Tensor,\n    tile_m: int = 16,  # 16, 32 or 64\n    tile_n: int = 32,  # 16 or 32\n"
                  "    tile_k: int = 32,  # 32 or 64\n    w_preshuffle_bf16: int = 0,",
                  "    mhc_pre_gemm_sqrsum(\n        out,\n        sqrsum,\n        residual,\n        fn,\n",
                  "    mhc_fused_post_pre_gemm_sqrsum(\n        gemm_out,\n"):
            if s not in src:
                log.error("glm53flash: MHC_BF16: aiter mhc.py no longer has %r", s.strip()[:40])
                return False
        am.mhc_shuffle_fn  # noqa: B018
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MHC_BF16 internals: %s", e)
        return False


def packed(fn):
    """The packed hi/lo `fn` for an fp32 (24, 16384) weight, or None (not packed yet and capturing)."""
    import torch

    e = _cache.get(fn.data_ptr())
    if e is not None and e[0] is fn:
        return e[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    import aiter.ops.mhc as am

    p = am.mhc_shuffle_fn(fn)
    _cache[fn.data_ptr()] = (fn, p)
    return p


def install(log) -> None:
    import torch

    import aiter.ops.mhc as am

    if getattr(am.mhc_pre_gemm_sqrsum, "_glm53f", False):
        return
    orig_sq, orig_f = am.mhc_pre_gemm_sqrsum, am.mhc_fused_post_pre_gemm_sqrsum
    min_rows = int(os.environ.get("GLM53F_MHC_BF16_MIN", "0"))

    def ok(fn, w, m):
        return (not w and fn.dtype == torch.float32 and fn.dim() == 2 and fn.is_contiguous() and m >= min_rows)

    def mhc_pre_gemm_sqrsum(out, sqrsum, x, fn, tile_k=128, w_preshuffle_bf16=0):
        if ok(fn, w_preshuffle_bf16, x.shape[0]):
            p = packed(fn)
            if p is not None:
                return orig_sq(out, sqrsum, x, p, tile_k, w_preshuffle_bf16=1)
        return orig_sq(out, sqrsum, x, fn, tile_k, w_preshuffle_bf16=w_preshuffle_bf16)

    def mhc_fused_post_pre_gemm_sqrsum(gemm_out_mul, gemm_out_sqrsum, next_residual, layer_input, residual_in,
                                       post_layer_mix, comb_res_mix, fn, tile_m=16, tile_n=32, tile_k=32,
                                       w_preshuffle_bf16=0, res_preshuffle=0):
        if ok(fn, w_preshuffle_bf16, layer_input.shape[0]):
            p = packed(fn)
            if p is not None:
                fn, w_preshuffle_bf16 = p, 1
        return orig_f(gemm_out_mul, gemm_out_sqrsum, next_residual, layer_input, residual_in, post_layer_mix,
                      comb_res_mix, fn, tile_m, tile_n, tile_k, w_preshuffle_bf16=w_preshuffle_bf16,
                      res_preshuffle=res_preshuffle)

    mhc_pre_gemm_sqrsum._glm53f = True
    am.mhc_pre_gemm_sqrsum = mhc_pre_gemm_sqrsum
    fused = os.environ.get("GLM53F_MHC_BF16_FUSED", "0") == "1"
    if fused:
        mhc_fused_post_pre_gemm_sqrsum._glm53f = True
        am.mhc_fused_post_pre_gemm_sqrsum = mhc_fused_post_pre_gemm_sqrsum
    log.info("glm53flash: mHC pre GEMM with packed bf16 hi/lo weights (from %d rows; small-M fused kernel too: %s)",
             min_rows, fused)
