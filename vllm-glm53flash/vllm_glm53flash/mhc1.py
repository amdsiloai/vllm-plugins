"""GLM53F_MHC1=1: the mHC post + the next pre's GEMM / sum of squares in one HIP pass (kernels/mhc1.hip) at prefill
row counts.

aiter's `mhc_fused_post_pre` above 1024 rows runs `mhc_post` (x + 4-stream residual -> new residual), then
`mhc_pre`: `mhc_pre_gemm_sqrsum` re-reads the new residual (24-wide GEMM + row sum of squares), then the big-fuse
RMSNorm. This wraps aiter's module global `mhc_fused_post_pre` (vLLM's `rocm_aiter_ops.mhc_fused_post_pre` imports
it at call time): from GLM53F_MHC1_MIN rows (default 2048) our kernel writes the new residual and the GEMM / sqrsum
split-K partials in one read of x and the residual (the K slice's bf16 hi/lo weights resident in LDS), then aiter's
`mhc_pre_big_fuse_rmsnorm` (the module global, so GLM53F_XTM's tile-major norm still applies) finishes as before.
Weights are packed once per `fn` tensor outside CUDA-graph capture (a capture before the first eager call keeps
aiter's path; 2 MB per tensor). Not bitwise: new residual differs from aiter's post by one bf16 ulp at rounding ties
(~2e-5 of the elements, rel ~1e-5), mixes rel ~2e-6, layer input rel ~7e-5 against the GLM53F_MHC_BF16 path.
GLM53F_MHC1_MIN (default 2048), GLM53F_MHC1_<key> picks another compiled variant (keys of kernels/mhc1.py CFG).
"""

import os


def check_internals(log) -> bool:
    try:
        import inspect

        import aiter.ops.mhc as am
        from vllm._aiter_ops import rocm_aiter_ops

        if "from aiter.ops.mhc import mhc_fused_post_pre" not in inspect.getsource(rocm_aiter_ops.mhc_fused_post_pre):
            log.error("glm53flash: MHC1: vLLM no longer imports aiter's mhc_fused_post_pre at call time")
            return False
        import re

        src_m = inspect.getsource(am)  # the op is wrapped by torch_compile_guard (*args, **kwargs): read the source
        i = src_m.index("\ndef mhc_fused_post_pre(\n")
        params = re.findall(r"^    (\w+):", src_m[i:src_m.index("\n) ->", i)], re.M)
        if params[:14] != ["layer_input", "residual_in", "post_layer_mix", "comb_res_mix", "fn", "hc_scale",
                           "hc_base", "rms_eps", "hc_pre_eps", "hc_sinkhorn_eps", "hc_post_mult_value",
                           "sinkhorn_repeat", "norm_weight", "norm_eps"]:
            log.error("glm53flash: MHC1: aiter mhc_fused_post_pre signature changed: %s", params)
            return False
        i = src_m.index("\ndef mhc_pre(\n")
        src = src_m[i:src_m.index("\ndef ", i + 1)]
        if "        mhc_pre_big_fuse_rmsnorm(\n            post_mix,\n            comb_mix,\n            layer_input,\n" \
           "            out,\n            sqrsum,\n            hc_scale,\n            hc_base,\n            residual,\n" \
           "            norm_weight,\n            rms_eps,\n            hc_pre_eps,\n            hc_sinkhorn_eps,\n" \
           "            norm_eps,\n            hc_post_mult_value,\n            sinkhorn_repeat,\n        )" not in src:
            log.error("glm53flash: MHC1: aiter mhc_pre's RMSNorm call changed")
            return False
        from .kernels import mhc1 as k

        k._build()
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MHC1 internals: %s", e)
        return False


def install(log) -> None:
    import torch

    import aiter.ops.mhc as am

    from .kernels import mhc1 as k

    if getattr(am.mhc_fused_post_pre, "_glm53f", False):
        return
    orig = am.mhc_fused_post_pre
    min_rows = int(os.environ.get("GLM53F_MHC1_MIN", "2048"))
    cfg = dict(k.CFG)
    for key in cfg:  # GLM53F_MHC1_C / _NW / _D / _V / _T / _NTS / _G ...: another compiled variant (kernels/mhc1.hip)
        v = os.environ.get(f"GLM53F_MHC1_{key}")
        if v:
            cfg[key] = int(v)

    def mhc_fused_post_pre(layer_input, residual_in, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
                           rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6, hc_post_mult_value=1.0,
                           sinkhorn_repeat=20, norm_weight=None, norm_eps=1e-6, *args, **kw):
        m = layer_input.shape[0]
        # m < 65536: the kernel's 32-bit buffer offsets (m x 32 KB < 2 GB)
        if (min_rows <= m < 65536 and not args and not any(kw.values()) and norm_weight is not None
                and layer_input.dim() == 2 and layer_input.dtype == torch.bfloat16 and layer_input.stride(1) == 1
                and layer_input.stride(0) % 8 == 0 and tuple(residual_in.shape) == (m, k.HC, k.H)
                and residual_in.dtype == torch.bfloat16 and residual_in.is_contiguous()
                and fn.dtype == torch.float32 and tuple(fn.shape) == (k.N3, k.HC * k.H) and fn.is_contiguous()
                and post_layer_mix.dtype == torch.float32 and comb_res_mix.dtype == torch.float32
                and post_layer_mix.numel() == m * k.HC and comb_res_mix.numel() == m * k.HC * k.HC):
            w = k.packed(fn, cfg["C"], cfg.get("V", 1))
            if w is not None:
                post = post_layer_mix.reshape(m, k.HC).contiguous()
                comb = comb_res_mix.reshape(m, k.HC, k.HC).contiguous()
                nres, go, sq = k.post_gemm_sqrsum(layer_input, residual_in, post, comb, w, cfg)
                dev = layer_input.device
                post_mix = torch.empty(m, k.HC, 1, dtype=torch.float32, device=dev)
                comb_mix = torch.empty(m, k.HC, k.HC, dtype=torch.float32, device=dev)
                li = torch.empty(m, k.H, dtype=torch.bfloat16, device=dev)
                am.mhc_pre_big_fuse_rmsnorm(post_mix, comb_mix, li, go, sq, hc_scale, hc_base, nres, norm_weight,
                                            rms_eps, hc_pre_eps, hc_sinkhorn_eps, norm_eps, hc_post_mult_value,
                                            sinkhorn_repeat)
                return post_mix, comb_mix, li, nres
        return orig(layer_input, residual_in, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, rms_eps,
                    hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, norm_weight, norm_eps,
                    *args, **kw)

    mhc_fused_post_pre._glm53f = True
    am.mhc_fused_post_pre = mhc_fused_post_pre
    log.info("glm53flash: mHC post + pre GEMM / sqrsum in one pass from %d rows (GLM53F_MHC1, %s)", min_rows, cfg)
