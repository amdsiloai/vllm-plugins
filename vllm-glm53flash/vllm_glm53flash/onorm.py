"""GLM53F_ONORM=1 (installed from the KDA_FUSE hook, so with GLM53F_KDA=1 GLM53F_KDA_FUSE=1): the KDA layer's output
norm (vLLM's FusedRMSNormGated with the sigmoid gate, head dim 128; Triton `rms_norm_gated`) by our HIP kernel
(kernels/onorm.py). In place on x as vLLM's; rel 1.4e-5 (fp32 math, a different sum order: ~6e-6 of the outputs differ
by one bf16 step). Calls the kernel doesn't take (residual / prenorm, other activations, shapes, dtypes, layouts) go to
vLLM's. GLM53F_ONORM_CHECK=n compares the first n eager calls with vLLM's result."""

import os

MOD = "vllm.third_party.flash_linear_attention.ops.kda"
stats = {"ours": 0, "vllm": 0}


def check_internals(log) -> bool:
    try:
        import importlib
        import inspect

        m = importlib.import_module(MOD)
        C = m.FusedRMSNormGated
        got = tuple(inspect.signature(C.forward_cuda).parameters)
        want = ("self", "x", "g", "residual", "prenorm", "residual_in_fp32")
        src = inspect.getsource(m)  # the Triton kernel object has no source of its own
        ok = (got == want and "b_y = b_y * tl.sigmoid(b_g)" in src and "1 / tl.sqrt(b_var + eps)" in src)
        if not ok:
            log.error("glm53flash: ONORM: FusedRMSNormGated.forward_cuda / the Triton kernel changed")
        from .kernels import onorm  # noqa: F401

        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: ONORM internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    import torch

    from .kernels import onorm

    m = importlib.import_module(MOD)
    C = m.FusedRMSNormGated
    if getattr(C.forward_cuda, "_glm53f", False):
        return
    orig = C.forward_cuda
    check = [int(os.environ.get("GLM53F_ONORM_CHECK", "0"))]

    def forward_cuda(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        if (residual is None and not prenorm and self.activation == "sigmoid" and getattr(self, "bias", None) is None
                and onorm.supported(x, g, self.weight)):
            if check[0] > 0 and not torch.cuda.is_current_stream_capturing():
                check[0] -= 1
                ref = orig(self, x.clone(), g, None, False, residual_in_fp32)
                y = onorm.onorm_sigmoid_(x, g, self.weight, self.eps)
                d = (y.float() - ref.float())
                log.info("glm53flash: ONORM check rows %d: rel %.2e, max %.2e", x.numel() // 128,
                         (d.norm() / ref.float().norm().clamp_min(1e-30)).item(), d.abs().max().item())
                return y
            stats["ours"] += 1
            return onorm.onorm_sigmoid_(x, g, self.weight, self.eps)
        stats["vllm"] += 1
        return orig(self, x, g, residual, prenorm, residual_in_fp32)

    forward_cuda._glm53f = True
    C.forward_cuda = forward_cuda
    log.info("glm53flash: KDA output norm (FusedRMSNormGated, sigmoid) by our HIP kernel (GLM53F_ONORM)")
