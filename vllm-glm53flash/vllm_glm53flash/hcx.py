"""GLM53F_HCX=1: layer 0's mHC stream expansion (`hc_expand`: [M, 4096] -> [M, 4, 4096] contiguous) by our Triton copy
(kernels/actq.py hc_expand) instead of `expand().contiguous()`: bitwise the same.
"""

MOD = "vllm.models.glm5next.common.model"


def check_internals(log) -> bool:
    try:
        import importlib
        import inspect

        m = importlib.import_module(MOD)
        if "x = hc_expand(x, self.n)" not in inspect.getsource(m.Glm5NextDecoderLayer.forward):
            log.error("glm53flash: HCX: the decoder layer no longer calls hc_expand(x, self.n)")
            return False
        if "return x.unsqueeze(1).expand(-1, n, -1).contiguous()" not in inspect.getsource(m.hc_expand):
            log.error("glm53flash: HCX: hc_expand changed")
            return False
        from .kernels import actq  # noqa: F401

        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: HCX internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    import torch

    m = importlib.import_module(MOD)
    orig = m.hc_expand
    if getattr(orig, "_glm53f", False):
        return
    from .kernels import actq

    def hc_expand(x, n):
        if x.dim() == 2 and x.stride(1) == 1 and x.shape[1] % 2048 == 0 and x.dtype == torch.bfloat16:
            return actq.hc_expand(x, n)
        return orig(x, n)

    hc_expand._glm53f = True
    m.hc_expand = hc_expand
    log.info("glm53flash: hc_expand by our Triton copy (GLM53F_HCX)")
