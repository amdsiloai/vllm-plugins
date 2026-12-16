"""GLM53F_GBFUSE=1 (installed from the KDA_FUSE hook, so with GLM53F_KDA=1 GLM53F_KDA_FUSE=1): the KDA layer's output
gate projection (g_b_proj, [T, 128] -> [T, 64 x 128] bf16) computed inside the output norm kernel (kernels/gbnorm.py)
instead of a hipBLASLt GEMM whose [T, 8192] result the norm reads back.

Rewrites GLM's `Glm5NextLinearAttention.forward` source at three exact places: when the fused path applies (bf16
unquantized g_b weight, no bias, the norm not inside `_forward` (FlashInfer), sigmoid norm, aligned g_a) it skips
`g_b_proj`, passes `g2=None` to `_forward` (read there only on the FlashInfer paths) and replaces `self.o_norm(x, g2)`
by the fused kernel on g_a. Otherwise GLM's code runs unchanged. The gate is rounded to bf16 as the GEMM's output
(rel ~1e-5 vs GEMM + ONORM). GLM53F_GBFUSE_CHECK=n compares the first n eager calls with GLM's path.
GLM53F_GBFUSE_FB=1 also runs the raw-gate projection (`g1 = self.f_b_proj(f_a)[0]`, same shape) by the kernel's
projection-only entry (kernels/gbnorm.py `gemm`; vLLM's GEMM below GLM53F_GBFUSE_FB_MIN rows, default 64).
"""

import os

MOD = "vllm.models.glm5next.common.kda"
stats = {"ours": 0, "glm": 0}

_EDITS = [
    ("g_proj_states = self.g_b_proj(g_a)[0]",
     "_g53gb = _glm53f_gb_ok(self, g_a)\n{ind}g_proj_states = None if _g53gb else self.g_b_proj(g_a)[0]"),
    ("g2 = g_proj_states.reshape(-1, self.local_num_heads, self.head_dim)",
     "g2 = None if _g53gb else g_proj_states.reshape(-1, self.local_num_heads, self.head_dim)"),
    ("core_attn_out = self.o_norm(core_attn_out, g2)",
     "core_attn_out = (_glm53f_gb_norm(self, core_attn_out, g_a) if _g53gb\n"
     "{ind}                 else self.o_norm(core_attn_out, g2))"),
]


if os.environ.get("GLM53F_GBFUSE_FB", "0") == "1":
    _EDITS.append(("g1 = self.f_b_proj(f_a)[0]", "g1 = _glm53f_fbg(self, f_a)"))


def _fbg(layer, f_a):
    from .kernels import gbnorm

    fb = layer.f_b_proj
    ok = getattr(layer, "_glm53f_fb_static", None)
    if ok is None:
        import torch

        w = getattr(fb, "weight", None)
        ok = layer._glm53f_fb_static = (
            w is not None and w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] == 128
            and w.shape[0] == layer.local_num_heads * 128 and w.is_contiguous() and getattr(fb, "bias", None) is None
            and type(getattr(fb, "quant_method", None)).__name__ == "UnquantizedLinearMethod")
    if ok and gbnorm.gemm_supported(f_a, fb.weight):
        stats["fb"] = stats.get("fb", 0) + 1
        return gbnorm.gemm(f_a, fb.weight)
    return fb(f_a)[0]


def _static_ok(layer):
    ok = getattr(layer, "_glm53f_gb_static", None)
    if ok is None:
        import torch

        gb, on = layer.g_b_proj, layer.o_norm
        w = getattr(gb, "weight", None)
        qm = type(getattr(gb, "quant_method", None)).__name__
        ok = (w is not None and w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] == 128
              and w.shape[0] == layer.local_num_heads * 128 and w.is_contiguous() and getattr(gb, "bias", None) is None
              and qm == "UnquantizedLinearMethod" and layer.head_dim == 128
              and getattr(on, "activation", None) == "sigmoid" and getattr(on, "bias", None) is None
              and getattr(on, "weight", None) is not None and on.weight.numel() == 128
              and layer.kda_decode_backend != "flashinfer" and not layer._norm_in_forward)
        layer._glm53f_gb_static = ok
    return ok


def _gb_ok(layer, g_a):
    from .kernels import gbnorm

    ok = _static_ok(layer) and g_a.dim() == 2 and g_a.shape[0] > 0 and g_a.dtype == layer.g_b_proj.weight.dtype
    if ok:
        ok = (g_a.stride(1) == 1 and g_a.data_ptr() % 16 == 0 and (g_a.stride(0) * 2) % 16 == 0)
    if not ok:
        _count("glm")
    return ok


def _count(k):
    stats[k] += 1
    n = stats["ours"] + stats["glm"]
    if n & (n - 1) == 0 and n >= 16:
        from vllm.logger import init_logger

        init_logger("vllm.glm53flash").info("glm53flash GBFUSE calls: ours %d, GLM's %d (f_b by ours %d)",
                                            stats["ours"], stats["glm"], stats.get("fb", 0))


_check = [int(os.environ.get("GLM53F_GBFUSE_CHECK", "0"))]


def _gb_norm(layer, x, g_a):
    import torch

    from .kernels import gbnorm

    W, nw = layer.g_b_proj.weight, layer.o_norm.weight
    if not gbnorm.supported(x, g_a, W, nw):           # shapes checked per call; GLM's path otherwise
        _count("glm")
        g2 = layer.g_b_proj(g_a)[0].reshape(-1, layer.local_num_heads, layer.head_dim)
        return layer.o_norm(x, g2)
    if _check[0] > 0 and not torch.cuda.is_current_stream_capturing():
        _check[0] -= 1
        g2 = layer.g_b_proj(g_a)[0].reshape(-1, layer.local_num_heads, layer.head_dim)
        ref = layer.o_norm(x.clone(), g2)
        y = gbnorm.gbnorm_sigmoid_(x, g_a, W, nw, layer.o_norm.eps)
        d = y.float() - ref.float()
        from vllm.logger import init_logger

        init_logger("vllm.glm53flash").info(
            "glm53flash: GBFUSE check rows %d: rel %.2e, max %.2e, %d differ", g_a.shape[0],
            (d.norm() / ref.float().norm().clamp_min(1e-30)).item(), d.abs().max().item(), (y != ref).sum().item())
        return y
    _count("ours")
    return gbnorm.gbnorm_sigmoid_(x, g_a, W, nw, layer.o_norm.eps)


def _patched_source(log):
    import importlib
    import inspect
    import textwrap

    m = importlib.import_module(MOD)
    f = m.Glm5NextLinearAttention.forward
    src = getattr(f, "_glm53f_src", None) or textwrap.dedent(inspect.getsource(f))
    for old, new in _EDITS:
        if src.count(old) != 1:
            log.error("glm53flash: GBFUSE: %d matches for %r in GLM's forward", src.count(old), old[:60])
            return None
        if "{ind}" in new:
            i = src.index(old)
            line0 = src.rfind("\n", 0, i) + 1
            new = new.format(ind=src[line0:i])
        src = src.replace(old, new, 1)
    if src.count("g2") != 4 or "if not self._norm_in_forward:" not in src:   # g2: only the uses we know
        log.error("glm53flash: GBFUSE: GLM's forward uses g2 differently (%d uses)", src.count("g2"))
        return None
    return src


def check_internals(log) -> bool:
    try:
        ok = _patched_source(log) is not None
        if ok:
            import importlib
            import inspect

            m = importlib.import_module(MOD)
            f2 = m.Glm5NextLinearAttention._forward
            fsrc = getattr(f2, "_glm53f_src", None) or inspect.getsource(f2)   # kda_fuse rewrote it first
            # _forward reads g2 only on the FlashInfer paths (decode rows, norm in forward)
            ok = fsrc.count("g2") == 3 and "self._norm_in_forward" in fsrc
            if not ok:
                log.error("glm53flash: GBFUSE: GLM's _forward uses g2 beyond the FlashInfer paths")
            from .kernels import gbnorm  # noqa: F401
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: GBFUSE internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    if getattr(A.forward, "_glm53f_gb", False):
        return
    src = _patched_source(log)
    g = m.__dict__
    g["_glm53f_gb_ok"], g["_glm53f_gb_norm"], g["_glm53f_fbg"] = _gb_ok, _gb_norm, _fbg
    loc = {}
    exec(compile(src, f"<glm53flash gbfuse: {MOD}.forward>", "exec"), g, loc)
    fn = loc["forward"]
    fn._glm53f_src = src
    fn._glm53f_gb = True
    A.forward = fn
    log.info("glm53flash: KDA output gate projection fused into the output norm (GLM53F_GBFUSE%s)",
             ", f_b by its projection kernel (GLM53F_GBFUSE_FB)" if "_glm53f_fbg" in src else "")
