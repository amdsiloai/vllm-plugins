"""Host-overhead cuts for our forward: the per-step host floor (~260 ms) bounds every step below ~12k rows. Each
piece is attached to specific objects (kernels, modules) our path calls, not installed globally.

fast_triton(jit_fn): the kernel's launches skip Triton's binder / knob reads / per-tensor Python specialization
callbacks: the compiled kernel is cached under the same specialization Triton computes (per argument: dtype; for
tensors 16-byte alignment and, with AMD buffer ops, storage <= 2 GB; for ints == 1, % 16 == 0 and the i32 / i64
range; constexpr values; launch options) and launched through its own launcher. A miss (new key, callable grid,
an argument type not handled here) falls back to Triton's run, which compiles and caches as usual.
"""

import inspect
import os

_MAX_I32 = 2 ** 31 - 1


def fast_triton(fn):
    """Attach the cached launcher to the JITFunction fn (idempotent); returns fn."""
    import torch
    from triton import knobs
    from triton.runtime.jit import JITFunction

    outer = fn
    while not isinstance(fn, JITFunction):      # Heuristics / Autotuner wrappers call their .fn's run
        fn = fn.fn
    if getattr(fn, "_glm_fast", False):
        return outer
    orig = fn.run
    names = [p.name for p in fn.params]
    nameset = set(names)
    const = [p.is_constexpr for p in fn.params]
    defaults = {p.name: p.default for p in fn.params if p.default is not inspect.Parameter.empty}
    buffer_ops = bool(knobs.amd.use_buffer_ops)
    cache = {}
    Tensor = torch.Tensor
    raw_stream = torch._C._cuda_getCurrentRawStream

    rt = knobs.runtime
    # launch hooks (profilers): Triton 3.8 holds them in HookChains, empty unless one is registered
    hooked = lambda h: h is not None and getattr(h, "calls", True)

    def run(*args, grid, warmup, **kwargs):
        if (warmup or callable(grid) or len(args) > len(names) or hooked(rt.launch_enter_hook)
                or hooked(rt.launch_exit_hook)):
            return orig(*args, grid=grid, warmup=warmup, **kwargs)
        vals = list(args)
        for n in names[len(args):]:
            if n in kwargs:
                vals.append(kwargs[n])
            elif n in defaults:
                vals.append(defaults[n])
            else:
                return orig(*args, grid=grid, warmup=warmup, **kwargs)
        key = [tuple(sorted((k, v) for k, v in kwargs.items() if k not in nameset))]
        dev = None
        for v, c in zip(vals, const):
            if c:
                key.append(v)
            elif isinstance(v, Tensor):
                if dev is None:
                    dev = v.device.index
                key.append((v.dtype, v.data_ptr() & 15 == 0,
                            buffer_ops and v.untyped_storage().nbytes() <= _MAX_I32))
            elif isinstance(v, bool):
                key.append(("u1", v))
            elif isinstance(v, int):
                key.append(("i", v == 1, v % 16 == 0, -_MAX_I32 - 1 <= v <= _MAX_I32))
            elif isinstance(v, float):
                key.append("f")
            elif v is None:
                key.append(None)
            else:
                return orig(*args, grid=grid, warmup=warmup, **kwargs)
        key = tuple(key)
        try:
            k = cache.get(key)
        except TypeError:                        # an unhashable constexpr
            return orig(*args, grid=grid, warmup=warmup, **kwargs)
        if k is None:
            k = orig(*args, grid=grid, warmup=warmup, **kwargs)
            if k is not None:
                cache[key] = k
            return k
        n = len(grid)
        k.run(grid[0], grid[1] if n > 1 else 1, grid[2] if n > 2 else 1,
              raw_stream(dev if dev is not None else torch.cuda.current_device()), k.function, k.packed_metadata,
              None, None, None, *vals)
        return k

    fn.run = run
    fn._glm_fast = True
    fn._glm_cache = cache
    return outer


def fast_module(mod):
    """fast_triton on every Triton kernel in a module's globals; returns how many."""
    from triton.runtime.jit import JITFunction, KernelInterface

    n = 0
    for v in list(vars(mod).values()):
        if isinstance(v, (JITFunction, KernelInterface)) and hasattr(v, "run"):
            try:
                fast_triton(v)
                n += 1
            except AttributeError:
                pass
    return n


# ---- FP8 block linears (vLLM quark w8a8 fp8 per-block -> aiter): input quant + one cached GEMM plan per (layer, M)

_CHECK = [int(os.environ.get("GLM_FAST_CHECK", "0") or 0)]   # calls compared bit for bit with vLLM's path (logged)
_check_log = []
_diag = []
_lin_plans = {}


def _log(msg):
    from vllm.logger import init_logger

    init_logger("vllm.glm").info("glm fast: %s", msg)


def _gemm_plan(m, n, k, dev):
    """(kind, call(xq, wq, xs, ws) -> y) for aiter's gemm_a8w8_blockscale at (m, n, k): its own dispatch decision
    (tuned table row, else Triton from 384 rows / CK below), with the per-call checks and lookups done once."""
    import torch
    from aiter.ops import gemm_op_a8w8 as g
    from aiter.jit.utils.chip_info import get_gfx

    bf16 = torch.bfloat16
    cfg = g.get_CKGEMM_config(m, n, k, g.AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE)
    if cfg is not None:
        lib = cfg["libtype"]
    elif not g._hip_blockscale_supported():
        lib = "triton"
    else:
        lib = "triton" if m >= g._BLOCKSCALE_TRITON_FALLBACK_MIN_M.get(get_gfx(), 1 << 62) else "ck0"
    if lib == "triton":
        from aiter.ops.triton.gemm.basic import gemm_a8w8_blockscale as tg
        import triton

        backend = "gluon" if tg.get_arch() in tg._GLUON_DEFAULT_ARCHS else "triton"
        c, _ = tg._get_config(m, n, k, backend=backend)
        c = dict(c)
        tg.compute_splitk_params(c, k)
        if backend != "triton" or c["NUM_KSPLIT"] != 1:
            return "triton-wrapper", lambda xq, wq, xs, ws: tg.gemm_a8w8_blockscale(xq, wq, xs, ws, dtype=bf16)
        kern = fast_triton(tg.triton_gemm_a8w8_blockscale_kernel)
        grid = (triton.cdiv(m, c["BLOCK_SIZE_M"]) * triton.cdiv(n, c["BLOCK_SIZE_N"]),)

        def tcall(xq, wq, xs, ws, c=c, grid=grid):
            y = torch.empty((m, n), dtype=bf16, device=xq.device)
            w, wst = wq.T, ws.T
            if "GROUP_K" not in c:
                c["GROUP_K"] = triton.next_power_of_2(triton.cdiv(k, wst.shape[0]))
                c["GROUP_N"] = triton.next_power_of_2(triton.cdiv(n, wst.shape[1]))
                assert c["GROUP_K"] == c["BLOCK_SIZE_K"]
            kern[grid](xq, w, y, xs, wst, m, n, k, xq.stride(0), xq.stride(1), w.stride(0), w.stride(1), 0,
                       y.stride(0), y.stride(1), xs.stride(0), xs.stride(1), wst.stride(0), wst.stride(1), **c)
            return y
        return "triton", tcall
    if lib == "flydsl":
        from aiter.ops.flydsl import gemm_a8w8_blockscale as fb
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        name = str(cfg.get("kernelName", ""))
        ki = fb.kernels_by_name.get(name)
        if ki is None or ki.preshuffle_b:
            return "orig", None
        launch = fb._compile_gemm(n, k, name, dev, bf16)
        kb = k // 128
        i8 = torch.int8

        def fcall(xq, wq, xs, ws):
            y = torch.empty((m, n), dtype=bf16, device=xq.device)
            sa = xs.view(m, kb).transpose(0, 1).contiguous().view(-1)
            # aiter copies a strided weight (e.g. qkv_a's rows padded to 6400) to contiguous on every call: so do we
            _run_compiled(launch, xq.view(i8), wq.contiguous().view(i8), y, sa, ws.contiguous().view(-1), m,
                          fx.Stream(torch.cuda.current_stream()))
            return y
        return "flydsl", fcall
    if lib in ("ck", "cktile", "ck0"):
        op = g.gemm_a8w8_blockscale_cktile if lib == "cktile" else g.gemm_a8w8_blockscale_ck
        split = int(cfg.get("splitK", 0)) if cfg is not None else 0
        name = str(cfg.get("kernelName", "")) if cfg is not None else ""

        def ccall(xq, wq, xs, ws):
            y = torch.empty((m, n), dtype=bf16, device=xq.device)
            if lib == "ck0":
                return op(xq, wq, xs, ws, y)
            return op(xq, wq, xs, ws, y, splitK=split, kernelName=name)
        return lib, ccall
    return "orig", None


def fast_fp8_linear(layer):
    """Replace layer.quant_method.apply (vLLM's quark -> BlockScaledMM -> aiter chain) with the input quant and a
    cached GEMM plan, when the layer is a quark FP8 per-block linear on aiter's kernel in the configuration this
    mirrors (dynamic per-1x128 activation quant, no B-preshuffle, no vLLM-side Triton GEMM, bf16 out); else
    unchanged. vLLM's own path runs during graph capture, for non-contiguous inputs and for bias."""
    import torch

    qm = getattr(layer, "quant_method", None)
    if qm is None or getattr(qm.apply, "_glm_fast", False):
        return False
    scheme = getattr(layer, "scheme", None)
    kern = getattr(getattr(scheme, "fp8_linear", None), "__class__", None)
    if scheme is None or kern is None or kern.__name__ != "AiterFp8BlockScaledMMKernel":
        return False
    k = scheme.fp8_linear
    if (k.use_triton or k.use_bpreshuffle or not k.apply_input_quant or k.config.out_dtype != torch.bfloat16
            or not k.quant_fp8.use_aiter or not k.quant_fp8.group_shape.is_per_group() or k.quant_fp8.group_size != 128):
        return False
    p = k._get_layer_params(layer)
    if p.input_scale is not None or p.input_scale_ub is not None or p.block_scale.dtype != torch.float32:
        return False
    from aiter.ops.quant import dynamic_per_token_scaled_quant
    from vllm.platforms import current_platform

    fp8 = current_platform.fp8_dtype()
    orig = qm.apply

    def apply(lay, x, bias=None):
        if bias is not None or not x.is_contiguous() or torch.cuda.is_current_stream_capturing():
            return orig(lay, x, bias)
        x2 = x.view(-1, x.shape[-1])
        m, kk = x2.shape
        pp = k._get_layer_params(lay) if lay is not layer else p
        w, ws = pp.weight, pp.block_scale
        key = (w.shape[0], kk, m, x.device.index)          # (the plan depends on the shapes only: shared by the layers;
        plan = _lin_plans.get(key)                          # keyed per weight it was rebuilt + logged per layer and per
        if plan is None:                                    # new row count, which mixed steps keep changing)
            plan = _lin_plans[key] = _gemm_plan(m, w.shape[0], kk, x.device.index)
            if (w.shape[0], kk) not in _lin_plans:
                _lin_plans[(w.shape[0], kk)] = True
                _log(f"linear plan {tuple(w.shape)} M {m}: {plan[0]} (first; later row counts not logged)")
        if plan[1] is None:
            return orig(lay, x, bias)
        xq = torch.empty((m, kk), dtype=fp8, device=x.device)
        xs = torch.empty((m, kk // 128), dtype=torch.float32, device=x.device)
        dynamic_per_token_scaled_quant(xq, x2.view(-1, 128), xs, shuffle_scale=False, num_rows=None,
                                       num_rows_factor=1)
        y = plan[1](xq, w, xs, ws).view(*x.shape[:-1], w.shape[0])
        if _CHECK[0] > 0:
            _CHECK[0] -= 1
            ref = orig(lay, x, bias)
            same = torch.equal(ref, y)
            _check_log.append(same)
            if not same and plan[0] == "flydsl" and not _diag:
                _diag.append(1)
                from aiter import gemm_a8w8_blockscale as ag

                q2, s2 = k.quant_fp8(x2, None, None, use_triton=k.use_triton)
                ya = ag(xq, w, xs, ws, dtype=torch.bfloat16)
                d = lambda t: f"{tuple(t.shape)}/{tuple(t.stride())}/off {t.storage_offset()}/{t.dtype}"
                _log(f"diag flydsl M {m}: quant equal {torch.equal(q2.view(torch.uint8), xq.view(torch.uint8))} / "
                     f"{torch.equal(s2, xs)} (vLLM scale {d(s2)}), aiter GEMM on our quant == ours "
                     f"{torch.equal(ya, y)}, == vLLM {torch.equal(ya, ref)}; x {d(x)}, w {d(w)}, ws {d(ws)}")
            if not same or _CHECK[0] == 0:
                ref2 = orig(lay, x, bias)
                rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
                _log(f"check linear {tuple(w.shape)} M {m} ({plan[0]}): {'bitwise equal' if same else 'DIFFERS'}"
                     f" (rel {rel:.2e}, NaN ours / vLLM {int(y.isnan().sum())} / {int(ref.isnan().sum())}, vLLM vs "
                     f"itself {'equal' if torch.equal(ref, ref2) else 'differs'}); {sum(_check_log)} / "
                     f"{len(_check_log)} checks equal so far")
        return y

    apply._glm_fast = True
    qm.apply = apply
    return True


_installed = []


def install(model):
    """GLM_FAST=1: once, at the first step of our forward: the cached Triton launcher on the kernels our path
    launches (ours, vLLM's DSv32 / sparse-MLA ones, aiter's blockscale GEMM), the direct FP8 linears on every quark
    FP8 per-block linear of the model and on the DP weight copies (glm_dp)."""
    import importlib
    import sys

    if _installed:
        return
    _installed.append(True)
    kn = 0
    for name in ("vllm.models.deepseek_v32.common.kernels", "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse",
                 "vllm.v1.attention.ops.rocm_aiter_mla_sparse", f"{__package__}.kernels.mla.gumla",
                 f"{__package__}.kernels.mla.umla", f"{__package__}.glm_pipe"):
        try:
            kn += fast_module(importlib.import_module(name))
        except ImportError:
            pass
    from . import glm_sp

    for v in glm_sp._kernels().values():
        if hasattr(v, "run"):
            fast_triton(v)
            kn += 1
    ln = 0
    mods = list(model.modules())
    for m in list(mods):
        d = getattr(m, "_glm_dp", None)
        if d is not None:
            mods += [x for x in (getattr(d, "q_b", None), getattr(d, "o", None)) if x is not None]
    for m in mods:
        ln += bool(fast_fp8_linear(m))
    _log(f"installed: cached Triton launcher on {kn} kernels, direct FP8 linears on {ln} modules"
         f"{f'; checking the first {_CHECK[0]} linear calls bit for bit' if _CHECK[0] else ''}")
