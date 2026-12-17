"""vllm-glm53flash: our gfx950 kernels for amd/GLM-5.3-Flash-Quark-MXFP4 in vLLM.

register() is the `vllm.general_plugins` entry point: every vLLM process runs it before the model is built. It
checks that the vLLM internals the hooks rely on still look as expected (a feature whose internals changed is not
installed and an error is logged: never silently wrong on a changed vLLM), then installs the enabled features.

Validated stacks (stacks.py, data in stacks.toml): a server config that matches one (TP size, MTP on / off) gets
that stack's GLM53F_* defaults (an explicit env var wins); other configs run only the features enabled explicitly,
with a warning. GLM53F_STACK=0: no stack defaults. GLM53F_FMOE_TUNED=<csv>[:<csv>]: our tuned aiter MoE tables
(fmoe_tuned.py).

Features (env; GLM53F_PLUGIN=0 disables everything):
- GLM53F_INPROJ=1: the KDA input projection by our GEMMs (inproj.py). GLM53F_CHECK=n compares the first n eager
  calls per process with vLLM's result and logs the error (debug: it adds a GEMM and a sync per checked call).
- GLM53F_MLA=1: the MLA sparse prefill (no attention sink) by aiter's OPUS kernel instead of vLLM's Triton kernel
  (mla.py); GLM53F_MLA_CHECK=n compares the first n calls with vLLM's result.
  GLM53F_MLA_OWN=1 (with GLM53F_MLA=1): calls of >= GLM53F_MLA_OWN_MIN (2048) queries by our kernel (kernels/smla.py).
  GLM53F_MLA_CHECK_SKIP=n: skip the first n calls before checking (e.g. past the warmup).
  GLM53F_MLA_CHECK_OWN=1: check own-kernel calls only.
- GLM53F_MLA_NOCOPY=1: the absorbed MLA query used in place instead of copied into the sparse backend's
  q_concat_buffer (mla_nocopy.py; the model has no RoPE part in the attention query).
- GLM53F_KDA=1: the KDA chunked prefill by Kimi-K3's ROCm kernels (fused HIP by default, GLM53F_KDA_BACKEND=gluon
  for aiter's) instead of GLM's Triton chunk path (kda.py); GLM53F_KDA_CHECK=n compares the first n calls (with
  GLM53F_KDA_FUSE also the fused-conv calls: output, states and conv cache vs the stock path on copies).
- GLM53F_CONV=1: the KDA layer's short conv at prefill by our Triton kernel instead of vLLM's causal_conv1d_fn
  (conv.py); GLM53F_CONV_CHECK=n compares the first n calls with vLLM's result.
- GLM53F_KDA_DEC=1: a mixed step's KDA decode rows (no spec decode) by the recurrent decode kernel instead of the
  chunked prefill path (kda_dec.py).
- GLM53F_KDA_FUSE=1 (with GLM53F_KDA=1): the KDA prefill's short conv inside the chunk prologue (kda_fuse.py,
  kernels/kprol.py: Kimi's prologue built from source with each band loaded once).
- GLM53F_KDA_OUT=1 (with GLM53F_KDA=1): the KDA chunked prefill writes into the layer output, no merge copy
  (kda_out.py).
- GLM53F_IDX_PAGE32=1: the sparse indexer's paged-MQA pages fixed at 32 entries, so MTP runs (1,280-token blocks:
  64-entry pages) get the page GLM53F_MLAMONO takes (idx_page.py).
- GLM53F_ARGMAX=1: greedy draft tokens and all-greedy verify steps by a vocab-parallel argmax instead of all-gathering
  [rows, vocab] logits (argmax.py; GLM53F_ARGMAX_TARGET=0: drafts only).
- GLM53F_SPEC_SLICE=1: in spec-decode mixed steps, the KDA layer's spec / non-spec tokens by slices instead of
  index_select / index_copy_ when the spec rows come first (spec_slice.py).
- GLM53F_SHX=1 (with VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1): the shared expert as a 289th always-on expert in
  aiter's fused MoE at TP1 too (shx.py; vLLM allows it only at TP4 / TP8); needs MoE table rows for 289 x top-9.
- GLM53F_FP8CFG=1: tuned tilings for the dense layers' Triton fp8 blockscale GEMMs at prefill M (fp8cfg.py).
- GLM53F_KDA_SPEC=1: the KDA recurrence of MTP verify steps with one state store per step (kda_spec.py): drafts'
  inputs go into the unused state slots and are replayed next step (GLM53F_KDA_SPEC_BV / _NW: tile, warps).
- GLM53F_MHC_BF16=1: the mHC pre GEMM with aiter's packed bf16 hi/lo weights instead of fp32 MFMAs (mhc_bf16.py).
- GLM53F_ACTQ=1: the MXFP4 shared expert's SwiGLU-with-clamp + its down projection's fp4 quant in one kernel
  (actq.py, kernels/actq.py; bitwise). GLM53F_ACTQ_CHECK=n compares the first n calls.
- GLM53F_IDXGATE=1: the indexer's FP32 head gate by a bf16 GEMM with fp32 output, no x.float() copy (idxgate.py).
- GLM53F_HCX=1: layer 0's mHC stream expansion by our Triton copy (hcx.py; bitwise).
- GLM53F_MHC1=1: the mHC post + next pre's GEMM / sqrsum in one HIP pass from GLM53F_MHC1_MIN (2048) rows (mhc1.py,
  kernels/mhc1.hip; K slice of the bf16 hi/lo weights resident in LDS), then aiter's RMSNorm as before.
- GLM53F_MLA_QBMM=1: the MLA query absorb bmm by aiter's Triton batched GEMM with a tuned tiling in a row window
  (mla_qbmm.py; default 16000..16384 rows; bitwise at 16384).
- GLM53F_XTM=1 (with GLM53F_INPROJ=1): the mHC pre + RMSNorm in front of a KDA layer's projection writes x
  tile-major for our GEMMs (aiter's kernel built with a tile-major store, kernels/mhc_tm.py), so no re-layout. The
  decoder layer's attention-side mHC call marks the next norm; the norm writes the shared tile-major buffer instead
  of the tensor aiter allocated (left unwritten: the projection is its only reader) and hands the buffer to the
  projection, which raises if the hand-off doesn't match. Taken out again once the model is built if vLLM runs
  sequence-parallel MoE (TP > 1 and DP > 1 with EP: the norm's output is all-gathered before the projection).

- GLM53F_MONO=1 (TP <= 2, fused shared expert): a decode MoE call of 1..64 rows (router + top-k + experts + the MoE's
  all-reduce) as one persistent FlyDSL launch with the TP reduce in-kernel (mono/hook.py, mono/launch.py);
  GLM53F_MONO_CHECK=n compares the first n eligible eager calls with vLLM's path.

- GLM53F_KDAMONO=1 (TP <= 2): a KDA layer's pure non-spec decode step of 1..16 rows (in_proj .. o_proj GEMM, conv /
  recurrent states in place) as one persistent FlyDSL launch; the partial goes through the layer's o_proj call, so
  its all-reduce (or GLM53F_MONO_SEAM) is unchanged (kdamono/hook.py); GLM53F_KDAMONO_CHECK=n compares the first n
  eligible eager calls with vLLM's path on the same states.

- GLM53F_KMID=1 (TP <= 2): the KDA layer's middle (conv .. gated norm) as one launch between its own in_proj and
  o_proj, at pure decode steps of 16..128 rows (GLM53F_KMID_MIN / _MAX) and pure MTP verify steps <= 256 rows
  (GLM53F_KMID_VMAX; needs GLM53F_KDA_SPEC=1, same slot convention) (kdamono/midhook.py); GLM53F_KMID_CHECK=n.
- GLM53F_MLAMONO=1: an MLA layer's sparse indexer at pure decode steps of 1..16 rows (wq_b .. top-k .. the MLA
  backend's KV slot remap) as one launch (mlamono/hook.py); GLM53F_MLAMONO_CHECK=n compares the first n eligible
  eager calls with vLLM's path.
- GLM53F_MLAPOST=1: an MLA layer's decode attention + W_UV at pure decode steps of 1..128 rows as one launch
  (mlamono/posthook.py); GLM53F_MLAPOST_CHECK=n compares v with vLLM's on the first n eligible eager calls.
- GLM53F_SP=1 (TP > 1): steps of >= GLM53F_SP_MIN (8192) rows on one stream with copy-engine transfers and
  sequence-parallel seams instead of the layer's all-reduces (sp.py, sdma/: the mHC residual on each rank's own rows,
  reduce-scatter -> sum + mHC op -> all-gather; two sub-batches so transfers overlap compute).

With any GLM53F flag set (log only): one startup summary per process once GLM's model is built (tpinfo.py): TP / DP /
EP ranks, the local shapes (in_proj N, KDA / MLA heads, local experts, top-k) and which path each hook takes there,
the fused shared expert's effective state, and the GLM53F flags set that are no-ops at this shape.

Development checkouts are found through PYTHONPATH=<plugins>/glm53flash (the vllm_glm53flash-0.dev0.dist-info next
to the package carries the entry point).
"""

import inspect
import os

__version__ = "0.0.0+dev"     # a release's setup.py writes the real one into _version.py at install
try:
    from ._version import __version__  # noqa: F401
except ImportError:
    pass

_registered = []
_stats = {"ours": 0, "vllm": 0, "xtm": 0}
_tm = {"want": None, "pending": None}            # GLM53F_XTM hand-off: projection to feed, (x, xt, path) written

# (module, attribute path, parameter names after self): what the hooks rely on
EXPECTED = [
    ("vllm.models.glm5next.common.kda", "_Glm5NextMergedColumnParallelLinear.forward", ("input_",)),
    ("vllm.models.glm5next.common.kda", "Glm5NextLinearAttention.forward", ("hidden_states", "positions")),
]


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm53flash")


def _check_internals() -> bool:
    import importlib

    ok = True
    for mod, path, params in EXPECTED:
        try:
            obj = importlib.import_module(mod)
            for p in path.split("."):
                obj = getattr(obj, p)
            got = tuple(n for n in inspect.signature(obj).parameters if n != "self")
            if got != params:
                _log().error("glm53flash: %s.%s takes %s, expected %s", mod, path, got, params)
                ok = False
        except Exception as e:  # noqa: BLE001
            _log().error("glm53flash: %s.%s not found (%s)", mod, path, e)
            ok = False
    fwd = importlib.import_module("vllm.models.glm5next.common.kda").Glm5NextLinearAttention.forward
    src = getattr(fwd, "_glm53f_src", None) or inspect.getsource(fwd)   # GLM53F_GBFUSE rewrites it (exec'd source)
    if "self.in_proj_qkvbfg_a(hidden_states)[0]" not in src:
        _log().error("glm53flash: Glm5NextLinearAttention.forward no longer calls in_proj_qkvbfg_a(hidden_states)[0]")
        ok = False
    return ok


# GLM53F_XTM: what it relies on in aiter's mHC Python (aiter/ops/mhc.py): the norm kernel's wrapper is a module
# global called with the x tensor the function allocated as its third argument
XTM_SOURCE = [
    ("aiter.ops.mhc", "layer_input_out = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)"),
    ("aiter.ops.mhc", "        mhc_pre_big_fuse_rmsnorm(\n            post_mix,\n            comb_mix,\n"
                      "            layer_input_out,"),
    ("aiter.ops.mhc", "    layer_input = torch.empty(m, hidden_size, dtype=dtypes.bf16, device=device)\n"
                      "    if norm_weight is not None:\n        mhc_pre_big_fuse_rmsnorm(\n            post_mix,\n"
                      "            comb_mix,\n            layer_input,"),
    ("vllm.models.glm5next.common.model", "self.hc_attn_fn,"),
]
XTM_EXPECTED = [
    ("vllm.models.glm5next.common.model", "Glm5NextDecoderLayer.hc_fused_post_pre",
     ("x", "residual", "post", "comb", "hc_fn", "hc_scale", "hc_base", "norm_weight", "norm_eps", "fn_split")),
    ("vllm.models.glm5next.common.model", "Glm5NextDecoderLayer.hc_pre",
     ("x", "hc_fn", "hc_scale", "hc_base", "norm_weight", "norm_eps")),
]


def _check_xtm() -> bool:
    import importlib

    ok = True
    for mod, snippet in XTM_SOURCE:
        if snippet not in inspect.getsource(importlib.import_module(mod)):
            _log().error("glm53flash: %s no longer contains %r", mod, snippet[:60])
            ok = False
    try:
        from .kernels import mhc_tm

        mhc_tm.source()
    except Exception as e:  # noqa: BLE001
        _log().error("glm53flash: mhc_tm: %s", e)
        ok = False
    return ok


def _count(ours: bool) -> None:
    _stats["ours" if ours else "vllm"] += 1
    n = _stats["ours"] + _stats["vllm"]
    if n & (n - 1) == 0 and n >= 64:
        _log().info("glm53flash in_proj: calls ours %d (x from the norm tile-major %d), vLLM's %d", _stats["ours"],
                    _stats["xtm"], _stats["vllm"])


def _inproj_ok(lin) -> bool:
    """Whether our GEMMs can serve this projection (also read by the startup summary, tpinfo.py)."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from . import inproj

    w = getattr(lin, "weight", None)
    return (isinstance(lin.quant_method, UnquantizedLinearMethod) and w is not None and w.dim() == 2
            and inproj.supported(w) and lin.bias is None and not lin.gather_output)


def _runner(lin):
    """The layer's InProj (made at its first use), or False when vLLM's path must serve it."""
    from . import inproj

    r = getattr(lin, "_glm53f", None)
    if r is None:
        w = getattr(lin, "weight", None)
        ok = _inproj_ok(lin)
        r = inproj.InProj(w.data) if ok else False
        lin._glm53f = r
        _log().info("glm53flash in_proj %s: %s", getattr(lin, "prefix", "?"),
                    f"ours ({w.shape[0]} x {w.shape[1]})" if ok else "vLLM's (unsupported)")
    return r


def _install_inproj() -> None:
    import torch

    from vllm.models.glm5next.common.kda import _Glm5NextMergedColumnParallelLinear as L

    from . import inproj

    orig = L.forward
    if getattr(orig, "_glm53f", False):
        return
    check = [int(os.environ.get("GLM53F_CHECK", "0"))]

    def forward(self, input_):
        r = _runner(self)
        x = input_
        pend, xt = _tm["pending"], None
        if pend is not None:
            _tm["pending"] = None
            x0, xt, path = pend
            if not (x.data_ptr() == x0.data_ptr() and x.shape == x0.shape and r):
                raise RuntimeError("glm53flash: tile-major x from the mHC norm not consumed by its projection")
            _stats["xtm"] += 1
        else:
            path = inproj.route(x.shape[0]) if (r and x.dim() == 2 and x.dtype == torch.bfloat16
                                                and x.is_contiguous() and x.shape[1] == r.K) else None
            if path is not None and path not in r.paths:
                path = None
        if path is None:
            _count(False)
            return orig(self, input_)
        _count(True)
        y = r(x, path, xt=xt)
        if check[0] > 0 and not torch.cuda.is_current_stream_capturing():
            check[0] -= 1
            ref = orig(self, input_ if xt is None else inproj.back(xt, x.shape[0]).contiguous())
            ref = ref[0] if isinstance(ref, tuple) else ref
            d = (y.float() - ref.float()).abs()
            rel = (d.norm() / ref.float().norm().clamp_min(1e-30)).item()
            _log().info("glm53flash in_proj check %s M %d via %s: rel err vs vLLM %.3e, max abs %.3e, equal %.4f, "
                        "nan %d", getattr(self, "prefix", "?"), x.shape[0], path, rel, d.max().item(),
                        (y == ref).float().mean().item(), int(torch.isnan(y).sum().item()))
        return (y, None) if self.return_bias else y

    forward._glm53f = True
    L.forward = forward
    if os.environ.get("GLM53F_XTM", "0") == "1":
        if _check_xtm():
            _install_xtm()
        else:
            _log().error("glm53flash: aiter / vLLM mHC internals changed: tile-major x NOT installed")
    _log().info("glm53flash: in_proj hook installed (d2 %d..%d rows, v5 %d..%d rows)", inproj.D2_MIN, inproj.D2_MAX,
                inproj.V5_MIN, inproj.MAX_ROWS)


def _install_xtm() -> None:
    import aiter.ops.mhc as am
    import torch
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention as A
    from vllm.models.glm5next.common.model import Glm5NextDecoderLayer as D

    from . import inproj
    from .kernels import mhc_tm

    if getattr(am.mhc_pre_big_fuse_rmsnorm, "_glm53f", False):
        return
    orig_rms, orig_fpp, orig_pre = am.mhc_pre_big_fuse_rmsnorm, D.hc_fused_post_pre, D.hc_pre
    cu = []

    def rms(post_mix, comb_mix, out, *rest, **kw):
        lin, _tm["want"] = _tm["want"], None
        spo, _tm["sp_out"] = _tm.get("sp_out"), None
        if (spo is not None and not kw.get("res_preshuffle", 0) and out.dim() == 2 and len(rest) >= 6
                and tuple(rest[4].shape[1:]) == (mhc_tm.HC, mhc_tm.HIDDEN) and rest[4].dtype == torch.bfloat16
                and rest[4].is_contiguous() and tuple(spo.shape) == tuple(out.shape)):
            # sp.py: this rank's rows, tile-major, straight into its piece of the all-gather (out left unwritten)
            if not cu:
                cu.append(torch.cuda.get_device_properties(out.device).multi_processor_count)
            mhc_tm.mhc_pre_big_fuse_rmsnorm(post_mix, comb_mix, spo, *rest, **kw, tile_major=True, cu_num=cu[0])
            _tm["sp_done"] = True
            return None
        if (lin is not None and not kw.get("res_preshuffle", 0) and out.dim() == 2 and len(rest) >= 6
                and tuple(rest[4].shape[1:]) == (mhc_tm.HC, mhc_tm.HIDDEN) and rest[4].dtype == torch.bfloat16
                and rest[4].is_contiguous()):
            M = out.shape[0]
            path = inproj.route(M)
            if path is not None and path in lin._glm53f.paths:
                if not cu:
                    cu.append(torch.cuda.get_device_properties(out.device).multi_processor_count)
                xt = inproj.xt_buffer(out.shape[1], out.device, M, path)
                mhc_tm.mhc_pre_big_fuse_rmsnorm(post_mix, comb_mix, xt, *rest, **kw, tile_major=True, cu_num=cu[0])
                _tm["pending"] = (out, xt, path)
                return None
        return orig_rms(post_mix, comb_mix, out, *rest, **kw)

    def want(layer, hc_fn):
        if _tm["pending"] is not None:
            raise RuntimeError("glm53flash: tile-major x from the mHC norm was never consumed")
        if hc_fn is getattr(layer, "hc_attn_fn", None) and isinstance(layer.self_attn, A) \
                and _runner(layer.self_attn.in_proj_qkvbfg_a):
            _tm["want"] = layer.self_attn.in_proj_qkvbfg_a

    def hc_fused_post_pre(self, x, residual, post, comb, hc_fn, *a, **k):
        want(self, hc_fn)
        try:
            return orig_fpp(self, x, residual, post, comb, hc_fn, *a, **k)
        finally:
            _tm["want"] = None

    def hc_pre(self, x, hc_fn, *a, **k):
        want(self, hc_fn)
        try:
            return orig_pre(self, x, hc_fn, *a, **k)
        finally:
            _tm["want"] = None

    rms._glm53f = True
    am.mhc_pre_big_fuse_rmsnorm = rms
    D.hc_fused_post_pre, D.hc_pre = hc_fused_post_pre, hc_pre
    _tm["orig"] = (orig_rms, orig_fpp, orig_pre)
    _log().info("glm53flash: tile-major x from the mHC norm installed")


def _built(model, vllm_config, log) -> None:
    """Once GLM's model is built (tpinfo's hook, before any forward): GLM53F_XTM is taken out again under
    sequence-parallel MoE (TP > 1 and DP > 1 with EP), where the decoder layer all-gathers the norm's output (its SP
    shard) before the projection: the tile-major hand-off can't hold there (the projection would raise)."""
    if _tm.get("orig") is None or not getattr(vllm_config.parallel_config, "use_sequence_parallel_moe", False):
        return
    import aiter.ops.mhc as am
    from vllm.models.glm5next.common.model import Glm5NextDecoderLayer as D

    from . import inproj

    am.mhc_pre_big_fuse_rmsnorm, D.hc_fused_post_pre, D.hc_pre = _tm.pop("orig")
    _tm["want"] = _tm["pending"] = None
    inproj.XTM = False
    if "GLM53F_V5_MIN" not in os.environ:          # v5's default without the tile-major x: off
        inproj.V5_MIN = 1 << 30
    log.warning("glm53flash: GLM53F_XTM NOT active: sequence-parallel MoE gathers the norm's output before the KDA "
                "projection (tile-major hand-off unsupported); in_proj stays on our GEMMs with row-major x")


def _have(name, flag) -> bool:
    """Is the feature module in this build? (development-only and experimental modules are left out of releases)"""
    import importlib.util

    if importlib.util.find_spec(f"{__name__}.{name}") is not None:
        return True
    _log().error("glm53flash: %s is not part of this build of the plugin: ignored", flag)
    return False


def register():
    if os.environ.get("GLM53F_PLUGIN", "1") == "0" or _registered:
        return
    _registered.append(os.getpid())
    from . import fmoe_tuned, stacks

    if stacks.apply(_log()) == "inert":                     # the validated stack's defaults (stacks.py)
        return
    _log().info("glm53flash: vllm-glm53flash %s registered (pid %d)", __version__, os.getpid())
    fmoe_tuned.apply(_log())                                # before aiter is imported
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return
    if any(k.startswith("GLM53F_") and k != "GLM53F_PLUGIN" for k in os.environ):
        from . import tpinfo

        tpinfo.install(_log())                   # the per-rank startup summary (log only)
    if os.environ.get("GLM53F_MLA", "0") == "1":
        from . import mla

        if mla.check_internals(_log()):
            mla.install(_log())
        else:
            _log().error("glm53flash: vLLM's MLA sparse prefill changed: MLA hook NOT installed")
    if os.environ.get("GLM53F_KDA", "0") == "1":
        from . import kda

        if kda.check_internals(_log()):
            kda.install(_log())
        else:
            _log().error("glm53flash: GLM's / Kimi-K3's KDA prefill changed: KDA hook NOT installed")
    if os.environ.get("GLM53F_MOEDUMP") and _have("moedump", "GLM53F_MOEDUMP"):
        from . import moedump

        moedump.install(_log())
    if os.environ.get("GLM53F_SHX", "0") == "1":
        from . import shx

        if shx.check_internals(_log()):
            shx.install(_log())
        else:
            _log().error("glm53flash: GLM's fused shared-expert gate changed: SHX NOT installed")
    if os.environ.get("GLM53F_MOESTAT", "0") == "1" and _have("moestat", "GLM53F_MOESTAT"):
        from . import moestat

        moestat.install(_log())
    if os.environ.get("GLM53F_CONV", "0") == "1":
        from . import conv

        if conv.check_internals(_log()):
            conv.install(_log())
        else:
            _log().error("glm53flash: vLLM's causal_conv1d_fn or GLM's call changed: conv hook NOT installed")
    if os.environ.get("GLM53F_KDA_DEC", "0") == "1":
        from . import kda_dec

        if kda_dec.check_internals(_log()):
            kda_dec.install(_log())
        else:
            _log().error("glm53flash: GLM's KDA decode-row hook changed: KDA_DEC NOT installed")
    if os.environ.get("GLM53F_KDA_FUSE", "0") == "1" and os.environ.get("GLM53F_KDA", "0") == "1":
        from . import kda_fuse

        if kda_fuse.check_internals(_log()):
            kda_fuse.install(_log())
        else:
            _log().error("glm53flash: GLM's KDA _forward changed: KDA conv fusion NOT installed")
    if os.environ.get("GLM53F_ONORM", "0") == "1":     # the KDA output norm (onorm.py)
        from . import onorm

        if onorm.check_internals(_log()):
            onorm.install(_log())
        else:
            _log().error("glm53flash: internals changed: KDA output norm (GLM53F_ONORM) NOT installed")
    if os.environ.get("GLM53F_GBFUSE", "0") == "1":    # g_b_proj inside the output norm (gbfuse.py)
        from . import gbfuse

        if gbfuse.check_internals(_log()):
            gbfuse.install(_log())
        else:
            _log().error("glm53flash: internals changed: KDA g_b fusion (GLM53F_GBFUSE) NOT installed")
    if os.environ.get("GLM53F_KDA_OUT", "0") == "1" and os.environ.get("GLM53F_KDA", "0") == "1":
        from . import kda_out

        if kda_out.check_internals(_log()):
            kda_out.install(_log())
        else:
            _log().error("glm53flash: GLM's KDA _forward changed: KDA out NOT installed")
    if os.environ.get("GLM53F_MLA_NOCOPY", "0") == "1":
        from . import mla_nocopy

        if mla_nocopy.check_internals(_log()):
            mla_nocopy.install(_log())
        else:
            _log().error("glm53flash: vLLM's sparse MLA forward_mqa changed: MLA no-copy NOT installed")
    if os.environ.get("GLM53F_FP8CFG", "0") == "1":
        from . import fp8cfg

        if fp8cfg.check_internals(_log()):
            fp8cfg.install(_log())
        else:
            _log().error("glm53flash: aiter's fp8 blockscale config lookup changed: fp8 tilings NOT installed")
    if os.environ.get("GLM53F_FP4ASM", "0") == "1" and _have("fp4asm", "GLM53F_FP4ASM"):
        from . import fp4asm

        if fp4asm.check_internals(_log()):
            fp4asm.install(_log())
        else:
            _log().error("glm53flash: vLLM's MXFP4 linear changed: fp4 asm path NOT installed")
    if os.environ.get("GLM53F_FP8BPS", "0") == "1" and _have("fp8bps", "GLM53F_FP8BPS"):
        from . import fp8bps

        if fp8bps.check_internals(_log()):
            fp8bps.install(_log())
        else:
            _log().error("glm53flash: vLLM's aiter blockscale linear changed: fp8 bpreshuffle NOT installed")
    if os.environ.get("GLM53F_SPEC_SLICE", "0") == "1":
        from . import spec_slice

        if spec_slice.check_internals(_log()):
            spec_slice.install(_log())
        else:
            _log().error("glm53flash: GLM's KDA _forward changed: spec slice NOT installed")
    if os.environ.get("GLM53F_KDA_SPEC", "0") == "1":
        from . import kda_spec

        if kda_spec.check_internals(_log()):
            kda_spec.install(_log())
        else:
            _log().error("glm53flash: GLM's spec-decode KDA call changed: KDA spec hook NOT installed")
    for flag, name, what in (("GLM53F_MHC_BF16", "mhc_bf16", "mHC bf16 pre GEMM"),
                             ("GLM53F_ACTQ", "actq", "MXFP4 MLP act + quant"),
                             ("GLM53F_IDXGATE", "idxgate", "indexer gate GEMM"),
                             ("GLM53F_HCX", "hcx", "hc_expand copy"),
                             ("GLM53F_MHC1", "mhc1", "mHC one-pass post + pre GEMM"),
                             ("GLM53F_MLA_QBMM", "mla_qbmm", "MLA query absorb bmm"),
                             ("GLM53F_MONO", "mono.hook", "one-launch decode MoE"),
                             ("GLM53F_KDAMONO", "kdamono.hook", "one-launch KDA decode layer"),
                             ("GLM53F_KMID", "kdamono.midhook", "one-launch KDA middle (decode 16+, verify)"),
                             ("GLM53F_MLAMONO", "mlamono.hook", "one-launch sparse indexer decode"),
                             ("GLM53F_MLAPOST", "mlamono.posthook", "one-launch MLA decode attention + W_UV"),
                             ("GLM53F_MOEPF", "moepf.hook", "own MoE prefill stage 2"),
                             ("GLM53F_EPQ", "epq", "MXFP4 MoE dispatch under DP + EP"),
                             ("GLM53F_DBO", "dbo", "dual-batch overlap for this hybrid model"),
                             ("GLM53F_EPSDMA", "epsdma", "EP seams on the copy engines"),
                             ("GLM53F_EPO", "epo", "DP + EP MoE seams overlapped on one stream"),
                             ("GLM53F_PSI_FORCE", "psi", "DP prefill cadence kept when capacity-bound"),
                             ("GLM53F_IDX_PAGE32", "idx_page", "indexer 32-entry pages"),
                             ("GLM53F_ARGMAX", "argmax", "vocab-parallel greedy argmax"),
                             ("GLM53F_SPEC_META", "spec_meta", "sparse MLA draft decode metadata update")):
        if os.environ.get(flag, "0") == "1" and _have(name, flag):
            import importlib

            mod = importlib.import_module(f".{name}", __name__)
            if mod.check_internals(_log()):
                mod.install(_log())
            else:
                _log().error("glm53flash: internals changed: %s (%s) NOT installed", what, flag)
    if os.environ.get("GLM53F_MLADUMP") and _have("mlamono.dump", "GLM53F_MLADUMP"):
        from .mlamono import dump as mladump

        if mladump.check_internals(_log()):
            mladump.install(_log())
    if os.environ.get("GLM53F_QR_W45", "0") == "1" and _have("qr_w45", "GLM53F_QR_W45"):
        from . import qr_w45

        qr_w45.install(_log())
    if os.environ.get("GLM53F_QR_EMU") and _have("qr_emu", "GLM53F_QR_EMU"):
        from . import qr_emu

        qr_emu.install(_log())
    if os.environ.get("GLM53F_GTIME", "0") == "1" and _have("gtime", "GLM53F_GTIME"):
        from . import gtime

        gtime.install(_log())
    if os.environ.get("GLM53F_SP", "0") == "1":
        from . import sp

        if sp.check_internals(_log()):
            sp.install(_log())
        else:
            _log().error("glm53flash: GLM's decoder layer / vLLM's all-reduce sites changed: SP NOT installed")
    if os.environ.get("GLM53F_XTM", "0") == "1":
        EXPECTED.extend(XTM_EXPECTED)
    if os.environ.get("GLM53F_INPROJ", "0") == "1":
        if not _check_internals():
            _log().error("glm53flash: vLLM internals changed: in_proj hook NOT installed")
            return
        _install_inproj()
