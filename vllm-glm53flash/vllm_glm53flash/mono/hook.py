"""GLM53F_MONO=1: a decode MoE layer as one launch (mono/launch.py): router + top-k + the experts (shared expert fused
as expert 288) + the MoE's TP all-reduce of `Glm5NextMoE.forward` replaced by one persistent kernel that also reduces
over the TP ranks in-kernel.

Eligible layers (checked once per layer, at its first call; the reason logged once when not): no MegaMoE, the
shared expert fused into the routed MoE (289 experts, top-8 + the shared slot: GLM53F_SHX +
VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1), TP 1, 2, 4 or 8, no EP / DP / sequence-parallel MoE, routed scale 2.5 folded
into the router, SwiGLU limit 10, the aiter MXFP4 x MXFP4 weights (shapes / dtypes / contiguity asserted by
`MoeWeights.check`), gfx950. Eligible calls: 1..64 rows, not a GLM53F_SP step. Everything else calls vLLM's forward.

Graph safety: the runner (one per process, shared by all MoE layers) keeps fixed buffers (scratch per width, the
device epoch, the peer buffer); a width's kernel is built and its scratch allocated at its first eager call (vLLM
runs one eager warmup per size before capturing it). A capture of a width not seen eagerly keeps vLLM's path for
that graph (counted, logged). Both TP ranks take the same decisions (the launch waits on its peer).

GLM53F_MONO_SEAM=1: the FFN seam in front of the launch (`_seam_install`). GLM53F_MONO_TAIL=1: the next decoder
layer's attention seam behind it (`seam.py` tail; `_tail_*`).

GLM53F_MONO_CHECK=n: the first n eligible eager calls also run vLLM's path on the same input (first) and log the
rel error (Frobenius) / max |d| per layer. GLM53F_MONO_DESIGN=auto|queue|classic (launch.GlmMonoMoe).
"""

import os
import sys
import time

MOD = "vllm.models.glm5next.common.model"
_R = {"runner": None, "check": 0, "n": {}, "said": set()}


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        m = importlib.import_module(MOD)
        f = m.Glm5NextMoE.forward
        params = tuple(p for p in inspect.signature(f).parameters if p != "self")
        if params != ("hidden_states", "already_sequence_parallel"):
            log.error("glm53flash: MONO: Glm5NextMoE.forward takes %s", params)
            return False
        src = inspect.getsource(f)
        for s in ("final_hidden_states = self.experts(", "router_logits=hidden_states", "if self.use_mega_moe:"):
            if s not in src:
                log.error("glm53flash: MONO: Glm5NextMoE.forward no longer contains %r", s)
                return False
        from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode  # noqa: F401

        from . import launch  # noqa: F401  (FlyDSL, aiter, the DSv4 mono common code)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MONO internals: %s", e)
        return False


def _count(key, log) -> None:
    n = _R["n"][key] = _R["n"].get(key, 0) + 1
    if n & (n - 1) == 0 and (n >= 64 or key.startswith("fallback")):
        log.info("glm53flash MONO: calls %s", dict(sorted(_R["n"].items())))


def _layer_weights(self, log):
    """This layer's MoeWeights, or False (the reason logged once)."""
    st = getattr(self, "_glm53f_mono", None)
    if st is not None:
        return st
    import torch

    from .dims import EXPERTS, HIDDEN, ROUTED, SCALE, TOPK_ROUTED, Dims
    from .launch import MoeWeights

    why = None
    try:
        from vllm.platforms.rocm import on_gfx950

        run = getattr(self, "experts", None)
        cfg = getattr(run, "moe_config", None)
        pc = getattr(cfg, "moe_parallel_config", None)
        router = getattr(run, "router", None)
        if not on_gfx950():
            why = "not gfx950"
        elif self.use_mega_moe:
            why = "MegaMoE"
        elif not self.is_fused_shared_expert_enabled:
            why = "shared expert not fused (GLM53F_SHX + VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1)"
        elif self.is_sequence_parallel:
            why = "sequence-parallel MoE"
        elif self.tp_size not in (1, 2, 4, 8):
            why = f"TP {self.tp_size}"
        elif pc is None or pc.use_ep or pc.dp_size != 1 or getattr(pc, "pcp_size", 1) != 1:
            why = f"parallel config {pc}"
        elif float(self.routed_scaling_factor) != SCALE:
            why = f"routed_scaling_factor {self.routed_scaling_factor}"
        elif cfg.swiglu_limit is None or float(cfg.swiglu_limit) != 10.0:
            why = f"swiglu_limit {cfg.swiglu_limit}"
        elif (cfg.num_experts not in (ROUTED, EXPERTS) or cfg.num_local_experts not in (ROUTED, EXPERTS)
              or cfg.experts_per_token not in (TOPK_ROUTED, TOPK_ROUTED + 1)):
            # (the fused shared slot may or may not be counted; the weights' 289 experts are checked below)
            why = f"experts {cfg.num_experts} / {cfg.num_local_experts} local, top-{cfg.experts_per_token}"
        elif getattr(router, "num_fused_shared_experts", 1) != 1:
            why = f"fused shared experts {router.num_fused_shared_experts}"
        elif float(getattr(router, "routed_scaling_factor", SCALE)) != SCALE:
            why = f"router scale {router.routed_scaling_factor} (scale not folded into the top-k weights)"
        elif float(getattr(router, "shared_expert_weight", 1.0) or 1.0) != 1.0:
            why = f"shared expert weight {router.shared_expert_weight}"
        elif self.gate.e_score_correction_bias is None:
            why = "no e_score_correction_bias"
        if why is None:
            re = run.routed_experts

            def u8(t):
                return t.data.view(torch.uint8)

            w13s, w2s = u8(re.w13_weight_scale), u8(re.w2_weight_scale)
            w = MoeWeights(
                self.gate.weight.data,
                self.gate.e_score_correction_bias.data,
                u8(re.w13_weight),
                w13s.view(-1, w13s.shape[-1]),
                u8(re.w2_weight),
                w2s.view(-1, w2s.shape[-1]),
            )
            w.check(Dims(self.tp_size))
            assert tuple(w.gate_w.shape) == (ROUTED, HIDDEN)
            st = w
            if "weights" not in _R["said"]:
                _R["said"].add("weights")
                qm = getattr(run, "quant_method", None)
                log.info("glm53flash MONO: %s: weights w13 %s %s, w13_s %s, w2 %s, w2_s %s; quant method %s (%s)",
                         getattr(run, "layer_name", "?"), tuple(re.w13_weight.shape), re.w13_weight.dtype,
                         tuple(re.w13_weight_scale.shape), tuple(re.w2_weight.shape),
                         tuple(re.w2_weight_scale.shape), type(qm).__name__,
                         getattr(qm, "mxfp4_backend", getattr(qm, "backend", "?")))
    except Exception as e:  # noqa: BLE001
        why = f"{type(e).__name__}: {e}"
    if why is not None:
        st = False
        if why not in _R["said"]:
            _R["said"].add(why)
            log.warning("glm53flash MONO: %s keeps vLLM's MoE: %s", getattr(self.experts, "layer_name", "?"), why)
    self._glm53f_mono = st
    return st


def _runner(self, log):
    r = _R["runner"]
    if r is None:
        import torch

        from .launch import GlmMonoMoe

        group = None
        if self.tp_size > 1:
            from vllm.distributed import get_tp_group

            group = get_tp_group().cpu_group
        design = os.environ.get("GLM53F_MONO_DESIGN", "auto")
        tl = os.environ.get("GLM53F_MONO_TL", "0") == "1"
        # widths from which the TP exchanges are plain words + flags (xpush.py), else tagged pairs (default 12)
        fpush = int(os.environ.get("GLM53F_MONO_FPUSH", "12"))
        r = GlmMonoMoe(self.tp_size, self.tp_rank, group, torch.cuda.current_device(), design=design,
                       timeline=tl, tl_per_width=tl, fpush_min=fpush)
        _R["runner"] = r
        log.info("glm53flash MONO: runner made (TP%d rank %d, design %s, flagged exchanges from %d rows)",
                 self.tp_size, self.tp_rank, design, fpush)
    return r


def _tl_install(log) -> None:
    """GLM53F_MONO_TL=1 (diagnostic): kernels built with the stage timeline, one record per width (each width's last
    launch: in a decode graph the last MoE layer's); every GLM53F_MONO_TL_EVERY (2000) graph replays the process
    syncs and logs, per width seen, each stage's end (median / last CTA, us from the first CTA's start)."""
    import torch

    every = int(os.environ.get("GLM53F_MONO_TL_EVERY", "2000"))
    orig = torch.cuda.CUDAGraph.replay
    n = [0]

    def replay(self, *a, **k):
        out = orig(self, *a, **k)
        n[0] += 1
        r = _R["runner"]
        if n[0] % every == 0 and r is not None and r.tls:
            torch.cuda.synchronize()
            for w, tl in sorted(r.tls.items()):
                t = tl.double()
                if not bool((t[:, 0] > 0).any()):
                    continue
                t0 = t[:, 0][t[:, 0] > 0].min()
                cols = []
                for k_, name in enumerate(r.stages(w)):
                    v = t[:, k_][t[:, k_] > 0]
                    if v.numel():
                        e = (v - t0) / 100.0
                        cols.append(f"{name} {e.median().item():.1f}/{e.max().item():.1f}")
                log.info("glm53flash MONO TL width %d (%s): %s", w, "classic" if r.key(w).classic else "queue",
                         "  ".join(cols))
                tl.zero_()
        return out

    torch.cuda.CUDAGraph.replay = replay


# ---------------------------------------------------------------- GLM53F_MONO_SEAM
def _seam_consts_ok(layer) -> str | None:
    """None if this decoder layer's FFN seam is the one `seam.py` implements, else why not."""
    from . import seam

    ln = layer.post_attention_layernorm
    want = {"rms_norm_eps": seam.RMS_EPS, "hc_eps": seam.HC_EPS, "mhc_post_mult_value": seam.POST_MULT,
            "mhc_sinkhorn_iterations": seam.SINKHORN}
    for k, v in want.items():
        if float(getattr(layer, k, -1)) != float(v):
            return f"{k} {getattr(layer, k, None)}"
    if float(ln.variance_epsilon) != seam.NORM_EPS:
        return f"norm eps {ln.variance_epsilon}"
    if getattr(layer, "use_mega_mhc", False):
        return "mega mHC"
    for name, shape in (("hc_ffn_fn", (24, 4 * 4096)), ("hc_ffn_scale", (3,)), ("hc_ffn_base", (24,))):
        t = getattr(layer, name)
        if tuple(t.shape) != shape or t.dtype != __import__("torch").float32 or not t.is_contiguous():
            return f"{name} {tuple(t.shape)} {t.dtype}"
    return None


def _seam_ok(layer, n, log) -> bool:
    """Whether this layer's FFN seam + MoE at n rows run as the seam launch (decided at its o_proj, which then
    leaves the partial unreduced): the same answer on every rank."""
    import torch

    if not (1 <= n <= min(_R["seam_max"], _R["max"])) or _sp_step():
        return False
    st = getattr(layer, "_glm53f_seam_why", 0)
    if st == 0:
        st = _seam_consts_ok(layer)
        layer._glm53f_seam_why = st
        if st is not None:
            log.warning("glm53flash MONO seam: layer %d keeps the stock seam: %s", layer.layer_idx, st)
    if st is not None:
        return False
    if _layer_weights(layer.mlp, log) is False:
        return False
    r = _runner(layer.mlp, log)
    if torch.cuda.is_current_stream_capturing():
        if not (r.ready(n, True) or r.ready(n, True, True)):
            _count(f"seam_fallback_capture_{n}", log)
            return False
    return True


def _seam_install(m, log) -> None:
    import torch

    D = m.Glm5NextDecoderLayer
    if getattr(D.hc_fused_post_pre, "_glm53f_seam", False):
        return
    _R["seam_check"] = int(os.environ.get("GLM53F_MONO_SEAM_CHECK", "0"))
    # rows up to which the seam / the tail run in the launch (GLM53F_MONO_SEAM_MAX / _TAIL_MAX, default 32)
    _R["seam_max"] = int(os.environ.get("GLM53F_MONO_SEAM_MAX", "32"))
    _R["seam"] = os.environ.get("GLM53F_MONO_SEAM", "0") == "1"
    _R["tail"] = os.environ.get("GLM53F_MONO_TAIL", "0") == "1"
    _R["tail_max"] = int(os.environ.get("GLM53F_MONO_TAIL_MAX", "32"))
    _R["tail_check"] = int(os.environ.get("GLM53F_MONO_TAIL_CHECK", "0"))
    _R["layers"] = {}
    _R["handoff"] = None
    orig_init, orig_fpp = D.__init__, D.hc_fused_post_pre
    lin_mod = __import__("vllm.model_executor.layers.linear", fromlist=["tensor_model_parallel_all_reduce"])

    def wrap_oproj(layer, lin):
        orig_fwd = lin.forward

        def forward(input_, *a, **k):
            if not _seam_ok(layer, input_.shape[0], log):
                return orig_fwd(input_, *a, **k)
            lin.reduce_results = False
            try:
                out = orig_fwd(input_, *a, **k)
            finally:
                lin.reduce_results = True
            layer._glm53f_ticket = out[0] if isinstance(out, tuple) else out
            return out

        forward._glm53f_seam = True
        lin.forward = forward

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        if getattr(self, "mhc", False) and not self.is_mtp_layer and not self.is_sequence_parallel:
            # the tail's registry: a MoE layer's launch finds the next layer by index
            _R["layers"][self.layer_idx] = self
            if getattr(self, "_mlp_is_moe", False):
                object.__setattr__(self.mlp, "_glm53f_layer_idx", self.layer_idx)
        if (_R["seam"] and getattr(self, "_mlp_is_moe", False) and getattr(self, "mhc", False)
                and not self.is_mtp_layer and not self.is_sequence_parallel and self.self_attn.o_proj.reduce_results):
            self._glm53f_ticket = None
            wrap_oproj(self, self.self_attn.o_proj)

    def hc_fused_post_pre(self, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight=None,
                          norm_eps=0.0, fn_split=None):
        if hc_fn is getattr(self, "hc_attn_fn", None):
            return _tail_take(self, orig_fpp, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight,
                              norm_eps, fn_split, log)
        ticket = getattr(self, "_glm53f_ticket", None)
        if ticket is None or hc_fn is not self.hc_ffn_fn:
            got = orig_fpp(self, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps, fn_split)
            if _R["tail"] and hc_fn is getattr(self, "hc_ffn_fn", None) and getattr(self, "_mlp_is_moe", False):
                # the stock FFN seam's outputs: the tail's inputs if the plain launch takes one
                self.mlp._glm53f_mid = got
            return got
        self._glm53f_ticket = None
        n = x.shape[0]
        if x.data_ptr() != ticket.data_ptr() or tuple(x.shape) != tuple(ticket.shape):
            log.error("glm53flash MONO seam: layer %d's seam input is not its o_proj partial: reduced here",
                      self.layer_idx)
            x = lin_mod.tensor_model_parallel_all_reduce(x) if self.self_attn.o_proj.tp_size > 1 else x
            return orig_fpp(self, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps,
                            fn_split)
        from .launch import SeamIO

        moe = self.mlp
        r, w = _R["runner"], moe._glm53f_mono
        capturing = torch.cuda.is_current_stream_capturing()
        xp = x if x.is_contiguous() else x.contiguous()
        res = residual if residual.is_contiguous() else residual.contiguous()
        sio = SeamIO(res, post.contiguous(), comb.contiguous(), hc_fn, hc_scale, hc_base, norm_weight,
                     torch.empty_like(res), torch.empty((n, 4, 1), dtype=torch.float32, device=x.device),
                     torch.empty((n, 4, 4), dtype=torch.float32, device=x.device))
        rv = sio.res_out.view_as(residual)
        tail = _tail_plan(moe, n, True, (rv, sio.post_out, sio.comb_out), log) if _R["tail"] else None
        if capturing and tail is None and not r.ready(n, True):
            # (only the seam + tail build was made eagerly at this width)
            _count(f"seam_fallback_capture_{n}", log)
            x = lin_mod.tensor_model_parallel_all_reduce(x) if self.self_attn.o_proj.tp_size > 1 else x
            return orig_fpp(self, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps,
                            fn_split)
        tl_ = tail is not None
        chk = None
        if not capturing and _R["seam_check"] > 0 and r.ready(n, True, tl_):
            # vLLM's path on the same inputs first: the partial reduced, the stock seam, the stock MoE
            xr = lin_mod.tensor_model_parallel_all_reduce(xp.clone()) if self.self_attn.o_proj.tp_size > 1 \
                else xp.clone()
            ref = orig_fpp(self, xr, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps,
                           fn_split)
            chk = (ref, _R["orig_moe"](moe, ref[3]))
        if tail is not None:
            out = _tail_run(r, xp, w, sio, tail, n, log)
        elif not capturing and r.slot(n, True) not in r._kernels:
            sio.check(n)
            t0 = time.perf_counter()
            out = r(xp, w, sio=sio)
            torch.cuda.synchronize()
            log.info("glm53flash MONO seam: width %d (%s) built and run in %.1f s", n,
                     "classic" if r.key(n).classic else "queue", time.perf_counter() - t0)
        else:
            out = r(xp, w, sio=sio)
        _count("seam_capture" if capturing else "seam_eager", log)
        if chk is not None:
            (rr, rp, rc, _), rm = chk
            if bool(rm.abs().amax().item() > 0):
                _R["seam_check"] -= 1
                d = out.float() - rm.float()
                rel = (d.norm() / rm.float().norm().clamp_min(1e-30)).item()
                log.info("glm53flash MONO seam check layer %d M=%d: residual equal %.5f, post max|d| %.1e, comb "
                         "max|d| %.1e, MoE out rel err %.3e max|d| %.3e, nan %s", self.layer_idx, n,
                         (sio.res_out == rr).float().mean().item(),
                         (sio.post_out - rp.view_as(sio.post_out)).abs().max().item(),
                         (sio.comb_out - rc.view_as(sio.comb_out)).abs().max().item(), rel, d.abs().max().item(),
                         bool(torch.isnan(out).any().item()))
                if not rel < 1e-2:
                    # where from: the normed rows (scratch XN) vs the stock seam's, and the top-8 they select
                    from . import launch as L_

                    key = r.key(n, True, tl_)
                    o_, _ = L_.kmod(key).scratch_layout(key)["xn"]
                    xn = r._scratch[r.slot(n, True, tl_)][o_:o_ + n * 4096 * 2].view(torch.bfloat16).view(n, 4096)
                    li = chk[0][3]

                    def top8(v):
                        lg = v.float() @ w.gate_w.float().T
                        return torch.topk(torch.sigmoid(lg) + w.bias, 8, dim=-1).indices.sort(-1).values

                    log.warning("glm53flash MONO seam check layer %d M=%d: rel err %.3e; normed rows equal %.5f "
                                "(rel %.1e); top-8 sets equal per token %s", self.layer_idx, n, rel,
                                (xn == li).float().mean().item(),
                                ((xn.float() - li.float()).norm() / li.float().norm()).item(),
                                (top8(xn) == top8(li)).all(-1).tolist())
        moe._glm53f_pending = out
        return rv, sio.post_out, sio.comb_out, out

    __init__._glm53f_seam = True
    hc_fused_post_pre._glm53f_seam = True
    D.__init__ = __init__
    D.hc_fused_post_pre = hc_fused_post_pre
    if _R["seam"]:
        log.info("glm53flash: FFN seam + MoE as one launch for 1..%d rows (GLM53F_MONO_SEAM; check %d calls)",
                 min(_R["seam_max"], _R["max"]), _R["seam_check"])
    if _R["tail"]:
        log.info("glm53flash: the next layer's attention seam behind the MoE launch for 1..%d rows "
                 "(GLM53F_MONO_TAIL; check %d calls)", min(_R["tail_max"], _R["max"]), _R["tail_check"])


# ---------------------------------------------------------------- GLM53F_MONO_TAIL
def _tail_consts_ok(layer) -> str | None:
    """None if this decoder layer's attention seam is the one the tail implements, else why not."""
    import torch

    from . import seam

    want = {"rms_norm_eps": seam.RMS_EPS, "hc_eps": seam.HC_EPS, "mhc_post_mult_value": seam.POST_MULT,
            "mhc_sinkhorn_iterations": seam.SINKHORN}
    for k, v in want.items():
        if float(getattr(layer, k, -1)) != float(v):
            return f"{k} {getattr(layer, k, None)}"
    if float(layer.input_layernorm.variance_epsilon) != seam.NORM_EPS:
        return f"norm eps {layer.input_layernorm.variance_epsilon}"
    if getattr(layer, "use_mega_mhc", False):
        return "mega mHC"
    for name, shape in (("hc_attn_fn", (24, 4 * 4096)), ("hc_attn_scale", (3,)), ("hc_attn_base", (24,))):
        t = getattr(layer, name)
        if tuple(t.shape) != shape or t.dtype != torch.float32 or not t.is_contiguous():
            return f"{name} {tuple(t.shape)} {t.dtype}"
    w = layer.input_layernorm.weight
    if tuple(w.shape) != (4096,) or w.dtype != torch.bfloat16 or not w.is_contiguous():
        return f"input_layernorm {tuple(w.shape)} {w.dtype}"
    return None


def _tail_plan(moe, n, seam, mid, log):
    """(next layer index, its TailIO, `mid`) if MoE layer `moe`'s launch at n rows (`seam`: the FFN seam build)
    also runs the next layer's attention seam, else None. `mid`: the FFN seam's (residual, post, comb) as this
    layer returns them (the seam launch's, or the stock seam's)."""
    import torch

    from .launch import TailIO

    i = getattr(moe, "_glm53f_layer_idx", None)
    if i is None or not (1 <= n <= min(_R["tail_max"], _R["max"])) or _sp_step():
        return None
    nxt = _R["layers"].get(i + 1)
    if nxt is None:
        return None
    st = getattr(nxt, "_glm53f_tail_why", 0)
    if st == 0:
        st = _tail_consts_ok(nxt)
        nxt._glm53f_tail_why = st
        if st is not None:
            log.warning("glm53flash MONO tail: layer %d keeps the stock attention seam: %s", nxt.layer_idx, st)
    if st is not None:
        return None
    r = _R["runner"]
    if torch.cuda.is_current_stream_capturing() and not r.ready(n, seam, True):
        _count(f"tail_fallback_capture_{n}", log)
        return None
    res, post, comb = mid
    if not (res.is_contiguous() and post.is_contiguous() and comb.is_contiguous()):
        return None
    dev = res.device
    tio = TailIO(res.view(n, 4, -1), post, comb, nxt.hc_attn_fn, nxt.hc_attn_scale, nxt.hc_attn_base,
                 nxt.input_layernorm.weight.data, torch.empty((n, 4, 4096), dtype=torch.bfloat16, device=dev),
                 torch.empty((n, 4, 1), dtype=torch.float32, device=dev),
                 torch.empty((n, 4, 4), dtype=torch.float32, device=dev),
                 torch.empty((n, 4096), dtype=torch.bfloat16, device=dev))
    return i + 1, tio, mid


def _tail_run(r, x, w, sio, tail, n, log):
    """The launch with the tail (the build made and run eagerly on first use)."""
    import torch

    seam = sio is not None
    nxt, tio, mid = tail
    if not r.ready(n, seam, True):
        tio.check(n)
        t0 = time.perf_counter()
        r.scratch(n, seam, True)
        out = r(x, w, sio=sio, tio=tio)
        torch.cuda.synchronize()
        log.info("glm53flash MONO tail: width %d (%s%s) built and run in %.1f s", n,
                 "classic" if r.key(n).classic else "queue", ", seam" if seam else "", time.perf_counter() - t0)
    else:
        out = r(x, w, sio=sio, tio=tio)
    # the next layer's attention-side hc_fused_post_pre takes it (`_tail_take`)
    _R["handoff"] = (nxt, out) + tuple(mid) + (tio,)
    return out


def _tail_take(layer, orig_fpp, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps,
               fn_split, log):
    """The attention-side seam of `layer`: the previous launch's tail outputs when it ran this very seam (same
    layer, the same x / residual / post / comb objects), else the stock seam."""
    import torch

    h, _R["handoff"] = _R.get("handoff"), None
    if h is None or h[0] != layer.layer_idx or x is not h[1] or residual is not h[2] or post is not h[3] \
            or comb is not h[4]:
        if h is not None:
            _count("tail_dropped", log)
        return orig_fpp(layer, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps, fn_split)
    tio = h[5]
    if _R["tail_check"] > 0 and not torch.cuda.is_current_stream_capturing():
        rr, rp, rc, rx = orig_fpp(layer, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight, norm_eps,
                                  fn_split)
        if bool(rx.abs().amax().item() > 0):
            _R["tail_check"] -= 1
            d = tio.x_out.float() - rx.float()
            log.info("glm53flash MONO tail check layer %d M=%d: residual equal %.5f, post max|d| %.1e, comb max|d| "
                     "%.1e, normed row equal %.5f rel %.2e, nan %s", layer.layer_idx, x.shape[0],
                     (tio.res_out == rr.view_as(tio.res_out)).float().mean().item(),
                     (tio.post_out - rp.view_as(tio.post_out)).abs().max().item(),
                     (tio.comb_out - rc.view_as(tio.comb_out)).abs().max().item(),
                     (tio.x_out == rx).float().mean().item(),
                     (d.norm() / rx.float().norm().clamp_min(1e-30)).item(), bool(torch.isnan(tio.x_out).any()))
    _count("tail_taken", log)
    return tio.res_out.view_as(residual), tio.post_out, tio.comb_out, tio.x_out


def _sp_step() -> bool:
    sp = sys.modules.get(__package__.rsplit(".", 1)[0] + ".sp")
    return bool(sp is not None and sp._S.get("noar"))


def install(log) -> None:
    import importlib

    import torch

    m = importlib.import_module(MOD)
    orig = m.Glm5NextMoE.forward
    if getattr(orig, "_glm53f", False):
        return
    _R["check"] = int(os.environ.get("GLM53F_MONO_CHECK", "0"))

    _R["orig_moe"] = orig
    _R["max"] = int(os.environ.get("GLM53F_MONO_MAX", "64"))

    def forward(self, hidden_states, already_sequence_parallel=False):
        mid = self.__dict__.pop("_glm53f_mid", None)
        pend = getattr(self, "_glm53f_pending", None)
        if pend is not None:
            # the seam launch already ran this layer's MoE (GLM53F_MONO_SEAM): its output
            self._glm53f_pending = None
            if pend is hidden_states:
                return pend
            log.error("glm53flash MONO seam: the MoE got another input than the seam's output")
        n = hidden_states.shape[0]
        if not (1 <= n <= _R["max"]) or already_sequence_parallel or hidden_states.dim() != 2 or _sp_step():
            return orig(self, hidden_states, already_sequence_parallel)
        w = _layer_weights(self, log)
        if w is False:
            return orig(self, hidden_states, already_sequence_parallel)
        r = _runner(self, log)
        capturing = torch.cuda.is_current_stream_capturing()
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        if mid is not None and mid[3] is hidden_states and _R.get("tail"):
            # the next layer's attention seam behind this launch (the stock FFN seam's outputs its inputs)
            tail = _tail_plan(self, n, False, mid[:3], log)
            if tail is not None:
                out = _tail_run(r, x, w, None, tail, n, log)
                _count("tail_capture" if capturing else "tail_eager", log)
                return out
        if capturing and (n not in r._kernels or n not in r._scratch):
            _count(f"fallback_capture_{n}", log)
            return orig(self, hidden_states, already_sequence_parallel)
        if not capturing and n not in r._kernels:
            t0 = time.perf_counter()
            r.scratch(n)
            out = r(x, w)
            torch.cuda.synchronize()
            log.info("glm53flash MONO: width %d (%s) built and run in %.1f s", n,
                     "classic" if r.key(n).classic else "queue", time.perf_counter() - t0)
        elif not capturing and _R["check"] > 0:
            ref = orig(self, hidden_states, already_sequence_parallel)
            out = r(x, w)
            if not bool(ref.abs().amax().item() > 0):  # warmup / dummy rows (zeros): not a check
                _count("eager", log)
                return out
            _R["check"] -= 1
            d = out.float() - ref.float()
            rel = (d.norm() / ref.float().norm().clamp_min(1e-30)).item()
            log.info("glm53flash MONO check %s M=%d: rel err %.3e, max|d| %.3e (|ref| max %.3e), nan %s",
                     getattr(self.experts, "layer_name", "?"), n, rel, d.abs().max().item(),
                     ref.float().abs().max().item(), bool(torch.isnan(out).any().item()))
            if not rel < 2e-2:
                log.error("glm53flash MONO check: rel err %.3e above 2e-2 (%s, M=%d)", rel,
                          getattr(self.experts, "layer_name", "?"), n)
        else:
            out = r(x, w)
        _count("capture" if capturing else "eager", log)
        return out

    forward._glm53f = True
    m.Glm5NextMoE.forward = forward
    if os.environ.get("GLM53F_MONO_TL", "0") == "1":
        _tl_install(log)
    if os.environ.get("GLM53F_MONO_SEAM", "0") == "1" or os.environ.get("GLM53F_MONO_TAIL", "0") == "1":
        _seam_install(m, log)
    log.info("glm53flash: decode MoE as one launch for 1..64 rows (GLM53F_MONO; check %d calls)", _R["check"])
