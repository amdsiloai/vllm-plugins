"""GLM53F_KDAMONO=1: a KDA layer's decode step (in_proj .. o_proj GEMM) as one launch (kdamono/):
`Glm5NextLinearAttention.forward` of a pure non-spec decode step of 1..16 rows (GLM53F_KDAMONO_MAX) runs the kernel,
which updates the conv / recurrent states in place and writes this rank's unreduced o_proj output; that partial then
goes through the layer's own `o_proj` call (its GEMM returns the partial: `quant_method.apply` serves a per-layer
stash), so whatever o_proj's forward does after the GEMM (vLLM's all-reduce, or GLM53F_MONO_SEAM leaving the partial for
the seam launch) happens exactly as on vLLM's path.

Eligible layers (checked once per layer, the reason logged once when not): TP <= 2 (32 / 64 local heads; the 16-head build is test-only), bf16
unquantized in_proj / f_b / g_b / o_proj, fp32 conv weight without bias, the conv state in vLLM's SD layout
([slots, 3, 3P] bf16, no spec-decode columns), bf16 recurrent state, decode backend not FlashInfer (o_norm outside
`_forward`), lower bound -5 / o_norm eps 1e-5. Eligible calls: the step's GDN metadata says no prefill rows, no
spec-decode rows, no ReplaySSM, and its state-index tensor has one entry per row (FULL-graph decode batches are padded
with NULL_BLOCK_ID = 0, which the kernel skips); no tile-major x pending (GLM53F_XTM serves 96+ rows only).

Graph safety: one runner per process (shared by all KDA layers; fixed scratch per width, a device epoch). A width's
kernel is built and its scratch allocated at its first eager eligible call (vLLM runs an eager warmup per size before
capturing it); a capture of a width not seen eagerly keeps vLLM's path for that graph (counted, logged).

GLM53F_KDAMONO_CHECK=n: the first n eligible eager calls with live rows also run vLLM's path on copies of the
involved states (vLLM first, states restored, then the launch) and log the rel error of the o_proj partial and of the
updated conv / recurrent states.
"""

import inspect
import os
import time

MOD = "vllm.models.glm5next.common.kda"
_R = {"runner": None, "check": 0, "max": 16, "n": {}, "said": set()}


def check_internals(log) -> bool:
    import importlib

    try:
        m = importlib.import_module(MOD)
        f = m.Glm5NextLinearAttention.forward
        params = tuple(p for p in inspect.signature(f).parameters if p != "self")
        if params != ("hidden_states", "positions"):
            log.error("glm53flash: KDAMONO: Glm5NextLinearAttention.forward takes %s", params)
            return False
        src = getattr(f, "_glm53f_src", None) or inspect.getsource(f)
        for s in ("self.in_proj_qkvbfg_a(hidden_states)[0]", "self._forward(", "return self.o_proj(core_attn_out)[0]"):
            if s not in src:
                log.error("glm53flash: KDAMONO: Glm5NextLinearAttention.forward no longer contains %r", s)
                return False
        from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod  # noqa: F401
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        for a in ("num_prefills", "num_decodes", "num_spec_decodes", "non_spec_state_indices_tensor", "write_pos_d"):
            if a not in GDNAttentionMetadata.__dataclass_fields__:
                log.error("glm53flash: KDAMONO: GDNAttentionMetadata has no %s", a)
                return False
        if "self.quant_method.apply, self" not in inspect.getsource(RowParallelLinear.forward):
            log.error("glm53flash: KDAMONO: RowParallelLinear.forward no longer calls quant_method.apply")
            return False
        from . import launch  # noqa: F401  (FlyDSL, aiter, the DSv4 mono common code)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KDAMONO internals: %s", e)
        return False


def _count(key, log) -> None:
    n = _R["n"][key] = _R["n"].get(key, 0) + 1
    if n & (n - 1) == 0 and (n >= 64 or key.startswith("fallback")):
        log.info("glm53flash KDAMONO: calls %s", dict(sorted(_R["n"].items())))


def _no(self, why, log):
    if why not in _R["said"]:
        _R["said"].add(why)
        log.warning("glm53flash KDAMONO: %s: vLLM's path (%s)", getattr(self, "prefix", "?"), why)
    return False


def _stash_apply(lin) -> None:
    """o_proj's GEMM returns the stashed partial when one is set (the launch computed it)."""
    qm = lin.quant_method
    if getattr(qm.apply, "_glm53f_kdm", False):
        return
    orig = qm.apply

    def apply(layer, x, bias=None):
        st = layer.__dict__.pop("_glm53f_kdm_out", None)
        if st is not None:
            return st
        y = orig(layer, x, bias)
        if layer.__dict__.pop("_glm53f_kdm_cap", False):     # the check's reference partial
            layer._glm53f_kdm_ref = y.clone()
        return y

    apply._glm53f_kdm = True
    qm.apply = apply


def _layer(self, log):
    """This layer's (KdaWeights, conv_state, rec_state), or False (the reason logged once)."""
    st = getattr(self, "_glm53f_kdm", None)
    if st is not None:
        return st
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .launch import KdaWeights
    from .shape import CONV, HEAD, HIDDEN

    self._glm53f_kdm = False
    h = self.local_num_heads
    p = h * HEAD
    if self.tp_size > 2 or h not in (32, 64) or self.head_dim != HEAD or self.hidden_size != HIDDEN:
        return _no(self, f"TP {self.tp_size}, {h} local heads, head {self.head_dim}", log)
    for name in ("in_proj_qkvbfg_a", "f_b_proj", "g_b_proj", "o_proj"):
        lin = getattr(self, name)
        if not isinstance(lin.quant_method, UnquantizedLinearMethod) or lin.weight.dtype != torch.bfloat16:
            return _no(self, f"{name} is {type(lin.quant_method).__name__} {lin.weight.dtype}", log)
        if getattr(lin, "bias", None) is not None:
            return _no(self, f"{name} has a bias", log)
    if self.conv1d.bias is not None or self.conv1d.weight.dtype != torch.float32:
        return _no(self, "conv1d bias / dtype", log)
    if self._norm_in_forward or self._conv_state_dim_first:
        return _no(self, f"decode backend {self.kda_decode_backend}, conv state dim-first {self._conv_state_dim_first}",
                   log)
    if float(self.kda_lower_bound) != -5.0 or abs(float(getattr(self.o_norm, "eps", 1e-5)) - 1e-5) > 1e-12:
        return _no(self, f"lower bound {self.kda_lower_bound}, o_norm eps {getattr(self.o_norm, 'eps', '?')}", log)
    conv_state, rec_state = self.kv_cache
    if conv_state.dtype != torch.bfloat16 or tuple(conv_state.shape[1:]) != (CONV - 1, 3 * p) \
            or conv_state.stride(2) != 1:
        return _no(self, f"conv state {tuple(conv_state.shape)} {conv_state.dtype} {conv_state.stride()}", log)
    if rec_state.dtype != torch.bfloat16 or tuple(rec_state.shape[1:]) != (h, HEAD, HEAD) \
            or rec_state.stride()[1:] != (HEAD * HEAD, HEAD, 1):
        return _no(self, f"recurrent state {tuple(rec_state.shape)} {rec_state.dtype} {rec_state.stride()}", log)
    nw = self.o_norm.weight.detach()
    if nw.dtype != torch.bfloat16:
        b = nw.to(torch.bfloat16)
        if not torch.equal(b.float(), nw.float()):
            return _no(self, f"o_norm weight {nw.dtype} not bf16-exact", log)
        nw = b
    w = KdaWeights(
        w_in=self.in_proj_qkvbfg_a.weight.detach(),
        w_fb=self.f_b_proj.weight.detach(),
        w_gb=self.g_b_proj.weight.detach(),
        w_o=self.o_proj.weight.detach(),
        conv_w=self.conv1d.weight.detach().view(3 * p, CONV),
        a_log=self.A_log.detach().view(-1),
        dt_bias=self.dt_bias.detach().view(-1),
        norm_w=nw.contiguous(),
    )
    try:
        w.check(h)
    except AssertionError as e:
        return _no(self, str(e), log)
    _stash_apply(self.o_proj)
    self._glm53f_kdm = (w, conv_state, rec_state)
    log.info("glm53flash KDAMONO %s: one launch for 1..%d decode rows (%d heads, conv slot stride %d, state slot "
             "stride %d)", getattr(self, "prefix", "?"), _R["max"], h, conv_state.stride(0), rec_state.stride(0))
    return self._glm53f_kdm


def _runner(self):
    r = _R["runner"]
    if r is None:
        from .launch import KdaMono

        r = _R["runner"] = KdaMono(self.local_num_heads, self.kv_cache[1].device)
    return r


def _slots(self, n):
    """The step's state-slot tensor if it is a pure non-spec decode step of n rows, else None."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    md = md.get(self.prefix) if isinstance(md, dict) else None
    if md is None or md.num_prefills != 0 or md.num_spec_decodes != 0 or md.num_decodes < 1 \
            or md.write_pos_d is not None:
        return None
    s = md.non_spec_state_indices_tensor
    if s is None or s.dim() != 1 or s.shape[0] != n or not s.is_contiguous():
        return None
    import torch

    return s if s.dtype == torch.int32 else None


def _rel(a, b):
    d = a.float() - b.float()
    return (d.norm() / b.float().norm().clamp_min(1e-30)).item()


def _check(self, orig, hidden_states, positions, x, w, conv_state, rec_state, slots, r, log):
    """vLLM's path on the live states first (its partial captured at o_proj's GEMM), then the states restored and
    the launch run: rel errors of the partial and of the updated states."""
    import torch

    live = slots[slots > 0]
    if live.numel() == 0:
        return None
    idx = live.long()
    c0, s0 = conv_state[idx].clone(), rec_state[idx].clone()
    self.o_proj._glm53f_kdm_cap = True
    orig(self, hidden_states, positions)
    ref = self.o_proj.__dict__.pop("_glm53f_kdm_ref", None)
    c_ref, s_ref = conv_state[idx].clone(), rec_state[idx].clone()
    conv_state[idx], rec_state[idx] = c0, s0
    out = r(x, w, conv_state, rec_state, slots)
    rows = (slots > 0).nonzero().flatten()
    msg = (f"glm53flash KDAMONO check {getattr(self, 'prefix', '?')} M={x.shape[0]} live {rows.numel()}: "
           f"out rel {_rel(out[rows], ref[rows]):.3e}" if ref is not None else "out: no reference")
    msg += (f", conv rel {_rel(conv_state[idx], c_ref):.3e}, state rel {_rel(rec_state[idx], s_ref):.3e}, "
            f"nan {bool(torch.isnan(out).any().item())}")
    log.info(msg)
    if ref is not None and not _rel(out[rows], ref[rows]) < 2e-2:
        log.error("glm53flash KDAMONO check: out rel err above 2e-2 (%s)", getattr(self, "prefix", "?"))
    return out


def install(log) -> None:
    import importlib

    import torch

    from .. import _tm

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    orig = A.forward
    if getattr(orig, "_glm53f_kdm", False):
        return
    _R["check"] = int(os.environ.get("GLM53F_KDAMONO_CHECK", "0"))
    _R["max"] = int(os.environ.get("GLM53F_KDAMONO_MAX", "16"))

    def forward(self, hidden_states, positions):
        n = hidden_states.shape[0]
        if not (1 <= n <= _R["max"]) or hidden_states.dim() != 2 or _tm.get("pending") is not None:
            return orig(self, hidden_states, positions)
        lw = _layer(self, log)
        if lw is False:
            return orig(self, hidden_states, positions)
        slots = _slots(self, n)
        if slots is None:
            _count("fallback_step", log)
            return orig(self, hidden_states, positions)
        w, conv_state, rec_state = lw
        r = _runner(self)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (n not in r._kernels or n not in r._scratch):
            _count(f"fallback_capture_{n}", log)
            return orig(self, hidden_states, positions)
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        out = None
        if not capturing and n not in r._kernels:
            t0 = time.perf_counter()
            r.scratch(n)
            r.kernel(n)
            torch.cuda.synchronize()
            log.info("glm53flash KDAMONO: width %d built in %.1f s", n, time.perf_counter() - t0)
        elif not capturing and _R["check"] > 0:
            out = _check(self, orig, hidden_states, positions, x, w, conv_state, rec_state, slots, r, log)
            if out is not None:
                _R["check"] -= 1
        if out is None:
            out = r(x, w, conv_state, rec_state, slots)
        _count("capture" if capturing else "eager", log)
        self.o_proj._glm53f_kdm_out = out
        return self.o_proj(out)[0]

    forward._glm53f_kdm = True
    forward._glm53f_src = getattr(orig, "_glm53f_src", None) or inspect.getsource(orig)
    A.forward = forward
    log.info("glm53flash: KDA decode layer as one launch for 1..%d rows (GLM53F_KDAMONO; check %d calls)", _R["max"],
             _R["check"])
