"""GLM53F_KMID=1: the KDA layer's middle (conv .. gated norm) as one launch (kdamono/mid.py) between the layer's own
in_proj and o_proj calls, for
- pure non-spec decode steps of GLM53F_KMID_MIN .. GLM53F_KMID_MAX rows (default 16 .. 128; below 16: GLM53F_KDAMONO's
  one-launch layer), and
- pure MTP verify steps (every row a draft-verify row, rows in request order) of up to GLM53F_KMID_VMAX rows
  (default 256), in GLM53F_KDA_SPEC's slot convention (required: every other verify step must use it too).

in_proj and o_proj stay vLLM's calls (o_proj's all-reduce, GLM53F_MONO_SEAM and the GEMM hooks unchanged). Eligible
layers: TP <= 8 (8 .. 64 local heads; no KDAMONO above TP2, so TP4 / TP8 stacks set GLM53F_KMID_MIN=1), bf16 f_b / g_b, fp32 conv weight without bias, SD conv state ([slots, >= 3, 3P] bf16), bf16
recurrent state, decode backend not FlashInfer, lower bound -5 / o_norm eps 1e-5.

Graph safety: one runner per process; a shape is built at its first eager eligible call (vLLM's warmup before each
capture). A capture of a shape not seen eagerly keeps vLLM's path for that graph (counted, logged).

GLM53F_KMID_CHECK=n: the first n eligible eager calls with live rows also run vLLM's path on copies of the involved
states (vLLM first, states restored, then the launch) and log the rel errors of the layer output and the states.
"""

import os
import time

MOD = "vllm.models.glm5next.common.kda"
_R = {"runner": None, "check": 0, "min": 16, "max": 128, "vmax": 256, "n": {}, "said": set(), "built": set()}


def check_internals(log) -> bool:
    from .hook import check_internals as ci

    if not ci(log):
        return False
    try:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        for a in ("spec_state_indices_tensor", "spec_query_start_loc", "num_accepted_tokens", "non_spec_token_indx"):
            if a not in GDNAttentionMetadata.__dataclass_fields__:
                log.error("glm53flash: KMID: GDNAttentionMetadata has no %s", a)
                return False
        from . import mid  # noqa: F401
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KMID internals: %s", e)
        return False


def _count(key, log) -> None:
    n = _R["n"][key] = _R["n"].get(key, 0) + 1
    if n & (n - 1) == 0 and (n >= 64 or key.startswith("fallback")):
        log.info("glm53flash KMID: calls %s", dict(sorted(_R["n"].items())))


def _no(self, why, log):
    if why not in _R["said"]:
        _R["said"].add(why)
        log.warning("glm53flash KMID: %s: vLLM's path (%s)", getattr(self, "prefix", "?"), why)
    return False


def _layer(self, log):
    """This layer's (KdaWeights-like, conv_state, rec_state), or False (the reason logged once)."""
    st = getattr(self, "_glm53f_kmid", None)
    if st is not None:
        return st
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .launch import KdaWeights
    from .shape import CONV, HEAD

    self._glm53f_kmid = False
    h = self.local_num_heads
    p = h * HEAD
    if self.tp_size > 8 or h not in (8, 16, 32, 64) or self.head_dim != HEAD:  # 16 / 8 heads: TP4 / TP8
        return _no(self, f"TP {self.tp_size}, {h} local heads, head {self.head_dim}", log)
    for name in ("f_b_proj", "g_b_proj"):
        lin = getattr(self, name)
        if not isinstance(lin.quant_method, UnquantizedLinearMethod) or lin.weight.dtype != torch.bfloat16 \
                or getattr(lin, "bias", None) is not None:
            return _no(self, f"{name} is {type(lin.quant_method).__name__} {lin.weight.dtype}", log)
    if self.conv1d.bias is not None or self.conv1d.weight.dtype != torch.float32:
        return _no(self, "conv1d bias / dtype", log)
    if self._norm_in_forward or self._conv_state_dim_first:
        return _no(self, f"decode backend {self.kda_decode_backend}, conv state dim-first {self._conv_state_dim_first}",
                   log)
    if float(self.kda_lower_bound) != -5.0 or abs(float(getattr(self.o_norm, "eps", 1e-5)) - 1e-5) > 1e-12:
        return _no(self, f"lower bound {self.kda_lower_bound}, o_norm eps {getattr(self.o_norm, 'eps', '?')}", log)
    conv_state, rec_state = self.kv_cache
    if conv_state.dtype != torch.bfloat16 or conv_state.shape[1] < CONV - 1 or conv_state.shape[2] != 3 * p \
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
        w_in=None, w_fb=self.f_b_proj.weight.detach(), w_gb=self.g_b_proj.weight.detach(), w_o=None,
        conv_w=self.conv1d.weight.detach().view(3 * p, CONV), a_log=self.A_log.detach().view(-1).float(),
        dt_bias=self.dt_bias.detach().view(-1).float(), norm_w=nw.contiguous(),
    )
    for t, shp in ((w.w_fb, (p, HEAD)), (w.w_gb, (p, HEAD)), (w.conv_w, (3 * p, CONV)), (w.a_log, (h,)),
                   (w.dt_bias, (p,)), (w.norm_w, (HEAD,))):
        if tuple(t.shape) != shp or not t.is_contiguous():
            return _no(self, f"weight shape {tuple(t.shape)} != {shp} or not contiguous", log)
    self._glm53f_kmid = (w, conv_state, rec_state)
    log.info("glm53flash KMID %s: kmid for decode %d..%d rows and verify <= %d rows (%d heads, conv %s, state slot "
             "stride %d)", getattr(self, "prefix", "?"), _R["min"], _R["max"], _R["vmax"], h,
             tuple(conv_state.shape), rec_state.stride(0))
    return self._glm53f_kmid


def _runner(self):
    r = _R["runner"]
    if r is None:
        from .mid import KdaMid

        r = _R["runner"] = KdaMid(self.local_num_heads)
    return r


def _step(self, n):
    """('dec', slots) for a pure non-spec decode step of n rows, ('ver', slots [N, S], nacc, qsl) for a pure verify
    step, else None."""
    import torch
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    md = md.get(self.prefix) if isinstance(md, dict) else None
    if md is None or md.num_prefills != 0 or getattr(md, "write_pos_d", None) is not None:
        return None
    if md.num_spec_decodes == 0:
        if md.num_decodes < 1 or not (_R["min"] <= n <= _R["max"]):
            return None
        s = md.non_spec_state_indices_tensor
        if s is None or s.dim() != 1 or s.shape[0] != n or not s.is_contiguous() or s.dtype != torch.int32:
            return None
        return ("dec", s)
    if md.num_decodes != 0 or n > _R["vmax"] or not _R["spec"]:
        return None
    ns = md.non_spec_token_indx
    if ns is not None and ns.numel() != 0:
        return None
    s, q, na = md.spec_state_indices_tensor, md.spec_query_start_loc, md.num_accepted_tokens
    if s is None or q is None or na is None or s.dim() != 2 or s.stride(1) != 1 or s.dtype != torch.int32 \
            or not (2 <= s.shape[1] <= 4) or q.shape[0] != s.shape[0] + 1 or na.shape[0] < s.shape[0] \
            or q.dtype != torch.int32 or na.dtype != torch.int32:
        return None
    if -(-s.shape[0] // (256 // self.local_num_heads)) * s.shape[1] > 32:
        return None
    return ("ver", s, na[:s.shape[0]], q)


def _rel(a, b):
    d = a.float() - b.float()
    return (d.norm() / b.float().norm().clamp_min(1e-30)).item()


def _run(self, hidden_states, w, conv_state, rec_state, st, r):
    import torch

    proj = self.in_proj_qkvbfg_a(hidden_states)[0]
    if not proj.is_contiguous():
        proj = proj.contiguous()
    y = torch.empty((proj.shape[0], self.local_num_heads * self.head_dim), dtype=proj.dtype, device=proj.device)
    if st[0] == "dec":
        r(proj, w, conv_state, rec_state, st[1], y)
    else:
        r(proj, w, conv_state, rec_state, st[1], y, nacc=st[2], qsl=st[3], tm=st[1].shape[1], raw=st[4])
    return self.o_proj(y)[0]


def _key(self, n, st, conv_state):
    return (n, st[0], tuple(st[1].shape))


def _check(self, orig, hidden_states, positions, w, conv_state, rec_state, st, r, log):
    """vLLM's path on the live states first, then the states restored and the launch run: rel errors."""
    import torch

    slots = st[1]
    live = slots[slots > 0].long().unique()
    if live.numel() == 0:
        return None
    s0 = slots if slots.dim() == 1 else slots[:, 0]
    c_idx = s0[s0 > 0].long()
    c0, r0 = conv_state[c_idx].clone(), rec_state[live].clone()
    dump = os.environ.get("GLM53F_KMID_DUMP") if st[0] == "ver" else None  # diagnostic: every slot's conv state
    if dump:
        all_ = slots.long().clamp_min(0)
        ca0 = conv_state[all_].clone()
    ref = orig(self, hidden_states, positions)
    c_ref, r_ref = conv_state[c_idx].clone(), rec_state[live].clone()
    if dump:
        caref = conv_state[all_].clone()
    conv_state[c_idx], rec_state[live] = c0, r0
    out = _run(self, hidden_states, w, conv_state, rec_state, st, r)
    if dump and _rel(conv_state[c_idx], c_ref) > 0 and _R.setdefault("dumps", 0) < 4:
        _R["dumps"] += 1
        os.makedirs(dump, exist_ok=True)
        torch.save({"slots": slots.cpu(), "nacc": st[2].cpu(), "qsl": st[3].cpu(), "before": ca0.cpu(),
                    "ref": caref.cpu(), "ours": conv_state[all_].cpu(), "prefix": getattr(self, "prefix", "?"),
                    "positions": positions.cpu()},
                   os.path.join(dump, f"kmid-{os.getpid()}-{_R['dumps']}.pt"))
    if st[0] == "dec":
        rows = (slots > 0).nonzero().flatten()
    else:
        q = st[3].tolist()
        rows = torch.tensor([t for i in range(slots.shape[0]) if int(slots[i, 0]) > 0 for t in range(q[i], q[i + 1])],
                            device=out.device, dtype=torch.long)
    e = _rel(out[rows], ref[rows])
    log.info("glm53flash KMID check %s %s M=%d live rows %d: out rel %.3e, conv rel %.3e, state rel %.3e, nan %s",
             getattr(self, "prefix", "?"), st[0], hidden_states.shape[0], rows.numel(), e,
             _rel(conv_state[c_idx], c_ref), _rel(rec_state[live], r_ref), bool(torch.isnan(out).any().item()))
    if not e < 2e-2:
        log.error("glm53flash KMID check: out rel err above 2e-2 (%s)", getattr(self, "prefix", "?"))
    if st[0] == "ver" and _rel(conv_state[c_idx], c_ref) > 0:  # conv states are copies: any difference is a semantic one
        log.warning("glm53flash KMID check %s: conv state differs; slots %s nacc %s qsl %s", getattr(self, "prefix", "?"),
                    slots.tolist(), st[2].tolist(), st[3].tolist())
    return out


def install(log) -> None:
    import importlib
    import inspect

    import torch

    from .. import _tm

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    orig = A.forward
    if getattr(orig, "_glm53f_kmid", False):
        return
    _R["check"] = int(os.environ.get("GLM53F_KMID_CHECK", "0"))
    _R["min"] = int(os.environ.get("GLM53F_KMID_MIN", "16"))
    _R["max"] = int(os.environ.get("GLM53F_KMID_MAX", "128"))
    _R["vmax"] = int(os.environ.get("GLM53F_KMID_VMAX", "256"))
    _R["spec"] = os.environ.get("GLM53F_KDA_SPEC", "0") == "1"
    if not _R["spec"]:
        log.warning("glm53flash KMID: GLM53F_KDA_SPEC is off: verify steps keep vLLM's path (slot conventions differ)")

    def forward(self, hidden_states, positions):
        n = hidden_states.shape[0]
        if hidden_states.dim() != 2 or _tm.get("pending") is not None or n > max(_R["max"], _R["vmax"]):
            return orig(self, hidden_states, positions)
        st = _step(self, n)
        if st is None:
            return orig(self, hidden_states, positions)
        lw = _layer(self, log)
        if lw is False:
            return orig(self, hidden_states, positions)
        w, conv_state, rec_state = lw
        if st[0] == "ver":   # the drafts' inputs where kda_spec.py keeps them (prefix caching: the page padding)
            from ..kda_spec import raw_off

            raw = raw_off(rec_state, self.local_num_heads, 64)
            if raw is None:
                return _no(self, "prefix caching without room for the drafts' inputs", log) \
                    or orig(self, hidden_states, positions)
            st = st + (raw,)
        if st[0] == "ver" and conv_state.shape[1] < 2 + st[1].shape[1]:
            return _no(self, f"conv state {tuple(conv_state.shape)} too narrow for {st[1].shape[1]} tokens", log) \
                or orig(self, hidden_states, positions)
        r = _runner(self)
        key = _key(self, n, st, conv_state)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and key not in _R["built"]:
            _count(f"fallback_capture_{st[0]}_{n}", log)
            return orig(self, hidden_states, positions)
        out = None
        if not capturing and key not in _R["built"]:
            t0 = time.perf_counter()
            out = _run(self, hidden_states, w, conv_state, rec_state, st, r)
            torch.cuda.synchronize()
            _R["built"].add(key)
            log.info("glm53flash KMID: %s %d rows (slots %s) built in %.1f s", st[0], n, tuple(st[1].shape),
                     time.perf_counter() - t0)
        elif not capturing and _R["check"] > 0:
            out = _check(self, orig, hidden_states, positions, w, conv_state, rec_state, st, r, log)
            if out is not None:
                _R["check"] -= 1
        if out is None:
            out = _run(self, hidden_states, w, conv_state, rec_state, st, r)
        _count(f"{'capture' if capturing else 'eager'}_{st[0]}", log)
        return out

    forward._glm53f_kmid = True
    forward._glm53f_src = getattr(orig, "_glm53f_src", None) or inspect.getsource(orig)
    A.forward = forward
    log.info("glm53flash: KDA middle as one launch: decode %d..%d rows, verify <= %d rows (GLM53F_KMID; check %d)",
             _R["min"], _R["max"], _R["vmax"], _R["check"])
