"""GLM53F_KDA_SPEC=1: the KDA recurrence of speculative-decoding (MTP) verify steps with one state store per step
instead of one per token.

vLLM's kernel (`fused_recurrent_kda` with `num_accepted_tokens`) gives each sequence 1 + num_spec state slots: it
reads the state after the last accepted token of the previous step (slot `num_accepted - 1`) and stores the state
after every token of this step into slots 0, 1, ...: one state read and 1 + num_spec state writes per sequence and
layer (64 heads x 64 KB in fp32). Only one of the stored states is ever read again.

Here: store the state after token 0 (the verified token, always kept) into slot 0, and the draft tokens' raw inputs
(k, v, gate logits, beta logit, bf16) into the slots vLLM would have stored their states in (slot t for draft t;
~2 % of a slot). The next step loads slot 0, replays the accepted drafts from slots 1 .. num_accepted - 1 (the
arithmetic of the verify step), then runs its own tokens. The state's rows (V) evolve independently, so programs
split V into blocks of BV rows; each program keeps its own copy of k / g / beta in the slot and only ever touches
its own region, so the replay's reads and this step's writes never race across programs. With warps=1 the fp32
results are bitwise those of vLLM's kernel; with more warps the row sums run in another order (~1e-5).

Assumes, as vLLM's kernel does: a request keeps its state slots across steps, its first verify step has
num_accepted = 1, and nothing but this kernel reads slots 1 .. num_spec (vLLM's non-spec path reads slot 0; after an
accepted draft, both vLLM's kernel and this one leave the state after token 0 in slot 0).

With prefix caching (vLLM's mamba "align" mode) the last two don't hold: at a block boundary vLLM copies the state
of slot `num_accepted - 1` (before a step) or of the slot at the block-aligned token (after one) into another block.
There the drafts' inputs go into the page padding after the state (`raw_off`, the state's own bytes stay a state),
and kda_spec_pc.py does those copies with the replay (vLLM's copies alone would move a draft slot's inputs as a
state). No room in the padding: vLLM's kernel.
"""

import os

import torch
import triton
import triton.language as tl

MOD = "vllm.models.glm5next.common.kda"
stats = {"ours": 0, "vllm": 0}
BV, NW = int(os.environ.get("GLM53F_KDA_SPEC_BV", "64")), int(os.environ.get("GLM53F_KDA_SPEC_NW", "2"))
VER = int(os.environ.get("GLM53F_KDA_SPEC_V", "1"))     # 2: all inputs loaded up front (_kda_spec2); 3: kspec.hip


@triton.jit(do_not_specialize=["N"])
def _kda_spec(q, k, v, g, beta, o, h, ha, r0, idx, nacc, cu, a_log, g_bias, scale, N, s_slot, a_slot, s_idx, sq, sk, sv,
              sg, sb, so, H: tl.constexpr, K: tl.constexpr, BV: tl.constexpr, LB: tl.constexpr):
    i_n = tl.program_id(0) // H
    i_h = tl.program_id(0) % H
    i_v = tl.program_id(1)
    bos = tl.load(cu + i_n).to(tl.int64)
    T = tl.load(cu + i_n + 1).to(tl.int64) - bos
    if T == 0:
        return
    slot = tl.load(idx + i_n * s_idx).to(tl.int64)
    if slot <= 0:
        return
    r = tl.arange(0, K)
    rv0 = i_v * BV + tl.arange(0, BV)
    A = tl.exp(tl.load(a_log + i_h).to(tl.float32))
    gb = tl.load(g_bias + i_h * K + r).to(tl.float32)
    p_h = h + slot * s_slot + i_h * K * K + rv0[:, None] * K + r[None, :]    # [BV, K]
    b_h = tl.load(p_h).to(tl.float32)
    o_a = i_h * (K + (K // BV) * (2 * K + 1))      # a draft's region in its slot (bf16): v, then k / g / beta per block
    o_kgb = K + i_v * (2 * K + 1)
    n_acc = tl.load(nacc + i_n).to(tl.int64)
    for j in range(1, n_acc):                           # replay the previous step's accepted drafts
        pa = ha + r0 + tl.load(idx + i_n * s_idx + j).to(tl.int64) * a_slot + o_a
        b_v = tl.load(pa + rv0).to(tl.float32)
        b_k = tl.load(pa + o_kgb + r).to(tl.float32)
        b_g = tl.load(pa + o_kgb + K + r).to(tl.float32)
        b_b = tl.load(pa + o_kgb + 2 * K).to(tl.float32)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_g = LB / (1.0 + tl.exp(-(A * (b_g + gb))))
        b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= tl.sigmoid(b_b)
        b_h += b_v[:, None] * b_k[None, :]
    for t in range(0, T):
        tok = bos + t
        rq = tl.load(q + tok * sq + i_h * K + r)
        rk = tl.load(k + tok * sk + i_h * K + r)
        rv = tl.load(v + tok * sv + i_h * K + rv0)
        rg = tl.load(g + tok * sg + i_h * K + r)
        rb = tl.load(beta + tok * sb + i_h)
        b_q = rq.to(tl.float32)
        b_k = rk.to(tl.float32)
        b_v = rv.to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_g = LB / (1.0 + tl.exp(-(A * (rg.to(tl.float32) + gb))))
        b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= tl.sigmoid(rb.to(tl.float32))
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + tok * so + i_h * K + rv0, b_o.to(o.dtype.element_ty))
        if t == 0:
            tl.store(p_h, b_h.to(p_h.dtype.element_ty))
        else:
            pa = ha + r0 + tl.load(idx + i_n * s_idx + t).to(tl.int64) * a_slot + o_a
            tl.store(pa + rv0, rv.to(tl.bfloat16))
            tl.store(pa + o_kgb + r, rk.to(tl.bfloat16))
            tl.store(pa + o_kgb + K + r, rg.to(tl.bfloat16))
            tl.store(pa + o_kgb + 2 * K, rb.to(tl.bfloat16))


@triton.jit(do_not_specialize=["N"])
def _kda_spec2(q, k, v, g, beta, o, h, ha, r0, idx, nacc, cu, a_log, g_bias, scale, N, s_slot, a_slot, s_idx, sq, sk, sv,
               sg, sb, so, H: tl.constexpr, K: tl.constexpr, BV: tl.constexpr, LB: tl.constexpr, TM: tl.constexpr):
    """_kda_spec with every input of the step loaded up front (the replayed drafts' and this step's tokens, TM rows
    each, TM >= the slots per request): the serial token chain doesn't wait on a global load per token."""
    i_n = tl.program_id(0) // H
    i_h = tl.program_id(0) % H
    i_v = tl.program_id(1)
    bos = tl.load(cu + i_n).to(tl.int64)
    T = tl.load(cu + i_n + 1).to(tl.int64) - bos
    if T == 0:
        return
    slot = tl.load(idx + i_n * s_idx).to(tl.int64)
    if slot <= 0:
        return
    r = tl.arange(0, K)
    rt = tl.arange(0, TM)
    rv0 = i_v * BV + tl.arange(0, BV)
    A = tl.exp(tl.load(a_log + i_h).to(tl.float32))
    gb = tl.load(g_bias + i_h * K + r).to(tl.float32)
    p_h = h + slot * s_slot + i_h * K * K + rv0[:, None] * K + r[None, :]    # [BV, K]
    o_a = i_h * (K + (K // BV) * (2 * K + 1))
    o_kgb = K + i_v * (2 * K + 1)
    n_acc = tl.load(nacc + i_n).to(tl.int64)
    # replay inputs: rows j = 1 .. n_acc - 1 (row 0 unused)
    mr = (rt >= 1) & (rt < n_acc)
    sl = tl.load(idx + i_n * s_idx + rt, mask=mr, other=0).to(tl.int64)
    pa = ha + r0 + sl * a_slot + o_a                                              # [TM]
    RV = tl.load(pa[:, None] + rv0[None, :], mask=mr[:, None], other=0.).to(tl.float32)
    RK = tl.load(pa[:, None] + o_kgb + r[None, :], mask=mr[:, None], other=0.).to(tl.float32)
    RG = tl.load(pa[:, None] + o_kgb + K + r[None, :], mask=mr[:, None], other=0.).to(tl.float32)
    RB = tl.load(pa + o_kgb + 2 * K, mask=mr, other=0.).to(tl.float32)
    # this step's tokens
    mt = rt < T
    tok = bos + rt
    QQ = tl.load(q + tok[:, None] * sq + i_h * K + r[None, :], mask=mt[:, None], other=0.)
    KK = tl.load(k + tok[:, None] * sk + i_h * K + r[None, :], mask=mt[:, None], other=0.)
    VV = tl.load(v + tok[:, None] * sv + i_h * K + rv0[None, :], mask=mt[:, None], other=0.)
    GG = tl.load(g + tok[:, None] * sg + i_h * K + r[None, :], mask=mt[:, None], other=0.)
    BB = tl.load(beta + tok * sb + i_h, mask=mt, other=0.)
    b_h = tl.load(p_h).to(tl.float32)
    for j in range(1, n_acc):                           # replay the previous step's accepted drafts
        sel = (rt == j)[:, None]
        b_v = tl.sum(tl.where(sel, RV, 0.), 0)
        b_k = tl.sum(tl.where(sel, RK, 0.), 0)
        b_g = tl.sum(tl.where(sel, RG, 0.), 0)
        b_b = tl.sum(tl.where(rt == j, RB, 0.), 0)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_g = LB / (1.0 + tl.exp(-(A * (b_g + gb))))
        b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= tl.sigmoid(b_b)
        b_h += b_v[:, None] * b_k[None, :]
    for t in range(0, T):
        sel = (rt == t)[:, None]
        b_q = tl.sum(tl.where(sel, QQ.to(tl.float32), 0.), 0)
        x_k = tl.sum(tl.where(sel, KK.to(tl.float32), 0.), 0)
        x_v = tl.sum(tl.where(sel, VV.to(tl.float32), 0.), 0)
        x_g = tl.sum(tl.where(sel, GG.to(tl.float32), 0.), 0)
        x_b = tl.sum(tl.where(rt == t, BB.to(tl.float32), 0.), 0)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = x_k / tl.sqrt(tl.sum(x_k * x_k) + 1e-6)
        b_g = LB / (1.0 + tl.exp(-(A * (x_g + gb))))
        b_h *= tl.exp(b_g[None, :])
        b_v = x_v - tl.sum(b_h * b_k[None, :], 1)
        b_v *= tl.sigmoid(x_b)
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + (bos + t) * so + i_h * K + rv0, b_o.to(o.dtype.element_ty))
        if t == 0:
            tl.store(p_h, b_h.to(p_h.dtype.element_ty))
        else:                                           # the draft's raw inputs (exact: bf16 -> fp32 -> bf16)
            pd = ha + r0 + tl.load(idx + i_n * s_idx + t).to(tl.int64) * a_slot + o_a
            tl.store(pd + rv0, x_v.to(tl.bfloat16))
            tl.store(pd + o_kgb + r, x_k.to(tl.bfloat16))
            tl.store(pd + o_kgb + K + r, x_g.to(tl.bfloat16))
            tl.store(pd + o_kgb + 2 * K, x_b.to(tl.bfloat16))


_OFF = {}


def raw_off(state, H, bv):
    """bf16 elements from a state slot's start to its draft inputs: 0 without prefix caching (the slot itself); with
    it the padding after the state in the layer's page region (vLLM pads each layer's mamba page to the attention
    page, `mamba_page_size_padded`; a block's page holds a whole group of layers, each region conv state then this
    state), None without room (or the layout isn't conv-then-state)."""
    from . import kda_spec_pc

    if not kda_spec_pc.PC["on"]:
        return 0
    if not kda_spec_pc.PC["ok"]:
        return None
    key = (state.data_ptr(), state.stride(0), H, bv)
    if key not in _OFF:
        el = state.element_size()
        inner = state[0].numel() * el
        need = H * (128 + (128 // bv) * (2 * 128 + 1)) * 2
        conv = kda_spec_pc.conv_of(state)
        pp = kda_spec_pc.PC["cfg"].cache_config.mamba_page_size_padded if kda_spec_pc.PC["cfg"] else None
        room = None
        if conv is not None and pp and conv.data_ptr() < state.data_ptr():
            room = conv.data_ptr() + pp - (state.data_ptr() + inner)
        _OFF[key] = inner // 2 if room is not None and room >= need else None
        if _LOG:
            _LOG[0].info("glm53flash: KDA spec with prefix caching: layer page %s B, state at +%s + %d B, padding %s B, "
                         "draft inputs %d B -> %s", pp, None if conv is None else state.data_ptr() - conv.data_ptr(),
                         inner, room, need, "in the padding" if _OFF[key] is not None else "NO ROOM: vLLM's kernel")
    return _OFF[key]


_LOG = []


def _tstride(x):
    """token stride of a [1, T, H, D] / [1, T, H] tensor whose per-token block is dense"""
    st = x.stride()
    assert st[-1] == 1 and (x.dim() == 3 or st[2] == x.shape[3]), (x.shape, st)
    return st[1]


def spec_supported(q, k, v, g, beta, state, idx, nacc, cu, compute_gate, sigmoid_beta, lb, a_log, g_bias, out):
    return (nacc is not None and idx is not None and idx.dim() == 2 and idx.stride(1) == 1 and cu is not None
            and compute_gate and sigmoid_beta and lb is not None and a_log is not None and g_bias is not None
            and q.shape[0] == 1 and q.shape[-1] == 128 and v.shape[-1] == 128 and k.shape[2] == v.shape[2]
            and state is not None and state.dim() == 4 and state.shape[-1] == 128 and state.shape[-2] == 128
            and state.dtype in (torch.float32, torch.bfloat16) and state[0].is_contiguous() and beta.dim() == 3
            and q.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and beta.dtype == torch.bfloat16
            and (out is None or out.is_contiguous()))


def kda_spec(q, k, v, g, beta, scale, state, idx, nacc, cu, a_log, g_bias, lb, out=None, bv=None, nw=None, ver=None,
             r=None, ks=None, r0=0):
    """r0: the draft inputs' offset in a slot, bf16 elements (raw_off)"""
    bv, nw, ver = bv or BV, nw or NW, ver or VER
    if ver == 3:                                      # kernels/kspec.hip (r / ks: rows per lane group, lanes per row)
        from .kernels import kspec
        if kspec.supported(state, idx, nacc, cu):
            ha = state.view(torch.bfloat16)
            o = out if out is not None else torch.empty(k.shape, dtype=k.dtype, device=k.device)
            g = g.contiguous()
            st = (state.stride(0), ha.stride(0), idx.stride(0), _tstride(q), _tstride(k), _tstride(v), _tstride(g),
                  _tstride(beta), _tstride(o))
            kspec.kda_spec3(q, k, v, g, beta, o, state, idx, nacc, cu, a_log.reshape(-1), g_bias.reshape(-1), scale,
                            lb, st, r=r, ks=ks, r0=r0)
            return o, state
        ver, bv = 1, 64                               # v1 with the same slot layout (BV 64)
    H = k.shape[2]
    N = cu.numel() - 1
    ha = state.view(torch.bfloat16)                   # the draft slots as bf16
    o = out if out is not None else torch.empty(k.shape, dtype=k.dtype, device=k.device)
    g = g.contiguous()
    args = (q, k, v, g, beta, o, state, ha, r0, idx, nacc, cu, a_log.reshape(-1), g_bias.reshape(-1), float(scale), N,
            state.stride(0), ha.stride(0), idx.stride(0), _tstride(q), _tstride(k), _tstride(v), _tstride(g),
            _tstride(beta), _tstride(o))
    if ver == 2:                                      # a request verifies <= its slot count of tokens
        _kda_spec2[(N * H, 128 // bv)](*args, H=H, K=128, BV=bv, LB=float(lb), TM=triton.next_power_of_2(idx.shape[1]),
                                       num_warps=nw)
    else:
        _kda_spec[(N * H, 128 // bv)](*args, H=H, K=128, BV=bv, LB=float(lb), num_warps=nw)
    return o, state


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        m = importlib.import_module(MOD)
        src = inspect.getsource(m)
        ok = "num_accepted_tokens=num_accepted_tokens" in src and "ssm_state_indices=spec_state_indices_tensor" in src
        params = tuple(inspect.signature(m.fused_recurrent_kda).parameters)
        ok = ok and params[:4] == ("q", "k", "v", "g") and "num_accepted_tokens" in params
        if not ok:
            log.error("glm53flash: GLM's spec-decode KDA call or fused_recurrent_kda changed")
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KDA spec hook internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    from . import kda_spec_pc

    m = importlib.import_module(MOD)
    orig = m.fused_recurrent_kda
    if getattr(orig, "_glm53f", False):
        return
    _LOG[:] = [log]
    kda_spec_pc.install(log)

    def fused_recurrent_kda(q, k, v, g, beta=None, scale=None, initial_state=None, inplace_final_state=True,
                            use_qk_l2norm_in_kernel=True, cu_seqlens=None, ssm_state_indices=None,
                            num_accepted_tokens=None, out=None, sigmoid_beta=False, a_log=None, g_bias=None,
                            compute_gate=False, lower_bound=-5.0, **kwargs):
        if (inplace_final_state and use_qk_l2norm_in_kernel and not kwargs
                and spec_supported(q, k, v, g, beta, initial_state, ssm_state_indices, num_accepted_tokens,
                                   cu_seqlens, compute_gate, sigmoid_beta, lower_bound, a_log, g_bias, out)
                and (r0 := raw_off(initial_state, k.shape[2], 64 if VER == 3 else BV)) is not None):
            stats["ours"] += 1
            if stats["ours"] == 1:
                log.info("glm53flash: first KDA verify step on our kernel (state %s, %d seqs x %d slots)",
                         initial_state.dtype, ssm_state_indices.shape[0], ssm_state_indices.shape[1])
            return kda_spec(q, k, v, g, beta, k.shape[-1] ** -0.5 if scale is None else scale, initial_state,
                            ssm_state_indices, num_accepted_tokens, cu_seqlens, a_log, g_bias, lower_bound, out,
                            r0=r0)
        stats["vllm"] += 1
        return orig(q, k, v, g, beta=beta, scale=scale, initial_state=initial_state,
                    inplace_final_state=inplace_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices,
                    num_accepted_tokens=num_accepted_tokens, out=out, sigmoid_beta=sigmoid_beta, a_log=a_log,
                    g_bias=g_bias, compute_gate=compute_gate, lower_bound=lower_bound, **kwargs)

    fused_recurrent_kda._glm53f = True
    m.fused_recurrent_kda = fused_recurrent_kda
    log.info("glm53flash: KDA spec-decode recurrence with one state store per step (v%d, BV %d, warps %d)", VER, BV, NW)
