# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sparse indexer's decode step as one persistent launch (mlamono IDX). 256 CTAs x 512 threads, one a CU.

Stage 1, every CTA (`gemv`): wq_b (q_c [M, 1536] -> iq [M, 4096] bf16; a wave two whole rows, VALU dot2) and the
x-side rows (x [M, 4096] -> k 128 bf16 | head gate 32 f32 | kpool gate score 128 bf16: a wave one whole row, the
first 288 waves in w * 256 + b order), all published as tagged pairs.

Stage 2, per row r on the CTAs of one XCD (`row_stage`; member j of the row's G):
- every member: the row's 32 heads of iq -> Hadamard-128 (the stock fp32 butterfly order) -> bf16 -> ue8m0 fp8
  (`fwht128_quant_fp8`), the head weights gate * q_scale / 64; q as bf16 (exact fp8 values) in LDS;
- member 0, wave 0 first: k LayerNorm (fp32), the tail-ring stash of k / score, and on a pool's last token the
  pool (softmax(score + ape)-weighted k -> Hadamard -> ue8m0 fp8) into the K cache
  (`_kpool_decode_update_batched_kernel`);
- logits of 16-pool tiles, tile t on member (T - 1 - t) mod G (member 0 holds the newest pool): bf16 MFMA of q
  (exact) x the cached fp8 K (exact as bf16), relu, x head weight, summed over heads, x the pool's scale;
- member 0 once the row's members are done: top-512 pools (4 radix passes of 8 bits, ties taken in pool order),
  the token indices as `expand_pools_and_append_tail` writes them (`topk_indices_buffer` row), fitted to 2048
  (`fit_kpool_indices_to_aiter`) and converted to KV slots (`triton_convert_req_index_to_global_index`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    memrealtime,
    CM_NT,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    fp8_pack4,
    lane_gather,
    lanes_below,
    mfma_bf16,
    popcount,
    rsrc,
    traced,
    uniform,
    xred,
    xshfl,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, WAVES
from vllm.models.deepseek_v41.amd.mono.common.sync import _spin

from .shape import FP8_MAX, HIDDEN, ID, IH, IQ, KPOOL, QLORA, SELK, TOPK, XCDS, XS, XS_G, XS_K, IdxBuild

EPOCH_MARKS = 4
EPOCH_WORDS = EPOCH_MARKS + BLOCKS
NR = 0x7FFFFF00
HAD = 0.08838834764831845  # 1 / sqrt(128)
INV448 = 1.0 / FP8_MAX
LN_EPS = 1e-6

ARGS64 = ("qc", "x", "wqb", "wxs", "knw", "knb", "ape", "kc", "tail", "pos", "kslot", "tslot", "dseq", "dbt",
          "topk", "req", "mbt", "indptr", "kvind", "scratch", "epoch", "dbg", "tl")
TL_STAGES = ("start", "gemv", "q", "kpool", "logits", "flags", "radix", "select", "out", "qpoll", "keys", "minmax",
             "pass1", "pass2", "pass3", "end")
TL_COLS = len(TL_STAGES)
ARGS32 = ("qc_s", "dbt_s", "topk_s", "topk_w", "mbt_s", "mbt_cols", "kv_bs", "kv_rows", "tail_s0", "tail_s1")

# LDS words (f32 array `w`) and ints (i32 array `h`)
W_QB = 0  # q bf16 [32 heads][128] = 2048 words
W_WS = 2048  # head weights [32]
W_RED = 2112  # GEMV partials [8 waves][64 lanes][4]: wq_b
W_RED2 = W_RED + 2048  # x-side
W_NEWK = W_RED2 + 2048  # the pool kpool completed this step: 32 fp8 words, its scale, a flag
W_KEYS = W_NEWK + 64  # the leader's logits as sortable ints (n <= NKMAX)
NKMAX = 16384
W_WORDS = W_KEYS + NKMAX
HCOPY = 16  # histogram copies (lane % 16): a hot bin costs a 4-way, not a 64-way, LDS atomic conflict
HPAD = 257  # copy stride (words): the copies of a bin sit in different banks
H_HIST = 0  # [16 copies][257]
H_SCN = HCOPY * HPAD  # 8 wave totals (+8 spare)
H_ST = H_SCN + 16  # prefix, mask, krem
H_CNT = H_ST + 16  # [8 waves][4]
H_SEL = H_CNT + 32  # 512 selected pools
H_MBT = H_SEL + SELK  # the row's MLA block table (<= 1024 blocks: 404 at TP4 / 640-token blocks, 672 at TP8 / 384)
MBT_MAX = 1024
TOPK_W_MAX = 2560  # topk_indices_buffer width (2176 here)
H_WORDS = H_MBT + MBT_MAX
XP = 4  # x-side K parts (CTAs a 16-column tile)
XT = XS // 16  # x-side 16-column tiles


def rsrc_m(addr):
    return rsrc(addr, NR)


def ld(r, idx, n=1, cm=0, dt=None):
    v = bo.buffer_load(r, idx, vec_width=n, dtype=dt if dt is not None else T.i32, cache_modifier=cm)
    return fx.Vector(v) if n > 1 else v


def ldi(r, idx, cm=0):
    return fx.Int32(bo.buffer_load(r, idx, vec_width=1, dtype=T.i32, cache_modifier=cm))


def ldf(r, idx, cm=0):
    return fx.Float32(bo.buffer_load(r, idx, vec_width=1, dtype=T.f32, cache_modifier=cm))


def dot2(acc, wa, wb):
    va = fx.Vector.from_elements([wa], fx.Int32).bitcast(fx.BFloat16)
    vb = fx.Vector.from_elements([wb], fx.Int32).bitcast(fx.BFloat16)
    op = rocdl.fdot2_f32_bf16(T.f32, va, vb, fx.Float32(acc).ir_value(), clamp=False)
    return fx.Float32(getattr(op, "result", op))


def fp8x4_f32(w):
    """One dword of four E4M3 bytes -> four f32 (exact)."""
    lo = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), fx.Int32(w), False))
    hi = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), fx.Int32(w), True))
    return [lo[0], lo[1], hi[0], hi[1]]


def clamp8(v):
    return fx.min(fx.max(v, fx.Float32(-FP8_MAX)), fx.Float32(FP8_MAX))


def ue8m0(absmax):
    """`exp2(ceil(log2(absmax / 448)))` as both stock kernels compute it (absmax floored at 1e-4)."""
    a = fx.max(absmax, fx.Float32(1e-4))
    return fmath.exp2(fmath.ceil(fmath.log2(a * fx.Float32(INV448))))


def row_of(key: IdxBuild, bid):
    """CTA bid -> (row, member): the row's G CTAs share bid mod 8 (an XCD)."""
    x = bid % XCDS
    q = bid // XCDS
    rpx = key.rpx
    return x + XCDS * (q % rpx), q // rpx


# ---------------------------------------------------------------- epoch
def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


@traced
def epoch_begin(bid, tid, epoch, ep):
    if tid == 0:
        bo.buffer_store(ep + 1, rsrc(epoch), EPOCH_MARKS + bid, cache_modifier=CM_DEV)


@traced
def epoch_end(bid, tid, epoch, ep):
    if bid == 0:
        if tid < BLOCKS:
            r = rsrc(epoch)

            def load_mark():
                return fx.Int32(
                    bo.buffer_load(r, EPOCH_MARKS + tid, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV)
                )

            _ = _spin(load_mark, lambda v: v != ep + 1)
        gpu.barrier()
        if tid == 0:
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)


@traced
def mark(c, k):
    if const_expr(c["key"].timeline):  # noqa: SIM102
        if c["tid"] == 0:
            t = memrealtime()
            wv = fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32)
            bo.buffer_store(wv, rsrc(c["a"]["tl"]), (c["bid"] * TL_COLS + k) * 2)


def dbg_put(c, name, row, col, v):
    if const_expr(c["key"].debug):
        off, shape = c["dbg_lay"][name]
        bo.buffer_store(fx.Float32(v), c["r_dbg"], off + row * shape[1] + col)


def dbg_puti(c, name, row, col, v):
    if const_expr(c["key"].debug):
        off, shape = c["dbg_lay"][name]
        bo.buffer_store(fx.Int32(v), c["r_dbg"], off + row * shape[1] + col)


# ---------------------------------------------------------------- stage 1: GEMVs
@traced
def gemv(c):
    """wq_b: CTA b the 16 columns 16 b .., its 8 waves 6 K steps of 32 each; x-side: tile b // 4 (b < 72), K part
    b % 4, a wave 4 K steps. bf16 MFMA (weights x tokens; tokens in tiles of 16, the next tile's activations loaded
    under this tile's math), wave partials summed in LDS in wave order."""
    key = c["key"]
    m = key.tokens
    lane, wave, bid, tid = c["lane"], c["wave"], c["bid"], c["tid"]
    put = c["put"]
    kq = QLORA // 2
    kx = HIDDEN // 2
    kof = (lane // 16) * 8
    wrow = bid * 16 + lane % 16
    nq = QLORA // 32 // WAVES  # 6
    wv = [ld(c["r_wqb"], wrow * kq + ((wave * nq + s_) * 32 + kof) // 2, 4, CM_NT) for s_ in range(nq)]
    xt = fx.min(bid // XP, fx.Int32(XT - 1))
    part = bid % XP
    nx = HIDDEN // 32 // XP // WAVES  # 4
    xrow = xt * 16 + lane % 16
    xk0 = part * (HIDDEN // XP) + wave * nx * 32
    wx = [ld(c["r_wxs"], xrow * kx + (xk0 + s_ * 32 + kof) // 2, 4, CM_NT) for s_ in range(nx)]
    ntt = -(-m // 16)

    def acts(tt):
        tok = fx.min(tt * 16 + lane % 16, fx.Int32(m - 1))
        qv = [ld(c["r_qc"], tok * c["a32"]["qc_s"] + ((wave * nq + s_) * 32 + kof) // 2, 4) for s_ in range(nq)]
        xv = [ld(c["r_x"], tok * kx + (xk0 + s_ * 32 + kof) // 2, 4) for s_ in range(nx)]
        return qv, xv

    cur = acts(0)
    for tt in range_constexpr(ntt):
        qv, xv = cur
        if const_expr(tt + 1 < ntt):
            cur = acts(tt + 1)
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for s_ in range_constexpr(nq):
            acc = mfma_bf16(wv[s_].bitcast(fx.BFloat16), qv[s_].bitcast(fx.BFloat16), acc)
        accx = fx.Vector.filled(4, 0.0, fx.Float32)
        for s_ in range_constexpr(nx):
            accx = mfma_bf16(wx[s_].bitcast(fx.BFloat16), xv[s_].bitcast(fx.BFloat16), accx)
        if const_expr(tt > 0):
            gpu.barrier()  # the previous tile's sums are read
        fx.ptr_store(acc, c["lw"] + W_RED + (wave * 64 + lane) * 4)
        fx.ptr_store(accx, c["lw"] + W_RED2 + (wave * 64 + lane) * 4)
        gpu.barrier()
        if tid < 128:  # wq_b: token t % 16, columns 2 (t // 16) + {0, 1}
            t = tid % 16
            cp = tid // 16
            sums = []
            for h in range_constexpr(2):
                col = cp * 2 + h
                src = 16 * (col // 4) + t
                v = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    v = v + fx.ptr_load(c["lw"] + W_RED + (w * 64 + src) * 4 + col % 4)
                sums.append(v)
            if tt * 16 + t < m:
                put(c["iq"], (tt * 16 + t) * (IQ // 2) + bid * 8 + cp, bf16_pair(sums[0], sums[1]))
        elif (tid < 384) & (bid < XP * XT):  # x-side partials: token t % 16, column t // 16
            tq = tid - 128
            t = tq % 16
            col = tq // 16
            src = 16 * (col // 4) + t
            v = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                v = v + fx.ptr_load(c["lw"] + W_RED2 + (w * 64 + src) * 4 + col % 4)
            if tt * 16 + t < m:
                put(c["xs"], (part * m + tt * 16 + t) * XS + xt * 16 + col, v)


def _had_stage(vals, hi_of, partner_of):
    """One butterfly stage: lower element a, upper b -> (a + b, a - b)."""
    out = []
    for e, v in enumerate(vals):
        p = partner_of(e, v)
        hi = hi_of(e)
        if isinstance(hi, bool):
            out.append(p - v if hi else v + p)
        else:
            out.append(hi.select(p - v, v + p))
    return out


@traced
def xs_sum(c, r, col, n2):
    """x-side column(s) col .. col + n2 - 1 of row r: the XP partials summed in part order (f32)."""
    m = c["key"].tokens
    ws = c["poll"]([(c["xs"], (p * m + r) * XS + col, n2) for p in range(XP)])
    out = []
    for e in range_constexpr(n2):
        v = ws[0][e].bitcast(fx.Float32)
        for p in range_constexpr(1, XP):
            v = v + ws[p][e].bitcast(fx.Float32)
        out.append(v)
    return out


@traced
def q_quant(c, r):
    """Waves 0-3: the row's 32 heads (thread t: head t // 8, elements 16 (t % 8) ..): iq -> Hadamard -> bf16 ->
    ue8m0 fp8; q (exact) as bf16 -> LDS, head weights -> LDS."""
    tid = c["tid"]
    h = tid // 8
    sub = tid % 8
    base = r * (IQ // 2) + tid * 8
    m = c["key"].tokens
    ws = c["poll"]([(c["iq"], base + 2 * q, 2) for q in range(4)]
                   + [(c["xs"], (p * m + r) * XS + XS_K + h, 1) for p in range(XP)])
    v = []
    for pr in ws[:4]:
        for w in pr:
            lo, hi = bf2_f32(w)
            v += [lo, hi]
    mark(c, 9)
    gv = ws[4][0].bitcast(fx.Float32)
    for p in range_constexpr(1, XP):
        gv = gv + ws[4 + p][0].bitcast(fx.Float32)
    for s in (1, 2, 4, 8):  # in-lane strides
        v = _had_stage(v, lambda e, s=s: bool(e & s), lambda e, x, s=s, vv=v: vv[e ^ s])
    for s in (16, 32, 64):  # across the head's 8 lanes
        b = s // 16
        hib = (sub & b) != 0
        v = _had_stage(v, lambda e, hib=hib: hib, lambda e, x, b=b: xshfl(x, b))
    v = [bf16_round(x * fx.Float32(HAD)) for x in v]
    am = fmath.absf(v[0])
    for e in range_constexpr(1, 16):
        am = fx.max(am, fmath.absf(v[e]))
    am = butterfly(am, (4, 2, 1), fx.max)
    sc = ue8m0(am)
    rsc = fx.Float32(1.0) / sc  # a power of two: x * rsc == x / sc
    y = [clamp8(x * rsc) for x in v]
    w8 = [fp8_pack4(y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]) for q in range(4)]
    q = []
    for w in w8:
        q += fp8x4_f32(w)
    qb = [bf16_pair(q[2 * e], q[2 * e + 1]) for e in range(8)]
    lp = c["lw"] + W_QB + h * (ID // 2) + sub * 8
    fx.ptr_store(fx.Vector.from_elements(qb[:4], fx.Float32), lp)
    fx.ptr_store(fx.Vector.from_elements(qb[4:], fx.Float32), lp + 4)
    for e in range_constexpr(4):
        dbg_puti(c, "qf8", r, tid * 4 + e, w8[e])
    if sub == 0:
        wsc = gv * sc * fx.Float32(0.015625)  # softmax_scale * n_head^-0.5 = 2^-6
        fx.ptr_store(wsc, c["lw"] + W_WS + h)
        dbg_put(c, "qs", r, h, sc)
        dbg_put(c, "ws", r, h, wsc)


def newest_pool(c, r):
    """The row's newest visible pool and whether this step completes it (every wave: scalar loads).
    Row r (position q) has same-request predecessors this step at rows r - k (k < KPOOL) when req and position
    match (MTP verify rows; none on plain decode). Pool ne - 1 (ne = (q + 1) // KPOOL) ends at E = q - off; it is
    fresh when E == q (this row completes it, K slot valid) or when E is a predecessor's position (and its K slot is
    valid): kpool then builds it into LDS W_NEWK, in the order the batched reference update reaches it."""
    pos = ldi(c["r_pos"], r * 2)
    spos = fx.max(pos, fx.Int32(0))
    req = ldi(c["r_req"], r)
    ne = (spos + 1) // KPOOL
    off = (spos + 1) % KPOOL
    preds = []
    fresh = (off == 0) & (ldi(c["r_kslot"], r * 2) >= 0)
    if const_expr(c["key"].ring > KPOOL):  # a 4-slot ring is one-token decode only: no predecessors
        for k in range_constexpr(1, KPOOL):
            rk = fx.max(r - k, fx.Int32(0))
            pk = (r >= k) & (ldi(c["r_req"], rk) == req) & (ldi(c["r_pos"], rk * 2) == pos - k)
            preds.append(pk)
            fresh = fresh | ((off == k) & pk & (ldi(c["r_kslot"], rk * 2) >= 0))
    fresh = fresh & (pos >= 0) & (ne >= 1)
    return fresh, ne, off, preds


def k_row(c, row, d, nw, nb):
    """Row `row`'s normed k (bf16, dims d, d + 1) and kpool gate score (bf16) from the published x-side sums."""
    k0, k1 = [bf16_round(v) for v in xs_sum(c, row, d, 2)]
    g0, g1 = [bf16_round(v) for v in xs_sum(c, row, XS_K + XS_G + d, 2)]
    mean = butterfly(k0 + k1, (32, 16, 8, 4, 2, 1)) / fx.Float32(ID)
    e0, e1 = k0 - mean, k1 - mean
    var = butterfly(e0 * e0 + e1 * e1, (32, 16, 8, 4, 2, 1)) / fx.Float32(ID)
    rstd = fmath.rsqrt(var + fx.Float32(LN_EPS))
    kn0 = bf16_round(fmath.fma(e0 * rstd, nw[0], nb[0]))
    kn1 = bf16_round(fmath.fma(e1 * rstd, nw[1], nb[1]))
    return (kn0, kn1), (g0, g1)


@traced
def kpool(c, r):
    """Member 0, wave 4: k LayerNorm, the tail-ring stash, the newest pool if this step completes it (`newest_pool`)
    -> LDS (and the K cache when this row completes it). Lane l: dims 2l, 2l+1. A pool token from this step comes
    from its row's x-side sums (`k_row`, bitwise what that row stashes), an older one from the ring."""
    key = c["key"]
    lane = c["lane"]
    d = lane * 2
    # everything that does not wait for the GEMVs first: the row's slots, the norm / ape params, the ring
    pos = ldi(c["r_pos"], r * 2)  # int64 positions: the low word
    ts = ldi(c["r_tslot"], r * 2)  # int64 slot mappings: the low word
    ks = ldi(c["r_kslot"], r * 2)
    nw = ld(c["r_knw"], d, 2, dt=T.f32)
    nb = ld(c["r_knb"], d, 2, dt=T.f32)
    ape = [ld(c["r_ape"], ps * ID + d, 2, dt=T.f32) for ps in range(KPOOL)]
    ring = key.ring
    spos = fx.max(pos, fx.Int32(0))
    blk = fx.max(ts, fx.Int32(0)) // ring
    s1 = c["a32"]["tail_s1"]
    rt = rsrc_m(c["a"]["tail"] + fx.Int64(uniform(blk)) * fx.Int64(c["a32"]["tail_s0"]) * fx.Int64(2))
    fresh, ne, off, preds = c["newest"]
    start = fx.max(ne * KPOOL - KPOOL, fx.Int32(0))  # the newest pool's first position
    ring_k = [ldi(rt, (((start + ps) % ring) * ID + d) // 2) for ps in range(KPOOL)]
    ring_s = [ldi(rt, (s1 + ((start + ps) % ring) * ID + d) // 2) for ps in range(KPOOL)]
    (kn0, kn1), (g0, g1) = k_row(c, r, d, nw, nb)
    pk = [k_row(c, fx.max(r - k, fx.Int32(0)), d, nw, nb) for k in range(1, KPOOL)] if preds else []
    dbg_put(c, "kn", r, d, kn0)
    dbg_put(c, "kn", r, d + 1, kn1)
    if fresh:
        k_s = []
        sc_s = []
        for ps in range_constexpr(KPOOL):
            dq = off + (KPOOL - 1 - ps)  # rows back from this one
            kv = list(bf2_f32(ring_k[ps]))
            sv = list(bf2_f32(ring_s[ps]))
            for k in range_constexpr(1, len(preds) + 1):
                use = (dq == k) & preds[k - 1]
                kv = [use.select(pk[k - 1][0][e], kv[e]) for e in range(2)]
                sv = [use.select(pk[k - 1][1][e], sv[e]) for e in range(2)]
            own = dq == 0
            kv = [own.select(v, kv[e]) for e, v in enumerate((kn0, kn1))]
            sv = [own.select(v, sv[e]) for e, v in enumerate((g0, g1))]
            k_s.append(kv)
            sc_s.append(sv)
        outs = []
        for e in range_constexpr(2):
            sc = [sc_s[ps][e] + ape[ps][e] for ps in range(KPOOL)]
            mx = sc[0]
            for ps in range_constexpr(1, KPOOL):
                mx = fx.max(mx, sc[ps])
            acc = fx.Float32(0.0)
            den = fx.Float32(0.0)
            for ps in range_constexpr(KPOOL):
                pr = fmath.exp(sc[ps] - mx)
                den = den + pr
                acc = fmath.fma(k_s[ps][e], pr, acc)
            outs.append(bf16_round(acc / den))
        a, b = outs
        a, b = a + b, a - b  # stride 1: in-lane
        for s in (2, 4, 8, 16, 32, 64):
            o = s // 2
            hib = (lane & o) != 0
            pa, pb = xshfl(a, o), xshfl(b, o)
            a = hib.select(pa - a, a + pa)
            b = hib.select(pb - b, b + pb)
        a = bf16_round(a * fx.Float32(HAD))
        b = bf16_round(b * fx.Float32(HAD))
        am = butterfly(fx.max(fmath.absf(a), fmath.absf(b)), (32, 16, 8, 4, 2, 1), fx.max)
        sc = ue8m0(am)
        rsc = fx.Float32(1.0) / sc
        qa, qb = clamp8(a * rsc), clamp8(b * rsc)
        w2 = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, qa, qb, fx.Int32(0), False)) & fx.Int32(0xFFFF)
        wp = xshfl(w2, 1)
        word = w2 | (wp << 16)
        own_ = off == 0  # this row completes the pool: it also writes the K cache
        page = uniform(fx.max(ks, fx.Int32(0)) // key.page)
        tin = fx.max(ks, fx.Int32(0)) % key.page
        rk = rsrc_m(c["a"]["kc"] + fx.Int64(page) * fx.Int64(key.page_bytes))
        boff = (tin // 16) * 16 * ID + (d // 16) * 256 + (tin % 16) * 16 + d % 16
        if lane % 2 == 0:
            if own_:
                bo.buffer_store(word, rk, boff // 4, cache_modifier=CM_DEV)
            fx.ptr_store(word.bitcast(fx.Float32), c["lw"] + W_NEWK + lane // 2)
        if lane == 0:
            if own_:
                bo.buffer_store(sc, rk, (key.page * ID + tin * 4) // 4, cache_modifier=CM_DEV)
            fx.ptr_store(sc, c["lw"] + W_NEWK + 32)
    if (pos >= 0) & (ts >= 0):
        ph = spos % ring
        bo.buffer_store(bf16_pair(kn0, kn1), rt, (ph * ID + d) // 2)
        bo.buffer_store(bf16_pair(g0, g1), rt, (s1 + ph * ID + d) // 2)


def tile_loads(c, r, n, t):
    """Tile t's K operand words (4 x 2 dwords a lane) and pool scale (any t >= 0: clamped into the row)."""
    key = c["key"]
    lane = c["lane"]
    p = t * 16 + lane % 16
    pp = fx.max(fx.min(p, n - 1), fx.Int32(0))
    page = uniform(ldi(c["r_dbt"], r * c["a32"]["dbt_s"] + (fx.max(t, fx.Int32(0)) * 16) // key.page))
    rk = rsrc_m(c["a"]["kc"] + fx.Int64(page) * fx.Int64(key.page_bytes))
    tin = pp % key.page
    base = (tin // 16) * 16 * ID + (tin % 16) * 16
    kws = [ld(rk, (base + ((ks * 32 + (lane // 16) * 8) // 16) * 256 + (lane // 16) % 2 * 8) // 4, 2, CM_DEV)
           for ks in range(4)]
    scale = ldf(rk, (key.page * ID + tin * 4) // 4, CM_DEV)
    return kws, scale


def q_operands(c):
    lane = c["lane"]
    a_ops = [
        [
            fx.Vector(
                fx.ptr_load(
                    c["lw"] + W_QB + (hb * 16 + lane % 16) * (ID // 2) + (ks * 32 + (lane // 16) * 8) // 2,
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
            ).bitcast(fx.BFloat16)
            for ks in range(4)
        ]
        for hb in range(2)
    ]
    wsv = [[fx.ptr_load(c["lw"] + W_WS + hb * 16 + 4 * (lane // 16) + e) for e in range(4)] for hb in range(2)]
    return a_ops, wsv


@traced
def tile_logits(c, r, n, t, loads, ops):
    key = c["key"]
    lane = c["lane"]
    kws, scale = loads
    a_ops, wsv = ops
    p = t * 16 + lane % 16
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    bops = []
    for ks in range_constexpr(4):
        f = fp8x4_f32(kws[ks][0]) + fp8x4_f32(kws[ks][1])
        bops.append(fx.Vector.from_elements(f, fx.Float32).to(fx.BFloat16))
    for hb in range_constexpr(2):
        for ks in range_constexpr(4):
            accs[hb] = mfma_bf16(a_ops[hb][ks], bops[ks], accs[hb])
    s = fx.Float32(0.0)
    for hb in range_constexpr(2):
        for e in range_constexpr(4):
            s = s + fx.max(accs[hb][e], fx.Float32(0.0)) * wsv[hb][e]
    s = xred(s, 16, lambda a_, b_: a_ + b_)
    s = xred(s, 32, lambda a_, b_: a_ + b_)
    if (lane < 16) & (p < n):
        c["put"](c["lgp"], r * key.max_pool + p, s * scale)


@traced
def logits(c, r, j, n, first):
    """This member's 16-pool tiles: tile t = T - 1 - j - G i, i = wave, wave + 8, ...; the first one's loads
    (`first`, issued before the q stage) unless this is member 0's wave 0 (the newest pool, just written)."""
    key = c["key"]
    wave = c["wave"]
    G = key.group
    nt = (n + 15) // 16
    ops = q_operands(c)
    t0 = nt - 1 - j - G * wave
    if t0 >= 0:
        kws, scale = first
        if (j == 0) & (wave == 0):  # the newest pool, completed this step: from kpool through LDS
            lane = c["lane"]
            fresh_ = (t0 * 16 + lane % 16 == c["newest"][1] - 1) & c["newest"][0]
            nk = [[fx.ptr_load(c["lw"] + W_NEWK + (ks * 32 + (lane // 16) * 8) // 4 + h).bitcast(fx.Int32)
                   for h in range(2)] for ks in range(4)]
            kws = [fx.Vector.from_elements([fresh_.select(nk[ks][h], kws[ks][h]) for h in range(2)], fx.Int32)
                   for ks in range(4)]
            scale = fresh_.select(fx.ptr_load(c["lw"] + W_NEWK + 32), scale)
        tile_logits(c, r, n, t0, (kws, scale), ops)
    i = wave + WAVES
    while nt - 1 - j - G * i >= 0:
        t = nt - 1 - j - G * i
        tile_logits(c, r, n, t, tile_loads(c, r, n, t), ops)
        i = i + WAVES


def _s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def _key(f):
    """f32 -> an int32 whose signed order is the float order (NaN aside)."""
    b = f.bitcast(fx.Int32)
    return (b < 0).select(b ^ fx.Int32(0x7FFFFFFF), b)


def _bits(d):
    """32 - clz(d): the bits below the common prefix of two keys (0 when equal; math.ctlz(0) = 32)."""
    return fx.Int32(32) - fx.Int32(fx.ctlz(fx.Int32(d)))


@traced
def wave_scan(c, x):
    """Inclusive prefix sum over the wave's lanes (ds_bpermute steps)."""
    lane = c["lane"]
    for off in (1, 2, 4, 8, 16, 32):
        up = lane_gather(x, fx.max(lane - off, fx.Int32(0)))
        x = x + (lane >= off).select(up, fx.Int32(0))
    return x


@traced
def cta_scan2(c, x, y):
    """Exclusive prefix sums of (x, y) over the CTA's threads in thread order, and their totals."""
    lane, wave = c["lane"], c["wave"]
    lh = c["lh"]
    ix = wave_scan(c, x)
    iy = wave_scan(c, y)
    if lane == 63:
        fx.ptr_store(ix, lh + H_CNT + wave * 4)
        fx.ptr_store(iy, lh + H_CNT + wave * 4 + 1)
    gpu.barrier()
    bx = fx.Int32(0)
    by = fx.Int32(0)
    tx = fx.Int32(0)
    ty = fx.Int32(0)
    for w in range_constexpr(WAVES):
        cx = fx.ptr_load(lh + H_CNT + w * 4)
        cy = fx.ptr_load(lh + H_CNT + w * 4 + 1)
        bx = bx + (wave > w).select(cx, fx.Int32(0))
        by = by + (wave > w).select(cy, fx.Int32(0))
        tx = tx + cx
        ty = ty + cy
    return bx + ix - x, by + iy - y, tx, ty


@traced
def topk(c, r, n, in_lds):
    """Top-512 of the row's n logits (n > 512) -> LDS SEL, from the LDS keys (in_lds) or the scratch logits.
    Thread t holds pools t E .. (t + 1) E - 1. Radix select over the bits below the keys' common prefix (min / max:
    the logits of a row share sign and high exponent bits), 8 a pass, then the pools above the threshold in pool
    order and the threshold's ties last (see `outputs`)."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    lh = c["lh"]
    key = c["key"]
    SIGN = fx.Int32(-(1 << 31))

    def skey(v):  # signed-order key of logit v
        if const_expr(in_lds):
            return fx.ptr_load(c["lw"] + W_KEYS + v).bitcast(fx.Int32) ^ SIGN
        return _key(c["poll"]([(c["lgp"], r * key.max_pool + v, 1)])[0][0].bitcast(fx.Float32))

    E = (n + THREADS - 1) // THREADS
    lo = tid * E
    hi = fx.min(lo + E, n)
    mx = fx.Int32(-(1 << 31))
    mn = fx.Int32((1 << 31) - 1)
    for e in range(E):
        v = lo + e
        sk = skey(fx.min(v, n - 1))
        ok = v < hi
        mx = ok.select(fx.max(mx, sk), mx)
        mn = ok.select(fx.min(mn, sk), mn)
    mx = butterfly(mx, (32, 16, 8, 4, 2, 1), fx.max)
    mn = butterfly(mn, (32, 16, 8, 4, 2, 1), fx.min)
    if lane == 0:
        fx.ptr_store(mx, lh + H_SCN + wave)
        fx.ptr_store(mn, lh + H_SCN + 8 + wave)
    gpu.barrier()
    for w in range_constexpr(WAVES):
        mx = fx.max(mx, fx.ptr_load(lh + H_SCN + w))
        mn = fx.min(mn, fx.ptr_load(lh + H_SCN + 8 + w))
    diff = (mx ^ SIGN) ^ (mn ^ SIGN)
    nbits = _bits(diff)
    keep = (nbits >= 32).select(fx.Int32(0), fx.Int32(-1) << fx.min(nbits, fx.Int32(31)))
    if tid == 0:
        fx.ptr_store((mn ^ SIGN) & keep, lh + H_ST)
        fx.ptr_store(keep, lh + H_ST + 1)
        fx.ptr_store(fx.Int32(SELK), lh + H_ST + 2)
    gpu.barrier()
    left = nbits
    while left > 0:
        sh = fx.max(left - 8, fx.Int32(0))
        for z in range_constexpr(0, HCOPY * HPAD, THREADS):
            if tid + z < HCOPY * HPAD:
                fx.ptr_store(fx.Int32(0), lh + H_HIST + tid + z)
        gpu.barrier()
        prefix = fx.ptr_load(lh + H_ST)
        mask = fx.ptr_load(lh + H_ST + 1)
        krem = fx.ptr_load(lh + H_ST + 2)
        for e in range(E):
            v = lo + e
            u = skey(fx.min(v, n - 1)) ^ SIGN
            if (v < hi) & ((u & mask) == prefix):
                fx.atomic_add(lh + H_HIST + (lane % HCOPY) * HPAD + ((u >> sh) & 255), fx.Int32(1),
                              syncscope="workgroup")
        gpu.barrier()
        dg = fx.Int32(255) - fx.min(tid, fx.Int32(255))  # descending digits
        cnt = fx.ptr_load(lh + H_HIST + dg)
        for cp in range_constexpr(1, HCOPY):
            cnt = cnt + fx.ptr_load(lh + H_HIST + cp * HPAD + dg)
        inc = wave_scan(c, cnt)
        if (lane == 63) & (tid < 256):
            fx.ptr_store(inc, lh + H_SCN + wave)
        gpu.barrier()
        before = fx.Int32(0)
        for w in range_constexpr(4):
            before = before + (wave > w).select(fx.ptr_load(lh + H_SCN + w), fx.Int32(0))
        inc = inc + before
        exc = inc - cnt
        if (tid < 256) & (exc < krem) & (krem <= inc):
            fx.ptr_store(prefix | (dg << sh), lh + H_ST)
            fx.ptr_store(mask | (fx.Int32(255) << sh), lh + H_ST + 1)
            fx.ptr_store(krem - exc, lh + H_ST + 2)
        gpu.barrier()
        left = sh
    mark(c, 6)
    thr = fx.ptr_load(lh + H_ST) ^ SIGN  # signed order
    krem = fx.ptr_load(lh + H_ST + 2)
    dbg_puti(c, "misc", r, 1, thr)
    dbg_puti(c, "misc", r, 2, krem)
    cg = fx.Int32(0)
    ce = fx.Int32(0)
    for e in range(E):
        v = lo + e
        sk = skey(fx.min(v, n - 1))
        ok = v < hi
        cg = cg + (ok & (sk > thr)).select(fx.Int32(1), fx.Int32(0))
        ce = ce + (ok & (sk == thr)).select(fx.Int32(1), fx.Int32(0))
    gb, eb, _, _ = cta_scan2(c, cg, ce)
    ngt = fx.Int32(SELK) - krem
    for e in range(E):
        v = lo + e
        sk = skey(fx.min(v, n - 1))
        ok = v < hi
        if ok & (sk > thr):
            fx.ptr_store(v, lh + H_SEL + gb)
        if ok & (sk == thr) & (eb < krem):
            fx.ptr_store(v, lh + H_SEL + ngt + eb)
        gb = gb + (ok & (sk > thr)).select(fx.Int32(1), fx.Int32(0))
        eb = eb + (ok & (sk == thr)).select(fx.Int32(1), fx.Int32(0))
    gpu.barrier()


RD = 12  # radix digit bits on the register path
RBINS = 1 << RD
EREG = 8  # pools a thread holds in registers on the fast top-k path (n <= 4096: contexts up to 16k tokens)


@traced
def topk_reg(c, r, n):
    """`topk` with the keys in registers: thread t holds pools 8 t .. 8 t + 7 (n <= 4096), loaded with one round trip
    from the scratch logits."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    lh = c["lh"]
    key = c["key"]
    SIGN = fx.Int32(-(1 << 31))
    vs = [tid * EREG + q for q in range(EREG)]
    oks = [v < n for v in vs]
    got = c["poll"]([(c["lgp"], r * key.max_pool + fx.min(v, n - 1), 1) for v in vs])
    sks = [_key(g[0].bitcast(fx.Float32)) for g in got]
    rocdl.s_waitcnt(vmcnt=0)
    mark(c, 10)
    mx = sks[0]
    mn = sks[0]
    for q in range_constexpr(1, EREG):
        mx = oks[q].select(fx.max(mx, sks[q]), mx)
        mn = oks[q].select(fx.min(mn, sks[q]), mn)
    mx = oks[0].select(mx, fx.Int32(-(1 << 31)))
    mn = oks[0].select(mn, fx.Int32((1 << 31) - 1))
    mx = butterfly(mx, (32, 16, 8, 4, 2, 1), fx.max)
    mn = butterfly(mn, (32, 16, 8, 4, 2, 1), fx.min)
    if lane == 0:
        fx.ptr_store(mx, lh + H_SCN + wave)
        fx.ptr_store(mn, lh + H_SCN + 8 + wave)
    gpu.barrier()
    for w in range_constexpr(WAVES):
        mx = fx.max(mx, fx.ptr_load(lh + H_SCN + w))
        mn = fx.min(mn, fx.ptr_load(lh + H_SCN + 8 + w))
    us = [sk ^ SIGN for sk in sks]
    nbits = _bits((mx ^ SIGN) ^ (mn ^ SIGN))
    keep = (nbits >= 32).select(fx.Int32(0), fx.Int32(-1) << fx.min(nbits, fx.Int32(31)))
    prefix = (mn ^ SIGN) & keep
    mask = keep
    krem = fx.Int32(SELK)
    left = nbits if const_expr(key.tk == 0) else fx.Int32(0)
    while left > 0:  # 12-bit digits: two passes resolve the 23 bits a row's logits differ in
        sh = fx.max(left - RD, fx.Int32(0))
        z0 = fx.Vector.filled(4, 0, fx.Int32)
        fx.ptr_store(z0, lh + H_HIST + tid * 8)
        fx.ptr_store(z0, lh + H_HIST + tid * 8 + 4)
        gpu.barrier()
        for q in range_constexpr(EREG):
            if oks[q] & ((us[q] & mask) == prefix):
                fx.atomic_add(lh + H_HIST + ((us[q] >> sh) & (RBINS - 1)), fx.Int32(1), syncscope="workgroup")
        gpu.barrier()
        # thread t: digits 4095 - 8 t - e (descending), e < 8
        hv = [fx.Vector(fx.ptr_load(lh + H_HIST + RBINS - 8 * (tid + 1) + 4 * h,
                                    result_type=fx.Vector.make_type(4, fx.Int32))) for h in range(2)]
        cnts = [hv[1][3], hv[1][2], hv[1][1], hv[1][0], hv[0][3], hv[0][2], hv[0][1], hv[0][0]]
        tot = cnts[0]
        for e in range_constexpr(1, 8):
            tot = tot + cnts[e]
        base, _, _, _ = cta_scan2(c, tot, fx.Int32(0))
        acc = base
        for e in range_constexpr(8):
            nxt = acc + cnts[e]
            if (acc < krem) & (krem <= nxt):
                fx.ptr_store(fx.Int32(RBINS - 1) - (tid * 8 + e), lh + H_ST)
                fx.ptr_store(krem - acc, lh + H_ST + 2)
            acc = nxt
        gpu.barrier()
        prefix = prefix | (fx.ptr_load(lh + H_ST) << sh)
        mask = mask | (fx.Int32(RBINS - 1) << sh)
        krem = fx.ptr_load(lh + H_ST + 2)
        left = sh
        gpu.barrier()
    mark(c, 6)
    thr = prefix ^ SIGN
    dbg_puti(c, "misc", r, 1, thr)
    dbg_puti(c, "misc", r, 2, krem)
    gts = [oks[q] & (sks[q] > thr) for q in range(EREG)]
    eqs = [oks[q] & (sks[q] == thr) for q in range(EREG)]
    cg = fx.Int32(0)
    ce = fx.Int32(0)
    for q in range_constexpr(EREG):
        cg = cg + gts[q].select(fx.Int32(1), fx.Int32(0))
        ce = ce + eqs[q].select(fx.Int32(1), fx.Int32(0))
    if const_expr(key.tk == 2):
        return
    gb, eb, _, _ = cta_scan2(c, cg, ce)
    ngt = fx.Int32(SELK) - krem
    for q in range_constexpr(EREG):
        if gts[q]:
            fx.ptr_store(vs[q], lh + H_SEL + gb)
        if eqs[q] & (eb < krem):
            fx.ptr_store(vs[q], lh + H_SEL + ngt + eb)
        gb = gb + gts[q].select(fx.Int32(1), fx.Int32(0))
        eb = eb + eqs[q].select(fx.Int32(1), fx.Int32(0))
    gpu.barrier()


@traced
def outputs(c, r, n, pre):
    """SEL (n > 512) or all n pools -> the topk_indices_buffer row, the fitted 2048 and their KV slots (`pre`: the
    row's position, indptr pair and request, loaded early)."""
    key = c["key"]
    tid = c["tid"]
    lh = c["lh"]
    a32 = c["a32"]
    nsel = fx.min(n, fx.Int32(SELK))
    big = n > SELK
    pos, i0, i1, req = pre
    seq = pos + 1
    tstart = (seq // KPOOL) * KPOOL
    tcnt = seq - tstart
    hlen = fx.min(tstart, fx.Int32(TOPK))

    def expand(col):
        g = col // KPOOL
        pid = big.select(fx.ptr_load(lh + H_SEL + fx.min(g, fx.Int32(SELK - 1))), g)
        hv = (g < nsel).select(pid * KPOOL + col % KPOOL, fx.Int32(-1))
        off = col - hlen
        tv = ((off >= 0) & (off < tcnt)).select(tstart + off, fx.Int32(-1))
        return (col < hlen).select(hv, tv)

    tw = a32["topk_w"]
    for i in range_constexpr(TOPK_W_MAX // THREADS):
        col = tid + THREADS * i
        if col < tw:
            bo.buffer_store(expand(col), c["r_topk"], r * a32["topk_s"] + col)
    valid = fx.min(hlen, nsel * KPOOL) + (hlen <= nsel * KPOOL).select(tcnt, fx.Int32(0))
    vh = fx.min(valid, fx.Int32(TOPK))
    vt = valid - vh
    keep = fx.min(vh, fx.Int32(TOPK) - vt)
    seg = i1 - i0
    bs = a32["kv_bs"]
    for i in range_constexpr(TOPK // THREADS):
        col = tid + THREADS * i
        tok = (col < keep).select(expand(col), (col - keep < vt).select(expand(col + TOPK - keep), fx.Int32(-1)))
        if col < seg:
            bi = fx.max(tok, fx.Int32(0)) // bs
            vb = (tok >= 0) & (bi < a32["mbt_cols"])
            base = fx.ptr_load(lh + H_MBT + fx.min(bi, fx.Int32(MBT_MAX - 1)))
            out = vb.select(base * a32["kv_rows"] + fx.max(tok, fx.Int32(0)) % bs, fx.Int32(0))
            bo.buffer_store(out, c["r_kvind"], i0 + col)
    if const_expr(key.debug):
        if tid < SELK:
            dbg_puti(c, "sel", r, tid, big.select(fx.ptr_load(lh + H_SEL + tid), tid))
        if tid == 0:
            dbg_puti(c, "misc", r, 0, n)


@traced
def row_stage(c, r, j):
    key = c["key"]
    tid, wave, lane = c["tid"], c["wave"], c["lane"]
    G = key.group
    lh = c["lh"]
    a32 = c["a32"]
    n = ldi(c["r_dseq"], r)
    pos_ = ldi(c["r_pos"], r * 2)
    c["newest"] = newest_pool(c, r)
    pre = (pos_, ldi(c["r_indptr"], r), ldi(c["r_indptr"], r + 1), ldi(c["r_req"], r))
    first = tile_loads(c, r, n, (n + 15) // 16 - 1 - j - G * wave)  # K of this wave's first tile, ahead of q
    if wave < 4:
        q_quant(c, r)
    if j == 0:
        if wave == 4:
            kpool(c, r)
        if wave >= 5:  # the row's MLA block table -> LDS (the remap's lookups)
            req = ldi(c["r_req"], r)
            for b0 in range_constexpr(0, MBT_MAX, 192):
                bi = tid + (b0 - 320)
                if (bi < MBT_MAX) & (bi < a32["mbt_cols"]):
                    fx.ptr_store(ldi(c["r_mbt"], req * a32["mbt_s"] + bi), lh + H_MBT + bi)
    gpu.barrier()
    mark(c, 2)
    mark(c, 3)
    if n > 0:
        logits(c, r, j, n, first)
    mark(c, 4)
    if (j == 0) & (key.tk != 4):
        mark(c, 5)
        if (n > SELK) & (key.tk != 5):
            if n <= THREADS * EREG:
                topk_reg(c, r, n)
            elif n <= NKMAX:
                KB = 8  # rounds of loads issued together
                for i0 in range((n + THREADS * KB - 1) // (THREADS * KB)):
                    vs = [tid + THREADS * (i0 * KB + q) for q in range(KB)]
                    got = c["poll"]([(c["lgp"], r * key.max_pool + fx.min(v, n - 1), 1) for v in vs])
                    for v, g in zip(vs, got):
                        u = _key(g[0].bitcast(fx.Float32)) ^ fx.Int32(-(1 << 31))
                        fx.ptr_store(u.bitcast(fx.Float32), c["lw"] + W_KEYS + fx.min(v, fx.Int32(NKMAX - 1)))
                gpu.barrier()
                mark(c, 10)
                topk(c, r, n, True)
            else:
                topk(c, r, n, False)
        mark(c, 7)
        outputs(c, r, n, pre)
        mark(c, 8)

@traced
def run(c):
    key = c["key"]
    mark(c, 0)
    gemv(c)
    mark(c, 1)
    r, j = row_of(key, c["bid"])
    if const_expr(key.tk != 3):
        if (r < key.tokens) & (j < key.group):
            row_stage(c, r, j)
