# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KDA decode layer's middle as one launch (`kmid`): from the in_proj output to y, between vLLM's in_proj and
o_proj GEMMs. Replaces causal_conv1d_update, the f_b / g_b GEMMs, the recurrence (fused_recurrent_kda, or the MTP
verify kernel of kda_spec.py) and the gated norm.

Requests carry TM tokens (1: decode; 2..4: MTP verify steps in kda_spec.py's slot convention: slot 0 holds the state
after the last verified token, slots 1.. the drafts' raw k / v / g / beta; a step loads slot 0, replays its accepted
drafts, runs its tokens, stores the state after token 0 into slot 0 and its drafts' raw inputs into slots 1..). The
conv window follows causal_conv1d_update with num_accepted_tokens (history columns nacc - 1 .. nacc + 1; the new
state = [h(o + 1), h(o + 2), x_0 .. x_{T-1}]).

CTA b serves head h = b // C and the requests n = b % C + C i (C = 256 / H): no hand-offs.
Stage 1, all of the CTA's units (request x token) at once: conv (thread t < 384: channel t of q | k | v; SiLU),
f_b / g_b as bf16 16x16x32 MFMAs (A = the units' f_a / g_a straight from the in_proj output, B = the weight rows,
wave w: 32 of the 256 outputs) -> the gate's exp and g2; sigmoid(beta); the replayed drafts' inputs; all into LDS;
then (after a barrier, so the replay reads come first) the drafts' raw inputs and the conv states stored.
Stage 2, a request at a time: the recurrent state (thread t: rows t // 8 and t // 8 + 64, k 8 (t % 8) + 64 p .. + 8
for p < 2: a wave instruction covers whole 128 B lines) loaded `PF` requests ahead; the replays, then the tokens:
l2norm q / k from the raw conv outputs (8-lane sums), decay, delta rule, o -> LDS; the state after token 0 stored.
Stage 3: the gated norm (32 lanes a unit, 4 rows a lane) -> y bf16."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, Int32, Int64

from vllm.models.deepseek_v41.amd.mono.common.ops import bf16_pair, bf16_round, bf2_f32, butterfly, fresh, \
    memrealtime, mfma_bf16, rsrc, traced, uniform, xshfl
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS

from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from vllm.models.deepseek_v41.amd.mono.attention.device import gload

from .sources import SOURCES

HD = 128
NR = 0x7FFFFF00
PF = int(os.environ.get("GLM53F_KMID_PF", "2"))  # requests of states in flight
X = int(os.environ.get("GLM53F_KMID_X", "0"))  # debug only (wrong output): 1 no state traffic
DR = int(os.environ.get("GLM53F_KMID_DR", "0"))  # 1: replays past num_accepted skipped (a uniform branch)
CH = int(os.environ.get("GLM53F_KMID_CH", "0"))  # 1: l2norm sums in stage 1, verify requests in pairs, 3-DPP 8-lane sums
PK = int(os.environ.get("GLM53F_KMID_PK", "1"))  # 1: the recurrence on <4 x f32> (packed f32 VALU ops)
TL = int(os.environ.get("GLM53F_KMID_TL", "0"))  # s_memrealtime marks per CTA into the `tl` buffer [256, 8] i64
KGB = 2 * HD + 1  # a draft's k, g, beta (one copy a V half: kda_spec.py BV 64)
DRAFT = HD + 2 * KGB  # a head's region in a draft slot (bf16): v, then the 2 copies
_STREAM = fx.Stream(None)


def rsrc_m(addr):
    return rsrc(addr, NR)


def ld(r, idx, n=1, dt=None):
    v = bo.buffer_load(r, idx, vec_width=n, dtype=dt if dt is not None else T.i32)
    return fx.Vector(v) if n > 1 else v


def ldi(r, idx):
    return fx.Int32(bo.buffer_load(r, idx, vec_width=1, dtype=T.i32))


def ldf(r, idx):
    return fx.Float32(bo.buffer_load(r, idx, vec_width=1, dtype=T.f32))


def bf16_at(r, elem):
    """The bf16 at element `elem` of buffer r as f32 (a dword load + half select)."""
    w = ldi(r, elem // 2)
    lo, hi = bf2_f32(w)
    return ((elem % 2) == 1).select(hi, lo)


def st_bf16(x, r, elem):
    bo.buffer_store(fx.Float32(x).to(fx.BFloat16), r, elem)


def st_if(cond, val, r, idx, esize):
    """A store that always issues; lanes with `cond` false get an out-of-range offset (the buffer drops it). A store
    under a branch would leave LLVM unable to count the outstanding memory ops, and every later wait becomes
    vmcnt(0), which also waits for every store in flight."""
    bo.buffer_store(val, r, cond.select(idx, fx.Int32(NR // esize)))


def st_bf16_if(cond, x, r, elem):
    st_if(cond, fx.Float32(x).to(fx.BFloat16), r, elem, 2)


def sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-x))


class MidKey:
    """Build key (plain values: FlyDSL's JIT cache). m: in_proj rows; n: requests; tm: tokens a request (rows
    n tm + t unless `varlen`: query_start_loc); slots: state slots a request (1 + drafts); spec: num_accepted given."""

    def __init__(self, m, n, heads, tm=1, slots=1, varlen=False, spec=False, lb=-5.0, eps=1e-5, raw=0):
        self.m, self.n, self.heads, self.tm, self.slots, self.raw = m, n, heads, tm, slots, raw
        self.varlen, self.spec, self.lb, self.eps = varlen, spec, lb, eps
        self.cpr = BLOCKS // heads  # CTAs a head
        self.rows = -(-n // self.cpr)  # requests a CTA
        self.units = self.rows * tm
        self.reps = slots - 1 if spec else 0  # replayed drafts a request (at most)
        assert self.units <= 32 and tm <= 4 and (tm == 1 or spec)

    def tuple(self):
        return (self.m, self.n, self.heads, self.tm, self.slots, self.varlen, self.spec, self.lb, self.eps, PF, X, TL,
                PK, CH, DR, self.raw)


# LDS (f32 words). Unit u: conv outputs q | k | v [3][128], decay [128], g2 [128], raw g (f_b out) [128],
# sigmoid(beta), raw beta [4], o [128].
OQ, OK_, OV, ODEC, OG2, OGR, OBETA, OO = 0, HD, 2 * HD, 3 * HD, 4 * HD, 5 * HD, 6 * HD, 6 * HD + 4
ONRM = 7 * HD + 4  # sums of squares of q / k: 2 wave halves each
UW = 7 * HD + 8
# Replay (request i, draft j): raw k [128], v [128], decay [128], sigmoid(beta) or 0 [4]
RK, RV, RDEC, RBETA = 0, HD, 2 * HD, 3 * HD
RNRM = 3 * HD + 4  # the replayed k's sum of squares: 2 wave halves
RW = 3 * HD + 8


def lds_words(key):
    return key.units * UW + key.rows * key.reps * RW


@traced
def mark(c, k):
    if const_expr(TL):
        t = memrealtime()
        wv = fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32)
        st_if(c["tid"] == 0, wv, c["r_tl"], (c["bid"] * 8 + k) * 2, 4)


@traced
def run(c):
    key = c["key"]
    M, N, H, R, cpr, TM, S = key.m, key.n, key.heads, key.rows, key.cpr, key.tm, key.slots
    U, NREP = key.units, key.reps
    P = H * HD
    tid, lane, wave, bid = c["tid"], c["lane"], c["wave"], c["bid"]
    a, a32 = c["a"], c["a32"]
    lw = c["lw"]
    h = bid // cpr
    ch = bid % cpr
    lrep0 = lw + U * UW
    o_a = h * DRAFT + key.raw  # a head's region in a draft slot (key.raw: prefix caching, kda_spec.raw_off)
    MT = -(-U // 16)

    def lunit(u):
        return lw + u * UW

    def lrep(i, j):
        return lrep0 + (i * NREP + j) * RW

    def pick(vals, idx):
        """vals[idx] for a lane-dependent idx (a select chain over the CTA's few requests)."""
        v = vals[0]
        for k in range_constexpr(len(vals) - 1):
            v = (idx == k + 1).select(vals[k + 1], v)
        return v

    def slot_rsrc(base, slot, stride):
        return rsrc_m(base + fx.Int64(fx.max(slot, fx.Int32(0))) * fx.Int64(stride) * fx.Int64(2))

    mark(c, 0)
    # ---- 1. the request metadata loads first (everything else waits on them)
    nn = [fx.min(ch + cpr * i, fx.Int32(N - 1)) for i in range(R)]
    okr = [(ch + cpr * i) < N for i in range(R)]
    raw_sl = [[ldi(c["r_slots"], nn[i] * a32["slots_s"] + j) for j in range(S)] for i in range(R)]
    raw_na = [ldi(c["r_nacc"], nn[i]) for i in range(R)] if key.spec else None
    raw_qs = [(ldi(c["r_qsl"], nn[i]), ldi(c["r_qsl"], nn[i] + 1)) for i in range(R)] if key.varlen else None

    # ---- 2. loads that need no metadata: f_b / g_b B fragments (wave w: outputs 32 w .. of [f_b | g_b]), conv and
    # norm weights, dt_bias
    g4 = lane // 16
    r16 = lane % 16
    isg = wave >= 4
    ocol = [(wave * 32 + nt * 16 + r16) % HD for nt in range(2)]
    wb = []
    for nt in range_constexpr(2):
        for st in range_constexpr(HD // 32):
            e = (h * HD + ocol[nt]) * HD + 32 * st + 8 * g4
            wb.append(gload(isg.select(a["wgb"], a["wfb"]) + fx.Int64(e) * fx.Int64(2)))
    cvt = tid < 3 * HD
    sec = fx.min(tid, fx.Int32(3 * HD - 1)) // HD
    cc = tid % HD
    gch = sec * P + h * HD + cc  # global channel of q | k | v
    cw = ld(c["r_convw"], gch * 4, 4, dt=T.f32)
    v4 = 4 * (tid % 32)
    nwv = ld(c["r_nw"], v4 // 2, 2)
    dtb_m = [ldf(c["r_dtb"], h * HD + ocol[nt]) for nt in range(2)]
    kt = fx.min(tid, fx.Int32(HD - 1))
    dtb_k = ldf(c["r_dtb"], h * HD + kt) if NREP > 0 else None

    # rows of the units: request i, token t -> in_proj row (clamped into the request and the batch)
    if const_expr(key.varlen):
        qs = [uniform(raw_qs[i][0]) for i in range(R)]
        tn = [fx.min(fx.max(uniform(raw_qs[i][1]) - qs[i], fx.Int32(0)), fx.Int32(TM)) for i in range(R)]
    else:
        qs = [nn[i] * TM for i in range(R)]
        tn = [fx.Int32(TM) for i in range(R)]

    def row_of(i, t):  # i, t constexpr
        return fx.min(qs[i] + fx.min(fx.Int32(t), fx.max(tn[i] - 1, fx.Int32(0))), fx.Int32(M - 1))

    def row_lane(u):  # u lane-dependent
        i_ = fx.min(u // TM, fx.Int32(R - 1))
        t_ = u % TM
        if const_expr(key.varlen):
            q_, n_ = pick(qs, i_), pick(tn, i_)
        else:
            q_, n_ = fx.min(ch + cpr * i_, fx.Int32(N - 1)) * TM, fx.Int32(TM)
        return fx.min(q_ + fx.min(t_, fx.max(n_ - 1, fx.Int32(0))), fx.Int32(M - 1)), i_, t_, q_, n_

    # ---- 3. in_proj values: conv inputs, the MFMA A rows (f_a | g_a), beta
    xin = [[bf16_at(c["r_proj"], row_of(i, t) * a32["proj_s"] + gch) for t in range(TM)] for i in range(R)]
    fa0 = 3 * P + H
    avs = []
    for mt in range_constexpr(MT):
        arow = row_lane(fx.Int32(mt * 16) + r16)[0]
        ab = arow * a32["proj_s"] + fa0 + isg.select(fx.Int32(HD), fx.Int32(0))
        avs.append([ld(c["r_proj"], (ab + 32 * st + 8 * g4) // 2, 4) for st in range(HD // 32)])
    bu = fx.min(tid, fx.Int32(U - 1))
    braw = bf16_at(c["r_proj"], row_lane(bu)[0] * a32["proj_s"] + 3 * P + h)

    # ---- 4. the slots: states (first PF requests), conv history, replayed drafts
    sl = [[uniform(raw_sl[i][j]) for j in range(S)] for i in range(R)]
    slot0 = [sl[i][0] for i in range(R)]
    live = [okr[i] & (slot0[i] > 0) for i in range(R)]
    if const_expr(key.spec):
        nacc = [fx.min(fx.max(uniform(raw_na[i]), fx.Int32(1)), fx.Int32(S)) for i in range(R)]
    else:
        nacc = [fx.Int32(1) for i in range(R)]
    l8 = tid % 8
    rg = tid // 8

    def st_load(i):
        if const_expr(X & 1):
            return [fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32) for q in range(4)]
        r_ = slot_rsrc(a["rec_state"], slot0[i], a32["rec_slot"])
        out = []
        for j in range_constexpr(2):
            for p in range_constexpr(2):
                e = (h * HD + rg + 64 * j) * HD + 64 * p + 8 * l8
                out.append(ld(r_, e // 2, 4))
        return out

    stq = [st_load(i) for i in range(min(PF, R))]
    hist = []
    for i in range_constexpr(R):
        rc = slot_rsrc(a["conv_state"], slot0[i], a32["conv_slot"])
        hist.append([bf16_at(rc, (nacc[i] - 1 + j) * a32["conv_row"] + gch) for j in range(3)])
    reps = []
    for i in range_constexpr(R if NREP > 0 else 0):
        ri = []
        for j in range_constexpr(NREP):
            dr = slot_rsrc(a["rec_state"], sl[i][j + 1], a32["rec_slot"])
            ri.append((bf16_at(dr, o_a + HD + kt), bf16_at(dr, o_a + 2 * HD + kt), bf16_at(dr, o_a + kt),
                       bf16_at(dr, o_a + 3 * HD)))
        reps.append(ri)
    mark(c, 1)

    # ---- f_b / g_b MFMAs -> decay | g2 (and the raw f_b output for the drafts)
    for mt in range_constexpr(MT):
        for nt in range_constexpr(2):
            acc = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)
            for st in range_constexpr(HD // 32):
                acc = mfma_bf16(avs[mt][st].bitcast(fx.BFloat16), wb[nt * 4 + st].bitcast(fx.BFloat16), acc)
            oc = ocol[nt]
            for e in range_constexpr(4):
                ue = fx.Int32(mt * 16) + 4 * g4 + e  # unit of acc[e]
                s = bf16_round(acc[e])
                dec = fmath.exp(fx.Float32(key.lb) * sigmoid(c["alog"] * (s + dtb_m[nt])))
                lu = lw + ue * UW
                if ue < U:
                    fx.ptr_store(isg.select(s, dec), lu + isg.select(fx.Int32(OG2), fx.Int32(ODEC)) + oc)
                    if const_expr(TM > 1):
                        if wave < 4:
                            fx.ptr_store(s, lu + OGR + oc)
    if tid < U:
        fx.ptr_store(sigmoid(braw), lunit(tid) + OBETA)
        fx.ptr_store(braw, lunit(tid) + OBETA + 1)
    # ---- replayed drafts (thread t < 128: k / v / g at t); unused ones as no-ops (decay 1, beta 0)
    for i in range_constexpr(R if NREP > 0 else 0):
        for j in range_constexpr(NREP):
            ok_j = fx.Int32(j + 1) < nacc[i]
            kr, gr, vr, br = reps[i][j]
            if const_expr(CH):
                k0 = ok_j.select(kr, fx.Float32(0.0))
                ssr = butterfly(k0 * k0, (32, 16, 8, 4, 2, 1))
                if (lane == 0) & (wave < 2):
                    fx.ptr_store(ssr, lrep(i, j) + RNRM + wave)
            if tid < HD:
                dec = fmath.exp(fx.Float32(key.lb) * sigmoid(c["alog"] * (gr + dtb_k)))
                fx.ptr_store(ok_j.select(kr, fx.Float32(0.0)), lrep(i, j) + RK + tid)
                fx.ptr_store(ok_j.select(vr, fx.Float32(0.0)), lrep(i, j) + RV + tid)
                fx.ptr_store(ok_j.select(dec, fx.Float32(1.0)), lrep(i, j) + RDEC + tid)
            if tid == 0:
                fx.ptr_store(ok_j.select(sigmoid(br), fx.Float32(0.0)), lrep(i, j) + RBETA)
    # ---- conv (q | k | v, SiLU) -> LDS
    ys = []
    for i in range_constexpr(R):
        win = hist[i] + xin[i]
        yi = []
        for t in range_constexpr(TM):
            acc = fmath.fma(win[t], cw[0], fx.Float32(0.0))
            acc = fmath.fma(win[t + 1], cw[1], acc)
            acc = fmath.fma(win[t + 2], cw[2], acc)
            acc = fmath.fma(win[t + 3], cw[3], acc)
            y = bf16_round(acc * sigmoid(acc))
            yi.append(y)
            if cvt:
                fx.ptr_store(y, lunit(i * TM + t) + OQ + tid)
            if const_expr(CH):
                ssq = butterfly(y * y, (32, 16, 8, 4, 2, 1))
                if (lane == 0) & (wave < 4):
                    fx.ptr_store(ssq, lunit(i * TM + t) + ONRM + wave)
        ys.append(yi)
    mark(c, 2)
    gpu.barrier()
    mark(c, 3)

    # ---- the conv states and the drafts' raw inputs (token t >= 1 -> slot t), after the replay reads
    for i in range_constexpr(R):
        rc = slot_rsrc(a["conv_state"], slot0[i], a32["conv_slot"])
        lc = live[i] & cvt
        st_bf16_if(lc, hist[i][1], rc, gch)
        st_bf16_if(lc, hist[i][2], rc, a32["conv_row"] + gch)
        for t in range_constexpr(TM):
            st_bf16_if(lc & (fx.Int32(t) < tn[i]), xin[i][t], rc, (2 + t) * a32["conv_row"] + gch)
        for t1 in range_constexpr(TM - 1):
            t = t1 + 1
            dr = slot_rsrc(a["rec_state"], sl[i][t], a32["rec_slot"])
            lu = lunit(i * TM + t)
            wt = live[i] & (fx.Int32(t) < tn[i])
            # k (section 1, both copies) | v (section 2)
            st_bf16_if(wt & (tid >= HD) & cvt, ys[i][t], dr, (sec == 2).select(o_a + cc, o_a + HD + cc))
            st_bf16_if(wt & (sec == 1), ys[i][t], dr, o_a + HD + KGB + cc)
            gr = fx.ptr_load(lu + OGR + kt)
            st_bf16_if(wt & (tid < HD), gr, dr, o_a + 2 * HD + kt)
            st_bf16_if(wt & (tid < HD), gr, dr, o_a + 2 * HD + KGB + kt)
            br = fx.ptr_load(lu + OBETA + 1)
            st_bf16_if(wt & (tid == 0), br, dr, o_a + 3 * HD)
            st_bf16_if(wt & (tid == 0), br, dr, o_a + 3 * HD + KGB)
    mark(c, 4)

    # ---- stage 2: the recurrence, a request at a time
    def lds8(addr):
        v_ = fx.Vector(fx.ptr_load(addr, result_type=fx.Vector.make_type(4, fx.Float32)))
        w_ = fx.Vector(fx.ptr_load(addr + 4, result_type=fx.Vector.make_type(4, fx.Float32)))
        if const_expr(PK):
            return [v_, w_]
        return [v_[e] for e in range(4)] + [w_[e] for e in range(4)]

    def lds16(base):
        return lds8(base + 8 * l8) + lds8(base + 64 + 8 * l8)

    def splat(x):
        return fx.Vector.from_elements([x] * 4, fx.Float32)

    def sum8(x):
        x = x + xshfl(x, 1)
        x = x + xshfl(x, 2)
        return x + xshfl(x, 4)

    def dot16(x, y_):
        """16 products in 4 independent chains (short dependency chains), then a tree."""
        if const_expr(PK):
            v_ = x[0] * y_[0]
            for q in range_constexpr(3):
                v_ = fmath.fma(x[q + 1], y_[q + 1], v_)
            return (v_[0] + v_[1]) + (v_[2] + v_[3])
        p_ = [x[e] * y_[e] for e in range(4)]
        for e4 in range_constexpr(12):
            e = e4 + 4
            p_[e % 4] = fmath.fma(x[e], y_[e], p_[e % 4])
        return (p_[0] + p_[1]) + (p_[2] + p_[3])

    def norm(v16, scale):
        rn = fx.Float32(scale) / fmath.sqrt(sum8(dot16(v16, v16)) + fx.Float32(1e-6))
        if const_expr(PK):
            return [x * splat(rn) for x in v16]
        return [x * rn for x in v16]

    def update(hs, kn, dec, vr, beta):
        """One delta-rule step on the 2 rows x 16 k; returns the new state."""
        if const_expr(PK):
            hd = [[hs[j][q] * dec[q] for q in range(4)] for j in range(2)]
            kv = [sum8(dot16(hd[j], kn)) for j in range(2)]
            vn = [splat((vr[j] - kv[j]) * beta) for j in range(2)]
            return [[fmath.fma(vn[j], kn[q], hd[j][q]) for q in range(4)] for j in range(2)]
        hd = [[hs[j][e] * dec[e] for e in range(16)] for j in range(2)]
        kv = [sum8(dot16(hd[j], kn)) for j in range(2)]
        vn = [(vr[j] - kv[j]) * beta for j in range(2)]
        return [[fmath.fma(vn[j], kn[e], hd[j][e]) for e in range(16)] for j in range(2)]

    def sum8h(x):
        """8-lane sum: xor 1, xor 2 (quad_perm), then the other quad by row_half_mirror (one DPP move each)."""
        for ctrl in (0xB1, 0x4E, 0x141):
            xi = x.bitcast(fx.Int32)
            x = x + fx.Int32(update_dpp_i32(xi, xi, ctrl, 0xF, 0xF, False)).bitcast(fx.Float32)
        return x

    def state_regs(sw):
        hs = []
        for j in range_constexpr(2):
            row = []
            for p in range_constexpr(2):
                for d in range_constexpr(4):
                    lo, hi = bf2_f32(sw[j * 2 + p][d])
                    row += [lo, hi]
            if const_expr(PK):
                row = [fx.Vector.from_elements(row[4 * q:4 * q + 4], fx.Float32) for q in range(4)]
            hs.append(row)
        return hs

    def state_store(i, hs):
        if const_expr((X & 1) == 0):
            r_ = slot_rsrc(a["rec_state"], slot0[i], a32["rec_slot"])
            for j in range_constexpr(2):
                for p in range_constexpr(2):
                    e0 = (h * HD + rg + 64 * j) * HD + 64 * p + 8 * l8
                    if const_expr(PK):
                        hq = hs[j]
                        wds = [bf16_pair(hq[2 * p + d // 2][(2 * d) % 4], hq[2 * p + d // 2][(2 * d) % 4 + 1])
                               for d in range(4)]
                    else:
                        wds = [bf16_pair(hs[j][8 * p + 2 * d], hs[j][8 * p + 2 * d + 1]) for d in range(4)]
                    st_if(live[i], fx.Vector.from_elements(wds, fx.Float32), r_, e0 // 2, 4)

    def rinv(a_, b_, scale=1.0):
        return fx.Float32(scale) / fmath.sqrt(a_ + b_ + fx.Float32(1e-6))

    def step2(hs, kraw, rk, dec, vr, beta):
        """Delta rule with k = kraw * rk (the norm folded into two scalars)."""
        if const_expr(PK):
            hd = [[hs[j][q] * dec[q] for q in range(4)] for j in range(2)]
            kv = [sum8h(dot16(hd[j], kraw)) * rk for j in range(2)]
            vn = [splat((vr[j] - kv[j]) * beta * rk) for j in range(2)]
            return [[fmath.fma(vn[j], kraw[q], hd[j][q]) for q in range(4)] for j in range(2)]
        hd = [[hs[j][e] * dec[e] for e in range(16)] for j in range(2)]
        kv = [sum8h(dot16(hd[j], kraw)) * rk for j in range(2)]
        vn = [(vr[j] - kv[j]) * beta * rk for j in range(2)]
        return [[fmath.fma(vn[j], kraw[e], hd[j][e]) for e in range(16)] for j in range(2)]

    def chain_v2(ids, sws):
        """The requests `ids` side by side (independent chains interleave): replays, then tokens."""
        hss = [state_regs(sw) for sw in sws]
        for j in range_constexpr(NREP):
            for x_ in range_constexpr(len(ids)):
                lr = lrep(ids[x_], j)
                hx = hss[x_]
                if const_expr(DR):
                    if fx.Int32(j + 1) < nacc[ids[x_]]:
                        nr = fx.Vector(fx.ptr_load(lr + RNRM, result_type=fx.Vector.make_type(2, fx.Float32)))
                        vr = [fx.ptr_load(lr + RV + rg), fx.ptr_load(lr + RV + rg + 64)]
                        hx = step2(hx, lds16(lr + RK), rinv(nr[0], nr[1]), lds16(lr + RDEC), vr,
                                   fx.ptr_load(lr + RBETA))
                else:
                    nr = fx.Vector(fx.ptr_load(lr + RNRM, result_type=fx.Vector.make_type(2, fx.Float32)))
                    vr = [fx.ptr_load(lr + RV + rg), fx.ptr_load(lr + RV + rg + 64)]
                    hx = step2(hx, lds16(lr + RK), rinv(nr[0], nr[1]), lds16(lr + RDEC), vr,
                               fx.ptr_load(lr + RBETA))
                hss[x_] = hx
        for t in range_constexpr(TM):
            for x_ in range_constexpr(len(ids)):
                i = ids[x_]
                lu = lunit(i * TM + t)
                nr = fx.Vector(fx.ptr_load(lu + ONRM, result_type=fx.Vector.make_type(4, fx.Float32)))
                vr = [fx.ptr_load(lu + OV + rg), fx.ptr_load(lu + OV + rg + 64)]
                hss[x_] = step2(hss[x_], lds16(lu + OK_), rinv(nr[2], nr[3]), lds16(lu + ODEC), vr,
                                fx.ptr_load(lu + OBETA))
                rq = rinv(nr[0], nr[1], HD ** -0.5)
                qraw = lds16(lu + OQ)
                o = [sum8h(dot16(hss[x_][j], qraw)) * rq for j in range(2)]
                fx.ptr_store(bf16_round(o[0]), lu + OO + rg)  # all 8 lanes of a row: the same value
                fx.ptr_store(bf16_round(o[1]), lu + OO + rg + 64)
                if const_expr(t == 0):
                    state_store(i, hss[x_])

    if const_expr(CH):
        G = 2 if NREP > 0 else 1  # verify: 2 requests side by side
        for g0 in range_constexpr(-(-R // G)):
            ids = list(range(g0 * G, min(R, g0 * G + G)))
            sws = []
            for i in ids:
                sws.append(stq[0])
                stq = stq[1:]
                if const_expr(i + PF < R):
                    stq.append(st_load(i + PF))
            chain_v2(ids, sws)
    else:
        for i in range_constexpr(R):
            sw = stq[0]
            stq = stq[1:]
            if const_expr(i + PF < R):
                stq.append(st_load(i + PF))
            hs = []
            for j in range_constexpr(2):
                row = []
                for p in range_constexpr(2):
                    for d in range_constexpr(4):
                        lo, hi = bf2_f32(sw[j * 2 + p][d])
                        row += [lo, hi]
                if const_expr(PK):
                    row = [fx.Vector.from_elements(row[4 * q:4 * q + 4], fx.Float32) for q in range(4)]
                hs.append(row)
            for j in range_constexpr(NREP):
                lr = lrep(i, j)
                if const_expr(DR):
                    if fx.Int32(j + 1) < nacc[i]:
                        kn = norm(lds16(lr + RK), 1.0)
                        dec = lds16(lr + RDEC)
                        vr = [fx.ptr_load(lr + RV + rg), fx.ptr_load(lr + RV + rg + 64)]
                        hs = update(hs, kn, dec, vr, fx.ptr_load(lr + RBETA))
                else:
                    kn = norm(lds16(lr + RK), 1.0)
                    dec = lds16(lr + RDEC)
                    vr = [fx.ptr_load(lr + RV + rg), fx.ptr_load(lr + RV + rg + 64)]
                    hs = update(hs, kn, dec, vr, fx.ptr_load(lr + RBETA))
            for t in range_constexpr(TM):
                lu = lunit(i * TM + t)
                kn = norm(lds16(lu + OK_), 1.0)
                qn = norm(lds16(lu + OQ), HD ** -0.5)
                dec = lds16(lu + ODEC)
                vr = [fx.ptr_load(lu + OV + rg), fx.ptr_load(lu + OV + rg + 64)]
                hs = update(hs, kn, dec, vr, fx.ptr_load(lu + OBETA))
                o = [sum8(dot16(hs[j], qn)) for j in range(2)]
                fx.ptr_store(bf16_round(o[0]), lu + OO + rg)  # all 8 lanes of a row: the same value
                fx.ptr_store(bf16_round(o[1]), lu + OO + rg + 64)
                if const_expr(t == 0 and (X & 1) == 0):
                    r_ = slot_rsrc(a["rec_state"], slot0[i], a32["rec_slot"])
                    for j in range_constexpr(2):
                        for p in range_constexpr(2):
                            e0 = (h * HD + rg + 64 * j) * HD + 64 * p + 8 * l8
                            if const_expr(PK):
                                hq = hs[j]
                                wds = [bf16_pair(hq[2 * p + d // 2][(2 * d) % 4], hq[2 * p + d // 2][(2 * d) % 4 + 1])
                                       for d in range(4)]
                            else:
                                wds = [bf16_pair(hs[j][8 * p + 2 * d], hs[j][8 * p + 2 * d + 1]) for d in range(4)]
                            st_if(live[i], fx.Vector.from_elements(wds, fx.Float32), r_, e0 // 2, 4)
    mark(c, 5)
    gpu.barrier()
    # ---- stage 3: gated norm, 32 lanes a unit (rows 4 (t % 32) .. + 4), 16 units a pass; no global loads
    nw = list(bf2_f32(nwv[0])) + list(bf2_f32(nwv[1]))
    livei = [live[i].select(fx.Int32(1), fx.Int32(0)) for i in range(R)]
    for ps in range_constexpr(MT):
        uu = fx.Int32(ps * 16) + tid // 32
        u = fx.min(uu, fx.Int32(U - 1))
        row, i_, t_, q_, n_ = row_lane(u)
        lv = pick(livei, i_) == 1
        lu = lw + u * UW
        o = [fx.ptr_load(lu + OO + v4 + e) for e in range(4)]
        ss = (o[0] * o[0] + o[1] * o[1]) + (o[2] * o[2] + o[3] * o[3])
        ss = butterfly(ss, (16, 8, 4, 2, 1))
        rstd = fmath.rsqrt(ss / fx.Float32(HD) + fx.Float32(key.eps))
        y = [o[e] * rstd * nw[e] * sigmoid(fx.ptr_load(lu + OG2 + v4 + e)) for e in range(4)]
        y = [lv.select(x, fx.Float32(0.0)) for x in y]
        okq = (ch + cpr * i_) < N
        st_if((uu < U) & okq & (t_ < n_) & (q_ + t_ < M),
              fx.Vector.from_elements([bf16_pair(y[0], y[1]), bf16_pair(y[2], y[3])], fx.Float32), c["r_y"],
              ((q_ + t_) * a32["y_s"] + h * HD + v4) // 2, 4)
    mark(c, 6)


ARGS64 = ("proj", "conv_state", "convw", "wfb", "wgb", "dtb", "alog", "nw", "rec_state", "slots", "nacc", "qsl", "y", "tl")
ARGS32 = ("proj_s", "conv_slot", "conv_row", "rec_slot", "slots_s", "y_s")


def build_mid(key: MidKey):
    from aiter.ops.flydsl.kernels.kernels_common import kernel_signature

    words = lds_words(key) + 16

    @fx.struct
    class Smem:
        w: fx.Array[fx.Float32, words, 16]

    @fx.union
    class Lds:
        mid: Smem  # type: ignore[valid-type]

    nm = (f"glm53f_kda_mid_{kernel_signature(m=key.m, n=key.n, h=key.heads, tm=key.tm, s=key.slots)}"
          f"_{int(key.varlen)}{int(key.spec)}_{PF}_{X}_{TL}_{PK}{CH}{DR}" + (f"_r{key.raw}" if key.raw else ""))
    name = f"_ZN5aiter{len(nm)}{nm}E"
    keyed = (key.tuple(), SOURCES)

    def body(args):
        lds = fx.SharedAllocator().allocate(Lds)
        smem = lds.mid.peek()
        a = dict(zip(ARGS64, args[:len(ARGS64)]))
        a32 = dict(zip(ARGS32, args[len(ARGS64):]))
        tid = fresh(fx.thread_idx.x)
        c = {"key": key, "a": a, "a32": a32, "tid": tid, "lane": tid % 64, "wave": tid // 64,
             "bid": fx.block_idx.x, "lw": smem.w.ptr}
        for n_ in ("proj", "convw", "wfb", "wgb", "dtb", "alog", "nw", "slots", "nacc", "qsl", "y", "tl"):
            c["r_" + n_] = rsrc_m(a[n_])
        c["alog"] = fmath.exp(ldf(c["r_alog"], fx.block_idx.x // key.cpr))
        run(c)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kmid(proj: Int64, conv_state: Int64, convw: Int64, wfb: Int64, wgb: Int64, dtb: Int64, alog: Int64,
             nw: Int64, rec_state: Int64, slots: Int64, nacc: Int64, qsl: Int64, y: Int64, tl: Int64, proj_s: Int32,
             conv_slot: Int32, conv_row: Int32, rec_slot: Int32, slots_s: Int32, y_s: Int32):
        _ = keyed
        body([proj, conv_state, convw, wfb, wgb, dtb, alog, nw, rec_state, slots, nacc, qsl, y, tl, proj_s,
              conv_slot, conv_row, rec_slot, slots_s, y_s])

    @flyc.jit
    def launch(proj: Int64, conv_state: Int64, convw: Int64, wfb: Int64, wgb: Int64, dtb: Int64, alog: Int64,
               nw: Int64, rec_state: Int64, slots: Int64, nacc: Int64, qsl: Int64, y: Int64, tl: Int64,
               proj_s: Int32, conv_slot: Int32, conv_row: Int32, rec_slot: Int32, slots_s: Int32, y_s: Int32,
               stream: fx.Stream = _STREAM):
        _ = keyed
        kmid(proj, conv_state, convw, wfb, wgb, dtb, alog, nw, rec_state, slots, nacc, qsl, y, tl, proj_s,
             conv_slot, conv_row, rec_slot, slots_s, y_s).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


class KdaMid:
    """Runner: one per process, a build per shape."""

    def __init__(self, heads, lb=-5.0, eps=1e-5):
        self.heads, self.lb, self.eps = heads, lb, eps
        self._k = {}

    def _tl(self, dev):
        if "tl" not in self._k:
            self._k["tl"] = torch.zeros(BLOCKS * 8, dtype=torch.int64, device=dev)
        return self._k["tl"]

    def kernel(self, key):
        t = key.tuple()
        if t not in self._k:
            self._k[t] = build_mid(key)
        return self._k[t]

    def __call__(self, proj, w, conv_state, rec_state, slots, y, nacc=None, qsl=None, tm=1, tl=None, raw=0):
        """proj [M, 3P + H + 256] bf16 (in_proj out), w: KdaWeights, conv_state [slots, >= 2 + tm, 3P] bf16
        (stride(2) 1), rec_state [slots, H, 128, 128] bf16 (inner contiguous), slots [N] or [N, 1 + drafts] int32,
        y [M, P] bf16 (out). Verify steps (tm > 1): nacc [N] int32 (num_accepted_tokens), qsl [N + 1] int32
        (query_start_loc) or None for rows n tm + t; raw: the drafts' inputs' offset in a slot, bf16 elements
        (kda_spec.raw_off: the page padding with prefix caching)."""
        from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

        m = proj.shape[0]
        H = self.heads
        P = H * HD
        n = slots.shape[0]
        ns = slots.shape[1] if slots.dim() == 2 else 1
        assert proj.shape[1] == 3 * P + H + 2 * HD and proj.stride(1) == 1 and proj.dtype == torch.bfloat16
        assert conv_state.stride(2) == 1 and conv_state.shape[2] == 3 * P and conv_state.shape[1] >= 2 + tm
        assert rec_state.shape[1:] == (H, HD, HD) and rec_state.stride()[1:] == (HD * HD, HD, 1)
        assert rec_state.dtype == torch.bfloat16 and (raw > 0 or rec_state.stride(0) >= H * DRAFT)
        assert y.shape == (m, P) and y.stride(1) == 1 and slots.dtype == torch.int32
        assert slots.dim() == 1 or slots.stride(1) == 1
        assert tm == 1 or (nacc is not None and ns >= tm)
        key = MidKey(m, n, H, tm, ns, qsl is not None, nacc is not None, self.lb, self.eps, raw if tm > 1 else 0)
        _run_compiled(
            self.kernel(key),
            proj.data_ptr(), conv_state.data_ptr(), w.conv_w.data_ptr(), w.w_fb.data_ptr(), w.w_gb.data_ptr(),
            w.dt_bias.data_ptr(), w.a_log.data_ptr(), w.norm_w.data_ptr(), rec_state.data_ptr(), slots.data_ptr(),
            (nacc if nacc is not None else slots).data_ptr(), (qsl if qsl is not None else slots).data_ptr(),
            y.data_ptr(), (tl if tl is not None else (self._tl(y.device) if TL else y)).data_ptr(), proj.stride(0), conv_state.stride(0), conv_state.stride(1), rec_state.stride(0),
            slots.stride(0) if slots.dim() == 2 else 1, y.stride(0), torch.cuda.current_stream(),
        )  # fmt: skip
