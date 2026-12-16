# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The attention split / combine follow vLLM's DeepSeek-V4.1 mono attention `back` (models/deepseek_v41/amd/mono/
# attention/back.py: stage_split, stage_combine), itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at
# 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.
"""An MLA layer's decode step from the absorbed query to the rank's o_proj partial as one persistent launch
(mlamono POST). 256 CTAs x 512 threads.

Stage A, tasks (row r, chunk ch of CK keys), CTA b takes tasks b, b + 256, ..: flash-decoding of the chunk for all
32 heads. Wave (head tile, key tile) loads its 16 keys' bf16 rows (1 KB each, 64-bit addresses), QK by bf16 MFMA
(keys x heads), the chunk's max / sum per head, p (bf16) and the raw rows in LDS; PV with wave w on dims 64 w ..
(MFMA 16x16x16, A = 4 keys of 4 dims a lane). The chunk's partial (f32, unnormalised) and (max, sum) per head are
plain stores behind a tagged flag.

Stage B, CTA (head h, slice s; bid mod 8 = h mod 8): rows r = s, s + 8 combined (the row's live chunks; f32, then
bf16 as vLLM's attention output) and published as tagged bf16 pairs; then W_UV for the head's 32 columns 32 s .. of all
rows (bf16 MFMA, W_UV^T rows x rows) -> v (tagged bf16 pairs).

Stage C, CTA b: o_proj columns 16 b .. over K = 8192 (wave w: K 1024 w ..), its first `opre` weight steps loaded at
the start -> the partial [M, 4096] bf16 (the layer's o_proj GEMM output, before vLLM's all-reduce)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.attention.device import gload
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    CM_NT,
    fresh,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    hw_exp2,
    memrealtime,
    mfma_bf16,
    rsrc,
    traced,
    xshfl,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, WAVES

from .idx import EPOCH_WORDS, _epoch, epoch_begin, epoch_end, ld, ldi, rsrc_m  # noqa: F401
from .shape import DL, DV, NH as NH_MAX, NO, XCDS, PostBuild

ARGS64 = ("q", "kv", "kvind", "indptr", "wuvt", "wo", "out", "scratch", "epoch", "dbg", "tl")
ARGS32 = ("q_s", "scale2", "out_s", "q_hs")
TL_STAGES = ("start", "attn", "comb", "wuv", "oproj", "a_loaded", "a_pv", "end")
TL_COLS = 8
NEG = -3.0e38
CKMAX = 64
RAW_ROW = DL // 2 + 8  # LDS words a raw key row (bf16 512 + pad: 2-way bank conflicts at most)
W_RAW = 0
W_Q = W_RAW + CKMAX * RAW_ROW  # the row's q, up to 32 heads x RAW_ROW
P_ROW = CKMAX // 2 + 2  # words a head's p row
W_P = W_Q + NH_MAX * RAW_ROW
W_ST = W_P + NH_MAX * P_ROW  # chunk max per (head tile, key tile, head)
W_LST = W_ST + 2 * 4 * 16  # chunk sums
W_RED = W_LST + 2 * 4 * 16  # wave partials [8][2][64][4]
W_WORDS = W_RED + WAVES * 2 * 64 * 4
CG = 16  # chunks combined a batch
HALF = THREADS // 2  # waves 0-3 store, waves 4-7 poll (stage B)


@traced
def mark(c, k):
    if const_expr(c["key"].timeline):  # noqa: SIM102
        if c["tid"] == 0:
            t = memrealtime()
            wv = fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32)
            bo.buffer_store(wv, rsrc(c["a"]["tl"]), (c["bid"] * TL_COLS + k) * 2)


@traced
def _spin2(load_l2, load_dev, pending):
    v = load_l2()
    it = fx.Int32(0)
    while pending(v):
        rocdl.s_sleep(1)
        v = load_dev()
        it = it + 1
    return v, it


def poll_l2(c, specs, batch=16):
    """A tagged poll whose first pass reads through the XCD's L2; a stale tag falls back to device-scope polls (the
    result is always the live data: tags carry the epoch)."""
    if const_expr(len(specs) > batch):
        return poll_l2(c, specs[:batch], batch) + poll_l2(c, specs[batch:], batch)
    tag = c["mb"].tag

    def load(cm):
        def f():
            words = []
            for a, i, n in specs:
                w = fx.Vector(bo.buffer_load(rsrc(a.value), fx.Int32(i) * 2, vec_width=2 * n, dtype=T.i32,
                                             cache_modifier=cm))
                words += [w[e] for e in range(2 * n)]
            return fx.Vector.from_elements(words, fx.Int32)
        return f

    nw = sum(2 * n for _, _, n in specs)

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, nw, 2):
            bad = bad | (v[e] != tag)
        return bad

    v, it = _spin2(load(0), load(CM_DEV), pending)
    if const_expr(c["key"].timeline):
        c["spins"].append(it)
    outs, e = [], 0
    for _, _, n in specs:
        outs.append([v[e + 2 * q] for q in range(n)])
        e += 2 * n
    return outs


def zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


# ---------------------------------------------------------------- weights
def wuv_loads(c):
    """This CTA's W_UV^T slice (stage B): column tile ct, K step ks of wave w (dims 64 w + 32 ks ..)."""
    lane, wave = c["lane"], c["wave"]
    g, r16 = lane // 16, lane % 16
    h, s = head_slice(c["bid"])
    h = fx.min(h, fx.Int32(c["key"].heads - 1))  # CTAs past heads x 8 have no slice: harmless loads
    wu = []
    for ct in range(2):
        row = h * DV + s * 32 + ct * 16 + r16
        for ks in range(2):
            wu.append(ld(c["r_wuvt"], (row * DL + 64 * wave + 32 * ks + 8 * g) // 2, 4, CM_NT))
    return wu


def wo_loads(c, st0, st1, z):
    """o_proj weight steps st0 .. st1 - 1 of wave w (columns 16 b ..; K 1024 w + 32 st ..); `z` (0) ties the loads
    after the attention's (the load counter retires in order: issued first, they would hold the attention up)."""
    lane, wave, bid = c["lane"], c["wave"], c["bid"]
    g, r16 = lane // 16, lane % 16
    orow = bid * 16 + r16
    NV = c["key"].nv
    return [ld(c["r_wo"], (orow * NV + (NV // WAVES) * wave + 32 * st + 8 * g) // 2 + z, 4, CM_NT)
            for st in range(st0, st1)]


def head_slice(bid):
    """CTA -> (head, column slice) of stage B: a head's 8 slices on one XCD."""
    x = bid % XCDS
    y = bid // XCDS
    return x + XCDS * (y // 8), y % 8


# ---------------------------------------------------------------- stage A: attention splits
BK = 64  # keys a block (a split loops over its blocks)
PF = int(__import__('os').environ.get('GLM53F_POST_PF', '2'))  # blocks in flight a CTA
W_MRUN = W_RED  # running max / sum / rescale per head (stage A only)


def blk_loads(c, base, kidx, j):
    """Block j's key rows: wave w rows 8 w + i (i < 8), one row an instruction (lane l: bytes 16 l ..: whole lines).
    kidx[j]: lane i % 8 holds row 8 w + i's KV slot."""
    lane = c["lane"]
    out = []
    for i in range(8):
        slot = fx.Int32(rocdl.readlane(T.i32, fx.Int32(kidx[j]).ir_value(), fx.Int32(i).ir_value()))
        out.append(gload(c["a"]["kv"] + fx.Int64(slot) * fx.Int64(DL * 2) + fx.Int64(lane * 16), 4))
    return out


def blk_store(c, kw):
    lane, wave, lw = c["lane"], c["wave"], c["lw"]
    for i in range_constexpr(8):
        fx.ptr_store(kw[i], lw + W_RAW + (wave * 8 + i) * RAW_ROW + 4 * lane)


@traced
def stage_attn(c):
    """CTA b < tasks: row r = b % M, split sp = b // M (keys sp * ck ..): its 64-key blocks with an online softmax
    (the next block's rows load during this block's math), one partial and (max, sum) per head at the end."""
    key = c["key"]
    m, nc, ck = key.tokens, key.chunks, key.ck
    NH = key.heads
    HT = NH // 16  # head tiles (waves 4-7 compute QK only with 2)
    nb = ck // BK
    lane, wave, tid, bid = c["lane"], c["wave"], c["tid"], c["bid"]
    g, r16 = lane // 16, lane % 16
    lw = c["lw"]
    if bid < key.tasks:
        r = bid % m
        sp = bid // m
        i0 = ldi(c["r_indptr"], r)
        n = ldi(c["r_indptr"], r + 1) - i0
        k00 = sp * ck
        if (n <= 0) & (sp == 0):
            # a row without keys (graph padding): split 0 publishes (NEG, 1) and a zero partial, so the combine
            # always has a live split to poll and writes o = 0 (else the combine would wait on it forever)
            if tid < NH:
                spi = ((r * nc) * NH + tid) * 2
                c["put"](c["pstat"], spi, fx.Float32(NEG))
                c["put"](c["pstat"], spi + 1, fx.Float32(1.0))
            tb0 = (r * nc) * NH * DL
            for i in range_constexpr(NH * DL // 4 // THREADS):
                c["mb"].put_words(c["part"], (tb0 + 4 * (i * THREADS + tid)) // 2, [fx.Int32(0), fx.Int32(0)])
        if k00 < n:
            kidx = [ldi(c["r_kvind"], i0 + fx.max(fx.min(k00 + j * BK + wave * 8 + lane % 8, n - 1), fx.Int32(0)))
                    for j in range(nb)]
            kq = [blk_loads(c, None, kidx, j) for j in range(min(PF, nb))]  # blocks in flight
            if tid < NH * 16:
                qb = r * c["a32"]["q_s"] + (tid // 16) * c["a32"]["q_hs"] + (tid % 16) * 32
                qw = [ld(c["r_q"], (qb + 8 * i) // 2, 4) for i in range(4)]
                for i in range_constexpr(4):
                    fx.ptr_store(qw[i], lw + W_Q + (tid // 16) * RAW_ROW + (tid % 16) * 16 + 4 * i)
            if tid < NH:
                fx.ptr_store(fx.Vector.from_elements([fx.Float32(NEG), fx.Float32(0.0), fx.Float32(1.0),
                                                      fx.Float32(0.0)], fx.Float32), lw + W_MRUN + tid * 4)
            hgi = wave // 4
            kt = wave % 4
            hgi2 = hgi % HT  # the head tile this wave computes (waves 4-7 repeat tile 0 with 16 heads)
            head = hgi2 * 16 + r16
            scale2 = fx.Int32(c["a32"]["scale2"]).bitcast(fx.Float32)
            accs = [[zero4() for _ in range(4)] for _ in range(HT)]
            v4 = fx.Vector.make_type(4, fx.Int32)
            for j in range_constexpr(nb):
                gpu.barrier()  # the previous block's PV is done with the raw rows
                blk_store(c, kq[0])
                kq = kq[1:]
                if const_expr(j + PF < nb):
                    kq.append(blk_loads(c, None, kidx, j + PF))
                gpu.barrier()
                k0 = k00 + j * BK
                kb = k0 + kt * 16 + 4 * g
                # with 16 heads waves 4-7 repeat waves 0-3's head tile (no branch around values: FlyDSL); stores guarded
                own = hgi < HT
                acc = zero4()
                ka = lw + W_RAW + (kt * 16 + r16) * RAW_ROW + 4 * g
                qa = lw + W_Q + head * RAW_ROW + 4 * g
                for st in range_constexpr(DL // 32):
                    a_ = fx.Vector(fx.ptr_load(ka + 16 * st, result_type=v4))
                    b_ = fx.Vector(fx.ptr_load(qa + 16 * st, result_type=v4))
                    acc = mfma_bf16(a_.bitcast(fx.BFloat16), b_.bitcast(fx.BFloat16), acc)
                sv = [fx.Float32((kb + e < n).select(acc[e] * scale2, fx.Float32(NEG))) for e in range(4)]
                mw = butterfly(fx.max(fx.max(sv[0], sv[1]), fx.max(sv[2], sv[3])), (16, 32), fx.max)
                if (g == 0) & own:
                    fx.ptr_store(mw, lw + W_ST + (hgi * 4 + kt) * 16 + r16)
                gpu.barrier()
                mh = fx.ptr_load(lw + W_MRUN + head * 4)
                for j2 in range_constexpr(4):
                    mh = fx.max(mh, fx.ptr_load(lw + W_ST + (hgi2 * 4 + j2) * 16 + r16))
                p = [fx.Float32((kb + e < n).select(hw_exp2(sv[e] - mh), fx.Float32(0.0))) for e in range(4)]
                lsum = (p[0] + p[1]) + (p[2] + p[3])
                lsum = lsum + xshfl(lsum, 16)
                lsum = lsum + xshfl(lsum, 32)
                pw = fx.Vector.from_elements(p, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
                if own:
                    fx.ptr_store(fx.Vector.from_elements([pw[0], pw[1]], fx.Int32),
                                 lw + W_P + head * P_ROW + (kt * 16 + 4 * g) // 2)
                if (g == 0) & own:
                    fx.ptr_store(lsum, lw + W_LST + (hgi * 4 + kt) * 16 + r16)
                gpu.barrier()
                if tid < NH:
                    ht = tid // 16
                    hr = tid % 16
                    st4 = fx.Vector(fx.ptr_load(lw + W_MRUN + tid * 4, result_type=fx.Vector.make_type(4, fx.Float32)))
                    mn = st4[0]
                    ll = fx.Float32(0.0)
                    for j2 in range_constexpr(4):
                        mn = fx.max(mn, fx.ptr_load(lw + W_ST + (ht * 4 + j2) * 16 + hr))
                        ll = ll + fx.ptr_load(lw + W_LST + (ht * 4 + j2) * 16 + hr)
                    al = hw_exp2(st4[0] - mn)
                    fx.ptr_store(fx.Vector.from_elements([mn, st4[1] * al + ll, al, fx.Float32(0.0)], fx.Float32),
                                 lw + W_MRUN + tid * 4)
                gpu.barrier()
                # PV: wave w dims 64 w + 4 r16 + dt; lane (r16, g) keys 4 g + i of a key tile; accs rescaled first
                for ht2 in range_constexpr(HT):
                    al = fx.ptr_load(lw + W_MRUN + (ht2 * 16 + r16) * 4 + 2)
                    for dt in range_constexpr(4):
                        accs[ht2][dt] = accs[ht2][dt] * fx.Vector.filled(4, al, fx.Float32)
                for kt2 in range_constexpr(4):
                    rb0 = lw + W_RAW + (kt2 * 16 + 4 * g) * RAW_ROW + (64 * wave + 4 * r16) // 2
                    vv = []
                    for i in range_constexpr(4):
                        w2 = fx.Vector(fx.ptr_load(rb0 + i * RAW_ROW, result_type=fx.Vector.make_type(2, fx.Int32)))
                        a0, a1 = bf2_f32(w2[0])
                        a2, a3 = bf2_f32(w2[1])
                        vv.append([a0, a1, a2, a3])
                    av = [fx.Vector.from_elements([vv[i][dt] for i in range(4)], fx.Float32).to(fx.BFloat16)
                          .bitcast(fx.Int16) for dt in range(4)]
                    for ht2 in range_constexpr(HT):
                        pb = fx.Vector(fx.ptr_load(lw + W_P + (ht2 * 16 + r16) * P_ROW + (kt2 * 16 + 4 * g) // 2,
                                                   result_type=fx.Vector.make_type(2, fx.Int32))).bitcast(fx.Int16)
                        for dt in range_constexpr(4):
                            accs[ht2][dt] = fx.Vector(
                                rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [av[dt], pb, accs[ht2][dt]]))
            mark(c, 6)
            # the split's (max, sum) per head, its partial as bf16 pairs via LDS, out as tagged pairs by
            # consecutive threads (whole lines)
            gpu.barrier()  # the PV is done with the raw rows
            if tid < NH:
                st4 = fx.Vector(fx.ptr_load(lw + W_MRUN + tid * 4, result_type=fx.Vector.make_type(4, fx.Float32)))
                spi = ((r * nc + sp) * NH + tid) * 2
                c["put"](c["pstat"], spi, st4[0])
                c["put"](c["pstat"], spi + 1, st4[1])
            for ht2 in range_constexpr(HT):
                hw = lw + W_RAW + (ht2 * 16 + r16) * (DL // 2) + 32 * wave + 8 * g
                for e in range_constexpr(4):
                    fx.ptr_store(fx.Vector.from_elements([bf16_pair(accs[ht2][0][e], accs[ht2][1][e]),
                                                          bf16_pair(accs[ht2][2][e], accs[ht2][3][e])], fx.Float32),
                                 hw + 2 * e)
            gpu.barrier()
            if const_expr(key.tk != 12):
                tb = (r * nc + sp) * NH * DL
                for i in range_constexpr(NH * DL // 4 // THREADS):
                    q = i * THREADS + tid  # pairs 2 q, 2 q + 1
                    wv = fx.Vector(fx.ptr_load(lw + W_RAW + 2 * q, result_type=fx.Vector.make_type(2, fx.Int32)))
                    c["mb"].put_words(c["part"], (tb + 4 * q) // 2, [wv[0], wv[1]])


# ---------------------------------------------------------------- stage B: combine + W_UV
@traced
def combine_row(c, r, h):
    """(row r, head h): thread t pairs dims 2 (t % 256) .. on chunks of parity t // 256, merged (f32), the halves
    joined in LDS, bf16 -> o pairs."""
    key = c["key"]
    nc, ck = key.chunks, key.ck
    NH = key.heads
    tid = c["tid"]
    lw = c["lw"]
    i0 = ldi(c["r_indptr"], r)
    n = ldi(c["r_indptr"], r + 1) - i0
    nlive = fx.max((n + ck - 1) // ck, fx.Int32(1))  # >= 1: a row without keys has split 0 (zeros)
    # phase 1 (cheap): thread u < nlive waits for chunk u's stats and its last partial pair of head h (the
    # producer's last store); phase 2 then normally finds every pair in one pass (a full poll re-reads all of them)
    if tid < nlive:
        c["poll"]([(c["pstat"], ((r * nc + tid) * NH + h) * 2, 2),
                   (c["part"], ((r * nc + tid) * NH + h) * (DL // 2) + DL // 2 - 1, 1)])
    gpu.barrier()
    pp = tid % 256
    hf = tid // 256
    mrun = fx.Float32(NEG)
    lrun = fx.Float32(0.0)
    a0 = fx.Float32(0.0)
    a1 = fx.Float32(0.0)
    for g0 in range_constexpr(0, nc, 2 * CG):
        chs = [fx.min(fx.Int32(g0 + 2 * j) + hf, nlive - 1) for j in range(CG)]
        live = [(fx.Int32(g0 + 2 * j) + hf) < nlive for j in range(CG)]
        specs = [(c["pstat"], ((r * nc + chs[j]) * NH + h) * 2, 2) for j in range(CG)]
        specs += [(c["part"], ((r * nc + chs[j]) * NH + h) * (DL // 2) + pp, 1) for j in range(CG)]
        ws = c["poll"](specs, batch=2 * CG)
        ms = [fx.Float32(live[j].select(ws[j][0].bitcast(fx.Float32), fx.Float32(NEG))) for j in range(CG)]
        mg = mrun
        for j in range_constexpr(CG):
            mg = fx.max(mg, ms[j])
        so = hw_exp2(mrun - mg)
        a0 = a0 * so
        a1 = a1 * so
        lrun = lrun * so
        for j in range_constexpr(CG):
            wgt = fx.Float32(live[j].select(hw_exp2(ms[j] - mg), fx.Float32(0.0)))
            lo, hi = bf2_f32(ws[CG + j][0])
            a0 = a0 + lo * wgt
            a1 = a1 + hi * wgt
            lrun = lrun + ws[j][1].bitcast(fx.Float32) * wgt
        mrun = mg
    gpu.barrier()  # W_RED free (the previous row's joins)
    if hf == 1:
        fx.ptr_store(fx.Vector.from_elements([mrun, lrun, a0, a1], fx.Float32), lw + W_RED + pp * 4)
    gpu.barrier()
    if hf == 0:
        ov = fx.Vector(fx.ptr_load(lw + W_RED + pp * 4, result_type=fx.Vector.make_type(4, fx.Float32)))
        mg = fx.max(mrun, ov[0])
        s0 = hw_exp2(mrun - mg)
        s1 = hw_exp2(ov[0] - mg)
        lt = lrun * s0 + ov[1] * s1
        o0 = (a0 * s0 + ov[2] * s1) / lt
        o1 = (a1 * s0 + ov[3] * s1) / lt
        c["put"](c["o"], (r * NH + h) * (DL // 2) + pp, bf16_pair(o0, o1))


@traced
def combine_rows(c, h, s):
    """More than 8 rows: rows s + 8 rr of head h, thread t pairs dims 2 (t % 256) .. of the rows rr = t // 256,
    t // 256 + 2, ..: all of its rows' splits in one poll (32 specs), bf16 -> o pairs."""
    key = c["key"]
    m, nc, ck = key.tokens, key.chunks, key.ck
    NH = key.heads
    tid = c["tid"]
    pp = tid % 256
    hf = tid // 256
    nr = -(-m // 8)
    nh = -(-nr // 2)
    rows, oks, lives, specs = [], [], [], []
    for rh in range_constexpr(nh):
        rr = hf + 2 * rh
        r = fx.min(s + 8 * rr, fx.Int32(m - 1))
        rows.append(r)
        oks.append((s + 8 * rr) < m)
        i0 = ldi(c["r_indptr"], r)
        n = ldi(c["r_indptr"], r + 1) - i0
        nlive = fx.max((n + ck - 1) // ck, fx.Int32(1))  # >= 1: a row without keys has split 0 (zeros)
        lives.append([fx.Int32(j) < nlive for j in range(nc)])
        chs = [fx.min(fx.Int32(j), nlive - 1) for j in range(nc)]
        specs += [(c["pstat"], ((r * nc + chs[j]) * NH + h) * 2, 2) for j in range(nc)]
        specs += [(c["part"], ((r * nc + chs[j]) * NH + h) * (DL // 2) + pp, 1) for j in range(nc)]
    ws = c["poll"](specs, batch=32)
    for rh in range_constexpr(nh):
        w0 = ws[2 * nc * rh: 2 * nc * (rh + 1)]
        live = lives[rh]
        ms = [fx.Float32(live[j].select(w0[j][0].bitcast(fx.Float32), fx.Float32(NEG))) for j in range(nc)]
        mg = ms[0]
        for j in range_constexpr(1, nc):
            mg = fx.max(mg, ms[j])
        a0 = fx.Float32(0.0)
        a1 = fx.Float32(0.0)
        lt = fx.Float32(0.0)
        for j in range_constexpr(nc):
            wgt = fx.Float32(live[j].select(hw_exp2(ms[j] - mg), fx.Float32(0.0)))
            lo, hi = bf2_f32(w0[nc + j][0])
            a0 = a0 + lo * wgt
            a1 = a1 + hi * wgt
            lt = lt + w0[j][1].bitcast(fx.Float32) * wgt
        if oks[rh]:
            c["put"](c["o"], (rows[rh] * NH + h) * (DL // 2) + pp, bf16_pair(a0 / lt, a1 / lt))


@traced
def wuv_tiles(c, h, s):
    """W_UV past 16 rows: the CTA's W_UV^T slice (32 columns x 512) in LDS; wave w = token tile w // kp, K part
    w % kp (kp = 8 / tiles), 16 / kp K steps of both column tiles; parts summed in LDS."""
    key = c["key"]
    m = key.tokens
    NH, NV = key.heads, key.nv
    lane, wave, tid = c["lane"], c["wave"], c["tid"]
    g, r16 = lane // 16, lane % 16
    lw = c["lw"]
    ntt = -(-m // 16)
    kp = max(1, WAVES // ntt)
    nst = (DL // 32) // kp
    # the slice: 32 rows x 1 KB, thread t row t // 16, 64 B (t % 16) ..
    wrow = h * DV + s * 32 + tid // 16
    wsl = [ld(c["r_wuvt"], (wrow * DL + (tid % 16) * 32 + 8 * i) // 2, 4, CM_NT) for i in range(4)]
    tt = wave // kp
    kq = wave % kp
    tok = fx.min(tt * 16 + r16, fx.Int32(m - 1))
    ob = (tok * NH + h) * (DL // 2) + 4 * g
    ws = poll_l2(c, [(c["o"], ob + 16 * (kq * nst + st) + 2 * q, 2) for st in range(nst) for q in range(2)],
                 batch=32)
    gpu.barrier()  # the combine is done with the LDS
    for i in range_constexpr(4):
        fx.ptr_store(wsl[i], lw + W_RAW + (tid // 16) * RAW_ROW + (tid % 16) * 16 + 4 * i)
    gpu.barrier()
    v4 = fx.Vector.make_type(4, fx.Int32)
    for ct in range_constexpr(2):
        acc = zero4()
        for st in range_constexpr(nst):
            k = kq * nst + st
            a_ = fx.Vector(fx.ptr_load(lw + W_RAW + (ct * 16 + r16) * RAW_ROW + 16 * k + 4 * g, result_type=v4))
            bv = fx.Vector.from_elements(ws[2 * st] + ws[2 * st + 1], fx.Int32)
            acc = mfma_bf16(a_.bitcast(fx.BFloat16), bv.bitcast(fx.BFloat16), acc)
        fx.ptr_store(acc, lw + W_RED + ((wave * 2 + ct) * 64 + lane) * 4)
    gpu.barrier()
    for rd in range_constexpr(-(-ntt * 256 // THREADS)):
        q = rd * THREADS + tid
        t2 = q // 256
        rem = q % 256
        t = rem // 16
        ct = (rem // 8) % 2
        cp = rem % 8
        vs = []
        for e2 in range_constexpr(2):
            j = cp * 2 + e2
            src = 16 * (j // 4) + t
            v = fx.Float32(0.0)
            for kk in range_constexpr(kp):
                v = v + fx.ptr_load(lw + W_RED + (((t2 * kp + kk) * 2 + ct) * 64 + src) * 4 + j % 4)
            vs.append(v)
        row = t2 * 16 + t
        if (q < ntt * 256) & (row < m):
            col = h * DV + s * 32 + ct * 16 + cp * 2
            if const_expr(key.oproj):
                c["put"](c["v"], (row * NV + col) // 2, bf16_pair(vs[0], vs[1]))
            else:
                bo.buffer_store(bf16_pair(vs[0], vs[1]), c["r_out"], (row * c["a32"]["out_s"] + col) // 2)


@traced
def stage_wuv(c):
    wu = wuv_loads(c)
    h, s = head_slice(c["bid"])
    if h < c["key"].heads:  # CTA-uniform: with 16 heads CTAs 128..255 have no slice
        wuv_slice(c, wu, h, s)


@traced
def wuv_slice(c, wu, h, s):
    key = c["key"]
    m = key.tokens
    NH, NV = key.heads, key.nv
    lane, wave, tid = c["lane"], c["wave"], c["tid"]
    g, r16 = lane // 16, lane % 16
    if const_expr(m <= 8):
        if s < m:
            combine_row(c, s, h)
    else:
        combine_rows(c, h, s)
    mark(c, 2)
    if const_expr(key.tk == 1):
        return
    if const_expr(16 < m <= 32):  # the LDS W_UV path at 17..32 rows only
        wuv_tiles(c, h, s)
        mark(c, 3)
        return
    lw = c["lw"]
    ntt = -(-m // 16)
    specs = []
    for tt in range_constexpr(ntt):
        tok = fx.min(tt * 16 + r16, fx.Int32(m - 1))
        ob = (tok * NH + h) * (DL // 2) + (64 * wave + 8 * g) // 2
        specs += [(c["o"], ob + 16 * ks + 2 * q, 2) for ks in range(2) for q in range(2)]
    ws = poll_l2(c, specs, batch=32)
    for tt in range_constexpr(ntt):
        bv = [fx.Vector.from_elements(ws[4 * tt + 2 * ks] + ws[4 * tt + 2 * ks + 1], fx.Int32).bitcast(fx.BFloat16)
              for ks in range(2)]
        if const_expr(tt > 0):
            gpu.barrier()  # the previous tile's sums are read
        for ct in range_constexpr(2):
            acc = zero4()
            for ks in range_constexpr(2):
                acc = mfma_bf16(wu[ct * 2 + ks].bitcast(fx.BFloat16), bv[ks], acc)
            fx.ptr_store(acc, lw + W_RED + ((wave * 2 + ct) * 64 + lane) * 4)
        gpu.barrier()
        if tid < 256:  # (row t, column tile ct, column pair cp): consecutive threads, consecutive pairs
            t = tid // 16
            ct = (tid // 8) % 2
            cp = tid % 8
            vs = []
            for e2 in range_constexpr(2):
                j = cp * 2 + e2
                src = 16 * (j // 4) + t
                v = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    v = v + fx.ptr_load(lw + W_RED + ((w * 2 + ct) * 64 + src) * 4 + j % 4)
                vs.append(v)
            row = tt * 16 + t
            if row < m:
                col = h * DV + s * 32 + ct * 16 + cp * 2
                if const_expr(key.oproj):
                    c["put"](c["v"], (row * NV + col) // 2, bf16_pair(vs[0], vs[1]))
                else:
                    bo.buffer_store(bf16_pair(vs[0], vs[1]), c["r_out"], (row * c["a32"]["out_s"] + col) // 2)
    mark(c, 3)


# ---------------------------------------------------------------- stage C: o_proj
@traced
def stage_oproj(c, wo):
    """o_proj columns 16 b ..: four rounds of 8 K steps a wave (K 1024 w + 256 rd ..): the round's v (exact rows)
    polled into LDS, then its MFMAs; the next round's weights issued between the two (the load counter retires in
    order: a poll waits for every load issued before it, so the weights in flight stay one round deep, 32 VGPRs)."""
    key = c["key"]
    m = key.tokens
    lane, wave, tid, bid = c["lane"], c["wave"], c["tid"], c["bid"]
    g, r16 = lane // 16, lane % 16
    lw = c["lw"]
    NH, NV = key.heads, key.nv
    ok_steps = NV // 32 // WAVES  # o_proj K steps a wave: 32 (32 heads) / 16 (16 heads)
    rounds = ok_steps // 8
    sr = ok_steps // rounds  # 8 K steps a round
    pw_ = sr * 16  # pairs a row a round
    nsp = m * pw_ // 2 // 64  # 2-pair specs a lane a round
    vb = lw + W_RAW + wave * (m * pw_)
    tok = fx.min(r16, fx.Int32(m - 1))
    acc = zero4()
    if const_expr(key.tk not in (3, 14)):  # phase 1 (cheap): thread t waits for producer t's last v pair (row m - 1)
        if tid < NH * 8:  # the CTAs with a stage-B slice
            ph, ps = head_slice(tid)
            c["poll"]([(c["v"], ((m - 1) * NV + ph * DV + ps * 32 + 30) // 2, 1)])
    gpu.barrier()  # and stage B is done with the LDS
    wcur = wo_loads(c, 0, sr, 0)
    for rd in range_constexpr(rounds):
        k0 = (NV // WAVES) * wave + rd * sr * 32
        specs, dst = [], []
        for i in range_constexpr(nsp):
            q = lane + 64 * i
            tk = q // (pw_ // 2)
            jj = (q % (pw_ // 2)) * 2
            specs.append((c["v"], tk * (NV // 2) + k0 // 2 + jj, 2))
            dst.append(tk * pw_ + jj)
        if const_expr(key.tk in (3, 14)):
            ws = [[fx.Int32(0)] * 2 for _ in range(nsp)]
        else:
            ws = poll_l2(c, specs)
        for i in range_constexpr(nsp):
            fx.ptr_store(fx.Vector.from_elements(ws[i], fx.Int32), vb + dst[i])
        wnext = wo_loads(c, (rd + 1) * sr, (rd + 2) * sr, 0) if rd + 1 < rounds else []
        gpu.barrier()
        for k in range_constexpr(sr):
            bw = fx.Vector(fx.ptr_load(vb + tok * pw_ + 16 * k + 4 * g, result_type=fx.Vector.make_type(4, fx.Int32)))
            acc = mfma_bf16(wcur[k].bitcast(fx.BFloat16), bw.bitcast(fx.BFloat16), acc)
        gpu.barrier()
        wcur = wnext
    if const_expr(key.timeline):
        tot = fx.Int32(0)
        for x in c["spins"]:
            tot = tot + x
        if tid == 0:
            bo.buffer_store(tot, rsrc(c["a"]["tl"]), (bid * TL_COLS + 6) * 2 + 1)
    fx.ptr_store(acc, lw + W_RED + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < 128:  # (row t, column pair cp)
        t = tid // 8
        cp = tid % 8
        vs = []
        for e2 in range_constexpr(2):
            j = cp * 2 + e2
            src = 16 * (j // 4) + t
            v = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                v = v + fx.ptr_load(lw + W_RED + (w * 64 + src) * 4 + j % 4)
            vs.append(v)
        if t < m:
            bo.buffer_store(bf16_pair(vs[0], vs[1]), c["r_out"], (t * c["a32"]["out_s"] + bid * 16 + cp * 2) // 2)


@traced
def run(c):
    key = c["key"]
    mark(c, 0)
    if const_expr(key.tk == 11):
        return
    if const_expr(key.tk not in (3, 10)):
        stage_attn(c)
    mark(c, 1)
    if const_expr(key.tk not in (3, 4, 10, 11, 12, 13)):
        stage_wuv(c)
    if const_expr(key.oproj and key.tk in (0, 3, 14)):
        stage_oproj(c, [])
    mark(c, 4)
