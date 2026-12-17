# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# stages/seam.py), itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM)
# at 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/attn_pre.py / attn_post.py
"""GLM-5.3-Flash's FFN seam in front of the MoE launch (`MoeBuild.seam`): from
the attention's unreduced o_proj partial, the 4-stream residual and the previous
seam's post / comb mixes to the MoE's normed input rows, the new residual and
this seam's post / comb mixes. GLM's mHC is not delayed: the layer input is
collapsed with this seam's own pre mix, so the norm follows the gate on one CTA
a token.

    push    (128, 32 hidden columns): this rank's partial to every rank's ATTN
            region (tagged pairs, system scope)
    slice   (128): the TP partials summed in rank order (fp32 -> bf16: the
            all-reduce's value), then for each token and stream o the post fold
            R_new = fma(x, post_o, r_0 comb[0][o]), fma(r_h, comb[h][o], .) for
            h = 1..3 (aiter's `mhc_fused_post_pre_gemm_sqrsum` on gfx950) ->
            bf16 `res_out`; the fp32 R_new's sum of squares and its 24 mix
            projections (fp32 fn, fp32 MFMA) -> PMIX
    gate    (S, from CTA 128): the 128 slices' partials -> rstd, the mixes,
            pre / post (sigmoid), comb (softmax + Sinkhorn 20) -> post_out /
            comb_out; the layer input sum_h bf16(R_new_h) pre_h -> bf16, its
            RMSNorm (`mhc_pre_big_fuse_rmsnorm`'s order: bf16((x w) rstd)) ->
            the token's normed row (scratch XN), then the MoE's xq of that row
            and its X4RDY flag

The tail (`MoeBuild.aseam`, behind the MoE): the next decoder layer's
attention seam, `hc_fused_post_pre(moe_out, residual, post, comb, hc_attn_*,
input_layernorm)`, from the MoE's TP partials (its FFN region) instead of the
reduce stage: the same slice / gate / comb stages on the next layer's weights
(`tail_view`), the normed row to `x_out2` (the next attention's input), no xq.
The MoE output itself still goes to `out`. With the FFN seam in the same launch
its outputs (res_out / post_out / comb_out, written by other CTAs) are the
tail's inputs: CM_DEV both ways, the comb behind a flag a token (CBRDY).

Elementwise steps follow aiter's HIP kernels (`mhc_kernels.cu`); the split-K
sums (mixes, sums of squares) differ in their split and order only.
"""

import math

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.mx import udiv, umod
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    batched_rounds,
    bf16_pair,
    bf16_round,
    bf2_f32,
    butterfly,
    hw_exp2,
    hw_rcp,
    lane_gather,
    rsrc,
    sum_partials,
    traced,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, WAVES, first_task
from vllm.models.deepseek_v41.amd.mono.common.sync import preg, publish
from vllm.models.deepseek_v41.amd.mono.stages.gemv import ld_bf, ld_f32, ld_vec, plus, token_tiles

from . import xpush as xp
from .dims import HIDDEN

HC = 4
K_MIX = HC * HIDDEN
MIX = HC * (HC + 2)  # 24: pre 4 | post 4 | comb 16
PART = MIX + 1  # a slice's partials a token: the mixes, then the sum of squares
RMS_EPS = 1e-5  # GLM rms_norm_eps: the mixes' rstd
NORM_EPS = 1e-5  # post_attention_layernorm
HC_EPS = 1e-6  # hc_eps: pre and Sinkhorn
SINKHORN = 20
POST_MULT = 2.0
LOG2E = 1.0 / math.log(2.0)

COLS = 32  # hidden columns a slice task
SLICES = HIDDEN // COLS  # 128
KT = HC * COLS  # projection columns a slice task
RS = KT + 4  # the LDS row stride of R_new / fn (16 rows x 4 k of an MFMA operand on distinct banks)
GATE_BLOCK = 8  # slices a gate thread sums
GATE_GROUPS = SLICES // GATE_BLOCK  # 16
GATE0 = SLICES  # the gate's first CTA: past the slices
RED_TILE = WAVES * 2 * 64 * 4  # a token tile's mix MFMA partials (the MoE's LDS `red`)
PRE_AT = 512  # the gate's pre mixes in `red`
NORM_AT = 520  # the norm's wave sums in `red`

# the seam's kernel arguments (bf16 / f32 tensors of the decoder layer)
SEAM_ARGS = (
    "part", "res_in", "post_in", "comb_in", "hc_fn", "hc_scale", "hc_base", "norm_w",
    "res_out", "post_out", "comb_out",
)
# the tail's (the next layer's attention seam): its inputs (the FFN seam's
# outputs, or the stock seam's), the next layer's weights, its outputs
TAIL_ARGS = (
    "res_mid", "post_mid", "comb_mid", "hc_fn2", "hc_scale2", "hc_base2", "norm_w2",
    "res_out2", "post_out2", "comb_out2", "x_out2",
)
TL_STAGES = ("spush", "sslice", "gpoll", "gmix", "gnorm", "sgate", "aslice", "agpoll", "agmix",
             "agnorm", "agate", "spl", "srow", "ssq", "apl", "arow", "asq")


def scratch_pairs(tokens: int, seam: bool = True, tail: bool = False) -> dict:
    """The seam's scratch regions (8-byte pairs): PMIX, the slices' tagged
    partials; XN, the normed rows (plain bf16); the tail's PMIX2 and, behind the
    FFN seam, CBRDY (a token's comb_out written)."""
    pairs = {}
    if seam:
        pairs.update({"pmix": SLICES * tokens * PART, "xn": tokens * HIDDEN // 4})
    if tail:
        pairs["pmix2"] = SLICES * tokens * PART
        if seam:
            pairs["cbrdy"] = tokens
    return pairs


def lds_words(tokens: int) -> int:
    """LDS words the seam takes from the stage area: fp32 R_new `[token][128]`
    (rl), the slice's fn `[24][128]` (fl), the reduced attention output
    `[token][32]` (pl)."""
    return tokens * RS + MIX * RS + tokens * COLS


def attn_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def ldf(p):
    """An f32 from the (i32-typed) stage LDS."""
    return fx.ptr_load(p).bitcast(fx.Float32)


def stf(v, p):
    fx.ptr_store(fx.Float32(v).bitcast(fx.Int32), p)


def fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


def sigmoid(z):
    """aiter's `1.0f / (1.0f + __expf(-x))` (`__expf`: v_exp_f32 of x log2e)."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2((-z) * fx.Float32(LOG2E)))


def lane_f32(v, src):
    return lane_gather(v.bitcast(fx.Int32), src).bitcast(fx.Float32)


def lds_setup(c):
    """The seam stages' LDS (the stage area: free before the MoE's and past it)."""
    st = c["stage_base"]
    s = c["S"]
    c["rl"] = st
    c["fl"] = st + s * RS
    c["pl"] = st + s * RS + MIX * RS


def setup(c):
    """The context entries of a seam build (after the MoE's `moe_context`)."""
    lds_setup(c)
    c["seam"] = True
    # the MoE's xq / router read the normed rows the gate writes at device scope
    c["x_cm"] = CM_DEV
    c["args"]["x"] = c["xn"].value


def tail_view(c, after_seam: bool):
    """The context of the tail's stages: the seam stages' argument names mapped
    to the next layer's attention seam (`TAIL_ARGS`), its own PMIX, the MoE's
    FFN region as the partials, its own timeline marks."""
    a = dict(c["args"])
    for k_, v in zip(SEAM_ARGS[1:], TAIL_ARGS):
        a[k_] = c["args"][v]
    c2 = dict(c)
    c2.update({
        "args": a, "pmix": c["pmix2"], "src": "ffn", "tail": True,
        # inputs written in this launch by other CTAs (the FFN seam's outputs)
        "in_cm": CM_DEV if after_seam else 0, "wait_comb": after_seam,
        "tlx": {"gpoll": c["tlx"]["agpoll"], "gmix": c["tlx"]["agmix"], "gnorm": c["tlx"]["agnorm"],
                "spl": c["tlx"]["apl"], "srow": c["tlx"]["arow"], "ssq": c["tlx"]["asq"]},
    })
    return c2


# ---------------------------------------------------------------- push
@traced
def stage_push(c, task):
    """This rank's partial at columns 32 task .., every token, to every rank's
    ATTN region (the bits o_proj wrote)."""
    xp.attn_push(c, task, c["args"]["part"])


# ---------------------------------------------------------------- slice
def _slice_at(c0, e):
    """Element e of a slice task: (token, stream, column in the task)."""
    return udiv(e, KT), udiv(umod(e, KT), COLS), umod(e, COLS)


@traced
def stage_slice(c, task):
    """Columns 32 task .. +32: the reduced attention output, R_new of the four
    streams, the sums of squares and the mix projection partials."""
    s, tid, lane, wave, tp = c["S"], c["tid"], c["lane"], c["wave"], c["d"].tp
    rl, fl, pl = c["rl"], c["fl"], c["pl"]
    a = c["args"]
    c0 = task * COLS
    cm_in = c["in_cm"] if "in_cm" in c else 0
    kind = c["src"] if "src" in c else "attn"
    tail = "tail" in c
    if const_expr("wait_comb" in c and c["wait_comb"]):
        # the FFN seam's comb_out (its gate CTAs write it past their X4RDY)
        if tid < s:
            c["poll"]([(c["cbrdy"], tid, 1)])
        gpu.barrier()
    # the slice's fn (fp32, as aiter's fp32 MFMA takes it): loads ahead of the poll
    fs = []
    for i in range_constexpr(MIX * KT // THREADS):
        e = tid + THREADS * i
        j = udiv(e, KT)
        o = udiv(umod(e, KT), COLS)
        fs.append(ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + umod(e, COLS)))

    # R_new: a thread a (token, column pair), all four output streams: the four
    # residual words, the token's comb (16) and post (4) once, then 8 values
    npair = s * COLS // 2

    def loads(e):
        t = udiv(e, COLS // 2)
        cc = 2 * umod(e, COLS // 2)
        rw = [ld_vec(a["res_in"], ((t * HC + h) * HIDDEN + c0 + cc) // 2, 1, cm=cm_in)
              for h in range(HC)]
        cm = [ld_vec(a["comb_in"], (t * HC + h) * HC, 4, True, cm=cm_in) for h in range(HC)]
        return rw, cm, ld_vec(a["post_in"], t * HC, 4, True, cm=cm_in)

    def row(e, got):
        t = udiv(e, COLS // 2)
        cc = 2 * umod(e, COLS // 2)
        rw, cm, pv = got
        sqs = []
        r = [bf2_f32(fx.Int32(rw[h])) for h in range(HC)]
        xs = [ldf(pl + (t * COLS + cc + k)) for k in range(2)]
        for o in range_constexpr(HC):
            vs = []
            for k in range_constexpr(2):
                # gfx950 build of the HIP kernel: r_0 comb_0 rounded, x post fused
                # into it, then each further stream fused in order
                v = fma(xs[k], fx.Float32(pv[o]), r[0][k] * fx.Float32(cm[0][o]))
                for h in range_constexpr(1, HC):
                    v = fma(r[h][k], fx.Float32(cm[h][o]), v)
                stf(v, rl + (t * RS + o * COLS + cc + k))
                vs.append(v)
                sqs.append(v * v)
            bo.buffer_store(
                bf16_pair(vs[0], vs[1]).bitcast(fx.Int32), rsrc(a["res_out"]),
                ((t * HC + o) * HIDDEN + c0 + cc) // 2, cache_modifier=CM_DEV,
            )
        # the token's sum of squares of the fp32 R_new: its 16 threads (lanes)
        sq = sqs[0]
        for q in range_constexpr(1, len(sqs)):
            sq = sq + sqs[q]
        _put_sq(c, e, (task * s + t) * PART + MIX, butterfly(sq, (8, 4, 2, 1)))

    # one round (up to 16 rows): the residual / comb / post loads go out before
    # the partials' poll, under the cross-GPU wait
    # (up to 32 rows; two rounds up to 64)
    nr = -(-npair // THREADS)
    pre = [loads(fx.min(tid + THREADS * i, npair - 1)) for i in range(nr)] if nr <= 2 else None
    # the attention output: the TP partials in rank order, fp32 -> bf16
    passes = list(range(0, s * COLS // 2, THREADS))
    cc = 2 * umod(tid, COLS // 2)
    # every pass's partials in one poll (the last pass's idle threads poll an in-range token)
    sums = xp.partial_sums(c, kind, [udiv(fx.min(plus(pas, tid), s * COLS // 2 - 1), COLS // 2)
                                     for pas in passes], c0 + cc)
    for pi in range_constexpr(len(passes)):
        idx = plus(passes[pi], tid)
        if idx < s * COLS // 2:
            t = udiv(idx, COLS // 2)
            acc0, acc1 = sums[pi]
            stf(bf16_round(acc0), pl + (t * COLS + cc))
            stf(bf16_round(acc1), pl + (t * COLS + cc + 1))
            if const_expr(tail):
                # the MoE output (the reduce stage's)
                bo.buffer_store(bf16_pair(acc0, acc1).bitcast(fx.Int32), rsrc(a["out"]),
                                (t * HIDDEN + c0 + cc) // 2)
    for i in range_constexpr(MIX * KT // THREADS):
        e = tid + THREADS * i
        stf(fs[i], fl + (udiv(e, KT) * RS + umod(e, KT)))
    gpu.barrier()
    c["mark"](c["tlx"]["spl"])
    if const_expr(nr <= 2):
        for i in range_constexpr(nr):
            if tid + THREADS * i < npair:
                row(tid + THREADS * i, pre[i])
    else:
        batched_rounds(tid, npair, loads, row)
    # R_new at device scope before any partial announces it (the gate reads it)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    c["mark"](c["tlx"]["srow"])
    c["mark"](c["tlx"]["ssq"])
    slice_mix(c, task)


@traced
def _put_sq(c, e, at, sq):
    if umod(e, COLS // 2) == 0:
        c["put"](c["pmix"], at, sq)


@traced
def slice_mix(c, task):
    """The mix projection partials of every token tile: fp32 MFMA 16x16x4,
    A = the fn rows (two 16-row tiles, h), B = R_new^T. A job a (token tile,
    h) on WAVES / jobs waves, each a contiguous K part (two accumulators);
    one wave a job: its lanes put the partials, else the parts summed in
    order through `red` (one barrier)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    nt = len(token_tiles(s))
    jobs = 2 * nt
    P = WAVES // jobs
    steps = KT // P // 4
    # (waves past jobs x P, when WAVES / jobs is not whole: the last job again, discarded)
    job = fx.min(udiv(wave, P), jobs - 1)
    part = umod(wave, P)
    h = umod(job, 2)
    t0 = 16 * udiv(job, 2)
    n = fx.min(fx.Int32(s) - t0, 16)
    tok = t0 + fx.min(lane % 16, n - 1)
    rw = h * 16 + lane % 16
    nch = 4 if steps >= 8 else (2 if steps > 1 else 1)
    cs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nch)]
    for kk in range_constexpr(steps):
        colk = part * (KT // P) + lane // 16 + 4 * kk
        b = ldf(rl + (tok * RS + colk))
        av = ldf(fl + (fx.min(rw, MIX - 1) * RS + colk))
        av = (rw < MIX).select(av, fx.Float32(0.0))
        ops = rocdl._split_mfma_operands([av, b, cs[kk % nch], 0, 0, 0])
        cs[kk % nch] = fx.Vector(rocdl.mfma_f32_16x16x4f32(T.vec(4, T.f32), *ops).result)
    if const_expr(nch == 4):
        acc = [(cs[0][i] + cs[1][i]) + (cs[2][i] + cs[3][i]) for i in range(4)]
    elif const_expr(nch == 2):
        acc = [cs[0][i] + cs[1][i] for i in range(4)]
    else:
        acc = [cs[0][i] for i in range(4)]
    if const_expr(P == 1):
        tl = lane % 16
        for i in range_constexpr(4):
            row = h * 16 + 4 * (lane // 16) + i
            if (wave < jobs) & (row < MIX) & (tl < n):
                c["put"](c["pmix"], (task * s + t0 + tl) * PART + row, acc[i])
    else:
        fx.ptr_store(fx.Vector.from_elements(acc, fx.Float32), red + ((wave * 64 + lane) * 4))
        gpu.barrier()
        for e0 in range_constexpr(0, jobs * 256, THREADS):
            e = plus(e0, tid)
            if e < jobs * 256:
                jb = udiv(e, 256)
                ln = umod(udiv(e, 4), 64)
                i = umod(e, 4)
                tot = fx.ptr_load(red + ((jb * P * 64 + ln) * 4 + i))
                for p_ in range_constexpr(1, P):
                    tot = tot + fx.ptr_load(red + (((jb * P + p_) * 64 + ln) * 4 + i))
                row = umod(jb, 2) * 16 + 4 * udiv(ln, 16) + i
                tt = 16 * udiv(jb, 2) + umod(ln, 16)
                if (row < MIX) & (tt < s):
                    c["put"](c["pmix"], (task * s + tt) * PART + row, tot)
    gpu.barrier()


# ---------------------------------------------------------------- gate + norm
def _dpp(v, ctrl):
    from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32

    x = v.bitcast(fx.Int32)
    return fx.Int32(update_dpp_i32(x, x, ctrl, 0xF, 0xF, False)).bitcast(fx.Float32)


def _row_sum(v):
    """aiter's `reduce_in_4threads` (quad_perm [1,0,3,2] then [2,3,0,1])."""
    v = _dpp(v, 0xB1) + v
    return _dpp(v, 0x4E) + v


def _row_max(v):
    v = fx.max(_dpp(v, 0xB1), v)
    return fx.max(_dpp(v, 0x4E), v)


def _col_sum(v):
    """aiter's `reduce_cross_4threads` (DPP row_ror 4, then row_ror 8)."""
    v = _dpp(v, 0x124) + v
    return _dpp(v, 0x128) + v


def _e8m0_up(amax):
    wi = (amax * fx.Float32(1.0 / 6.0)).bitcast(fx.Int32)
    return fx.min(((wi + 0x7FFFFF) >> 23) & 0xFF, fx.Int32(254))


def _bf16x2(word):
    from flydsl.expr.typing import as_ir_value

    return as_ir_value(fx.Vector.from_elements([word], fx.Int32).bitcast(fx.BFloat16))


def _gate_z(c, t):
    """Wave 0: the token's mixes from the slices' group sums in `red` (lanes
    0..15: comb, r = lane / 4, c = lane % 4, one DPP row; 16..19 pre; 20..23
    post), scaled: z = mix rstd scale + base."""
    lane, red, a = c["lane"], c["red"], c["args"]
    j = (lane < 16).select(lane + 2 * HC, fx.min(lane - 16, 2 * HC - 1))
    mix = fx.ptr_load(red + j)
    sq = fx.ptr_load(red + MIX)
    for g in range_constexpr(1, GATE_GROUPS):
        mix = mix + fx.ptr_load(red + (g * PART + j))
        sq = sq + fx.ptr_load(red + (g * PART + MIX))
    # aiter: rsqrtf(sum / (hidden x hc) + rms_eps), then mix x rstd
    v = mix * fx.Float32(fmath.rsqrt(sq * fx.Float32(1.0 / K_MIX) + fx.Float32(RMS_EPS)))
    sc = [ld_f32(a["hc_scale"], i) for i in range(3)]
    base = ld_f32(a["hc_base"], j)
    return fma(v, (lane < 16).select(sc[2], (lane < 20).select(sc[0], sc[1])), base)


@traced
def stage_comb(c, t):
    """Token t's comb mix (wave 0, after the row is published: only the next
    seam reads it): softmax over the row + eps, / (column sum + eps), then 19
    Sinkhorn rounds (aiter's DPP row / column sums)."""
    lane, wave = c["lane"], c["wave"]
    if wave == 0:
        z = _gate_z(c, t)
        cv = fx.Float32(fmath.exp(z - _row_max(z)))
        cv = cv / _row_sum(cv) + fx.Float32(HC_EPS)
        cv = cv / (_col_sum(cv) + fx.Float32(HC_EPS))
        for _ in range_constexpr(SINKHORN - 1):
            cv = cv * hw_rcp(_row_sum(cv) + fx.Float32(HC_EPS))
            cv = cv * hw_rcp(_col_sum(cv) + fx.Float32(HC_EPS))
        if lane < HC * HC:
            bo.buffer_store(cv, rsrc(c["args"]["comb_out"]), t * HC * HC + lane, cache_modifier=CM_DEV)
    # `red` (the group sums) stays live until wave 0 is done
    gpu.barrier()


@traced
def gate_poll(c, t):
    """Token t's 128 slices' partials, summed in groups of 8 -> `red` (16 x 25)."""
    s, tid, red = c["S"], c["tid"], c["red"]
    if tid < GATE_GROUPS * PART:
        g = udiv(tid, PART)
        j = umod(tid, PART)
        vals = c["poll"](
            [(c["pmix"], ((g * GATE_BLOCK + k) * s + t) * PART + j, 1) for k in range(GATE_BLOCK)]
        )
        acc = vals[0][0].bitcast(fx.Float32)
        for k in range_constexpr(1, GATE_BLOCK):
            acc = acc + vals[k][0].bitcast(fx.Float32)
        fx.ptr_store(acc, red + tid)
    gpu.barrier()


@traced
def stage_comb_cta(c, t):
    """The tail's comb of token t on a CTA of its own (from GATE0 + S): the
    Sinkhorn off the gate's path, which ends the launch."""
    gate_poll(c, t)
    stage_comb(c, t)


@traced
def late_comb(c, s, bid, aseam):
    """The gate CTAs' comb (`stage_comb_cta`: the partials polled again), placed
    by the caller off the MoE's path; behind it the token's CBRDY (a tail reads
    comb_out)."""
    gpu.barrier()
    for t in range(first_task(bid, GATE0), s, BLOCKS):
        stage_comb_cta(c, t)
        if const_expr(aseam):
            publish(c["put"], c["cbrdy"], t, 1, c["tid"] == 0)


@traced
def stage_gate(c, t):
    """Token t: the mixes from the 128 slices' partials, post / comb out, the
    layer input collapsed with pre, its RMSNorm -> XN and its MXFP4 row (the
    MoE's xq: X4R / X4RS), from registers."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    red = c["red"]
    a = c["args"]
    gate_poll(c, t)
    c["mark"](c["tlx"]["gpoll"])
    # R_new is visible once every slice's partials are (they publish after it):
    # the collapse's loads go out ahead of the gate math
    col0 = tid * 8
    rws = [
        ld_vec(a["res_out"], ((t * HC + h) * HIDDEN + col0) // 2, 4, cm=CM_DEV) for h in range(HC)
    ]
    wv = ld_vec(a["norm_w"], col0 // 2, 4)
    if wave == 0:
        z = _gate_z(c, t)
        pre = sigmoid(z) + fx.Float32(HC_EPS)
        if (lane >= 16) & (lane < 16 + HC):
            fx.ptr_store(pre, red + (PRE_AT + lane - 16))
        post = sigmoid(z) * fx.Float32(POST_MULT)
        if (lane >= 16 + HC) & (lane < 16 + 2 * HC):
            bo.buffer_store(post, rsrc(a["post_out"]), t * HC + lane - 16 - HC, cache_modifier=CM_DEV)
    gpu.barrier()
    c["mark"](c["tlx"]["gmix"])
    # the layer input: 8 columns a thread, products by pre summed as
    # (h0 + h1) + (h2 + h3), bf16; the norm's sum of squares of the fp32 sums
    pre = [fx.ptr_load(red + (PRE_AT + h)) for h in range(HC)]
    lis = []
    acc = fx.Float32(0.0)
    for k in range_constexpr(8):
        ps = []
        for h in range_constexpr(HC):
            lo, hi = bf2_f32(fx.Int32(rws[h][k // 2]))
            ps.append((lo if k % 2 == 0 else hi) * pre[h])
        sm = (ps[0] + ps[1]) + (ps[2] + ps[3])
        acc = acc + sm * sm
        lis.append(bf16_round(sm))
    acc = butterfly(acc, (32, 16, 8, 4, 2, 1))
    if lane == 0:
        fx.ptr_store(acc, red + (NORM_AT + wave))
    gpu.barrier()
    c["mark"](c["tlx"]["gnorm"])
    tot = fx.ptr_load(red + NORM_AT)
    for w in range_constexpr(1, WAVES):
        tot = tot + fx.ptr_load(red + (NORM_AT + w))
    rstd = fx.Float32(fmath.rsqrt(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(NORM_EPS)))
    outs = []
    for k in range_constexpr(4):
        w0, w1 = bf2_f32(fx.Int32(wv[k]))
        outs.append(
            bf16_pair((lis[2 * k] * w0) * rstd, (lis[2 * k + 1] * w1) * rstd).bitcast(fx.Int32)
        )
    tail = "tail" in c
    if const_expr(tail):
        # the next layer's attention input: a plain output of the launch
        bo.buffer_store(fx.Vector.from_elements(outs, fx.Int32), rsrc(a["x_out2"]),
                        (t * HIDDEN + col0) // 2)
    else:
        bo.buffer_store(
            fx.Vector.from_elements(outs, fx.Int32), rsrc(c["xn"].value), (t * HIDDEN + col0) // 2,
            cache_modifier=CM_DEV,
        )
        _gate_xq(c, t, outs)


@traced
def _gate_xq(c, t, outs):
    tid = c["tid"]
    # the MoE's xq of these 8 values (a 32-group = 4 threads): amax of |bf16| as
    # bits over the group, aiter's rounded-up E8M0, then 8 FP4 into one word
    am = fx.Int32(0)
    for w in outs:
        am = fx.max(am, fx.max(w & 0x7FFF, (w >> 16) & 0x7FFF))
    am = butterfly(am, (1, 2), fx.max)
    code = _e8m0_up((am << 16).bitcast(fx.Float32))
    from flydsl.expr.typing import as_ir_value

    qs = as_ir_value((code << 23).bitcast(fx.Float32))
    pk = as_ir_value(fx.Int32(0))
    for k in range_constexpr(4):
        pk = rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, pk, _bf16x2(outs[k]), qs, k)
    bo.buffer_store(fx.Int32(pk), rsrc(c["x4r"].value), t * (HIDDEN // 8) + tid, cache_modifier=CM_DEV)
    if umod(tid, 4) == 0:
        bo.buffer_store(code, rsrc(c["x4rs"].value), t * (HIDDEN // 32) + udiv(tid, 4),
                        cache_modifier=CM_DEV)


@traced
def wait_rows(c):
    """A reader of the normed rows (the router): every token's X4RDY (its XN row
    and MXFP4 row written), thread t polling token t: one round trip."""
    tid = c["tid"]
    if tid < c["S"]:
        c["poll"]([(c["x4rdy"], tid, 1)])
    gpu.barrier()
