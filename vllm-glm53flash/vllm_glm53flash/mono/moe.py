# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# stages/moe.py), itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM)
# at 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""GLM-5.3-Flash's decode MoE as one launch a layer and rank, from the normed
bf16 rows to the TP-reduced output (its all-reduce in-kernel).

`BLOCKS` x `THREADS`, S = `tokens` rows (1..64). The rank holds every expert's
1/TP of the intermediate width (the MoE sharded by TP, EP off), the shared
expert fused as expert 288 (GLM53F_SHX). The numerics follow the stock aiter
a4w4 path (`fused_moe`: `mxfp4_moe_sort_quant` / the FlyDSL stage 1 with its
input quant inline, stage 2 atomic):

    xq      (S): the row as MXFP4: per 32, the E8M0 code of amax / 6 rounded
            up (amax of the bf16 bits, x (1 / 6) in f32, the ceil exponent),
            `v_cvt_scalef32_pk_fp4_bf16` -> X4R / X4RS (plain words, then the
            token's flag X4RDY)
    router  (288 / 16 x 4, 16 rows x a quarter of K): bf16 GEMV -> the part's
            f32 sum -> LOGIT
    route   (S; waves 0..4 a 64-expert chunk each, wave 0 merges the
            candidates): the parts summed in order -> f32 logits; aiter
            ``biased_grouped_topk`` (1 group): sigmoid (rcp(1 + exp2(-x
            log2e))), the selection value sigmoid + bias, top-8 (ties to the
            lower expert), weights the selected sigmoids x (2.5 / their sum in
            pick order); pick 8 the shared expert 288, weight 1.0 -> ROUTE
    ug      (|U| x 16 at TP2: 2 x (32 gate + 32 up) rows of one expert of the
            union U; w13 gate rows [0, I), up rows [I, 2I), aiter (16, 16)
            shuffle): the MXFP4 x MXFP4 GEMV, a wave the gate and the up 16-row
            tile of one 16-column half over a half of K (each B operand read
            from LDS once for both), the K slices summed pairwise; then the
            stage-1 epilogue: gate <= 10, up in [-10, 10], g sigmoid(g) u (f32,
            no bf16 rounding), the MXFP4 requant of each 32 (the same rounded-up
            code, `v_cvt_scalef32_pk_fp4_f32`) -> MID / MIDS (plain words at
            device scope, then the task's flag, UGF)
    down    (items of 256 rows of one slot): the MXFP4 x MXFP4 GEMV of the
            slot's intermediate (once its ug flags are set) x its routing
            weight -> bf16(v w) a (pick, row), tagged pairs -> CTB
    combine (256 tiles of 16 rows, one a CTA): each token's nine bf16(v w)
            summed in its top-k order (the shared pick last), rounded to bf16
            at every add (aiter's stage 2 adds bf16(v w) atomically, in no
            fixed order) -> pushed to every rank's FFN region
    ug and down run as one work queue (`run_queue`): the routing-free items
    first (the shared expert's ug, then its down), then the routed slots' ug,
    then their down items; the first round placed, the rest from an atomic
    counter, so down overlaps the tail of ug. `moe_classic` (every CTA its down
    tile over all slots once ug is done) runs at 1-2 and past 24 rows
    (`launch.QUEUE_TOKENS`).
    reduce  (128, 32 columns): the TP partials in rank order 0 .. TP - 1
            (``sum_partials``), fp32 -> bf16 -> ``out``
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from vllm.models.deepseek_v41.amd.mono.common.mx import (
    FP4,
    fp4_tile_load,
    mfma_scaled,
    scale_index,
    udiv,
    umod,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf2_f32,
    bf16_round,
    butterfly,
    fresh,
    hw_exp2,
    hw_rcp,
    lane_gather,
    lanes_below,
    popcount,
    row_sum,
    rsrc,
    sum_partials,
    traced,
    uniform,
    xshfl,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    pair_layout,
)
from vllm.models.deepseek_v41.amd.mono.common.sync import preg, publish
from vllm.models.deepseek_v41.amd.mono.stages import moe_plan as mplan
from vllm.models.deepseek_v41.amd.mono.stages.gemv import (
    TILE,
    ld_f32,
    ld_vec,
    lds_row,
    plus,
    tile_rows,
    token_tiles,
)

from .dims import (
    GROUPS,
    HIDDEN,
    LIMIT,
    ROUTED,
    ROWS,
    SCALE,
    SHARED_ID,
    TOPK,
    TOPK_ROUTED,
    UG_PART,
    X4_WORDS,
)
from .moe_shape import D_ITEMS, DROWS, MASK_WORDS, ROUTE_SLOTS, MoeBuild, route_shape
from . import seam as sm
from . import xpush as xp
from .knobs import knob
from .router import PARTS as ROUTER_PARTS
from .router import router_tile_mfma, router_weight_loads, router_x_loads

assert mplan.TILE == TILE
LOG2E = 1.4426950408889634
DOWN_TASKS = HIDDEN // ROWS  # 256: one a CTA
assert DOWN_TASKS == BLOCKS
# (slot) scale blocks a down wave holds a round (``stage_down``)
DOWN_R_MAX = 2
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
RED_COLS = 32
RED_TASKS = HIDDEN // RED_COLS  # 128
ROUTE_COPIES = 8
# the queue's lag of a slot's down items behind its ug items (``run_item``)
LAG = 0
# ug quarters: a wave's K steps contiguous (else interleaved 2-step chunks)
UG_CONTIG = True
TAGS = 256  # the ug queue's slots, a word each: ``c["tag"]`` picks one
XQ0 = 0
# ``timeline`` stamps a CTA: its start, then the end of each stage's task loop
TL_STAGES = (
    "start", "xq", "router", "rpoll", "rdone", "route", "tpoll", "table", "ugmma", "ugpub", "dflag",
    "queue", "combine", "reduce",
) + sm.TL_STAGES
TL = {name: k for k, name in enumerate(TL_STAGES)}
RED0 = 0
LDS_WORDS = 156 * 1024 // 4  # the LDS a CTA may take (160 KB on gfx950, a margin)
X_ROW = lds_row(X4_WORDS)  # an LDS row of a token's MXFP4 words
S_ROW = lds_row(GROUPS)  # ... of its E8M0 codes, a word each

# the launch's kernel arguments past the routing / weights, in order
ARGS = ("x", "gate_w", "bias", "w13", "w13_s", "w2", "w2_s", "out", "dbg")


def dbg_words(tokens: int) -> int:
    """The debug buffer (f32 words): logits [S, 288], ids [S, 9] (int bits),
    weights [S, 9]."""
    return tokens * (ROUTED + 2 * (TOPK_ROUTED + 1))


def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
    tokens = key.tokens
    rs = route_shape(key)
    d = rs.dims
    pairs = {
        # the token's MXFP4 row (plain words) and its codes (a word each)
        "x4r": tokens * X4_WORDS // 2,
        "x4rs": tokens * GROUPS // 2,
        # a token's X4R / X4RS written: ``stage_xq``
        "x4rdy": tokens,
        "logit": tokens * ROUTED * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * rs.topk,
        # a pick a row, in the slot order (``RouteShape.order0``): MXFP4 words
        # and codes (a word each), plain
        "mid": rs.picks * d.mid_words // 2,
        "mids": rs.picks * d.mid_codes // 2,
        # an ug task's done flag (``stage_ug``)
        "ugf": (rs.max_tiles if rs.multi else rs.max_u) * rs.ug_parts,
        # the shared slot's ug flags (routing-free items)
        "ugs": rs.ns_ug,
        # each pick's bf16(v w) of every hidden row: [pick][hidden / 2] tagged
        # bf16 pairs (``down_pick_tile`` -> ``stage_combine``)
        "ctb": rs.picks * HIDDEN // 2,
    }
    if key.seam or key.aseam:
        pairs.update(sm.scratch_pairs(tokens, key.seam, key.aseam))
    return pair_layout(pairs.items(), align=256)


def peer_bytes(tokens: int, tp: int) -> int:
    """The FFN region: `[source rank][token][hidden / 2]` bf16 pairs."""
    return tp * tokens * HIDDEN // 2 * 8


def region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def st_dev(v, region, i):
    """Word i of scratch `region` (plain words, not tagged pairs) at device
    scope: past the per-XCD L2, so another CTA reads it after the flag."""
    bo.buffer_store(v, rsrc(region.value), i, cache_modifier=CM_DEV)


def e8m0_up(amax):
    """aiter's MXFP4 scale code of a 32-group (`_e8m0_roundup`, the HIP
    `moe_sort_quant`): amax x RN(1 / 6) in f32, its exponent rounded up,
    clamped to 254 (amax 0 -> code 0)."""
    wi = (amax * fx.Float32(1.0 / 6.0)).bitcast(fx.Int32)
    bexp = ((wi + 0x7FFFFF) >> 23) & 0xFF
    return fx.min(bexp, fx.Int32(254))


def _bf16x2(word):
    return as_ir_value(fx.Vector.from_elements([word], fx.Int32).bitcast(fx.BFloat16))


# ---------------------------------------------------------------- xq
@traced
def stage_xq(c, t):
    """Token t, a group of 32 a thread (threads 0 .. 127)."""
    tid = c["tid"]
    a = c["args"]
    g = fx.min(tid, GROUPS - 1)
    mine = tid < GROUPS
    words = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["x"]),
                t * (HIDDEN // 2) + g * 16 + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=c["x_cm"],
            )
        )
        for q in range(4)
    ]
    ws = [words[q][i] for q in range(4) for i in range(4)]
    # amax of |bf16| as bits (aiter: u16 max of the halves & 0x7FFF)
    amax = fx.Int32(0)
    for w in ws:
        amax = fx.max(amax, fx.max(w & 0x7FFF, (w >> 16) & 0x7FFF))
    code = e8m0_up((amax << 16).bitcast(fx.Float32))
    qs = as_ir_value((code << 23).bitcast(fx.Float32))
    out = []
    for q in range_constexpr(4):
        pk = as_ir_value(fx.Int32(0))
        for j in range_constexpr(4):
            pk = rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, pk, _bf16x2(ws[4 * q + j]), qs, j)
        out.append(fx.Int32(pk))
    if mine:
        st_dev(fx.Vector.from_elements(out, fx.Int32), c["x4r"], t * X4_WORDS + g * 4)
        st_dev(fx.Int32(code), c["x4rs"], t * GROUPS + g)


# ---------------------------------------------------------------- router
@traced
def stage_router(c, task):
    """Router task (token group, row tile, K part): K part `part` of rows
    16 `tile` .. of the bf16 gate weight [288, 4096] times the group's tokens,
    a token tile at a time -> the part's f32 sum (`route` sums the parts in
    order). Every tile's x loads issue first."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    groups, per = c["rs"].router_groups
    per_group = ROUTED // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    g0 = 0 if groups == 1 else task // per_group * per
    tiles = [
        (
            plus(g0, j0),
            min(TILE, s - j0)
            if groups == 1
            else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
        )
        for j0 in range(0, per, TILE)
    ]
    wvs = router_weight_loads(a["gate_w"], tile, part, lane, wave, CM_NT)
    if const_expr(c.get("seam", False)):
        sm.wait_rows(c)
    xs = [router_x_loads(a["x"], part, n, lane, wave, c["x_cm"], t0) for t0, n in tiles]
    for (t0, n), xvs in zip(tiles, xs):
        router_tile_mfma(wvs, xvs, lane, wave, red)
        gpu.barrier()
        if tid < ROWS * n:
            r = tid % ROWS
            tl = tid // ROWS
            v = row_sum(red, r, tl)
            c["put"](
                c["logit"],
                (plus(t0, tl) * ROUTED + tile * ROWS + r) * ROUTER_PARTS + part,
                v,
            )
        gpu.barrier()


# ---------------------------------------------------------------- route
# a NaN selection value (a NaN logit, e.g. a padded graph row): the lowest finite f32, so it never wins over a real
# one, yet stays above the -inf that marks taken / masked experts (an all-NaN row still picks 8 distinct experts)
LOWEST = -3.4028234663852886e38


def _sigmoid(x):
    """aiter's biased top-k sigmoid: rcp(1 + exp2(-log2e x))."""
    return hw_rcp(fx.Float32(1.0) + hw_exp2(x * fx.Float32(-LOG2E)))


@traced
def stage_route(c, t):
    """Token t's routing on this CTA (aiter's biased_grouped_topk, one group):
    waves 0 .. 4 a chunk of 64 experts each (sigmoid + bias, the chunk's top-8),
    then wave 0 the top-8 of the 40 -> ROUTE (8 copies)."""
    wave = c["wave"]
    if wave < ROUTE_SLOTS:
        route_chunk(c, t, wave, 0)
    gpu.barrier()
    c["mark"](TL["rpoll"])
    if wave == 0:
        route_merge(c, c["tab"], t, 0, True)
    c["mark"](TL["rdone"])
    gpu.barrier()


# a local route's candidates in LDS ``red``: [token][chunk 5 x rank 8][value, id, weight]
CAND = ROUTE_SLOTS * TOPK_ROUTED


@traced
def route_local(c, tab):
    """Every token's routing computed by this CTA from the logits (a small
    step: the route stage's hand-off saved): (token, chunk of 64 experts) a
    wave -> each chunk's top-8 -> one wave a token merges the 5 x 8 -> ids and
    weights into `tab`, as `stage_route` computes them (ties to the lower
    expert in both rounds)."""
    s, wave = c["S"], c["wave"]
    for i in range_constexpr(-(-ROUTE_SLOTS * s // WAVES)):
        task = wave + WAVES * i
        if task < ROUTE_SLOTS * s:
            route_chunk(c, udiv(task, ROUTE_SLOTS), umod(task, ROUTE_SLOTS))
    gpu.barrier()
    c["mark"](TL["tpoll"])
    for i in range_constexpr(-(-s // WAVES)):
        t = wave + WAVES * i
        if t < s:
            route_merge(c, tab, t)
    gpu.barrier()


def _top8(v, lane, extra):
    """The 8 largest of the wave's `v` (one a lane; ties to the lower lane) in
    order: per pick (value, lane) and each of `extra` read from that lane;
    returns lane k's k-th pick (value, lane, extras)."""
    neg = fx.Float32(float("-inf"))
    mv, ml = neg, fx.Int32(0)
    mx = [fx.Float32(0.0) if isinstance(x, fx.Float32) else fx.Int32(0) for x in extra]
    for k in range_constexpr(TOPK_ROUTED):
        best = butterfly(v, (32, 16, 8, 4, 2, 1), fx.max)
        wl = fx.Int32(fmath.cttz(ballot(v == best)))
        got = []
        for x in extra:
            bits = x.bitcast(fx.Int32) if isinstance(x, fx.Float32) else x
            r_ = fx.Int32(rocdl.readlane(T.i32, bits.ir_value(), wl.ir_value()))
            got.append(r_.bitcast(fx.Float32) if isinstance(x, fx.Float32) else r_)
        v = fx.Float32((lane == wl).select(neg, v))
        mine = lane == k
        mv = fx.Float32(mine.select(best, mv))
        ml = fx.Int32(mine.select(wl, ml))
        mx = [type(m)(mine.select(g, m)) for m, g in zip(mx, got)]
    return mv, ml, mx


# `_top8_rank`'s LDS: a wave's 64 keys (2 words each) and the 8 picks' lanes, at the end of ``red`` (past the
# candidates of up to (len(red) - WAVES * TOPR_WORDS) / (3 CAND) tokens)
TOPR_WORDS = 2 * 64 + 8
RED_WORDS = 2 * WAVES * 64 * 4


def top8(c, v, extra):
    """`_top8`, or (`TOPR`) `_top8_rank` in this wave's slice of ``red``."""
    if const_expr(knob("TOPR", 0)):
        assert c["S"] * CAND * 3 <= RED_WORDS - WAVES * TOPR_WORDS
        sp = c["red"] + (RED_WORDS - (c["wave"] + 1) * TOPR_WORDS)
        return _top8_rank(v, c["lane"], extra, sp)
    return _top8(v, c["lane"], extra)


@traced
def _top8_rank(v, lane, extra, sp):
    """`_top8` by rank: each lane's key (the value's order-preserving i32,
    then 63 - lane: ties to the lower lane, as `_top8`) in LDS `sp`, its rank
    = the keys above it (64 broadcast reads, no serial chain); rank k < 8
    leaves its lane in slot k, lane k gathers pick k from there."""
    b = (v + fx.Float32(0.0)).bitcast(fx.Int32)  # -0 -> +0: equal values, equal keys
    ordered = fx.Int32((b < 0).select(b ^ fx.Int32(0x7FFFFFFF), b))
    key = (fx.Int64(ordered) << 6) | fx.Int64(63 - lane)
    fx.ptr_store(fx.Int32(key).bitcast(fx.Float32), sp + 2 * lane)
    fx.ptr_store(fx.Int32(key >> 32).bitcast(fx.Float32), sp + 2 * lane + 1)
    rank = fx.Int32(0)
    for j in range_constexpr(64):
        lo = fx.ptr_load(sp + 2 * j).bitcast(fx.Int32)
        hi = fx.ptr_load(sp + 2 * j + 1).bitcast(fx.Int32)
        kj = (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
        rank = rank + fx.Int32((kj > key).select(fx.Int32(1), fx.Int32(0)))
    if rank < TOPK_ROUTED:
        fx.ptr_store(fx.Int32(lane).bitcast(fx.Float32), sp + (128 + rank))
    src = fx.ptr_load(sp + (128 + fx.min(lane, TOPK_ROUTED - 1))).bitcast(fx.Int32)
    mv = fx.Int32(lane_gather(v.bitcast(fx.Int32), src)).bitcast(fx.Float32)
    mx = []
    for x in extra:
        if isinstance(x, fx.Float32):
            mx.append(fx.Int32(lane_gather(x.bitcast(fx.Int32), src)).bitcast(fx.Float32))
        else:
            mx.append(fx.Int32(lane_gather(x, src)))
    return mv, src, mx


@traced
def route_chunk(c, t, w, ct=None):
    """Token t, experts 64 w ..: sigmoid + bias, the chunk's top-8 -> LDS."""
    lane = c["lane"]
    a = c["args"]
    e = lane + 64 * w
    ecl = fx.min(e, ROUTED - 1)
    bias = ld_f32(a["bias"], ecl)
    got = c["poll"](
        [(c["logit"], (t + c.get("logit_t0", 0)) * ROUTED * ROUTER_PARTS + ecl * ROUTER_PARTS + h, 2)
         for h in range(0, ROUTER_PARTS, 2)]
    )
    parts = [x for g_ in got for x in g_]
    tot = fx.Float32(0.0)
    for p in range_constexpr(ROUTER_PARTS):
        tot = tot + parts[p].bitcast(fx.Float32)
    neg = fx.Float32(float("-inf"))
    sc = _sigmoid(tot)
    orig = fx.Float32(fx.isnan(sc).select(fx.Float32(0.0), sc))
    val = sc + bias
    val = fx.Float32(fx.isnan(val).select(fx.Float32(LOWEST), val))
    val = fx.Float32((e < ROUTED).select(val, neg))
    if const_expr(c["debug"] and ct is not None):
        if e < ROUTED:
            bo.buffer_store(tot, rsrc(a["dbg"]), t * ROUTED + e)
    if const_expr(c["debug"] and ct is None):
        if (c["bid"] == 0) & (e < ROUTED):
            bo.buffer_store(tot, rsrc(a["dbg"]), t * ROUTED + e)
    mv, ml, (mo,) = top8(c, val, [orig])
    if lane < TOPK_ROUTED:
        at = c["red"] + (((t if ct is None else ct) * CAND + w * TOPK_ROUTED + lane) * 3)
        fx.ptr_store(mv, at)
        fx.ptr_store((ml + 64 * w).bitcast(fx.Float32), at + 1)
        fx.ptr_store(mo, at + 2)


@traced
def route_merge(c, tab, t, ct=None, put=False, marks=None):
    """Token t: the top-8 of its 40 chunk candidates (lane = chunk x 8 + rank:
    a tie goes to the lower lane, the lower expert), renormalized x 2.5, and
    the shared pick -> `tab` (ids, weights)."""
    lane = c["lane"]
    topk = c["rs"].topk
    a = c["args"]
    neg = fx.Float32(float("-inf"))
    at = c["red"] + (((t if ct is None else ct) * CAND + fx.min(lane, CAND - 1)) * 3)
    live = lane < CAND
    v = fx.Float32(live.select(fx.ptr_load(at), neg))
    ids = fx.ptr_load(at + 1).bitcast(fx.Int32)
    ow = fx.ptr_load(at + 2)
    mv, ml, (mid, mw) = top8(c, v, [ids, ow])
    if const_expr(marks is not None):
        marks(0)
    # aiter: w *= scale / total (the total summed in pick order), 0 if total <= 0
    total = fx.Float32(0.0)
    for k in range_constexpr(TOPK_ROUTED):
        total = total + fx.Int32(
            rocdl.readlane(T.i32, mw.bitcast(fx.Int32).ir_value(), fx.Int32(k).ir_value())
        ).bitcast(fx.Float32)
    scale = fx.Float32(SCALE) / total
    routed = lane < TOPK_ROUTED
    my_w = fx.Float32(
        routed.select(
            (total > fx.Float32(0.0)).select(mw * scale, fx.Float32(0.0)), fx.Float32(1.0)
        )
    )
    my_id = fx.Int32(routed.select(mid, fx.Int32(SHARED_ID)))
    if const_expr(marks is not None):
        marks(1)
    if lane < topk:
        if const_expr(put):
            for r in range_constexpr(ROUTE_COPIES):
                ra = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], ra, my_id)
                c["put"](c["route"], ra + topk, my_w)
        else:
            fx.ptr_store(my_id, tab + (t * 2 * topk + lane))
            fx.ptr_store(my_w.bitcast(fx.Int32), tab + (t * 2 * topk + topk + lane))
        if const_expr(c["debug"]):
            if (c["bid"] == 0) | (fx.Int32(1 if put else 0) == 1):
                base = c["S"] * ROUTED
                bo.buffer_store(my_id.bitcast(fx.Float32), rsrc(a["dbg"]), base + t * topk + lane)
                base2 = base + c["S"] * topk
                bo.buffer_store(my_w, rsrc(a["dbg"]), base2 + t * topk + lane)


@traced
def load_route(c, tab):
    """Every token's (ids, weights) into LDS `tab`, then the union U of the ids
    (ascending): tab[2 S topk ..] = |U|, the experts of U, each (t, k)'s slot in
    U, each expert's slot, the picks in slot order (a slot's ascending) and each
    slot's first position (`RouteShape`).

    A pick a thread: each pick ORs its token's bit into its expert's token
    bitmap, so an expert's pick count is its bitmap's popcount, a slot's first
    position the counts of the experts below it (a wave's prefix sum over a
    chunk of 64 experts, the chunks' totals through LDS), and a pick's rank in
    its slot the bitmap's tokens below its own. 289 experts: 5 chunks, the last
    one's lanes past 288 masked."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    if const_expr(rs.local_route):
        route_local(c, tab)
    else:
        idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
        copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
        got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
        c["mark"](TL["tpoll"])
        for i in range_constexpr(len(idxs)):
            if idxs[i] < 2 * n:
                fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    # a pick a thread: past 512 picks (57 rows and more) two passes
    for pas in range_constexpr(0, n, THREADS):
        route_mark(c, tab, plus(pas, tid), n)
    gpu.barrier()
    base = 2 * n
    chunks = -(-experts // 64)
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    valid = e < experts
    e_ld = fx.min(e, experts - 1)
    count = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e_ld * MASK_WORDS + w))
        count = count + popcount(word)
    count = fx.Int32(valid.select(count, fx.Int32(0)))
    ball = ballot(count != 0)
    incl = lane_prefix(count, lane)
    tiles = mplan.pick_tiles(count)
    tincl = lane_prefix(tiles, lane) if rs.multi else tiles
    totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
    if (wave < chunks) & (lane == 0):
        for k in range_constexpr(3):
            fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
    gpu.barrier()
    below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]  # n_u, first, tile0
    for j in range_constexpr(chunks - 1):
        for k in range_constexpr(3):
            v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
            below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
    n_u, first, tile0 = below_c
    slot = n_u + lanes_below(ball, lane)
    e_at = fresh(e)
    if (wave < chunks) & valid:
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(fx.Int32(e), tab + (base + 1 + slot))
            fx.ptr_store(first + incl - count, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            tf = tile0 + tincl - tiles
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        n_all = n_u + totals[0]
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(tile0 + totals[2], tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    for pas in range_constexpr(0, n, THREADS):
        route_place(c, tab, plus(pas, tid), n)
    gpu.barrier()


@traced
def route_mark(c, tab, p, n):
    """Pick `p` (< n): its token's bit into its expert's token bitmap."""
    rs = c["rs"]
    topk = rs.topk
    if p < n:
        t = p // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + p % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
            syncscope="workgroup",
        )


@traced
def route_place(c, tab, p, n):
    """Pick `p` (< n): its slot of U, and its position in the pick order (its
    slot's first + the tokens below its own that picked the expert)."""
    rs = c["rs"]
    topk = rs.topk
    if p < n:
        t = p // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + p % topk))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (2 * n + 1 + rs.max_u + p))
        rank = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
            lo = t - 32 * w
            keep = (lo >= 32).select(
                fx.Int32(-1),
                (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
            )
            rank = rank + popcount(word & keep)
        pos = fx.ptr_load(tab + (rs.first0 + slot)) + rank
        fx.ptr_store(p, tab + (rs.order0 + pos))


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


# ---------------------------------------------------------------- ug
def wsl_words(d) -> int:
    """A wave's LDS scale words: an ug round's two 32-row blocks (gate, up) of
    8 K steps (256 words each), or a down round's `DOWN_R_MAX` blocks."""
    return max(2 * 256, DOWN_R_MAX * down_scale_words(d))


def down_scale_words(d) -> int:
    """A down tile's 32-row scale block in LDS: `scale_block_store` writes
    whole 256-word rounds."""
    return -(-d.down_scale_cols * 8 // 256) * 256


def ug_rounds(k, ks, slices):
    """K slice `ks` of `slices`' rounds (first step of the scales loaded,
    first step, steps, steps of scales loaded); `ks` traced: the steps are.
    Halves: the 8-step scale blocks 2 r + ks. Quarters: steps 8 i + 2 ks, + 1 of
    each block i, a round loading only their scales."""
    blocks = k // 128 // 8
    if slices == 4:
        if UG_CONTIG:
            # a wave's K slice contiguous: steps 8 ks .. 8 ks + 7 (8 KB of a tile)
            return [(ks * 8 + 2 * i,) * 2 + (2, 2) for i in range(blocks)]
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    assert slices == 2 and blocks % 2 == 0
    return [
        (fx.Int32(16 * r) + ks * 8, fx.Int32(16 * r) + ks * 8, 8, 8)
        for r in range(blocks // 2)
    ]


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk):
    """The weight operands of expert e's 16-row tile rg, K steps st0 .. st0 +
    blk: loads only."""
    lane = c["lane"]
    base = e * (n_rows * (k // 2) // 4)  # dwords: expert e
    return [
        fp4_tile_load(rsrc(w), base, rg, k, st0 + i, lane * 4) for i in range(blk)
    ]


def gu_loads(c, e, g, sc0, st0, n, sc_steps):
    """`gemv_fp4_gu`'s loads of a round: the scales of steps sc0 .. sc0 +
    sc_steps of the gate tile's and the up tile's 32-row blocks (128 bytes a
    step, sc_steps / 2 dwords a lane each) and both tiles' weight operands of
    steps st0 .. st0 + n. Loads only."""
    lane, d, a = c["lane"], c["d"], c["args"]
    n_rows = 2 * d.inter
    up = d.inter // ROWS  # the up tile of gate tile g: g + up
    words = sc_steps // 2
    svs = []
    for t in range_constexpr(2):
        row0 = e * n_rows + (g + t * up) * ROWS
        block = udiv(row0, 32) * (GROUPS * 8)
        sv = bo.buffer_load(
            rsrc(a["w13_s"]),
            block + 32 * sc0 + lane * words,
            vec_width=words,
            dtype=T.i32,
            cache_modifier=CM_NT,
        )
        svs.append(fx.Vector(sv) if words > 1 else fx.Int32(sv))
    avs = [
        fp4_tile_weights(c, a["w13"], e, n_rows, HIDDEN, g + t * up, st0, n)
        for t in range(2)
    ]
    return svs, avs


def lds_u8(ptr, i):
    """Byte `i` (>= 0) of LDS words `ptr`."""
    return (fx.ptr_load(ptr + udiv(i, 4)) >> (umod(i, 4) * 8)) & 0xFF


@traced
def gemv_fp4_gu(c, e, g, ks, col, pre=None, btok=None):
    """Gate tile g and up tile g + I / 16 (16 rows each; each in its own
    32-row scale block, both at half g % 2) of expert e's (16, 16)-shuffled
    MXFP4 w13 [2I, 4096] times 16 MXFP4 rows in LDS, over this wave's K slice
    `ks` -> both tiles' partial C (rows 4 (lane / 16) .., column lane % 16,
    whose LDS row is `col`). Each B operand read from LDS feeds both tiles."""
    lane, wave, d = c["lane"], c["wave"], c["d"]
    sl = c["wsl"] + wave * wsl_words(d)
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(HIDDEN, ks, slices)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    ahead = ug_ahead(slices)
    if const_expr(pre is None):
        pre = [gu_loads(c, e, g, *rounds[q]) for q in range(min(ahead, len(rounds)))]
    ops = list(pre)
    half = umod(g, 2)
    bsrc = [None] * len(rounds)
    if const_expr(btok is not None):
        # past one token tile: every step's B operand straight from X4R / X4RS
        # (token `btok` of this lane's column), all in flight before the MFMAs
        j = udiv(lane, 16)
        for r in range_constexpr(len(rounds)):
            _, st0, n, _ = rounds[r]
            bsrc[r] = [
                (
                    ld_vec(c["x4r"].value, btok * X4_WORDS + (st0 + i) * 16 + j * 4, 4, cm=CM_DEV),
                    fx.Int32(ld_vec(c["x4rs"].value, btok * GROUPS + (st0 + i) * 4 + j, 1, cm=CM_DEV)),
                )
                for i in range(n)
            ]
    for r in range_constexpr(len(rounds)):
        sc0, st0, n, sc_steps = rounds[r]
        svs, avs = ops[r]
        words = sc_steps // 2
        blk = 32 * sc_steps  # LDS words of one tile's block of the round
        for t in range_constexpr(2):
            fx.ptr_store(svs[t], sl + (t * blk + lane * words))
        sas = [
            [
                lds_u8(
                    sl + t * blk,
                    scale_index(
                        half * 16 + umod(lane, 16),
                        (st0 + i) * 4 + udiv(lane, 16),
                        GROUPS,
                        True,
                    )
                    - 128 * sc0,
                )
                for i in range(n)
            ]
            for t in range(2)
        ]
        accs = fp4_gu_mfma(c, st0, n, avs, sas, accs, col, bsrc[r])
        if const_expr(r + ahead < len(rounds)):
            ops.append(gu_loads(c, e, g, *rounds[r + ahead]))
    return accs


def fp4_gu_mfma(c, st0, n, avs, sas, accs, col, bsrc=None):
    """`accs` (gate, up) chained through `n` K steps from st0 against MXFP4
    rows in LDS (column lane % 16: row `col`): a lane's B operand of a step is
    the 16 bytes of K block lane / 16 (32 FP4), loaded once for both tiles."""
    lane = c["lane"]
    xl, xsl = c["xl"], c["xsl"]
    j = udiv(lane, 16)
    accs = list(accs)
    for i in range_constexpr(n):
        if const_expr(bsrc is not None):
            bv, sb = bsrc[i]
        else:
            bv = fx.Vector(
                fx.ptr_load(
                    xl + (col * X_ROW + (st0 + i) * 16 + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            sb = fx.ptr_load(xsl + (col * S_ROW + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sas[t][i], sb, FP4, FP4)
    return accs


@traced
def take_ug_task(c):
    """This CTA's next ug task past the first round, from the launch's queue
    (`ugq`, a word a tag, counting from 0)."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        task = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(fx.Int32(task), c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


def ug_wave_pair(c, part0):
    """This wave's share of an ug task from group `part0`: group p of its
    `ug_groups` (wave / (2 slices)), its 16-column half bb = wave % 2 -- the
    gate tile g = 2 (part0 + p) + bb, the up tile g + I / 16 -- over K slice
    ks = wave / 2 % slices: (p, g, ks)."""
    wave, slices = c["wave"], c["rs"].ug_k_slices
    p = udiv(wave, 2 * slices)
    g = (part0 + p) * 2 + umod(wave, 2)
    return p, g, umod(udiv(wave, 2), slices)


def ug_red_slot(rs, p, bb, ks, t):
    """RED's 64-lane slot of an ug task's partial C: group p, half bb, K slice
    ks, gate (t 0) or up (t 1)."""
    return ((p * 2 + bb) * rs.ug_k_slices + ks) * 2 + t


def pairwise_sum(vs):
    """Vs summed as a balanced tree, neighbours first: (v0 + v1) + (v2 + v3)."""
    while len(vs) > 1:
        vs = [vs[i] + vs[i + 1] for i in range(0, len(vs), 2)]
    return vs[0]


def ug_ahead(slices):
    """An ug wave's rounds in flight past the one computing: quarters (2-step
    rounds) all 4 at once (the item's 16 KB a wave in one round trip), halves
    one (two 8-step rounds would hold 128 VGPRs)."""
    return 4 if slices == 4 else 1


def ug_first_loads(c, e, part0):
    """An ug item's first rounds of weight loads (`gemv_fp4_gu`'s `pre`): issued
    before the item waits on its x rows."""
    p, g, ks = ug_wave_pair(c, part0)
    rounds = ug_rounds(HIDDEN, ks, c["rs"].ug_k_slices)
    ahead = ug_ahead(c["rs"].ug_k_slices)
    return [gu_loads(c, e, g, *rounds[q]) for q in range(min(ahead, len(rounds)))]


@traced
def ug_gemv_red(c, e, part0, col, pre, btok=None):
    """`ug_pass`'s GEMV -> RED (the waves' partial C), then a barrier."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    rs = c["rs"]
    p, g, ks = ug_wave_pair(c, part0)
    accs = gemv_fp4_gu(c, e, g, ks, col, pre, btok)
    bb = umod(wave, 2)
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, bb, ks, t)
        fx.ptr_store(accs[t], red + (slot * 64 + lane) * 4)
    gpu.barrier()
    c["mark"](TL["ugmma"])


@traced
def ug_epi(c, part0, first, count):
    """`ug_pass`'s epilogue from RED -> MID."""
    tid, rs = c["tid"], c["rs"]
    for pas in range_constexpr(0, rs.ug_groups * rs.tile_picks * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


@traced
def ug_pass(c, e, part0, first, count, col, pre=None):
    """An ug task's GEMV and epilogue for the slot's picks first .. first +
    min(count, TILE) (column lane % 16's x in LDS row `col`)."""
    ug_gemv_red(c, e, part0, col, pre)
    ug_epi(c, part0, first, count)


@traced
def load_x4_rows(c, token_of, live):
    """MXFP4 rows `token_of(j)`, j < `live` (<= TILE; traced or int), of
    scratch X4R / X4RS into LDS rows j of `xl` / `xsl`: the first `live`
    lanes wait on their token's X4RDY, then plain 16-byte loads."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"]([(c["x4rdy"], token_of(fx.min(tid, live - 1)), 1)])
    gpu.barrier()
    for mb, width, dst in (("x4r", X4_WORDS, c["xl"]), ("x4rs", GROUPS, c["xsl"])):
        quads = width // 4
        for i in range_constexpr(-(-TILE * quads // THREADS)):
            q = tid + THREADS * i
            row = udiv(q, quads)
            if (q < TILE * quads) & (row < live):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(row) * width + umod(q, quads) * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                fx.ptr_store(v, dst + (row * lds_row(width) + umod(q, quads) * 4))
    gpu.barrier()


def gather_x4r(c, first, count):
    """The X4R rows and codes of the slot's picks first .. first +
    min(count, TILE) into LDS rows 0 .."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        pick = c["rs"].pick_at(tab, first + fx.min(j, count - 1))
        return udiv(pick, topk)

    load_x4_rows(c, token, fx.min(count, TILE))


@traced
def ug_epilogue(c, part0, idx, first, count):
    """Thread `idx`'s value of an ug task: clamped silu x up of its (group,
    pick j, column), the group's MXFP4 code, its nibble of MID (the pick's row,
    `first` + j in the pick order): 8 columns' nibbles a word."""
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    cols = rs.tile_picks
    if idx < rs.ug_groups * cols * UG_PART:
        p = udiv(idx, cols * UG_PART)
        part = part0 + p
        t = udiv(umod(idx, cols * UG_PART), UG_PART)
        i = umod(idx, UG_PART)
        tile = udiv(i, 16)
        r = umod(i, 16)
        at = (16 * udiv(r, 4) + t) * 4 + umod(r, 4)
        g, up = [
            pairwise_sum(
                [
                    fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, tt) * 64 * 4 + at)
                    for ks in range(rs.ug_k_slices)
                ]
            )
            for tt in range(2)
        ]
        # aiter's stage-1 SiLU with the swiglu clamp (`_activation_mul_batch`)
        gc = fx.min(g, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        v = gc * sig * uc
        amax = butterfly(abs(v), (1, 2, 4, 8, 16), fx.max)
        code = e8m0_up(amax)
        qs = as_ir_value((code << 23).bitcast(fx.Float32))
        nb = xshfl(v, 1)
        # this (even) lane's and the next column's nibbles in byte 0
        b = fx.Int32(
            rocdl.cvt_scalef32_pk_fp4_f32(
                T.i32, as_ir_value(fx.Int32(0)), as_ir_value(v), as_ir_value(nb), qs, 0
            )
        )
        word = b
        for q in range_constexpr(1, 4):
            word = word | (lane_gather(b, fx.min(lane + 2 * q, 63)) << (8 * q))
        row = first + t
        if (umod(i, 8) == 0) & (t < count):
            st_dev(word, c["mid"], row * d.mid_words + part * 4 + udiv(i, 8))
        if (i == 0) & (t < count):
            st_dev(code, c["mids"], mid_code_index(d, row, part))


# ---------------------------------------------------------------- down
def scale_block_loads(c, ws, first_row, scale_cols):
    """The loads of the 32-row e8m0 block holding `first_row`: in aiter's
    shuffle order a block is contiguous (both 16-row halves, all of K). A lane
    past the block re-reads its last 16 bytes."""
    lane = c["lane"]
    words = scale_cols * 8
    block = udiv(first_row, 32) * words
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(ws),
                block + fx.min(256 * i + lane * 4, words - 4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for i in range((words + 255) // 256)
    ]


def scale_block_store(c, svs, sl):
    lane = c["lane"]
    for i in range_constexpr(len(svs)):
        fx.ptr_store(svs[i], sl + (256 * i + lane * 4))


def lds_scales(sl, local_row, lane, st0, blk, scale_cols):
    """K steps st0 .. st0 + blk's scale bytes of this lane's row from a 32-row
    scale block in LDS (`local_row` its row in the block): an even step and the
    next are bytes 2 apart of one word."""
    out, word = [], None
    for i in range(blk):
        idx = scale_index(local_row, (st0 + i) * 4 + udiv(lane, 16), scale_cols, True)
        if (st0 + i) % 2 == 0 or word is None:
            word = fx.ptr_load(sl + udiv(idx, 4))
        out.append((word >> (umod(idx, 4) * 8)) & 0xFF)
    return out


def mid_code_index(d, row, group):
    """MIDS word of pick row `row`'s MX group `group` (32 columns): a K step's
    4 groups apart, so the steps of one group % 4 lie together (`mid_operands`'
    lane j reads groups j, j + 4, ..)."""
    steps = d.inter // 128
    return row * d.mid_codes + umod(group, 4) * steps + udiv(group, 4)


def mid_operands(c, first, count):
    """The MFMA B operands of picks first .. first + min(count, 16) (column
    lane % 16 the pick, past them the last): each K step's 16 bytes of the
    lane's MID row (K block lane / 16) and its group's code, at device scope."""
    lane, d = c["lane"], c["d"]
    j = udiv(lane, 16)
    row = first + fx.min(umod(lane, 16), count - 1)
    steps = d.inter // 128
    lane_word = fresh(row * d.mid_words + j * 4)
    bvs = [
        fx.Vector(
            bo.buffer_load(
                rsrc(c["mid"].value),
                lane_word + st * 16,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for st in range(steps)
    ]
    base = mid_code_index(d, row, j)
    sbs = []
    for w0 in range_constexpr(0, steps, 4):
        n = min(4, steps - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value), base + w0, vec_width=n, dtype=T.i32, cache_modifier=CM_DEV
        )
        if const_expr(n == 1):
            sbs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sbs += [fx.Int32(v[k]) for k in range(n)]
    return bvs, sbs


def down_ug_flags(c, ucs):
    """This lane's ug flags of a down round's slots `ucs`: flag f a (slot,
    pick tile past one token tile, part), a tile past the slot's repeating its
    last; lane l takes flags l, l + 64, .."""
    rs = c["rs"]
    ug_parts = rs.ug_parts
    per_slot = rs.slot_tiles * ug_parts if rs.multi else ug_parts
    n = len(ucs) * per_slot
    return [
        _down_ug_flag(c, ucs, fx.min(c["lane"] + 64 * j, n - 1), per_slot)
        for j in range(-(-n // 64))
    ]


def _down_ug_flag(c, ucs, f, per_slot):
    rs, tab = c["rs"], c["tab"]
    ug_parts = rs.ug_parts
    mine = ucs[0]
    for i in range_constexpr(1, len(ucs)):
        mine = (udiv(f, per_slot) == i).select(ucs[i], mine)
    if const_expr(not rs.multi):
        return mplan.ug_flag(mine, umod(f, ug_parts), ug_parts)
    tile0 = rs.tile_first(tab, mine)
    tiles = rs.tile_first(tab, mine + 1) - tile0
    return mplan.ug_flag(
        mplan.polled_tile(tile0, tiles, udiv(umod(f, per_slot), ug_parts)),
        umod(f, ug_parts),
        ug_parts,
    )


@traced
def down_item(c, q, e, first, count, u, shared, pre=None):
    """Down item (slot u of expert e, rows DROWS q ..): its picks first ..
    first + count (`shared`: the shared slot, every token, weight 1). A wave
    the two 16-row tiles 16 (DROWS / 16 q + 2 wave) ..: their weights and scale
    block first, then the slot's ug flags, then a pick tile at a time its MID
    rows (B operands) -> bf16(v w) of each (pick, row) -> CTB (tagged pairs)."""
    lane, wave, d, a, tab, s = c["lane"], c["wave"], c["d"], c["args"], c["tab"], c["S"]
    steps = d.inter // 128
    rg0 = q * (DROWS // ROWS) + 2 * wave
    if const_expr(pre is None):
        pre = down_loads(c, e, q)
    avs, svs = pre
    if const_expr(shared):
        n = c["rs"].ns_ug
        flags = [fx.min(lane + 64 * j, n - 1) for j in range(-(-n // 64))]
        c["poll"]([(c["ugs"], f, 1) for f in flags])
    elif const_expr(c["rs"].slot_units):
        n = c["rs"].ug_parts
        c["poll"]([(c["ugf"], u * n + fx.min(lane + 64 * j, n - 1), 1) for j in range(-(-n // 64))])
    else:
        c["poll"]([(c["ugf"], f, 1) for f in down_ug_flags(c, [u])])
    c["mark"](TL["dflag"])
    sl = c["wsl"] + wave * wsl_words(d)
    scale_block_store(c, svs, sl)
    sas = [
        lds_scales(sl, t * 16 + umod(lane, 16), lane, 0, steps, d.down_scale_cols)
        for t in range(2)
    ]
    jj = umod(lane, 16)
    j4 = udiv(lane, 16)
    for j0 in range_constexpr(0, s, TILE):
        if j0 < count:
            down_pick_tile(c, rg0, avs, sas, first + j0, count - j0, j0, jj, j4, shared)


def down_loads(c, e, q):
    """A down item's weight operands (two 16-row tiles a wave, all K) and its
    32-row scale block: loads only."""
    wave, d, a = c["wave"], c["d"], c["args"]
    steps = d.inter // 128
    rg0 = q * (DROWS // ROWS) + 2 * wave
    avs = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, rg0 + t, 0, steps)
        for t in range(2)
    ]
    svs = scale_block_loads(c, a["w2_s"], e * HIDDEN + rg0 * ROWS, d.down_scale_cols)
    return avs, svs


@traced
def down_pick_tile(c, rg0, avs, sas, first, count, j0, jj, j4, shared):
    """`down_item`'s picks first .. first + min(count, 16): column jj."""
    d, tab, s = c["d"], c["tab"], c["S"]
    steps = d.inter // 128
    bvs, sbs = mid_operands(c, first, count)
    col = fx.min(jj, count - 1)
    if const_expr(shared):
        p = (j0 + col) * TOPK + TOPK_ROUTED  # token t's shared pick: t topk + 8
        w = fx.Float32(1.0)
    else:
        p = c["rs"].pick_at(tab, first + col)
        w = c["rs"].pick_w(tab, p)
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    for t in range_constexpr(2):
        accs = [zero for _ in range(DOWN_CHAINS)]
        for i in range_constexpr(steps):
            h = i % DOWN_CHAINS
            accs[h] = mfma_scaled(avs[t][i], bvs[i], accs[h], sas[t][i], sbs[i], FP4, FP4)
        acc = accs[0]
        for h in range_constexpr(1, DOWN_CHAINS):
            acc = acc + accs[h]
        if jj < count:
            pair = p * (HIDDEN // 2) + ((rg0 + t) * ROWS + 4 * j4) // 2
            c["put_bf"](c["ctb"], 2 * pair, [acc[r] * w for r in range(4)])


# ---------------------------------------------------------------- tile-mode down
def pf_words(d) -> int:
    """A prefetched down slot in LDS: the w2 tile (16 rows x I / 2 bytes), then
    its 32-row scale block, each in whole 1 KB chunks."""
    return 2 * d.inter + down_scale_words(d)


@traced
def down_prefetch(c, task):
    """Tile mode: the w2 tile of rows 16 task .. and its 32-row scale block of
    slots 0 .. min(|U|, NPF) into LDS `dpf` by direct-to-LDS loads (nontemporal),
    waited for at the start of `down_tile`: they stream under the CTA's ug."""
    s, tab, lane, wave, d, a = c["S"], c["tab"], c["lane"], c["wave"], c["d"], c["args"]
    npf = c["npf"]
    if const_expr(npf > 0):
        nu = c["rs"].n_union(tab, s)
        tchunks = 2 * d.inter // 256
        schunks = down_scale_words(d) // 256
        per = tchunks + schunks
        sblock = 32 * d.down_scale_cols  # bytes of a 32-row scale block
        base = uniform(fx.Int32(fx.ptrtoint(c["dpf"])))
        z = fx.Int32(0)
        for i in range_constexpr(-(-npf * per // WAVES)):
            k = wave + WAVES * i
            u = udiv(k, per)
            ch = umod(k, per)
            if (u < nu) & (k < npf * per):
                e = c["rs"].union_expert(tab, s, u)
                dst = base + uniform(u * (pf_words(d) * 4) + ch * 1024)
                ptr = fx.inttoptr(
                    fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(dst)
                )
                if ch < tchunks:
                    at = (e * HIDDEN + task * ROWS) * (d.inter // 2) + ch * 1024 + lane * 16
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc(a["w2"]), fx.to_llvm_ptr(ptr), fx.Int32(16), at, z, z, CM_NT
                    )
                else:
                    blk = udiv(e * HIDDEN + task * ROWS, 32) * sblock
                    at = blk + fx.min((ch - tchunks) * 1024 + lane * 16, sblock - 16)
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc(a["w2_s"]), fx.to_llvm_ptr(ptr), fx.Int32(16), at, z, z, CM_NT
                    )


@traced
def down_slot(c, task, u, nu, from_lds):
    """Tile mode: down task `task` (rows 16 task ..) on slot u of U: the
    MXFP4 x MXFP4 GEMV of its picks' MID rows, each pick's contribution ->
    LDS `contrib` (`[pick][16 rows]` f32)."""
    s, lane, wave, tab, d, a = c["S"], c["lane"], c["wave"], c["tab"], c["d"], c["args"]
    steps = d.inter // 128
    e = c["rs"].union_expert(tab, s, u)
    first = c["rs"].slot_first(tab, u)
    count = c["rs"].slot_first(tab, u + 1) - first
    if const_expr(from_lds):
        slot = c["dpf"] + u * pf_words(d)
        avs = [
            fx.Vector(
                fx.ptr_load(
                    slot + (st * 256 + lane * 4), result_type=fx.Vector.make_type(4, fx.Int32)
                )
            )
            for st in range(steps)
        ]
        sl = slot + 2 * d.inter
    else:
        avs = fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, task, 0, steps)
        svs = scale_block_loads(c, a["w2_s"], e * HIDDEN + task * ROWS, d.down_scale_cols)
        sl = c["wsl"] + wave * wsl_words(d)
        scale_block_store(c, svs, sl)
    if u == nu - 1:
        n = c["rs"].ns_ug
        c["poll"]([(c["ugs"], fx.min(lane + 64 * j, n - 1), 1) for j in range(-(-n // 64))])
    else:
        c["poll"]([(c["ugf"], f, 1) for f in down_ug_flags(c, [u])])
    c["mark"](TL["dflag"])
    bvs, sbs = mid_operands(c, first, count)
    sas = lds_scales(
        sl, umod(task, 2) * 16 + umod(lane, 16), lane, 0, steps, d.down_scale_cols
    )
    jj = umod(lane, 16)
    col = fx.min(jj, count - 1)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(steps):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(avs[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP4)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * udiv(lane, 16) + q
        if jj < count:
            fx.ptr_store(acc[q].bitcast(fx.Int32), c["contrib"] + (pick * 16 + r))


@traced
def down_tile(c, task):
    """Tile mode: rows 16 task .. over every slot of U (a wave a slot, round
    robin; the first NPF slots' weights from LDS), then the combine in each
    token's top-k order -> pushed to every rank."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    nu = c["rs"].n_union(tab, s)
    npf = c["npf"]
    # the prefetched tiles landed (every wave's loads)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    for rnd in range(0, (nu + WAVES - 1) // WAVES, 1):
        u = wave + WAVES * rnd
        if u < nu:
            if u < npf:
                down_slot(c, task, u, nu, True)
            else:
                down_slot(c, task, u, nu, False)
    gpu.barrier()
    down_combine(c, task, 0, s)
    xp.task_done(c, "ffn", task)


@traced
def down_combine(c, task, t0, n):
    """Tile mode: down task `task` for tokens t0 .. t0 + n: the contributions
    summed in bf16 in each token's top-k order (the shared pick last, weight
    1), the sum pushed to every rank."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    topk = c["rs"].topk
    if tid < ROWS * n:
        r = umod(tid, ROWS)
        tl = udiv(tid, ROWS)
        t = plus(t0, tl)
        # aiter's stage 2 adds each bf16(v * w) into a bf16 buffer: a rounding
        # at every add (its order is the atomics'; here top-k order)
        routed = fx.Float32(0.0)
        for k in range_constexpr(topk):
            w = c["rs"].route_w(tab, s, t, k)
            v = fx.ptr_load(c["contrib"] + ((t * topk + k) * 16 + r)).bitcast(fx.Float32)
            routed = bf16_round(routed + bf16_round(v * w))
        fx.ptr_store(routed, c["pair"] + tid)
    gpu.barrier()
    if tid < ROWS * n // 2:
        rp = umod(tid, ROWS // 2)
        tl = udiv(tid, ROWS // 2)
        t = plus(t0, tl)
        v0 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp))
        v1 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp + 1))
        col = task * ROWS + 2 * rp
        xp.ffn_put(c, t, col, v0, v1)
    gpu.barrier()


# ---------------------------------------------------------------- combine
@traced
def stage_combine(c, task):
    """Rows 16 task .. of every token: its picks' bf16(v w) (CTB) summed in
    top-k order (the shared pick last), rounded to bf16 at every add (aiter's
    stage 2 adds bf16 atomically, in no fixed order) -> pushed to every rank."""
    s, tid, d = c["S"], c["tid"], c["d"]
    if tid < s * (ROWS // 2):
        t = udiv(tid, ROWS // 2)
        row = task * ROWS + 2 * umod(tid, ROWS // 2)
        ws = c["poll"](
            [(c["ctb"], (t * TOPK + k) * (HIDDEN // 2) + row // 2, 1) for k in range(TOPK)]
        )
        acc0, acc1 = fx.Float32(0.0), fx.Float32(0.0)
        for k in range_constexpr(TOPK):
            lo, hi = bf2_f32(ws[k][0])
            acc0 = bf16_round(acc0 + lo)
            acc1 = bf16_round(acc1 + hi)
        xp.ffn_put(c, t, row, acc0, acc1)
    xp.task_done(c, "ffn", task)


# ---------------------------------------------------------------- the work queue
@traced
def ug_item(c, item, xok, shared):
    """Ug item `item` (shared: of the shared slot's; else of the routed
    units'): (unit, part) -> MID, then its flag. Its first weight rounds go out
    before it waits on x (one token tile: every token's rows into LDS once a
    CTA, `xok`; past one: the unit's pick rows)."""
    s, tab, lane, tid = c["S"], c["tab"], c["lane"], c["tid"]
    rs = c["rs"]
    ug_parts, multi = rs.ug_parts, rs.multi
    unit = udiv(item, ug_parts)
    part0 = umod(item, ug_parts) * rs.ug_groups
    if const_expr(shared):
        e = fx.Int32(SHARED_ID)
        tile0 = unit * TILE
        first = rs.picks - s + tile0
        count = s - tile0
    elif const_expr(not multi):
        e = c["rs"].union_expert(tab, s, unit)
        first = c["rs"].slot_first(tab, unit)
        count = c["rs"].slot_first(tab, unit + 1) - first
    else:
        u = c["rs"].tile_slot(tab, unit)
        first = mplan.tile_pick0(
            c["rs"].slot_first(tab, u), unit, c["rs"].tile_first(tab, u)
        )
        count = c["rs"].slot_first(tab, u + 1) - first
        e = c["rs"].union_expert(tab, s, u)
    pre = ug_first_loads(c, e, part0)
    jl = fx.min(umod(lane, 16), count - 1)
    if const_expr(multi):
        if const_expr(shared):
            load_x4_rows(c, lambda j: tile0 + j, fx.min(count, TILE))
        else:
            gather_x4r(c, first, count)
        col = jl
    else:
        if (xok & 1) == 0:
            load_x4_rows(c, lambda j: j, s)
        xok = xok | 1
        if const_expr(rs.tile_mode and not shared):
            # the down tiles' prefetch behind this item's weight loads
            if (xok & 2) == 0:
                down_prefetch(c, first_task(c["bid"], 0))
            xok = xok | 2
        if const_expr(shared):
            col = jl
        else:
            col = udiv(c["rs"].pick_at(tab, first + jl), TOPK)
    ug_pass(c, e, part0, first, count, col, pre)
    publish(c["put"], c["ugs"] if shared else c["ugf"], item, 1, tid == 0)
    c["mark"](TL["ugpub"])
    return xok


def routed_ug_items(c):
    """The routed ug items of this step (the route table in LDS)."""
    rs, tab, s = c["rs"], c["tab"], c["S"]
    nu = rs.n_union(tab, s)
    units = rs.tile_first(tab, nu - 1) if rs.multi and not rs.slot_units else nu - 1
    return units * rs.ug_parts


def queue_total(c):
    rs, tab, s = c["rs"], c["tab"], c["S"]
    if rs.tile_mode:
        return rs.ns_ug + routed_ug_items(c)
    return rs.ns + routed_ug_items(c) + (rs.n_union(tab, s) - 1) * D_ITEMS


@traced
def run_item(c, item, xok):
    """Queue item `item`: shared ug, shared down, routed ug, routed down."""
    s, tab = c["S"], c["tab"]
    rs = c["rs"]
    ns_ug, ns = rs.ns_ug, rs.ns
    if item < ns_ug:
        xok = ug_item(c, item, xok, True)
    elif const_expr(rs.tile_mode):
        xok = ug_item(c, item - ns_ug, xok, False)
    else:
        if item < ns:
            down_item(c, item - ns_ug, fx.Int32(SHARED_ID), rs.picks - s, fx.Int32(s), 0, True)
        else:
            r = item - ns
            if const_expr(not rs.multi and LAG > 0):
                # slot k's ug items, then slot k - LAG's down items: a down
                # item comes ~LAG x 48 items after its slot's ug items
                P = rs.ug_parts
                nr = c["rs"].n_union(tab, s) - 1
                le = fx.min(fx.Int32(LAG), nr)
                head = le * P
                mid = (nr - le) * (P + D_ITEMS)
                rm = fx.max(r - head, 0)
                m = udiv(rm, P + D_ITEMS)
                w = umod(rm, P + D_ITEMS)
                tl = fx.max(r - head - mid, 0)
                in_head = r < head
                in_mid = (r >= head) & (r - head < mid)
                is_ug = in_head | (in_mid & (w < P))
                ug_flat = in_head.select(r, (le + m) * P + w)
                u = in_mid.select(m, nr - le + udiv(tl, D_ITEMS))
                q = in_mid.select(w - P, umod(tl, D_ITEMS))
            else:
                ug_r = routed_ug_items(c)
                is_ug = r < ug_r
                ug_flat = r
                u = udiv(fx.max(r - ug_r, 0), D_ITEMS)
                q = umod(fx.max(r - ug_r, 0), D_ITEMS)
            if is_ug:
                xok = ug_item(c, ug_flat, xok, False)
            else:
                first = c["rs"].slot_first(tab, u)
                count = c["rs"].slot_first(tab, u + 1) - first
                e = c["rs"].union_expert(tab, s, u)
                down_item(c, q, e, first, count, u, False)
    return xok


# ---------------------------------------------------------------- pipelined queue
# One token tile, `ug_groups` 1: the next item's weights are loaded under this
# item's epilogue (and its flag's store drain), carried across the loop as one
# shape for both kinds: 16 four-dword operands + 8 scale words a lane.
def pack_ug(pre):
    vecs = [pre[r][1][t][i] for r in range(4) for t in range(2) for i in range(2)]
    ints = [pre[r][0][t] for r in range(4) for t in range(2)]
    return vecs + ints


def unpack_ug(pk):
    vecs, ints = pk[:16], pk[16:]
    return [
        ([ints[r * 2], ints[r * 2 + 1]], [[vecs[r * 4 + t * 2 + i] for i in range(2)] for t in range(2)])
        for r in range(4)
    ]


def pack_down(pre):
    avs, svs = pre
    assert len(svs) == 1 and len(avs[0]) == 8
    sv = svs[0]
    return avs[0] + avs[1] + [fx.Int32(sv[k]) for k in range(4)] + [fx.Int32(0)] * 4


def unpack_down(pk):
    vecs, ints = pk[:16], pk[16:]
    return [vecs[:8], vecs[8:]], [fx.Vector.from_elements(ints[:4], fx.Int32)]


def zero_pack():
    return [fx.Vector.filled(4, 0, fx.Int32) for _ in range(16)] + [fx.Int32(0)] * 8


def item_kind(c, item):
    """Queue item -> (kind: 0 shared ug, 1 shared down, 2 routed ug, 3 routed
    down; its index in its kind's items: ug (unit x parts + part), down
    (slot, rows block)). Routed kinds read the route table."""
    rs, tab, s = c["rs"], c["tab"], c["S"]
    P = rs.ug_parts
    r = item - rs.ns
    ug_r = (rs.n_union(tab, s) - 1) * P
    r2 = fx.max(r - ug_r, 0)
    kind = (item < rs.ns_ug).select(
        fx.Int32(0),
        (item < rs.ns).select(fx.Int32(1), (r < ug_r).select(fx.Int32(2), fx.Int32(3))),
    )
    ug_i = (item < rs.ns_ug).select(item, r)
    u = udiv(r2, D_ITEMS)
    q = (item < rs.ns).select(item - rs.ns_ug, umod(r2, D_ITEMS))
    return kind, ug_i, u, q


@traced
def issue_item(c, item):
    """The weight loads of queue item `item` (its pack): loads only."""
    s, tab = c["S"], c["tab"]
    rs = c["rs"]
    kind, ug_i, u, q = item_kind(c, item)
    is_ug = (kind == 0) | (kind == 2)
    e = (kind < 2).select(fx.Int32(SHARED_ID), c["rs"].union_expert(tab, s, fx.min(u, rs.max_u - 1)))
    eu = (kind == 0).select(fx.Int32(SHARED_ID), c["rs"].union_expert(tab, s, udiv(ug_i, rs.ug_parts)))
    pk = zero_pack()
    if is_ug:
        pk = pack_ug(ug_first_loads(c, eu, umod(ug_i, rs.ug_parts)))
    else:
        pk = pack_down(down_loads(c, e, q))
    return pk


@traced
def ug_part1(c, i, xok, shared, pre):
    """Ug item i (of the shared or the routed ones) up to its epilogue."""
    s, tab, lane = c["S"], c["tab"], c["lane"]
    rs = c["rs"]
    unit = udiv(i, rs.ug_parts)
    part0 = umod(i, rs.ug_parts)
    if const_expr(shared):
        e = fx.Int32(SHARED_ID)
        first = rs.picks - s
        count = fx.Int32(s)
    else:
        e = c["rs"].union_expert(tab, s, unit)
        first = c["rs"].slot_first(tab, unit)
        count = c["rs"].slot_first(tab, unit + 1) - first
    if const_expr(rs.multi):
        # every pick tile of the slot on the weights loaded once; x rows from
        # scratch (every token's X4RDY waited for once a CTA); each tile's
        # epilogue but the last one's here
        if (xok & 1) == 0:
            if c["tid"] < s:
                c["poll"]([(c["x4rdy"], c["tid"], 1)])
            gpu.barrier()
        xok = xok | 1
        for j0 in range_constexpr(0, s, TILE):
            if j0 < count:
                jl = fx.min(umod(lane, 16), count - j0 - 1)
                if const_expr(shared):
                    tok = j0 + jl
                else:
                    tok = udiv(c["rs"].pick_at(tab, first + j0 + jl), TOPK)
                ug_gemv_red(c, e, part0, None, pre, tok)
                if j0 + TILE < count:
                    ug_epi(c, part0, first + j0, count - j0)
                    gpu.barrier()
        return xok
    jl = fx.min(umod(lane, 16), count - 1)
    if (xok & 1) == 0:
        load_x4_rows(c, lambda j: j, s)
    xok = xok | 1
    if const_expr(shared):
        col = jl
    else:
        col = udiv(c["rs"].pick_at(tab, first + jl), TOPK)
    ug_gemv_red(c, e, part0, col, pre)
    return xok


@traced
def ug_part2(c, i, shared):
    """Ug item i's epilogue -> MID, then its flag."""
    s, tab, tid = c["S"], c["tab"], c["tid"]
    rs = c["rs"]
    unit = udiv(i, rs.ug_parts)
    part0 = umod(i, rs.ug_parts)
    if const_expr(shared):
        first = rs.picks - s
        count = fx.Int32(s)
    else:
        first = c["rs"].slot_first(tab, unit)
        count = c["rs"].slot_first(tab, unit + 1) - first
    if const_expr(rs.multi):
        j0 = udiv(count - 1, TILE) * TILE  # the last pick tile's
        ug_epi(c, part0, first + j0, count - j0)
    else:
        ug_epi(c, part0, first, count)
    publish(c["put"], c["ugs"] if shared else c["ugf"], i, 1, tid == 0)
    c["mark"](TL["ugpub"])


@traced
def run_queue_pipe(c, bid):
    """`run_queue` with each item's weights loaded under the previous item's
    epilogue: the ticket of the next item taken at an item's start, read past
    its GEMV; the next item's loads issued then (when it needs no route table
    this CTA has not loaded yet), before the epilogue and the flag."""
    tid, tab, s = c["tid"], c["tab"], c["S"]
    rs = c["rs"]
    item = first_task(bid, rs.item0)
    lim = fx.Int32(rs.cap)
    xok = fx.Int32(0)
    tok = fx.Int32(0)
    pv = fx.Int32(0)
    pk = zero_pack()
    while item < lim:
        take = lim > BLOCKS
        ticket = fx.Int32(0)
        if take & (tid == 0):
            at = c["ugq"].value + fx.Int64(c["tag"] * 4)
            ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
            ticket = fx.Int32(fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent"))
        if (item >= rs.nfree) & (tok == 0):
            load_route(c, tab)
            c["mark"](TL["table"])
            tok = fx.Int32(1)
            lim = queue_total(c)
        if (pv == 0) & (item < lim):
            pk = issue_item(c, item)
        kind, ug_i, u, q = item_kind(c, item)
        live = item < lim
        if live & (kind == 0):
            xok = ug_part1(c, ug_i, xok, True, unpack_ug(pk))
        if live & (kind == 2):
            xok = ug_part1(c, ug_i, xok, False, unpack_ug(pk))
        if live & (kind == 1):
            down_item(c, q, fx.Int32(SHARED_ID), rs.picks - s, fx.Int32(s), 0, True, unpack_down(pk))
        if live & (kind == 3):
            first = c["rs"].slot_first(tab, u)
            count = c["rs"].slot_first(tab, u + 1) - first
            e = c["rs"].union_expert(tab, s, u)
            down_item(c, q, e, first, count, u, False, unpack_down(pk))
        # the next item: its ticket, then its loads under this item's epilogue
        if take & (tid == 0):
            fx.ptr_store(ticket, tab + rs.queue0)
        gpu.barrier()
        nxt = take.select(fx.ptr_load(tab + rs.queue0) + BLOCKS, lim)
        pv = fx.Int32(0)
        if (nxt < lim) & ((nxt < rs.nfree) | (tok == 1)):
            pk = issue_item(c, nxt)
            pv = fx.Int32(1)
        if live & (kind == 0):
            ug_part2(c, ug_i, True)
        if live & (kind == 2):
            ug_part2(c, ug_i, False)
        item = nxt


@traced
def run_queue(c, bid):
    """The work queue: the first round placed (CTA b its item (b - item0) mod
    256), the rest taken from the launch's counter (`ugq`), a ticket taken at
    an item's start and read at its end. Items past the routing-free ones need
    the route table (loaded once a CTA, which also fixes the item count)."""
    tid, tab = c["tid"], c["tab"]
    rs = c["rs"]
    item = first_task(bid, rs.item0)
    lim = fx.Int32(rs.cap)
    xok = fx.Int32(0)
    tok = fx.Int32(0)
    while item < lim:
        take = lim > BLOCKS
        ticket = fx.Int32(0)
        if take & (tid == 0):
            at = c["ugq"].value + fx.Int64(c["tag"] * 4)
            ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
            ticket = fx.Int32(fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent"))
        if (item >= rs.nfree) & (tok == 0):
            load_route(c, tab)
            c["mark"](TL["table"])
            tok = fx.Int32(1)
            lim = queue_total(c)
        if item < lim:
            xok = run_item(c, item, xok)
        if take & (tid == 0):
            fx.ptr_store(ticket, tab + rs.queue0)
        gpu.barrier()
        item = take.select(fx.ptr_load(tab + rs.queue0) + BLOCKS, lim)
    if const_expr(rs.tile_mode):
        if tok == 0:
            load_route(c, tab)
            c["mark"](TL["table"])
        if (xok & 2) == 0:
            down_prefetch(c, first_task(bid, 0))


# ---------------------------------------------------------------- reduce
@traced
def stage_reduce(c, task):
    """Columns RED_COLS (32) task ..: the TP ranks' partials, summed in fp32 in
    rank order 0 .. tp - 1 on every rank (`sum_partials`) -> bf16 -> `out`."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * RED_COLS // 2, THREADS):
        reduce_pair(c, task, pas + tid)


@traced
def reduce_pair(c, task, idx):
    s, tp = c["S"], c["d"].tp
    a = c["args"]
    if idx < s * RED_COLS // 2:
        t = udiv(idx, RED_COLS // 2)
        col = task * RED_COLS + 2 * umod(idx, RED_COLS // 2)
        acc0, acc1 = xp.partial_sum(c, "ffn", t, col)
        bo.buffer_store(acc0.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col)
        bo.buffer_store(acc1.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col + 1)


# ---------------------------------------------------------------- LDS, context, run
def stage_lds(s, rs):
    """Word offsets into `Smem.stage`: the waves' scale blocks (`wsl`, the ug
    and down stages'), then the ug stage's MXFP4 x tile, or the down stage's
    routed contributions (`[pick][16 rows]` f32). A barrier ends every stage."""
    d = rs.dims
    rows = tile_rows(s)
    x4 = rows * X_ROW
    groups = rows * S_ROW
    wsl = WAVES * wsl_words(d)
    offsets = {"wsl": 0, "x4rl": wsl, "x4rsl": wsl + x4}
    words = wsl + x4 + groups
    npf = 0
    if rs.tile_mode:
        # the down contributions alias the x tile (dead past the queue); the
        # prefetched down slots past it, as many as the LDS holds
        assert rs.picks * 16 <= x4 + groups
        offsets["contrib"] = wsl
        offsets["dpf"] = words
        fixed = 2 * WAVES * 64 * 4 + rs.tab_words + ROWS * s + words
        npf = min(rs.max_u, max(0, (LDS_WORDS - fixed - 64) // pf_words(d)))
        words += npf * pf_words(d)
    if rs.seam or rs.aseam:
        words = max(words, sm.lds_words(s))
    return offsets, words, npf
    return offsets, words


def moe_smem(s, rs):
    _, words, _ = stage_lds(s, rs)

    @fx.struct
    class Smem:
        # an ug task's partial C: 2 tiles a wave (``ug_red_slot``)
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        tab: fx.Array[fx.Int32, rs.tab_words, 16]
        # one token tile's 16 rows of each token: the combine's sums
        pair: fx.Array[fx.Float32, ROWS * s, 16]
        stage: fx.Array[fx.Int32, words, 16]

    return Smem


def moe_context(key, rs, lds, mb, bases, layout, scratch, args, rank, sym):
    tid = fresh(fx.thread_idx.x)
    c = {
        "S": key.tokens,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "tab": lds.tab.ptr,
        "pair": lds.pair.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "tag": mb.tag,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": sym,
        "rs": rs,
        "d": rs.dims,
        "args": args,
        # x written before this launch: plain loads, no readiness wait
        "x_cm": 0,
        "debug": key.debug,
    }
    offsets, _, npf = stage_lds(key.tokens, rs)
    for name, off in offsets.items():
        c[name] = lds.stage.ptr + off
    c["stage_base"] = lds.stage.ptr
    c["npf"] = npf
    from vllm.models.deepseek_v41.amd.mono.common.sync import sreg

    for region, (off, _) in layout.items():
        c[region] = sreg(scratch, off, region)
    return c


@traced
def run_moe(c, key, bid):
    """The MoE stages, in order."""
    s, tid = key.tokens, c["tid"]
    rs = c["rs"]
    tab = c["tab"]
    mark = c["mark"]
    if const_expr(key.seam):
        c["tlx"] = TL
        for task in range(first_task(bid, 0), sm.SLICES, BLOCKS):
            sm.stage_push(c, task)
        mark(TL["spush"])
        for task in range(first_task(bid, 0), sm.SLICES, BLOCKS):
            sm.stage_slice(c, task)
        mark(TL["sslice"])
        for t in range(first_task(bid, sm.GATE0), s, BLOCKS):
            sm.stage_gate(c, t)
            publish(c["put"], c["x4rdy"], t, 1, tid == 0)
            sm.stage_comb(c, t)
            if const_expr(key.aseam):
                publish(c["put"], c["cbrdy"], t, 1, tid == 0)
        mark(TL["sgate"])
    else:
        for t in range(first_task(bid, XQ0), s, BLOCKS):
            stage_xq(c, t)
            publish(c["put"], c["x4rdy"], t, 1, tid == 0)
    mark(TL["xq"])
    for task in range(first_task(bid, rs.router0), rs.router_tasks, BLOCKS):
        stage_router(c, task)
    mark(TL["router"])
    if const_expr(not rs.local_route):
        for t in range(first_task(bid, rs.route0), s, BLOCKS):
            stage_route(c, t)
    mark(TL["route"])
    c["xl"], c["xsl"] = c["x4rl"], c["x4rsl"]
    if const_expr(rs.slot_units):
        run_queue_pipe(c, bid)
    else:
        run_queue(c, bid)
    mark(TL["queue"])
    if const_expr(rs.tile_mode):
        down_tile(c, first_task(bid, 0))
    else:
        stage_combine(c, first_task(bid, 0))
    mark(TL["combine"])
    if const_expr(key.aseam):
        run_tail(c, key, bid, TL)
    else:
        for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
            stage_reduce(c, task)
        mark(TL["reduce"])


@traced
def run_tail(c, key, bid, tl):
    """The next layer's attention seam in place of the reduce (`seam.py` tail)."""
    s = key.tokens
    if const_expr(not key.seam):
        c["tlx"] = tl
    ct = sm.tail_view(c, key.seam)
    for task in range(first_task(bid, RED0), sm.SLICES, BLOCKS):
        sm.stage_slice(ct, task)
    c["mark"](tl["aslice"])
    for t in range(first_task(bid, sm.GATE0), s, BLOCKS):
        sm.stage_gate(ct, t)
    # the comb on CTAs of their own (GATE0 + S + t < 256 for S <= 64)
    for t in range(first_task(bid, sm.GATE0 + s), s, BLOCKS):
        sm.stage_comb_cta(ct, t)
    c["mark"](tl["agate"])


def moe_args(*values) -> dict:
    """The launch's arguments by name, in `ARGS` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
