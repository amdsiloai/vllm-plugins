# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# stages/moe.py), itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM)
# at 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""The "classic" design, for the widths outside `launch.QUEUE_TOKENS` (`moe`
runs those): ug tasks placed / queued, then every CTA its down tile over all
slots.

GLM-5.3-Flash's decode MoE as one launch a layer and rank, from the normed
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
    route   (S): the parts summed in order -> f32 logits; aiter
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
    down    (256 tiles of 16 rows, one a CTA): per expert of U the MXFP4 x
            MXFP4 GEMV of its intermediate (x its routing weight -> bf16),
            summed in each token's top-k order (the shared pick last), rounded
            to bf16 at every add (aiter's stage 2 adds bf16(v w) atomically, in
            no fixed order) -> pushed to every rank's FFN region
    reduce  (128, 32 columns): the TP partials in rank order 0 .. TP - 1
            (``sum_partials``), fp32 -> bf16 -> ``out``
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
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
    TOPK_ROUTED,
    UG_PART,
    X4_WORDS,
)
from .moe_shape import MASK_WORDS, ROUTE_SLOTS, MoeBuild, route_shape
from . import seam as sm
from .knobs import knob
from . import xpush as xp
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
TAGS = 256  # the ug queue's slots, a word each: ``c["tag"]`` picks one
XQ0 = 0
# ``timeline`` stamps a CTA: its start, then the end of each stage's task loop
TL_STAGES = ("start", "xq", "router", "route", "ug", "down", "reduce", "ugx", "ugtab", "ugmma", "ugep", "dmid", "dmma", "dcomb", "rchunk", "rtop", "rnorm", "rmerge") + sm.TL_STAGES
TLS = {name: k for k, name in enumerate(TL_STAGES)}
RED0 = 0
X_ROW = lds_row(X4_WORDS)  # an LDS row of a token's MXFP4 words
S_ROW = lds_row(GROUPS)  # ... of its E8M0 codes, a word each

# the launch's kernel arguments past the routing / weights, in order
ARGS = ("x", "gate_w", "bias", "w13", "w13_s", "w2", "w2_s", "out", "dbg")


def dbg_words(tokens: int) -> int:
    """The debug buffer (f32 words): logits [S, 288], ids [S, 9] (int bits),
    weights [S, 9]."""
    return tokens * (ROUTED + 2 * (TOPK_ROUTED + 1))


def rl_on(key: MoeBuild) -> bool:
    """`RL`: every CTA routes itself (`route_local`) at <= RL rows, one tile."""
    return not route_shape(key).multi and key.tokens <= knob("RL", 1)


def logit_copies(key: MoeBuild) -> int:
    """Copies of the logits (`LC`, with `RL`): a CTA polls copy bid % LC."""
    return knob("LC", 4) if rl_on(key) else 1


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
        # `LC` copies with a local route (`RL`)
        "logit": logit_copies(key) * tokens * ROUTED * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * rs.topk,
        # a pick a row, in the slot order (``RouteShape.order0``): MXFP4 words
        # and codes (a word each), plain
        "mid": rs.picks * d.mid_words // 2,
        "mids": rs.picks * d.mid_codes // 2,
        # an ug task's done flag (``stage_ug``)
        "ugf": (rs.max_tiles if rs.multi else rs.max_u) * rs.ug_parts,
    }
    if knob("MIDTAG", 0) and not rs.multi:
        # `midtag`: MID words / codes as tagged pairs
        pairs["midp"] = rs.picks * d.mid_words
        pairs["midsp"] = rs.picks * d.mid_codes
    kpn = knob("UGK", 1)
    if kpn > 1 and not rs.multi:
        # `stage_ug_k`: the K parts' (gate, up) partials [group][part][2][pick][32] f32, the groups' part counters
        pairs["ugp"] = rs.max_u * rs.ug_parts * kpn * 2 * rs.tile_picks * UG_PART // 2
        pairs["ugc"] = -(-rs.max_u * rs.ug_parts // 2)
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
            for cp in range_constexpr(c["lc"]):
                c["put"](
                    c["logit"],
                    ((cp * s + plus(t0, tl)) * ROUTED + tile * ROWS + r) * ROUTER_PARTS + part,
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
def stage_route_q(c, t):
    """`RQ`: the work queue design's route (`moe.stage_route`: waves 0 .. 4 a
    chunk of 64 experts' top-8, wave 0 the top-8 of the 40), without its marks."""
    from .moe import route_chunk, route_merge

    wave = c["wave"]
    if wave < ROUTE_SLOTS:
        route_chunk(c, t, wave, 0)
    c["mark"](TLS["rchunk"])
    gpu.barrier()
    if wave == 0:
        route_merge(c, c["tab"], t, 0, True, lambda k: c["mark"](TLS[("rtop", "rnorm")[k]]))
    gpu.barrier()
    c["mark"](TLS["rmerge"])


@traced
def route_local(c, tab):
    """`RL`: every CTA routes each token itself from the router's logits (the
    `RQ` route, its picks straight into `tab`): no route hand-off."""
    from .moe import route_chunk, route_merge

    wave = c["wave"]
    c["logit_t0"] = umod(c["bid"], c["lc"]) * c["S"]
    for t in range_constexpr(c["S"]):
        if wave < ROUTE_SLOTS:
            route_chunk(c, t, wave, 0)
        gpu.barrier()
        if wave == 0:
            route_merge(c, tab, t, 0, False)
        gpu.barrier()


@traced
def stage_route(c, t):
    """aiter's biased_grouped_topk (one group) for token t on wave 0 (f32
    logits): 5 experts a lane (lane + 64 i, the fifth slot past 288 masked)."""
    lane, wave = c["lane"], c["wave"]
    topk = c["rs"].topk
    a = c["args"]
    if wave == 0:
        es = [lane + 64 * i for i in range(ROUTE_SLOTS)]
        ecl = [fx.min(e, ROUTED - 1) for e in es]
        live = [None if 64 * (i + 1) <= ROUTED else es[i] < ROUTED for i in range(ROUTE_SLOTS)]
        # the bias in flight before the logits' wait
        bias = [ld_f32(a["bias"], e) for e in ecl]
        assert ROUTER_PARTS == 4
        got = c["poll"](
            [
                (c["logit"], (t * ROUTED + ecl[i]) * ROUTER_PARTS + h, 2)
                for i in range(ROUTE_SLOTS)
                for h in (0, 2)
            ]
        )
        neg = fx.Float32(float("-inf"))
        logits, vals, orig = [], [], []
        for i in range_constexpr(ROUTE_SLOTS):
            parts = got[2 * i] + got[2 * i + 1]
            tot = fx.Float32(0.0)
            for p in range_constexpr(ROUTER_PARTS):
                tot = tot + parts[p].bitcast(fx.Float32)
            logits.append(tot)
            sc = _sigmoid(tot)
            # aiter's NaN guards: a NaN score weighs 0 and never wins
            orig.append(fx.Float32(fx.isnan(sc).select(fx.Float32(0.0), sc)))
            val = sc + bias[i]
            val = fx.Float32(fx.isnan(val).select(fx.Float32(LOWEST), val))
            if const_expr(live[i] is not None):
                val = fx.Float32(live[i].select(val, neg))
            vals.append(val)
        taken = [fx.Int32(0) for _ in range(ROUTE_SLOTS)]
        total = fx.Float32(0.0)
        my_id, my_w = fx.Int32(SHARED_ID), fx.Float32(1.0)
        big = fx.Int32(1 << 20)
        for k in range_constexpr(TOPK_ROUTED):
            # the lane's best untaken (the lower expert on a tie: strict >)
            v, idx = neg, big
            for i in range_constexpr(ROUTE_SLOTS):
                cand = fx.Float32((taken[i] == 0).select(vals[i], neg))
                better = cand > v
                v = fx.Float32(better.select(cand, v))
                idx = fx.Int32(better.select(fx.Int32(es[i]), idx))
            best = butterfly(v, (32, 16, 8, 4, 2, 1), fx.max)
            cidx = fx.Int32((v == best).select(idx, big))
            win = butterfly(cidx, (32, 16, 8, 4, 2, 1), fx.min)
            w_mine = fx.Float32(0.0)
            for i in range_constexpr(ROUTE_SLOTS):
                mine = win == es[i]
                w_mine = fx.Float32(mine.select(orig[i], w_mine))
                taken[i] = fx.Int32(mine.select(fx.Int32(1), taken[i]))
            w = butterfly(w_mine, (32, 16, 8, 4, 2, 1), fx.max)
            total = total + w
            my_id = fx.Int32((lane == k).select(win, my_id))
            my_w = fx.Float32((lane == k).select(w, my_w))
        # aiter: w *= scale / total (the total summed in pick order), 0 if total <= 0
        scale = fx.Float32(SCALE) / total
        routed = lane < TOPK_ROUTED
        my_w = fx.Float32(
            routed.select(
                (total > fx.Float32(0.0)).select(my_w * scale, fx.Float32(0.0)), my_w
            )
        )
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w)
        if const_expr(c["debug"]):
            dbg = a["dbg"]
            for i in range_constexpr(ROUTE_SLOTS):
                if es[i] < ROUTED:
                    bo.buffer_store(logits[i], rsrc(dbg), t * ROUTED + es[i])
            if lane < topk:
                base = c["S"] * ROUTED
                bo.buffer_store(my_id.bitcast(fx.Float32), rsrc(dbg), base + t * topk + lane)
                base2 = base + c["S"] * topk
                bo.buffer_store(my_w, rsrc(dbg), base2 + t * topk + lane)
    gpu.barrier()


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
    if const_expr(c.get("route_here", False)):
        route_local(c, tab)
    else:
        idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
        copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
        got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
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
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    assert slices == 2 and blocks % 2 == 0
    rs_ = knob("UGR", 8)  # steps a round (8: a whole 8-step scale block)
    return [
        (fx.Int32(16 * r + rs_ * h) + ks * 8, fx.Int32(16 * r + rs_ * h) + ks * 8, rs_, rs_)
        for r in range(blocks // 2) for h in range(8 // rs_)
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
def gemv_fp4_gu(c, e, g, ks, col, pre=None, kpart=None, hook=None):
    """Gate tile g and up tile g + I / 16 (16 rows each; each in its own
    32-row scale block, both at half g % 2) of expert e's (16, 16)-shuffled
    MXFP4 w13 [2I, 4096] times 16 MXFP4 rows in LDS, over this wave's K slice
    `ks` -> both tiles' partial C (rows 4 (lane / 16) .., column lane % 16,
    whose LDS row is `col`). Each B operand read from LDS feeds both tiles.
    `kpart` (n, step offset): the first n rounds, shifted by the (traced) K
    step offset (a K part, `UGK`). `hook`: called once the first rounds'
    loads are issued (`DW` 2: the down weights behind them), its result in
    c["hooked"]."""
    lane, wave, d = c["lane"], c["wave"], c["d"]
    sl = c["wsl"] + wave * wsl_words(d)
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(HIDDEN, ks, slices)
    if const_expr(kpart is not None):
        n_, ofs = kpart
        rounds = [(a_ + ofs, b_ + ofs, n1, n2) for a_, b_, n1, n2 in rounds[:n_]]
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    ahead = knob("UGA", slices // 2)
    if const_expr(pre is None):
        pre = [gu_loads(c, e, g, *rounds[q]) for q in range(min(ahead, len(rounds)))]
    if const_expr(hook is not None):
        c["hooked"] = hook()
    ops = list(pre)
    half = umod(g, 2)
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
        accs = fp4_gu_mfma(c, st0, n, avs, sas, accs, col)
        if const_expr(r + ahead < len(rounds)):
            ops.append(gu_loads(c, e, g, *rounds[r + ahead]))
    return accs


def fp4_gu_mfma(c, st0, n, avs, sas, accs, col):
    """`accs` (gate, up) chained through `n` K steps from st0 against MXFP4
    rows in LDS (column lane % 16: row `col`): a lane's B operand of a step is
    the 16 bytes of K block lane / 16 (32 FP4), loaded once for both tiles."""
    lane = c["lane"]
    xl, xsl = c["xl"], c["xsl"]
    j = udiv(lane, 16)
    accs = list(accs)
    for i in range_constexpr(n):
        bv = fx.Vector(
            fx.ptr_load(
                xl + (col * X_ROW + (st0 + i) * 16 + j * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        sb = fx.ptr_load(xsl + (col * S_ROW + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            if const_expr(knob("NOMFMA", 0)):
                # debug only: no MFMAs (wrong output)
                accs[t] = accs[t] + fx.Vector(avs[t][i]).bitcast(fx.Float32)
            else:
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


@traced
def ug_early_task(c, task):
    """1 row, a task a CTA (`EARLY`): the task's expert straight from the route
    words (U at 1 row is the token's 9 distinct ids, ascending: slot u is the id
    with u smaller ones), its first weight rounds issued, then the x row and
    the route table as `run_moe` loads them, then the task with those loads."""
    lane, rs, tab = c["lane"], c["rs"], c["tab"]
    topk = rs.topk
    u = udiv(task, rs.ug_parts)
    copy_at = c["bid"] % ROUTE_COPIES * (2 * topk)
    my = c["poll"]([(c["route"], copy_at + fx.min(lane, topk - 1), 1)])[0][0]
    rank = fx.Int32(0)
    for j in range_constexpr(topk):
        rank = rank + fx.Int32((lane_gather(my, j) < my).select(fx.Int32(1), fx.Int32(0)))
    cand = fx.Int32(((lane < topk) & (rank == u)).select(my, fx.Int32(1 << 30)))
    e = butterfly(cand, (32, 16, 8, 4, 2, 1), fx.min)
    pre = ug_first_loads(c, e, umod(task, rs.ug_parts) * rs.ug_groups)
    load_x4_rows(c, lambda j: j, 1)
    load_route(c, tab)
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    pick = rs.pick_at(tab, first + fx.min(umod(lane, 16), count - 1))
    ug_pass(c, e, umod(task, rs.ug_parts) * rs.ug_groups, first, count, udiv(pick, topk), pre)
    publish(c["put"], c["ugf"], task, 1, c["tid"] == 0)
    gpu.barrier()


@traced
def stage_ug(c, task):
    """One token tile: slot task // ug_parts of U, the `ug_groups` FP4 groups
    of intermediate columns from 32 ug_groups (task % ug_parts); then the
    stage-1 epilogue -> MID; then the task's flag."""
    s, tid, lane, tab = c["S"], c["tid"], c["lane"], c["tab"]
    rs = c["rs"]
    ug_parts = rs.ug_parts
    u = udiv(task, ug_parts)
    if u < c["rs"].n_union(tab, s):
        e = c["rs"].union_expert(tab, s, u)
        first = c["rs"].slot_first(tab, u)
        count = c["rs"].slot_first(tab, u + 1) - first
        pick = c["rs"].pick_at(tab, first + fx.min(umod(lane, 16), count - 1))
        ug_pass(
            c, e, umod(task, ug_parts) * rs.ug_groups, first, count, udiv(pick, rs.topk)
        )
        c["mark"](TLS["ugep"])
        if const_expr(not midtag(c)):
            publish(c["put"], c["ugf"], task, 1, tid == 0)
    gpu.barrier()


@traced
def ug_dw_task(c, task, dtask):
    """`DW` 2, 1 row (U the token's 9 ids, every task live): ug task `task`
    with down task `dtask`'s weights issued behind its first weight rounds;
    returns them."""
    lane, tab, rs = c["lane"], c["tab"], c["rs"]
    u = udiv(task, rs.ug_parts)
    e = rs.union_expert(tab, c["S"], u)
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    pick = rs.pick_at(tab, first + fx.min(umod(lane, 16), count - 1))
    ug_pass(
        c, e, umod(task, rs.ug_parts) * rs.ug_groups, first, count, udiv(pick, rs.topk),
        hook=lambda: down_prefetch(c, dtask),
    )
    c["mark"](TLS["ugep"])
    if const_expr(midtag(c)):
        gpu.barrier()
    else:
        publish(c["put"], c["ugf"], task, 1, c["tid"] == 0)
    return c.pop("hooked")


@traced
def stage_ug_k(c, task):
    """`UGK` = KP K parts (one token tile, `ug_groups` 1): task (slot u, group
    gp, K part kp) runs the part's GEMV and writes its (gate, up) partial of
    the group's 32 columns to UGP (device scope), then counts the group in UGC;
    the CTA that completes the group sums the KP partials in part order, runs
    the epilogue -> MID and sets the group's flag (task u x parts + gp of
    `stage_ug`). All 256 CTAs stream w13 at 1-2 rows, not slots x parts."""
    s, tab = c["S"], c["tab"]
    rs = c["rs"]
    kpn = knob("UGK", 1)
    u = udiv(task, rs.ug_parts * kpn)
    if u < rs.n_union(tab, s):
        ug_k_task(c, u, udiv(umod(task, rs.ug_parts * kpn), kpn), umod(task, kpn))
    gpu.barrier()


@traced
def ug_k_task(c, u, gp, kp):
    """`stage_ug_k`'s task of a live slot u."""
    s, tid, lane, tab = c["S"], c["tid"], c["lane"], c["tab"]
    rs = c["rs"]
    kpn = knob("UGK", 1)
    nb = ug_blocks()
    e = rs.union_expert(tab, s, u)
    first = rs.slot_first(tab, u)
    count = rs.slot_first(tab, u + 1) - first
    pick = rs.pick_at(tab, first + fx.min(umod(lane, 16), count - 1))
    _, g, ks = ug_wave_pair(c, gp)
    accs = gemv_fp4_gu(c, e, g, ks, udiv(pick, rs.topk), kpart=(nb // kpn, kp * (8 * nb // kpn)))
    bb = umod(c["wave"], 2)
    for t0 in range_constexpr(2):
        fx.ptr_store(accs[t0], c["red"] + (ug_red_slot(rs, 0, bb, ks, t0) * 64 + lane) * 4)
    gpu.barrier()
    width = rs.tile_picks * UG_PART
    grp = u * rs.ug_parts + gp
    ug_k_partial(c, grp, kp, width)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        ug_k_count(c, grp)
    gpu.barrier()
    if fx.ptr_load(tab + rs.queue0) == kpn - 1:
        ug_k_last(c, grp, gp, width, first, count)


@traced
def ug_k_partial(c, grp, kp, width):
    """This part's (gate, up) sums of the group's columns (thread = pick x 32 + column) to UGP."""
    tid = c["tid"]
    kpn = knob("UGK", 1)
    if tid < width:
        gs = ug_red_sums(c, 0, udiv(tid, UG_PART), umod(tid, UG_PART))
        for t1 in range_constexpr(2):
            st_dev(gs[t1], c["ugp"], ((grp * kpn + kp) * 2 + t1) * width + tid)


def ug_k_count(c, grp):
    """Thread 0: the group's counter += 1 (device scope); the old value to the table's queue word."""
    at = c["ugc"].value + fx.Int64(grp * 4)
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
    old = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
    fx.ptr_store(fx.Int32(old), c["tab"] + c["rs"].queue0)


@traced
def ug_k_last(c, grp, gp, width, first, count):
    """The group's last part: the KP partials summed in part order, the
    epilogue, the counter reset, the flag."""
    tid = c["tid"]
    kpn = knob("UGK", 1)
    if tid < width:
        ug_k_finish(c, grp, gp, width, first, count)
    if tid == 0:
        st_dev(fx.Int32(0), c["ugc"], grp)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], grp, 1)


def ug_k_finish(c, grp, gp, width, first, count):
    tid = c["tid"]
    kpn = knob("UGK", 1)
    tot = []
    for t2 in range_constexpr(2):
        acc = fx.Float32(0.0)
        for q in range_constexpr(kpn):
            acc = acc + fx.Float32(
                bo.buffer_load(
                    rsrc(c["ugp"].value),
                    ((grp * kpn + q) * 2 + t2) * width + tid,
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
        tot.append(acc)
    ug_finish(c, gp, udiv(tid, UG_PART), umod(tid, UG_PART), tot[0], tot[1], first, count)


def ug_blocks():
    """The 8-step scale blocks of K (HIDDEN): `ug_rounds`' rounds at 4 slices."""
    return HIDDEN // 128 // 8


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


def ug_tile_task(c, task):
    """Past one token tile, ug task `task`: its slot's expert, its first
    group, and its pick tile's first pick and the picks from it."""
    tab, rs, s = c["tab"], c["rs"], c["S"]
    ug_parts = rs.ug_parts
    tile = task // ug_parts
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    return rs.union_expert(tab, s, u), task % ug_parts * rs.ug_groups, first, count


@traced
def stage_ug_tile(c, task, total):
    """Past one token tile: ug task `task` of `total` (a pick tile of its
    slot), then the next task from the queue (`take_ug_task`)."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x4r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(lane % 16, count - 1))
    nxt = (total > BLOCKS).select(take_ug_task(c) + BLOCKS, total)
    # the epilogue's MID stores done before the flag
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)
    return nxt


def ug_first_loads(c, e, part0):
    """An ug task's first rounds of weight loads (`gemv_fp4_gu`'s `pre`)."""
    p, g, ks = ug_wave_pair(c, part0)
    rounds = ug_rounds(HIDDEN, ks, c["rs"].ug_k_slices)
    ahead = knob("UGA", c["rs"].ug_k_slices // 2)
    return [gu_loads(c, e, g, *rounds[q]) for q in range(min(ahead, len(rounds)))]


def _ug_pack(pre):
    out = []
    for svs, avs in pre:
        out += list(svs) + [v for a in avs for v in a]
    return out


def _ug_unpack(c, pk):
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(HIDDEN, fx.Int32(0), slices)
    ahead = min(knob("UGA", slices // 2), len(rounds))
    out, o = [], 0
    for q in range(ahead):
        n = rounds[q][2]
        svs = pk[o:o + 2]
        o += 2
        avs = [pk[o:o + n], pk[o + n:o + 2 * n]]
        o += 2 * n
        out.append((svs, avs))
    return out


@traced
def ug_pipe_loop(c, task, total):
    """Past one token tile (`UGP`): the CTA's ug tasks with the memory pipe kept
    busy. A task's weights are issued under the previous task's epilogue: its x
    rows gathered first, then its weight rounds, then the previous epilogue's
    MID stores. A task's flag goes out one task late, past the next gather's
    loads (vmcnt drains in order: those loads waited on, the earlier stores are
    done), so no `vmcnt(0)` drains the prefetched weights."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    rs = c["rs"]
    e0, p0, f0, n0 = ug_tile_task(c, fx.min(task, total - 1))
    gather_x4r(c, f0, n0)
    upk = _ug_pack(ug_first_loads(c, e0, p0))
    prev = fx.Int32(-1)
    while task < total:
        e, part0, first, count = ug_tile_task(c, task)
        p, g, ks = ug_wave_pair(c, part0)
        accs = gemv_fp4_gu(c, e, g, ks, fx.min(lane % 16, count - 1), _ug_unpack(c, upk))
        nxt = (total > BLOCKS).select(take_ug_task(c) + BLOCKS, total)
        bb = umod(wave, 2)
        for t in range_constexpr(2):
            slot = ug_red_slot(rs, p, bb, ks, t)
            fx.ptr_store(accs[t], red + (slot * 64 + lane) * 4)
        e2, part2, f2, n2 = ug_tile_task(c, fx.min(nxt, total - 1))
        gather_x4r(c, f2, n2)
        if (prev >= 0) & (tid == 0):
            c["put"](c["ugf"], prev, 1)
        upk = _ug_pack(ug_first_loads(c, e2, part2))
        cols = rs.tile_picks
        for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
            ug_epilogue(c, part0, pas + tid, first, count)
        prev = task
        task = nxt
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (prev >= 0) & (tid == 0):
        c["put"](c["ugf"], prev, 1)


@traced
def ug_pass(c, e, part0, first, count, col, pre=None, hook=None):
    """An ug task's GEMV and epilogue for the slot's picks first .. first +
    min(count, TILE) (column lane % 16's x in LDS row `col`); `pre`: its first
    rounds' weight loads already issued (`ug_first_loads`)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    rs = c["rs"]
    p, g, ks = ug_wave_pair(c, part0)
    accs = gemv_fp4_gu(c, e, g, ks, col, pre, hook=hook)
    c["mark"](TLS["ugmma"])
    bb = umod(wave, 2)
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, bb, ks, t)
        fx.ptr_store(accs[t], red + (slot * 64 + lane) * 4)
    gpu.barrier()
    # thread (p, j, i): group p, the slot's pick j, intermediate column
    # 32 part + i, a pass of THREADS at a time; a group's 32 threads stay
    # lane-aligned
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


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
    rs = c["rs"]
    cols = rs.tile_picks
    if idx < rs.ug_groups * cols * UG_PART:
        p = udiv(idx, cols * UG_PART)
        t = udiv(umod(idx, cols * UG_PART), UG_PART)
        i = umod(idx, UG_PART)
        g, up = ug_red_sums(c, p, t, i)
        ug_finish(c, part0 + p, t, i, g, up, first, count)


def ug_red_sums(c, p, t, i):
    """(gate, up) of group p's column i, pick t from the K slices' partials in
    RED, summed as a balanced tree in slice order."""
    red, rs = c["red"], c["rs"]
    tile = udiv(i, 16)
    r = umod(i, 16)
    at = (16 * udiv(r, 4) + t) * 4 + umod(r, 4)
    return [
        pairwise_sum(
            [
                fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, tt) * 64 * 4 + at)
                for ks in range(rs.ug_k_slices)
            ]
        )
        for tt in range(2)
    ]


@traced
def ug_finish(c, part, t, i, g, up, first, count):
    """Column i of group `part`, pick t: the clamped SiLU x up, its MXFP4 code
    and nibble into MID (a thread a (pick, column), 32 lanes a group)."""
    lane, d = c["lane"], c["d"]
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
    if const_expr(midtag(c)):
        # tagged pairs: down polls the words themselves (no store drain, flag and second load)
        if (umod(i, 8) == 0) & (t < count):
            c["put"](c["midp"], row * d.mid_words + part * 4 + udiv(i, 8), word)
        if (i == 0) & (t < count):
            c["put"](c["midsp"], mid_code_index(d, row, part), code)
    else:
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


def midtag(c) -> bool:
    """`MIDTAG`: MID as tagged pairs at one token tile (`midp` / `midsp`)."""
    return bool(knob("MIDTAG", 0)) and not c["rs"].multi


def mid_operands_tagged(c, first, count):
    """`mid_operands` from the tagged MID: the words polled (each round trip
    ends when the producer's words land)."""
    lane, d = c["lane"], c["d"]
    j = udiv(lane, 16)
    row = first + fx.min(umod(lane, 16), count - 1)
    steps = d.inter // 128
    w0 = row * d.mid_words + j * 4
    base = mid_code_index(d, row, j)
    specs = []
    for st in range(steps):
        specs += [(c["midp"], w0 + st * 16, 2), (c["midp"], w0 + st * 16 + 2, 2)]
    specs += [(c["midsp"], base + w, 1) for w in range(steps)]
    got = c["poll"](specs)
    bvs = [fx.Vector.from_elements([fx.Int32(got[2 * st][0]), fx.Int32(got[2 * st][1]),
                                    fx.Int32(got[2 * st + 1][0]), fx.Int32(got[2 * st + 1][1])], fx.Int32)
           for st in range(steps)]  # fmt: skip
    sbs = [fx.Int32(got[2 * steps + w][0]) for w in range(steps)]
    return bvs, sbs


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


def _down_pack(w):
    """(svs, avs) of a round's slots -> one flat list (loop-carried)."""
    svs, avs = w
    return [v for a in avs for v in a] + [v for sv in svs for v in sv]


def _down_unpack(pk, slots, d):
    steps = d.inter // 128
    nsv = (d.down_scale_cols * 8 + 255) // 256
    avs = [pk[i * steps:(i + 1) * steps] for i in range(slots)]
    o = slots * steps
    svs = [pk[o + i * nsv:o + (i + 1) * nsv] for i in range(slots)]
    return svs, avs


def down_weights(c, task, us, nu):
    """A round's weights: each slot's scale block and weight operands (a slot
    past U: the last's). Loads only."""
    s, tab, a, d = c["S"], c["tab"], c["args"], c["d"]
    es = [c["rs"].union_expert(tab, s, fx.min(u, nu - 1)) for u in us]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + task * ROWS, d.down_scale_cols)
        for e in es
    ]
    avs = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128)
        for e in es
    ]
    return svs, avs


@traced
def down_mfma(c, task, sl, mid, first, count, av, live):
    """Down task `task` on a slot of U: the routed MFMA of its picks first ..
    first + min(count, 16) (their B operands `mid`; the scale block in `sl`),
    each pick's contribution -> LDS `contrib`."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    sas = lds_scales(
        sl, umod(task, 2) * 16 + umod(lane, 16), lane, 0, d.inter // 128, d.down_scale_cols
    )
    jj = umod(lane, 16)
    col = fx.min(jj, count - 1)
    bvs, sbs = mid
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        if const_expr(knob("NOMFMA", 0)):
            accs[h] = accs[h] + fx.Vector(av[i]).bitcast(fx.Float32)
        else:
            accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP4)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * udiv(lane, 16) + q
        if live & (jj < count):
            fx.ptr_store(acc[q].bitcast(fx.Int32), c["contrib"] + (pick * 16 + r))


def down_slots(d) -> int:
    """A down round's slots a wave: their weights and MID operands in registers
    at once (TP1's 16 K steps a slot: one, past that it spills)."""
    return DOWN_R_MAX if d.inter // 128 <= 8 else 1


def down_round_us(c, rnd) -> list:
    """Down round `rnd`'s slots of U for this wave (round robin)."""
    slots = down_slots(c["d"])
    return [c["wave"] + WAVES * (slots * rnd + i) for i in range(slots)]


def down_prefetch(c, task):
    """1 row (`DW`): every down round's weights of task `task` (U is the
    token's 9 distinct ids: its rounds are static), issued before the CTA's
    ug task."""
    rs, d = c["rs"], c["d"]
    nu = rs.n_union(c["tab"], c["S"])
    rounds = -(-rs.max_u // (WAVES * down_slots(d)))
    return [down_weights(c, task, down_round_us(c, r), nu) for r in range(rounds)]


@traced
def down_round(c, task, us, nu, sl, sw, w, nxt=None):
    """Down round of slots `us`: their ug flags polled, MID operands loaded,
    then (slots `nxt`'s weights issued, returned packed) the MFMAs with
    weights `w` (issued)."""
    s, tab = c["S"], c["tab"]
    ucs = [fx.min(u, nu - 1) for u in us]
    firsts = [c["rs"].slot_first(tab, u) for u in ucs]
    counts = [c["rs"].slot_first(tab, u + 1) - f for u, f in zip(ucs, firsts)]
    if const_expr(midtag(c)):
        mids = [mid_operands_tagged(c, f, k) for f, k in zip(firsts, counts)]
    else:
        c["poll"]([(c["ugf"], f, 1) for f in down_ug_flags(c, ucs)])
        mids = [mid_operands(c, f, k) for f, k in zip(firsts, counts)]
    c["mark"](TLS["dmid"])
    pk = _down_pack(down_weights(c, task, nxt, nu)) if nxt is not None else None
    svs, avs = w
    for q in range_constexpr(len(svs)):
        scale_block_store(c, svs[q], sl + q * sw)
    for i in range_constexpr(len(us)):
        down_mfma(c, task, sl + i * sw, mids[i], firsts[i], counts[i], avs[i], us[i] < nu)
        if const_expr(s > TILE):
            for j0 in range_constexpr(TILE, s, TILE):
                if j0 < counts[i]:
                    more = mid_operands(c, firsts[i] + j0, counts[i] - j0)
                    down_mfma(
                        c,
                        task,
                        sl + i * sw,
                        more,
                        firsts[i] + j0,
                        counts[i] - j0,
                        avs[i],
                        us[i] < nu,
                    )
    c["mark"](TLS["dmma"])
    return pk


@traced
def stage_down(c, task, pre=None):
    """Rows 16 task .. of the hidden output: the experts of U (a wave a slot,
    round robin), each pick's contribution, then the combine -> pushed to every
    rank. `pre`: every round's weights already issued (`down_prefetch`)."""
    s, wave, tab, d = c["S"], c["wave"], c["tab"], c["d"]
    rs = c["rs"]
    nu = rs.n_union(tab, s)
    sl = c["wsl"] + wave * wsl_words(d)
    sw = down_scale_words(d)
    slots = down_slots(d)
    per_round = WAVES * slots
    if const_expr(pre is not None):
        for rnd in range_constexpr(len(pre)):
            down_round(c, task, down_round_us(c, rnd), nu, sl, sw, pre[rnd])
    else:
        # DPF: the next round's weights issued past this round's flag poll and MID loads (vmcnt is in order: a
        # load waited on behind them would wait for them too), under this round's MFMAs
        dpf = knob("DPF", 0)
        pk = _down_pack(down_weights(c, task, down_round_us(c, 0), nu)) if dpf else []
        for rnd in range(0, (nu + per_round - 1) // per_round, 1):
            us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
            if const_expr(dpf):
                nxt = [wave + WAVES * (slots * (rnd + 1) + i) for i in range(slots)]
                pk = down_round(c, task, us, nu, sl, sw, _down_unpack(pk, slots, d), nxt)
            else:
                down_round(c, task, us, nu, sl, sw, down_weights(c, task, us, nu))
    gpu.barrier()
    for t0, nn in token_tiles(s):
        down_combine(c, task, t0, nn)
    c["mark"](TLS["dcomb"])
    xp.task_done(c, "ffn", task)


@traced
def down_combine(c, task, t0, n):
    """Down task `task` for tokens t0 .. t0 + n: the contributions summed in
    bf16 in each token's top-k order (the shared pick last, weight 1), the sum
    pushed to every rank."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    rs = c["rs"]
    topk = rs.topk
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
    contrib = rs.picks * 16
    offsets = {"wsl": 0, "x4rl": wsl, "x4rsl": wsl + x4, "contrib": wsl}
    words = max(wsl + x4 + groups, wsl + contrib)
    if rs.seam or rs.aseam:
        words = max(words, sm.lds_words(s))
    return offsets, words


def moe_smem(s, rs):
    _, words = stage_lds(s, rs)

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
        "lc": logit_copies(key),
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
    offsets, _ = stage_lds(key.tokens, rs)
    for name, off in offsets.items():
        c[name] = lds.stage.ptr + off
    c["stage_base"] = lds.stage.ptr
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
        c["tlx"] = TLS
        for task in range(first_task(bid, 0), sm.SLICES, BLOCKS):
            sm.stage_push(c, task)
        mark(TLS["spush"])
        for task in range(first_task(bid, 0), sm.SLICES, BLOCKS):
            sm.stage_slice(c, task)
        mark(TLS["sslice"])
        for t in range(first_task(bid, sm.GATE0), s, BLOCKS):
            sm.stage_gate(c, t)
            publish(c["put"], c["x4rdy"], t, 1, tid == 0)
            sm.stage_comb(c, t)
            if const_expr(key.aseam):
                publish(c["put"], c["cbrdy"], t, 1, tid == 0)
        mark(TLS["sgate"])
    else:
        for t in range(first_task(bid, XQ0), s, BLOCKS):
            stage_xq(c, t)
            publish(c["put"], c["x4rdy"], t, 1, tid == 0)
    mark(1)
    for task in range(first_task(bid, rs.router0), rs.router_tasks, BLOCKS):
        stage_router(c, task)
    mark(2)
    c["route_here"] = rl_on(key)
    for t in range(first_task(bid, rs.route0), 0 if c["route_here"] else s, BLOCKS):
        if const_expr(knob("RQ", 1)):
            stage_route_q(c, t)
        else:
            stage_route(c, t)
    mark(3)
    c["xl"], c["xsl"] = c["x4rl"], c["x4rsl"]
    ug_tasks = rs.max_u * rs.ug_parts
    if const_expr(rs.multi):
        # past one token tile a task gathers its pick tile's rows itself; the
        # first round placed, the rest from the queue
        load_route(c, tab)
        n_tiles = rs.tile_first(tab, rs.n_union(tab, s))
        ug_total = mplan.ug_tasks(n_tiles, rs.ug_parts)
        task = first_task(bid, rs.item0)
        if const_expr(knob("UGP", 0)):
            ug_pipe_loop(c, task, ug_total)
        else:
            while task < ug_total:
                task = stage_ug_tile(c, task, ug_total)
    elif const_expr(knob("UGK", 1) > 1):
        # one token tile, K parts (`stage_ug_k`): every CTA takes tasks
        assert rs.ug_groups == 1 and ug_blocks() % knob("UGK", 1) == 0
        ug_tasks = ug_tasks * knob("UGK", 1)
        loaded = fx.Int32(0)
        for task in range(first_task(bid, rs.item0), ug_tasks, BLOCKS):
            if loaded == 0:
                load_x4_rows(c, lambda j: j, s)
                load_route(c, tab)
            loaded = fx.Int32(1)
            stage_ug_k(c, task)
    elif const_expr(s == 1 and knob("DW", 0) and ug_tasks <= BLOCKS):
        # 1 row, at most a task a CTA: every CTA's down weights issued past
        # the table, before its ug task
        task = first_task(bid, rs.item0)
        if task < ug_tasks:
            load_x4_rows(c, lambda j: j, s)
        mark(TLS["ugx"])
        load_route(c, tab)
        mark(TLS["ugtab"])
        if const_expr(knob("DW", 0) == 2):
            # the down weights issued behind the ug task's own (`ug_dw_task`)
            if task < ug_tasks:
                dpre = ug_dw_task(c, task, first_task(bid, 0))
                mark(4)
                stage_down(c, first_task(bid, 0), dpre)
            else:
                mark(4)
                stage_down(c, first_task(bid, 0))
        else:
            dpre = down_prefetch(c, first_task(bid, 0))
            if task < ug_tasks:
                stage_ug(c, task)
    elif const_expr(s == 1 and knob("EARLY", 0) and ug_tasks <= BLOCKS):
        # 1 row, at most a task a CTA: its weights issued before the x row and the route table load
        task = first_task(bid, rs.item0)
        if task < ug_tasks:
            ug_early_task(c, task)
    else:
        # one token tile: every task placed (its x in LDS once a CTA)
        loaded = fx.Int32(0)
        for task in range(first_task(bid, rs.item0), ug_tasks, BLOCKS):
            if loaded == 0:
                load_x4_rows(c, lambda j: j, s)
                mark(TLS["ugx"])
                load_route(c, tab)
                mark(TLS["ugtab"])
            loaded = fx.Int32(1)
            stage_ug(c, task)
    dw = s == 1 and knob("DW", 0) and ug_tasks <= BLOCKS
    if const_expr(not rs.multi and ug_tasks <= BLOCKS and not dw):
        # the CTAs without an ug task (the others loaded the table for it)
        if first_task(bid, rs.item0) >= ug_tasks:
            load_route(c, tab)
    if const_expr(not (dw and knob("DW", 0) == 2)):
        mark(4)
        stage_down(c, first_task(bid, 0), dpre if dw else None)
    mark(5)
    if const_expr(key.aseam):
        from .moe import run_tail

        run_tail(c, key, bid, TLS)
    else:
        for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
            stage_reduce(c, task)
        mark(6)


def moe_args(*values) -> dict:
    """The launch's arguments by name, in `ARGS` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
