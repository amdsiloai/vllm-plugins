# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The execution model, the tagged mailbox, the epoch and the wave primitives
# are vLLM's DeepSeek-V4.1 mono decode framework (models/deepseek_v41/amd/mono/
# common, imported; the epoch begin / end adapted from its layer.py / attention/
# back.py), itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at
# 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.
"""GLM-5.3-Flash's KDA decode layer as one persistent launch a rank (gfx950,
FlyDSL): from the normed bf16 rows x [M, 4096] to this rank's unreduced o_proj
partial [M, 4096], the conv and recurrent states updated in place.

`key.ctas` CTAs (one a CU) x `THREADS`. CTA b serves head h = b // G and the
C = 128 / G channels j C .. of each of its q / k / v and its v rows j C ..
(G = ctas / H CTAs a head: 8 at TP2, 4 at TP1; TP4's 16 heads take 128 CTAs,
G = 8, each with two o_proj tiles). Stages, each CTA in order:

    extra   (H / 16 + 16 tiles x 16 K parts of 256, on CTAs 0 .. W - 1): the
            in_proj rows past q | k | v (beta, f_a, g_a), bf16 16x16x32 MFMA,
            a wave a K step, the waves summed in order -> partial pairs XP
    qkv     its 3 C in_proj rows x K 4096 (wave w: K steps 16 w ..), the
            weights `depth` K steps ahead (nontemporal); summed over the waves
            in order -> bf16 (the stock GEMM's output rounding)
    reduce  (CTAs W ..: one extra tile each, inside the qkv loop) the 16 parts
            in order -> bf16 -> FA / GA / BETA
    conv    per channel and row: vLLM's causal_conv1d_update (width 4, fp32
            weights, bf16 state, SiLU, bf16 out), the state shifted in place
    g1      f_b_proj rows h 128 + j C .. (K 128) on f_a -> bf16
            q / k / g1 chunk -> the head's group mailbox GQ
    recur   the head's q / k / g1 from GQ; per row (sequence): l2norm q / k,
            the bounded gate lb sigmoid(exp(A_log) (g1 + dt_bias)), sigmoid
            beta, the delta rule on the CTA's C state rows, in place (bf16)
            -> o (bf16); its sums of squares -> SS
    g2      g_b_proj rows h 128 + j C .. on g_a -> bf16
    norm    the group's SS -> rstd; y = o rstd w sigmoid(g2) -> bf16 -> Y
            (plain, device scope), then the CTA's flag YF
    o_proj  rows 16 b .. of o_proj [4096, P] (weights prefetched during qkv),
            wave w's K range waits for its 32 producer CTAs' flags -> bf16 out

Hand-offs are tagged pairs (vLLM mono `Mailbox`) with tag = epoch + 1; CTA 0
moves the epoch on once every CTA has marked the launch (no clearing, no host
hook, every argument a fixed pointer: graph-safe)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fresh,
    memrealtime,
    mfma_bf16,
    rsrc,
    traced,
    uniform,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, WAVES
from vllm.models.deepseek_v41.amd.mono.attention.device import gload
from vllm.models.deepseek_v41.amd.mono.common.sync import POLL_MAX, _spin, publish

from .shape import CONV, HEAD, HIDDEN, ROWS, XPARTS, XSTEPS, KdaBuild

EPOCH_MARKS = 4  # word offset of the per-CTA marks in the epoch buffer
EPOCH_WORDS = EPOCH_MARKS + BLOCKS
TL_STAGES = ("start", "extra", "qkv", "conv", "g1", "gq", "recur", "norm", "yf", "oproj",
             "qkvall", "fin", "yack", "qkvw3", "qkvw7")  # qkvall: every wave's qkv done; fin: f_a / g_a / beta in; yack: y stored
TL_COLS = len(TL_STAGES)
L2_EPS = 1e-6  # fused_recurrent's l2norm eps
D2 = HIDDEN // 2  # dwords of an x / in_proj row

# kernel arguments, in order (all Int64 but the strides / rank-free ints)
ARGS = (
    "x", "w_in", "w_fb", "w_gb", "w_o", "conv_w", "a_log", "dt_bias", "norm_w",
    "conv_state", "rec_state", "slots", "out", "scratch", "epoch", "dbg", "tl",
)
IARGS = ("conv_slot", "conv_row", "rec_slot")


# buffer size of every resource with masked loads: aiter's `buffer_load` masks a
# lane by moving its offset to 0x7FFFFFFF, out of range only below this
NR = 0x7FFFFF00


def rsrc_m(addr):
    return rsrc(addr, NR)


# XCD-local hand-offs: SC0 (an L1 miss, the XCD's L2 the meeting point); the
# loads' volatile bit (LLVM's buffer intrinsic aux bit 31) keeps speculative
# loads where they are issued (else LLVM sinks them into the branch using them)
CM_XCD = 1
VOLATILE = -(1 << 31)
XCDS = 8


def head_of(key, bid):
    """CTA bid's head: with `xlocal` the G CTAs of a head share bid % 8."""
    if not key.xlocal:
        return bid // key.group
    i = bid // XCDS
    return (bid % XCDS) * (key.heads // XCDS) + i // key.group


def member_of(key, bid):
    if not key.xlocal:
        return bid % key.group
    return (bid // XCDS) % key.group


def cta_of(key, h, j):
    """The CTA serving head h, member j (the inverse of head_of / member_of)."""
    if not key.xlocal:
        return h * key.group + j
    hpx = key.heads // XCDS
    return h // hpx + XCDS * ((h % hpx) * key.group + j)


def _mask(mask):
    """A load mask: None for no mask (a Python True)."""
    if isinstance(mask, bool):
        assert mask, "a statically dead load"
        return None
    return mask


def ld4(r, idx, cm=0, mask=None):
    """Four dwords at dword `idx` of buffer `r`."""
    return fx.Vector(
        bo.buffer_load(r, idx, vec_width=4, dtype=T.i32, cache_modifier=cm, mask=_mask(mask))
    )


def ld4f(r, idx, cm=0):
    return fx.Vector(bo.buffer_load(r, idx, vec_width=4, dtype=T.f32, cache_modifier=cm))


def ld1f(r, idx):
    return fx.Float32(bo.buffer_load(r, idx, vec_width=1, dtype=T.f32))


def ld1bf(r, idx, mask=None):
    return fx.Float32(
        fx.BFloat16(bo.buffer_load(r, idx, vec_width=1, dtype=T.bf16, mask=_mask(mask)))
    )


def bf16x(v):
    """Vector[4 x i32] -> the MFMA's 8 bf16."""
    return v.bitcast(fx.BFloat16)


def sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-x))


def zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


# ---------------------------------------------------------------- LDS layout
LDS_WORDS = 160 * 1024 // 4  # gfx950: 160 KB a CU (one CTA a CU)
# LDS row pitch of a recurrent state row (words): 64 + 4, so the recurrence's b128
# reads (4 rows x 4 lane quarters a 16-lane group) hit distinct banks
STP = HEAD // 2 + 4


def _layout(key: KdaBuild, stl: bool, defer: bool, cpre: bool = True):
    m, c, tt, nt = key.tokens, key.chunk, key.tt, key.nt
    ntile = 3 * nt
    red = WAVES * tt * 64 * 4
    gq = m * 3 * HEAD // 2
    cs = ntile * m * 3 * 8
    offs, off = {}, 0

    def put(name, n):
        nonlocal off
        offs[name] = off
        off += (n + 3) // 4 * 4

    # the GEMV wave partials (to the conv) and the conv state columns (to the conv,
    # or to the end when deferred); the head's q / k / g1 (bf16 pairs, after the
    # conv) over them
    put("red", red)
    if cpre and not defer:
        put("cs", cs)  # conv state columns [tile][token][3][16 ch] bf16 pairs
    offs["gq"] = 0
    off = max(off, (gq + 3) // 4 * 4)
    if defer:
        put("cs", cs)
    put("redo", len(key.owaves) * tt * 64 * 4)  # o_proj's wave partials (written during phase B)
    put("bflags", WAVES)  # the conv .. norm waves' barrier generations
    put("slots", 64)
    put("cv", 3 * m * c)  # conv outputs [q | k | v][token][C] (bf16-rounded f32)
    put("fa", m * HEAD // 2)  # f_a [token][64 words] bf16 pairs
    put("ga", m * HEAD // 2)
    tch = min(m, key.bthreads // 32)
    pre = tch * 4 * HEAD  # a token chunk's qn | kn | decay [128 each], sigmoid(beta) at 3 x 128
    if pre <= m * HEAD:
        offs["pre"] = offs["fa"]  # f_a / g_a are dead once g1 / g2 are computed
    put("beta", m)
    put("g1", m * c)
    offs["o"] = offs["cv"]  # the recurrence's output over q's conv outputs (dead after the hand-off)
    put("g2", m * c)
    put("rstd", m)
    if "pre" not in offs:
        put("pre", pre)
    # chain data, loaded at the kernel start
    if cpre:
        put("cw", ntile * 16 * 4)  # conv weights [tile][16 ch][4]
    put("fbw", nt * 4 * 64 * 4)  # f_b A operands [sub][K step][lane][4 words]
    put("gbw", nt * 4 * 64 * 4)
    put("nw", c // 2)  # norm weight bf16 pairs
    put("dtb", HEAD)
    put("alog", 4)
    if defer:
        put("xv", ntile * m * 16)  # the in_proj outputs (the conv state's new column), f32
    if key.vqkv_on and key.vxlds:
        put("xs", m * HIDDEN // 2)  # x [token][4096] bf16 pairs (the VALU qkv's operand)
    if stl:
        put("st", m * c * STP)  # recurrent states [token][C rows][128 + pad] bf16 pairs
    return offs, off


def modes(key: KdaBuild):
    """(stl, defer, cpre): the recurrent states in LDS (loaded at the start,
    stored at the end), the conv states' stores deferred to the end, the conv
    inputs prefetched at the start: the first combination that fits."""
    for stl, defer, cpre in ((True, True, True), (False, True, True), (False, False, True),
                             (False, False, False)):  # fmt: skip
        if stl and key.tokens > 16:
            continue
        if _layout(key, stl, defer, cpre)[1] <= LDS_WORDS:
            return stl, defer, cpre
    raise ValueError(f"KDA mono: LDS does not fit at {key}")


def lds_layout(key: KdaBuild):
    """Word offsets into the one f32 LDS array (and its size)."""
    return _layout(key, *modes(key))


# ---------------------------------------------------------------- epoch
def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


@traced
def epoch_begin(bid, tid, epoch, ep):
    """This CTA has read the launch's epoch: its mark word := ep + 1."""
    if tid == 0:
        bo.buffer_store(ep + 1, rsrc(epoch), EPOCH_MARKS + bid, cache_modifier=CM_DEV)


@traced
def epoch_end(bid, tid, epoch, ep, ctas=BLOCKS):
    """CTA 0, once every CTA marked this epoch: the epoch moved on."""
    if bid == 0:
        if tid < ctas:
            r = rsrc(epoch)

            def load_mark():
                return fx.Int32(
                    bo.buffer_load(
                        r, EPOCH_MARKS + tid, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                    )
                )

            _ = _spin(load_mark, lambda v: v != ep + 1)
        gpu.barrier()
        if tid == 0:
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)


# ---------------------------------------------------------------- helpers
# ---------------------------------------------------------------- helpers
def land(a, b):
    """a and b, either a Python bool or a traced one."""
    if isinstance(a, bool):
        return b if a else False
    if isinstance(b, bool):
        return a if b else False
    return a & b


def bitems(c, n):
    """The conv .. norm stages' items u < n: [(base, u, live)] for this thread,
    u = base + tid, `bthreads` threads."""
    bt = c["key"].bthreads
    return [(b, b + c["tid"], land(c["isb"], b + c["tid"] < n)) for b in range(0, n, bt)]


def _pair_load(addr, i, mask=None, vol=False):
    """Mailbox pair i at scratch `addr` (value, tag), device scope."""
    return fx.Vector(
        bo.buffer_load(
            rsrc_m(addr), fx.Int32(i) * 2, vec_width=2, dtype=T.i32,
            cache_modifier=CM_DEV | (VOLATILE if vol else 0), mask=_mask(mask),
        )
    )  # fmt: skip


def spec_issue(c, specs, mask=None):
    """A poll batch's loads only ([(Addr, pair)]): issued ahead of other loads, so
    waiting for them does not wait for those."""
    return [_pair_load(a.value, i, mask, vol=c["key"].vol) for a, i in specs]


@traced
def spec_finish(c, specs, ws):
    """The batch's tags checked; re-polled until all match -> the value words."""
    tag = c["tag"]
    v = fx.Vector.from_elements([w[e] for w in ws for e in range(2)], fx.Int32)

    def load_all():
        got = [_pair_load(a.value, i) for a, i in specs]
        return fx.Vector.from_elements([w[e] for w in got for e in range(2)], fx.Int32)

    def pending(vv):
        bad = vv[1] != tag
        for e in range_constexpr(3, 2 * len(specs), 2):
            bad = bad | (vv[e] != tag)
        return bad

    while pending(v):
        rocdl.s_sleep(1)
        v = load_all()
    return [v[2 * q] for q in range(len(specs))]


def gcm(c):
    """The store policy of a head group's hand-offs: SC0 (no write-through past the
    XCD's L2) when the group shares an XCD. Polls load at device scope (SC1) always:
    an SC0 load can hit the CU's stale L1 and never see the store."""
    return CM_XCD if c["key"].xlocal else CM_DEV


def gput(c, region, i, v):
    """Group mailbox pair i := v (an f32)."""
    bo.buffer_store(
        fx.Vector.from_elements([fx.Float32(v).bitcast(fx.Int32), c["tag"]], fx.Int32),
        rsrc(region.value), i * 2, cache_modifier=gcm(c),
    )  # fmt: skip


def gput_bf(c, region, e, vs):
    """Group mailbox elements e, e + 1 as a bf16 pair (pair e / 2)."""
    bo.buffer_store(
        fx.Vector.from_elements([bf16_word(vs[0], vs[1]), c["tag"]], fx.Int32),
        rsrc(region.value), e, cache_modifier=gcm(c),
    )  # fmt: skip


@traced
def gpoll(c, specs):
    """Group mailbox pairs [(region, i, 1)] polled until all tags match -> value
    words (as Mailbox.poll; device-scope loads, see gcm)."""
    cm = CM_DEV
    tag = c["tag"]
    out = []
    for b0 in range_constexpr(0, len(specs), POLL_MAX):
        batch = specs[b0 : b0 + POLL_MAX]

        def load_all():
            ws = []
            for a, i, _ in batch:
                w = fx.Vector(bo.buffer_load(rsrc(a.value), fx.Int32(i) * 2, vec_width=2,
                                             dtype=T.i32, cache_modifier=cm))  # fmt: skip
                ws += [w[0], w[1]]
            return fx.Vector.from_elements(ws, fx.Int32)

        def pending(v):
            bad = v[1] != tag
            for e in range_constexpr(3, 2 * len(batch), 2):
                bad = bad | (v[e] != tag)
            return bad

        v = load_all()
        while pending(v):
            rocdl.s_sleep(1)
            v = load_all()
        out += [[v[2 * q]] for q in range(len(batch))]
    return out


@traced
def poll_words(c, region, n, pair_of, dst, poll=None):
    """Mailbox pairs pair_of(u), u < n -> LDS word dst + u (the value word as f32
    bits), POLL_MAX a round trip, the conv .. norm threads."""
    poll = c["poll"] if poll is None else poll
    us = bitems(c, n)
    for b0 in range_constexpr(0, len(us), POLL_MAX):
        batch = us[b0 : b0 + POLL_MAX]
        if c["isb"]:
            got = poll([(region, pair_of(fx.min(u, n - 1)), 1) for _, u, _ in batch])
            for (_, u, live), v in zip(batch, got):
                if u < n:
                    fx.ptr_store(v[0].bitcast(fx.Float32), dst + u)


@traced
def bbar(c):
    """A barrier of the conv .. norm waves only (the o_proj waves meanwhile issue
    and wait on their weight loads): wave w's LDS generation word, written with
    release after its LDS writes; every wave spins (acquire) until all are at
    this generation. Generations count at trace time (every call site is
    reached by all these waves in the same order)."""
    nb = c["key"].bthreads // 64
    gen = c["bgen"][0] = c["bgen"][0] + 1
    fl = c["bflags"]
    g = fx.Int32(gen)
    if c["lane"] == 0:
        fx.generic_store(fl + c["wave"], g.bitcast(fx.Float32), memory_order=fx.AtomicOrdering.Release,
                         syncscope="workgroup")  # fmt: skip

    def load_all():
        return [
            fx.generic_load(fl + w, memory_order=fx.AtomicOrdering.Acquire, syncscope="workgroup")
            .bitcast(fx.Int32)
            for w in range(nb)
        ]

    def pending(vs):
        bad = vs[0] < g
        for w in range_constexpr(1, nb):
            bad = bad | (vs[w] < g)
        return bad

    v = fx.Vector.from_elements(load_all(), fx.Int32)
    while pending([v[w] for w in range(nb)]):
        v = fx.Vector.from_elements(load_all(), fx.Int32)


def wave_sum(c, r, t, waves=None, red=None):
    """Row r, token t of the waves' 16x16 accumulators in `red`
    ([wave][token tile][lane][4]), summed in wave order."""
    tt = c["key"].tt
    red = c["red"] if red is None else red
    lane = 16 * (r // 4) + t % 16
    tot = fx.Float32(0.0)
    for w in waves if waves is not None else range(WAVES):
        tot = tot + fx.ptr_load(red + (((w * tt + t // 16) * 64 + lane) * 4 + r % 4))
    return tot


def store_acc(c, accs, red=None, wave=None):
    """This wave's accumulators (a token tile each) -> `red` [wave][tile][lane][4]."""
    tt = c["key"].tt
    red = c["red"] if red is None else red
    wave = c["wave"] if wave is None else wave
    for t in range_constexpr(tt):
        fx.ptr_store(accs[t], red + ((wave * tt + t) * 64 + c["lane"]) * 4)


def elems(vs):
    """The elements of 4-wide vectors, in order."""
    return [v[e] for v in vs for e in range(4)]


def dot2(acc, wa, wb):
    """acc + the dot product of two bf16 pairs (dwords), v_dot2_f32_bf16."""
    va = fx.Vector.from_elements([wa], fx.Int32).bitcast(fx.BFloat16)
    vb = fx.Vector.from_elements([wb], fx.Int32).bitcast(fx.BFloat16)
    op = rocdl.fdot2_f32_bf16(T.f32, va, vb, fx.Float32(acc).ir_value(), clamp=False)
    return fx.Float32(getattr(op, "result", op))


def ldsv4(p):
    return fx.Vector(fx.ptr_load(p, result_type=fx.Vector.make_type(4, fx.Float32)))


def dbg_put(c, name, t, col, v):
    if const_expr(c["key"].debug):
        off, shape = c["dbg_lay"][name]
        bo.buffer_store(fx.Float32(v), c["r_dbg"], off + t * shape[1] + col)


def bf16_word(a, b):
    return fx.Vector.from_elements([a, b], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]


# ---------------------------------------------------------------- extra rows
@traced
def extra_loads(c, e, live):
    """Extra task e's operands: the weight's K step (a wave's) and each token
    tile's x."""
    key = c["key"]
    lane, wave = c["lane"], c["wave"]
    tile = e // XPARTS
    part = e % XPARTS
    row = 3 * key.proj + tile * ROWS + lane % 16
    k = (part * XSTEPS + wave) * 32 + (lane // 16) * 8
    w = ld4(c["r_win"], row * D2 + k // 2, CM_NT, mask=live)
    xs = [ld4(c["r_x"], c["toks"][t] * D2 + k // 2) for t in range(key.tt)]
    return w, xs


@traced
def extra_finish(c, e, live, ops):
    """Extra task e: its MFMAs, the waves summed in order -> XP pairs."""
    key = c["key"]
    m = key.tokens
    w, xs = ops
    store_acc(c, [mfma_bf16(bf16x(w), bf16x(x), zero4()) for x in xs])
    gpu.barrier()
    for base in range_constexpr(0, ROWS * m, THREADS):
        u = base + c["tid"]
        if live & (u < ROWS * m):
            r = u % ROWS
            t = u // ROWS
            c["put"](c["xp"], (e * ROWS + r) * m + t, wave_sum(c, r, t))
    gpu.barrier()


def reduce_specs(c):
    """A reducer thread's (row pair rp, token t) partial pairs: 16 parts x 2 rows."""
    key = c["key"]
    m = key.tokens
    u = fx.min(c["tid"], 8 * m - 1)
    rp = u % 8
    t = u // 8
    rt = fx.max(c["bid"] - key.workers, fx.Int32(0))
    return [
        (c["xp"], ((rt * XPARTS + p) * ROWS + 2 * rp + q) * m + t)
        for p in range(XPARTS)
        for q in range(2)
    ]


@traced
def extra_reduce(c, specs, ws):
    """Reducer CTA (b >= W): extra tile b - W, its 16 parts in order -> bf16 ->
    BETA (f32 a pair) / FA / GA (bf16 pairs). `ws`: the speculative loads."""
    key = c["key"]
    m, hh = key.tokens, key.heads
    rt = c["bid"] - key.workers
    u = c["tid"]
    if u < 8 * m:
        rp = u % 8
        t = u // 8
        half = len(specs) // 2
        got = spec_finish(c, specs[:half], ws[:half]) + spec_finish(c, specs[half:], ws[half:])
        s0 = fx.Float32(0.0)
        s1 = fx.Float32(0.0)
        for p in range_constexpr(XPARTS):
            s0 = s0 + got[2 * p].bitcast(fx.Float32)
            s1 = s1 + got[2 * p + 1].bitcast(fx.Float32)
        b0 = bf16_round(s0)
        b1 = bf16_round(s1)
        nb = hh // ROWS  # beta tiles
        row = rt * ROWS + 2 * rp  # row in the extra block
        if rt < nb:
            c["put"](c["beta"], t * hh + row, b0)
            c["put"](c["beta"], t * hh + row + 1, b1)
        else:
            if rt < nb + HEAD // ROWS:
                c["put_bf"](c["fa"], t * HEAD + row - hh, [b0, b1])
            else:
                c["put_bf"](c["ga"], t * HEAD + row - hh - HEAD, [b0, b1])
        dbg_put(c, "extra", t, row, b0)
        dbg_put(c, "extra", t, row + 1, b1)


# ---------------------------------------------------------------- qkv GEMV
def qkv_row(c, i):
    """Tile i's first in_proj row: section i // NT (q, k, v), sub tile i % NT."""
    key = c["key"]
    sec, sub = i // key.nt, i % key.nt
    return sec * key.proj + c["h"] * HEAD + c["j"] * key.chunk + sub * ROWS


def oproj_k0(c):
    """This o_proj wave's first K column (its lane's)."""
    key = c["key"]
    ow = c["wave"] - key.owaves[0] if key.split else c["wave"]
    ow = fx.max(ow, fx.Int32(0)) if key.split else ow
    return (ow % key.owk) * key.wo_steps * 32 + (c["lane"] // 16) * 8


def oproj_tile(c):
    """This o_proj wave's output tile (of the CTA's otiles): its first o_proj row."""
    key = c["key"]
    ow = c["wave"] - key.owaves[0] if key.split else c["wave"]
    ow = fx.max(ow, fx.Int32(0)) if key.split else ow
    return (c["bid"] * key.otiles + ow // key.owk) * ROWS


def oproj_loads(c, s0, s1):
    """o_proj's weight operands, this o_proj wave's K steps s0 .. s1 (masked on
    the other waves)."""
    key = c["key"]
    p2 = key.proj // 2
    row = oproj_tile(c) + c["lane"] % 16
    k0 = oproj_k0(c)
    if const_expr(key.noflood):  # debug only: no o_proj weight loads (wrong output)
        return [fx.Vector.filled(4, 0, fx.Int32) for st in range(s0, s1)]
    return [
        ld4(c["r_wo"], row * p2 + (k0 + st * 32) // 2, CM_NT, mask=c["iso"])
        for st in range(s0, s1)
    ]


def slot_of(c, t):
    return fx.ptr_load(c["slots"] + t).bitcast(fx.Int32)


def slot_rsrc(c, base, stride, slot):
    """The buffer resource of a state pool's slot (slot <= 0: slot 0, masked)."""
    return rsrc_m(base + fx.Int64(fx.max(slot, fx.Int32(0))) * fx.Int64(stride) * fx.Int64(2))


# ---------------------------------------------------------------- chain data
def chain_cats(c):
    """The chain data a CTA prefetches at the kernel start: name -> (items, load
    of item u (traced) -> 16 B or one word)."""
    key = c["key"]
    m, nt, ch = key.tokens, key.nt, key.chunk
    ntile = 3 * nt
    a = c["a"]
    stl, _, _ = modes(key)

    def cs(u, live):
        hf = u % 2
        q = (u // 2) % 3
        t = (u // 6) % m
        i = u // (6 * m)
        slot = slot_of(c, t)
        rs = slot_rsrc(c, a["conv_state"], a["conv_slot"], slot)
        e = q * a["conv_row"] + qkv_row(c, i) + 8 * hf
        return ld4(rs, e // 2, mask=land(live, slot > 0))

    def cw(u, live):
        i = u // 16
        r = u % 16
        return ld4(c["r_cw"], (qkv_row(c, i) + r) * CONV, mask=live)

    def wop(r_w):
        def f(u, live):
            ln = u % 64
            ks = (u // 64) % 4
            sub = u // 256
            row = c["h"] * HEAD + c["j"] * ch + sub * ROWS + ln % 16
            return ld4(r_w, row * (HEAD // 2) + (ks * 32 + (ln // 16) * 8) // 2, CM_NT, mask=live)

        return f

    def nw(u, live):
        return ld4(c["r_nw"], (c["j"] * ch + 8 * u) // 2, mask=live)

    def dtb(u, live):
        return ld4(c["r_dtb"], c["h"] * HEAD + 4 * u, mask=live)

    def st(u, live):
        seg = u % 16
        row = (u // 16) % ch
        t = u // (16 * ch)
        slot = slot_of(c, t)
        rs = slot_rsrc(c, a["rec_state"], a["rec_slot"], slot)
        e = (c["h"] * HEAD + c["j"] * ch + row) * HEAD + seg * 8
        return ld4(rs, e // 2, mask=land(live, slot > 0))

    cats = {}
    if modes(key)[2]:
        cats["cs"] = (ntile * m * 6, cs)
        cats["cw"] = (ntile * 16, cw)
    cats |= {
        "fbw": (nt * 256, wop(c["r_wfb"])),
        "gbw": (nt * 256, wop(c["r_wgb"])),
        "nw": (ch // 8, nw),
        "dtb": (HEAD // 4, dtb),
    }
    if stl:
        cats["st"] = (m * ch * 16, st)
    return cats


@traced
def chain_loads(c):
    """The chain data's loads (conv .. norm threads), issued first."""
    out = {}
    for name, (n, f) in chain_cats(c).items():
        out[name] = [(u, live, f(fx.min(u, n - 1), live)) for _, u, live in bitems(c, n)]
    alog = ld1f(c["r_alog"], c["h"])
    return out, alog


@traced
def chain_store(c, got):
    """-> LDS (16 B an item)."""
    out, alog = got
    for name, items in out.items():
        for u, live, v in items:
            if live:
                off = (u // 16) * STP + (u % 16) * 4 if name == "st" else u * 4
                fx.ptr_store(v.bitcast(fx.Float32), c[name + "_l"] + off)
    if c["tid"] == 0:
        fx.ptr_store(alog, c["alog_l"])


# ---------------------------------------------------------------- conv
@traced
def conv_finish(c, i, base, live, xv):
    """Tile i, item base + tid: conv + SiLU (vLLM's causal_conv1d_update order)
    from the prefetched state columns / weights -> `cv`; the state's new column
    -> `xv` (deferred) or stored now with the shifted columns."""
    key = c["key"]
    m = key.tokens
    u = base + c["tid"]
    r = u % ROWS
    t = u // ROWS
    sec, sub = i // key.nt, i % key.nt
    ch = qkv_row(c, i) + r
    _, defer, cpre = modes(key)
    if live:
        slot = slot_of(c, t)
        ok = slot > 0
        if const_expr(cpre):
            csw = c["cs_l"] + ((i * m + t) * 3) * 8 + r // 2
            cols = []
            for q in range_constexpr(CONV - 1):
                wd = fx.ptr_load(csw + q * 8).bitcast(fx.Int32)
                cols.append((r % 2 == 0).select(bf_lo(wd), bf_hi(wd)))
            w = ldsv4(c["cw_l"] + (i * 16 + r) * 4)
        else:
            rs0 = slot_rsrc(c, c["a"]["conv_state"], c["a"]["conv_slot"], slot)
            cols = [ld1bf(rs0, q * c["a"]["conv_row"] + ch, mask=ok) for q in range(CONV - 1)]
            w = ld4f(c["r_cw"], ch * CONV)
        acc = cols[0] * w[0]
        acc = acc + cols[1] * w[1]
        acc = acc + cols[2] * w[2]
        acc = acc + xv * w[3]
        y = bf16_round(acc / (fx.Float32(1.0) + fmath.exp(-acc)))
        fx.ptr_store(y, c["cv"] + (sec * m + t) * key.chunk + sub * ROWS + r)
        dbg_put(c, "proj", t, ch, xv)
        dbg_put(c, "conv", t, ch, y)
        if const_expr(defer):
            fx.ptr_store(xv, c["xv_l"] + (i * m + t) * 16 + r)
        else:
            rs = slot_rsrc(c, c["a"]["conv_state"], c["a"]["conv_slot"], slot)
            rw = c["a"]["conv_row"]
            bo.buffer_store(cols[1].to(fx.BFloat16), rs, ch, mask=ok)
            bo.buffer_store(cols[2].to(fx.BFloat16), rs, rw + ch, mask=ok)
            bo.buffer_store(xv.to(fx.BFloat16), rs, 2 * rw + ch, mask=ok)


@traced
def deferred_stores(c):
    """The end (conv .. norm threads, nothing loaded after): the conv states'
    shifted columns and (stl) the recurrent states from LDS -> their slots."""
    key = c["key"]
    m, nt, ch = key.tokens, key.nt, key.chunk
    a = c["a"]
    stl, defer, cpre = modes(key)
    if const_expr(defer):
        for _, u, live in bitems(c, 3 * nt * m * 6):
            hf = u % 2
            q = (u // 2) % 3
            t = (u // 6) % m
            i = u // (6 * m)
            slot = slot_of(c, t)
            rs = slot_rsrc(c, a["conv_state"], a["conv_slot"], slot)
            old = ldsv4(c["cs_l"] + ((i * m + t) * 3 + fx.min(q + 1, 2)) * 8 + hf * 4)
            xs = c["xv_l"] + (i * m + t) * 16 + hf * 8
            new = [bf16_word(fx.ptr_load(xs + 2 * k), fx.ptr_load(xs + 2 * k + 1)) for k in range(4)]
            words = [
                (q == 2).select(new[k], old[k].bitcast(fx.Int32)) for k in range(4)
            ]
            e = q * a["conv_row"] + qkv_row(c, i) + 8 * hf
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32), rs, e // 2,
                mask=land(live, slot > 0),
            )  # fmt: skip
    if const_expr(stl):
        for _, u, live in bitems(c, m * ch * 16):
            seg = u % 16
            row = (u // 16) % ch
            t = u // (16 * ch)
            slot = slot_of(c, t)
            rs = slot_rsrc(c, a["rec_state"], a["rec_slot"], slot)
            v = ldsv4(c["st_l"] + (t * ch + row) * STP + seg * 4).bitcast(fx.Int32)
            e = (c["h"] * HEAD + c["j"] * ch + row) * HEAD + seg * 8
            bo.buffer_store(v, rs, e // 2, mask=land(live, slot > 0))


# ---------------------------------------------------------------- f_b / g_b (K 128)
@traced
def proj128(c, wl, src, dst, name):
    """f_b / g_b rows h 128 + j C .. (A operands prefetched in LDS `wl`) on the
    bf16 rows in LDS `src` ([token][64 words]): the conv .. norm waves round robin
    over (sub tile, token tile), four K steps each -> bf16 -> LDS `dst` [token][C]."""
    key = c["key"]
    m = key.tokens
    lane, wave = c["lane"], c["wave"]
    nb = key.bthreads // 64
    npair = key.nt * key.tt
    for p0 in range_constexpr(0, npair, nb):
        p = p0 + wave
        if (wave < nb) & (p < npair):
            sub = p % key.nt
            tt = p // key.nt
            tok = fx.min(tt * 16 + lane % 16, m - 1)
            kg = (lane // 16) * 4
            acc = zero4()
            for ks in range_constexpr(HEAD // 32):
                av = ldsv4(wl + ((sub * 4 + ks) * 64 + lane) * 4)
                b = ldsv4(src + tok * (HEAD // 2) + ks * 16 + kg)
                acc = mfma_bf16(av.bitcast(fx.BFloat16), b.bitcast(fx.BFloat16), acc)
            t = tt * 16 + lane % 16
            if t < m:
                for q in range_constexpr(4):
                    row = sub * ROWS + 4 * (lane // 16) + q
                    v = bf16_round(acc[q])
                    fx.ptr_store(v, dst + t * key.chunk + row)
                    dbg_put(c, name, t, c["h"] * HEAD + c["j"] * key.chunk + row, v)


# ---------------------------------------------------------------- recurrence
def rec_map(key):
    """The recurrence's lane map: L lanes a state row (k 128 / L each), rpp = 64 / L
    rows a wave pass, wpt waves a token, nr rows a lane, tpp tokens a pass."""
    m, ch = key.tokens, key.chunk
    L = key.rlanes or (16 if m == 1 else 8 if m == 2 else 4)
    rpp = 64 // L
    wpt = max(1, min(4, ch // rpp))
    return L, rpp, wpt, ch // (rpp * wpt), 4 // wpt


def state_rows(c):
    """This lane's state rows in the CTA's chunk (v rows j C + these)."""
    L, rpp, wpt, nr, _ = rec_map(c["key"])
    return [(c["wave"] % wpt) * rpp + c["lane"] // L + ri * rpp * wpt for ri in range(nr)]


def rec_token(c, t0, i):
    """The token this wave runs i-th in chunk t0 .."""
    _, _, wpt, _, tpp = rec_map(c["key"])
    return t0 + c["wave"] // wpt + tpp * i


def rec_steps(key, tch):
    return -(-tch // rec_map(key)[4])


@traced
def state_load(c, t0, i):
    """(not stl) The states of token rec_token(t0, i) for this lane's rows from
    its slot: [row][Vector(4 i32) x (128 / L / 8)] (k (lane % L) 128 / L ..)."""
    key = c["key"]
    L = rec_map(key)[0]
    kpl = HEAD // L
    t = rec_token(c, t0, i)
    tc = fx.min(t, key.tokens - 1)
    slot = slot_of(c, tc)
    ok = land(c["isb"], (slot > 0) & (t < key.tokens))
    r = slot_rsrc(c, c["a"]["rec_state"], c["a"]["rec_slot"], slot)
    k0 = (c["lane"] % L) * kpl
    out = []
    for row in state_rows(c):
        e = (c["h"] * HEAD + c["j"] * key.chunk + row) * HEAD + k0
        out.append([ld4(r, e // 2 + 4 * q, mask=ok) for q in range(kpl // 8)])
    return out


@traced
def recur_pre(c, t0, tch):
    """Token chunk t0 ..: 32-lane group g takes token t0 + g: l2norm q / k (x the
    1 / sqrt(128) scale on q), the bounded gate and its exp, sigmoid(beta) ->
    LDS `pre` [g][qn | kn | decay | beta]."""
    key = c["key"]
    m = key.tokens
    tid = c["tid"]
    g = tid // 32
    kseg = tid % 32
    k0 = kseg * 4
    t = t0 + g
    if land(c["isb"], (g < tch) & (t < m)):
        dtb = ldsv4(c["dtb_l"] + k0)
        alog = fmath.exp(fx.ptr_load(c["alog_l"]))
        lb = fx.Float32(key.lower_bound)
        gq = c["gq"] + t * (3 * HEAD // 2) + kseg * 2
        qw = [fx.ptr_load(gq + i).bitcast(fx.Int32) for i in range(2)]
        kw = [fx.ptr_load(gq + HEAD // 2 + i).bitcast(fx.Int32) for i in range(2)]
        gw = [fx.ptr_load(gq + HEAD + i).bitcast(fx.Int32) for i in range(2)]
        q4 = [f(w) for w in qw for f in (bf_lo, bf_hi)]
        k4 = [f(w) for w in kw for f in (bf_lo, bf_hi)]
        g4 = [f(w) for w in gw for f in (bf_lo, bf_hi)]
        red32 = (16, 8, 4, 2, 1)
        ssq = q4[0] * q4[0] + q4[1] * q4[1] + q4[2] * q4[2] + q4[3] * q4[3]
        ssk = k4[0] * k4[0] + k4[1] * k4[1] + k4[2] * k4[2] + k4[3] * k4[3]
        nq = fmath.sqrt(butterfly(ssq, red32) + fx.Float32(L2_EPS))
        nk = fmath.sqrt(butterfly(ssk, red32) + fx.Float32(L2_EPS))
        scale = fx.Float32(HEAD**-0.5)
        qn = [v / nq * scale for v in q4]
        kn = [v / nk for v in k4]
        dec = []
        for i in range_constexpr(4):
            gk = g4[i] + dtb[i]
            gk = lb / (fx.Float32(1.0) + fmath.exp(-(alog * gk)))
            dec.append(fmath.exp(gk))
        pre = c["pre"] + g * (4 * HEAD) + k0
        fx.ptr_store(fx.Vector.from_elements(qn, fx.Float32), pre)
        fx.ptr_store(fx.Vector.from_elements(kn, fx.Float32), pre + HEAD)
        fx.ptr_store(fx.Vector.from_elements(dec, fx.Float32), pre + 2 * HEAD)
        if kseg == 0:
            fx.ptr_store(sigmoid(fx.ptr_load(c["beta_l"] + t)), pre + 3 * HEAD - k0)


@traced
def recur_rows(c, t0, tch, pend):
    """The delta rule for tokens t0 .. t0 + tch on this CTA's C state rows of
    head h (lane map: rec_map): a row sum is 128 / L products and an L-lane
    butterfly. stl: the states from / back to LDS `st`; else from
    `pend[(t0, i)]` (loaded ahead) and stored now (masked)."""
    key = c["key"]
    m, ch = key.tokens, key.chunk
    a = c["a"]
    L = rec_map(key)[0]
    kpl = HEAD // L
    nv = kpl // 4  # f32 vectors of 4 a lane's k range
    kq = c["lane"] % L
    k0 = kq * kpl
    hh = c["h"]
    rows = state_rows(c)
    redl = tuple(L >> (q + 1) for q in range(L.bit_length() - 1))
    stl, _, _ = modes(key)
    tend = min(t0 + tch, m)
    npart = min(4, kpl)
    def rec_one(i, t):
        slot = slot_of(c, t)
        ok = slot > 0
        pre = c["pre"] + (t - t0) * (4 * HEAD) + k0
        qn = elems([ldsv4(pre + 4 * q) for q in range(nv)])
        kn = elems([ldsv4(pre + HEAD + 4 * q) for q in range(nv)])
        dec = elems([ldsv4(pre + 2 * HEAD + 4 * q) for q in range(nv)])
        beta = fx.ptr_load(c["pre"] + (t - t0) * (4 * HEAD) + 3 * HEAD)
        if const_expr(not stl):
            rs = slot_rsrc(c, a["rec_state"], a["rec_slot"], slot)
        for ri in range_constexpr(len(rows)):
            row = rows[ri]
            if const_expr(stl):
                sp = c["st_l"] + (t * ch + row) * STP + kq * (kpl // 2)
                ws = elems([ldsv4(sp + 4 * q).bitcast(fx.Int32) for q in range(kpl // 8)])
            else:
                ws = elems(pend[(t0, i)][ri])
            hv = []
            for w in ws:
                hv += [bf_lo(w), bf_hi(w)]
            hv = [hv[e] * dec[e] for e in range(kpl)]
            part = [hv[p] * kn[p] for p in range(npart)]
            for e in range_constexpr(npart, kpl):
                part[e % npart] = part[e % npart] + hv[e] * kn[e]
            kv = butterfly((part[0] + part[1]) + (part[2] + part[3]), redl)
            vv = fx.ptr_load(c["cv"] + (2 * m + t) * ch + row)
            vn = (vv - kv) * beta
            hv = [hv[e] + vn * kn[e] for e in range(kpl)]
            part = [hv[p] * qn[p] for p in range(npart)]
            for e in range_constexpr(npart, kpl):
                part[e % npart] = part[e % npart] + hv[e] * qn[e]
            o = butterfly((part[0] + part[1]) + (part[2] + part[3]), redl)
            words = [bf16_word(hv[2 * e], hv[2 * e + 1]) for e in range(kpl // 2)]
            for q in range_constexpr(kpl // 8):
                v4 = fx.Vector.from_elements(words[4 * q : 4 * q + 4], fx.Int32)
                if const_expr(stl):
                    fx.ptr_store(v4.bitcast(fx.Float32), sp + 4 * q)
                else:
                    e0 = (hh * HEAD + c["j"] * ch + row) * HEAD + k0 + 8 * q
                    bo.buffer_store(v4, rs, e0 // 2, mask=ok)
            ov = ok.select(bf16_round(o), fx.Float32(0.0))
            if kq == 0:
                fx.ptr_store(ov, c["o_l"] + t * ch + row)
                dbg_put(c, "o", t, hh * HEAD + c["j"] * ch + row, ov)

    full = t0 + tch <= m and tch % rec_map(key)[4] == 0  # every wave's tokens valid: no branch
    for i in range_constexpr(rec_steps(key, tch)):
        t = rec_token(c, t0, i)
        if const_expr(full):
            rec_one(i, t)
        elif land(c["isb"], t < tend):
            rec_one(i, t)


@traced
def run(c):
    """Every stage, in order (`c`: the CTA's context)."""
    key = c["key"]
    m, hh, ch, nt, tt = key.tokens, key.heads, key.chunk, key.nt, key.tt
    tid, lane, wave, bid = c["tid"], c["lane"], c["wave"], c["bid"]
    mark = c["mark"]
    a = c["a"]
    bt = key.bthreads
    stl, defer, cpre = modes(key)
    half = ch // 2
    c["bgen"] = [0]

    # slots -> LDS; the B barrier's generations zeroed
    if tid < m:
        sl = fx.Int32(bo.buffer_load(rsrc(a["slots"]), tid, vec_width=1, dtype=T.i32))
        fx.ptr_store(sl.bitcast(fx.Float32), c["slots"] + tid)
    if tid < WAVES:
        fx.ptr_store(fx.Float32(0.0), c["bflags"] + tid)
    gpu.barrier()
    touch = None
    if const_expr(key.mtouch and not stl):
        # one dword of each 128 B line of the CTA's state rows (C x 256 B a token) read ahead, the sum kept
        # alive to the end
        touch = fx.Int32(0)
        lines = ch * HEAD * 2 // 128
        for i in range_constexpr(-(-m * lines // THREADS)):
            q = i * THREADS + tid
            t = fx.min(q // lines, fx.Int32(m - 1))
            slot = fx.max(slot_of(c, t), fx.Int32(0))
            off = ((c["h"] * HEAD + c["j"] * ch) * HEAD + (q % lines) * 64) * 2
            ad = a["rec_state"] + (fx.Int64(slot) * fx.Int64(a["rec_slot"]) * fx.Int64(2) + fx.Int64(off))
            touch = touch + gload(ad, 1)

    if const_expr(key.wsplit):  # the o_proj and conv .. norm waves on their own code paths from here
        # a wave-uniform (SGPR) condition: a scalar branch, so no wave walks the other
        # path with exec = 0 (its s_barriers would still count)
        if uniform(tid // 64) >= key.owaves[0]:
            body(c, True)
        else:
            body(c, False)
    else:
        body(c, None)
    gpu.barrier()
    for ti in range_constexpr(key.otiles):  # a tile's rows: the sum of its owk o_proj waves
        for base in range_constexpr(0, 0 if key.vop_on else ROWS * m, THREADS):
            u = base + tid
            if u < ROWS * m:
                r = u % ROWS
                t = u // ROWS
                v = wave_sum(c, r, t, range(ti * key.owk, (ti + 1) * key.owk), c["redo"])
                bo.buffer_store(v.to(fx.BFloat16), c["r_out"], t * HIDDEN + (bid * key.otiles + ti) * ROWS + r)
    if const_expr(touch is not None):
        if (touch == fx.Int32(0x7F00DEAD)) & (tid == THREADS):  # never true: keeps the touch loads
            bo.buffer_store(touch, c["r_out"], 0)
    mark(9)


@traced
def body(c, side):
    """Extra rows, qkv, conv, then stage_b / stage_o. side: True the o_proj
    waves' path (o_proj's weights issued right behind their qkv stream), False
    the conv .. norm waves', None both (one path, runtime wave checks)."""
    key = c["key"]
    m, ch, nt, tt = key.tokens, key.chunk, key.nt, key.tt
    tid, lane, wave, bid = c["tid"], c["lane"], c["wave"], c["bid"]
    mark = c["mark"]
    is_o = side is True
    is_b = side is False

    # ---- the chain data first, then the extra tasks' loads, the qkv prefetch,
    # then the extra MFMAs (their wait covers the chain data, stored to LDS)
    early = key.chain_at < 0
    chain = chain_loads(c) if early and not is_o else None
    nrounds = -(-key.xtasks // key.workers)
    xops = []
    for rnd in range_constexpr(nrounds):
        e = bid + rnd * key.workers
        live = (bid < key.workers) & (e < key.xtasks)
        ec = fx.min(e, key.xtasks - 1)
        xops.append((ec, live, extra_loads(c, ec, live)))

    qw = key.qwaves
    ks = key.ksteps * WAVES // qw  # K steps of a streaming wave
    depth = key.qkv_depth
    ntile = 3 * nt
    rows = [qkv_row(c, i) + lane % 16 for i in range(ntile)]
    kb = (wave % qw) * ks * 32 + (lane // 16) * 8
    qlive = True if qw == WAVES else wave < qw  # waves >= qwaves: masked (no traffic), zero partials

    def kof(st):
        """K element of this lane's 8 at K step st: the wave's own K range, or
        (kinter) K step st x 8 + wave, so the 8 waves walk the rows together."""
        if const_expr(key.kinter):
            return (st * WAVES + wave) * 32 + (lane // 16) * 8
        if const_expr(key.krot):  # the K steps rotated by the CTA: CTAs at different column offsets at a time
            return kb + ((st + bid * key.krot) % ks) * 32
        if const_expr(key.kpair):  # K steps 2s, 2s + 1 = one full 128 B line a row (lane group: 16 B each)
            return (wave % qw) * ks * 32 + (st // 2) * 64 + (lane // 16) * 16 + (st % 2) * 8
        return kb + st * 32

    xkeep = []

    # the loop's steps: (tiles, K step). tmaj: a tile at a time (16 rows in flight a wave, not 3 x 16)
    if const_expr(key.tmaj):
        qsteps = [((i,), st) for i in range(ntile) for st in range(ks)]
        depth = depth * ntile
    else:
        qsteps = [(tuple(range(ntile)), st) for st in range(ks)]
    nq = len(qsteps)

    if const_expr(key.aperm):
        # coalesced weight loads: lane l reads row l / 4, chunk l % 4 (adjacent lanes contiguous),
        # moved to the MFMA layout (lane m: row m % 16, chunk m / 16) by ds_bpermute at use
        crows = [qkv_row(c, i) + lane // 4 for i in range(ntile)]
        pidx = (4 * (lane % 16) + lane // 16) * 4

    def to_mfma(v):
        if const_expr(not key.aperm):
            return v
        out = []
        for d in range_constexpr(4):
            op = rocdl.ds_bpermute(T.i32, fx.Int32(pidx).ir_value(), fx.Int32(v[d]).ir_value())
            out.append(fx.Int32(getattr(op, "result", op)))
        return fx.Vector.from_elements(out, fx.Int32)

    def qkv_loads(q):
        tiles, st = qsteps[q]
        if const_expr(key.aperm):
            kc = (wave % qw) * ks * 32 + st * 32 + (lane % 4) * 8
            w = [ld4(c["r_win"], crows[i] * D2 + kc // 2, CM_NT, mask=qlive) for i in tiles]
        else:
            w = [ld4(c["r_win"], rows[i] * D2 + kof(st) // 2, CM_NT, mask=qlive) for i in tiles]
        if const_expr(key.xprobe and q > 0):  # debug only: x of K step 0 reused (wrong output)
            return w, xkeep[0]
        xs = [ld4(c["r_x"], c["toks"][t] * D2 + kof(st) // 2, mask=qlive) for t in range(tt)]
        xkeep.append(xs)
        return w, xs

    if const_expr(key.oprio):  # the o_proj waves win issue arbitration during the qkv stream
        if uniform(wave) >= key.owaves[0]:
            rocdl.s_setprio(key.oprio)
    vq = key.vqkv_on
    if const_expr(vq):
        # VALU GEMV (M <= vqkv): a wave takes RW whole rows, a lane 16 B of each 1 KB
        # chunk (k = 8 lane + 512 i): one load = 1 KB of one row, x held in VGPRs
        rw = ntile * ROWS // WAVES
        vrows = [qkv_row(c, (wave * rw + rr) // ROWS) + (wave * rw + rr) % ROWS for rr in range(rw)]
        if const_expr(key.vxlds):  # x -> LDS (THREADS x 16 B a round); read back per load
            xg = [ld4(c["r_x"], (tid + THREADS * q) * 4) for q in range(m * HIDDEN // 8 // THREADS)]
            for q in range_constexpr(len(xg)):
                fx.ptr_store(xg[q].bitcast(fx.Float32), c["xs_l"] + (tid + THREADS * q) * 4)
            xw = None
        else:
            xw = [[ld4(c["r_x"], t * D2 + (lane * 8 + 512 * i) // 2) for i in range(8)] for t in range(m)]
        vseq = [(rr, i) for rr in range(rw) for i in range(8)]
        vd = key.vqkv_depth

        def vload(j):
            rr, i = vseq[j]
            return ld4(c["r_win"], vrows[rr] * D2 + (lane * 8 + 512 * i) // 2, CM_NT)

        pend = [vload(j) for j in range(min(vd, len(vseq)))]
    else:
        pend = [qkv_loads(q) for q in range(min(depth, nq))]
    for ec, live, ops in xops:
        extra_finish(c, ec, live, ops)
    if const_expr(chain is not None):
        chain_store(c, chain)
        chain = None
    mark(1)

    bases = [b for b, _, _ in bitems(c, ROWS * m)]
    isred = bid >= key.workers
    if const_expr(vq):
        vacc = [[fx.Float32(0.0) for _ in range(m)] for _ in range(rw)]
        nseq = len(vseq)
        for j in range_constexpr(nseq):
            rspec = None
            if const_expr(j == min(key.reduce_at * 3, nseq - 1)):
                rspec = reduce_specs(c)
                rws = spec_issue(c, rspec, mask=isred & (tid < 8 * m))
            if const_expr(key.vsched):
                rocdl.sched_barrier(0)  # keep the load window: LLVM would hoist every load (VGPR spills)
            if const_expr(j + vd < nseq):
                pend.append(vload(j + vd))
            w = pend[j]
            rr, i = vseq[j]
            for t in range_constexpr(m):
                if const_expr(xw is None):
                    xv4 = ldsv4(c["xs_l"] + t * D2 + (lane * 8 + 512 * i) // 2).bitcast(fx.Int32)
                else:
                    xv4 = xw[t][i]
                a_ = vacc[rr][t]
                for d in range_constexpr(4):
                    a_ = dot2(a_, w[d], xv4[d])
                vacc[rr][t] = a_
            if const_expr(rspec is not None):
                if isred:
                    extra_reduce(c, rspec, rws)
        for rr in range_constexpr(rw):
            for t in range_constexpr(m):
                v = butterfly(vacc[rr][t], (32, 16, 8, 4, 2, 1))
                if lane == 0:
                    fx.ptr_store(v, c["red"] + (wave * rw + rr) * m + t)
    accs = [[zero4() for _ in range(tt)] for _ in range(ntile)]
    for q in range_constexpr(0 if vq else nq):
        if const_expr(key.qsched):
            rocdl.sched_barrier(0)  # pin the prefetch: LLVM sinks it toward its use (2-5 loads in flight)
        rspec = None
        if const_expr(q == key.reduce_at * nq // ks and not is_o):
            # the reducers' partials: loads issued ahead of the next qkv loads
            rspec = reduce_specs(c)
            rws = spec_issue(c, rspec, mask=isred & (tid < 8 * m))
        if const_expr(key.kpair and not key.tmaj):
            if const_expr(q % 2 == 0):
                for q2 in range_constexpr(q + depth, min(q + depth + 2, nq)):
                    if q2 >= len(pend):
                        pend.append(qkv_loads(q2))
        elif const_expr(q + depth < nq):
            pend.append(qkv_loads(q + depth))
        if const_expr(not early and not is_o and q == min(key.chain_at * nq // ks, nq - 1)):
            chain = chain_loads(c)  # behind this K step's qkv loads: needed only at the conv
        if const_expr(is_o and key.wo_early and q == max(0, nq - depth)):
            wo = oproj_loads(c, 0, key.wo_held)  # behind this wave's last qkv loads
        w, xs = pend[q]
        tiles, _ = qsteps[q]
        for n_ in range_constexpr(len(tiles)):
            wa = to_mfma(w[n_])
            for t in range_constexpr(tt):
                accs[tiles[n_]][t] = mfma_bf16(bf16x(wa), bf16x(xs[t]), accs[tiles[n_]][t])
        if const_expr(rspec is not None):
            if isred:
                extra_reduce(c, rspec, rws)
    if const_expr(key.oprio):
        rocdl.s_setprio(0)
    mark(2)
    mark(13, 192)
    mark(14, 448)
    if const_expr(chain is not None):
        chain_store(c, chain)
        gpu.barrier()  # the conv reads the chain data other waves stored
    elif const_expr(not early and is_o):
        gpu.barrier()  # the conv path's chain-data barrier
    fin = fin_issue(c) if m <= key.fin_early and not is_o else None

    # ---- the qkv rows: waves summed, bf16, conv (all waves; the last
    # workgroup-wide barriers before the o_proj waves leave)
    for i in range_constexpr(ntile):
        if const_expr(not vq):
            store_acc(c, accs[i])
        gpu.barrier()
        if const_expr(i == 0):
            mark(10)
        for b in bases:
            u = b + tid
            live = land(c["isb"], u < ROWS * m)
            r = u % ROWS
            t = fx.min(u // ROWS, m - 1)
            if const_expr(not is_o):
                if const_expr(vq):
                    xv = bf16_round(fx.ptr_load(c["red"] + (i * ROWS + r) * m + t))
                else:
                    xv = bf16_round(wave_sum(c, r, t))
                conv_finish(c, i, b, live, xv)
        if const_expr(is_o):
            # raw: MLIR erases a gpu.barrier right after another one, and the
            # o_proj path must count as many barriers as the conv path
            rocdl.s_barrier()
        else:
            gpu.barrier()
    mark(3)

    if const_expr(side is None):
        if c["isb"]:
            stage_b(c, fin)
        if c["iso"]:
            if const_expr(key.vop_on):
                stage_o_valu(c)
            else:
                stage_o(c)
    elif const_expr(is_o):
        stage_o(c, wo if key.wo_early else None)
    else:
        stage_b(c, fin)


def fin_specs(c):
    """f_a, g_a (bf16 pairs) and this head's beta: [(region, pair)] by item."""
    m = c["key"].tokens
    hh = c["key"].heads
    n1 = m * HEAD // 2
    return n1, [(c["fa"], lambda u: u), (c["ga"], lambda u: u - n1),
                (c["beta"], lambda u: (u - 2 * n1) * hh + c["h"])]


@traced
def fin_issue(c):
    """The conv .. norm threads' FIN loads (speculative, volatile): items u <
    2 m 64 + m, a thread's u = base + tid."""
    m = c["key"].tokens
    n1, regs = fin_specs(c)
    n = 2 * n1 + m
    out = []
    for _, u, live in bitems(c, n):
        uc = fx.min(u, n - 1)
        which = (uc >= n1).select(fx.Int32(1), fx.Int32(0)) + (uc >= 2 * n1).select(fx.Int32(1), fx.Int32(0))
        pair = (which == 0).select(uc, (which == 1).select(uc - n1, (uc - 2 * n1) * c["key"].heads + c["h"]))
        addr = (which == 0).select(c["fa"].value, (which == 1).select(c["ga"].value, c["beta"].value))
        out.append((u, live, which, pair, addr, _pair_load(addr, pair, live, vol=c["key"].vol)))
    return out


@traced
def fin_finish(c, issued):
    """The speculative FIN words checked (re-polled while stale) -> LDS fa / ga / beta."""
    m = c["key"].tokens
    n1 = m * HEAD // 2
    tag = c["tag"]
    for u, live, which, pair, addr, w in issued:
        if live:
            v = w

            def load_one():
                return _pair_load(addr, pair)

            while v[1] != tag:
                rocdl.s_sleep(1)
                v = load_one()
            dst = (which == 0).select(
                fx.Int32(c["offs"]["fa"]) + u,
                (which == 1).select(fx.Int32(c["offs"]["ga"]) + u - n1, fx.Int32(c["offs"]["beta"]) + u - 2 * n1),
            )
            fx.ptr_store(v[0].bitcast(fx.Float32), c["lds"] + dst)


WO_GATE = 7  # bflags word: the conv .. norm waves let the o_proj waves issue o_proj's weights


@traced
def wo_open(c, stage):
    """(wo_gate == stage) Release the o_proj waves' weight loads."""
    if const_expr(c["key"].wo_gate_at == stage):
        if c["tid"] == 0:
            fx.generic_store(c["bflags"] + WO_GATE, fx.Float32(1.0), memory_order=fx.AtomicOrdering.Release,
                             syncscope="workgroup")  # fmt: skip


@traced
def wo_wait(c):
    """(wo_gate) The o_proj waves wait for wo_open."""
    if const_expr(c["key"].wo_gate_at):
        def ld():
            return fx.generic_load(c["bflags"] + WO_GATE, memory_order=fx.AtomicOrdering.Acquire,
                                   syncscope="workgroup")  # fmt: skip

        v = ld()
        while v == fx.Float32(0.0):
            rocdl.s_sleep(2)
            v = ld()


@traced
def stage_b(c, fin):
    """Waves 0-3: f_a / g_a / beta, g1, the group hand-off, the recurrence, the
    o_norm -> y and its flag, the state write-backs (B barriers only)."""
    key = c["key"]
    m, hh, ch, tt = key.tokens, key.heads, key.chunk, key.tt
    tid, bid = c["tid"], c["bid"]
    mark = c["mark"]
    bt = key.bthreads
    stl, defer, cpre = modes(key)
    half = ch // 2
    tch = min(m, bt // 32)
    st_pend = {}
    chunks = list(range(0, m, tch))
    if const_expr(not stl):  # the states of the first `st_ahead` chunks in flight
        for t0 in chunks[: key.st_ahead]:
            for i in range_constexpr(rec_steps(key, tch)):
                st_pend[(t0, i)] = state_load(c, t0, i)

    # ---- f_a / g_a / beta from the reducers
    if const_expr(fin is not None):
        fin_finish(c, fin)
    else:
        poll_words(c, c["fa"], m * HEAD // 2, lambda u: u, c["fa_l"])
        poll_words(c, c["ga"], m * HEAD // 2, lambda u: u, c["ga_l"])
        poll_words(c, c["beta"], m, lambda u: u * hh + c["h"], c["beta_l"])
    mark(11)
    bbar(c)
    proj128(c, c["fbw_l"], c["fa_l"], c["g1_l"], "g1")
    if const_expr(not key.g2late):
        proj128(c, c["gbw_l"], c["ga_l"], c["g2_l"], "g2")
    bbar(c)
    mark(4)
    wo_open(c, 4)

    # ---- the group hand-off: q / k / g1 chunks -> GQ
    n_gq = 3 * m * half
    for base, u, live in bitems(c, n_gq):
        if live:
            sec = u // (m * half)
            rem = u % (m * half)
            t = rem // half
            i2 = rem % half
            off = (sec < 2).select(
                fx.Int32(c["offs"]["cv"]) + (sec * m + t) * ch,
                fx.Int32(c["offs"]["g1"]) + t * ch,
            )
            src = c["lds"] + off + 2 * i2
            v0 = fx.ptr_load(src)
            v1 = fx.ptr_load(src + 1)
            e = ((c["h"] * m + t) * 3 + sec) * HEAD + c["j"] * ch + 2 * i2
            gput_bf(c, c["gq_m"], e, [v0, v1])
    if const_expr(key.g2late):  # while the group's chunks arrive (pre, over g_a, is written after the bbar below)
        proj128(c, c["gbw_l"], c["ga_l"], c["g2_l"], "g2")
    gq_pairs = m * 3 * HEAD // 2
    poll_words(c, c["gq_m"], gq_pairs, lambda u: c["h"] * gq_pairs + u, c["gq"],
               poll=lambda sp: gpoll(c, sp))  # fmt: skip
    bbar(c)
    mark(5)
    wo_open(c, 5)

    # ---- recurrence, a chunk of tokens at a time (not stl: `st_ahead` chunks' states in flight)
    for ci in range_constexpr(len(chunks)):
        t0 = chunks[ci]
        if const_expr(not stl and ci + key.st_ahead < len(chunks)):
            for i in range_constexpr(rec_steps(key, tch)):
                st_pend[(chunks[ci + key.st_ahead], i)] = state_load(c, chunks[ci + key.st_ahead], i)
        recur_pre(c, t0, tch)
        bbar(c)
        recur_rows(c, t0, tch, st_pend)
        bbar(c)
    mark(6)
    wo_open(c, 6)

    # ---- o_norm: sums of squares -> the group, g2, rstd, y
    if tid < m:
        ss = fx.Float32(0.0)
        for r in range_constexpr(ch):
            v = fx.ptr_load(c["o_l"] + tid * ch + r)
            ss = ss + v * v
        gput(c, c["ss"], (c["h"] * m + tid) * key.group + c["j"], ss)
    if tid < m:
        got = gpoll(c, [(c["ss"], (c["h"] * m + tid) * key.group + g, 1) for g in range(key.group)])
        tot = fx.Float32(0.0)
        for g in range_constexpr(key.group):
            tot = tot + got[g][0].bitcast(fx.Float32)
        var = tot / fx.Float32(HEAD)
        rstd = fx.Float32(1.0) / fmath.sqrt(var + fx.Float32(key.norm_eps))
        fx.ptr_store(rstd, c["rstd_l"] + tid)
    bbar(c)
    for base, u, live in bitems(c, m * half):
        if live:
            t = u // half
            i2 = u % half
            rstd = fx.ptr_load(c["rstd_l"] + t)
            nw = fx.ptr_load(c["nw_l"] + i2).bitcast(fx.Int32)
            ys = []
            for q in range_constexpr(2):
                cc = 2 * i2 + q
                ov = fx.ptr_load(c["o_l"] + t * ch + cc)
                g2 = fx.ptr_load(c["g2_l"] + t * ch + cc)
                wv = bf_lo(nw) if q == 0 else bf_hi(nw)
                y = bf16_round(ov * rstd * wv * sigmoid(g2))
                dbg_put(c, "y", t, c["h"] * HEAD + c["j"] * ch + cc, y)
                ys.append(y)
            col = c["h"] * HEAD + c["j"] * ch + 2 * i2
            if const_expr(key.ytag):
                bo.buffer_store(fx.Vector.from_elements([bf16_word(ys[0], ys[1]), c["tag"]], fx.Int32),
                                c["r_y"], t * key.proj + col, cache_modifier=CM_DEV)  # fmt: skip
            else:
                bo.buffer_store(bf16_word(ys[0], ys[1]), c["r_y"], (t * key.proj + col) // 2,
                                cache_modifier=CM_DEV)  # fmt: skip
    mark(7)
    # y written -> the CTA's flag. ytag: y validates itself (tagged pairs), so the
    # flag only says "issued" and needs no store-ack wait
    if const_expr(not key.ytag):
        rocdl.s_waitcnt(vmcnt=0)
    mark(12)
    bbar(c)
    if tid == 0:
        c["put"](c["yf"], bid, 1)
    # the states' write-backs: nothing is loaded after them on these waves
    deferred_stores(c)


@traced
def y_ready(c, got, reload):
    """ytag: o_proj's y operands of a K step ([tile] 2 x (word, tag) x 2) re-polled
    until every tag is this launch's -> [tile] 4 words."""
    tt = c["key"].tt
    tag = c["tag"]
    v = fx.Vector.from_elements([g[e] for g in got for e in range(4)], fx.Int32)

    def pending(vv):
        bad = vv[1] != tag
        for e in range_constexpr(3, 8 * tt, 2):
            bad = bad | (vv[e] != tag)
        return bad

    while pending(v):
        rocdl.s_sleep(1)
        again = reload()
        v = fx.Vector.from_elements([g[e] for g in again for e in range(4)], fx.Int32)
    return [fx.Vector.from_elements([v[8 * t + 2 * q] for q in range(4)], fx.Int32) for t in range(tt)]


@traced
def stage_o_valu(c):
    """(vop) Waves 4-7, o_proj on VALU: wave ow takes rows 16 b + 4 ow .. + 4 whole
    (a lane 16 B of every 1 KB chunk, v_dot2), waits for every producer's flag,
    y in VGPRs -> 64-lane sums -> out (bf16) directly."""
    key = c["key"]
    m = key.tokens
    lane, wave = c["lane"], c["wave"]
    mark = c["mark"]
    p2 = key.proj // 2
    nch = key.proj // 512
    ow = fx.max(wave - key.owaves[0], fx.Int32(0))
    nr = 4 * key.otiles  # whole rows a wave
    rows = [c["bid"] * ROWS * key.otiles + ow * nr + rr for rr in range(nr)]
    wo_wait(c)
    if const_expr(key.noflood):
        wv = [[fx.Vector.filled(4, 0, fx.Int32) for i in range(nch)] for rr in range(nr)]
    else:
        seq = [(rr, i) for rr in range(nr) for i in range(nch)]
        flat = []
        b_ = key.vwo_batch
        for n0 in range_constexpr(0, len(seq), b_ if b_ else len(seq)):
            for n1 in range_constexpr(n0, min(n0 + (b_ if b_ else len(seq)), len(seq))):
                flat.append(ld4(c["r_wo"], rows[seq[n1][0]] * p2 + (lane * 8 + 512 * seq[n1][1]) // 2, CM_NT))
            if const_expr(b_ and n0 + b_ < len(seq) and n0 >= b_):
                rocdl.s_waitcnt(vmcnt=b_)  # at most 2 batches in flight
        wv = [[flat[rr * nch + i] for i in range(nch)] for rr in range(nr)]
    for f0 in range_constexpr(0, key.ctas, 64):
        p = f0 + lane  # producer p: head p // G, member p % G
        _ = c["poll"]([(c["yf"], cta_of(key, p // key.group, p % key.group), 1)])
    mark(8, 256)
    yv = [[ld4(c["r_y"], t * p2 + (lane * 8 + 512 * i) // 2, CM_DEV) for i in range(nch)] for t in range(m)]
    for rr in range_constexpr(nr):
        for t in range_constexpr(m):
            a_ = fx.Float32(0.0)
            for i in range_constexpr(nch):
                for d in range_constexpr(4):
                    a_ = dot2(a_, wv[rr][i][d], yv[t][i][d])
            v = butterfly(a_, (32, 16, 8, 4, 2, 1))
            if lane == 0:
                bo.buffer_store(v.to(fx.BFloat16), c["r_out"], t * HIDDEN + rows[rr])


@traced
def stage_o(c, wo=None):
    """Waves 4-7: o_proj's weight tile (issued here, after the qkv stream), then
    a wave's K range waits for its producer CTAs' flags; the y operands `ylag`
    K steps ahead of their MFMAs -> `redo`."""
    key = c["key"]
    tt = key.tt
    lane, wave = c["lane"], c["wave"]
    mark = c["mark"]
    wo_wait(c)
    if const_expr(wo is not None):
        pass
    elif const_expr(key.wo_inflight):
        b_ = max(1, key.wo_inflight // 2)
        wo = []
        for s0 in range_constexpr(0, key.wo_held, b_):
            wo += oproj_loads(c, s0, min(s0 + b_, key.wo_held))
            if const_expr(s0 + b_ < key.wo_held):
                rocdl.s_waitcnt(vmcnt=b_)
    else:
        wo = oproj_loads(c, 0, key.wo_held)
    per = key.wo_steps * 32 // HEAD * key.group
    ow = wave - key.owaves[0]
    for f0 in range_constexpr(0, per, 64):
        p = (ow % key.owk) * per + f0 + fx.min(lane, per - f0 - 1)  # producer p: head p // G, member p % G
        _ = c["poll"]([(c["yf"], cta_of(key, p // key.group, p % key.group), 1)])
    mark(8, 256)
    wfull = {st: wo[st] for st in range(key.wo_held)}
    lag = 16
    for st in range_constexpr(key.wo_held, min(key.wo_steps, key.wo_held + lag)):
        wfull[st] = oproj_loads(c, st, st + 1)[0]
    p2 = key.proj // 2
    k0 = oproj_k0(c)
    ylag = max(1, (16 if key.ytag else 32) // tt)
    ys = {}

    def yload(s_):
        if const_expr(key.ytag):  # 4 (word, tag) pairs a token tile: 2 x 16 B
            return [ld4(c["r_y"], c["toks"][t] * key.proj + k0 + s_ * 32 + 4 * h_, CM_DEV)
                    for t in range(tt) for h_ in range(2)]  # fmt: skip
        return [ld4(c["r_y"], c["toks"][t] * p2 + (k0 + s_ * 32) // 2, CM_DEV) for t in range(tt)]

    def yready(s_, got):
        if const_expr(not key.ytag):
            return got
        return y_ready(c, got, lambda: yload(s_))

    for s_ in range_constexpr(min(ylag, key.wo_steps)):
        ys[s_] = yload(s_)
    acc = [zero4() for _ in range(tt)]
    for st in range_constexpr(key.wo_steps):
        if const_expr(st >= key.wo_held and st + lag < key.wo_steps):
            wfull[st + lag] = oproj_loads(c, st + lag, st + lag + 1)[0]
        if const_expr(st + ylag < key.wo_steps):
            ys[st + ylag] = yload(st + ylag)
        yv = yready(st, ys[st])
        for t in range_constexpr(tt):
            acc[t] = mfma_bf16(bf16x(wfull[st]), bf16x(yv[t]), acc[t])
    store_acc(c, acc, c["redo"], ow)
