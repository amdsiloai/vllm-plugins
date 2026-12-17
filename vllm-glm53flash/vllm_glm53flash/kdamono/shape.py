"""Widths of GLM-5.3-Flash's KDA layer on one TP rank, the one-launch decode
kernel's build key (`KdaBuild`) and its work split, scratch and debug layouts.

Plain Python: the execution model is the DSv4.1 mono one (`BLOCKS` CTAs, one a
CU, all resident, `THREADS` threads; vLLM `models/deepseek_v41/amd/mono/common/
plan.py`)."""

from dataclasses import dataclass

from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, WAVES, pair_layout

HIDDEN = 4096  # model dim
HEAD = 128  # linear_attn head_dim (K = V)
HEADS = 64  # linear_attn num_heads (all ranks)
CONV = 4  # short_conv_kernel_size
MAX_TOKENS = 64  # decode rows a launch (one token a sequence)
ROWS = 16  # GEMV rows a tile (the MFMA's M)
XPARTS = 16  # K parts of an extra (beta / f_a / g_a) tile
XSTEPS = HIDDEN // 32 // XPARTS  # K steps of an extra part: one a wave
assert XSTEPS == WAVES


@dataclass(frozen=True, slots=True)
class KdaBuild:
    """Every build parameter (all scalars: they key FlyDSL's JIT cache)."""

    tokens: int  # decode rows M (1..64)
    heads: int  # local heads H (64 / TP)
    lower_bound: float = -5.0  # gate_lower_bound
    norm_eps: float = 1e-5  # o_norm (FusedRMSNormGated default)
    timeline: bool = False  # per-CTA s_memrealtime stamps
    debug: bool = False  # intermediate dumps into `dbg`
    depth: int = 0  # qkv GEMV K steps in flight a wave (0: from the VGPR budget)
    reduce_at: int = 4  # qkv K step at which the reducer CTAs reduce the extra partials
    wo_at: int = -1  # qkv K step after which o_proj's weights are prefetched (-1: K steps - depth)
    split: bool = True  # waves 4-7 hold o_proj's weights and run o_proj; 0-3 the conv .. norm stages
    wo_inflight: int = 0  # o_proj weight loads an o_proj wave keeps in flight (0: all at once)
    fin_early: int = 4  # f_a / g_a / beta polled (speculatively) before the conv at M <= this (0: never)
    st_ahead: int = 1  # (states not in LDS, M > 16) recurrence token chunks whose states are loaded ahead
    xprobe: bool = False  # debug only: the qkv loop loads x once (wrong output)
    wsplit: bool = False  # o_proj / conv .. norm waves on separate code paths from the kernel start
    wo_early: bool = True  # (wsplit) o_proj's weights issued right behind the o_proj waves' qkv loads
    rlanes: int = 0  # recurrence lanes a state row (4 / 8 / 16; 0: 16 at M = 1, 8 at M = 2, else 4)
    kinter: bool = False  # qkv K steps interleaved over the waves (st x 8 + wave) instead of a K range a wave
    chain_at: int = -1  # qkv K step at which the chain data is loaded (-1: at the start, before the extra rows)
    vqkv: int = 1  # the qkv GEMV on VALU (v_dot2, whole-row 1 KB loads) at M <= this (0: MFMA always)
    vop: int = 2  # o_proj on VALU (whole-row 1 KB weight loads) at M <= this (TP2 widths; 0: MFMA)
    vsched: bool = False  # (vqkv) a scheduling barrier a load step
    vwo_batch: int = 4  # (vop) o_proj weight loads issued in batches of this many, <= 2 batches in flight (0: all)
    vxlds: bool = False  # (vqkv) x read from LDS (else held in VGPRs)
    vdepth: int = 0  # VALU qkv loads in flight a wave (0: by M)
    qsched: bool = False  # MFMA qkv: a scheduling barrier a step (keeps `depth` K steps of loads in flight)
    aperm: bool = False  # MFMA qkv weights loaded lane-coalesced, permuted to the MFMA layout (ds_bpermute)
    kpair: bool = False  # MFMA qkv lane k map: two K steps = one full 128 B line a row
    tmaj: bool = False  # MFMA qkv a tile at a time (16 rows in flight a wave instead of 48)
    qwaves: int = 8  # waves that stream the qkv rows (8 / 4 / 2; the rest run masked)
    oprio: int = 0  # s_setprio of the o_proj waves during the qkv loop (0: off)
    krot: int = 0  # qkv K step order rotated by CTA x krot (0: off)
    wo_gate: int = -1  # o_proj's weights issued once the conv .. norm waves pass mark 4 (g1) / 5 (gq) / 6 (recur); 0: at once; -1: by M
    g2late: bool = True  # g2 (g_b) computed while the GQ hand-off is in flight
    ytag: bool = False  # y as tagged pairs polled by o_proj directly (no store-ack wait, no CTA flags)
    noflood: bool = False  # debug only: o_proj's weights not loaded (wrong output)
    vol: bool = False  # speculative poll loads volatile (LLVM keeps them where issued)
    xlocal: bool = True  # a head's G CTAs share bid % 8 (an XCD); its hand-offs SC0 (`kernel.gcm`)
    mtouch: bool = False  # (states not in LDS, M > 16) one dword of every 128 B line of the CTA's state rows read at
    #                      the start

    def __post_init__(self):
        assert 1 <= self.tokens <= MAX_TOKENS, self.tokens
        assert HEADS % self.heads == 0 and self.ctas % self.heads == 0, self.heads
        assert self.ctas * self.otiles * ROWS == HIDDEN, (self.ctas, self.otiles)
        assert self.chunk % ROWS == 0, (self.heads, self.chunk)
        assert self.split, "the launch runs o_proj on its own waves"
        assert 0 <= self.fin_early <= 16, "the early FIN poll is sized for M <= 16"
        assert self.st_ahead >= 1, self.st_ahead

    # ---------------------------------------------------------------- widths
    @property
    def proj(self) -> int:
        """P: q / k / v width on this rank (H x 128)."""
        return self.heads * HEAD

    @property
    def extra_rows(self) -> int:
        """beta (H), f_a (128), g_a (128): the in_proj rows past q | k | v."""
        return self.heads + 2 * HEAD

    @property
    def in_rows(self) -> int:
        return 3 * self.proj + self.extra_rows

    @property
    def ctas(self) -> int:
        """CTAs of the launch: BLOCKS, or 8 a head below 32 heads (16 heads, TP4: 128 CTAs with TP2's per-CTA
        work, a channel chunk of 16 = one MFMA tile)."""
        return BLOCKS if self.heads >= BLOCKS // 8 else self.heads * 8

    @property
    def otiles(self) -> int:
        """o_proj's 16-row output tiles a CTA (HIDDEN / 16 / ctas: 1, or 2 at 128 CTAs)."""
        return HIDDEN // ROWS // self.ctas

    @property
    def group(self) -> int:
        """G: the CTAs of a head (its v rows split G ways)."""
        return self.ctas // self.heads

    @property
    def chunk(self) -> int:
        """C: a CTA's channels of each of q / k / v (and its v rows): 128 / G."""
        return HEAD // self.group

    @property
    def nt(self) -> int:
        """16-row tiles a CTA has of each of q / k / v."""
        return self.chunk // ROWS

    @property
    def tt(self) -> int:
        """Token tiles of 16 (the MFMA's N)."""
        return -(-self.tokens // 16)

    @property
    def xtiles(self) -> int:
        """ET: 16-row tiles of the extra rows: beta (H / 16), f_a (8), g_a (8)."""
        return self.extra_rows // ROWS

    @property
    def xtasks(self) -> int:
        """NE: extra tasks (tile, K part)."""
        return self.xtiles * XPARTS

    @property
    def workers(self) -> int:
        """W: CTAs that run extra tasks; CTAs W .. ctas - 1 reduce one extra tile each."""
        return self.ctas - self.xtiles

    @property
    def ksteps(self) -> int:
        """in_proj K steps (32) a wave takes of a tile."""
        return HIDDEN // 32 // WAVES

    @property
    def osteps(self) -> int:
        """o_proj K steps a wave takes of its tile (K = P)."""
        return self.proj // 32 // WAVES

    @property
    def qkv_depth(self) -> int:
        if self.depth:
            return self.depth
        per_step = (3 * self.nt + self.tt) * 4  # VGPRs of a K step's operands
        return max(2, min(self.ksteps, 64 // per_step))

    @property
    def vqkv_on(self) -> bool:
        return self.tokens <= self.vqkv

    @property
    def vop_on(self) -> bool:
        return self.tokens <= self.vop and self.proj <= 4096

    @property
    def vqkv_depth(self) -> int:
        return self.vdepth or 8

    @property
    def wo_gate_at(self) -> int:
        """The mark after which o_proj's weights are issued (0: right after the conv)."""
        if self.wo_gate >= 0:
            return self.wo_gate
        if self.tokens == 1 and self.vop_on:
            return 5
        return 0 if self.tokens <= 2 else 4 if self.tokens <= 4 else 5

    @property
    def wo_step(self) -> int:
        """qkv K step at which o_proj's weights are issued (ksteps: after the loop)."""
        if self.wo_at >= 0:
            return self.wo_at
        if self.tt > 2:
            return self.ksteps
        return max(0, self.ksteps - self.qkv_depth)

    @property
    def bthreads(self) -> int:
        """Threads of the conv .. norm stages (waves 0-3 with `split`)."""
        return 256 if self.split else 512

    @property
    def owaves(self) -> tuple[int, ...]:
        """Waves that hold o_proj's weights and run it."""
        return (4, 5, 6, 7) if self.split else tuple(range(WAVES))

    @property
    def owk(self) -> int:
        """o_proj waves a tile (its K split that many ways): the o_proj waves / otiles."""
        return len(self.owaves) // self.otiles

    @property
    def wo_steps(self) -> int:
        """o_proj K steps (32) of an o_proj wave."""
        return self.proj // 32 // self.owk

    @property
    def wo_held(self) -> int:
        """Of them, held in registers from the qkv stage (the rest loaded in o_proj's)."""
        return min(self.wo_steps, 32 if self.split else 16)


def scratch_layout(key: KdaBuild) -> dict[str, tuple[int, int]]:
    """Scratch regions -> (byte offset, bytes): tagged pairs (value, tag), and the
    plain bf16 o_proj input `y`."""
    m, h = key.tokens, key.heads
    pairs = {
        # extra partials: [task][row 16][token] f32
        "xp": key.xtasks * ROWS * m,
        # reduced extra rows, bf16 as the stock in_proj output: f_a / g_a [token][128]
        # as bf16 pairs, beta [token][H] an f32 a pair
        "fa": m * HEAD // 2,
        "ga": m * HEAD // 2,
        "beta": m * h,
        # a head's group hand-off: [head][token][q 128 | k 128 | g1 128] as bf16 pairs
        "gq": h * m * 3 * HEAD // 2,
        # the o_norm sums of squares: [head][token][group member] f32
        "ss": h * m * key.group,
        # a CTA's y written (o_proj's inputs)
        "yf": key.ctas,
    }
    lay = pair_layout(pairs.items(), align=256)
    end = max(o + n for o, n in lay.values())
    end = (end + 255) // 256 * 256
    lay["y"] = (end, m * key.proj * (4 if key.ytag else 2))  # ytag: (bf16 pair, tag) a dword pair
    return lay


def scratch_bytes(key: KdaBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def dbg_layout(key: KdaBuild) -> dict[str, tuple[int, tuple[int, ...]]]:
    """Debug dumps (f32 words) -> (word offset, shape): the in_proj q | k | v
    outputs (bf16-rounded, before the conv), the conv outputs, the extra rows
    (beta | f_a | g_a), g1 (f_b_proj), the recurrence's output, g2 (g_b_proj) and
    the o_proj input y."""
    m, p = key.tokens, key.proj
    shapes = {
        "proj": (m, 3 * p),
        "conv": (m, 3 * p),
        "extra": (m, key.extra_rows),
        "g1": (m, p),
        "o": (m, p),
        "g2": (m, p),
        "y": (m, p),
    }
    out, off = {}, 0
    for k, s in shapes.items():
        out[k] = (off, s)
        n = 1
        for d in s:
            n *= d
        off += n
    return out


def dbg_words(key: KdaBuild) -> int:
    lay = dbg_layout(key)
    return max(o + _numel(s) for o, s in lay.values())


def _numel(s):
    n = 1
    for d in s:
        n *= d
    return n
