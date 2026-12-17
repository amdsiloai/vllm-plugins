"""The indexer launch's widths, build key and scratch layout (and the POST launch's, below)."""

from dataclasses import dataclass

HIDDEN = 4096
QLORA = 1536
IH = 32  # indexer heads
ID = 128  # indexer head dim
IQ = IH * ID  # 4096 wq_b outputs
XS_K = ID  # x-side columns: k 128 | head gate 32 | kpool gate score 128
XS_G = IH
XS_S = ID
XS = XS_K + XS_G + XS_S  # 288
KPOOL = 4
TOPK = 2048  # tokens
SELK = TOPK // KPOOL  # 512 pools
MAX_TOKENS = 128  # rows a launch (indexer and POST)
XCDS = 8
FP8_MAX = 448.0


@dataclass(frozen=True)
class IdxBuild:
    """One build of the indexer launch: `tokens` decode rows, the K cache's page of `page` pools, the tail ring of
    `ring` slots, the logits scratch width `max_pool` (pools)."""

    tokens: int
    page: int = 32
    ring: int = 4
    max_pool: int = 64512
    debug: bool = False
    timeline: bool = False
    tk: int = 0  # debug (wrong output): 1 no radix passes, 2 no select, 3 gemv only, 4 no top-k / outputs, 5 no top-k

    @property
    def page_bytes(self) -> int:
        """A K-cache page: `page` x 128 fp8, then `page` f32 scales."""
        return self.page * (ID + 4)

    @property
    def rpx(self) -> int:
        """Rows a XCD (the per-row stages run on the 32 CTAs of one XCD a row group)."""
        return -(-self.tokens // XCDS)

    @property
    def group(self) -> int:
        """CTAs a row."""
        return 32 // self.rpx


def scratch_layout(key: IdxBuild):
    """name -> (byte offset, bytes), 256 B aligned."""
    m = key.tokens
    regions = [
        ("iq", m * (IQ // 2) * 8),  # wq_b outputs as tagged bf16 pairs
        ("xs", 4 * m * XS * 8),  # x-side partials (4 K parts), tagged f32
        ("lgp", m * key.max_pool * 8),  # logits, tagged f32
    ]
    out, off = {}, 0
    for name, n in regions:
        out[name] = (off, n)
        off += -(-n // 256) * 256
    return out


def scratch_bytes(key: IdxBuild) -> int:
    lay = scratch_layout(key)
    return max(o + n for o, n in lay.values())


def dbg_layout(key: IdxBuild):
    """name -> (f32 word offset, shape) of the debug buffer (debug builds)."""
    m = key.tokens
    regions = [
        ("qf8", (m, IQ // 4)),  # q fp8 words
        ("qs", (m, IH)),  # q scales
        ("ws", (m, IH)),  # head weights
        ("kn", (m, ID)),  # normed k (bf16 as f32)
        ("sel", (m, SELK)),  # selected pools
        ("misc", (m, 16)),  # n pools, threshold, ...
    ]
    out, off = {}, 0
    for name, shape in regions:
        out[name] = (off, shape)
        n = 1
        for s in shape:
            n *= s
        off += n
    return out


def dbg_words(key: IdxBuild) -> int:
    lay = dbg_layout(key)
    o, shape = list(lay.values())[-1]
    n = 1
    for s in shape:
        n *= s
    return o + n


# ---------------------------------------------------------------- POST (attention .. o_proj partial)
NH = 32  # MLA heads a rank at TP2 (the most a build supports: LDS layout; TP4 builds take 16, `PostBuild.heads`)
DL = 512  # kv_lora (the latent: q, k and v of the absorbed attention)
DV = 256  # v head dim
NV = NH * DV  # 8192: o_proj's K
NO = 4096  # o_proj outputs (hidden)
KVROW = DL * 2  # bytes a KV row


@dataclass(frozen=True)
class PostBuild:
    """One build of the POST launch: `tokens` decode rows; a row's keys go to `chunks` splits of `ck` keys (one
    CTA each, looping over 64-key blocks with an online softmax), so tokens x chunks <= 256."""

    tokens: int
    opre: int = 8
    debug: bool = False
    timeline: bool = False
    tk: int = 0  # debug (wrong output): 1 attention only, 2 + combine / W_UV, 3 o_proj only
    oproj: bool = True  # False: the launch ends at v ([M, NV] bf16 into `out`, vLLM's o_proj GEMM follows)
    heads: int = NH  # MLA heads a rank: 32 (TP2) or 16 (TP4; stage B on CTAs 0..127, one head tile in stage A)

    def __post_init__(self):
        assert self.heads in (16, 32), self.heads

    @property
    def nv(self) -> int:
        """o_proj's K: heads x DV."""
        return self.heads * DV

    @property
    def chunks(self) -> int:
        s = 1
        while s * 2 <= min(32, 256 // self.tokens):
            s *= 2
        return s

    @property
    def ck(self) -> int:
        return TOPK // self.chunks

    @property
    def tasks(self) -> int:
        return self.tokens * self.chunks


POST_MAX = 128  # rows


def post_scratch_layout(key: PostBuild):
    m, c = key.tokens, key.chunks
    regions = [
        ("part", m * c * key.heads * (DL // 2) * 8),  # attention partials, tagged bf16 pairs [row][chunk][head][256]
        ("pstat", m * c * key.heads * 2 * 8),  # (max, sum) [row][chunk][head], tagged f32
        ("o", m * key.heads * (DL // 2) * 8),  # attention output, tagged bf16 pairs [row][head][256]
        ("v", m * (key.nv // 2) * 8),  # W_UV output, tagged bf16 pairs [row][nv / 2]
    ]
    out, off = {}, 0
    for name, n in regions:
        out[name] = (off, n)
        off += -(-n // 256) * 256
    return out


def post_scratch_bytes(key: PostBuild) -> int:
    lay = post_scratch_layout(key)
    return max(o + n for o, n in lay.values())
