"""DCP decode collectives across the W DCP ranks (W 2-8: DCP4 at TP4, DCP8 at TP8), gfx950 asm,
push-based like ../allreduce/arn.py (v1: data pushed with `sc1` stores, `vmcnt(0)`, a per-(source, row) flag; the
reader polls its flags, then reads). H = heads per rank (16 at TP4, 8 at TP8), W H = the gathered heads:

- `qg` (query all-gather): q [R, H, 576] fp8 of this rank's heads -> q_all [R, W H, 576] (heads of rank g at
  H g ..), every rank the same. In place of vLLM's `dcp_manager.query_gather` (RCCL all-gather).
- `cb` (combine): the partial attention over this rank's keys for all heads, part [R, W H, 512] bf16 + lse [R, W H]
  f32 (natural log) -> out [R, H, 512] bf16 for this rank's heads: each rank pushes head group g's partial + LSE to
  rank g, which merges the W partials in rank order (fp32): out = sum_s exp(lse_s - M) part_s / sum_s exp(lse_s - M).
  In place of vLLM's `dcp_manager.combine` (a2a).
- `sg` (the top-k merge's score all-gather, dmerge.py): [R, 2048] f32 -> [R, W 2048], qg's kernel at 8 KB a row.

One CTA (256 threads) per row. Per-row sequence counters live in the flags buffer (graph replays need no host input;
every rank makes the same calls); landing slots alternate by seq parity. Buffer reuse is safe because the two
collectives alternate (a layer's qg, then its cb, then the next layer's qg): a rank's next push into a peer's
landing comes after a collective that needed that peer to be past reading it. Polls wait for the peers
forever, as NCCL does; GLM_POLLS=n gives up after n polls instead (err[row] set, the row wrong).

    dc = DComm(rank, cpu_group, world, heads)   # once per process, outside graph capture (IPC buffers, collective)
    q_all = dc.qg(q)                     # [R, H, 576] fp8 -> [R, W H, 576]
    out = dc.cb(part, lse)               # [R, W H, 512] bf16, [R, W H] f32 -> [R, H, 512] bf16
"""

import ctypes
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

MAXR = 512                            # rows per call (MTP 5 at c64: 384)
# GLM_POLLS 0: wait for peers forever (NCCL-style); n: give up after n polls (err[row] set, the row wrong)
POLLS = int(os.environ.get("GLM_POLLS", os.environ.get("DCOMM_POLLS", "0")))
SB = 2048 * 4                         # sg: a row's 2048 fp32 scores
LOG2E = 0x3FB8AA3B
V_TID = 0


class Geo:
    """sizes of a (W ranks, H heads per rank) DComm"""

    def __init__(self, W, H, D=512):
        assert 2 <= W <= 8 and H % 4 == 0 and 4 <= H <= 32 and D in (256, 512) and H * D % 2048 == 0, (W, H, D)
        self.W, self.H, self.D = W, H, D
        self.QB = H * 576                     # q bytes per row per rank (fp8)
        self.CB = H * D * 2                   # partial bytes per row per destination (bf16)
        self.CSLOT = self.CB + 64             # + the H LSE (f32, 4 H <= 128 B: padded to 64 B below 16 heads)
        if 4 * H > 64:
            self.CSLOT = self.CB + 4 * H
        self.QLAND = 2 * W * MAXR * self.QB   # [parity][src][row][QB]
        self.CLAND = 2 * W * MAXR * self.CSLOT
        self.SLAND = 2 * W * MAXR * SB
        self.CTR_OFF = W * MAXR * 4           # flags: [src][row] seq, then ctr [row], err [row]
        self.ERR_OFF = self.CTR_OFF + MAXR * 4
        self.FLAGB = self.ERR_OFF + MAXR * 4
        lands = [(f"land{d}", "ptr") for d in range(W)]
        flgs = [(f"flg{d}", "ptr") for d in range(W)]
        tail = [("r", "u32"), ("me", "u32")]
        self.KQ = KArgs(("q", "ptr"), ("out", "ptr"), *lands, *flgs, *tail)
        self.KC = KArgs(("part", "ptr"), ("lse", "ptr"), ("out", "ptr"), *lands, *flgs, *tail)
        # cb with the output also quantized for the next FP8 block-scale GEMM (o_proj)
        self.KCQ = KArgs(("part", "ptr"), ("lse", "ptr"), ("out", "ptr"), *lands, *flgs, *tail, ("xq", "ptr"),
                         ("xs", "ptr"))


class _S:
    """SGPR layout above the kernargs (s4 .. s4 + size / 4)"""

    def __init__(self, ka):
        b = (4 + ka.size // 4 + 3) // 4 * 4
        self.ROW, self.SEQ, self.PAR = b, b + 1, b + 2
        self.LSELF, self.FSELF = b + 4, b + 6
        self.T = b + 8                        # .. b + 15
        self.X = b + 16
        self.EXEC = b + 18
        self.POLL = b + 20
        self.M = b + 22                       # a lane mask kept across the poll
        self.n = b + 24
        assert self.n <= 102


def _sg(ka, name):
    return 4 + ka.off[name] // 4


def _prologue(A, ka, S, geo, nops, wait_seq=True):
    # kernargs into s[4 ..], exactly ka.size bytes (no read past the segment)
    o = 0
    for n in (16, 8, 4, 2, 1):
        while ka.size - o >= 4 * n:
            A(f"  s_load_dword{'x' + str(n) if n > 1 else ''} s[{4 + o // 4}:{4 + o // 4 + n - 1}], s[0:1], {o:#x}"
              if n > 1 else f"  s_load_dword s{4 + o // 4}, s[0:1], {o:#x}")
            o += 4 * n
    A(f"  s_mov_b32 s{S.ROW}, s2")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S.ROW}, s{_sg(ka, 'r')}")
    A("  s_cbranch_scc1 .Lexit")
    me = _sg(ka, "me")
    for d in range(geo.W):
        land, flg = _sg(ka, f"land{d}"), _sg(ka, f"flg{d}")
        A(f"  s_cmp_eq_u32 s{me}, {d}")
        A(f"  s_cselect_b64 s[{S.LSELF}:{S.LSELF + 1}], s[{land}:{land + 1}], s[{S.LSELF}:{S.LSELF + 1}]")
        A(f"  s_cselect_b64 s[{S.FSELF}:{S.FSELF + 1}], s[{flg}:{flg + 1}], s[{S.FSELF}:{S.FSELF + 1}]")
    A(f"  s_lshl_b32 s{S.T}, s{S.ROW}, 2")
    A(f"  s_add_u32 s{S.T}, s{S.T}, {geo.CTR_OFF}")
    A(f"  s_load_dword s{S.SEQ}, s[{S.FSELF}:{S.FSELF + 1}], s{S.T} glc")
    if wait_seq:
        _seq_tail(A, S)


def _seq_tail(A, S):
    """the row's seq + 1 and its parity (v2: after the data loads are issued: they don't need it)"""
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S.SEQ}, s{S.SEQ}, 1")
    A(f"  s_and_b32 s{S.PAR}, s{S.SEQ}, 1")


def _flags_and_poll(A, ka, S, geo, vt):
    """thread 0: seq -> flags_d[me][row] of every peer, then poll mine [src][row] for the peers"""
    me = _sg(ka, "me")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
    A("  s_cbranch_execz .Lflags_done")
    A(f"  v_mov_b32 v{vt}, s{S.SEQ}")
    A(f"  s_mul_i32 s{S.T + 3}, s{me}, {MAXR}")
    A(f"  s_add_u32 s{S.T + 3}, s{S.T + 3}, s{S.ROW}")
    A(f"  s_lshl_b32 s{S.T + 3}, s{S.T + 3}, 2")
    A(f"  v_mov_b32 v{vt + 1}, s{S.T + 3}")
    for d in range(geo.W):
        flg = _sg(ka, f"flg{d}")
        A(f"  s_cmp_eq_u32 s{me}, {d}")
        A(f"  s_cbranch_scc1 .Lnoflag{d}")
        A(f"  global_store_dword v{vt + 1}, v{vt}, s[{flg}:{flg + 1}] sc0 sc1")
        A(f".Lnoflag{d}:")
    for src in range(geo.W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lnopoll{src}")
        A(f"  v_mov_b32 v{vt + 1}, {4 * src * MAXR}")
        A(f"  s_lshl_b32 s{S.T + 3}, s{S.ROW}, 2")
        A(f"  v_add_u32 v{vt + 1}, s{S.T + 3}, v{vt + 1}")
        A(f"  s_mov_b32 s{S.POLL}, {POLLS}")
        A(f".Lpoll{src}:")
        A(f"  global_load_dword v{vt + 2}, v{vt + 1}, s[{S.FSELF}:{S.FSELF + 1}] sc1")
        A("  s_waitcnt vmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S.T + 4}, v{vt + 2}")
        A(f"  s_sub_u32 s{S.T + 4}, s{S.T + 4}, s{S.SEQ}")
        A(f"  s_cmp_lt_i32 s{S.T + 4}, 0")
        A(f"  s_cbranch_scc0 .Lnopoll{src}")
        if POLLS:
            A(f"  s_sub_u32 s{S.POLL}, s{S.POLL}, 1")
            A(f"  s_cmp_eq_u32 s{S.POLL}, 0")
            A("  s_cbranch_scc1 .Ltimeout")
        A("  s_sleep 1")
        A(f"  s_branch .Lpoll{src}")
        A(f".Lnopoll{src}:")
    A("  s_branch .Lflags_done")
    A(".Ltimeout:")
    A(f"  s_lshl_b32 s{S.T + 3}, s{S.ROW}, 2")
    A(f"  s_add_u32 s{S.T + 3}, s{S.T + 3}, {geo.ERR_OFF}")                # (global offsets are 13-bit signed)
    A(f"  v_mov_b32 v{vt + 1}, s{S.T + 3}")
    A(f"  global_store_dword v{vt + 1}, v{vt}, s[{S.FSELF}:{S.FSELF + 1}]")
    A(".Lflags_done:")
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A("  s_barrier")


def _epilogue(A, S, geo, vt):
    """ctr[row] = seq (thread 0)"""
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
    A(f"  v_mov_b32 v{vt}, s{S.SEQ}")
    A(f"  s_lshl_b32 s{S.T}, s{S.ROW}, 2")
    A(f"  s_add_u32 s{S.T}, s{S.T}, {geo.CTR_OFF}")
    A(f"  v_mov_b32 v{vt + 1}, s{S.T}")
    A(f"  global_store_dword v{vt + 1}, v{vt}, s[{S.FSELF}:{S.FSELF + 1}]")
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A(".Lexit:")
    A("  s_endpgm")


def _al(v):
    """VGPR tuple base: 4-aligned (gfx950 wants multi-dword VGPR operands even-aligned)"""
    return (v + 3) // 4 * 4


def _nops(A):
    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")
    return nops


def source_qg(geo, name="dcp_qg", QB=None):
    """all-gather of a row of QB bytes per rank (QB % 16 == 0, <= 6 x 4096): thread t: 16 B units t + 256 k (those
    below QB / 16; only the last k can be partial)"""
    QB = geo.QB if QB is None else QB
    W = geo.W
    NU = QB // 16
    KU = (NU + 255) // 256
    assert QB % 16 == 0 and KU <= 6
    last = NU - 256 * (KU - 1)                # valid threads of the last unit
    c = []
    A = c.append
    nops = _nops(A)
    ka = geo.KQ
    S = _S(ka)
    me = _sg(ka, "me")
    VO = 4                                    # KU: unit byte offsets 16 u
    VM = _al(VO + KU)                         # KU x 4: my units (tuples even-aligned)
    VL = VM + 4 * KU                          # W x KU x 4: landed (by source)
    VT = VL + 4 * KU * W
    nv = VT + 4
    _prologue(A, ka, S, geo, nops)
    for k in range(KU):
        A(f"  v_lshlrev_b32 v{VO + k}, 4, v{V_TID}")
        if k:
            A(f"  v_add_u32 v{VO + k}, {4096 * k}, v{VO + k}")
    # (VOP3 compares take no literals: the bound goes through an SGPR)
    A(f"  s_mov_b32 s{S.T + 5}, {last}")
    A(f"  v_cmp_gt_u32 s[{S.M}:{S.M + 1}], s{S.T + 5}, v{V_TID}")              # last unit valid
    q = _sg(ka, "q")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {QB}")
    A(f"  s_add_u32 s{S.X}, s{q}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{q + 1}, 0")

    def units(op, regs, sbase, extra=""):
        for k in range(KU):
            masked = k == KU - 1 and last < 256
            if masked:
                A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
            r = regs + 4 * k
            if op == "load":
                A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{VO + k}, {sbase} {extra}")
            else:
                A(f"  global_store_dwordx4 v{VO + k}, v[{r}:{r + 3}], {sbase} {extra}")
            if masked:
                A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")

    units("load", VM, f"s[{S.X}:{S.X + 1}]")
    A("  s_waitcnt vmcnt(0)")
    # push into each peer's landing [par][me][row]
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{me}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {MAXR}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.ROW}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {QB}")
    for d in range(W):
        land = _sg(ka, f"land{d}")
        A(f"  s_cmp_eq_u32 s{me}, {d}")
        A(f"  s_cbranch_scc1 .Lnopush{d}")
        A(f"  s_add_u32 s{S.X}, s{land}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{land + 1}, 0")
        units("store", VM, f"s[{S.X}:{S.X + 1}]", "sc1")
        A(f".Lnopush{d}:")
    # mine into out[row][me]
    out = _sg(ka, "out")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {W * QB}")
    A(f"  s_mul_i32 s{S.T + 3}, s{me}, {QB}")
    A(f"  s_add_u32 s{S.T + 1}, s{S.T + 1}, s{S.T + 3}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    units("store", VM, f"s[{S.X}:{S.X + 1}]")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    _flags_and_poll(A, ka, S, geo, VT)
    # the peers' rows from my landing [par][src][row] -> out[row][src]
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W * MAXR * QB}")
    A(f"  s_mul_i32 s{S.T + 3}, s{S.ROW}, {QB}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.T + 3}")                  # [par][0][row]
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lld{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        units("load", VL + 4 * KU * src, f"s[{S.X}:{S.X + 1}]", "sc1")
        A(f".Lld{src}:")
        A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, {MAXR * QB}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {W * QB}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lst{src}")
        units("store", VL + 4 * KU * src, f"s[{S.X}:{S.X + 1}]")
        A(f".Lst{src}:")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {QB}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
    _epilogue(A, S, geo, VT)
    return kernel_source(name, c, ka, lds=16, vgprs=nv, agprs=0, sgprs=S.n, block=256)


def source_sg16(geo, name="dcp_sg16"):
    """the score all-gather (sg: a row of 2048 fp32 per rank) with fp16 on the links: thread t loads fp32 units t
    and t + 256 (scores 4 t .. + 3, 1024 + 4 t .. + 3), pushes them as one 16 B unit of fp16 (RNE; -inf stays -inf),
    and writes every source's row back as fp32, its own included through the same rounding: every rank selects from
    identical scores, so the ranks' shares still add up to the global top-2048"""
    W = geo.W
    QB, LB = SB, SB // 2                      # fp32 row bytes, fp16 landing row bytes
    c = []
    A = c.append
    nops = _nops(A)
    ka = geo.KQ
    S = _S(ka)
    me = _sg(ka, "me")
    VO = 4                                    # 16 t, 4096 + 16 t
    VM = 8                                    # 8: my two fp32 units
    VH = 16                                   # 4: my fp16 unit
    VL = 20                                   # W x 4: landed fp16 units
    VF = VL + 4 * W                           # 8: a source's fp32 units
    VT = VF + 8
    nv = VT + 4
    _prologue(A, ka, S, geo, nops)
    A(f"  v_lshlrev_b32 v{VO}, 4, v{V_TID}")
    A(f"  v_add_u32 v{VO + 1}, 4096, v{VO}")
    q = _sg(ka, "q")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {QB}")
    A(f"  s_add_u32 s{S.X}, s{q}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{q + 1}, 0")
    for k in range(2):
        A(f"  global_load_dwordx4 v[{VM + 4 * k}:{VM + 4 * k + 3}], v{VO + k}, s[{S.X}:{S.X + 1}]")
    A("  s_waitcnt vmcnt(0)")
    for j in range(4):                        # fp16 pairs (VM + 2 j, VM + 2 j + 1) -> VH + j
        A(f"  v_cvt_f16_f32 v{VT}, v{VM + 2 * j}")
        A(f"  v_cvt_f16_f32 v{VT + 1}, v{VM + 2 * j + 1}")
        A(f"  v_pack_b32_f16 v{VH + j}, v{VT}, v{VT + 1}")
    # push into each peer's landing [par][me][row] (fp16 rows)
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{me}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {MAXR}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.ROW}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {LB}")
    for d in range(W):
        land = _sg(ka, f"land{d}")
        A(f"  s_cmp_eq_u32 s{me}, {d}")
        A(f"  s_cbranch_scc1 .Lnopush{d}")
        A(f"  s_add_u32 s{S.X}, s{land}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{land + 1}, 0")
        A(f"  global_store_dwordx4 v{VO}, v[{VH}:{VH + 3}], s[{S.X}:{S.X + 1}] sc1")
        A(f".Lnopush{d}:")
    out = _sg(ka, "out")

    def unpack_store(src_regs, sbase):
        # 4 dwords of fp16 pairs -> 8 fp32 (units t and t + 256) -> out row of that source
        for j in range(4):
            A(f"  v_cvt_f32_f16 v{VF + 2 * j}, v{src_regs + j}")
            A(f"  v_lshrrev_b32 v{VT}, 16, v{src_regs + j}")
            A(f"  v_cvt_f32_f16 v{VF + 2 * j + 1}, v{VT}")
        for k in range(2):
            A(f"  global_store_dwordx4 v{VO + k}, v[{VF + 4 * k}:{VF + 4 * k + 3}], {sbase}")

    # mine (through the same rounding) into out[row][me]
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {W * QB}")
    A(f"  s_mul_i32 s{S.T + 3}, s{me}, {QB}")
    A(f"  s_add_u32 s{S.T + 1}, s{S.T + 1}, s{S.T + 3}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    unpack_store(VH, f"s[{S.X}:{S.X + 1}]")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    _flags_and_poll(A, ka, S, geo, VT)
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W * MAXR * LB}")
    A(f"  s_mul_i32 s{S.T + 3}, s{S.ROW}, {LB}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.T + 3}")                  # [par][0][row]
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lld{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        A(f"  global_load_dwordx4 v[{VL + 4 * src}:{VL + 4 * src + 3}], v{VO}, s[{S.X}:{S.X + 1}] sc1")
        A(f".Lld{src}:")
        A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, {MAXR * LB}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {W * QB}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lst{src}")
        unpack_store(VL + 4 * src, f"s[{S.X}:{S.X + 1}]")
        A(f".Lst{src}:")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {QB}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
    _epilogue(A, S, geo, VT)
    return kernel_source(name, c, ka, lds=16, vgprs=nv, agprs=0, sgprs=S.n, block=256)


def source_cb(geo, name="dcp_cb", q8=False, p8=False):
    """thread t: 16 B units u = t + 256 k (k < H D / 2048) of an H-head slice of D-wide vectors (8 bf16 of head
    (t >> log2(D / 8)) + k 2048 / D); threads 0 .. H / 4 - 1 also push the slice's H LSE (16 B each). D 512: the
    attention partials; D 256: partials already through W_UV. q8 (H D = 2048, one unit a thread): the bf16 row also
    quantized for o_proj, vLLM's dynamic 1 x 128 rule (aiter's: scale = max(amax, FLT_MIN) / 448, RNE fp8 of
    x / scale, saturated): xq [row][H D] fp8, xs [row][H D / 128] f32; a 128-block = the 16 lanes of a row.
    p8 (same geometry): the partials go to the peers as fp8 (the same rule per 128-block, scales after the payload,
    then the LSE): half the link bytes; landed slices are dequantized to bf16 before the merge (own: bf16)"""
    W, H, CB, CSLOT, D = geo.W, geo.H, geo.CB, geo.CSLOT, geo.D
    KU = H * D // 2048                        # units per thread per slice
    HS = (D // 8).bit_length() - 1            # unit -> head: t >> HS
    HPK = 2048 // D                           # heads per k
    PR = W * CB                               # part row bytes
    LR = W * H * 4                            # lse row bytes
    c = []
    A = c.append
    nops = _nops(A)
    ka = geo.KCQ if q8 else geo.KC
    assert not (q8 or p8) or KU == 1
    PB = H * D                                # p8: fp8 payload bytes, then H D / 128 scales
    LOFF = PB + H * D // 128 * 4 if p8 else CB    # the LSE's offset in a landing slot
    assert LOFF % 16 == 0 and LOFF + 4 * H <= geo.CSLOT
    S = _S(ka)
    me = _sg(ka, "me")
    part, lse, out = _sg(ka, "part"), _sg(ka, "lse"), _sg(ka, "out")
    VO = 4                                    # KU unit offsets 16 u
    VS = _al(VO + KU)                         # W x KU x 4: the slices for each destination (pushed), then landed
    VLS = VS + 4 * KU * W                     # W x KU: lse_s of my heads (t >> 6) + 4 k
    VLP = _al(VLS + W * KU)                   # W x 4: this thread's LSE unit (threads < H / 4) per destination
    VA = VLP + 4 * W                          # 8 f32 accumulators
    VT = VA + 8                               # 6 temps (VT + 2 .. 5: a store tuple)
    VMX, VWS = VT + 6, VT + 7                 # max, weight sum
    VW = VT + 8                               # W weights
    VH = VW + W                               # lse byte offset of head (t >> 6): 4 (t >> 6)
    VP8 = _al(VH + 1)                         # p8: the 16 B store tuple
    nv = VP8 + 4
    def quant8(src4, floor=0x2edbe6ff):
        # 4 dwords of bf16 pairs (a lane's 8 values) -> VA + 6, VA + 7 fp8, the 16-lane block's dequant scale in VA + 5
        ax, tl, th, ay, iv, sc = VA, VA + 1, VA + 2, VA + 3, VA + 4, VA + 5
        A(f"  v_and_b32 v{ax}, 0x7fff7fff, v{src4}")
        for d in range(1, 4):
            A(f"  v_and_b32 v{tl}, 0x7fff7fff, v{src4 + d}")
            A(f"  v_pk_max_u16 v{ax}, v{ax}, v{tl}")
        A(f"  v_lshlrev_b32 v{tl}, 16, v{ax}")
        A(f"  v_and_b32 v{th}, 0xffff0000, v{ax}")
        A(f"  v_max_f32 v{ax}, v{tl}, v{th}")
        for n in (8, 4, 2, 1):
            nops(2)
            A(f"  v_max_f32_dpp v{ax}, v{ax}, v{ax} row_ror:{n} row_mask:0xf bank_mask:0xf")
        nops(2)
        A(f"  v_max_f32 v{ax}, {floor:#x}, v{ax}")      # (p8: 1e-30: FLT_MIN / 448 is a denormal, 1 / it inf, 0 x inf NaN)
        A(f"  v_mul_f32 v{sc}, 0x3b124925, v{ax}")
        A(f"  v_rcp_f32 v{ay}, v{sc}")
        nops(1)
        A(f"  v_fma_f32 v{tl}, -v{sc}, v{ay}, 1.0")
        A(f"  v_fma_f32 v{iv}, v{tl}, v{ay}, v{ay}")
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")
        nops(2)
        for e in range(4):
            A(f"  v_lshlrev_b32 v{tl}, 16, v{src4 + e}")
            A(f"  v_and_b32 v{th}, 0xffff0000, v{src4 + e}")
            A(f"  v_mul_f32 v{tl}, v{tl}, v{iv}")
            A(f"  v_mul_f32 v{th}, v{th}, v{iv}")
            A(f"  v_cvt_pk_fp8_f32 v{VA + 6 + e // 2}, v{tl}, v{th}" + (" op_sel:[0,0,1]" if e % 2 else ""))
        nops(2)
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0")

    _prologue(A, ka, S, geo, nops)
    for k in range(KU):
        A(f"  v_lshlrev_b32 v{VO + k}, 4, v{V_TID}")
        if k:
            A(f"  v_add_u32 v{VO + k}, {4096 * k}, v{VO + k}")
    A(f"  v_cmp_gt_u32 s[{S.M}:{S.M + 1}], {H // 4}, v{V_TID}")         # threads < H / 4: LSE units
    # load every destination's slice: part + row PR + d CB + 16 u; LSE unit: lse + row LR + d 4 H + 16 t
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {PR}")
    A(f"  s_add_u32 s{S.X}, s{part}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{part + 1}, 0")
    for d in range(W):
        for k in range(KU):
            r = VS + 4 * KU * d + 4 * k
            A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{VO + k}, s[{S.X}:{S.X + 1}]")
        if d < W - 1:
            A(f"  s_add_u32 s{S.X}, s{S.X}, {CB}")
            A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {LR}")
    A(f"  s_add_u32 s{S.X}, s{lse}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{lse + 1}, 0")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
    for d in range(W):
        A(f"  global_load_dwordx4 v[{VLP + 4 * d}:{VLP + 4 * d + 3}], v{VO}, s[{S.X}:{S.X + 1}] offset:{4 * H * d}")
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A("  s_waitcnt vmcnt(0)")
    if p8:
        A(f"  v_lshrrev_b32 v{VT + 2}, 1, v{VO}")                       # 8 t: the lane's fp8 bytes
        A(f"  v_lshrrev_b32 v{VT + 3}, 4, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VT + 3}, 2, v{VT + 3}")
        A(f"  v_add_u32 v{VT + 3}, {PB}, v{VT + 3}")                    # PB + 4 (t / 16): its block's scale
        A(f"  v_and_b32 v{VT + 4}, 1, v{V_TID}")
        A(f"  v_cmp_eq_u32 s[{S.T + 4}:{S.T + 5}], 0, v{VT + 4}")      # even lanes: the 16 B stores
        A(f"  v_lshrrev_b32 v{VT + 3}, 6, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VT + 3}, 4, v{VT + 3}")
        A(f"  v_add_u32 v{VT + 3}, {PB}, v{VT + 3}")                    # PB + 16 wave: the wave's 4 scales
    # push slice d (+ its LSE) into peer d's landing [par][me][row]
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{me}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {MAXR}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.ROW}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {CSLOT}")
    for d in range(W):
        land = _sg(ka, f"land{d}")
        A(f"  s_cmp_eq_u32 s{me}, {d}")
        A(f"  s_cbranch_scc1 .Lnopush{d}")
        A(f"  s_add_u32 s{S.X}, s{land}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{land + 1}, 0")
        if p8 and not CB8_S16:
            quant8(VS + 4 * KU * d, 0x0da24260)
            A(f"  global_store_dwordx2 v{VT + 2}, v[{VA + 6}:{VA + 7}], s[{S.X}:{S.X + 1}] sc1")
            A(f"  v_and_b32 v{VP8}, 15, v{V_TID}")
            A(f"  v_cmp_eq_u32 vcc, 0, v{VP8}")
            A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
            A(f"  v_lshrrev_b32 v{VP8}, 4, v{V_TID}")
            A(f"  v_lshlrev_b32 v{VP8}, 2, v{VP8}")
            A(f"  v_add_u32 v{VP8}, {PB}, v{VP8}")
            A(f"  global_store_dword v{VP8}, v{VA + 5}, s[{S.X}:{S.X + 1}] sc1")
            A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
        elif p8:
            # 16 B stores (8 B a lane + 4 B scales were slower): an even lane takes its odd neighbour's 8 fp8 bytes
            # (contiguous: 8 t), the wave's 4 block scales go as one 16 B store
            quant8(VS + 4 * KU * d, 0x0da24260)
            nops(2)
            A(f"  v_mov_b32 v{VP8}, v{VA + 6}")
            A(f"  v_mov_b32 v{VP8 + 1}, v{VA + 7}")
            A(f"  v_mov_b32_dpp v{VP8 + 2}, v{VA + 6} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
            A(f"  v_mov_b32_dpp v{VP8 + 3}, v{VA + 7} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
            A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.T + 4}:{S.T + 5}]")      # even lanes
            A(f"  global_store_dwordx4 v{VT + 2}, v[{VP8}:{VP8 + 3}], s[{S.X}:{S.X + 1}] sc1")
            A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
            nops(2)
            sr = (S.T + 6, S.T + 7, S.PAR + 1, S.POLL + 1)      # (PAR + 1, POLL + 1: unused in _S's layout)
            for i in range(4):
                A(f"  v_readlane_b32 s{sr[i]}, v{VA + 5}, {16 * i}")
            nops(5)
            for i in range(4):
                A(f"  v_mov_b32 v{VP8 + i}, s{sr[i]}")
            nops(1)
            A(f"  s_mov_b64 s[{S.T + 6}:{S.T + 7}], exec")
            A("  s_mov_b64 exec, 1")
            A(f"  global_store_dwordx4 v{VT + 3}, v[{VP8}:{VP8 + 3}], s[{S.X}:{S.X + 1}] sc1")
            A(f"  s_mov_b64 exec, s[{S.T + 6}:{S.T + 7}]")
        else:
            for k in range(KU):
                r = VS + 4 * KU * d + 4 * k
                A(f"  global_store_dwordx4 v{VO + k}, v[{r}:{r + 3}], s[{S.X}:{S.X + 1}] sc1")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {LOFF}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
        A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
        A(f"  global_store_dwordx4 v{VO}, v[{VLP + 4 * d}:{VLP + 4 * d + 3}], s[{S.X}:{S.X + 1}] sc1")
        A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
        A(f".Lnopush{d}:")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    _flags_and_poll(A, ka, S, geo, VT)
    # landed slices (src != me) -> VS + 4 KU src (my own slice for me stays: it was loaded as destination me);
    # lse_s of my heads: landed at CB + 4 h, mine from lse + row LR + 4 H me + 4 h
    A(f"  v_lshrrev_b32 v{VH}, {HS}, v{V_TID}")                           # head of unit k = (t >> HS) + HPK k
    A(f"  v_lshlrev_b32 v{VH}, 2, v{VH}")                                 # x 4 B
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W * MAXR * CSLOT}")
    A(f"  s_mul_i32 s{S.T + 3}, s{S.ROW}, {CSLOT}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.T + 3}")                  # [par][0][row]
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lmine{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        if p8:                                # fp8 (2 dwords) into the unit's first half, its scale into the third
            r = VS + 4 * KU * src
            A(f"  v_lshrrev_b32 v{VT}, 1, v{VO}")
            A(f"  global_load_dwordx2 v[{r}:{r + 1}], v{VT}, s[{S.X}:{S.X + 1}] sc1")
            A(f"  v_lshrrev_b32 v{VT}, 4, v{V_TID}")
            A(f"  v_lshlrev_b32 v{VT}, 2, v{VT}")
            A(f"  global_load_dword v{r + 2}, v{VT}, s[{S.X}:{S.X + 1}] offset:{PB} sc1")
        else:
            for k in range(KU):
                r = VS + 4 * KU * src + 4 * k
                A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{VO + k}, s[{S.X}:{S.X + 1}] sc1")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {LOFF}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
        for k in range(KU):
            A(f"  global_load_dword v{VLS + KU * src + k}, v{VH}, s[{S.X}:{S.X + 1}] offset:{4 * HPK * k} sc1")
        A(f"  s_branch .Lsrc{src}")
        A(f".Lmine{src}:")
        # my own slice is destination me's (already in VS + 4 KU me); my LSE from the lse tensor
        A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {LR}")
        A(f"  s_mul_i32 s{S.T + 3}, s{me}, {4 * H}")
        A(f"  s_add_u32 s{S.T + 1}, s{S.T + 1}, s{S.T + 3}")
        A(f"  s_add_u32 s{S.X}, s{lse}, s{S.T + 1}")
        A(f"  s_addc_u32 s{S.X + 1}, s{lse + 1}, 0")
        for k in range(KU):
            A(f"  global_load_dword v{VLS + KU * src + k}, v{VH}, s[{S.X}:{S.X + 1}] offset:{4 * HPK * k}")
        A(f".Lsrc{src}:")
        A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, {MAXR * CSLOT}")
    A("  s_waitcnt vmcnt(0)")
    if p8:
        # the landed fp8 slices -> bf16 pairs in place (VS + 4 src: fp8 in .. + 1, scale in .. + 2); mine stays bf16
        for src in range(W):
            r = VS + 4 * KU * src
            A(f"  s_cmp_eq_u32 s{me}, {src}")
            A(f"  s_cbranch_scc1 .Ldq{src}")
            for e in range(4):            # fp8 pair e (bytes 2 e, 2 e + 1) -> 2 f32 -> x scale -> bf16 pair
                if e % 2:                     # (the high word shifted down: op_sel doesn't assemble, SDWA gave NaN)
                    A(f"  v_lshrrev_b32 v{VA + 6}, 16, v{r + e // 2}")
                    A(f"  v_cvt_pk_f32_fp8 v[{VA}:{VA + 1}], v{VA + 6}")
                else:
                    A(f"  v_cvt_pk_f32_fp8 v[{VA}:{VA + 1}], v{r + e // 2}")
                A(f"  v_mul_f32 v{VA + 2 + 2 * (e % 2)}, v{VA}, v{r + 2}")
                A(f"  v_mul_f32 v{VA + 3 + 2 * (e % 2)}, v{VA + 1}, v{r + 2}")
                if e % 2:
                    A(f"  v_cvt_pk_bf16_f32 v{VT + e - 1}, v{VA + 2}, v{VA + 3}")
                    A(f"  v_cvt_pk_bf16_f32 v{VT + e}, v{VA + 4}, v{VA + 5}")
            for e in range(4):
                A(f"  v_mov_b32 v{r + e}, v{VT + e}")
            A(f".Ldq{src}:")
    # merge per unit k (head (t >> HS) + HPK k): M = max(max_s lse_s, -1e30), w_s = 2^((lse_s - M) log2 e), rank order
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {CB}")                           # out row: H x D bf16
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    for k in range(KU):
        A(f"  v_mov_b32 v{VMX}, 0xf149f2ca")                                  # -1e30
        for s in range(W):
            A(f"  v_max_f32 v{VMX}, v{VMX}, v{VLS + KU * s + k}")
        A(f"  v_mov_b32 v{VWS}, 0")
        for s in range(W):
            A(f"  v_sub_f32 v{VW + s}, v{VLS + KU * s + k}, v{VMX}")
            A(f"  v_mul_f32 v{VW + s}, {LOG2E:#x}, v{VW + s}")
            A(f"  v_exp_f32 v{VW + s}, v{VW + s}")
        nops(1)
        for s in range(W):
            A(f"  v_add_f32 v{VWS}, v{VWS}, v{VW + s}")
        for e in range(8):
            A(f"  v_mov_b32 v{VA + e}, 0")
        for s in range(W):
            for j in range(4):
                x = VS + 4 * KU * s + 4 * k + j
                A(f"  v_lshlrev_b32 v{VT}, 16, v{x}")
                A(f"  v_and_b32 v{VT + 1}, 0xffff0000, v{x}")
                A(f"  v_fmac_f32 v{VA + 2 * j}, v{VW + s}, v{VT}")
                A(f"  v_fmac_f32 v{VA + 2 * j + 1}, v{VW + s}, v{VT + 1}")
        A(f"  v_max_f32 v{VWS}, 0x00800000, v{VWS}")
        A(f"  v_rcp_f32 v{VWS}, v{VWS}")
        nops(1)
        for j in range(4):
            A(f"  v_mul_f32 v{VA + 2 * j}, v{VA + 2 * j}, v{VWS}")
            A(f"  v_mul_f32 v{VA + 2 * j + 1}, v{VA + 2 * j + 1}, v{VWS}")
            A(f"  v_cvt_pk_bf16_f32 v{VT + 2 + j}, v{VA + 2 * j}, v{VA + 2 * j + 1}")
        A(f"  global_store_dwordx4 v{VO + k}, v[{VT + 2}:{VT + 5}], s[{S.X}:{S.X + 1}]")
    if q8:
        # the 8 bf16 just stored (VT + 2 .. 5): amax over the 16 lanes of the 128-block (DPP rotations in a row)
        ax, tl, th, ay, iv, sc = VA, VA + 1, VA + 2, VA + 3, VA + 4, VA + 5
        A(f"  v_and_b32 v{ax}, 0x7fff7fff, v{VT + 2}")
        for d in range(1, 4):
            A(f"  v_and_b32 v{tl}, 0x7fff7fff, v{VT + 2 + d}")
            A(f"  v_pk_max_u16 v{ax}, v{ax}, v{tl}")
        A(f"  v_lshlrev_b32 v{tl}, 16, v{ax}")
        A(f"  v_and_b32 v{th}, 0xffff0000, v{ax}")
        A(f"  v_max_f32 v{ax}, v{tl}, v{th}")
        for n in (8, 4, 2, 1):
            nops(2)
            A(f"  v_max_f32_dpp v{ax}, v{ax}, v{ax} row_ror:{n} row_mask:0xf bank_mask:0xf")
        nops(2)
        A(f"  v_max_f32 v{ax}, 0x2edbe6ff, v{ax}")                        # 1e-10 (vLLM's eps; FLT_MIN: 0 x inf NaN)
        A(f"  v_mul_f32 v{sc}, 0x3b124925, v{ax}")                       # x 1 / 448: the dequant scale
        A(f"  v_rcp_f32 v{ay}, v{sc}")
        nops(1)
        A(f"  v_fma_f32 v{tl}, -v{sc}, v{ay}, 1.0")
        A(f"  v_fma_f32 v{iv}, v{tl}, v{ay}, v{ay}")
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")      # fp8 conversions saturate
        nops(2)
        for e in range(4):
            src = VT + 2 + e
            A(f"  v_lshlrev_b32 v{tl}, 16, v{src}")
            A(f"  v_and_b32 v{th}, 0xffff0000, v{src}")
            A(f"  v_mul_f32 v{tl}, v{tl}, v{iv}")
            A(f"  v_mul_f32 v{th}, v{th}, v{iv}")
            A(f"  v_cvt_pk_fp8_f32 v{VA + 6 + e // 2}, v{tl}, v{th}" + (" op_sel:[0,0,1]" if e % 2 else ""))
        nops(2)
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0")
        xq, xs = _sg(ka, "xq"), _sg(ka, "xs")
        A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {H * D}")
        A(f"  s_add_u32 s{S.T + 2}, s{xq}, s{S.T + 1}")
        A(f"  s_addc_u32 s{S.T + 3}, s{xq + 1}, 0")
        A(f"  v_lshlrev_b32 v{tl}, 3, v{V_TID}")                           # 8 t
        A(f"  global_store_dwordx2 v{tl}, v[{VA + 6}:{VA + 7}], s[{S.T + 2}:{S.T + 3}]")
        A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {H * D // 128 * 4}")
        A(f"  s_add_u32 s{S.T + 2}, s{xs}, s{S.T + 1}")
        A(f"  s_addc_u32 s{S.T + 3}, s{xs + 1}, 0")
        A(f"  v_and_b32 v{th}, 15, v{V_TID}")
        A(f"  v_cmp_eq_u32 vcc, 0, v{th}")
        A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
        A(f"  v_lshrrev_b32 v{tl}, 2, v{V_TID}")                           # (t / 16) x 4
        A(f"  global_store_dword v{tl}, v{sc}, s[{S.T + 2}:{S.T + 3}]")
        A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    _epilogue(A, S, geo, VT)
    return kernel_source(name, c, ka, lds=16, vgprs=nv, agprs=0, sgprs=S.n, block=256)


# ---------------------------------------------------------------- v2: the payload is the ready mark
# The landings hold SENT in every dword until a peer's push lands; a sender rewrites any payload dword equal to SENT
# to 0 (four fp8 -0.0 -> +0.0; bf16 / fp32: a ~1e-38 value -> 0); the reader polls its units until none is SENT,
# uses them, then stores SENT back (system scope: nothing left in L2 to overwrite a later remote push). No store-ack
# wait, no flags: one one-way latency. Reuse by seq parity per collective (every call receives from every peer, so a
# peer reaches the next same-parity call only after this rank reset the slot: its reset stores end with its kernel).
SENT = 0x80808080
VER = int(os.environ.get("GLM_DCOMM_VER", "2"))     # 2: the v2 protocol for calls of <= V2_MAX rows
CB8_S16 = os.environ.get("GLM_DCP_CB8_S16", "1") == "1"   # the fp8 slices as 16 B stores (0: 8 B + 4 B)
CB8 = os.environ.get("GLM_DCP_CB8", "1") == "1"     # the combine's partials in fp8 on the links (q8 rows)
SG16 = os.environ.get("GLM_DCP_SG16", "1") == "1"   # the score all-gather in fp16 on the links (v1 rows)
V2_MAX = int(os.environ.get("GLM_DCOMM_V2_MAX", "16"))   # above: v1 (v2's SENT checks + resets cost more at many
# rows; 16: 17-32 rows on v1 take the quantized combine and the fp16 scores, c8 -0.19 ms)
# FUSE: build the fqp.py / cbr kernels
FUSE = os.environ.get("GLM_DCP_FQP", "0") == "1" or os.environ.get("GLM_DCP_FUSE_BUILD", "0") == "1"


def _f32(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _poll2(A, S, label_ok, err_v):
    """after the landed loads + the SENT checks OR-ed into s[T+6:T+7]: retry / timeout (err[row] = seq)"""
    A(f"  s_cmp_eq_u64 s[{S.T + 6}:{S.T + 7}], 0")
    A(f"  s_cbranch_scc1 {label_ok}")
    if POLLS:
        A(f"  s_sub_u32 s{S.POLL}, s{S.POLL}, 1")
        A(f"  s_cmp_eq_u32 s{S.POLL}, 0")
        A("  s_cbranch_scc1 .Ltimeout2")
    A("  s_sleep 0")
    A("  s_branch .Lpoll2")
    A(".Ltimeout2:")
    A(f"  v_mov_b32 v{err_v}, s{S.SEQ}")
    A(f"  s_lshl_b32 s{S.T + 3}, s{S.ROW}, 2")
    A(f"  v_mov_b32 v{err_v + 1}, s{S.T + 3}")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
    A(f"  global_store_dword v{err_v + 1}, v{err_v}, s[{S.FSELF}:{S.FSELF + 1}] offset:0")  # (patched below)
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A(f"  s_branch {label_ok}")


def _chk(A, S, regs):
    """s[T+6:T+7] |= lanes where any of regs == SENT (exec-masked lanes count as clean)"""
    for x in regs:
        A(f"  v_cmp_eq_u32 vcc, s{S.T + 4}, v{x}")
        A(f"  s_or_b64 s[{S.T + 6}:{S.T + 7}], s[{S.T + 6}:{S.T + 7}], vcc")


def _clean(A, S, regs, vz):
    for x in regs:
        A(f"  v_cmp_eq_u32 vcc, s{S.T + 4}, v{x}")
        A(f"  v_cndmask_b32 v{x}, v{x}, v{vz}, vcc")


def _err_fix(c, geo):
    """the timeout's store goes to err[row]: flags + ERR_OFF + 4 row (global offsets are 13-bit: via the address)"""
    out = []
    for line in c:
        if line.endswith("offset:0") and "global_store_dword" in line:
            v = line.split()[1].rstrip(",")
            out.append(f"  v_add_u32 {v}, {geo.ERR_OFF}, {v}")
            out.append(line[: -len(" offset:0")])
        else:
            out.append(line)
    return out


def source_qg2(geo, name="dcp_qg2", QB=None):
    """v2 of source_qg (same units, same layouts)"""
    QB = geo.QB if QB is None else QB
    W = geo.W
    NU = QB // 16
    KU = (NU + 255) // 256
    assert QB % 16 == 0 and KU <= 6
    last = NU - 256 * (KU - 1)
    c = []
    A = c.append
    nops = _nops(A)
    ka = geo.KQ
    S = _S(ka)
    me = _sg(ka, "me")
    VO = 4
    VM = _al(VO + KU)
    VL = VM + 4 * KU
    VSN = VL + 4 * KU * W                     # 4: SENT (the reset tuple)
    VZ = VSN + 4
    VT = VZ + 1
    nv = VT + 4
    _prologue(A, ka, S, geo, nops, wait_seq=False)
    for k in range(KU):
        A(f"  v_lshlrev_b32 v{VO + k}, 4, v{V_TID}")
        if k:
            A(f"  v_add_u32 v{VO + k}, {4096 * k}, v{VO + k}")
    A(f"  s_mov_b32 s{S.T + 5}, {last}")
    A(f"  v_cmp_gt_u32 s[{S.M}:{S.M + 1}], s{S.T + 5}, v{V_TID}")
    A(f"  s_mov_b32 s{S.T + 4}, {SENT:#x}")
    for i in range(4):
        A(f"  v_mov_b32 v{VSN + i}, s{S.T + 4}")
    A(f"  v_mov_b32 v{VZ}, 0")
    q = _sg(ka, "q")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {QB}")
    A(f"  s_add_u32 s{S.X}, s{q}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{q + 1}, 0")

    def units(op, regs, sbase, extra="", same=False, body=None):
        for k in range(KU):
            masked = k == KU - 1 and last < 256
            if masked:
                A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
            r = regs if same else regs + 4 * k
            if op == "load":
                A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{VO + k}, {sbase} {extra}")
            elif op == "store":
                A(f"  global_store_dwordx4 v{VO + k}, v[{r}:{r + 3}], {sbase} {extra}")
            else:
                body(r)
            if masked:
                A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")

    units("load", VM, f"s[{S.X}:{S.X + 1}]")
    _seq_tail(A, S)
    A("  s_waitcnt vmcnt(0)")
    units("op", VM, "", body=lambda r: _clean(A, S, range(r, r + 4), VZ))
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{me}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {MAXR}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.ROW}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {QB}")
    for d in range(W):
        land = _sg(ka, f"land{d}")
        A(f"  s_cmp_eq_u32 s{me}, {d}")
        A(f"  s_cbranch_scc1 .Lnopush{d}")
        A(f"  s_add_u32 s{S.X}, s{land}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{land + 1}, 0")
        units("store", VM, f"s[{S.X}:{S.X + 1}]", "sc1")
        A(f".Lnopush{d}:")
    out = _sg(ka, "out")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {W * QB}")
    A(f"  s_mul_i32 s{S.T + 3}, s{me}, {QB}")
    A(f"  s_add_u32 s{S.T + 1}, s{S.T + 1}, s{S.T + 3}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    units("store", VM, f"s[{S.X}:{S.X + 1}]")
    # poll my landing [par][src][row] until no unit holds SENT
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W * MAXR * QB}")
    A(f"  s_mul_i32 s{S.T + 3}, s{S.ROW}, {QB}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.T + 3}")                  # [par][0][row]
    A(f"  s_mov_b32 s{S.POLL}, {POLLS}")
    A(".Lpoll2:")
    A(f"  s_mov_b32 s{S.T + 3}, s{S.T + 2}")
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lld{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 3}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        units("load", VL + 4 * KU * src, f"s[{S.X}:{S.X + 1}]", "sc1")
        A(f".Lld{src}:")
        A(f"  s_add_u32 s{S.T + 3}, s{S.T + 3}, {MAXR * QB}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b64 s[{S.T + 6}:{S.T + 7}], 0")
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lck{src}")
        units("op", VL + 4 * KU * src, "", body=lambda r: _chk(A, S, range(r, r + 4)))
        A(f".Lck{src}:")
    _poll2(A, S, ".Lgot2", VT)
    A(".Lgot2:")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {W * QB}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lst{src}")
        units("store", VL + 4 * KU * src, f"s[{S.X}:{S.X + 1}]")
        A(f".Lst{src}:")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {QB}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
    # reset the landed slots to SENT
    A(f"  s_mov_b32 s{S.T + 3}, s{S.T + 2}")
    for src in range(W):
        A(f"  s_cmp_eq_u32 s{me}, {src}")
        A(f"  s_cbranch_scc1 .Lrs{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 3}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        units("store", VSN, f"s[{S.X}:{S.X + 1}]", "sc0 sc1", same=True)
        A(f".Lrs{src}:")
        A(f"  s_add_u32 s{S.T + 3}, s{S.T + 3}, {MAXR * QB}")
    _epilogue(A, S, geo, VT)
    return kernel_source(name, _err_fix(c, geo), ka, lds=16, vgprs=nv, agprs=0, sgprs=S.n, block=256)


def source_cb2(geo, name="dcp_cb2", recv=False):
    """v2 of source_cb (same units, layouts and merge). recv: the merge half only: every source's slice + LSE
    (own included) was pushed into this rank's landing by dsm's epilogue (dsm push mode)"""
    W, H, CB, CSLOT, D = geo.W, geo.H, geo.CB, geo.CSLOT, geo.D
    KU = H * D // 2048
    HS = (D // 8).bit_length() - 1
    HPK = 2048 // D
    PR = W * CB
    LR = W * H * 4
    c = []
    A = c.append
    nops = _nops(A)
    ka = geo.KC
    S = _S(ka)
    me = _sg(ka, "me")
    part, lse, out = _sg(ka, "part"), _sg(ka, "lse"), _sg(ka, "out")
    VO = 4
    VS = _al(VO + KU)
    VLS = VS + 4 * KU * W
    VLP = _al(VLS + W * KU)
    VA = VLP + 4 * W
    VT = VA + 8
    VMX, VWS = VT + 6, VT + 7
    VW = VT + 8
    VH = VW + W
    VSN = _al(VH + 1)
    VZ = VSN + 4
    nv = VZ + 1
    _prologue(A, ka, S, geo, nops, wait_seq=False)
    for k in range(KU):
        A(f"  v_lshlrev_b32 v{VO + k}, 4, v{V_TID}")
        if k:
            A(f"  v_add_u32 v{VO + k}, {4096 * k}, v{VO + k}")
    A(f"  v_cmp_gt_u32 s[{S.M}:{S.M + 1}], {H // 4}, v{V_TID}")
    A(f"  s_mov_b32 s{S.T + 4}, {SENT:#x}")
    for i in range(4):
        A(f"  v_mov_b32 v{VSN + i}, s{S.T + 4}")
    A(f"  v_mov_b32 v{VZ}, 0")
    if not recv:
        A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {PR}")
        A(f"  s_add_u32 s{S.X}, s{part}, s{S.T + 1}")
        A(f"  s_addc_u32 s{S.X + 1}, s{part + 1}, 0")
        for d in range(W):
            for k in range(KU):
                r = VS + 4 * KU * d + 4 * k
                A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{VO + k}, s[{S.X}:{S.X + 1}]")
            if d < W - 1:
                A(f"  s_add_u32 s{S.X}, s{S.X}, {CB}")
                A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
    if recv:
        _seq_tail(A, S)
        A(f"  v_lshrrev_b32 v{VH}, {HS}, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VH}, 2, v{VH}")
    else:
        A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {LR}")
        A(f"  s_add_u32 s{S.X}, s{lse}, s{S.T + 1}")
        A(f"  s_addc_u32 s{S.X + 1}, s{lse + 1}, 0")
        A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
        for d in range(W):
            A(f"  global_load_dwordx4 v[{VLP + 4 * d}:{VLP + 4 * d + 3}], v{VO}, s[{S.X}:{S.X + 1}] offset:{4 * H * d}")
        A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
        _seq_tail(A, S)
        A("  s_waitcnt vmcnt(0)")
        _clean(A, S, range(VS, VS + 4 * KU * W), VZ)
        A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
        _clean(A, S, range(VLP, VLP + 4 * W), VZ)
        A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
        A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W}")
        A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{me}")
        A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {MAXR}")
        A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.ROW}")
        A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {CSLOT}")
        for d in range(W):
            land = _sg(ka, f"land{d}")
            A(f"  s_cmp_eq_u32 s{me}, {d}")
            A(f"  s_cbranch_scc1 .Lnopush{d}")
            A(f"  s_add_u32 s{S.X}, s{land}, s{S.T + 2}")
            A(f"  s_addc_u32 s{S.X + 1}, s{land + 1}, 0")
            for k in range(KU):
                r = VS + 4 * KU * d + 4 * k
                A(f"  global_store_dwordx4 v{VO + k}, v[{r}:{r + 3}], s[{S.X}:{S.X + 1}] sc1")
            A(f"  s_add_u32 s{S.X}, s{S.X}, {CB}")
            A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
            A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
            A(f"  global_store_dwordx4 v{VO}, v[{VLP + 4 * d}:{VLP + 4 * d + 3}], s[{S.X}:{S.X + 1}] sc1")
            A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
            A(f".Lnopush{d}:")
        A(f"  v_lshrrev_b32 v{VH}, {HS}, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VH}, 2, v{VH}")
        # my own LSE from the lse tensor (my own slice is destination me's, already in VS + 4 KU me)
        A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {LR}")
        A(f"  s_mul_i32 s{S.T + 3}, s{me}, {4 * H}")
        A(f"  s_add_u32 s{S.T + 1}, s{S.T + 1}, s{S.T + 3}")
        A(f"  s_add_u32 s{S.X}, s{lse}, s{S.T + 1}")
        A(f"  s_addc_u32 s{S.X + 1}, s{lse + 1}, 0")
        for src in range(W):
            A(f"  s_cmp_eq_u32 s{me}, {src}")
            A(f"  s_cbranch_scc0 .Lnml{src}")
            for k in range(KU):
                A(f"  global_load_dword v{VLS + KU * src + k}, v{VH}, s[{S.X}:{S.X + 1}] offset:{4 * HPK * k}")
            A(f".Lnml{src}:")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W * MAXR * CSLOT}")
    A(f"  s_mul_i32 s{S.T + 3}, s{S.ROW}, {CSLOT}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.T + 3}")                  # [par][0][row]
    A(f"  s_mov_b32 s{S.POLL}, {POLLS}")
    A(".Lpoll2:")
    A(f"  s_mov_b32 s{S.T + 3}, s{S.T + 2}")
    for src in range(W):
        if not recv:
            A(f"  s_cmp_eq_u32 s{me}, {src}")
            A(f"  s_cbranch_scc1 .Lld{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 3}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        for k in range(KU):
            r = VS + 4 * KU * src + 4 * k
            A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{VO + k}, s[{S.X}:{S.X + 1}] sc1")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {CB}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
        for k in range(KU):
            A(f"  global_load_dword v{VLS + KU * src + k}, v{VH}, s[{S.X}:{S.X + 1}] offset:{4 * HPK * k} sc1")
        A(f".Lld{src}:")
        A(f"  s_add_u32 s{S.T + 3}, s{S.T + 3}, {MAXR * CSLOT}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b64 s[{S.T + 6}:{S.T + 7}], 0")
    for src in range(W):
        if not recv:
            A(f"  s_cmp_eq_u32 s{me}, {src}")
            A(f"  s_cbranch_scc1 .Lck{src}")
        _chk(A, S, list(range(VS + 4 * KU * src, VS + 4 * KU * (src + 1))) + [VLS + KU * src + k for k in range(KU)])
        A(f".Lck{src}:")
    _poll2(A, S, ".Lgot2", VT)
    A(".Lgot2:")
    A(f"  s_mul_i32 s{S.T + 1}, s{S.ROW}, {CB}")
    A(f"  s_add_u32 s{S.X}, s{out}, s{S.T + 1}")
    A(f"  s_addc_u32 s{S.X + 1}, s{out + 1}, 0")
    for k in range(KU):
        A(f"  v_mov_b32 v{VMX}, 0xf149f2ca")
        for s_ in range(W):
            A(f"  v_max_f32 v{VMX}, v{VMX}, v{VLS + KU * s_ + k}")
        A(f"  v_mov_b32 v{VWS}, 0")
        for s_ in range(W):
            A(f"  v_sub_f32 v{VW + s_}, v{VLS + KU * s_ + k}, v{VMX}")
            A(f"  v_mul_f32 v{VW + s_}, {LOG2E:#x}, v{VW + s_}")
            A(f"  v_exp_f32 v{VW + s_}, v{VW + s_}")
        nops(1)
        for s_ in range(W):
            A(f"  v_add_f32 v{VWS}, v{VWS}, v{VW + s_}")
        for e in range(8):
            A(f"  v_mov_b32 v{VA + e}, 0")
        for s_ in range(W):
            for j in range(4):
                x = VS + 4 * KU * s_ + 4 * k + j
                A(f"  v_lshlrev_b32 v{VT}, 16, v{x}")
                A(f"  v_and_b32 v{VT + 1}, 0xffff0000, v{x}")
                A(f"  v_fmac_f32 v{VA + 2 * j}, v{VW + s_}, v{VT}")
                A(f"  v_fmac_f32 v{VA + 2 * j + 1}, v{VW + s_}, v{VT + 1}")
        A(f"  v_max_f32 v{VWS}, 0x00800000, v{VWS}")
        A(f"  v_rcp_f32 v{VWS}, v{VWS}")
        nops(1)
        for j in range(4):
            A(f"  v_mul_f32 v{VA + 2 * j}, v{VA + 2 * j}, v{VWS}")
            A(f"  v_mul_f32 v{VA + 2 * j + 1}, v{VA + 2 * j + 1}, v{VWS}")
            A(f"  v_cvt_pk_bf16_f32 v{VT + 2 + j}, v{VA + 2 * j}, v{VA + 2 * j + 1}")
        A(f"  global_store_dwordx4 v{VO + k}, v[{VT + 2}:{VT + 5}], s[{S.X}:{S.X + 1}]")
    # reset the landed slots (slice units + LSE units) to SENT, after every wave has read the LSE units (threads < H / 4
    # reset them; each wave left its poll on its own lanes' data)
    A("  s_barrier")
    A(f"  s_mov_b32 s{S.T + 3}, s{S.T + 2}")
    for src in range(W):
        if not recv:
            A(f"  s_cmp_eq_u32 s{me}, {src}")
            A(f"  s_cbranch_scc1 .Lrs{src}")
        A(f"  s_add_u32 s{S.X}, s{S.LSELF}, s{S.T + 3}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.LSELF + 1}, 0")
        for k in range(KU):
            A(f"  global_store_dwordx4 v{VO + k}, v[{VSN}:{VSN + 3}], s[{S.X}:{S.X + 1}] sc0 sc1")
        A(f"  s_add_u32 s{S.X}, s{S.X}, {CB}")
        A(f"  s_addc_u32 s{S.X + 1}, s{S.X + 1}, 0")
        A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], s[{S.M}:{S.M + 1}]")
        A(f"  global_store_dwordx4 v{VO}, v[{VSN}:{VSN + 3}], s[{S.X}:{S.X + 1}] sc0 sc1")
        A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
        A(f".Lrs{src}:")
        A(f"  s_add_u32 s{S.T + 3}, s{S.T + 3}, {MAXR * CSLOT}")
    _epilogue(A, S, geo, VT)
    return kernel_source(name, _err_fix(c, geo), ka, lds=16, vgprs=nv, agprs=0, sgprs=S.n, block=256)


class DComm:
    def __init__(self, rank, cpu_group, world, heads):
        import torch
        from ..allreduce.arn import _hip, ipc_alloc

        g = self.geo = Geo(world, heads)
        W = self.W = world
        self.H = heads
        self.rank = rank
        g2 = self.geo256 = Geo(world, heads, 256) if heads * 256 % 2048 == 0 else None
        # one set of landings, flags (seq counters) and kernels per protocol: v1 always, v2 (its own: a v1 call leaves
        # data in a slot that v2 would read as landed) for calls of <= V2_MAX rows when VER == 2
        self.sets = []
        for ver in ((1, 2) if VER == 2 else (1,)):
            every = ipc_alloc(dict(ql=g.QLAND, qf=g.FLAGB, cl=g.CLAND, cf=g.FLAGB, sl=g.SLAND, sf=g.FLAGB), rank,
                              cpu_group, world)
            if ver == 2:                      # every v2 landing holds SENT before any push (own buffers; then barriers)
                for nm, sz in (("ql", g.QLAND), ("cl", g.CLAND), ("sl", g.SLAND)):
                    _hip().hipMemset(ctypes.c_void_p(every[nm][rank]), 0x80, sz)
                torch.cuda.synchronize()
            sq, sc = (source_qg2, source_cb2) if ver == 2 else (source_qg, source_cb)
            t = f"{ver}"
            st = dict(
                ps={**{f"land{d}": every["sl"][d] for d in range(W)}, **{f"flg{d}": every["sf"][d] for d in range(W)}},
                pq={**{f"land{d}": every["ql"][d] for d in range(W)}, **{f"flg{d}": every["qf"][d] for d in range(W)}},
                pc={**{f"land{d}": every["cl"][d] for d in range(W)}, **{f"flg{d}": every["cf"][d] for d in range(W)}},
                flags=(every["qf"][rank], every["cf"][rank], every["sf"][rank]),
                ks=Kernel(f"dcp_sg{t}", sq(g, f"dcp_sg{t}", SB), g.KQ),
                kq=Kernel(f"dcp_qg{t}", sq(g, f"dcp_qg{t}"), g.KQ),
                kc=Kernel(f"dcp_cb{t}", sc(g, f"dcp_cb{t}"), g.KC),
                kc256=Kernel(f"dcp_cbv{t}", sc(g2, f"dcp_cbv{t}"), g2.KC) if g2 else None)
            if ver == 2 and FUSE:                      # the merge half of cb2 (dsm push mode sends)
                st["kcr"] = Kernel("dcp_cbr2", source_cb2(g, "dcp_cbr2", recv=True), g.KC)
            self.sets.append(st)
        self.kc256 = self.sets[0]["kc256"]                 # (callers test it for the W_UV-first combine)
        self.ks16 = Kernel("dcp_sg16", source_sg16(g, "dcp_sg16"), g.KQ) if SG16 else None
        self.kc256q = None
        if g2 is not None and heads * 256 == 2048:         # (v1 rows: the quantized-output combine)
            nq = "dcp_cbvq1" + ("p8" if CB8 else "")
            self.kc256q = Kernel(nq, source_cb(g2, nq, q8=True, p8=CB8), g2.KCQ)
            self.xq = torch.empty((MAXR, 2048), dtype=torch.float8_e4m3fn, device="cuda")
            self.xs = torch.empty((MAXR, 16), dtype=torch.float32, device="cuda")
        self.flags_mine = tuple(p for st in self.sets for p in st["flags"])
        torch.distributed.barrier(group=cpu_group)

    def _set(self, r):
        return self.sets[1] if len(self.sets) > 1 and r <= V2_MAX else self.sets[0]

    def qg(self, q, out=None):
        import torch

        r = q.shape[0]
        assert q.shape[1:] == (self.H, 576) and q.element_size() == 1 and q.is_contiguous() and 1 <= r <= MAXR
        out = torch.empty((r, self.W * self.H, 576), dtype=q.dtype, device=q.device) if out is None else out
        st = self._set(r)
        st["kq"](r, 256, q=q, out=out, r=r, me=self.rank, **st["pq"])
        return out

    def sg(self, x, out=None):
        """[R, 2048] fp32 (each rank's local top-k scores) -> [R, W 2048] rank-major (GLM_DCP_SG16, v1 rows: fp16 on the
        links, every source's scores rounded alike)"""
        import torch

        r = x.shape[0]
        assert x.shape[1:] == (2048,) and x.dtype == torch.float32 and x.is_contiguous() and 1 <= r <= MAXR
        out = torch.empty((r, self.W * 2048), dtype=x.dtype, device=x.device) if out is None else out
        st = self._set(r)
        if self.ks16 is not None and st is self.sets[0]:
            self.ks16(r, 256, q=x, out=out, r=r, me=self.rank, **st["ps"])
            return out
        st["ks"](r, 256, q=x, out=out, r=r, me=self.rank, **st["ps"])
        return out

    def cb(self, part, lse, out=None, q8=False):
        """part [R, W H, D] (D 512, or 256 after W_UV: kc256), lse [R, W H] -> out [R, H, D] (contiguous rows).
        q8 (D 256, H D 2048, v1 rows): also the quantized rows for o_proj in own buffers (valid until the next q8
        call): returns (out, xq [R, 2048] fp8, xs [R, 16] f32); (out, None, None) when the q8 kernel doesn't apply"""
        import torch

        r, D = part.shape[0], part.shape[2]
        WH = self.W * self.H
        st = self._set(r)
        if q8 and D == 256 and self.kc256q is not None and st is self.sets[0]:
            assert part.dtype == torch.bfloat16 and part.is_contiguous() and part.shape[1] == WH
            assert lse.shape == (r, WH) and lse.dtype == torch.float32 and lse.is_contiguous() and 1 <= r <= MAXR
            out = torch.empty((r, self.H, D), dtype=part.dtype, device=part.device) if out is None else out
            assert out.stride(1) == D and out.stride(2) == 1 and out.stride(0) == self.H * D
            self.kc256q(r, 256, part=part, lse=lse, out=out, r=r, me=self.rank, xq=self.xq, xs=self.xs, **st["pc"])
            return out, self.xq[:r], self.xs[:r]
        if q8:
            return self.cb(part, lse, out), None, None
        k = st["kc"] if D == 512 else st["kc256"]
        assert k is not None and part.shape[1] == WH and part.dtype == torch.bfloat16 and part.is_contiguous()
        assert lse.shape == (r, WH) and lse.dtype == torch.float32 and lse.is_contiguous() and 1 <= r <= MAXR
        out = torch.empty((r, self.H, D), dtype=part.dtype, device=part.device) if out is None else out
        assert out.stride(1) == D and out.stride(2) == 1 and out.stride(0) == self.H * D
        k(r, 256, part=part, lse=lse, out=out, r=r, me=self.rank, **st["pc"])
        return out

    def fqp(self, positions, q_pe, cs, ql_nope, q_scale, index_q, ics, index_weights, sm_scale, head_scale):
        """fqp.py: vLLM's fused_q for v2 rows (r <= V2_MAX), the MQA query pushed into every rank's v2 q landing
        instead of returned: (index_q_fp8, index_weights_out, poll) with poll dsm.forward's argument (it reads the q
        there). index_q None: a shared layer (no indexer query)."""
        import torch

        from . import fqp

        r = q_pe.shape[0]
        assert VER == 2 and len(self.sets) == 2 and 1 <= r <= V2_MAX
        assert q_pe.shape[1:] == (self.H, 64) and ql_nope.shape[1:] == (self.H, 512)
        assert q_pe.dtype == ql_nope.dtype == torch.bfloat16 and q_pe.stride(2) == 1 and ql_nope.stride(2) == 1
        assert cs.dtype == torch.bfloat16 and cs.shape[1] == 64 and cs.stride(1) == 1
        assert positions.dtype == torch.int64 and q_scale.dtype == torch.float32 and q_scale.numel() == 1
        st = self.sets[1]
        k = fqp.kernel(self.W, self.H)
        lands = {f"land{d}": st["pq"][f"land{d}"] for d in range(self.W)}
        flg = st["pq"][f"flg{self.rank}"]
        e = 2
        if index_q is not None:
            assert index_q.shape[1:] == (fqp.IH, fqp.ID) and index_q.dtype == torch.bfloat16 and index_q.stride(2) == 1
            assert ics.dtype == torch.bfloat16 and ics.shape[1] == 64 and ics.stride(1) == 1
            assert index_weights.dtype == torch.bfloat16 and index_weights.shape == (r, fqp.IH)
            assert index_weights.stride(1) == 1
            iq8 = torch.empty((r, fqp.IH, fqp.ID), dtype=torch.float8_e4m3fn, device=q_pe.device)
            iwo = torch.empty((r, fqp.IH), dtype=torch.float32, device=q_pe.device)
            ix = dict(iq=index_q, ics=ics, iw=index_weights, iq8=iq8, iwo=iwo, ics_rs=ics.stride(0) * e,
                      iq_rs=index_q.stride(0) * e, iq_hs=index_q.stride(1) * e, iw_rs=index_weights.stride(0) * e,
                      smsc=_f32(sm_scale), hsc=_f32(head_scale))
        else:
            iq8 = iwo = None
            ix = dict(iq=0, ics=0, iw=0, iq8=0, iwo=0, ics_rs=0, iq_rs=0, iq_hs=0, iw_rs=0, smsc=0, hsc=0)
        k(r * (1 if index_q is None else 2), 256, pos=positions, qpe=q_pe, ql=ql_nope, cs=cs, qsp=q_scale, flg=flg,
          r=r, me=self.rank, qpe_rs=q_pe.stride(0) * e, qpe_hs=q_pe.stride(1) * e, ql_rs=ql_nope.stride(0) * e,
          ql_hs=ql_nope.stride(1) * e, cs_rs=cs.stride(0) * e, **lands, **ix)
        return iq8, iwo, (self.W, self.H, st["pq"][f"land{self.rank}"], flg, r)

    def push_args(self):
        """dsm push mode's targets (cflg own, cland{d} the peers' v2 cb landings, me)"""
        st = self.sets[1]
        return dict(cflg=st["pc"][f"flg{self.rank}"], me=self.rank,
                    **{f"cland{d}": st["pc"][f"land{d}"] for d in range(self.W)},
                    **{f"cland{d}": 0 for d in range(self.W, 8)})

    def cbr(self, r, out=None):
        """the merge of what dsm (push mode) sent: out [r, H, 512] bf16 for this rank's heads (v2 rows)"""
        import torch

        st = self.sets[1]
        assert 1 <= r <= V2_MAX and "kcr" in st
        out = torch.empty((r, self.H, 512), dtype=torch.bfloat16, device="cuda") if out is None else out
        assert out.shape[0] >= r and out.stride(1) == 512 and out.stride(2) == 1 and out.stride(0) == self.H * 512
        st["kcr"](r, 256, part=0, lse=0, out=out, r=r, me=self.rank, **st["pc"])
        return out

    def errors(self):
        """rows whose poll gave up, per collective (syncs)"""
        import torch
        from ..allreduce.arn import _hip

        g = self.geo
        res = []
        for p in self.flags_mine:
            f = torch.empty(g.FLAGB // 4, dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()
            _hip().hipMemcpy(ctypes.c_void_p(f.data_ptr()), ctypes.c_void_p(p), g.FLAGB, 3)
            res.append(int((f[g.ERR_OFF // 4:] != 0).sum()))
        return res
