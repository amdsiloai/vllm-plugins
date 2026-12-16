"""Own sparse-MLA prefill kernel, 64 / 32 / 16 heads (TP1 / TP2 / TP4), D 512 (latent K = V), bf16 in / out, ragged
(idx, ptr). One workgroup per query: 64 heads 2 waves x 32 heads, 32 heads 2 waves x 16, 16 heads 1 wave with 16-key
tiles (CFGS); key tiles gathered by direct-to-LDS loads (one 1 KB row per load), QK / PV on bf16 MFMAs, fp32 online
softmax with a lazy rescale. Rel err 1.33e-3 vs fp32 at 64 heads, as OPUS."""

import struct

from ..asm import KArgs, Kernel, kernel_source

HEADS, D = 64, 512
PITCH = 1056                           # LDS row pitch (bytes)
# heads -> (head groups of 16 per wave, waves per workgroup (one query, heads split), keys per tile). 64: 2 waves x 32
# heads, 32-key tiles. 32: 2 waves x 16 heads (each LDS operand read feeds one MFMA). 16: 1 wave, 16-key tiles (LDS
# 34 KB: 4 workgroups per CU), PV on 16x16x16. "32w1": 1 wave x 32 heads, 16-key tiles (alternative for 32 heads).
CFGS = {64: (2, 2, 32), 32: (1, 2, 32), 16: (1, 1, 16), "32w1": (2, 1, 16)}
TAU = 8.0
LOG2E = 1.4426950408889634

KA = KArgs(("q", "ptr"), ("kv", "ptr"), ("idx", "ptr"), ("ptr", "ptr"), ("out", "ptr"),
           ("nnz", "u32"), ("T", "u32"), ("c", "u32"), ("q_ts", "u32"), ("o_ts", "u32"), ("kv_rs", "u32"),
           ("dbg", "ptr"))

# VGPRs
V_L4, V_L, V_LO16, V_KA, V_TR, V_KEY, V_NINF, V_TAU = 0, 1, 2, 3, 4, 5, 6, 7
V_M, V_LS = 8, 10                      # running max (log2 units), running sum: per head group
V_T = 12                               # 8 temps
V_KR, KR_N, QD = 20, 8, 6              # QK A operand ring (8 x 4), reads in flight
V_VR, VR_N, PD = 52, 6, 5              # PV A operand ring (6 items x 4), items in flight (2 TR reads each)
V_S = 76                               # S[hg][kh] at V_S + 8 hg + 4 kh
V_P = 92                               # P[hg] (8 bf16: half 0 then half 1) at V_P + 4 hg
V_PT = 100                             # p temps [hg][r] at V_PT + 4 hg + r
V_LH = 108                             # half-tile sums [hg][kh] at V_LH + 2 hg + kh
V_XY = 112                             # max / swap pair per hg at V_XY + 2 hg
V_THR, V_AL = 116, 118                 # rescale threshold (raw score units), alpha: per hg
V_RA, V_IDX, V_RS = 120, 122, 123      # gather: row address (lanes 0..15: the wave's 16 rows), idx, row stride
V_TM = 124                             # 4 phase timers (opts "timing")
V_E = 100                              # epilogue temps (V_PT .. V_LH, free after the loop)
V_Q = 128                              # q[hg][s] at V_Q + 64 hg + 4 s
VGPRS, AGPRS = 256, 256
# SGPRs: s[0:1] kernargs, s2 workgroup id; s[4:19] kernargs; s20 wave, s21 query, s22 start, s23 end, s24 n,
# s25 tiles, s26 idx of the first key, s27 1 / c, s[28:31] idx resource, s[32:47] idx of the wave's 16 rows of the
# next tile
S_TILE, S_ROW, S_REM, S_TMP, S_F0, S_QB, S_OB, S_G0, S_G1, S_F1, S_GREM, S_TN = 48, 49, 50, 51, 52, 54, 56, 58, 59, 60, \
    62, 63
S_ADDR = 64                            # 16 row addresses (s[64:95])
S_MT = 96                              # timing: s[96:97] memtime, s98 delta, s99 previous


def S(hg, kh, r=0):
    return V_S + 8 * hg + 4 * kh + r


class Gen:
    def __init__(self, knock, opts, cfg=CFGS[64]):
        self.knock, self.opts, self.c, self.lbl, self.ool = knock, opts, [], 0, []
        self.nhg, self.waves, self.tk = cfg
        self.kh = self.tk // 16                    # 16-key halves per tile
        self.lk = self.tk.bit_length() - 1         # log2 keys per tile
        self.slot = self.tk * PITCH
        self.pad = 2 - self.nhg                    # extra nops where 2 head groups' instructions spaced a hazard
        assert self.tk // self.waves == 16          # each wave gathers 16 rows per tile

    def rare(self, cond_branch, code):
        """branch (not taken in the common path) to `code` placed after the end of the kernel, which jumps back"""
        lb, back = self.label("rare"), self.label("back")
        self.ool.append([f"{lb}:"] + code + [f"  s_branch {back}"])
        return [f"  {cond_branch} {lb}", f"{back}:"]

    def A(self, x):
        self.c.append(x)

    def label(self, base):
        self.lbl += 1
        return f".L{base}{self.lbl}"

    def nop(self, n):
        while n > 0:
            self.A(f"  s_nop {min(n, 8) - 1}")
            n -= 8

    def mark(self, ph):
        """timing: shader clocks since the previous mark -> phase timer ph (-1: only reset)"""
        if "timing" not in self.opts:
            return
        self.A(f"  s_memtime s[{S_MT}:{S_MT + 1}]")
        self.A("  s_waitcnt lgkmcnt(0)")
        if ph >= 0:
            self.A(f"  s_sub_u32 s{S_MT + 2}, s{S_MT}, s{S_MT + 3}")
            self.A(f"  v_add_u32 v{V_TM + ph}, s{S_MT + 2}, v{V_TM + ph}")
        self.A(f"  s_mov_b32 s{S_MT + 3}, s{S_MT}")


def source(name="smla", knock=frozenset(), opts=frozenset(), cfg=CFGS[64]):
    """knock (debug only, wrong results): "gather" no key-row loads, "qk" / "pv" no MFMAs of that phase, "softmax"
    no softmax, "reads" no LDS operand reads. opts: "xcd" (consecutive queries on workgroups of one residue b % 8),
    "timing" (debug: per-wave shader clocks per phase -> dbg[query][wave][4]: tile top, QK, softmax between QK and PV,
    PV). cfg: CFGS[heads]."""
    g = Gen(knock, opts, cfg)
    A, nop = g.A, g.nop
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  v_readfirstlane_b32 s20, v0")
    A("  s_lshr_b32 s20, s20, 6")                 # wave
    A(f"  v_and_b32 v{V_L}, 63, v0")
    A(f"  v_lshlrev_b32 v{V_LO16}, 4, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_L4}, 2, v{V_L}")
    A(f"  v_and_b32 v{V_T}, 15, v{V_L}")           # r16
    A(f"  v_lshrrev_b32 v{V_T + 1}, 4, v{V_L}")    # g
    A(f"  v_lshlrev_b32 v{V_KEY}, 2, v{V_T + 1}")  # 4 g
    A(f"  v_mul_u32_u24 v{V_KA}, {PITCH}, v{V_T}")
    A(f"  v_lshl_add_u32 v{V_KA}, v{V_T + 1}, 4, v{V_KA}")      # QK: key r16, dims 8 g
    A(f"  v_lshrrev_b32 v{V_T + 2}, 2, v{V_T}")
    A(f"  v_add_u32 v{V_T + 2}, v{V_KEY}, v{V_T + 2}")          # row 4 g + r16 / 4
    A(f"  v_mul_u32_u24 v{V_TR}, {PITCH}, v{V_T + 2}")
    A(f"  v_and_b32 v{V_T + 3}, 3, v{V_T}")
    A(f"  v_lshl_add_u32 v{V_TR}, v{V_T + 3}, 3, v{V_TR}")      # TR: + 8 (r16 % 4)
    A(f"  v_mov_b32 v{V_NINF}, 0xff800000")
    A(f"  v_mov_b32 v{V_TAU}, {TAU}")
    for k in range(4):
        A(f"  v_mov_b32 v{V_TM + k}, 0")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_rcp_f32 v{V_T + 5}, s16")
    A(f"  v_mov_b32 v{V_RS}, s19")
    if "xcd" in opts:                              # query (b % 8) per + b / 8
        A("  s_add_u32 s21, s15, 7")
        A("  s_lshr_b32 s21, s21, 3")
        A("  s_and_b32 s51, s2, 7")
        A("  s_mul_i32 s21, s21, s51")
        A("  s_lshr_b32 s51, s2, 3")
        A("  s_add_u32 s21, s21, s51")
    else:
        A("  s_mov_b32 s21, s2")
    A("  s_cmp_ge_u32 s21, s15")
    A("  s_cbranch_scc0 .Lrun")
    A("  s_endpgm")
    A(".Lrun:")
    A(f"  v_readfirstlane_b32 s27, v{V_T + 5}")    # 1 / c
    if "timing" in opts:                           # wave start -> dbg[t][w][4]
        A("  s_load_dwordx2 s[58:59], s[0:1], 0x40")
        A("  s_lshl_b32 s51, s21, 1")
        A("  s_add_u32 s51, s51, s20")
        A("  s_lshl_b32 s51, s51, 5")
        A(f"  s_memtime s[{S_MT}:{S_MT + 1}]")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_add_u32 s58, s58, s51")
        A("  s_addc_u32 s59, s59, 0")
        A(f"  v_mov_b32 v{V_E}, 0")
        A(f"  v_mov_b32 v{V_E + 1}, s{S_MT}")
        A(f"  global_store_dword v{V_E}, v{V_E + 1}, s[58:59] offset:16")
    A("  s_lshl_b32 s51, s21, 2")
    A("  s_load_dwordx2 s[22:23], s[10:11], s51")  # ptr[t], ptr[t + 1]
    # q base: q + t q_ts + 32 w heads; lane part (16 hg + r16) 1024 + 16 g
    A(f"  s_mul_i32 s{S_QB}, s21, s17")
    A(f"  s_mul_hi_u32 s{S_QB + 1}, s21, s17")
    A(f"  s_add_u32 s{S_QB}, s{S_QB}, s4")
    A(f"  s_addc_u32 s{S_QB + 1}, s{S_QB + 1}, s5")
    A(f"  s_mul_i32 s51, s20, {16 * g.nhg * 1024}")
    A(f"  s_add_u32 s{S_QB}, s{S_QB}, s51")
    A(f"  s_addc_u32 s{S_QB + 1}, s{S_QB + 1}, 0")
    A(f"  s_mul_i32 s{S_OB}, s21, s18")
    A(f"  s_mul_hi_u32 s{S_OB + 1}, s21, s18")
    A(f"  s_add_u32 s{S_OB}, s{S_OB}, s12")
    A(f"  s_addc_u32 s{S_OB + 1}, s{S_OB + 1}, s13")
    A(f"  s_add_u32 s{S_OB}, s{S_OB}, s51")
    A(f"  s_addc_u32 s{S_OB + 1}, s{S_OB + 1}, 0")
    A(f"  v_lshlrev_b32 v{V_T + 4}, 10, v{V_T}")
    A(f"  v_lshl_add_u32 v{V_T + 4}, v{V_T + 1}, 4, v{V_T + 4}")  # r16 * 1024 + 16 g
    for hg in range(g.nhg):
        A(f"  v_add_u32 v{V_T + 6}, {hg * 16 * 1024}, v{V_T + 4}")
        A(f"  v_mov_b32 v{V_T + 7}, 0")
        A(f"  v_lshl_add_u64 v[{V_T + 6}:{V_T + 7}], v[{V_T + 6}:{V_T + 7}], 0, s[{S_QB}:{S_QB + 1}]")
        for s in range(16):
            q0 = V_Q + 64 * hg + 4 * s
            A(f"  global_load_dwordx4 v[{q0}:{q0 + 3}], v[{V_T + 6}:{V_T + 7}], off offset:{64 * s}")
    # idx resource
    A("  s_mov_b32 s28, s8")
    A("  s_and_b32 s29, s9, 0xffff")
    A("  s_lshl_b32 s30, s14, 2")
    A("  s_mov_b32 s31, 0x00020000")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_sub_u32 s24, s23, s22")                # n
    A(f"  s_add_u32 s25, s24, {g.tk - 1}")
    A(f"  s_lshr_b32 s25, s25, {g.lk}")             # tiles
    A("  s_lshl_b32 s51, s22, 2")
    A("  s_buffer_load_dword s26, s[28:31], s51")  # idx of the first key (stand-in row for keys past n)
    A(f"  s_lshl_b32 s{S_G0}, s20, 4")
    A(f"  s_add_u32 s{S_G0}, s{S_G0}, s22")
    A(f"  s_lshl_b32 s{S_G0}, s{S_G0}, 2")
    A(f"  buffer_load_dword v{V_IDX}, v{V_L4}, s[28:31], s{S_G0} offen")   # idx of tile 0's rows (lanes 0..15)
    for i in range(128 * g.nhg):
        A(f"  v_accvgpr_write_b32 a{i}, 0")
    for hg in range(g.nhg):
        A(f"  v_mov_b32 v{V_M + hg}, 0xff800000")
        A(f"  v_mov_b32 v{V_THR + hg}, 0xff800000")   # -inf: the first tile takes the slow path
        A(f"  v_mov_b32 v{V_LS + hg}, 0")
    A(f"  s_mov_b32 s{S_TILE}, 0")
    A("  s_cmp_eq_u32 s25, 0")
    A("  s_cbranch_scc1 .Lend")
    A("  s_waitcnt vmcnt(0)")
    for ch in gather_lists(g, S_TILE):
        g.c.extend(ch)
    g.mark(-1)
    A(".Ltile:")
    A("  s_waitcnt vmcnt(0)")                     # this tile's rows (the next tile's are issued inside the body)
    if g.waves > 1:
        A("  s_barrier")                          # everyone's rows landed, everyone done with the other slot
    A(f"  s_lshl_b32 s{S_REM}, s{S_TILE}, {g.lk}")
    A(f"  s_sub_u32 s{S_REM}, s24, s{S_REM}")     # keys left from this tile on
    A(f"  s_add_u32 s{S_TN}, s{S_TILE}, 1")
    g.mark(0)
    A(f"  s_and_b32 s{S_TMP}, s{S_TILE}, 1")
    A(f"  s_cmp_eq_u32 s{S_TMP}, 0")
    A("  s_cbranch_scc0 .Lodd")
    body(g, 0)
    A("  s_branch .Lnext")
    A(".Lodd:")
    body(g, 1)
    A(".Lnext:")
    A(f"  s_add_u32 s{S_TILE}, s{S_TILE}, 1")
    A(f"  s_cmp_lt_u32 s{S_TILE}, s25")
    A("  s_cbranch_scc1 .Ltile")
    A(".Lend:")
    A("  s_waitcnt vmcnt(0)")                     # the extra tile's rows (past the last tile)
    epilogue(g)
    if "timing" in opts:
        A("  s_load_dwordx2 s[58:59], s[0:1], 0x40")
        A("  s_lshl_b32 s51, s21, 1")
        A("  s_add_u32 s51, s51, s20")
        A("  s_lshl_b32 s51, s51, 5")
        A(f"  s_memtime s[{S_MT}:{S_MT + 1}]")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_add_u32 s58, s58, s51")
        A("  s_addc_u32 s59, s59, 0")
        A(f"  v_mov_b32 v{V_T}, 0")
        A(f"  v_mov_b32 v{V_T + 1}, s{S_MT}")
        A(f"  global_store_dwordx4 v{V_T}, v[{V_TM}:{V_TM + 3}], s[58:59]")
        A(f"  global_store_dword v{V_T}, v{V_T + 1}, s[58:59] offset:20")
        A("  s_waitcnt vmcnt(0)")
    A("  s_endpgm")
    for blk in g.ool:
        g.c.extend(blk)
    sg = 100 if "timing" in opts else 96
    return kernel_source(name, g.c, KA, lds=2 * g.slot, vgprs=VGPRS, agprs=AGPRS, sgprs=sg, block=64 * g.waves)


def gather_lists(g, tsg):
    """rows of tile s{tsg} (this wave's 16; keys past n load the first key's row) -> slot tile % 2, and the idx load
    of the tile after it. Lanes 0..15 hold the rows' idx (V_IDX, loaded a tile ahead): clamp, one v_mad_u64_u32 for
    the 16 row addresses, v_readlane into SGPR pairs. Returns stages, each a list of instructions: [setup, readlanes
    x 8 (4 each), idx load, (m0, load) x 16]. Tiles past the last load harmless rows into the slot not in use."""
    st = [[f"  s_lshl_b32 s{S_G0}, s{tsg}, {g.lk}",
           f"  s_lshl_b32 s{S_G1}, s20, 4",
           f"  s_add_u32 s{S_G0}, s{S_G0}, s{S_G1}",          # first key of this wave's rows
           f"  s_sub_u32 s{S_GREM}, s24, s{S_G0}",
           f"  v_cmp_gt_i32 vcc, s{S_GREM}, v{V_L}",
           f"  v_mov_b32 v{V_T}, s26",
           f"  v_cndmask_b32 v{V_IDX}, v{V_T}, v{V_IDX}, vcc",
           f"  v_mad_u64_u32 v[{V_RA}:{V_RA + 1}], s[{S_TMP + 1}:{S_TMP + 2}], v{V_IDX}, v{V_RS}, s[6:7]",
           f"  s_and_b32 s{S_ROW}, s{tsg}, 1",
           f"  s_mul_i32 s{S_ROW}, s{S_ROW}, {g.slot}",
           f"  s_mul_i32 s{S_G1}, s20, {16 * PITCH}",
           f"  s_add_u32 s{S_ROW}, s{S_ROW}, s{S_G1}"]]         # LDS row base
    for q in range(8):
        st.append([f"  v_readlane_b32 s{S_ADDR + 2 * k + h}, v{V_RA + h}, {k}" for k in (2 * q, 2 * q + 1)
                   for h in range(2)])
    st.append([f"  s_add_u32 s{S_G0}, s{S_G0}, s22",
               f"  s_add_u32 s{S_G0}, s{S_G0}, {g.tk}",
               f"  s_lshl_b32 s{S_G0}, s{S_G0}, 2",
               f"  buffer_load_dword v{V_IDX}, v{V_L4}, s[28:31], s{S_G0} offen"])
    for k in range(16):
        lo = S_ADDR + 2 * k
        st.append([f"  s_add_u32 m0, s{S_ROW}, {k * PITCH}", "  s_nop 0",
                   f"  global_load_lds_dwordx4 v{V_LO16}, s[{lo}:{lo + 1}]" if "gather" not in g.knock
                   else "  s_nop 0"])
    return st


def mask_chunk(g, kh):
    """keys past n -> -inf (a partial tile only: one branch chunk)"""
    L = []
    for r in range(4):
        L += [f"  s_sub_u32 s{S_TMP}, s{S_REM}, {16 * kh + r}",
              f"  v_cmp_le_i32 vcc, s{S_TMP}, v{V_KEY}"]
        for hg in range(g.nhg):
            L.append(f"  v_cndmask_b32 v{S(hg, kh, r)}, v{S(hg, kh, r)}, v{V_NINF}, vcc")
    return [f"  s_cmp_lt_i32 s{S_REM}, {g.tk}"] + g.rare("s_cbranch_scc1", L)


def check_list(g, kh):
    """flag s[F0 / F1] when a score of half kh exceeds the threshold (its p would exceed 2^TAU): the lane's max per
    head group, one compare each (no VALU -> SALU chain per score)"""
    F = S_F0 if kh == 0 else S_F1
    L = []
    for hg in range(g.nhg):
        x, s0 = V_XY + 2 * hg, S(hg, kh)
        L += [f"  v_max3_f32 v{x}, v{s0}, v{s0 + 1}, v{s0 + 2}", f"  v_max_f32 v{x}, v{x}, v{s0 + 3}"]
    L += [f"  v_cmp_gt_f32 s[{F}:{F + 1}], v{V_XY}, v{V_THR}"]
    if g.nhg == 2:
        L += [f"  v_cmp_gt_f32 vcc, v{V_XY + 2}, v{V_THR + 1}",
              f"  s_or_b64 s[{F}:{F + 1}], s[{F}:{F + 1}], vcc"]
    return L


def p_list(g, kh):
    """p = exp2(c s - m) -> P (bf16, half kh of each head group's B operand)"""
    L = []
    for hg in range(g.nhg):
        for r in range(4):
            L.append(f"  v_fma_f32 v{V_PT + 4 * hg + r}, v{S(hg, kh, r)}, s16, -v{V_M + hg}")
    for hg in range(g.nhg):
        for r in range(4):
            L.append(f"  v_exp_f32 v{V_PT + 4 * hg + r}, v{V_PT + 4 * hg + r}")
    L.append("  s_nop 1")
    for hg in range(g.nhg):
        pt, pp = V_PT + 4 * hg, V_P + 4 * hg + 2 * kh
        L += [f"  v_cvt_pk_bf16_f32 v{pp}, v{pt}, v{pt + 1}",
              f"  v_cvt_pk_bf16_f32 v{pp + 1}, v{pt + 2}, v{pt + 3}"]
    return L


def sum_list(g, kh):
    L = []
    for hg in range(g.nhg):
        pt, lh = V_PT + 4 * hg, V_LH + 2 * hg + kh
        L += [f"  v_add_f32 v{lh}, v{pt}, v{pt + 1}",
              f"  v_add_f32 v{lh}, v{lh}, v{pt + 2}",
              f"  v_add_f32 v{lh}, v{lh}, v{pt + 3}"]
    return L


def slow(g, kh, redo):
    """a half with a score above the threshold: its true max (2 permlane swaps), new running max, rescale O and the
    sums, threshold, then `redo` (p / P made with the old max, and half sums already taken)"""
    F = S_F0 if kh == 0 else S_F1
    H, pad = range(g.nhg), g.pad
    code = []
    A = code.append

    def nop(n):
        while n > 0:
            A(f"  s_nop {min(n, 8) - 1}")
            n -= 8

    nop(16)
    for hg in H:
        x, s0 = V_XY + 2 * hg, S(hg, kh)
        A(f"  v_max3_f32 v{x}, v{s0}, v{s0 + 1}, v{s0 + 2}")
        A(f"  v_max_f32 v{x}, v{x}, v{s0 + 3}")
    for sw in ("16", "32"):
        for hg in H:
            A(f"  v_mov_b32 v{V_XY + 2 * hg + 1}, v{V_XY + 2 * hg}")
        nop(2 + pad)
        for hg in H:
            A(f"  v_permlane{sw}_swap_b32 v{V_XY + 2 * hg}, v{V_XY + 2 * hg + 1}")
        nop(4 + pad)
        for hg in H:
            A(f"  v_max_f32 v{V_XY + 2 * hg}, v{V_XY + 2 * hg}, v{V_XY + 2 * hg + 1}")
    for hg in H:
        x, al = V_XY + 2 * hg, V_AL + hg
        A(f"  v_mul_f32 v{x}, s16, v{x}")
        A(f"  v_max_f32 v{x}, v{x}, v{V_M + hg}")             # new running max
        A(f"  v_sub_f32 v{al}, v{V_M + hg}, v{x}")
        A(f"  v_exp_f32 v{al}, v{al}")
        A(f"  v_mov_b32 v{V_M + hg}, v{x}")
        A(f"  v_add_f32 v{V_THR + hg}, v{V_TAU}, v{x}")
        A(f"  v_mul_f32 v{V_THR + hg}, s27, v{V_THR + hg}")    # (m + TAU) / c
    nop(2)
    for hg in H:
        al = V_AL + hg
        A(f"  v_mul_f32 v{V_LS + hg}, v{al}, v{V_LS + hg}")
        for b in range(0, 128, 8):
            for k in range(8):
                A(f"  v_accvgpr_read_b32 v{V_T + k}, a{128 * hg + b + k}")
            nop(2)
            for k in range(8):
                A(f"  v_mul_f32 v{V_T + k}, v{al}, v{V_T + k}")
            for k in range(8):
                A(f"  v_accvgpr_write_b32 a{128 * hg + b + k}, v{V_T + k}")
    for x in redo:
        A(x)
    nop(4)
    g.A(f"  s_cmp_lg_u64 s[{F}:{F + 1}], 0")
    for x in g.rare("s_cbranch_scc1", code):
        g.A(x)


def spread(fill, chunks, lo, hi):
    """distribute instructions / atomic chunks (lists) over items lo..hi-1 in order"""
    n = hi - lo
    for k, x in enumerate(chunks):
        fill[lo + k * n // max(len(chunks), 1)].append(x)


def emit(g, fill_i):
    for x in fill_i:
        g.c.extend(x if isinstance(x, list) else [x])


def body(g, slot):
    A, nop, knock = g.A, g.nop, g.knock
    H, KH = range(g.nhg), g.kh
    so = slot * g.slot
    # QK: 16 KH items (kh, s), one K read each feeding nhg MFMAs (head groups), QD reads in flight. Interleaved: the
    # next tile's gather (address SALU, SMEM, one load per item with its m0 write one MFMA earlier) and, with 2 halves,
    # half 0's softmax (under half 1's MFMAs)
    items = [(kh, s) for kh in range(KH) for s in range(16)]
    N = len(items)
    st = gather_lists(g, S_TN)
    fpre = [[] for _ in range(N)]
    fpost = [[] for _ in range(N)]
    fpost[0] += st[0]
    if KH == 2:
        for q in range(8):
            fpost[1 + q] += st[1 + q]
        fpost[9] += st[9]
        for k in range(16):                       # m0 one MFMA before its load
            m0, nopi, ld = st[10 + k]
            fpre[10 + k].append(m0)
            fpost[10 + k].append(ld)
        if "softmax" not in knock:
            spread(fpost, [mask_chunk(g, 0)] + check_list(g, 0) + p_list(g, 0) + sum_list(g, 0), 18, 32)
    else:                                         # 16 items: readlanes 2 stages per item, loads over items 6..15
        for q in range(8):
            fpost[1 + q // 2] += st[1 + q]
        fpost[5] += st[9]
        for k in range(16):
            m0, nopi, ld = st[10 + k]
            i = 6 + k * 10 // 16
            if not fpre[i]:
                fpre[i].append(m0)
                fpost[i].append(ld)
            else:
                fpost[i] += [m0, nopi, ld]

    def qk_read(i):
        kh, s = items[i]
        r = V_KR + 4 * (i % KR_N)
        if "reads" not in knock:
            A(f"  ds_read_b128 v[{r}:{r + 3}], v{V_KA} offset:{so + kh * 16 * PITCH + 64 * s}")

    for i in range(QD):
        qk_read(i)
    for i, (kh, s) in enumerate(items):
        A(f"  s_waitcnt lgkmcnt({0 if 'reads' in knock else min(N, i + QD) - (i + 1)})")
        r = V_KR + 4 * (i % KR_N)
        for hg in H:
            d = S(hg, kh)
            q0 = V_Q + 64 * hg + 4 * s
            cin = "0" if s == 0 else f"v[{d}:{d + 3}]"
            if "qk" not in knock:
                A(f"  v_mfma_f32_16x16x32_bf16 v[{d}:{d + 3}], v[{r}:{r + 3}], v[{q0}:{q0 + 3}], {cin}")
            if hg == 0:
                emit(g, fpre[i])
        if i + QD < N:
            qk_read(i + QD)
        emit(g, fpost[i])
    g.mark(1)
    # between QK and PV: half 0's rare slow path, the last half's softmax (not hidden: PV needs all of P)
    kl = KH - 1                                   # the last half
    if "softmax" not in knock:
        nop(19)                                   # the last QK MFMAs -> VALU reads of S
        if KH == 2:
            slow(g, 0, p_list(g, 0) + sum_list(g, 0))
            for hg in H:
                A(f"  v_add_f32 v{V_LS + hg}, v{V_LS + hg}, v{V_LH + 2 * hg}")
        emit(g, [mask_chunk(g, kl)] + check_list(g, kl) + p_list(g, kl))
        # half 0's P was made with the old max: redo it too when half 1 rescales (its sums are in V_LS, rescaled)
        slow(g, kl, p_list(g, 0) + (p_list(g, 1) if KH == 2 else []))
        nop(3)                                    # P (VALU) -> MFMA
    g.mark(2)
    # PV: 32 dim blocks; per block KH TR reads (one per key half) -> nhg MFMAs 16x16x(16 KH) (head groups)
    N = 32
    fill = [[] for _ in range(N)]
    if "softmax" not in knock:
        spread(fill, sum_list(g, kl) + [f"  v_add_f32 v{V_LS + hg}, v{V_LS + hg}, v{V_LH + 2 * hg + kl}"
                                        for hg in H], 2, 12)

    def pv_read(db):
        r = V_VR + 4 * (db % VR_N)
        for h in range(KH):
            if "reads" not in knock:
                A(f"  ds_read_b64_tr_b16 v[{r + 2 * h}:{r + 2 * h + 1}], v{V_TR} offset:{so + h * 16 * PITCH + 32 * db}")

    for db in range(PD):
        pv_read(db)
    for db in range(N):
        A(f"  s_waitcnt lgkmcnt({0 if 'reads' in knock else KH * (min(N, db + PD) - (db + 1))})")
        r = V_VR + 4 * (db % VR_N)
        for hg in H:
            o = 128 * hg + 4 * db
            p = V_P + 4 * hg
            if "pv" not in knock:
                if KH == 2:
                    A(f"  v_mfma_f32_16x16x32_bf16 a[{o}:{o + 3}], v[{r}:{r + 3}], v[{p}:{p + 3}], a[{o}:{o + 3}]")
                else:
                    A(f"  v_mfma_f32_16x16x16_bf16 a[{o}:{o + 3}], v[{r}:{r + 1}], v[{p}:{p + 1}], a[{o}:{o + 3}]")
        if db + PD < N:
            pv_read(db + PD)
        emit(g, fill[db])
    g.mark(3)


def epilogue(g):
    A, nop = g.A, g.nop
    H, pad = range(g.nhg), g.pad
    nop(24)
    for hg in H:
        A(f"  v_mov_b32 v{V_XY + 2 * hg}, v{V_LS + hg}")
    for sw in ("16", "32"):
        for hg in H:
            A(f"  v_mov_b32 v{V_XY + 2 * hg + 1}, v{V_XY + 2 * hg}")
        nop(2 + pad)
        for hg in H:
            A(f"  v_permlane{sw}_swap_b32 v{V_XY + 2 * hg}, v{V_XY + 2 * hg + 1}")
        nop(4 + pad)
        for hg in H:
            A(f"  v_add_f32 v{V_XY + 2 * hg}, v{V_XY + 2 * hg}, v{V_XY + 2 * hg + 1}")
    for hg in H:
        x, inv = V_XY + 2 * hg, V_AL + hg
        A(f"  v_rcp_f32 v{inv}, v{x}")
        A(f"  v_cmp_lt_f32 vcc, 0, v{x}")
        nop(1)
        A(f"  v_cndmask_b32 v{inv}, 0, v{inv}, vcc")
    # out base + (16 hg + r16) 1024 + 8 g
    A(f"  v_and_b32 v{V_T}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_T + 1}, 4, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_T + 2}, 10, v{V_T}")
    A(f"  v_lshl_add_u32 v{V_T + 2}, v{V_T + 1}, 3, v{V_T + 2}")
    for hg in H:
        inv = V_AL + hg
        a0, a1, w0, w1 = V_E, V_E + 1, V_E + 2, V_E + 3
        A(f"  v_add_u32 v{a0}, {hg * 16 * 1024}, v{V_T + 2}")
        A(f"  v_mov_b32 v{a1}, 0")
        A(f"  v_lshl_add_u64 v[{a0}:{a1}], v[{a0}:{a1}], 0, s[{S_OB}:{S_OB + 1}]")
        for db in range(32):
            o = 128 * hg + 4 * db
            for k in range(4):
                A(f"  v_accvgpr_read_b32 v{V_T + 4 + k}, a{o + k}")
            nop(2)
            for k in range(4):
                A(f"  v_mul_f32 v{V_T + 4 + k}, v{inv}, v{V_T + 4 + k}")
            A(f"  v_cvt_pk_bf16_f32 v{w0}, v{V_T + 4}, v{V_T + 5}")
            A(f"  v_cvt_pk_bf16_f32 v{w1}, v{V_T + 6}, v{V_T + 7}")
            A(f"  global_store_dwordx2 v[{a0}:{a1}], v[{w0}:{w1}], off offset:{32 * db}")
    A("  s_waitcnt vmcnt(0)")


_K = {}


def kernel(cfg=CFGS[64]):
    if cfg not in _K:
        nm = "glm53f_smla" + ("" if cfg == CFGS[64] else "_{}x{}w{}t".format(*cfg))
        _K[cfg] = Kernel(nm, source(nm, cfg=cfg), KA)
    return _K[cfg]


def smla(q, kv, idx, ptr, scale, out):
    """q [T, H, 512] bf16 (H in CFGS: 64, 32, 16; head stride 512), kv [N, 512] bf16 rows (any row stride), idx int32
    (valid rows), ptr int32 [T + 1], out like q"""
    T, H = q.shape[:2]
    cfg = CFGS[H]
    c = struct.unpack("<I", struct.pack("<f", scale * LOG2E))[0]
    kernel(cfg)(T, 64 * cfg[1], q=q, kv=kv, idx=idx, ptr=ptr, out=out, nnz=idx.numel(), T=T, c=c,
                q_ts=q.stride(0) * 2, o_ts=out.stride(0) * 2, kv_rs=kv.stride(0) * 2, dbg=out)
