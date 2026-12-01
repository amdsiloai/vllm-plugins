"""The decode indexer top-k's compaction in asm, replacing dtopk's Triton `_compact2_kernel`:
row r's logits (vLLM's workspace [R, max_model_len] fp32) at or above its threshold bin thr[r] (bin = orderable key
>> 21; thr -1: every key) -> the row's candidate list (cval[r][slot] = value, cpos[r][slot] = position, slot < cap),
cnt[r] += the row's count, clen[r] = min(cnt[r], cap) (atomic max), status = 1 if a row overflows cap.

Grid: R << nclog CTAs of 4 waves; CTA x: row r = x >> nclog, chunk c = x & (2^nclog - 1); wave w holds the 4096
values [(4 c + w) 4096, + 4096) of the row in 64 VGPRs (16 dwordx4 per lane: lane l, load k: values 256 k + 4 l ..
+ 3). Pass 1 counts the selected (key bin >= thr, position < the row's length) by ballots; one device-scope atomic
per wave (`sc0 sc1`: the row's CTAs run on every XCD) gives the slot base; pass 2 recomputes the ballots and writes
the selected values and positions at base + their rank (mbcnt).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("lg", "ptr"), ("ends", "ptr"), ("thr", "ptr"), ("cnt", "ptr"), ("cval", "ptr"), ("cpos", "ptr"),
           ("status", "ptr"), ("clen", "ptr"), ("lstride", "u32"), ("cap", "u32"), ("nclog", "u32"), ("rows", "u32"),
           ("hist", "ptr"), ("nhc", "u32"), ("hist2", "ptr"))
assert KA.off["hist"] == 80 and KA.off["hist2"] == 96
assert KA.off["lstride"] == 64

VPW = 4096                      # values per wave
KNOCK = frozenset(x for x in os.environ.get("DCMP_KNOCK", "").split(",") if x)   # timing only: atomic, pass2, sel
NL = VPW // 256                 # dwordx4 loads per lane

# SGPRs: s[4:19] lg, ends, thr, cnt, cval, cpos, status, clen; s20 lstride, s21 cap, s22 nclog
S_LG, S_ENDS, S_THR, S_CNT, S_CVAL, S_CPOS, S_STAT, S_CLEN = 4, 6, 8, 10, 12, 14, 16, 18
S_LSTR, S_CAP, S_NCLOG = 20, 21, 22
S_R, S_C, S_W, S_START, S_E, S_T, S_TOT, S_BASE, S_RUN = 24, 25, 26, 27, 28, 29, 30, 31, 32
S_RB = 34                       # s[34:35] row base (+ the wave's start)
S_LIM = 36                      # e - start - 256 k for the current load
S_CB = 38                       # s[38:39] cval row base; s[40:41] cpos row base
S_PM = 42                       # s[42:43] position mask
S_X = 44                        # temps 44..47

# VGPRs
V_TID, V_L = 0, 1
V_P = (2, 3, 4, 5)              # 4 l + j, j = 0..3
V_OFF = 6                       # 16 l
V_A, V_B, V_C = 7, 8, 9
VAL = 16                        # 16 .. 16 + 4 NL
NV = VAL + 4 * NL + 4


XCD = os.environ.get("DCMP_XCD", "1") == "1"   # v2: a row's CTAs on one XCD (x % 8 = r % 8): L2-local atomics
THR = os.environ.get("DCMP_THR", "0") == "1"   # v3 (off: slower): the threshold here (sums the row's NHC
#                                                histogram copies), no threshold kernel; the select (dtk) re-zeroes them
S_HIST, S_NHC = 48, 50                          # s[48:49] hist, s50 nhc
S_K2 = 51                                       # the threshold scan's running sum
NHC = 16                                        # histogram copies per row (dlog.NHC)
HV = VAL + 4 * NL                               # 80..: 8 bins x NHC copies of this thread's histogram bins
K_TOP = 2048
# Refinement (without it, rows past CAP candidates lose keys): dtopk's threshold kernel flags a row whose
# 11-bit threshold bin B1 + the bins above hold more than CAP keys (thr = B1 + OVF). Such rows take two passes:
# 1. here (mode "cmp"): no compaction, the keys of bin B1 histogrammed on their next 11 bits (key >> 10 & 2047) in
#    LDS, flushed into hist2[r] (2048 u32; the row's CTAs on one XCD: L2-local atomics);
# 2. dtopk's thresh2 (Triton) finds the 22-bit bin B2 (thr2 = B1 << 11 | B2, -1 for other rows) and fills the list's
#    gap with -inf; then mode "ref": two classes, the keys above (key >> 10 > thr2: < 2048 of them) at slots from 0
#    (counter clen), the keys of bin thr2 at slots from 2048 (counter cnt, preset to 2048: dtk's count), up to CAP.
#    Only near-ties (one 22-bit bin, 2^-13 relative) past CAP - 2048 can be dropped (status = 1).
OVF = 4096
REFINE = os.environ.get("DCMP_REFINE", "1") == "1"
LOOP = os.environ.get("DCMP_LOOP", "1") == "1" and not THR       # v4: CTAs per row by the row count, looping
S_H2 = 52                                       # s[52:53] hist2


def source(name=None, mode="cmp"):
    """mode "cmp": the compaction (+ the refinement's histogram for flagged rows); "ref": the refinement's two-class
    compaction (rows with thr >= 0 only: the thr pointer is thresh2's thr2). v2: one atomic per CTA (the 4 waves' counts summed through LDS; wave w writes at base + the counts of waves
    < w), no clen atomic (the select clamps); XCD: a row's CTAs on one XCD and the counter atomic L2-local (no sc1;
    v1's per-wave device-scope atomics on one address per row cost ~11 µs at 200k c8)"""
    ref = mode == "ref"
    sub = REFINE and not ref
    name = name or (f"dcmp_v{3 if THR else 4 if LOOP else 2}{'_x' if XCD else ''}{'_r' if sub else ''}{'_ref' if ref else ''}"
                    + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
    c = []
    A = c.append

    def thresh():
        """thread t sums bins 8 t .. 8 t + 7 over the row's NHC copies (wave w: 512 bins); per-wave totals -> LDS;
        barrier; the wave holding the crossing (waves above it sum < K <= with it) walks its lanes and then the
        crossing lane's 8 bins from the top in SALU -> LDS 32: thr = the bin of the K-th largest key (-1: < K keys)"""
        nb = HV
        A(f"  s_cmp_eq_u32 s{S_W}, 0")                         # LDS 96 = -1 (no crossing: < K keys), wave 0
        A("  s_cbranch_scc0 .Lthr_init")
        A(f"  v_mov_b32 v{V_C}, -1")
        A(f"  v_mov_b32 v{V_A}, 0")
        A("  s_mov_b64 exec, 1")
        A(f"  ds_write_b32 v{V_A}, v{V_C} offset:96")
        A("  s_mov_b64 exec, -1")
        A(".Lthr_init:")
        A(f"  s_sub_u32 s{S_X + 1}, s23, 1")
        A(f"  s_min_u32 s{S_X + 1}, s{S_R}, s{S_X + 1}")        # padded rows read row R - 1's (then zeroed)
        A(f"  s_mul_i32 s{S_X}, s{S_X + 1}, s{S_NHC}")
        A(f"  s_lshl_b32 s{S_X}, s{S_X}, 13")                  # row x NHC copies x 8 KB
        A(f"  s_add_u32 s{S_X + 2}, s{S_HIST}, s{S_X}")
        A(f"  s_addc_u32 s{S_X + 3}, s{S_HIST + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_A}, 5, v{V_TID}")              # 32 t: this thread's 8 bins in a copy
        for cp in range(NHC):
            A(f"  global_load_dwordx4 v[{nb + 8 * cp}:{nb + 8 * cp + 3}], v{V_A}, s[{S_X + 2}:{S_X + 3}]")
            A(f"  global_load_dwordx4 v[{nb + 8 * cp + 4}:{nb + 8 * cp + 7}], v{V_A}, s[{S_X + 2}:{S_X + 3}] offset:16")
            A(f"  s_add_u32 s{S_X + 2}, s{S_X + 2}, 8192")
            A(f"  s_addc_u32 s{S_X + 3}, s{S_X + 3}, 0")
        A("  s_waitcnt vmcnt(0)")
        for cp in range(1, NHC):
            for b in range(8):
                A(f"  v_add_u32 v{nb + b}, v{nb + b}, v{nb + 8 * cp + b}")
        # rows past R: zeros
        A(f"  s_cmp_ge_u32 s{S_R}, s23")
        A("  s_cbranch_scc0 .Lthr_row")
        for b in range(8):
            A(f"  v_mov_b32 v{nb + b}, 0")
        A(".Lthr_row:")
        A(f"  v_add_u32 v{V_B}, v{nb}, v{nb + 1}")
        for b in range(2, 8):
            A(f"  v_add_u32 v{V_B}, v{V_B}, v{nb + b}")             # S_t
        # the wave's total (SALU over the lanes), -> LDS 64 + 4 w
        A(f"  s_mov_b32 s{S_K2}, 0")
        for l in range(64):
            A(f"  v_readlane_b32 s{S_X}, v{V_B}, {l}")
            A(f"  s_add_u32 s{S_K2}, s{S_K2}, s{S_X}")
        A(f"  v_mov_b32 v{V_C}, s{S_K2}")
        A(f"  s_lshl_b32 s{S_X}, s{S_W}, 2")
        A(f"  v_mov_b32 v{V_A}, s{S_X}")
        A("  s_mov_b64 exec, 1")
        A(f"  ds_write_b32 v{V_A}, v{V_C} offset:64")
        A("  s_mov_b64 exec, -1")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        A(f"  v_mov_b32 v{V_A}, 0")
        A(f"  ds_read_b128 v[{V_C + 1}:{V_C + 4}], v{V_A} offset:64")
        A("  s_waitcnt lgkmcnt(0)")
        # above = the totals of waves > w (higher bins); this wave crosses if above < K <= above + own
        A(f"  s_mov_b32 s{S_K2}, 0")
        for w in range(1, 4):
            A(f"  v_readfirstlane_b32 s{S_X}, v{V_C + 1 + w}")
            A(f"  s_cmp_lt_u32 s{S_W}, {w}")
            A(f"  s_cselect_b32 s{S_X}, s{S_X}, 0")
            A(f"  s_add_u32 s{S_K2}, s{S_K2}, s{S_X}")
        A(f"  s_cmp_ge_u32 s{S_K2}, {K_TOP}")
        A("  s_cbranch_scc1 .Lthr_done")                     # waves above hold K already
        # walk the lanes from 63 down: running += S_l until >= K
        for l in range(63, -1, -1):
            A(f"  v_readlane_b32 s{S_X}, v{V_B}, {l}")
            A(f"  s_add_u32 s{S_X + 1}, s{S_K2}, s{S_X}")
            A(f"  s_cmp_ge_u32 s{S_X + 1}, {K_TOP}")
            A(f"  s_cbranch_scc1 .Lthr_l{l}")
            A(f"  s_mov_b32 s{S_K2}, s{S_X + 1}")
        A("  s_branch .Lthr_done")                            # this wave doesn't cross (or no wave does)
        for l in range(63, -1, -1):
            A(f".Lthr_l{l}:")
            # lane l crosses: its bins 8 (64 w + l) + 7 .. + 0
            for b in range(7, -1, -1):
                A(f"  v_readlane_b32 s{S_X}, v{nb + b}, {l}")
                A(f"  s_add_u32 s{S_K2}, s{S_K2}, s{S_X}")
                A(f"  s_cmp_ge_u32 s{S_K2}, {K_TOP}")
                A(f"  s_cbranch_scc0 .Lthr_l{l}_{b}")
                A(f"  s_lshl_b32 s{S_X}, s{S_W}, 9")
                A(f"  s_add_u32 s{S_X}, s{S_X}, {8 * l + b}")
                A("  s_branch .Lthr_write")
                A(f".Lthr_l{l}_{b}:")
            A("  s_branch .Lthr_done")
        A(".Lthr_write:")
        A(f"  v_mov_b32 v{V_C}, s{S_X}")
        A(f"  v_mov_b32 v{V_A}, 0")
        A("  s_mov_b64 exec, 1")
        A(f"  ds_write_b32 v{V_A}, v{V_C} offset:96")
        A("  s_mov_b64 exec, -1")
        A(".Lthr_done:")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        A(f"  v_mov_b32 v{V_A}, 0")
        A(f"  ds_read_b32 v{V_C}, v{V_A} offset:96")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S_T}, v{V_C}")

    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A("  s_load_dwordx4 s[20:23], s[0:1], 64")              # lstride, cap, nclog, rows
    if THR:
        A(f"  s_load_dwordx4 s[{S_HIST}:{S_HIST + 3}], s[0:1], 80")    # hist, nhc
    if sub:
        A(f"  s_load_dwordx2 s[{S_H2}:{S_H2 + 1}], s[0:1], 96")      # hist2
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_lshlrev_b32 v{V_OFF}, 4, v{V_L}")
    for j in range(4):
        A(f"  v_lshl_add_u32 v{V_P[j]}, v{V_L}, 2, {j}")
    A(f"  v_readfirstlane_b32 s{S_W}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_W}, s{S_W}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_lshl_b32 s{S_X}, 1, s{S_NCLOG}")
    A(f"  s_sub_u32 s{S_X}, s{S_X}, 1")                     # NC - 1
    if XCD:                                                  # x = ((r >> 3) NC + c) 8 + (r & 7)
        A(f"  s_lshr_b32 s{S_X + 1}, s2, 3")
        A(f"  s_and_b32 s{S_C}, s{S_X + 1}, s{S_X}")
        A(f"  s_lshr_b32 s{S_R}, s{S_X + 1}, s{S_NCLOG}")
        A(f"  s_lshl_b32 s{S_R}, s{S_R}, 3")
        A(f"  s_and_b32 s{S_X + 2}, s2, 7")
        A(f"  s_add_u32 s{S_R}, s{S_R}, s{S_X + 2}")
    else:
        A(f"  s_lshr_b32 s{S_R}, s2, s{S_NCLOG}")
        A(f"  s_and_b32 s{S_C}, s2, s{S_X}")
    def start():
        A(f"  s_lshl_b32 s{S_START}, s{S_C}, 2")
        A(f"  s_add_u32 s{S_START}, s{S_START}, s{S_W}")
        A(f"  s_lshl_b32 s{S_START}, s{S_START}, {VPW.bit_length() - 1}")

    def load_vals(skip):
        """this wave's 4096 values of the chunk (none past the row's end: -> skip)"""
        A(f"  s_cmp_ge_u32 s{S_START}, s{S_E}")
        A(f"  s_cbranch_scc1 {skip}")
        A(f"  s_mul_i32 s{S_X}, s{S_R}, s{S_LSTR}")
        A(f"  s_mul_hi_u32 s{S_X + 1}, s{S_R}, s{S_LSTR}")
        A(f"  s_lshl_b32 s{S_X + 2}, s{S_START}, 2")
        A(f"  s_add_u32 s{S_X}, s{S_X}, s{S_X + 2}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_X + 1}, 0")
        A(f"  s_add_u32 s{S_RB}, s{S_LG}, s{S_X}")
        A(f"  s_addc_u32 s{S_RB + 1}, s{S_LG + 1}, s{S_X + 1}")
        for g in range(NL // 4):
            for k4 in range(4):
                k = 4 * g + k4
                A(f"  global_load_dwordx4 v[{VAL + 4 * k}:{VAL + 4 * k + 3}], v{V_OFF}, s[{S_RB}:{S_RB + 1}] "
                  f"offset:{1024 * k4}")
            A(f"  s_add_u32 s{S_RB}, s{S_RB}, 4096")
            A(f"  s_addc_u32 s{S_RB + 1}, s{S_RB + 1}, 0")

    def chunk_end(exit_label):
        """chunk S_C past the row's end (uniform across the CTA) -> exit_label"""
        A(f"  s_lshl_b32 s{S_X}, s{S_C}, {(4 * VPW).bit_length() - 1}")
        A(f"  s_cmp_ge_u32 s{S_X}, s{S_E}")
        A(f"  s_cbranch_scc1 {exit_label}")

    A(f"  s_mov_b32 s{S_TOT}, 0")
    A(f"  s_mov_b32 s{S_E}, 0")                              # rows past R: e = 0 (no values, no histogram)
    A(f"  s_mov_b32 s{S_T}, -1")                             # (and thr -1: no refinement)
    if LOOP:
        # v4: 2^nclog CTAs per row (from the row count), each looping over the row's 16k-value chunks
        # c, c + 2^nclog, ... (v2: one CTA per chunk of max_model_len: at 128-256 rows mostly empty CTAs)
        A(f"  s_cmp_ge_u32 s{S_R}, s23")                    # rows past R (XCD padding): nothing
        A("  s_cbranch_scc1 .Lend")
        A(f"  s_lshl_b32 s{S_X}, s{S_R}, 2")
        A(f"  s_load_dword s{S_E}, s[{S_ENDS}:{S_ENDS + 1}], s{S_X}")
        A(f"  s_load_dword s{S_T}, s[{S_THR}:{S_THR + 1}], s{S_X}")
        A(f"  s_lshl_b32 s{S_NCLOG + 1}, 1, s{S_NCLOG}")     # (s23 = rows no longer needed): CTAs per row
        A("  s_waitcnt lgkmcnt(0)")
        if ref:                                              # rows without refinement: nothing (CTA-uniform)
            A(f"  s_cmp_lt_i32 s{S_T}, 0")
            A("  s_cbranch_scc1 .Lend")
        if sub:
            A(f"  s_cmp_ge_i32 s{S_T}, {OVF}")
            A("  s_cbranch_scc1 .Lsub")
        A(".Lloop:")
        chunk_end(".Lend")
        start()
        load_vals(".Lloaded")
    else:
        start()
        skip = ".Lloaded" if THR or sub or ref else ".Lcounted_0"
        A(f"  s_cmp_ge_u32 s{S_R}, s23")                    # rows past R (XCD padding): no work, but the barriers
        A(f"  s_cbranch_scc1 {skip}")
        A(f"  s_lshl_b32 s{S_X}, s{S_R}, 2")
        A(f"  s_load_dword s{S_E}, s[{S_ENDS}:{S_ENDS + 1}], s{S_X}")
        A(f"  s_load_dword s{S_T}, s[{S_THR}:{S_THR + 1}], s{S_X}")
        A("  s_waitcnt lgkmcnt(0)")
        if ref:
            A(f"  s_cmp_lt_i32 s{S_T}, 0")
            A("  s_cbranch_scc1 .Lend")
        load_vals(skip)
    A(".Lloaded:")
    if THR:
        thresh()
    A("  s_waitcnt vmcnt(0)")
    if ref and not LOOP:
        A(f"  s_cmp_lt_i32 s{S_T}, 0")
        A("  s_cbranch_scc1 .Lend")
    if sub and not LOOP:                                     # flagged rows: the refinement's histogram instead
        A(f"  s_cmp_ge_i32 s{S_T}, {OVF}")
        A("  s_cbranch_scc1 .Lsub")

    def key(r):
        """V_A = the orderable u32 key of v{r}"""
        A(f"  v_ashrrev_i32 v{V_A}, 31, v{r}")
        A(f"  v_or_b32 v{V_A}, 0x80000000, v{V_A}")
        A(f"  v_xor_b32 v{V_A}, v{V_A}, v{r}")

    def pos_mask(k, j):
        """s[PM] = this load's lanes below the row's end"""
        if j == 0:
            A(f"  s_sub_u32 s{S_LIM}, s{S_E}, s{S_START}")
            A(f"  s_sub_u32 s{S_LIM}, s{S_LIM}, {256 * k}")
        A(f"  v_cmp_gt_i32 s[{S_PM}:{S_PM + 1}], s{S_LIM}, v{V_P[j]}")

    def sel(i, cls):
        k, j = divmod(i, 4)
        key(VAL + i)
        if cls == "ge":                                      # bin (key >> 21) >= thr (signed: -1 = every key)
            A(f"  v_lshrrev_b32 v{V_A}, 21, v{V_A}")
            A(f"  v_cmp_le_i32 vcc, s{S_T}, v{V_A}")
        else:                                                # 22-bit bins vs thr2: above / equal
            A(f"  v_lshrrev_b32 v{V_A}, 10, v{V_A}")
            A(f"  v_cmp_{'lt' if cls == 'gt' else 'eq'}_u32 vcc, s{S_T}, v{V_A}")
        pos_mask(k, j)
        A(f"  s_and_b64 vcc, vcc, s[{S_PM}:{S_PM + 1}]")

    classes = ["gt", "eq"] if ref else ["ge"]
    for ci, cls in enumerate(classes):
        sfx = f"_{ci}"
        lb = 32 * ci                                         # this class's LDS words
        cnt = S_CLEN if cls == "gt" else S_CNT               # its counter (gt: clen, from 0; eq / ge: cnt)
        nxt = (".Lnext" if LOOP else ".Lend") if ci == len(classes) - 1 else f".Lcls{ci + 1}"
        if ci:
            A(f"{f'.Lcls{ci}'}:")
        A(f"  s_mov_b32 s{S_TOT}, 0")
        A(f"  s_cmp_ge_u32 s{S_START}, s{S_E}")             # waves without values: counted 0 (all take the barriers)
        A(f"  s_cbranch_scc1 .Lcounted{sfx}")
        for i in range(4 * NL if "sel" not in KNOCK else 0):
            sel(i, cls)
            A(f"  s_bcnt1_i32_b64 s{S_X}, vcc")
            A(f"  s_add_u32 s{S_TOT}, s{S_TOT}, s{S_X}")
        A(f".Lcounted{sfx}:")
        # the CTA's counts through LDS: wave w's at lb + 4 w; barrier; every wave reads all four
        A(f"  v_mov_b32 v{V_B}, s{S_TOT}")
        A(f"  s_lshl_b32 s{S_X}, s{S_W}, 2")
        A(f"  v_mov_b32 v{V_A}, s{S_X}")
        A("  s_mov_b64 exec, 1")
        A(f"  ds_write_b32 v{V_A}, v{V_B} offset:{lb}")
        A("  s_mov_b64 exec, -1")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        A(f"  v_mov_b32 v{V_A}, 0")
        A(f"  ds_read_b128 v[{V_C + 1}:{V_C + 4}], v{V_A} offset:{lb}")
        A("  s_waitcnt lgkmcnt(0)")
        for w in range(4):
            A(f"  v_readfirstlane_b32 s{S_X + w}, v{V_C + 1 + w}")
        A(f"  s_mov_b32 s{S_RUN}, 0")                        # prefix: the counts of waves < w
        for w in range(1, 4):
            A(f"  s_cmp_lt_u32 {w - 1}, s{S_W}")
            A(f"  s_cselect_b32 s{S_LIM}, s{S_X + w - 1}, 0")
            A(f"  s_add_u32 s{S_RUN}, s{S_RUN}, s{S_LIM}")
        A(f"  s_add_u32 s{S_BASE}, s{S_X}, s{S_X + 1}")
        A(f"  s_add_u32 s{S_BASE}, s{S_BASE}, s{S_X + 2}")
        A(f"  s_add_u32 s{S_BASE}, s{S_BASE}, s{S_X + 3}")  # the CTA's total
        A(f"  s_cmp_eq_u32 s{S_BASE}, 0")
        A(f"  s_cbranch_scc1 {nxt}")                         # uniform across the CTA: no second barrier
        # wave 0: base = atomic add of the CTA's total -> LDS lb + 16; barrier
        A(f"  s_cmp_eq_u32 s{S_W}, 0")
        A(f"  s_cbranch_scc0 .Lwait{sfx}")
        A(f"  s_lshl_b32 s{S_X}, s{S_R}, 2")
        A(f"  v_mov_b32 v{V_A}, s{S_X}")
        A(f"  v_mov_b32 v{V_B}, s{S_BASE}")
        A("  s_mov_b64 exec, 1")
        if "atomic" in KNOCK:
            A(f"  v_mov_b32 v{V_C}, 0")
        else:
            A(f"  global_atomic_add v{V_C}, v{V_A}, v{V_B}, s[{cnt}:{cnt + 1}] sc0{'' if XCD else ' sc1'}")
            A("  s_waitcnt vmcnt(0)")
        A(f"  v_mov_b32 v{V_A}, {lb + 16}")
        A(f"  ds_write_b32 v{V_A}, v{V_C}")
        if cls != "gt":                                      # (gt: < K keys, always fits)
            A(f"  v_readfirstlane_b32 s{S_X}, v{V_C}")
            A(f"  s_add_u32 s{S_X}, s{S_X}, s{S_BASE}")
            A(f"  s_cmp_le_u32 s{S_X}, s{S_CAP}")
            A(f"  s_cbranch_scc1 .Lnoov{sfx}")
            A(f"  v_mov_b32 v{V_B}, 1")
            A(f"  v_mov_b32 v{V_A}, 0")
            A(f"  global_atomic_umax v{V_A}, v{V_B}, s[{S_STAT}:{S_STAT + 1}] sc1")
            A(f".Lnoov{sfx}:")
        A("  s_mov_b64 exec, -1")
        A("  s_waitcnt lgkmcnt(0)")
        A(f".Lwait{sfx}:")
        A("  s_barrier")
        A(f"  v_mov_b32 v{V_A}, {lb + 16}")
        A(f"  ds_read_b32 v{V_B}, v{V_A}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S_X}, v{V_B}")
        A(f"  s_add_u32 s{S_RUN}, s{S_RUN}, s{S_X}")         # this wave's first slot
        A(f"  s_cmp_eq_u32 s{S_TOT}, 0")
        A(f"  s_cbranch_scc1 {nxt}")
        A(f"  s_mul_i32 s{S_X}, s{S_R}, s{S_CAP}")
        A(f"  s_lshl_b32 s{S_X}, s{S_X}, 2")
        A(f"  s_add_u32 s{S_CB}, s{S_CVAL}, s{S_X}")
        A(f"  s_addc_u32 s{S_CB + 1}, s{S_CVAL + 1}, 0")
        A(f"  s_add_u32 s{S_CB + 2}, s{S_CPOS}, s{S_X}")
        A(f"  s_addc_u32 s{S_CB + 3}, s{S_CPOS + 1}, 0")
        for i in range(4 * NL if "pass2" not in KNOCK else 0):
            k, j = divmod(i, 4)
            skip = f".Ls{i}{sfx}"
            sel(i, cls)
            A(f"  s_bcnt1_i32_b64 s{S_X}, vcc")
            A(f"  s_cmp_eq_u32 s{S_X}, 0")                     # (not vccz: vcc was last written by SALU)
            A(f"  s_cbranch_scc1 {skip}")
            A(f"  v_mbcnt_lo_u32_b32 v{V_B}, vcc_lo, 0")
            A(f"  v_mbcnt_hi_u32_b32 v{V_B}, vcc_hi, v{V_B}")
            A(f"  v_add_u32 v{V_B}, s{S_RUN}, v{V_B}")
            A(f"  v_cmp_gt_u32 s[{S_PM}:{S_PM + 1}], s{S_CAP}, v{V_B}")
            A(f"  s_and_b64 exec, vcc, s[{S_PM}:{S_PM + 1}]")
            A(f"  v_lshlrev_b32 v{V_B}, 2, v{V_B}")
            A(f"  s_add_u32 s{S_X + 1}, s{S_START}, {256 * k}")
            A(f"  v_add_u32 v{V_C}, s{S_X + 1}, v{V_P[j]}")
            A(f"  global_store_dword v{V_B}, v{VAL + i}, s[{S_CB}:{S_CB + 1}]")
            A(f"  global_store_dword v{V_B}, v{V_C}, s[{S_CB + 2}:{S_CB + 3}]")
            A("  s_mov_b64 exec, -1")
            A(f"  s_add_u32 s{S_RUN}, s{S_RUN}, s{S_X}")
            A(f"{skip}:")
    if LOOP:
        A(".Lnext:")
        A("  s_barrier")                                     # (the LDS words are reused by the next chunk)
        A(f"  s_add_u32 s{S_C}, s{S_C}, s{S_NCLOG + 1}")
        A("  s_branch .Lloop")
    A(".Lend:")
    A("  s_endpgm")
    if sub:
        # flagged row (CTA-uniform): LDS histogram of bin B1's keys on bits 20..10, flushed into hist2[r]
        A(".Lsub:")
        A(f"  s_sub_u32 s{S_T}, s{S_T}, {OVF}")              # B1
        z = VAL + 4 * NL                                     # 4 spare VGPRs (even: a b128 source)
        for i in range(4):
            A(f"  v_mov_b32 v{z + i}, 0")
        A(f"  v_lshlrev_b32 v{V_C + 2}, 5, v{V_TID}")         # 32 t: this thread's 8 bins
        A(f"  ds_write_b128 v{V_C + 2}, v[{z}:{z + 3}]")
        A(f"  ds_write_b128 v{V_C + 2}, v[{z}:{z + 3}] offset:16")
        A(f"  v_mov_b32 v{V_C}, 1")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        if LOOP:
            A(".Lsub_loop:")
            chunk_end(".Lsub_done")
            start()
            load_vals(".Lsub_next")
            A("  s_waitcnt vmcnt(0)")
        else:
            A(f"  s_cmp_ge_u32 s{S_START}, s{S_E}")
            A("  s_cbranch_scc1 .Lsub_added")
        for i in range(4 * NL):
            k, j = divmod(i, 4)
            key(VAL + i)
            A(f"  v_lshrrev_b32 v{V_B}, 21, v{V_A}")
            A(f"  v_cmp_eq_u32 vcc, s{S_T}, v{V_B}")
            pos_mask(k, j)
            A(f"  s_and_b64 exec, vcc, s[{S_PM}:{S_PM + 1}]")
            A(f"  v_bfe_u32 v{V_B}, v{V_A}, 10, 11")
            A(f"  v_lshlrev_b32 v{V_B}, 2, v{V_B}")
            A(f"  ds_add_u32 v{V_B}, v{V_C}")
            A("  s_mov_b64 exec, -1")
        if LOOP:
            A(".Lsub_next:")
            A(f"  s_add_u32 s{S_C}, s{S_C}, s{S_NCLOG + 1}")
            A("  s_branch .Lsub_loop")
            A(".Lsub_done:")
        else:
            A(".Lsub_added:")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        A(f"  ds_read_b128 v[{VAL}:{VAL + 3}], v{V_C + 2}")
        A(f"  ds_read_b128 v[{VAL + 4}:{VAL + 7}], v{V_C + 2} offset:16")
        A(f"  s_lshl_b32 s{S_X}, s{S_R}, 13")                # row x 8 KB
        A(f"  s_add_u32 s{S_X + 2}, s{S_H2}, s{S_X}")
        A(f"  s_addc_u32 s{S_X + 3}, s{S_H2 + 1}, 0")
        A("  s_waitcnt lgkmcnt(0)")
        for b in range(8):
            A(f"  v_cmp_ne_u32 vcc, 0, v{VAL + b}")
            A("  s_and_saveexec_b64 s[{0}:{1}], vcc".format(S_PM, S_PM + 1))
            A(f"  global_atomic_add v{V_C + 2}, v{VAL + b}, s[{S_X + 2}:{S_X + 3}] offset:{4 * b}{'' if XCD else ' sc1'}")
            A("  s_mov_b64 exec, -1")
        A("  s_endpgm")
    return kernel_source(name, c, KA, lds=8192 if sub else 128, vgprs=HV + 8 * NHC if THR else NV, agprs=0, sgprs=64,
                         block=256)


_k = {}


def kernel(mode="cmp"):
    if mode not in _k:
        src = source(mode=mode)
        _k[mode] = Kernel(src.split(".globl ")[1].split()[0], src, KA)
    return _k[mode]


def nclog_for(max_model_len: int, rows: int = 0) -> int:
    """log2 CTAs per row: v2 one per 16k-value chunk of max_model_len; v4 (LOOP) at most that, ~2048 CTAs in all"""
    nl = max(0, (-(-max_model_len // (4 * VPW)) - 1).bit_length())
    if LOOP and rows:
        nl = min(nl, max(0, (max(1, 2048 // (-(-rows // 8) * 8)) - 1).bit_length()))
    return nl


def compact(logits, ends, thr, cnt, clen, cval, cpos, status, cap, hist=None, hist2=None, mode="cmp"):
    """the drop-in for dtopk's compaction (logits [R, W] fp32 rows of stride lstride floats); with REFINE, hist2 [R,
    2048] u32 (zeroed by dtopk's threshold kernel) takes flagged rows' histograms; mode "ref": the refinement's
    compaction (thr = thresh2's thr2)"""
    R, W = logits.shape
    assert W % VPW == 0, f"dcmp reads whole {VPW}-value blocks: row width {W}"
    assert hist2 is not None or not REFINE or mode == "ref"
    nl = nclog_for(W, R)
    grid = (-(-R // 8) * 8 << nl) if XCD else (R << nl)
    kernel(mode)(grid, 256, lg=logits, ends=ends, thr=thr, cnt=cnt, cval=cval, cpos=cpos, status=status, clen=clen,
                 lstride=logits.stride(0) * 4, cap=cap, nclog=nl, rows=R, hist=cnt if hist is None else hist, nhc=NHC,
                 hist2=cnt if hist2 is None else hist2)


# ---------------------------------------------------------------------------------------------------------------
# The threshold in asm, replacing dtopk's Triton `_thresh_kernel` (11 µs per call: its copies' re-zero
# had to wait behind a barrier after the reductions, see there). One CTA of 4 waves per row: thread t holds bins
# 8 t .. 8 t + 7 of the row's NHC histogram copies (32 dwordx4 loads in flight), sums them, re-zeroes the copies
# after s_waitcnt (the loads have landed: no race), then the crossing search of `thresh()` above (wave totals by
# SALU, LDS exchange, the crossing wave walks its lanes and the crossing lane's bins). Out: thr[r] (the bin of the
# K-th largest key, -1: < K keys; + OVF when refining and the bins >= it hold > cap keys), cnt[r] (K for a flagged
# row: the eq-class counter, else 0), clen[r] = 0, above[r] (keys in the bins above), hist2[r] zeroed.

KT = KArgs(("hist", "ptr"), ("thr", "ptr"), ("cnt", "ptr"), ("clen", "ptr"), ("above", "ptr"), ("hist2", "ptr"),
           ("cap", "u32"), ("refine", "u32"))
TV = 16                                          # 16 .. 16 + 8 NHC: this thread's bins, per copy
TZ = TV + 8 * NHC                                # 4 zeros (a b128 store source)
TNV = TZ + 4


def source_thr(name="dthr"):
    c = []
    A = c.append
    S_HB, S_THR_, S_CNT_, S_CLEN_, S_AB, S_H2_ = 4, 6, 8, 10, 12, 14
    S_CAP_, S_REF = 16, 17
    S_W_, S_RUN_, S_X_, S_B0 = 20, 21, 22, 24          # s[24:25] the copies' base; temps s22, s23
    nb = TV
    A("  s_load_dwordx8 s[4:11], s[0:1], 0")             # (56 B of kernargs)
    A("  s_load_dwordx4 s[12:15], s[0:1], 32")
    A("  s_load_dwordx2 s[16:17], s[0:1], 48")
    A(f"  v_readfirstlane_b32 s{S_W_}, v0")
    A(f"  s_lshr_b32 s{S_W_}, s{S_W_}, 6")
    A(f"  v_lshlrev_b32 v{V_A}, 5, v0")                 # 32 t
    for i in range(4):
        A(f"  v_mov_b32 v{TZ + i}, 0")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_mul_i32 s{S_X_}, s2, {NHC * 8192}")          # row x NHC copies x 8 KB (< 2^32 for <= 32k rows)
    A(f"  s_add_u32 s{S_B0}, s{S_HB}, s{S_X_}")
    A(f"  s_addc_u32 s{S_B0 + 1}, s{S_HB + 1}, 0")
    for cp in range(NHC):
        A(f"  global_load_dwordx4 v[{nb + 8 * cp}:{nb + 8 * cp + 3}], v{V_A}, s[{S_B0}:{S_B0 + 1}]")
        A(f"  global_load_dwordx4 v[{nb + 8 * cp + 4}:{nb + 8 * cp + 7}], v{V_A}, s[{S_B0}:{S_B0 + 1}] offset:16")
        A(f"  s_add_u32 s{S_B0}, s{S_B0}, 8192")
        A(f"  s_addc_u32 s{S_B0 + 1}, s{S_B0 + 1}, 0")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_add_u32 s{S_B0}, s{S_HB}, s{S_X_}")         # the copies again: re-zero them (the loads have landed)
    A(f"  s_addc_u32 s{S_B0 + 1}, s{S_HB + 1}, 0")
    for cp in range(NHC):
        A(f"  global_store_dwordx4 v{V_A}, v[{TZ}:{TZ + 3}], s[{S_B0}:{S_B0 + 1}]")
        A(f"  global_store_dwordx4 v{V_A}, v[{TZ}:{TZ + 3}], s[{S_B0}:{S_B0 + 1}] offset:16")
        A(f"  s_add_u32 s{S_B0}, s{S_B0}, 8192")
        A(f"  s_addc_u32 s{S_B0 + 1}, s{S_B0 + 1}, 0")
    A(f"  s_cmp_eq_u32 s{S_REF}, 0")                    # hist2[r] zeroed (refining)
    A("  s_cbranch_scc1 .Lsum")
    A(f"  s_lshl_b32 s{S_X_}, s2, 13")
    A(f"  s_add_u32 s{S_B0}, s{S_H2_}, s{S_X_}")
    A(f"  s_addc_u32 s{S_B0 + 1}, s{S_H2_ + 1}, 0")
    A(f"  global_store_dwordx4 v{V_A}, v[{TZ}:{TZ + 3}], s[{S_B0}:{S_B0 + 1}]")
    A(f"  global_store_dwordx4 v{V_A}, v[{TZ}:{TZ + 3}], s[{S_B0}:{S_B0 + 1}] offset:16")
    A(".Lsum:")
    for cp in range(1, NHC):
        for b in range(8):
            A(f"  v_add_u32 v{nb + b}, v{nb + b}, v{nb + 8 * cp + b}")
    # LDS: 64 + 4 w wave totals; 96 thr (-1 default, wave 0), 100 tot, 104 the crossing bin's count
    A(f"  s_cmp_eq_u32 s{S_W_}, 0")
    A("  s_cbranch_scc0 .Lthr_init")
    A(f"  v_mov_b32 v{V_C}, -1")
    A(f"  v_mov_b32 v{V_B}, 0")
    A("  s_mov_b64 exec, 1")
    A(f"  ds_write_b32 v{V_B}, v{V_C} offset:96")
    A(f"  ds_write_b32 v{V_B}, v{V_B} offset:100")
    A(f"  ds_write_b32 v{V_B}, v{V_B} offset:104")
    A("  s_mov_b64 exec, -1")
    A(".Lthr_init:")
    A(f"  v_add_u32 v{V_B}, v{nb}, v{nb + 1}")
    for b in range(2, 8):
        A(f"  v_add_u32 v{V_B}, v{V_B}, v{nb + b}")       # S_t
    A(f"  s_mov_b32 s{S_RUN_}, 0")
    for l in range(64):
        A(f"  v_readlane_b32 s{S_X_}, v{V_B}, {l}")
        A(f"  s_add_u32 s{S_RUN_}, s{S_RUN_}, s{S_X_}")
    A(f"  v_mov_b32 v{V_C}, s{S_RUN_}")
    A(f"  s_lshl_b32 s{S_X_}, s{S_W_}, 2")
    A(f"  v_mov_b32 v{V_P[0]}, s{S_X_}")
    A("  s_mov_b64 exec, 1")
    A(f"  ds_write_b32 v{V_P[0]}, v{V_C} offset:64")
    A("  s_mov_b64 exec, -1")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  v_mov_b32 v{V_P[0]}, 0")
    A(f"  ds_read_b128 v[{V_C + 1}:{V_C + 4}], v{V_P[0]} offset:64")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_mov_b32 s{S_RUN_}, 0")                        # the totals of waves > w (higher bins)
    for w in range(1, 4):
        A(f"  v_readfirstlane_b32 s{S_X_}, v{V_C + 1 + w}")
        A(f"  s_cmp_lt_u32 s{S_W_}, {w}")
        A(f"  s_cselect_b32 s{S_X_}, s{S_X_}, 0")
        A(f"  s_add_u32 s{S_RUN_}, s{S_RUN_}, s{S_X_}")
    A(f"  s_cmp_ge_u32 s{S_RUN_}, {K_TOP}")
    A("  s_cbranch_scc1 .Lthr_done")
    for l in range(63, -1, -1):
        A(f"  v_readlane_b32 s{S_X_}, v{V_B}, {l}")
        A(f"  s_add_u32 s{S_X_ + 1}, s{S_RUN_}, s{S_X_}")
        A(f"  s_cmp_ge_u32 s{S_X_ + 1}, {K_TOP}")
        A(f"  s_cbranch_scc1 .Lthr_l{l}")
        A(f"  s_mov_b32 s{S_RUN_}, s{S_X_ + 1}")
    A("  s_branch .Lthr_done")
    for l in range(63, -1, -1):
        A(f".Lthr_l{l}:")
        for b in range(7, -1, -1):
            A(f"  v_readlane_b32 s{S_X_}, v{nb + b}, {l}")
            A(f"  s_add_u32 s{S_RUN_}, s{S_RUN_}, s{S_X_}")
            A(f"  s_cmp_ge_u32 s{S_RUN_}, {K_TOP}")
            A(f"  s_cbranch_scc0 .Lthr_l{l}_{b}")
            A(f"  s_lshl_b32 s{S_X_ + 1}, s{S_W_}, 9")
            A(f"  s_add_u32 s{S_X_ + 1}, s{S_X_ + 1}, {8 * l + b}")
            A("  s_branch .Lthr_write")
            A(f".Lthr_l{l}_{b}:")
        A("  s_branch .Lthr_done")
    A(".Lthr_write:")                                  # bin s23, tot s21, its count s22
    A(f"  v_mov_b32 v{V_C}, s{S_X_ + 1}")
    A(f"  v_mov_b32 v{V_C + 1}, s{S_RUN_}")
    A(f"  v_mov_b32 v{V_C + 2}, s{S_X_}")
    A(f"  v_mov_b32 v{V_P[0]}, 0")
    A("  s_mov_b64 exec, 1")
    A(f"  ds_write_b32 v{V_P[0]}, v{V_C} offset:96")
    A(f"  ds_write_b32 v{V_P[0]}, v{V_C + 1} offset:100")
    A(f"  ds_write_b32 v{V_P[0]}, v{V_C + 2} offset:104")
    A("  s_mov_b64 exec, -1")
    A(".Lthr_done:")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_W_}, 0")                     # wave 0 writes the row's outputs
    A("  s_cbranch_scc0 .Lend")
    A(f"  v_mov_b32 v{V_P[0]}, 0")
    A(f"  ds_read_b32 v{V_C}, v{V_P[0]} offset:96")
    A(f"  ds_read_b32 v{V_C + 1}, v{V_P[0]} offset:100")
    A(f"  ds_read_b32 v{V_C + 2}, v{V_P[0]} offset:104")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_X_}, v{V_C}")         # bin
    A(f"  v_readfirstlane_b32 s{S_RUN_}, v{V_C + 1}")   # tot
    A(f"  v_readfirstlane_b32 s{S_X_ + 1}, v{V_C + 2}")  # its count
    A(f"  s_sub_u32 s{S_X_ + 1}, s{S_RUN_}, s{S_X_ + 1}")  # above
    A(f"  s_mov_b32 s{S_B0}, 0")                        # cnt
    A(f"  s_cmp_eq_u32 s{S_REF}, 0")
    A("  s_cbranch_scc1 .Lout")
    A(f"  s_cmp_lt_i32 s{S_X_}, 0")
    A("  s_cbranch_scc1 .Lout")
    A(f"  s_cmp_gt_u32 s{S_RUN_}, s{S_CAP_}")
    A("  s_cbranch_scc0 .Lout")
    A(f"  s_add_u32 s{S_X_}, s{S_X_}, {OVF}")            # flagged
    A(f"  s_mov_b32 s{S_B0}, {K_TOP}")
    A(".Lout:")
    A(f"  s_lshl_b32 s{S_B0 + 1}, s2, 2")
    A(f"  v_mov_b32 v{V_A}, s{S_B0 + 1}")
    A(f"  v_mov_b32 v{V_C}, s{S_X_}")
    A(f"  v_mov_b32 v{V_C + 1}, s{S_B0}")
    A(f"  v_mov_b32 v{V_C + 2}, 0")
    A(f"  v_mov_b32 v{V_C + 3}, s{S_X_ + 1}")
    A("  s_mov_b64 exec, 1")
    A(f"  global_store_dword v{V_A}, v{V_C}, s[{S_THR_}:{S_THR_ + 1}]")
    A(f"  global_store_dword v{V_A}, v{V_C + 1}, s[{S_CNT_}:{S_CNT_ + 1}]")
    A(f"  global_store_dword v{V_A}, v{V_C + 2}, s[{S_CLEN_}:{S_CLEN_ + 1}]")
    A(f"  global_store_dword v{V_A}, v{V_C + 3}, s[{S_AB}:{S_AB + 1}]")
    A("  s_mov_b64 exec, -1")
    A(".Lend:")
    A("  s_endpgm")
    return kernel_source(name, c, KT, lds=128, vgprs=TNV, agprs=0, sgprs=32, block=256)


def threshold(hist, thr, cnt, clen, above, hist2, rows, cap, refine=True):
    """the drop-in for dtopk's `_thresh_kernel` (hist [rows, NHC, 2048] u32, re-zeroed here)"""
    if "thr" not in _k:
        src = source_thr()
        _k["thr"] = Kernel("dthr", src, KT)
    _k["thr"](rows, 256, hist=hist, thr=thr, cnt=cnt, clen=clen, above=above, hist2=hist2, cap=cap,
              refine=int(refine))
