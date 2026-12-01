"""The DCP decode indexer's local top-2048 in one launch: one CTA of 16 waves per row, in place of
dtopk.Select's chain (threshold, compaction, refinement, select, remap) + dmerge.pack:

    ti, sc = select(logits, lens, hist, R)   # [R, 2048] positions (-1 pads) and their scores (-inf pads): the score
                                             # all-gather's input as is

1. threshold: thread t sums bins 2047 - 2t and 2046 - 2t over dlog v3's NHC histogram copies ([R, NHC, 2048] u32 of
   orderable key >> 21, below each row's length) and re-zeroes them (after its loads landed); an LDS prefix scan over
   the threads (= the bins from the top) finds t1, the bin of the 2048th largest key.
2. compaction: the row through a buffer resource (num_records = the row's length: reads past it give 0, never past
   the allocation), 4 elements a lane, the keys with bin >= t1 into the row's candidate scratch (value, position),
   one LDS atomic a wave a chunk for the slot base; more than CAP: a 2048-bin LDS histogram of (key >> 10) & 2047
   inside t1, the same scan (t2), a second compaction of bin > t1 or (bin t1 and sub >= t2) (still more: the
   candidates past CAP of the 22-bit bucket are dropped: ties to 22 key bits, as dtopk).
3. select: ../../asm/idx_topk.py's exact radix top-k (k 2048, 16 waves x 4 loads, CAP 16384 candidates in VGPRs,
   blk_out, embedded with pre=True: n = min(count, CAP)), its copy-out patched to write each selected candidate's
   position (cpos[e]) and value (cval[e]).
"""

import re

from ...asm import idx_topk
from ...asm.kmod import KArgs, Kernel, kernel_source

NW, NL, K = 16, 4, 2048
T = 64 * NW
CAP = 4 * NL * T                        # 16384
NHC = 16
NB = 2048
KA = KArgs(*idx_topk.KA.args, ("lg", "ptr"), ("rl", "ptr"), ("sc", "ptr"), ("lgs", "u32"))
assert KA.off["lg"] == 80 and KA.off["lgs"] == 104
# LDS (before the body; the body re-initializes its own): the scan [T] u32, t1 / count slots, the refinement histogram
L_SCAN = 2048                           # (the scan reads L_SCAN + 4 t - 4 d, d <= 512: offsets stay >= 0)
L_T1, L_CNT, L_A, L_H2 = L_SCAN + 4 * T, L_SCAN + 4 * T + 4, L_SCAN + 4 * T + 8, L_SCAN + 4 * T + 16
# SGPRs kept across the body: s[62:63] cpos row (dtk's), s[64:65] sc row, s[66:67] cval row (stamps unused)
S_CPOS, S_SC, S_CVAL = 62, 64, 66
# front-end SGPRs (free before the body): s[48:55] lg, rl, sc, lgs (the compaction's 4 lane masks once they are
# copied out), s56 n, s57 t1 (level 2: its t1), s[68:71] the row's buffer resource, s[72:73] the hist row (then a
# temp pair), s[74:75] exec saves, s76 temp, s77 chunk start, s78 the wave's total / slot base, s79 t2
S_N, S_T1, S_RSRC, S_TMP = 56, 57, 68, 76
STOP = __import__("os").environ.get("DLSEL_STOP", "")   # debug: end after "scan" / "compact" (phase timing)
NB_CH = 8                               # compaction: chunks (4096 elements) in flight a batch
VD = 64                                 # their data: v[64:96]


def _front(A, nops):
    """the threshold, the compaction and the refinement; leaves n = min(count, CAP) in s25, req s26, valid s27"""
    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A(f"  s_load_dwordx4 s[20:23], s[0:1], {idx_topk.KA.off['lstride']:#x}")
    A(f"  s_load_dwordx8 s[48:55], s[0:1], {KA.off['lg']:#x}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_lshl_b32 s76, s2, 2")
    A(f"  s_load_dword s{S_N}, s[50:51], s76")                       # n = the row's length
    # persistent row bases: cpos / cval (s16 / s4 + row CAP 4), sc (s52 + row K 4)
    for dst, base, stride in ((S_CPOS, 16, CAP * 4), (S_CVAL, 4, CAP * 4), (S_SC, 52, K * 4)):
        A(f"  s_mul_i32 s77, s2, {stride}")
        A(f"  s_mul_hi_u32 s78, s2, {stride}")
        A(f"  s_add_u32 s{dst}, s{base}, s77")
        A(f"  s_addc_u32 s{dst + 1}, s{base + 1}, s78")
    # hist row (s12 + row NHC 8192) -> s[72:73]; the logits row resource s[68:71] (base lg + row lgs, n 4 bytes)
    A(f"  s_mul_i32 s77, s2, {NHC * NB * 4}")
    A(f"  s_mul_hi_u32 s78, s2, {NHC * NB * 4}")
    A("  s_add_u32 s72, s12, s77")
    A("  s_addc_u32 s73, s13, s78")
    A("  s_mul_i32 s77, s2, s54")
    A("  s_mul_hi_u32 s78, s2, s54")
    A("  s_add_u32 s68, s48, s77")
    A("  s_addc_u32 s69, s49, s78")
    A("  s_and_b32 s69, s69, 0xffff")
    A(f"  s_mov_b32 s71, {idx_topk.RSRC3 if hasattr(idx_topk, 'RSRC3') else 0x00020000:#x}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_lshl_b32 s70, s{S_N}, 2")                                # num_records = n 4 B
    # ---- 1: the 11-bit threshold from dlog's histogram copies; thread t: bins b_lo = 2046 - 2t, b_lo + 1
    A("  v_lshlrev_b32 v1, 3, v0")
    A(f"  v_sub_u32 v1, {4 * (NB - 2)}, v1")                          # 4 b_lo
    A("  v_mov_b32 v2, 0")
    A("  v_mov_b32 v3, 0")
    A("  s_mov_b64 s[74:75], s[72:73]")
    for cp in range(NHC):
        A(f"  global_load_dwordx2 v[{4 + 2 * cp}:{5 + 2 * cp}], v1, s[74:75]")
        A(f"  s_add_u32 s74, s74, {NB * 4}")
        A("  s_addc_u32 s75, s75, 0")
    A("  s_waitcnt vmcnt(0)")
    for cp in range(NHC):
        A(f"  v_add_u32 v2, v2, v{4 + 2 * cp}")                     # h(b_lo)
        A(f"  v_add_u32 v3, v3, v{5 + 2 * cp}")                     # h(b_hi)
    A("  v_mov_b32 v36, 0")
    A("  v_mov_b32 v37, 0")
    A("  s_mov_b64 s[74:75], s[72:73]")
    for cp in range(NHC):                                           # re-zero (the loads above landed)
        A("  global_store_dwordx2 v1, v[36:37], s[74:75]")
        A(f"  s_add_u32 s74, s74, {NB * 4}")
        A("  s_addc_u32 s75, s75, 0")
    _scan_find(A, "v2", "v3", "v1", t1_shift=2, label="a")         # -> LDS t1 (bin), A (keys above)
    if STOP == "scan":
        A("  s_endpgm")
    A("  ds_read_b32 v10, v36 offset:%d" % L_T1)
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_T1}, v10")
    # ---- 2: compaction of bin >= t1 (level 1)
    _compact(A, level=1, label="c1")
    if STOP == "compact":
        A("  s_endpgm")
    A("  ds_read_b32 v10, v36 offset:%d" % L_CNT)
    A("  s_waitcnt lgkmcnt(0)")
    A("  v_readfirstlane_b32 s76, v10")
    A(f"  s_cmp_le_u32 s76, {CAP}")
    A("  s_cbranch_scc1 .Lfront_done")
    # ---- refinement: the 2048-bin histogram of (key >> 10) & 2047 inside t1, its threshold t2, recompaction
    A("  v_mov_b32 v10, 0")
    A("  v_mov_b32 v11, 0")
    A("  v_lshlrev_b32 v12, 3, v0")
    A(f"  ds_write_b64 v12, v[10:11] offset:{L_H2}")              # 1024 threads x 2 bins = 2048 bins zeroed
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    _hist2(A)
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A("  v_lshlrev_b32 v1, 3, v0")
    A(f"  v_sub_u32 v1, {4 * (NB - 2)}, v1")                          # 4 b_lo, the same thread / bin map
    A(f"  ds_read_b64 v[2:3], v1 offset:{L_H2}")
    A("  s_waitcnt lgkmcnt(0)")
    # level 2 needs K - A1 (A1 = keys above t1, from level 1): the scan's target from LDS
    _scan_find(A, "v2", "v3", "v1", t1_shift=2, label="b", need_lds=True)
    A("  ds_read_b32 v10, v36 offset:%d" % L_T1)
    A("  s_waitcnt lgkmcnt(0)")
    A("  v_readfirstlane_b32 s79, v10")                               # t2
    _compact(A, level=2, label="c2")
    A(".Lfront_done:")
    A("  ds_read_b32 v10, v36 offset:%d" % L_CNT)
    A("  s_waitcnt lgkmcnt(0)")
    A("  v_readfirstlane_b32 s25, v10")
    A(f"  s_min_u32 s25, s25, {CAP}")
    A("  s_mov_b32 s26, 0")
    A("  s_mov_b32 s27, 1")
    A("  s_barrier")


def _scan_find(A, vlo, vhi, vaddr, t1_shift, label, need_lds=False):
    """thread t holds the counts of bins b_lo = 2046 - 2t (vlo) and b_lo + 1 (vhi) (thread order = bins from the
    top): find the bin where the count from the top crosses the target (K, or K - A1 from LDS when need_lds), write it
    to L_T1 and (level 1) the count of keys above it to L_A. Waves reduce their 128 bins (DPP + permlane swaps), the
    16 wave totals go through LDS into SGPRs, each wave its prefix; the crossing wave walks its lanes (readlane)."""
    def nops(n):
        A(f"  s_nop {n - 1}")
    A("  v_mov_b32 v36, 0")
    A(f"  v_add_u32 v20, {vlo}, {vhi}")                              # s_t
    A("  v_mov_b32 v29, v20")
    for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_ror:4", "row_ror:8"):
        A("  v_mov_b32 v22, v29")
        nops(2)
        A(f"  v_add_u32_dpp v29, v22, v29 {ctl} row_mask:0xf bank_mask:0xf")
    for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
        A("  v_mov_b32 v22, v29")
        nops(2)
        A(f"  {sw} v29, v22")
        nops(4)
        A("  v_add_u32 v29, v29, v22")                                # the wave's total in every lane
    A("  v_readfirstlane_b32 s52, v0")
    A("  s_lshr_b32 s52, s52, 6")                                     # wave (s52: free here at both levels)
    A("  v_mbcnt_lo_u32_b32 v33, -1, 0")
    A("  v_mbcnt_hi_u32_b32 v33, -1, v33")                            # lane
    A("  v_cmp_eq_u32 vcc, 0, v33")
    A("  s_and_saveexec_b64 s[74:75], vcc")
    A("  s_lshl_b32 s77, s52, 2")
    A("  v_mov_b32 v21, s77")
    A(f"  ds_write_b32 v21, v29 offset:{L_SCAN}")
    A("  v_cmp_eq_u32 vcc, 0, v0")
    A("  s_and_b64 exec, exec, vcc")
    A(f"  ds_write_b32 v36, v36 offset:{L_T1}")                    # t1 = 0 (fewer than K keys: take every bin)
    A("  s_mov_b64 exec, s[74:75]")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    # the target (s78)
    if need_lds:
        A(f"  ds_read_b32 v23, v36 offset:{L_A}")
        A("  s_waitcnt lgkmcnt(0)")
        A("  v_readfirstlane_b32 s78, v23")
        A(f"  s_sub_u32 s78, {K}, s78")
    else:
        A(f"  s_mov_b32 s78, {K}")
    # P = the totals of the waves before this one (lanes 0..15 read the 16 totals)
    A("  v_lshlrev_b32 v21, 2, v33")
    A(f"  ds_read_b32 v23, v21 offset:{L_SCAN}")                   # (lanes >= 16 read past: unused)
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_mov_b32 s77, 0")                                           # P
    for i in range(NW):
        A(f"  v_readlane_b32 s{S_TMP}, v23, {i}")
        A(f"  s_cmp_lt_u32 {i}, s52")
        A(f"  s_cselect_b32 s{S_TMP}, s{S_TMP}, 0")
        A(f"  s_add_u32 s77, s77, s{S_TMP}")
    # this wave crosses iff P < target <= P + total
    A("  v_readfirstlane_b32 s{0}, v29".format(S_TMP))
    A(f"  s_add_u32 s{S_TMP}, s77, s{S_TMP}")
    A(f"  s_cmp_ge_u32 s{S_TMP}, s78")
    A(f"  s_cbranch_scc0 .L{label}nocross")
    A("  s_cmp_lt_u32 s77, s78")
    A(f"  s_cbranch_scc0 .L{label}nocross")
    # walk the lanes: s77 = the count before lane l
    for l in range(64):
        A(f"  v_readlane_b32 s{S_TMP}, v20, {l}")
        A(f"  s_add_u32 s{S_TMP}, s77, s{S_TMP}")
        A(f"  s_cmp_ge_u32 s{S_TMP}, s78")
        A(f"  s_cbranch_scc1 .L{label}lane{l}")
        A(f"  s_mov_b32 s77, s{S_TMP}")
    A(f"  s_branch .L{label}nocross")                                 # (not reached)
    for l in range(64):
        A(f".L{label}lane{l}:")
        A(f"  v_readlane_b32 s{S_TMP}, {vhi}, {l}")                    # h(b_hi) of that lane
        A(f"  s_mov_b32 s49, {l}")
        A(f"  s_branch .L{label}found")
    A(f".L{label}found:")
    # t = 64 wave + l; b_lo = 2046 - 2 t; crossing in b_hi if before + h_hi >= target
    A("  s_lshl_b32 s48, s52, 6")
    A("  s_add_u32 s48, s48, s49")
    A("  s_lshl_b32 s48, s48, 1")
    A(f"  s_sub_u32 s48, {NB - 2}, s48")                              # b_lo
    A(f"  s_add_u32 s49, s77, s{S_TMP}")                              # before + h_hi
    A("  s_cmp_ge_u32 s49, s78")
    A("  s_cbranch_scc0 .L{0}lo".format(label))
    A("  s_add_u32 s48, s48, 1")                                      # b_hi, keys above = before
    A(f"  s_mov_b32 s49, s77")
    A(f".L{label}lo:")                                                # (b_lo: keys above = before + h_hi = s49)
    A("  v_mov_b32 v21, s48")
    A("  v_mov_b32 v22, s49")
    A("  v_cmp_eq_u32 vcc, 0, v33")
    A("  s_and_saveexec_b64 s[74:75], vcc")
    A(f"  ds_write_b32 v36, v21 offset:{L_T1}")
    if not need_lds:
        A(f"  ds_write_b32 v36, v22 offset:{L_A}")
    A("  s_mov_b64 exec, s[74:75]")
    A(f".L{label}nocross:")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")


def _keys(A, v, dst, tmp):
    """dst = orderable u32 key of f32 v"""
    A(f"  v_ashrrev_i32 v{tmp}, 31, v{v}")
    A(f"  v_or_b32 v{tmp}, 0x80000000, v{tmp}")
    A(f"  v_xor_b32 v{dst}, v{v}, v{tmp}")


def _compact(A, level, label):
    """keys bin >= t1 (level 1) / bin > t1 or (bin t1 and sub >= t2 in s79) (level 2) of the row -> cval / cpos
    scratch slots < CAP; L_CNT = the count (may exceed CAP). Lane masks of element j in s[48 + 2 j: 49 + 2 j]."""
    A("  v_mov_b32 v36, 0")
    A("  v_cmp_eq_u32 vcc, 0, v0")
    A("  s_and_saveexec_b64 s[74:75], vcc")
    A(f"  ds_write_b32 v36, v36 offset:{L_CNT}")
    A("  s_mov_b64 exec, s[74:75]")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A("  v_mbcnt_lo_u32_b32 v33, -1, 0")
    A("  v_mbcnt_hi_u32_b32 v33, -1, v33")                            # lane
    A("  v_lshlrev_b32 v30, 4, v0")                                   # byte offset 16 t (+ 16 T per chunk)
    A("  v_lshlrev_b32 v31, 2, v0")                                   # element 4 t (+ 4 T per chunk)
    A("  s_mov_b32 s77, 0")                                           # chunk start element
    A(f".L{label}loop:")
    A(f"  s_cmp_ge_u32 s77, s{S_N}")
    A(f"  s_cbranch_scc1 .L{label}done")
    # a batch of NB_CH chunks' loads in flight at once (past the row: zeros from the resource bound, masked below)
    for b in range(NB_CH):
        A(f"  buffer_load_dwordx4 v[{VD + 4 * b}:{VD + 4 * b + 3}], v30, s[{S_RSRC}:{S_RSRC + 3}], 0 offen"
          )
        if b < NB_CH - 1:
            A(f"  v_add_u32 v30, {16 * T}, v30")
    A(f"  v_subrev_u32 v30, {16 * T * (NB_CH - 1)}, v30")
    for b in range(NB_CH):
        A(f"  s_waitcnt vmcnt({NB_CH - 1 - b})")
        A(f"  s_cmp_ge_u32 s77, s{S_N}")
        A(f"  s_cbranch_scc1 .L{label}next{b}")
        _chunk(A, level, VD + 4 * b)
        A(f".L{label}next{b}:")
        A(f"  v_add_u32 v31, {4 * T}, v31")
        A(f"  s_add_u32 s77, s77, {4 * T}")
    A(f"  v_add_u32 v30, {16 * T * NB_CH}, v30")
    A(f"  s_branch .L{label}loop")
    A(f".L{label}done:")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")


def _chunk(A, level, vd):
    """one chunk (4 elements a lane at v[vd:vd + 3], elements v31 + j) into the scratch"""
    A("  s_mov_b32 s78, 0")                                           # the wave's total
    for j in range(4):
        m = f"s[{48 + 2 * j}:{49 + 2 * j}]"
        _keys(A, vd + j, 44 + j, 48)
        A(f"  v_lshrrev_b32 v{52 + j}, 21, v{44 + j}")              # bin
        A(f"  v_add_u32 v{56 + j}, {j}, v31")                         # element
        A(f"  v_cmp_gt_u32 {m}, s{S_N}, v{56 + j}")                   # below the row's length
        if level == 1:
            A(f"  v_cmp_le_u32 vcc, s{S_T1}, v{52 + j}")              # bin >= t1
        else:
            A(f"  v_lshrrev_b32 v49, 10, v{44 + j}")
            A("  v_and_b32 v49, 0x7ff, v49")                          # sub
            A(f"  v_cmp_eq_u32 s[72:73], s{S_T1}, v{52 + j}")
            A("  v_cmp_le_u32 s[74:75], s79, v49")                    # sub >= t2
            A("  s_and_b64 s[72:73], s[72:73], s[74:75]")
            A(f"  v_cmp_lt_u32 vcc, s{S_T1}, v{52 + j}")              # bin > t1
            A("  s_or_b64 vcc, vcc, s[72:73]")
        A(f"  s_and_b64 {m}, {m}, vcc")
        A(f"  s_bcnt1_i32_b64 s{S_TMP}, {m}")
        A(f"  s_add_u32 s78, s78, s{S_TMP}")
    # the wave's base: lane 0's LDS atomic
    A("  v_mov_b32 v32, s78")
    A("  v_cmp_eq_u32 vcc, 0, v33")
    A("  s_and_saveexec_b64 s[74:75], vcc")
    A(f"  ds_add_rtn_u32 v34, v36, v32 offset:{L_CNT}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_mov_b64 exec, s[74:75]")
    A("  v_readfirstlane_b32 s78, v34")                               # slot base
    for j in range(4):
        m = f"s[{48 + 2 * j}:{49 + 2 * j}]"
        A(f"  v_mbcnt_lo_u32_b32 v35, s{48 + 2 * j}, 0")
        A(f"  v_mbcnt_hi_u32_b32 v35, s{49 + 2 * j}, v35")            # the selected lanes below this one
        A("  v_add_u32 v35, s78, v35")                                # slot
        A(f"  s_bcnt1_i32_b64 s{S_TMP}, {m}")
        A(f"  s_add_u32 s78, s78, s{S_TMP}")
        A(f"  s_mov_b32 s{S_TMP}, {CAP}")
        A(f"  v_cmp_gt_u32 vcc, s{S_TMP}, v35")
        A(f"  s_and_b64 vcc, vcc, {m}")
        A("  s_and_saveexec_b64 s[74:75], vcc")
        A("  v_lshlrev_b32 v35, 2, v35")
        A(f"  global_store_dword v35, v{vd + j}, s[{S_CVAL}:{S_CVAL + 1}]")
        A(f"  global_store_dword v35, v{56 + j}, s[{S_CPOS}:{S_CPOS + 1}]")
        A("  s_mov_b64 exec, s[74:75]")


def _hist2(A):
    """the refinement histogram: LDS[L_H2 + 4 (2047 - sub)] += 1 for every key in bin t1 (descending bin order, as
    level 1's thread / bin map: thread t's bins 2046 - 2t, 2047 - 2t)"""
    A("  v_lshlrev_b32 v30, 4, v0")
    A("  v_lshlrev_b32 v31, 2, v0")
    A("  s_mov_b32 s77, 0")
    A("  v_mov_b32 v3, 1")
    A(".Lh2loop:")
    A(f"  s_cmp_ge_u32 s77, s{S_N}")
    A("  s_cbranch_scc1 .Lh2done")
    A(f"  buffer_load_dwordx4 v[40:43], v30, s[{S_RSRC}:{S_RSRC + 3}], 0 offen")
    A("  s_waitcnt vmcnt(0)")
    for j in range(4):
        _keys(A, 40 + j, 44 + j, 48)
        A(f"  v_lshrrev_b32 v{52 + j}, 21, v{44 + j}")
        A(f"  v_add_u32 v{56 + j}, {j}, v31")
        A(f"  v_cmp_gt_u32 s[74:75], s{S_N}, v{56 + j}")
        A(f"  v_cmp_eq_u32 vcc, s{S_T1}, v{52 + j}")
        A("  s_and_b64 vcc, vcc, s[74:75]")
        A("  s_and_saveexec_b64 s[74:75], vcc")
        A(f"  v_lshrrev_b32 v49, 10, v{44 + j}")
        A("  v_and_b32 v49, 0x7ff, v49")
        A("  v_lshlrev_b32 v49, 2, v49")                              # 4 sub (bin order: ascending sub at L_H2)
        A(f"  ds_add_u32 v49, v3 offset:{L_H2}")
        A("  s_mov_b64 exec, s[74:75]")
    A(f"  v_add_u32 v30, {16 * T}, v30")
    A(f"  v_add_u32 v31, {4 * T}, v31")
    A(f"  s_add_u32 s77, s77, {4 * T}")
    A("  s_branch .Lh2loop")
    A(".Lh2done:")


def _once(src, pat, repl, n=1):
    out, k = re.subn(pat, repl, src)
    assert k == n, f"dlsel: anchor {pat!r} matched {k} times, expected {n} (idx_topk changed?)"
    return out


def source(name="dlsel_w16_k2048" + (f"_stop{STOP}" if STOP else "")):
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    _front(A, nops)
    body = idx_topk.source(NW, NL, k=K, blk_out=True, body_only=True, pre=True, pfx="b")
    src = "\n".join(c + body["lines"]) + "\n"
    # the copy-out: e = OUT[i] -> position cpos[e] (out_local) and value cval[e] (sc), -inf past the count
    pat = (r"(  v_mov_b32 (v\d+), -1\n)(  v_cmp_gt_u32 vcc, s47, (v\d+)\n  s_and_saveexec_b64 s\[50:51\], vcc\n"
           r"  v_lshlrev_b32 (v\d+), 2, v\d+\n  ds_read_b32 v\d+, v\d+ offset:\d+\n  s_waitcnt lgkmcnt\(0\)\n)"
           r"(  s_mov_b64 exec, s\[50:51\]\n  v_lshlrev_b32 v\d+, 2, v\d+\n)")
    nslot = -(-K // T)

    def rep(m):
        v, a = m.group(2), m.group(5)
        return (m.group(1) + "  v_mov_b32 v12, 0xff800000\n" + m.group(3)
                + f"  v_lshlrev_b32 {a}, 2, {v}\n  global_load_dword {v}, {a}, s[{S_CPOS}:{S_CPOS + 1}]\n"
                + f"  global_load_dword v12, {a}, s[{S_CVAL}:{S_CVAL + 1}]\n  s_waitcnt vmcnt(0)\n" + m.group(6))

    src = _once(src, pat, rep, nslot)
    pat2 = r"(  global_store_dword (v\d+), v\d+, s\[14:15\]\n)"
    src = _once(src, pat2, lambda m: m.group(1) + f"  global_store_dword {m.group(2)}, v12, s[{S_SC}:{S_SC + 1}]\n",
                nslot)
    lines = src.rstrip("\n").split("\n")
    lds = max(body["lds"], L_H2 + 4 * NB)
    return dict(name=name, src=kernel_source(name, lines, KA, lds=lds, vgprs=max(body["vgprs"], VD + 4 * NB_CH), agprs=0,
                                             sgprs=80, block=T), ka=KA, block=T)


_k = {}


def kernel():
    if "k" not in _k:
        d = source()
        _k["k"] = (Kernel(d["name"], d["src"], d["ka"]), d)
    return _k["k"]


def select(logits, lens, hist, rows):
    """logits [R, >= max len] fp32 (row r valid below lens[r]), hist dlog v3's [R, NHC, 2048] (re-zeroed here) ->
    (ti [R, K] int32 positions, -1 pads; sc [R, K] fp32 values, -inf pads)"""
    import torch

    k, d = kernel()
    dev = logits.device
    st = _scratch(dev, rows)
    ti = torch.empty((rows, K), dtype=torch.int32, device=dev)
    sc = torch.empty((rows, K), dtype=torch.float32, device=dev)
    k(rows, d["block"], logits=st["cval"], lens=st["dummy"], valid=st["dummy"], req=st["dummy"], bt=hist,
      out_local=ti, tk=st["cpos"], tk_lens=st["dummy"], lstride=CAP * 4, bt_stride=rows, local_stride=K * 4,
      bs_log2=0, lg=logits, rl=lens, sc=sc, lgs=logits.stride(0) * 4)
    return ti, sc


_sc = {}


def _scratch(dev, rows):
    import torch

    key = str(dev)
    if key not in _sc or _sc[key]["rows"] < rows:      # (glm_dec's warm-up allocates the most rows before any capture)
        n = max(rows, 256)
        _sc[key] = dict(rows=n, cval=torch.empty((n, CAP), dtype=torch.float32, device=dev),
                        cpos=torch.empty((n, CAP), dtype=torch.int32, device=dev),
                        dummy=torch.zeros(n + 64, dtype=torch.int32, device=dev))
    return _sc[key]


# ---------------------------------------------------------------- the global side: select + convert
# After the score all-gather: g [R, W K] (every rank the same), this rank's local top-k positions ti [R, K]. One CTA a
# row: idx_topk's exact top-2048 over the W K = 16384 scores (its whole capacity: no compaction), its copy-out replaced:
# the winners this rank owns (element e: rank e >> 11 == me) with a finite score -> local position ti[e & 2047] ->
# the block table -> the KV slot, compacted (wave ballot + an LDS atomic) into slots[row], count -> cnt[row]: in place
# of aiter's radix top-k + dmerge.convert.
GKA = KArgs(*idx_topk.KA.args, ("ti", "ptr"), ("btab", "ptr"), ("req2", "ptr"), ("slots", "ptr"), ("cnt", "ptr"),
            ("bts", "u32"), ("me", "u32"), ("srows", "u32"), ("bsl", "u32"))
assert GKA.off["ti"] == 80 and GKA.off["bts"] == 120 and GKA.off["bsl"] == 132


def gsource(W=8, name=None):
    name = name or f"dgsel_w{W}_k{K}"
    N = W * K
    assert N <= CAP
    body = idx_topk.source(NW, NL, k=K, blk_out=True, body_only=True, pre=True, pfx="g")
    L_GC = body["lds"]                                                # the slot counter (past the body's LDS)
    c = []
    A = c.append
    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A(f"  s_load_dwordx4 s[20:23], s[0:1], {idx_topk.KA.off['lstride']:#x}")
    A(f"  s_load_dwordx8 s[60:67], s[0:1], {GKA.off['ti']:#x}")       # ti, btab, req2, slots
    A(f"  s_load_dwordx4 s[68:71], s[0:1], {GKA.off['cnt']:#x}")      # cnt, bts, me
    A(f"  s_load_dwordx2 s[72:73], s[0:1], {GKA.off['srows']:#x}")    # srows, bsl
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_lshl_b32 s77, s2, 2")
    A("  s_load_dword s76, s[64:65], s77")                            # req[row]
    for dst in (60, 66):                                              # ti / slots rows (+ row K 4)
        A(f"  s_mul_i32 s77, s2, {K * 4}")
        A(f"  s_mul_hi_u32 s78, s2, {K * 4}")
        A(f"  s_add_u32 s{dst}, s{dst}, s77")
        A(f"  s_addc_u32 s{dst + 1}, s{dst + 1}, s78")
    A("  s_lshl_b32 s77, s2, 2")
    A("  s_add_u32 s68, s68, s77")                                    # cnt + row 4
    A("  s_addc_u32 s69, s69, 0")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_mul_i32 s77, s76, s70")                                    # block-table row: btab + req bts
    A("  s_mul_hi_u32 s78, s76, s70")
    A("  s_add_u32 s62, s62, s77")
    A("  s_addc_u32 s63, s63, s78")
    A("  s_mul_i32 s77, s2, s20")                                     # g row -> s[64:65] (req2 done)
    A("  s_mul_hi_u32 s78, s2, s20")
    A("  s_add_u32 s64, s4, s77")
    A("  s_addc_u32 s65, s5, s78")
    A("  s_lshl_b32 s74, 1, s73")
    A("  s_sub_u32 s74, s74, 1")
    A("  s_mov_b32 s73, s74")                                         # bs - 1
    A(f"  s_load_dword s70, s[0:1], {GKA.off['bsl']:#x}")              # bsl (bts is done)
    A("  v_mov_b32 v1, 0")
    A("  v_cmp_eq_u32 vcc, 0, v0")
    A("  s_and_saveexec_b64 s[76:77], vcc")
    A(f"  ds_write_b32 v1, v1 offset:{L_GC}")
    A("  s_mov_b64 exec, s[76:77]")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_mov_b32 s25, {N}")
    A("  s_mov_b32 s26, 0")
    A("  s_mov_b32 s27, 1")
    lines = body["lines"]
    txt = "\n".join(lines)
    i = txt.index("  s_mul_i32 s52, s2, s22")
    j = txt.index("  s_endpgm", i) + len("  s_endpgm")
    out = []
    O = out.append
    OUT = int(re.search(r"ds_read_b32 v\d+, v\d+ offset:(\d+)", txt[i:j]).group(1))
    for r in range(-(-K // T)):
        O(f"  v_add_u32 v48, {r * T}, v0")
        O("  v_mov_b32 v49, 0")
        O("  v_cmp_gt_u32 vcc, s47, v48")                             # i < the count
        O("  s_and_saveexec_b64 s[76:77], vcc")
        O("  v_lshlrev_b32 v51, 2, v48")
        O(f"  ds_read_b32 v49, v51 offset:{OUT}")                     # e
        O("  s_waitcnt lgkmcnt(0)")
        O("  v_lshlrev_b32 v50, 2, v49")
        O("  global_load_dword v52, v50, s[64:65]")                   # g[e]
        O("  v_and_b32 v54, 0x7ff, v49")
        O("  v_lshlrev_b32 v54, 2, v54")
        O("  global_load_dword v55, v54, s[60:61]")                   # lp = ti[e & 2047]
        O("  s_waitcnt vmcnt(0)")
        O("  v_lshrrev_b32 v53, 11, v49")
        O("  v_cmp_eq_u32 s[74:75], s71, v53")                        # own
        O("  v_mov_b32 v56, 0xff800000")
        O("  v_cmp_neq_f32 s[78:79], v56, v52")                       # finite score
        O("  s_and_b64 s[74:75], s[74:75], s[78:79]")
        O("  v_cmp_le_i32 s[78:79], 0, v55")                          # a real local position
        O("  s_and_b64 s[74:75], s[74:75], s[78:79]")
        O("  s_and_b64 s[74:75], s[74:75], exec")
        O("  s_mov_b64 exec, s[76:77]")
        # page = btab_row[lp >> bsl], slot = page srows + (lp & (bs - 1))
        O("  s_and_saveexec_b64 s[76:77], s[74:75]")
        O("  v_lshrrev_b32 v56, s70, v55")
        O("  v_lshlrev_b32 v56, 2, v56")
        O("  global_load_dword v57, v56, s[62:63]")
        O("  s_waitcnt vmcnt(0)")
        O("  v_mul_lo_u32 v58, v57, s72")
        O("  v_and_b32 v59, s73, v55")
        O("  v_add_u32 v58, v58, v59")
        O("  s_mov_b64 exec, s[76:77]")
        # compaction: the wave's own count, lane 0's atomic, ranks
        O("  s_bcnt1_i32_b64 s78, s[74:75]")
        O("  v_mov_b32 v60, s78")
        O("  v_mbcnt_lo_u32_b32 v61, -1, 0")
        O("  v_mbcnt_hi_u32_b32 v61, -1, v61")
        O("  v_mov_b32 v62, 0")
        O("  v_cmp_eq_u32 vcc, 0, v61")
        O("  s_and_saveexec_b64 s[76:77], vcc")
        O(f"  ds_add_rtn_u32 v63, v62, v60 offset:{L_GC}")
        O("  s_waitcnt lgkmcnt(0)")
        O("  s_mov_b64 exec, s[76:77]")
        O("  v_readfirstlane_b32 s78, v63")
        O("  v_mbcnt_lo_u32_b32 v61, s74, 0")
        O("  v_mbcnt_hi_u32_b32 v61, s75, v61")                       # own lanes below this one
        O("  v_add_u32 v61, s78, v61")
        O("  v_lshlrev_b32 v61, 2, v61")
        O("  s_and_saveexec_b64 s[76:77], s[74:75]")
        O("  global_store_dword v61, v58, s[66:67]")
        O("  s_mov_b64 exec, -1")
    O("  s_waitcnt vmcnt(0)")
    O("  s_barrier")
    O("  v_cmp_eq_u32 vcc, 0, v0")
    O("  s_and_saveexec_b64 s[76:77], vcc")
    O("  v_mov_b32 v62, 0")
    O(f"  ds_read_b32 v63, v62 offset:{L_GC}")
    O("  s_waitcnt lgkmcnt(0)")
    O("  global_store_dword v62, v63, s[68:69]")
    O("  s_mov_b64 exec, -1")
    O("  s_endpgm")
    txt = txt[:i] + "\n".join(out) + txt[j:]
    src_lines = c + txt.split("\n")
    return dict(name=name, src=kernel_source(name, src_lines, GKA, lds=L_GC + 16, vgprs=max(body["vgprs"], 64),
                                             agprs=0, sgprs=80, block=T), ka=GKA, block=T)


_gk = {}


def gkernel(W=8):
    if W not in _gk:
        d = gsource(W)
        _gk[W] = (Kernel(d["name"], d["src"], d["ka"]), d)
    return _gk[W]


def global_select(g, ti, block_table, req, me, stride_rows, block_size, rows):
    """g [R, W K] the all-gathered scores, ti [R, K] this rank's local positions -> (slots [R, K] int32: this rank's
    winners' KV slots compacted to the front (past the count: unwritten), counts [R] int32) = dmerge.convert's
    contract for _compact_dcp_indices(idx, counts)"""
    import torch

    W = g.shape[1] // K
    k, d = gkernel(W)
    dev = g.device
    st = _scratch(dev, rows)
    out = torch.empty((rows, K), dtype=torch.int32, device=dev)
    cnt = torch.empty((rows,), dtype=torch.int32, device=dev)
    assert block_size & (block_size - 1) == 0 and g.stride(1) == 1 and ti.stride(1) == 1 and block_table.stride(1) == 1
    k(rows, d["block"], logits=g, lens=st["dummy"], valid=st["dummy"], req=st["dummy"], bt=st["dummy"],
      out_local=out, tk=st["dummy"], tk_lens=st["dummy"], lstride=g.stride(0) * 4, bt_stride=rows,
      local_stride=K * 4, bs_log2=0, ti=ti, btab=block_table, req2=req, slots=out, cnt=cnt,
      bts=block_table.stride(0) * 4, me=me, srows=stride_rows, bsl=block_size.bit_length() - 1)
    return out, cnt
