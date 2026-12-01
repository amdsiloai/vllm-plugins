"""Decode MoE, fused, gfx950 asm: the whole decode MoE (dprep's prep, dmoe's gate / up and down) in one
persistent launch for <= 16 rows (one CTA per CU, NCU = 256).

    dmf.forward(moe, x, ws, out)     # moe: a dmoe.Moe (weights, scratch, wg / bias / scale); ws: a Work

Phases (every CTA b, 8 waves):
- P: dprep's phase A: CTAs 0..63 the router partials [4 K splits][t][256] (sc0 sc1), CTAs 64..255 x's MXFP8 quant
  (M blocks each, sc0 sc1). (One expert per CTA over the whole K read all of x into every CU: 4.9 µs at 16 rows.)
- grid barrier: per-XCD-group counters (b % 8), the last group arriver bumps the global counter, the last global
  arriver writes the 8 groups' release lines with the generation; generations from the group counters (wrap-safe:
  2^32 is a multiple of 32), so the buffer is zeroed once and never reset (graph replays).
- T: every CTA reads all partials (sc0 sc1), sums them in split order and runs dprep's top-8 (sigmoid + bias, ties
  to the lowest id, weights s / sum x scale, the shared expert 256 with weight 1) and compaction into its own LDS:
  no second hop; the routing is dprep's bit for bit. CTA 0 also writes the global elist / tmask / ne (+ tmask zeros for ne .. ne + 63) for the down kernel.
- U: dmoe.source_ug2's body (fused mode: the table from LDS, x by sc1 loads, h' by sc0 sc1 stores).
- grid barrier 2, then D (CTAs < 192): dmoe.source_dn's body (fused mode: the table from LDS, h' by sc1 loads).
"""

import os

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402
from . import dmoe

H, NE_R = 6144, 256
NCTA = 256
NW = 8
KA = KArgs(*dmoe.KA_UG2.args, ("x", "ptr"), ("wg", "ptr"), ("bias", "ptr"), ("logits", "ptr"), ("bar", "ptr"),
           ("scale", "u32"), *[("d_" + n, k) for n, k in dmoe.KA_DN.args])
DN_KB = KA.off["d_w2"]                                       # down's kernargs: KA_DN's layout from here
assert KA.off["x"] == 104 and KA.off["bar"] == 136 and KA.off["scale"] == 144 and DN_KB == 152
assert all(KA.off["d_" + n] - DN_KB == o for n, o in dmoe.KA_DN.off.items())
# SGPRs of the kernargs (s_load_dwordx16 s[4:19] 0x0, s[20:35] 0x40, dwordx4 s[36:39] 0x80, dwordx2 s[40:41] 0x90)
S_XQ, S_XS, S_EL, S_M, S_TM, S_NEP = 8, 10, 12, 22, 24, 26
S_X, S_WG, S_BI, S_LG, S_BAR, S_SC = 30, 32, 34, 36, 38, 40
S_WV, S_T = 42, 44                                           # wave; temps 44..59
S_EJ, S_SJ = 60, 68                                          # top-8 expert ids: rows w, w + 8
# LDS: [0, 32K) ug2's wave sums; then the tables (offsets < 64 KB: ds offset field)
UG_LDS = NW * 4 * 1024
F_TM = UG_LDS                                                # per expert: token mask [272]
F_W = F_TM + 272 * 4                                         # per expert: weight per token [257][16] f32
F_EL = F_W + 257 * 64                                        # by touched index: expert id [328] (down reads <= E + 63)
F_TI = F_EL + 328 * 4                                        # by touched index: token mask [328]
F_NE = F_TI + 328 * 4
LDS = 96 * 1024                                              # > half the CU's 160 KB: one CTA per CU
assert F_NE + 16 <= 65536
KNOCK = frozenset(k for k in os.environ.get("DMF_KNOCK", "").split(",") if k)   # timing only: w, x, q (P); tl, tk, tc (T: loads, rounds, compaction)
BAR_BYTES = 8192                                             # group g counter 256 g, release line 2048 + 256 g, global 4096


def _nops(A, n):
    for _ in range(n // 8):
        A("  s_nop 7")
    if n % 8:
        A(f"  s_nop {n % 8 - 1}")


def phase_p(A):
    """dprep's phase A: CTAs 0..63 = router partials (16 expert tiles x 4 K splits, A = 16 gate rows, B = the
    tokens, `v_mfma_f32_16x16x32_bf16`, the 8 waves summed through LDS in order), part[S][t][e] with sc0 sc1; CTAs
    64..255 = x's MXFP8 quant (M blocks each); ends with every store waited"""
    KJ = 1536 // NW // 32                                        # MFMA steps a wave
    V_L, V_R, V_G, V_T, V_ACC, V_A = 1, 2, 3, 4, 16, 24
    V_B = V_A + 4 * KJ
    A(f"  v_and_b32 v{V_L}, 63, v0")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A(f"  s_cmp_ge_u32 s2, 64")
    A("  s_cbranch_scc1 .Lf_quant")
    A(f"  s_and_b32 s{S_T + 14}, s2, 15")                        # tile
    A(f"  s_lshr_b32 s{S_T + 15}, s2, 4")                        # split
    A(f"  s_mul_i32 s{S_T}, s{S_T + 15}, {1536 * 2}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {1536 // NW * 2}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")                  # k0 bytes
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_G}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 14}, 4")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_R}")              # expert row
    A(f"  v_mul_u32_u24 v{V_T + 1}, {H * 2}, v{V_T + 1}")
    A(f"  v_add_u32 v{V_T + 1}, v{V_T}, v{V_T + 1}")
    if "w" not in KNOCK:
        for j in range(KJ):
            A(f"  global_load_dwordx4 v[{V_A + 4 * j}:{V_A + 4 * j + 3}], v{V_T + 1}, s[{S_WG}:{S_WG + 1}] offset:{64 * j}")
    A(f"  s_sub_u32 s{S_T + 3}, s{S_M}, 1")
    A(f"  v_min_u32 v{V_T + 2}, s{S_T + 3}, v{V_R}")
    A(f"  v_mul_u32_u24 v{V_T + 2}, {H * 2}, v{V_T + 2}")
    A(f"  v_add_u32 v{V_T + 2}, v{V_T}, v{V_T + 2}")
    if "x" not in KNOCK:
        for j in range(KJ):
            A(f"  global_load_dwordx4 v[{V_B + 4 * j}:{V_B + 4 * j + 3}], v{V_T + 2}, s[{S_X}:{S_X + 1}] offset:{64 * j}")
    A("  s_waitcnt vmcnt(0)")
    for j in range(KJ):
        A(f"  v_mfma_f32_16x16x32_bf16 v[{V_ACC}:{V_ACC + 3}], v[{V_A + 4 * j}:{V_A + 4 * j + 3}], "
          f"v[{V_B + 4 * j}:{V_B + 4 * j + 3}], " + ("0" if j == 0 else f"v[{V_ACC}:{V_ACC + 3}]"))
    _nops(A, 16)
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  s_lshl_b32 s{S_T}, s{S_WV}, 10")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    A(f"  ds_write_b128 v{V_T}, v[{V_ACC}:{V_ACC + 3}]")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lf_p_done")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for w in range(1, NW):
        A(f"  ds_read_b128 v[{V_A}:{V_A + 3}], v{V_T} offset:{1024 * w}")
        A("  s_waitcnt lgkmcnt(0)")
        for i in range(4):
            A(f"  v_add_f32 v{V_ACC + i}, v{V_ACC + i}, v{V_A + i}")
    # part[S][t][16 T + 4 g + i], t < M
    A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_R}")
    A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 15}, 5")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_R}")
    A(f"  v_lshlrev_b32 v{V_T + 1}, 10, v{V_T + 1}")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 14}, 6")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_T + 1}")
    A(f"  v_lshl_add_u32 v{V_T + 1}, v{V_G}, 4, v{V_T + 1}")
    A(f"  global_store_dwordx4 v{V_T + 1}, v[{V_ACC}:{V_ACC + 3}], s[{S_LG}:{S_LG + 1}] sc0 sc1")
    A("  s_mov_b64 exec, -1")
    A("  s_branch .Lf_p_done")
    A(".Lf_quant:")
    # ---- x quant (dprep's): thread k < Q of CTA b: block c = b Q + k < 192 M (t = c / 192, cb = c % 192)
    VQ = 24
    A(f"  s_mul_i32 s{S_T + 4}, s{S_M}, {0 if 'q' in KNOCK else 192}")    # blocks
    A(f"  s_mov_b32 s{S_T + 5}, s{S_M}")                         # Q = M (192 CTAs)
    A(f"  s_sub_u32 s{S_T + 6}, s2, 64")
    A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 6}, s{S_T + 5}")
    A(f"  v_add_u32 v{VQ}, s{S_T + 6}, v0")                       # c
    A(f"  v_cmp_gt_u32 vcc, s{S_T + 5}, v0")
    A(f"  v_cmp_gt_u32 s[{S_T}:{S_T + 1}], s{S_T + 4}, v{VQ}")
    _nops(A, 5)
    A(f"  s_and_b64 vcc, vcc, s[{S_T}:{S_T + 1}]")
    A(f"  s_and_saveexec_b64 s[{S_T + 2}:{S_T + 3}], vcc")
    A("  s_cbranch_execz .Lf_q_done")
    A(f"  v_lshrrev_b32 v{VQ + 1}, 6, v{VQ}")
    A(f"  s_mov_b32 s{S_T + 8}, 0xaaaaaaab")
    A(f"  v_mul_hi_u32 v{VQ + 1}, v{VQ + 1}, s{S_T + 8}")
    A(f"  v_lshrrev_b32 v{VQ + 1}, 1, v{VQ + 1}")                 # t = (c / 64) / 3
    A(f"  v_mul_u32_u24 v{VQ + 2}, 192, v{VQ + 1}")
    A(f"  v_sub_u32 v{VQ + 2}, v{VQ}, v{VQ + 2}")                # cb
    A(f"  v_mul_u32_u24 v{VQ + 3}, {H * 2}, v{VQ + 1}")
    A(f"  v_lshl_add_u32 v{VQ + 3}, v{VQ + 2}, 6, v{VQ + 3}")
    for q in range(4):
        A(f"  global_load_dwordx4 v[{VQ + 8 + 4 * q}:{VQ + 11 + 4 * q}], v{VQ + 3}, s[{S_X}:{S_X + 1}] offset:{16 * q}")
    A("  s_waitcnt vmcnt(0)")
    am, tl, th, e_, m_ = VQ + 4, VQ + 5, VQ + 6, VQ + 7, VQ + 3
    A(f"  v_mov_b32 v{am}, 0")
    for d in range(16):
        A(f"  v_lshlrev_b32 v{tl}, 16, v{VQ + 8 + d}")
        A(f"  v_and_b32 v{th}, 0xffff0000, v{VQ + 8 + d}")
        A(f"  v_max3_f32 v{am}, v{am}, |v{tl}|, |v{th}|")
    A(f"  v_max_f32 v{am}, 0x00800000, v{am}")
    A(f"  v_frexp_exp_i32_f32 v{e_}, v{am}")
    A(f"  v_frexp_mant_f32 v{m_}, v{am}")
    A(f"  v_cmp_lt_f32 vcc, 0x3f600000, v{m_}")
    A(f"  v_addc_co_u32 v{e_}, vcc, -9, v{e_}, vcc")
    A(f"  v_max_i32 v{e_}, 0xffffff81, v{e_}")
    A(f"  v_min_i32 v{e_}, 0x7f, v{e_}")
    A(f"  v_sub_u32 v{m_}, 0, v{e_}")
    for d in range(8):
        for h in range(2):
            src = VQ + 8 + 2 * d + h
            A(f"  v_lshlrev_b32 v{tl}, 16, v{src}")
            A(f"  v_and_b32 v{th}, 0xffff0000, v{src}")
            A(f"  v_ldexp_f32 v{tl}, v{tl}, v{m_}")
            A(f"  v_ldexp_f32 v{th}, v{th}, v{m_}")
            A(f"  v_cvt_pk_fp8_f32 v{VQ + 24 + d}, v{tl}, v{th}" + (" op_sel:[0,0,1]" if h else ""))
    A(f"  v_mul_u32_u24 v{VQ + 3}, {H}, v{VQ + 1}")
    A(f"  v_lshl_add_u32 v{VQ + 3}, v{VQ + 2}, 5, v{VQ + 3}")
    A(f"  global_store_dwordx4 v{VQ + 3}, v[{VQ + 24}:{VQ + 27}], s[{S_XQ}:{S_XQ + 1}] sc0 sc1")
    A(f"  global_store_dwordx4 v{VQ + 3}, v[{VQ + 28}:{VQ + 31}], s[{S_XQ}:{S_XQ + 1}] offset:16 sc0 sc1")
    A(f"  v_mul_u32_u24 v{VQ + 3}, 192, v{VQ + 1}")              # xs[t][cb % 4][cb / 4]
    A(f"  v_and_b32 v{tl}, 3, v{VQ + 2}")
    A(f"  v_mul_u32_u24 v{tl}, 48, v{tl}")
    A(f"  v_add_u32 v{VQ + 3}, v{tl}, v{VQ + 3}")
    A(f"  v_lshrrev_b32 v{tl}, 2, v{VQ + 2}")
    A(f"  v_add_u32 v{VQ + 3}, v{tl}, v{VQ + 3}")
    A(f"  v_add_u32 v{e_}, 0x7f, v{e_}")
    A(f"  global_store_byte v{VQ + 3}, v{e_}, s[{S_XS}:{S_XS + 1}] sc0 sc1")
    A(".Lf_q_done:")
    A("  s_mov_b64 exec, -1")
    A(".Lf_p_done:")
    A("  s_waitcnt vmcnt(0)")
    return V_B + 4 * KJ


def grid_barrier(A, tag):
    """all CTAs: every wave's stores waited before; wave 0 lane 0 arrives / waits; s_barrier on both sides"""
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A(f"  s_cbranch_scc0 .Lf_bw{tag}")
    A("  s_mov_b64 exec, 1")
    A(f"  s_and_b32 s{S_T}, s2, 7")
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 8")                      # group line 256 g
    A(f"  v_mov_b32 v2, s{S_T + 1}")
    A("  v_mov_b32 v3, 1")
    A(f"  global_atomic_add v4, v2, v3, s[{S_BAR}:{S_BAR + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_T + 2}, v4")
    A(f"  s_lshr_b32 s{S_T + 3}, s{S_T + 2}, 5")
    A(f"  s_add_u32 s{S_T + 3}, s{S_T + 3}, 1")
    A(f"  s_and_b32 s{S_T + 3}, s{S_T + 3}, 0x7ffffff")           # generation (27 bits: group counters wrap at 2^32)
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, 1")
    A(f"  s_and_b32 s{S_T + 2}, s{S_T + 2}, 31")
    A(f"  s_cmp_eq_u32 s{S_T + 2}, 0")
    A(f"  s_cbranch_scc0 .Lf_bp{tag}")
    A("  v_mov_b32 v2, 4096")
    A(f"  global_atomic_add v4, v2, v3, s[{S_BAR}:{S_BAR + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_T + 2}, v4")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, 1")
    A(f"  s_and_b32 s{S_T + 2}, s{S_T + 2}, 7")
    A(f"  s_cmp_eq_u32 s{S_T + 2}, 0")
    A(f"  s_cbranch_scc0 .Lf_bp{tag}")
    A(f"  v_mov_b32 v5, s{S_T + 3}")
    for g in range(8):
        A(f"  v_mov_b32 v2, {2048 + 256 * g}")
        A(f"  global_store_dword v2, v5, s[{S_BAR}:{S_BAR + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f".Lf_bp{tag}:")
    A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, 2048")
    A(f"  v_mov_b32 v2, s{S_T + 1}")
    A(f".Lf_bpl{tag}:")
    A(f"  global_load_dword v4, v2, s[{S_BAR}:{S_BAR + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_T + 2}, v4")
    A(f"  s_cmp_eq_u32 s{S_T + 2}, s{S_T + 3}")
    A(f"  s_cbranch_scc0 .Lf_bpl{tag}")
    A("  s_mov_b64 exec, -1")
    A(f".Lf_bw{tag}:")
    A("  s_barrier")


def phase_t_pre(A):
    """before the grid barrier (hidden by it): zero the per-expert token masks (272) and weights (257 x 16), issue the
    bias load (v24..27, waited after the barrier)"""
    V_L, V_TT = 1, 4
    A(f"  v_lshlrev_b32 v{V_TT}, 2, v0")
    A(f"  v_mov_b32 v{V_TT + 1}, 0")
    A(f"  v_cmp_gt_u32 vcc, 272, v0")
    A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
    A(f"  ds_write_b32 v{V_TT}, v{V_TT + 1} offset:{F_TM}")
    A(f"  s_mov_b64 exec, -1")
    A(f"  v_lshlrev_b32 v{V_TT}, 4, v0")
    for i in range(4):
        A(f"  v_mov_b32 v{V_TT + 4 + i}, 0")
    for k in range(-(-257 * 64 // (512 * 16))):                  # 16 B a thread a round
        A(f"  v_cmp_gt_u32 vcc, {257 * 4 - 512 * k}, v0")
        A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
        A(f"  ds_write_b128 v{V_TT}, v[{V_TT + 4}:{V_TT + 7}] offset:{F_W + 512 * 16 * k}")
        A(f"  s_mov_b64 exec, -1")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_lshlrev_b32 v{V_TT}, 4, v{V_L}")
    A(f"  global_load_dwordx4 v[24:27], v{V_TT}, s[{S_BI}:{S_BI + 1}]")


def phase_t(A):
    """top-8 of every row into this CTA's LDS tables (dprep phase B over the logits); CTA 0: the global table"""
    V_L, V_TT = 1, 4                                              # temps 4..15
    VB4, VS4, VQ4, VX = 24, 28, 32, 36                           # bias, s, s + bias (taken: -inf), partials 2 x 16
    A(f"  v_lshlrev_b32 v{V_TT}, 4, v{V_L}")
    A(f"  s_sub_u32 s{S_T + 11}, s{S_M}, 1")
    for rr in range(2):
        A(f"  s_add_u32 s{S_T + 10}, s{S_WV}, {8 * rr}")
        A(f"  s_min_u32 s{S_T + 10}, s{S_T + 10}, s{S_T + 11}")
        A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 10}, 10")
        A(f"  v_add_u32 v{V_TT + 1}, s{S_T + 2}, v{V_TT}")
        for S in range(4 if "tl" not in KNOCK else 0):
            if S:
                A(f"  v_add_u32 v{V_TT + 1}, {32 * 1024}, v{V_TT + 1}")
            A(f"  global_load_dwordx4 v[{VX + 16 * rr + 4 * S}:{VX + 16 * rr + 4 * S + 3}], v{V_TT + 1}, "
              f"s[{S_LG}:{S_LG + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    # top-8 per row on 64-bit keys: the fp32 score s + bias as f64 (exact) with the expert id in the low mantissa
    # bits (255 - e for scores >= 0, e below 0: the max is the largest score, ties to the lowest id, as dprep). A
    # round = the 4 slots' max, 6 DPP / permlane steps of v_max_f64, readfirstlane = value + id; the taken key -> -inf.
    # Two rows a wave (w, w + 8) run interleaved. s per expert -> LDS [t][256] (ug2's area, free here) for the weights.
    V_E4, V_Z, V_NI = V_TT + 9, V_TT + 10, V_TT + 11             # 4 l; 0; 0xfff00000 (f64 -inf, high word)
    A(f"  v_lshlrev_b32 v{V_E4}, 2, v{V_L}")
    A(f"  v_mov_b32 v{V_Z}, 0")
    A(f"  v_mov_b32 v{V_NI}, 0xfff00000")
    RG = [dict(vs=28, vq=32, k=76, m=84, t=86, c=V_TT + 4, s_t=S_T + 10, lo=S_T + 2, hi=S_T + 3, d=S_T + 6, ej=S_EJ),
          dict(vs=68, vq=72, k=88, m=96, t=98, c=V_TT + 6, s_t=S_T + 12, lo=S_T + 4, hi=S_T + 5, d=S_T + 8, ej=S_SJ)]

    def prep_row(rr):
        g, o = RG[rr], []
        for i in range(4):
            x_ = VX + 16 * rr + i
            for S in range(1, 4):
                o.append(f"  v_add_f32 v{x_}, v{x_}, v{VX + 16 * rr + 4 * S + i}")
            o += [f"  v_mul_f32 v{g['vs'] + i}, 0xbfb8aa3b, v{x_}", f"  v_exp_f32 v{g['vs'] + i}, v{g['vs'] + i}", "  s_nop 0",
                  f"  v_add_f32 v{g['vs'] + i}, 1.0, v{g['vs'] + i}", f"  v_rcp_f32 v{g['vs'] + i}, v{g['vs'] + i}", "  s_nop 0",
                  f"  v_add_f32 v{g['vq'] + i}, v{g['vs'] + i}, v{VB4 + i}"]
        # s -> LDS [t][e]: lane l's 4 experts
        o += [f"  s_lshl_b32 s{g['lo']}, s{g['s_t']}, 10", f"  v_lshlrev_b32 v{g['c']}, 4, v{V_L}",
              f"  v_add_u32 v{g['c']}, s{g['lo']}, v{g['c']}", f"  ds_write_b128 v{g['c']}, v[{g['vs']}:{g['vs'] + 3}]"]
        for i in range(4):
            k = g['k'] + 2 * i
            o += [f"  v_cvt_f64_f32 v[{k}:{k + 1}], v{g['vq'] + i}",
                  f"  v_sub_u32 v{g['c']}, {255 - i}, v{V_E4}", f"  v_add_u32 v{g['c'] + 1}, {i}, v{V_E4}",
                  [f"  v_cmp_gt_f32 vcc, 0, v{g['vq'] + i}", f"  v_cndmask_b32 v{g['c']}, v{g['c']}, v{g['c'] + 1}, vcc"],
                  f"  v_or_b32 v{k}, v{k}, v{g['c']}"]
        return o

    def round_(rr, j):
        g, o = RG[rr], []
        K, M_, T_ = g['k'], g['m'], g['t']
        o += [f"  v_max_f64 v[{M_}:{M_ + 1}], v[{K}:{K + 1}], v[{K + 2}:{K + 3}]",
              f"  v_max_f64 v[{T_}:{T_ + 1}], v[{K + 4}:{K + 5}], v[{K + 6}:{K + 7}]",
              f"  v_max_f64 v[{M_}:{M_ + 1}], v[{M_}:{M_ + 1}], v[{T_}:{T_ + 1}]"]
        for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_ror:4", "row_ror:8"):
            o += ["  s_nop 1",
                  f"  v_mov_b32_dpp v{T_}, v{M_} {ctl} row_mask:0xf bank_mask:0xf",
                  f"  v_mov_b32_dpp v{T_ + 1}, v{M_ + 1} {ctl} row_mask:0xf bank_mask:0xf",
                  f"  v_max_f64 v[{M_}:{M_ + 1}], v[{M_}:{M_ + 1}], v[{T_}:{T_ + 1}]"]
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            o += [f"  v_mov_b32 v{T_}, v{M_}", f"  v_mov_b32 v{T_ + 1}, v{M_ + 1}", "  s_nop 1",
                  f"  {sw} v{M_}, v{T_}", f"  {sw} v{M_ + 1}, v{T_ + 1}", "  s_nop 3",
                  f"  v_max_f64 v[{M_}:{M_ + 1}], v[{M_}:{M_ + 1}], v[{T_}:{T_ + 1}]"]
        o += ["  s_nop 0", f"  v_readfirstlane_b32 s{g['lo']}, v{M_}", f"  v_readfirstlane_b32 s{g['hi']}, v{M_ + 1}"]
        for i in range(4):
            k = K + 2 * i
            o.append([f"  v_cmp_eq_f64 vcc, v[{k}:{k + 1}], v[{M_}:{M_ + 1}]", f"  v_cndmask_b32 v{k}, v{k}, v{V_Z}, vcc",
                      f"  v_cndmask_b32 v{k + 1}, v{k + 1}, v{V_NI}, vcc"])
        # the SCC compare + its select in one piece (zipped apart, row w's select would read row w + 8's SCC, so a row's
        # expert ids would be decoded with its partner's sign: wrong experts for row w when the two maxima differ in
        # sign, e.g. a NaN padding row)
        o += ["  s_nop 4", f"  s_and_b32 s{g['d']}, s{g['lo']}, 255", f"  s_sub_u32 s{g['d'] + 1}, 255, s{g['d']}",
              [f"  s_cmp_lt_i32 s{g['hi']}, 0", f"  s_cselect_b32 s{g['ej'] + j}, s{g['d']}, s{g['d'] + 1}"]]
        return o

    def finish(rr):
        """lane 0: s of the 8 picks from LDS, weights s / sum x scale (dprep's order), mask bits + weights -> tables"""
        g = RG[rr]
        SV, T0, T1, T2, T3 = g['k'], g['m'], g['m'] + 1, g['t'], g['t'] + 1
        A(f"  s_mov_b64 s[{S_T}:{S_T + 1}], exec")
        A("  s_mov_b64 exec, 1")
        A(f"  s_lshl_b32 s{S_T + 2}, s{g['s_t']}, 10")
        for j in range(8):
            A(f"  s_lshl_b32 s{S_T + 3}, s{g['ej'] + j}, 2")
            A(f"  s_add_u32 s{S_T + 3}, s{S_T + 3}, s{S_T + 2}")
            A(f"  v_mov_b32 v{T3}, s{S_T + 3}")
            A(f"  ds_read_b32 v{SV + j}, v{T3}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_mov_b32 v{T0}, v{SV}")
        for j in range(1, 8):
            A(f"  v_add_f32 v{T0}, v{SV + j}, v{T0}")
        A(f"  v_rcp_f32 v{T0}, v{T0}")
        _nops(A, 1)
        A(f"  v_mul_f32 v{T0}, s{S_SC}, v{T0}")
        A(f"  s_lshl_b32 s{S_T + 2}, 1, s{g['s_t']}")
        A(f"  v_mov_b32 v{T1}, s{S_T + 2}")
        for j in range(9):
            if j < 8:
                A(f"  s_lshl_b32 s{S_T + 3}, s{g['ej'] + j}, 2")
                A(f"  v_mul_f32 v{T2}, v{SV + j}, v{T0}")
                A(f"  s_lshl_b32 s{S_T + 4}, s{g['ej'] + j}, 6")
            else:
                A(f"  s_mov_b32 s{S_T + 3}, {256 * 4}")
                A(f"  v_mov_b32 v{T2}, 1.0")
                A(f"  s_mov_b32 s{S_T + 4}, {256 * 64}")
            A(f"  v_mov_b32 v{T3}, s{S_T + 3}")
            A(f"  ds_or_b32 v{T3}, v{T1} offset:{F_TM}")
            A(f"  s_lshl_b32 s{S_T + 5}, s{g['s_t']}, 2")
            A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, s{S_T + 5}")
            A(f"  v_mov_b32 v{T3}, s{S_T + 4}")
            A(f"  ds_write_b32 v{T3}, v{T2} offset:{F_W}")
        A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")

    def zipped(lists):
        """interleave the rows' instruction lists; a nested list (a vcc compare + its selects) stays in one piece"""
        out = []
        for k in range(max(len(x) for x in lists)):
            for x in lists:
                if k < len(x):
                    out += x[k] if isinstance(x[k], list) else [x[k]]
        return out

    A(f"  s_mov_b32 s{S_T + 10}, s{S_WV}")
    A(f"  s_add_u32 s{S_T + 12}, s{S_WV}, 8")
    A(f"  s_cmp_ge_u32 s{S_T + 10}, s{S_M}")
    A("  s_cbranch_scc1 .Lf_rows_done")
    A(f"  s_cmp_ge_u32 s{S_T + 12}, s{S_M}")
    A("  s_cbranch_scc1 .Lf_one_row")
    for ln in zipped([prep_row(0), prep_row(1)]):                 # rows w and w + 8
        A(ln)
    for j in range(8 if "tk" not in KNOCK else 0):
        for ln in zipped([round_(0, j), round_(1, j)]):
            A(ln)
    A("  s_waitcnt lgkmcnt(0)")
    finish(0)
    finish(1)
    A("  s_branch .Lf_rows_done")
    A(".Lf_one_row:")
    for ln in zipped([prep_row(0)]):
        A(ln)
    for j in range(8 if "tk" not in KNOCK else 0):
        for ln in zipped([round_(0, j)]):
            A(ln)
    A("  s_waitcnt lgkmcnt(0)")
    finish(0)
    A(".Lf_rows_done:")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lf_comp_done")
    if "tc" in KNOCK:
        A("  s_branch .Lf_comp_done")
    # ---- compaction (wave 0): lane l, experts 4 l + i, ascending ids; LDS (and CTA 0: global) tables
    MS = 24
    A(f"  v_lshlrev_b32 v{V_TT}, 4, v{V_L}")
    A(f"  ds_read_b128 v[{MS}:{MS + 3}], v{V_TT} offset:{F_TM}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_mov_b32 v{V_TT + 1}, 0")
    A(f"  s_mov_b32 s{S_T + 8}, 0")
    for i in range(4):
        A(f"  v_cmp_ne_u32 s[{S_T + 2 * i}:{S_T + 2 * i + 1}], 0, v{MS + i}")
        _nops(A, 5)
        A(f"  v_mbcnt_lo_u32_b32 v{V_TT + 2}, s{S_T + 2 * i}, 0")
        A(f"  v_mbcnt_hi_u32_b32 v{V_TT + 2}, s{S_T + 2 * i + 1}, v{V_TT + 2}")
        A(f"  v_add_u32 v{V_TT + 1}, v{V_TT + 1}, v{V_TT + 2}")
        A(f"  s_bcnt1_i32_b64 s{S_T + 9}, s[{S_T + 2 * i}:{S_T + 2 * i + 1}]")
        A(f"  s_add_u32 s{S_T + 8}, s{S_T + 8}, s{S_T + 9}")
    A(f"  s_cmp_eq_u32 s2, 0")
    A(f"  s_cselect_b32 s{S_T + 10}, 1, 0")                          # CTA 0 writes the global table
    A(f"  v_mov_b32 v{V_TT + 3}, v{V_TT + 1}")
    for i in range(4):
        A(f"  s_mov_b64 exec, s[{S_T + 2 * i}:{S_T + 2 * i + 1}]")
        A(f"  s_cbranch_execz .Lf_slot{i}")
        A(f"  v_lshlrev_b32 v{V_TT + 4}, 2, v{V_TT + 3}")
        A(f"  v_lshlrev_b32 v{V_TT + 5}, 2, v{V_L}")
        A(f"  v_add_u32 v{V_TT + 5}, {i}, v{V_TT + 5}")             # expert 4 l + i
        A(f"  ds_write_b32 v{V_TT + 4}, v{V_TT + 5} offset:{F_EL}")
        A(f"  ds_write_b32 v{V_TT + 4}, v{MS + i} offset:{F_TI}")
        A(f"  s_cmp_eq_u32 s{S_T + 10}, 1")
        A(f"  s_cbranch_scc0 .Lf_slotg{i}")
        A(f"  global_store_dword v{V_TT + 4}, v{V_TT + 5}, s[{S_EL}:{S_EL + 1}]")
        A(f"  global_store_dword v{V_TT + 4}, v{MS + i}, s[{S_TM}:{S_TM + 1}]")
        A(f".Lf_slotg{i}:")
        A(f"  v_add_u32 v{V_TT + 3}, 1, v{V_TT + 3}")
        A(f".Lf_slot{i}:")
    # the shared expert at idx = total; ne = total + 1
    A("  s_mov_b64 exec, 1")
    A(f"  v_mov_b32 v{V_TT + 4}, s{S_T + 8}")
    A(f"  v_lshlrev_b32 v{V_TT + 4}, 2, v{V_TT + 4}")
    A(f"  v_mov_b32 v{V_TT + 5}, 256")
    A(f"  v_mov_b32 v{V_TT + 6}, 0")
    A(f"  ds_read_b32 v{V_TT + 7}, v{V_TT + 6} offset:{F_TM + 1024}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  ds_write_b32 v{V_TT + 4}, v{V_TT + 5} offset:{F_EL}")
    A(f"  ds_write_b32 v{V_TT + 4}, v{V_TT + 7} offset:{F_TI}")
    A(f"  s_add_u32 s{S_T + 9}, s{S_T + 8}, 1")
    A(f"  v_mov_b32 v{V_TT + 2}, s{S_T + 9}")
    A(f"  ds_write_b32 v{V_TT + 6}, v{V_TT + 2} offset:{F_NE}")
    A("  s_mov_b64 exec, -1")                                     # ids 0 / masks 0 at ne .. ne + 63 (down's dummies)
    A(f"  v_add_u32 v{V_TT + 8}, s{S_T + 9}, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_TT + 8}, 2, v{V_TT + 8}")
    A(f"  v_mov_b32 v{V_TT + 9}, 0")
    A(f"  ds_write_b32 v{V_TT + 8}, v{V_TT + 9} offset:{F_EL}")
    A(f"  ds_write_b32 v{V_TT + 8}, v{V_TT + 9} offset:{F_TI}")
    A("  s_mov_b64 exec, 1")
    A(f"  s_cmp_eq_u32 s{S_T + 10}, 1")
    A("  s_cbranch_scc0 .Lf_glob_done")
    A(f"  global_store_dword v{V_TT + 4}, v{V_TT + 5}, s[{S_EL}:{S_EL + 1}]")
    A(f"  global_store_dword v{V_TT + 4}, v{V_TT + 7}, s[{S_TM}:{S_TM + 1}]")
    A(f"  global_store_dword v{V_TT + 6}, v{V_TT + 2}, s[{S_NEP}:{S_NEP + 1}]")
    A("  s_mov_b64 exec, -1")
    A(f"  v_mov_b32 v{V_TT + 6}, 0")
    A(f"  v_add_u32 v{V_TT + 4}, s{S_T + 9}, v{V_L}")              # tmask[ne .. ne + 63] = 0 (dn's dummies)
    A(f"  v_lshlrev_b32 v{V_TT + 4}, 2, v{V_TT + 4}")
    A(f"  global_store_dword v{V_TT + 4}, v{V_TT + 6}, s[{S_TM}:{S_TM + 1}]")
    A(".Lf_glob_done:")
    A("  s_mov_b64 exec, -1")
    A(".Lf_comp_done:")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")


PF_A = 96                                                    # the prefetch's discard registers (no other phase uses them)


def prefetch_w2(A):
    """CTA b < 192 touches its down slice (rows 32 b .. 32 b + 31 of every touched expert: 4 KB of w2 + 256 B of
    scales) with one dword per 128 B line, data discarded: into its XCD's L2 / the MALL while gate / up streams w13
    (nt). Wave w: experts w + 8 i; an instruction covers 2 experts (lanes 0..31 / 32..63)."""
    NDN = dmoe.H // (16 * dmoe.DN_NT)
    A(f"  s_cmp_ge_u32 s2, {NDN}")
    A("  s_cbranch_scc1 .Lf_pf_done")
    A(f"  s_load_dwordx4 s[{S_T}:{S_T + 3}], s[0:1], {hex(DN_KB)}")          # w2, s2
    A(f"  v_mov_b32 v4, {F_NE}")
    A("  ds_read_b32 v4, v4")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_T + 4}, v4")                            # ne
    A(f"  v_and_b32 v5, 31, v{1}")                                        # line
    A(f"  v_lshrrev_b32 v6, 5, v{1}")                                     # which of the 2 experts
    A(f"  v_lshlrev_b32 v6, 3, v6")
    A(f"  v_add_u32 v6, s{S_WV}, v6")                                     # k = w + 8 (2 q + l / 32)
    A(f"  s_lshl_b32 s{S_T + 5}, s2, 12")                                 # 4096 b
    A(f"  s_lshl_b32 s{S_T + 6}, s2, 8")                                  # 256 b
    A(f"  v_lshlrev_b32 v7, 7, v5")
    A(f"  v_add_u32 v7, s{S_T + 5}, v7")                                  # w2 slice line
    A(f"  v_cmp_gt_u32 s[{S_T + 8}:{S_T + 9}], 2, v5")                    # lanes on the 2 scale lines
    A(f"  v_lshlrev_b32 v8, 7, v5")
    A(f"  v_add_u32 v8, s{S_T + 6}, v8")
    A(f"  s_mov_b32 s{S_T + 7}, s{S_WV}")
    A(".Lf_pf:")
    A(f"  s_cmp_ge_u32 s{S_T + 7}, s{S_T + 4}")
    A("  s_cbranch_scc1 .Lf_pf_done")
    A(f"  v_cmp_gt_u32 vcc, s{S_T + 4}, v6")
    A("  s_and_saveexec_b64 s[{0}:{1}], vcc".format(S_T + 10, S_T + 11))
    A(f"  v_lshlrev_b32 v9, 2, v6")
    A(f"  ds_read_b32 v9, v9 offset:{F_EL}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_mul_u32_u24 v10, {dmoe.W2_E}, v9")
    A(f"  v_add_u32 v10, v10, v7")
    A(f"  global_load_dword a{PF_A}, v10, s[{S_T}:{S_T + 1}]")
    A(f"  s_and_b64 exec, exec, s[{S_T + 8}:{S_T + 9}]")
    A(f"  v_mul_u32_u24 v10, {dmoe.S2_E}, v9")
    A(f"  v_add_u32 v10, v10, v8")
    A(f"  global_load_dword a{PF_A + 1}, v10, s[{S_T + 2}:{S_T + 3}]")
    A("  s_mov_b64 exec, -1")
    A(f"  v_add_u32 v6, 16, v6")
    A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, 16")
    A("  s_branch .Lf_pf")
    A(".Lf_pf_done:")
    A("  s_mov_b64 exec, -1")


def source(dn):
    """dn: the down phase too (after a second grid barrier; CTAs >= 192 end there), else prep + gate / up only"""
    c = []
    A = c.append
    name = (("dmf_all" if dn else "dmf_pu") + ("_pf" if os.environ.get("DMF_PF", "0") == "1" else "")
            + ("" if dmoe.NT_W else "_plain") + (f"_stop{os.environ['DMF_STOP']}" if os.environ.get("DMF_STOP") else "")
            + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx16 s[20:35], s[0:1], 0x40")
    A("  s_load_dwordx4 s[36:39], s[0:1], 0x80")
    A("  s_load_dword s40, s[0:1], 0x90")
    A(f"  v_readfirstlane_b32 s{S_WV}, v0")
    A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    stop = os.environ.get("DMF_STOP", "")                       # timing only: end after phase p / b(arrier) / t
    nv_p = phase_p(A)
    if stop == "p":
        A("  s_endpgm")
    phase_t_pre(A)
    grid_barrier(A, 1)
    if stop == "b":
        A("  s_endpgm")
    phase_t(A)
    if stop == "t":
        A("  s_endpgm")
    pf = dn and os.environ.get("DMF_PF", "0") == "1"            # measured: hurts
    if pf:
        prefetch_w2(A)
    body, nv_u, ag_u = dmoe.source_ug2(1, fused=dict(ne=F_NE, el=F_EL, ti=F_TI, w=F_W, dn=dn, nt=dmoe.NT_W))
    nv_d = ag_d = 0
    if dn:
        assert body[-1] == "  s_endpgm"
        c += body[:-1]
        A(f"  s_load_dwordx2 s[{S_BAR}:{S_BAR + 1}], s[0:1], {hex(KA.off['bar'])}")   # (ug2 used these SGPRs)
        A(f"  v_readfirstlane_b32 s{S_WV}, v0")
        A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
        A("  s_waitcnt lgkmcnt(0)")
        grid_barrier(A, 2)
        A(f"  s_cmp_ge_u32 s2, {dmoe.H // (16 * dmoe.DN_NT)}")
        A("  s_cbranch_scc1 .Lf_end")
        body_d, nv_d, ag_d = dmoe.source_dn(1, fused=dict(kbase=DN_KB, ne=F_NE, el=F_EL, ti=F_TI, nt=dmoe.NT_W))
        c += body_d
        A(".Lf_end:")
        A("  s_endpgm")
    else:
        c += body
    assert ag_u >= 96                                            # phase P's gate row in a[0:95]
    ag = max(ag_u, ag_d, PF_A + 2 if pf else 0)
    return name, kernel_source(name, c, KA, lds=LDS, vgprs=max(nv_p, nv_u, nv_d), agprs=ag, sgprs=80,
                               block=64 * NW)


_k = {}


def kernel(dn):
    if dn not in _k:
        assert dmoe.ACT == "fp8" and dmoe.NW_DN == NW
        name, src = source(dn)
        _k[dn] = Kernel(name, src, KA)
    return _k[dn]


class Work:
    def __init__(self, device):
        import torch

        self.logits = torch.empty(4, 32, NE_R, dtype=torch.float32, device=device)   # partials [S][t][e]
        self.bar = torch.zeros(BAR_BYTES // 4, dtype=torch.int32, device=device)


def run(moe, x, ws, out=None):
    """x [M <= 16, 6144] bf16: prep + gate / up (moe's hq / hs / elist / tmask / ne written); with out: the down
    phase too, out [M, 6144] bf16 = the MoE (one launch)"""
    import struct

    M = x.shape[0]
    assert M <= 16
    d = dict(d_w2=moe.w2, d_s2=moe.s2, d_hq=moe.hq, d_hs=moe.hs, d_elist=moe.elist, d_picks=moe.picks, d_out=out,
             d_m=M, d_pad=0, d_tmask=moe.tmask, d_nep=moe.ne) if out is not None else {
        "d_" + n: (0 if k == "u32" else moe.hq) for n, k in dmoe.KA_DN.args}
    kernel(out is not None)(NCTA, 64 * NW, w13=moe.w13, s13=moe.s13, xq=moe.xq, xs=moe.xs, elist=moe.elist,
                            picks=moe.picks, wtab=moe.wtab, hq=moe.hq, hs=moe.hs, m=M, tmask=moe.tmask, nep=moe.ne,
                            ncta=NCTA, x=x, wg=moe.wg, bias=moe.bias, logits=ws.logits, bar=ws.bar,
                            scale=struct.unpack("<I", struct.pack("<f", moe.scale))[0], **d)
    return out


def forward(moe, x, ws, out):
    """the whole MoE in one launch"""
    return run(moe, x, ws, out)


def forward2(moe, x, ws, out):
    """the fused prep + gate / up, then dmoe's down kernel (two launches)"""
    run(moe, x, ws)
    dmoe._kernel("dn", 1)(dmoe.H // (16 * dmoe.DN_NT), 64 * dmoe.NW_DN, w2=moe.w2, s2=moe.s2, hq=moe.hq, hs=moe.hs,
                          elist=moe.elist, picks=moe.picks, out=out, m=x.shape[0], pad=0, tmask=moe.tmask, nep=moe.ne)
    return out
