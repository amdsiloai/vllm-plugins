"""Decode MoE prep in one launch, gfx950 asm: the router GEMM, sigmoid + bias top-8 (+ the shared
expert), the touched-expert table and the MXFP8 quant of x, for moe/dmoe.py's kernels. Rows M <= 32.

    dprep.prep(x, wg, bias, scale, ws)      # x bf16 [M, 6144], wg bf16 [256, 6144], bias f32 [256]; ws: a Work

Phase A (64 CTAs = 16 expert tiles x 4 K splits, 4 waves = 4 K quarters of 384): logits partial[S][t][e] by
`v_mfma_f32_16x16x32_bf16` (A = 16 gate rows, B = the tokens), the 4 waves summed through LDS in order, stored with
sc0 sc1 (device scope: the last CTA may sit on another XCD); each CTA also quantizes 3 M of x's M 192 32-blocks
(E8M0 2^ceil(log2(amax / 448)), the layouts of dmoe.mxfp8_x). Ticket: `global_atomic_inc` wrapping at 63.
Phase B (the last CTA): logits = the 4 partials in split order; wave w takes rows w, w + 4, ...: lane l holds
experts 4 l .. 4 l + 3, s = sigmoid(logit), 8 rounds of a wave max of s + bias (ties: the lowest expert id),
weights = s / sum(s) x scale; picks -> LDS (token mask per expert by ds_or, weight[e][t]); the shared expert 256 for
every token with weight 1. Wave 0 compacts the touched experts in ascending id order (ballots + mbcnt): elist,
tmask, wtab [i][32], ne; tmask zeroed for ne .. ne + 63 (the down kernel's dummies).
"""

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

ACT = os.environ.get("DMOE_ACT", "fp8")       # x as MXFP8 or MXFP6 (dmoe.ACT)

H, NE_R = 6144, 256
KNOCK = frozenset(x for x in os.environ.get("DPREP_KNOCK", "").split(",") if x)   # timing only: q, b, topk, comp
NCTA = 64
KA = KArgs(("x", "ptr"), ("wg", "ptr"), ("bias", "ptr"), ("part", "ptr"), ("cnt", "ptr"), ("xq", "ptr"),
           ("xs", "ptr"), ("elist", "ptr"), ("tmask", "ptr"), ("wtab", "ptr"), ("nep", "ptr"), ("m", "u32"),
           ("scale", "u32"))
assert KA.off["m"] == 88
_NW_ENV = os.environ.get("DPREP_NW")


def nwp_for(mt):
    """waves per CTA (K slices in phase A, row groups in phase B): 8 at <= 16 rows, 16 at 32"""
    return int(_NW_ENV) if _NW_ENV else (8 if mt == 1 else 16)


NWP = 16
KJ = 1536 // NWP // 32               # MFMA steps per wave
LDS_RED = 0                          # phase A: [wave][tg 2][lane 64][16 B]
LDS_TM = 0                           # phase B (over phase A's sums, done by then): token mask per expert [272]
LDS_W = LDS_TM + 272 * 4             # weights [257][32] f32
LDS_FLAG = LDS_W + 257 * 32 * 4
LDS = max(LDS_FLAG + 16, NWP * 2048)


def _nops(A, n):
    for _ in range(n // 8):
        A("  s_nop 7")
    if n % 8:
        A(f"  s_nop {n % 8 - 1}")


def f32(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def source(mt):
    global NWP, KJ, LDS
    NWP = nwp_for(mt)
    KJ = 1536 // NWP // 32
    LDS = max(LDS_FLAG + 16, NWP * 2048)
    name = f"dmoe_prep_m{mt}" + ("_x6" if ACT == "fp6" else "")
    c = []
    A = c.append
    S_X, S_WG, S_BI, S_PA, S_CN, S_XQ, S_XS, S_EL, S_TMK, S_WT, S_NEP, S_M, S_SC = (
        4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 27)
    S_WV, S_TT, S_SS = 28, 29, 30
    S_T = 32                                                     # 32..47
    S_EJ = 48                                                    # 8 expert ids
    S_SJ = 56                                                    # 8 s values
    V_TID, V_L, V_R, V_G = 0, 1, 2, 3
    V_T = 4                                                      # 4..15
    V_ACC = 16                                                   # mt x 4
    V_A = 24                                                     # KJ x 4 (bf16 A)
    V_B = V_A + 4 * KJ                                           # KJ x 4 x mt
    nv = V_B + 4 * KJ * mt
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx8 s[20:27], s[0:1], 0x40")
    A(f"  v_readfirstlane_b32 s{S_WV}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A(f"  s_and_b32 s{S_TT}, s2, 15")
    A(f"  s_lshr_b32 s{S_SS}, s2, 4")
    A("  s_waitcnt lgkmcnt(0)")
    # ---- router partial: k0 = 1536 S + 384 w; A lane (g, r): wg[16 T + r][k0 + 32 j + 8 g ..]; B lane (g, t): x[t][..]
    A(f"  s_mul_i32 s{S_T}, s{S_SS}, {1536 * 2}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {1536 // NWP * 2}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")                  # k0 bytes
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_G}")                       # 8 g bf16 = 16 g B
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_TT}, 4")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_R}")              # expert row
    A(f"  v_mul_u32_u24 v{V_T + 1}, {H * 2}, v{V_T + 1}")
    A(f"  v_add_u32 v{V_T + 1}, v{V_T}, v{V_T + 1}")
    for j in range(KJ):
        A(f"  global_load_dwordx4 v[{V_A + 4 * j}:{V_A + 4 * j + 3}], v{V_T + 1}, s[{S_WG}:{S_WG + 1}] offset:{64 * j}")
    A(f"  s_sub_u32 s{S_T + 3}, s{S_M}, 1")
    for tg in range(mt):
        A(f"  v_add_u32 v{V_T + 2}, {16 * tg}, v{V_R}")
        A(f"  v_min_u32 v{V_T + 2}, s{S_T + 3}, v{V_T + 2}")
        A(f"  v_mul_u32_u24 v{V_T + 2}, {H * 2}, v{V_T + 2}")
        A(f"  v_add_u32 v{V_T + 2}, v{V_T}, v{V_T + 2}")
        for j in range(KJ):
            b = V_B + 4 * KJ * tg + 4 * j
            A(f"  global_load_dwordx4 v[{b}:{b + 3}], v{V_T + 2}, s[{S_X}:{S_X + 1}] offset:{64 * j}")
    # ---- x quant: thread k < 3 M of CTA b: block c = b 3 M + k (t = c / 192, cb = c % 192)
    VQ = V_B + 4 * KJ * mt                                       # 16 x + 8 out + temps
    nv = max(nv, VQ + 32)
    A(f"  s_mul_i32 s{S_T + 4}, s{S_M}, {0 if 'q' in KNOCK else 3}")
    A(f"  v_cmp_gt_u32 vcc, s{S_T + 4}, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_T + 6}:{S_T + 7}], vcc")
    A(f"  s_cbranch_execz .Lq_done")
    A(f"  s_mul_i32 s{S_T + 5}, s2, s{S_T + 4}")
    A(f"  v_add_u32 v{VQ}, s{S_T + 5}, v{V_TID}")                 # c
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
    if ACT == "fp6":           # e = ceil(log2(amax / 7.5)) = E - 3 + (mant > 0.9375); one packing convert (x / 2^e)
        A(f"  v_cmp_lt_f32 vcc, 0x3f700000, v{m_}")
        A(f"  v_addc_co_u32 v{e_}, vcc, -3, v{e_}, vcc")
        A(f"  v_max_i32 v{e_}, 0xffffff81, v{e_}")
        A(f"  v_min_i32 v{e_}, 0x7f, v{e_}")
        A(f"  v_ldexp_f32 v{m_}, 1.0, v{e_}")
        A(f"  v_cvt_scalef32_pk32_fp6_bf16 v[{VQ + 24}:{VQ + 29}], v[{VQ + 8}:{VQ + 23}], v{m_}")
        _nops(A, 4)
        A(f"  v_mul_u32_u24 v{VQ + 3}, {H * 3 // 4}, v{VQ + 1}")
        A(f"  v_mul_u32_u24 v{tl}, 24, v{VQ + 2}")
        A(f"  v_add_u32 v{VQ + 3}, v{tl}, v{VQ + 3}")
        for q in range(3):
            A(f"  global_store_dwordx2 v{VQ + 3}, v[{VQ + 24 + 2 * q}:{VQ + 25 + 2 * q}], s[{S_XQ}:{S_XQ + 1}] "
              f"offset:{8 * q}")
    else:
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
        A(f"  global_store_dwordx4 v{VQ + 3}, v[{VQ + 24}:{VQ + 27}], s[{S_XQ}:{S_XQ + 1}]")
        A(f"  global_store_dwordx4 v{VQ + 3}, v[{VQ + 28}:{VQ + 31}], s[{S_XQ}:{S_XQ + 1}] offset:16")
    # xs[t][cb % 4][cb / 4]
    A(f"  v_mul_u32_u24 v{VQ + 3}, 192, v{VQ + 1}")
    A(f"  v_and_b32 v{tl}, 3, v{VQ + 2}")
    A(f"  v_mul_u32_u24 v{tl}, 48, v{tl}")
    A(f"  v_add_u32 v{VQ + 3}, v{tl}, v{VQ + 3}")
    A(f"  v_lshrrev_b32 v{tl}, 2, v{VQ + 2}")
    A(f"  v_add_u32 v{VQ + 3}, v{tl}, v{VQ + 3}")
    A(f"  v_add_u32 v{e_}, 0x7f, v{e_}")
    A(f"  global_store_byte v{VQ + 3}, v{e_}, s[{S_XS}:{S_XS + 1}]")
    A(".Lq_done:")
    A(f"  s_mov_b64 exec, -1")
    # ---- router MFMAs
    A("  s_waitcnt vmcnt(0)")
    for tg in range(mt):
        acc = V_ACC + 4 * tg
        for j in range(KJ):
            cin = "0" if j == 0 else f"v[{acc}:{acc + 3}]"
            A(f"  v_mfma_f32_16x16x32_bf16 v[{acc}:{acc + 3}], v[{V_A + 4 * j}:{V_A + 4 * j + 3}], "
              f"v[{V_B + 4 * KJ * tg + 4 * j}:{V_B + 4 * KJ * tg + 4 * j + 3}], {cin}")
    _nops(A, 16)
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  s_mul_i32 s{S_T}, s{S_WV}, {mt * 1024}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    for tg in range(mt):
        A(f"  ds_write_b128 v{V_T}, v[{V_ACC + 4 * tg}:{V_ACC + 4 * tg + 3}] offset:{LDS_RED + 1024 * tg}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lticket")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for w in range(1, NWP):
        for tg in range(mt):
            A(f"  ds_read_b128 v[{V_A + 4 * tg}:{V_A + 4 * tg + 3}], v{V_T} offset:{LDS_RED + mt * 1024 * w + 1024 * tg}")
        A("  s_waitcnt lgkmcnt(0)")
        for i in range(4 * mt):
            A(f"  v_add_f32 v{V_ACC + i}, v{V_ACC + i}, v{V_A + i}")
    # part[S][t][16 T + 4 g + i], t < M
    for tg in range(mt):
        A(f"  v_add_u32 v{V_T + 1}, {16 * tg}, v{V_R}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T + 1}")
        A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
        A(f"  s_lshl_b32 s{S_T + 2}, s{S_SS}, 5")
        A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_T + 1}")
        A(f"  v_lshlrev_b32 v{V_T + 1}, 10, v{V_T + 1}")          # x 256 x 4
        A(f"  s_lshl_b32 s{S_T + 2}, s{S_TT}, 6")
        A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_T + 1}")
        A(f"  v_lshl_add_u32 v{V_T + 1}, v{V_G}, 4, v{V_T + 1}")
        A(f"  global_store_dwordx4 v{V_T + 1}, v[{V_ACC + 4 * tg}:{V_ACC + 4 * tg + 3}], s[{S_PA}:{S_PA + 1}] sc0 sc1")
        A("  s_mov_b64 exec, -1")
    A(".Lticket:")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Ltw")
    A(f"  v_mov_b32 v{V_T}, {NCTA - 1}")
    A(f"  v_mov_b32 v{V_T + 1}, 0")
    A(f"  s_mov_b64 s[{S_T}:{S_T + 1}], exec")
    A("  s_mov_b64 exec, 1")
    A(f"  global_atomic_inc v{V_T + 2}, v{V_T + 1}, v{V_T}, s[{S_CN}:{S_CN + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_mov_b32 v{V_T + 3}, {LDS_FLAG}")
    A(f"  ds_write_b32 v{V_T + 3}, v{V_T + 2}")
    A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")
    A("  s_waitcnt lgkmcnt(0)")
    A(".Ltw:")
    A("  s_barrier")
    A(f"  v_mov_b32 v{V_T + 3}, {LDS_FLAG}")
    A(f"  ds_read_b32 v{V_T + 2}, v{V_T + 3}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_T}, v{V_T + 2}")
    A(f"  s_cmp_eq_u32 s{S_T}, {NCTA - 1}")
    A("  s_cbranch_scc0 .Lend")
    if "b" in KNOCK:
        A("  s_branch .Lend")
    # ---- phase B (last CTA): zero the token masks
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_TID}")
    A(f"  v_mov_b32 v{V_T + 1}, 0")
    A(f"  v_cmp_gt_u32 vcc, 272, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
    A(f"  ds_write_b32 v{V_T}, v{V_T + 1} offset:{LDS_TM}")
    A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")
    A(f"  v_cmp_gt_u32 vcc, 16, v{V_TID}")                       # (272 = 256 + 16: threads 0..15 again)
    A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
    A(f"  ds_write_b32 v{V_T}, v{V_T + 1} offset:{LDS_TM + 1024}")
    A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    # lane l: bias of experts 4 l .. 4 l + 3
    VB4, VS4, VQ4, VX = 24, 28, 32, 36                           # bias, s, s + bias (taken: -inf), partial temp (16)
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  global_load_dwordx4 v[{VB4}:{VB4 + 3}], v{V_T}, s[{S_BI}:{S_BI + 1}]")
    def row_body(rr):
        for i in range(4):
            x_ = VX + 16 * rr + i
            for S in range(1, 4):
                A(f"  v_add_f32 v{x_}, v{x_}, v{VX + 16 * rr + 4 * S + i}")
            A(f"  v_mul_f32 v{VS4 + i}, 0xbfb8aa3b, v{x_}")
            A(f"  v_exp_f32 v{VS4 + i}, v{VS4 + i}")
            _nops(A, 1)
            A(f"  v_add_f32 v{VS4 + i}, 1.0, v{VS4 + i}")
            A(f"  v_rcp_f32 v{VS4 + i}, v{VS4 + i}")
            _nops(A, 1)
            A(f"  v_add_f32 v{VQ4 + i}, v{VS4 + i}, v{VB4 + i}")
        T0, T1, T2, T3 = V_T + 4, V_T + 5, V_T + 6, V_T + 7
        for j in range(8 if "topk" not in KNOCK else 0):
            A(f"  v_max3_f32 v{T0}, v{VQ4}, v{VQ4 + 1}, v{VQ4 + 2}")
            A(f"  v_max_f32 v{T0}, v{T0}, v{VQ4 + 3}")
            for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_ror:4", "row_ror:8"):
                A(f"  v_mov_b32 v{T1}, v{T0}")
                _nops(A, 2)
                A(f"  v_max_f32_dpp v{T0}, v{T1}, v{T0} {ctl} row_mask:0xf bank_mask:0xf")
            for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
                A(f"  v_mov_b32 v{T1}, v{T0}")
                _nops(A, 2)
                A(f"  {sw} v{T0}, v{T1}")
                _nops(A, 4)
                A(f"  v_max_f32 v{T0}, v{T0}, v{T1}")
            # first slot i of the lane equal to the max (4: none), its s
            A(f"  v_mov_b32 v{T1}, 4")
            A(f"  v_mov_b32 v{T2}, 0")
            for i in (3, 2, 1, 0):
                A(f"  v_cmp_eq_f32 vcc, v{T0}, v{VQ4 + i}")
                A(f"  v_cndmask_b32_e64 v{T1}, v{T1}, {i}, vcc")
                A(f"  v_cndmask_b32 v{T2}, v{T2}, v{VS4 + i}, vcc")
            A(f"  v_cmp_gt_u32 vcc, 4, v{T1}")
            A(f"  s_ff1_i32_b64 s{S_T + 2}, vcc")                     # the lowest lane: the lowest expert id
            _nops(A, 4)
            A(f"  v_readlane_b32 s{S_T + 3}, v{T1}, s{S_T + 2}")
            A(f"  v_readlane_b32 s{S_SJ + j}, v{T2}, s{S_T + 2}")
            _nops(A, 5)                                               # VALU-written SGPRs, read by VALU / SALU
            A(f"  s_lshl_b32 s{S_EJ + j}, s{S_T + 2}, 2")
            A(f"  s_add_u32 s{S_EJ + j}, s{S_EJ + j}, s{S_T + 3}")
            # take it: lane L slot i -> -inf
            A(f"  v_mov_b32 v{T3}, s{S_T + 2}")
            A(f"  v_cmp_eq_u32 s[{S_T + 4}:{S_T + 5}], v{T3}, v{V_L}")
            for i in range(4):
                A(f"  v_cmp_eq_u32 vcc, {i}, v{T1}")
                A(f"  s_and_b64 vcc, vcc, s[{S_T + 4}:{S_T + 5}]")
                A(f"  v_cndmask_b32 v{VQ4 + i}, v{VQ4 + i}, v{V_T + 8}, vcc")
        # weights: w_j = s_j / sum x scale
        A(f"  v_mov_b32 v{T0}, s{S_SJ}")
        for j in range(1, 8):
            A(f"  v_add_f32 v{T0}, s{S_SJ + j}, v{T0}")
        A(f"  v_rcp_f32 v{T0}, v{T0}")
        _nops(A, 1)
        A(f"  v_mul_f32 v{T0}, s{S_SC}, v{T0}")
        # lane 0: LDS table writes
        A(f"  s_mov_b64 s[{S_T}:{S_T + 1}], exec")
        A("  s_mov_b64 exec, 1")
        A(f"  s_lshl_b32 s{S_T + 2}, 1, s{S_T + 10}")
        A(f"  v_mov_b32 v{T1}, s{S_T + 2}")
        for j in range(9):
            if j < 8:
                A(f"  s_lshl_b32 s{S_T + 3}, s{S_EJ + j}, 2")
                A(f"  v_mul_f32 v{T2}, s{S_SJ + j}, v{T0}")
                A(f"  s_lshl_b32 s{S_T + 4}, s{S_EJ + j}, 7")
            else:                                                     # the shared expert 256, weight 1
                A(f"  s_mov_b32 s{S_T + 3}, {256 * 4}")
                A(f"  v_mov_b32 v{T2}, 1.0")
                A(f"  s_mov_b32 s{S_T + 4}, {256 * 128}")
            A(f"  v_mov_b32 v{T3}, s{S_T + 3}")
            A(f"  ds_or_b32 v{T3}, v{T1} offset:{LDS_TM}")
            A(f"  s_lshl_b32 s{S_T + 5}, s{S_T + 10}, 2")
            A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, s{S_T + 5}")
            A(f"  v_mov_b32 v{T3}, s{S_T + 4}")
            A(f"  ds_write_b32 v{T3}, v{T2} offset:{LDS_W}")
        A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")

    A(f"  v_mov_b32 v{V_T + 8}, 0xff800000")                    # -inf (taken)
    RR = -(-16 * mt // NWP)                                       # rows per wave (M <= 16 mt)
    # every row's 4 partials up front (rows past M: row M - 1, unused)
    A(f"  s_sub_u32 s{S_T + 11}, s{S_M}, 1")
    for rr in range(RR):
        A(f"  s_add_u32 s{S_T + 10}, s{S_WV}, {NWP * rr}")
        A(f"  s_min_u32 s{S_T + 10}, s{S_T + 10}, s{S_T + 11}")
        A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
        A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 10}, 10")
        A(f"  v_add_u32 v{V_T}, s{S_T + 2}, v{V_T}")
        for S in range(4):
            if S:
                A(f"  v_add_u32 v{V_T}, {32 * 1024}, v{V_T}")
            A(f"  global_load_dwordx4 v[{VX + 16 * rr + 4 * S}:{VX + 16 * rr + 4 * S + 3}], v{V_T}, "
              f"s[{S_PA}:{S_PA + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    for rr in range(RR):
        A(f"  s_add_u32 s{S_T + 10}, s{S_WV}, {NWP * rr}")             # row t
        A(f"  s_cmp_ge_u32 s{S_T + 10}, s{S_M}")
        A("  s_cbranch_scc1 .Lrows_done")
        row_body(rr)
    A(".Lrows_done:")

    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lend")
    if "comp" in KNOCK:
        A("  s_branch .Lend")
    # ---- compaction (wave 0): lane l, experts 4 l + i
    MS = 24                                                       # 4 masks
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  ds_read_b128 v[{MS}:{MS + 3}], v{V_T} offset:{LDS_TM}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_mov_b32 v{V_T + 1}, 0")                               # prefix of this lane
    A(f"  s_mov_b32 s{S_T + 8}, 0")                               # total
    for i in range(4):
        A(f"  v_cmp_ne_u32 s[{S_T + 2 * i}:{S_T + 2 * i + 1}], 0, v{MS + i}")
        _nops(A, 5)
        A(f"  v_mbcnt_lo_u32_b32 v{V_T + 2}, s{S_T + 2 * i}, 0")
        A(f"  v_mbcnt_hi_u32_b32 v{V_T + 2}, s{S_T + 2 * i + 1}, v{V_T + 2}")
        A(f"  v_add_u32 v{V_T + 1}, v{V_T + 1}, v{V_T + 2}")
        A(f"  s_bcnt1_i32_b64 s{S_T + 9}, s[{S_T + 2 * i}:{S_T + 2 * i + 1}]")
        A(f"  s_add_u32 s{S_T + 8}, s{S_T + 8}, s{S_T + 9}")
    if os.environ.get("DPREP_DBG"):      # wtab row 200 + l: prefix, the 4 masks, exec lo / hi
        A(f"  v_lshlrev_b32 v{V_T + 2}, 7, v{V_L}")
        A(f"  v_add_u32 v{V_T + 2}, {200 * 128}, v{V_T + 2}")
        A(f"  global_store_dword v{V_T + 2}, v{V_T + 1}, s[{S_WT}:{S_WT + 1}]")
        A(f"  global_store_dwordx4 v{V_T + 2}, v[{MS}:{MS + 3}], s[{S_WT}:{S_WT + 1}] offset:16")
        A("  v_mov_b32 v40, exec_lo")
        A("  v_mov_b32 v41, exec_hi")
        A(f"  v_mov_b32 v42, s{S_T}")
        A(f"  v_mov_b32 v43, s{S_T + 1}")
        A(f"  global_store_dwordx4 v{V_T + 2}, v[40:43], s[{S_WT}:{S_WT + 1}] offset:32")
    # slot i: idx = prefix + touched(i' < i); write elist / tmask / wtab
    A(f"  v_mov_b32 v{V_T + 3}, v{V_T + 1}")
    for i in range(4):
        A(f"  s_mov_b64 exec, s[{S_T + 2 * i}:{S_T + 2 * i + 1}]")
        A(f"  s_cbranch_execz .Lslot{i}")
        A(f"  v_lshlrev_b32 v{V_T + 4}, 2, v{V_T + 3}")
        A(f"  v_lshlrev_b32 v{V_T + 5}, 2, v{V_L}")
        A(f"  v_add_u32 v{V_T + 5}, {i}, v{V_T + 5}")             # expert 4 l + i
        A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_EL}:{S_EL + 1}]")
        A(f"  global_store_dword v{V_T + 4}, v{MS + i}, s[{S_TMK}:{S_TMK + 1}]")
        A(f"  v_lshlrev_b32 v{V_T + 6}, 7, v{V_T + 5}")           # wL row (128 B)
        for q in range(8):
            A(f"  ds_read_b128 v[{40 + 4 * q}:{43 + 4 * q}], v{V_T + 6} offset:{LDS_W + 16 * q}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_lshlrev_b32 v{V_T + 7}, 7, v{V_T + 3}")
        for q in range(8):
            A(f"  global_store_dwordx4 v{V_T + 7}, v[{40 + 4 * q}:{43 + 4 * q}], s[{S_WT}:{S_WT + 1}] offset:{16 * q}")
        A(f"  v_add_u32 v{V_T + 3}, 1, v{V_T + 3}")
        A(f".Lslot{i}:")
    # the shared expert at idx = total; ne = total + 1; zero tmask[ne .. ne + 63]
    A("  s_mov_b64 exec, 1")
    A(f"  v_mov_b32 v{V_T + 4}, s{S_T + 8}")
    A(f"  v_lshlrev_b32 v{V_T + 4}, 2, v{V_T + 4}")
    A(f"  v_mov_b32 v{V_T + 5}, 256")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_EL}:{S_EL + 1}]")
    A(f"  v_mov_b32 v{V_T + 6}, 0")
    A(f"  ds_read_b32 v{V_T + 5}, v{V_T + 6} offset:{LDS_TM + 1024}")
    for q in range(8):
        A(f"  ds_read_b128 v[{40 + 4 * q}:{43 + 4 * q}], v{V_T + 6} offset:{LDS_W + 256 * 128 + 16 * q}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_TMK}:{S_TMK + 1}]")
    A(f"  v_mov_b32 v{V_T + 7}, s{S_T + 8}")
    A(f"  v_lshlrev_b32 v{V_T + 7}, 7, v{V_T + 7}")
    for q in range(8):
        A(f"  global_store_dwordx4 v{V_T + 7}, v[{40 + 4 * q}:{43 + 4 * q}], s[{S_WT}:{S_WT + 1}] offset:{16 * q}")
    A(f"  s_add_u32 s{S_T + 9}, s{S_T + 8}, 1")
    A(f"  v_mov_b32 v{V_T + 5}, s{S_T + 9}")
    A(f"  v_mov_b32 v{V_T + 6}, 0")
    A(f"  global_store_dword v{V_T + 6}, v{V_T + 5}, s[{S_NEP}:{S_NEP + 1}]")
    A("  s_mov_b64 exec, -1")
    A(f"  v_add_u32 v{V_T + 4}, s{S_T + 9}, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_T + 4}, 2, v{V_T + 4}")
    A(f"  v_mov_b32 v{V_T + 5}, 0")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_TMK}:{S_TMK + 1}]")
    A(".Lend:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=LDS, vgprs=max(nv, VX + 16 * RR, 80), agprs=0, sgprs=72,
                               block=64 * NWP)


_k = {}


def kernel(mt):
    if mt not in _k:
        name, src = source(mt)
        if KNOCK:
            name += "_k" + "_".join(sorted(KNOCK))
            src = src.replace("dmoe_prep_m", "dmoe_prep_k" + "_".join(sorted(KNOCK)) + "_m")
            name = name.replace("dmoe_prep_m", "dmoe_prep_k" + "_".join(sorted(KNOCK)) + "_m").split("_k" + "_".join(sorted(KNOCK)))[0] if False else src.split(".globl ")[1].split()[0]
        _k[mt] = Kernel(name, src, KA)
    return _k[mt]


class Work:
    def __init__(self, device):
        import torch

        self.part = torch.empty(4 * 32 * NE_R, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(1, dtype=torch.int32, device=device)


def prep(x, wg, bias, scale, ws, moe, xq, xs):
    """-> writes xq / xs and moe's elist / tmask / wtab / ne"""
    M = x.shape[0]
    mt = 1 if M <= 16 else 2
    kernel(mt)(NCTA, 64 * nwp_for(mt), x=x, wg=wg, bias=bias, part=ws.part, cnt=ws.cnt, xq=xq, xs=xs, elist=moe.elist,
               tmask=moe.tmask, wtab=moe.wtab, nep=moe.ne, m=M, scale=f32(scale))
