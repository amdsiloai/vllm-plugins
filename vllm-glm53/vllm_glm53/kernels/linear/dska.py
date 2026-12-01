"""The decode FP8 linears at 16-64 rows as one split-K launch (gfx950 asm, asm/kmod), with vLLM's dynamic 1 x 128
activation quant inside: a drop-in for vLLM's quant + aiter's
`gemm_a8w8_blockscale(xq, w, x_scale, w_scale, [128, 128], bf16)` for bf16 x [M, K], M <= 256 (above 64 rows: token
groups of 64, G = 2 / 4, the CTA index's low bits; each group its own partial columns and tickets).

    out[m, n] = sum_kb x_scale[m, kb] w_scale[n / 128, kb] sum_{k in kb} xq[m, k] w[n, k]

Grid: (N / 64 column tiles) x (S = KB / KS K slices), 1-D (b = slice x NCT + tile). CTA = 4 waves; wave w owns the 16
columns n0 = 64 tile + 16 w, all MT token tiles (16 tokens each, tokens >= M read row M - 1, never stored), the
slice's KS K blocks.

1. The wave issues its w loads (A: lane l = 16 q + r: row n0 + r, bytes 16 q and 64 + 16 q of each 128-block; 8 VGPRs
   per block, all KS blocks in flight).
2. The CTA quantizes the slice of x [16 MT, 128 KS] (aiter's rule: per token and 128-block, scale = amax x fp32(1/448),
   x x (1 / scale) saturated to +-448 (MODE.FP16_OVFL), RNE fp8) into LDS in MFMA B-operand order: (tile t, block
   kb) pairs round robin over the waves, lane (q, r) quantizes token 16 t + r's elements 16 q .. + 15 and 64 + 16 q ..
   + 15 (the bytes its B operand holds), the 4 lanes of a token meet for the amax by permlane swaps.
3. Per K block: B from LDS, `v_mfma_f32_16x16x128_f8f6f4` per token tile, D x (x_scale x w_scale) into fp32 acc.
4. S = 1: bf16 out. S > 1: the wave's fp32 partial [MT][lane][4] to part (device scope), a ticket per 16 columns
   (`global_atomic_inc` wrapping at S - 1: self-resetting); the last arriver sums the S partials in slice order
   (deterministic) and stores bf16.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("x", "ptr"), ("w", "ptr"), ("ws", "ptr"), ("out", "ptr"), ("part", "ptr"), ("cnt", "ptr"),
           ("m", "u32"), ("n", "u32"), ("kb", "u32"), ("wpitch", "u32"), ("x_rs", "u32"), ("o_rs", "u32"),
           ("ns", "u32"), ("nct", "u32"))
assert KA.off["m"] == 48 and KA.off["nct"] == 76

KNOCK = frozenset(x for x in os.environ.get("DSKA_KNOCK", "").split(",") if x)   # timing only: quant, mfma, red
INV448 = "0x3b124925"
AMAX_MIN = "0x2edbe6ff"   # fp32 1e-10: vLLM's amax floor (eps); FLT_MIN / 448 is a denormal, 1 / it inf, an all-zero
#                           block NaN
FRAG = False

S_X, S_W, S_WS, S_OUT, S_PART, S_CNT = 4, 6, 8, 10, 12, 14
S_M, S_N, S_KB, S_WP, S_XRS, S_ORS, S_NS, S_NCT = 16, 17, 18, 19, 20, 21, 22, 23
S_WAVE, S_CT, S_SL, S_N0, S_KB0 = 24, 25, 26, 27, 28
S_T = 30                                            # 30..37
S_GRP, S_GNC = 38, 39                               # token group, its first partial column (G > 1)
S_WSV = 40                                          # the slice's w_scale values (KS)
V_TID, V_L, V_R, V_Q = 0, 1, 2, 3
V_T = 4                                             # 4..11
V_WOFF, V_XOFF, V_LB = 12, 13, 14                   # w lane offset, x lane offset (quant), LDS lane offset (32 l)
V_ACC = 16                                          # 4 MT
V_D = 32                                            # 4 MT
V_SB = 48                                           # MT x-scales of the current block (LDS)
V_A = 56                                            # 8 KS
PB = 4                                              # quant pairs per batch (16 VGPRs each)


def regs(ks, mt):
    """(x staging / B base, quant pairs per batch, VGPRs): every pair in one batch when the registers allow (then the
    x loads go out before the w loads and the quant waits for x alone)"""
    va_end = V_A + 8 * ks
    vx = -(-va_end // 8) * 8
    nmine = -(-mt * ks // 4)
    pb = nmine if vx + 16 * nmine <= 256 else PB
    return vx, pb, vx + max(16 * pb, 2 * 32)


def source(ks, mt, ns, g=1):
    assert 1 <= mt <= 4 and 1 <= ks <= 16 and 1 <= ns <= 12 and g in (1, 2, 4) and (g == 1 or mt == 4)
    vx, pb, nv = regs(ks, mt)
    nv = max(nv, V_A + 4 * mt * ns)                                  # the reduce's partials land from V_A on
    assert nv <= 256, nv
    lds_b = mt * ks * 2048
    lds = lds_b + mt * ks * 64
    assert lds <= 160 * 1024
    name = f"dska_k{ks}_m{mt}_s{ns}" + (f"_g{g}" if g > 1 else "") + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A("  s_load_dwordx4 s[20:23], s[0:1], 64")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_LB}, 5, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    if g > 1:   # token group: b = 2^lg b' + grp, rows 64 grp ..; M -= 64 grp (none left: done)
        A(f"  s_and_b32 s{S_GRP}, s2, {g - 1}")
        A(f"  s_lshr_b32 s2, s2, {g.bit_length() - 1}")
        A(f"  s_lshl_b32 s{S_T}, s{S_GRP}, 6")
        A(f"  s_sub_u32 s{S_M}, s{S_M}, s{S_T}")
        A(f"  s_cmp_lt_i32 s{S_M}, 1")
        A("  s_cbranch_scc1 .Lnone")
        for ptr, rs in ((S_X, S_XRS), (S_OUT, S_ORS)):
            A(f"  s_mul_i32 s{S_T + 1}, s{S_T}, s{rs}")
            A(f"  s_add_u32 s{ptr}, s{ptr}, s{S_T + 1}")
            A(f"  s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0")
        A(f"  s_lshr_b32 s{S_GNC}, s{S_N}, 4")
        A(f"  s_mul_i32 s{S_GNC}, s{S_GNC}, s{S_GRP}")                 # this group's first partial column: grp NC
    # b -> (slice, tile): b = slice NCT + tile (S <= 16: subtract)
    A(f"  s_mov_b32 s{S_CT}, s2")
    A(f"  s_mov_b32 s{S_SL}, 0")
    A(".Ldiv:")
    A(f"  s_cmp_lt_u32 s{S_CT}, s{S_NCT}")
    A("  s_cbranch_scc1 .Ldiv_done")
    A(f"  s_sub_u32 s{S_CT}, s{S_CT}, s{S_NCT}")
    A(f"  s_add_u32 s{S_SL}, s{S_SL}, 1")
    A("  s_branch .Ldiv")
    A(".Ldiv_done:")
    A(f"  s_lshl_b32 s{S_N0}, s{S_CT}, 6")
    A(f"  s_lshl_b32 s{S_T}, s{S_WAVE}, 4")
    A(f"  s_add_u32 s{S_N0}, s{S_N0}, s{S_T}")                       # n0 = 64 tile + 16 wave
    A(f"  s_mul_i32 s{S_KB0}, s{S_SL}, {ks}")
    # 1. w lane offset: row n0 + r, bytes 128 kb0 + 16 q (the loads go out after the first x batch's)
    A(f"  v_add_u32 v{V_T}, s{S_N0}, v{V_R}")
    A(f"  v_mul_lo_u32 v{V_WOFF}, v{V_T}, s{S_WP}")
    A(f"  s_lshl_b32 s{S_T}, s{S_KB0}, 7")
    A(f"  v_add_u32 v{V_WOFF}, s{S_T}, v{V_WOFF}")
    A(f"  v_lshl_add_u32 v{V_WOFF}, v{V_Q}, 4, v{V_WOFF}")

    def wloads():
        for j in range(ks):
            a = V_A + 8 * j
            A(f"  global_load_dwordx4 v[{a}:{a + 3}], v{V_WOFF}, s[{S_W}:{S_W + 1}] offset:{128 * j}")
            A(f"  global_load_dwordx4 v[{a + 4}:{a + 7}], v{V_WOFF}, s[{S_W}:{S_W + 1}] offset:{128 * j + 64}")
    # w scales: ws[(n0 / 128) KB + kb0 + j]
    A(f"  s_lshr_b32 s{S_T}, s{S_N0}, 7")
    A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_KB}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_KB0}")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
    for j in range(ks):
        A(f"  s_load_dword s{S_WSV + j}, s[{S_WS}:{S_WS + 1}], s{S_T}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, 4")
    # 2. quant: this wave's pairs p = wave + 4 i of the MT KS (tile, block) pairs, PB per batch
    pairs = mt * ks
    nmine = -(-pairs // 4)                                           # this wave's pairs: p = 4 i + wave
    A(f"  s_sub_u32 s{S_T + 1}, s{S_M}, 1")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_KB0}, 8")                       # kb0 x 256 B
    A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")
    nops(2)
    for b0 in range(0, nmine, pb):
        bat = list(range(b0, min(b0 + pb, nmine)))
        for i_, i in enumerate(bat):
            # pair p = 4 i + wave: t = p / KS, kb = p % KS (runtime: wave in SGPR); skip p >= pairs
            st = vx + 16 * i_
            A(f"  s_add_u32 s{S_T + 3}, s{S_WAVE}, {4 * i}")
            A(f"  s_cmp_ge_u32 s{S_T + 3}, {pairs}")
            A(f"  s_cbranch_scc1 .Lq_skip_ld{i}")
            # t = p / ks, kb = p % ks (small constants: scalar loop-free via multiply-high)
            A(f"  s_mul_i32 s{S_T + 4}, s{S_T + 3}, {(65536 + ks - 1) // ks}")
            A(f"  s_lshr_b32 s{S_T + 4}, s{S_T + 4}, 16")                # t
            A(f"  s_mul_i32 s{S_T + 5}, s{S_T + 4}, {ks}")
            A(f"  s_sub_u32 s{S_T + 5}, s{S_T + 3}, s{S_T + 5}")          # kb
            A(f"  s_lshl_b32 s{S_T + 6}, s{S_T + 4}, 4")
            A(f"  v_add_u32 v{V_T}, s{S_T + 6}, v{V_R}")
            A(f"  v_min_u32 v{V_T}, s{S_T + 1}, v{V_T}")                 # token
            A(f"  v_mul_lo_u32 v{V_XOFF}, v{V_T}, s{S_XRS}")
            A(f"  s_lshl_b32 s{S_T + 6}, s{S_T + 5}, 8")
            A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_T + 2}")
            A(f"  v_add_u32 v{V_XOFF}, s{S_T + 6}, v{V_XOFF}")
            A(f"  v_lshl_add_u32 v{V_XOFF}, v{V_Q}, 5, v{V_XOFF}")
            for c4, off in enumerate((0, 16, 128, 144)):
                A(f"  global_load_dwordx4 v[{st + 4 * c4}:{st + 4 * c4 + 3}], v{V_XOFF}, s[{S_X}:{S_X + 1}] offset:{off}")
            A(f".Lq_skip_ld{i}:")
        if b0 == 0:
            wloads()
            A(f"  s_waitcnt vmcnt({2 * ks})")                         # this batch's x (issued before the w loads)
        else:
            A("  s_waitcnt vmcnt(0)")
        for i_, i in enumerate(bat):
            st = vx + 16 * i_
            A(f"  s_add_u32 s{S_T + 3}, s{S_WAVE}, {4 * i}")
            A(f"  s_cmp_ge_u32 s{S_T + 3}, {pairs}")
            A(f"  s_cbranch_scc1 .Lq_skip{i}")
            if "quant" not in KNOCK:
                tl_, th_, ax, ay, iv = V_T, V_T + 1, V_T + 2, V_T + 3, V_T + 4
                A(f"  v_and_b32 v{ax}, 0x7fff7fff, v{st}")
                for d in range(1, 16):
                    A(f"  v_and_b32 v{tl_}, 0x7fff7fff, v{st + d}")
                    A(f"  v_pk_max_u16 v{ax}, v{ax}, v{tl_}")
                A(f"  v_lshlrev_b32 v{tl_}, 16, v{ax}")
                A(f"  v_and_b32 v{th_}, 0xffff0000, v{ax}")
                A(f"  v_max_f32 v{ax}, v{tl_}, v{th_}")
                for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
                    A(f"  v_mov_b32 v{ay}, v{ax}")
                    nops(2)
                    A(f"  {sw} v{ax}, v{ay}")
                    nops(4)
                    A(f"  v_max_f32 v{ax}, v{ax}, v{ay}")
                A(f"  v_max_f32 v{ax}, {AMAX_MIN}, v{ax}")
                A(f"  v_mul_f32 v{V_T + 5}, {INV448}, v{ax}")            # the dequant scale
                A(f"  v_rcp_f32 v{ay}, v{V_T + 5}")
                nops(1)
                A(f"  v_fma_f32 v{tl_}, -v{V_T + 5}, v{ay}, 1.0")
                A(f"  v_fma_f32 v{iv}, v{tl_}, v{ay}, v{ay}")
                for e in range(8):
                    for h in range(2):
                        src = st + 2 * e + h
                        A(f"  v_lshlrev_b32 v{tl_}, 16, v{src}")
                        A(f"  v_and_b32 v{th_}, 0xffff0000, v{src}")
                        A(f"  v_mul_f32 v{tl_}, v{tl_}, v{iv}")
                        A(f"  v_mul_f32 v{th_}, v{th_}, v{iv}")
                        A(f"  v_cvt_pk_fp8_f32 v{st + e}, v{tl_}, v{th_}" + (" op_sel:[0,0,1]" if h else ""))
            else:
                A(f"  v_mov_b32 v{V_T + 5}, 1.0")
            # LDS: B [p][lane][32 B] (p = t KS + kb), scale [p][16 r]
            A(f"  s_lshl_b32 s{S_T + 6}, s{S_T + 3}, 11")
            A(f"  v_add_u32 v{V_T + 6}, s{S_T + 6}, v{V_LB}")
            A(f"  ds_write_b128 v{V_T + 6}, v[{st}:{st + 3}]")
            A(f"  ds_write_b128 v{V_T + 6}, v[{st + 4}:{st + 7}] offset:16")
            A(f"  v_cmp_eq_u32 vcc, 0, v{V_Q}")
            A(f"  s_and_saveexec_b64 s[{S_T + 6}:{S_T + 7}], vcc")
            A(f"  s_lshl_b32 s{S_T + 4}, s{S_T + 3}, 6")
            A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {lds_b}")
            A(f"  v_lshlrev_b32 v{V_T + 7}, 2, v{V_R}")
            A(f"  v_add_u32 v{V_T + 7}, s{S_T + 4}, v{V_T + 7}")
            A(f"  ds_write_b32 v{V_T + 7}, v{V_T + 5}")
            A(f"  s_mov_b64 exec, s[{S_T + 6}:{S_T + 7}]")
            A(f".Lq_skip{i}:")
    nops(8)
    A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0")
    for i in range(4 * mt):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    A("  s_waitcnt vmcnt(0) lgkmcnt(0)")
    A("  s_barrier")
    # 3. per K block: B + x scales from LDS, MFMAs, scale into acc
    for j in range(ks):
        bb = vx + 32 * (j % 2)
        for t in range(mt):                                          # (LDS offsets are 16-bit: addresses in VGPRs)
            p = t * ks + j
            A(f"  v_add_u32 v{V_T + 2 + t}, {2048 * p}, v{V_LB}")
            A(f"  ds_read_b128 v[{bb + 8 * t}:{bb + 8 * t + 3}], v{V_T + 2 + t}")
            A(f"  ds_read_b128 v[{bb + 8 * t + 4}:{bb + 8 * t + 7}], v{V_T + 2 + t} offset:16")
        A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_R}")
        for t in range(mt):
            p = t * ks + j
            A(f"  v_add_u32 v{V_T + 6}, {lds_b + 64 * p}, v{V_T}")
            A(f"  ds_read_b32 v{V_SB + t}, v{V_T + 6}")
        A("  s_waitcnt lgkmcnt(0)")
        a = V_A + 8 * j
        for t in range(mt if "mfma" not in KNOCK else 0):
            d = V_D + 4 * t
            A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{d}:{d + 3}], v[{a}:{a + 7}], v[{bb + 8 * t}:{bb + 8 * t + 7}], 0")
        nops(12)
        for t in range(mt):
            A(f"  v_mul_f32 v{V_T + 1}, s{S_WSV + j}, v{V_SB + t}")
            for i in range(4):
                A(f"  v_fmac_f32 v{V_ACC + 4 * t + i}, v{V_D + 4 * t + i}, v{V_T + 1}")
    # 4. out
    def store_out():
        for t in range(mt):
            acc = V_ACC + 4 * t
            A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_R}")
            A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T}")
            A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
            A(f"  v_mul_lo_u32 v{V_T}, v{V_T}, s{S_ORS}")
            A(f"  s_lshl_b32 s{S_T + 2}, s{S_N0}, 1")
            A(f"  v_add_u32 v{V_T}, s{S_T + 2}, v{V_T}")
            A(f"  v_lshl_add_u32 v{V_T}, v{V_Q}, 3, v{V_T}")
            A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{acc}, v{acc + 1}")
            A(f"  v_cvt_pk_bf16_f32 v{V_T + 3}, v{acc + 2}, v{acc + 3}")
            A(f"  global_store_dwordx2 v{V_T}, v[{V_T + 2}:{V_T + 3}], s[{S_OUT}:{S_OUT + 1}]")
            A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")

    A(f"  s_cmp_gt_u32 s{S_NS}, 1")
    A("  s_cbranch_scc1 .Lsplit")
    store_out()
    A("  s_endpgm")
    A(".Lsplit:")
    # partial: part[((slice NC + c) MT + t) 64 + lane] x 16 B, c = n0 / 16, NC = N / 16
    A(f"  s_lshr_b32 s{S_T + 2}, s{S_N}, 4")                         # NC
    if g > 1:
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {g}")                 # columns of every group: G NC
    A(f"  s_mul_i32 s{S_T + 3}, s{S_SL}, s{S_T + 2}")
    A(f"  s_lshr_b32 s{S_T + 4}, s{S_N0}, 4")                        # c
    if g > 1:
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, s{S_GNC}")             # + grp NC
    A(f"  s_add_u32 s{S_T + 3}, s{S_T + 3}, s{S_T + 4}")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_T + 3}, {mt * 1024}")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_T + 3}, v{V_T}")
    for t in range(mt):
        A(f"  global_store_dwordx4 v{V_T}, v[{V_ACC + 4 * t}:{V_ACC + 4 * t + 3}], s[{S_PART}:{S_PART + 1}] "
          f"offset:{1024 * t} sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    # ticket on cnt[c] (wraps at S - 1)
    A(f"  s_sub_u32 s{S_T + 5}, s{S_NS}, 1")
    A(f"  v_mov_b32 v{V_T + 1}, s{S_T + 5}")
    A(f"  s_lshl_b32 s{S_T + 6}, s{S_T + 4}, 2")
    A(f"  v_mov_b32 v{V_T + 2}, s{S_T + 6}")
    A(f"  s_mov_b64 s[{S_T}:{S_T + 1}], exec")
    A("  s_mov_b64 exec, 1")
    A(f"  global_atomic_inc v{V_T + 3}, v{V_T + 2}, v{V_T + 1}, s[{S_CNT}:{S_CNT + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b64 exec, s[{S_T}:{S_T + 1}]")
    A(f"  v_readfirstlane_b32 s{S_T + 7}, v{V_T + 3}")
    A(f"  s_cmp_eq_u32 s{S_T + 7}, s{S_T + 5}")
    A("  s_cbranch_scc0 .Lend")
    if "red" in KNOCK:
        A("  s_branch .Lend")
    # last arriver: sum the S partials in slice order
    for i in range(4 * mt):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 4}, {mt * 1024}")              # c MT 1024
    A(f"  s_mul_i32 s{S_T + 7}, s{S_T + 2}, {mt * 1024}")              # slice stride NC MT 1024
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_T + 6}, v{V_T}")
    for sl in range(ns):                                             # every slice's partial in flight at once
        for t in range(mt):
            r = V_A + 4 * (sl * mt + t)
            A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{V_T}, s[{S_PART}:{S_PART + 1}] offset:{1024 * t} sc0 sc1")
        if sl + 1 < ns:
            A(f"  v_add_u32 v{V_T}, s{S_T + 7}, v{V_T}")
    for sl in range(ns):
        A(f"  s_waitcnt vmcnt({(ns - 1 - sl) * mt})")
        for t in range(mt):
            r = V_A + 4 * (sl * mt + t)
            for i in range(4):
                A(f"  v_add_f32 v{V_ACC + 4 * t + i}, v{V_ACC + 4 * t + i}, v{r + i}")
    store_out()
    A(".Lend:")
    A("  s_endpgm")
    A(".Lnone:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=lds, vgprs=nv, agprs=0, sgprs=S_WSV + ks + 2, block=256)


_k = {}
_buf = {}


def kernel(ks, mt, ns, g=1):
    if (ks, mt, ns, g) not in _k:
        name, src = source(ks, mt, ns, g)
        _k[(ks, mt, ns, g)] = Kernel(name, src, KA)
    return _k[(ks, mt, ns, g)]


# K blocks per slice (KB 48 -> 8 up to 32 rows, 4 above; KB 16 -> 4)
KS = {48: (int(os.environ.get("DSKA_KS48", "8")), int(os.environ.get("DSKA_KS48_64", "4"))),
      16: (int(os.environ.get("DSKA_KS16", "4")), int(os.environ.get("DSKA_KS16_64", "4")))}


def plan(M, N, K):
    """(K blocks per slice, slices, token tiles, token groups of 64 rows)"""
    kb = K // 128
    ks = KS[kb][M > 32] if kb in KS else min(kb, 8)
    while kb % ks:
        ks -= 1
    g = 1 if M <= 64 else 2 if M <= 128 else 4
    return ks, kb // ks, min(4, -(-M // 16)), g


PART_F, CNT_N = 20 << 20, 8192                      # partials (fp32) and tickets: q_b over 64 heads (N 16384) at G 4


def supported(M, N, K):
    if not (0 < M <= 256 and N % 64 == 0 and K % 128 == 0):
        return False
    ks, s, mt, g = plan(M, N, K)
    return ks <= 16 and s <= 12 and s * g * (N // 16) * mt * 256 <= PART_F and g * N // 16 <= CNT_N


def supported_q(M, N, K):
    return supported(M, N, K)


def gemm_q(x, w, ws, out=None):
    """bf16 x [M, K] (row-major, K contiguous), w fp8 [N, K] (any row pitch), ws fp32 [ceil(N / 128), K / 128]
    (contiguous) -> bf16 [M, N]"""
    import torch

    M, K = x.shape
    N = w.shape[0]
    assert supported(M, N, K) and x.dtype == torch.bfloat16 and x.stride(1) == 1 and w.stride(1) == 1
    assert ws.is_contiguous() and ws.dtype == torch.float32 and ws.shape[1] == K // 128
    ks, s, mt, g = plan(M, N, K)
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    part, cnt = _bufs(x.device)
    assert s * g * (N // 16) * mt * 256 <= part.numel() and g * N // 16 <= cnt.numel()
    nct = N // 64
    kernel(ks, mt, s, g)(nct * s * g, 256, x=x, w=w, ws=ws, out=out, part=part, cnt=cnt, m=M, n=N, kb=K // 128,
                   wpitch=w.stride(0), x_rs=x.stride(0) * 2, o_rs=out.stride(0) * 2, ns=s, nct=nct)
    return out


def _bufs(dev):
    import torch

    if dev not in _buf:
        _buf[dev] = (torch.empty(PART_F, dtype=torch.float32, device=dev),
                     torch.zeros(CNT_N, dtype=torch.int32, device=dev))
    return _buf[dev]


def prepare(N, K, dev):
    """outside graph capture: the kernels for every M <= 64 of this shape and the device's buffers"""
    for M in (16, 32, 48, 64, 128, 256):
        if supported(M, N, K):
            ks, ns, mt, g = plan(M, N, K)
            kernel(ks, mt, ns, g)
    _bufs(dev)


def ready(M, N, K, dev):
    ks, s, mt, g = plan(M, N, K)
    return (ks, mt, s, g) in _k and dev in _buf


def gemm(x, w, xs, ws, out=None):
    raise NotImplementedError("dska: the fused-quant path only (gemm_q)")
