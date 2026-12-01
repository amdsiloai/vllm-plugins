"""The MLA absorption matmuls over all 64 heads at 1-512 rows (DCP's QREP / UVFIRST steps), gfx950 asm, in place of
hipBLASLt's bf16 `torch.bmm` (W_UK 6.8, W_UV 11 µs a call at 64 rows, profiled):

  uk: ql[h, m, l] = sum_p q[m, h, p] W_UK[l, h, p]        p < 192, l < 512 (vLLM's bf16 W_UK_T, as dbmm.uk)
  uv: o[m, h, v]  = sum_l x[m, h, l] W[h 448 + 192 + v, l] v < 256 (kv_b_proj's FP8 rows over all heads + their 128 x 128
      fp32 block scales: converted to bf16 in registers (exact), the block scale on each 128-K partial in fp32, as
      dbmm.uv: at least as exact as vLLM's bf16-rounded W_UV)

dbmm (the per-head GEMVs for the 8 local heads) launches a wave per 16 weight rows and token group, the weights re-read
per group. Here a wave keeps its weight rows in registers and loops over the tokens (fully unrolled to 256 rows, an
exit per iteration), the next token tile's loads in flight during the MFMAs of this one (in-order `vmcnt`). MFMA
operand layout as dbmm: `v_mfma_f32_16x16x32_bf16`, A = 16 weight rows x 32 K, B = 32 K x 16 tokens, lane group q (=
l / 16) takes a contiguous K run (uk: p in [48 q, + 48); uv: l in [128 kb + 32 q, + 32) per 128-block) and MFMA j uses
its elements 8 j .. 8 j + 7. Tokens >= M read row M - 1 and aren't stored.
  uk: wave = R row tiles (16 l each) x 192 p in registers (24 R VGPRs); TT token tiles an iteration (6 dwordx4 each);
      CTA = 4 waves = 64 R rows of l; 8 / R CTAs a head.
  uv: wave = one row tile (16 v) x 512 l: the fp8 rows (32 VGPRs, staged in the second token buffer) converted once to
      bf16 (64 VGPRs); one token tile an iteration (16 dwordx4); CTA = 4 waves = 64 v; 4 CTAs a head.
"""

import os

from ...asm.kmod import KArgs, Kernel, kernel_source

KNOCK = frozenset(x for x in os.environ.get("DBMH_KNOCK", "").split(",") if x)   # timing only: mfma, store, lds

KA = KArgs(("x", "ptr"), ("w", "ptr"), ("ws", "ptr"), ("out", "ptr"),
           ("m", "u32"), ("x_rs", "u32"), ("x_hs", "u32"), ("w_rs", "u32"), ("w_hs", "u32"), ("o_rs", "u32"),
           ("o_hs", "u32"), ("ws_rs", "u32"))
assert KA.off["m"] == 32

S_X, S_W, S_WS, S_OUT = 4, 6, 8, 10
S_M, S_XRS, S_XHS, S_WRS, S_WHS, S_ORS, S_OHS, S_WSRS = 12, 13, 14, 15, 16, 17, 18, 19
S_WAVE, S_H, S_C, S_M1 = 20, 21, 22, 23
S_X0, S_W0, S_O0 = 24, 26, 28                               # head bases (pairs)
S_TMP = 30                                                  # 30..35
S_SC = 36                                                   # uv: the row tile's 4 block scales
V_TID, V_L, V_L16, V_Q, V_T0, V_T1, V_T2, V_T3 = 0, 1, 2, 3, 4, 5, 6, 7
V_WOFF, V_XQ, V_ONE, V_XQ2 = 8, 9, 10, 11
V_ACC = 12
MAXM = 512                                                  # (uk / uv: token groups of UKG / 64)


def _nops(A, n):
    for _ in range(n // 8):
        A("  s_nop 7")
    if n % 8:
        A(f"  s_nop {n % 8 - 1}")


QP = 400                                                    # uk: LDS row pitch of q's 384 B (2 rows a DMA instruction:
#                                                             lanes 0-23 and 25-48; 400 = 144 mod 256: lanes 0-15 of 16
#                                                             tokens hit distinct banks)


# ukq: + vLLM's fused_q MQA part folded in: positions (int64), the q_pe RoPE cos / sin cache (bf16 [pos][32 cos |
# 32 sin]), q_scale (f32 tensor); out = the fp8 attention query [M][N][576] (o_rs / o_hs its strides)
KAQ = KArgs(*KA.args, ("pos", "ptr"), ("cs", "ptr"), ("qsp", "ptr"), ("cs_rs", "u32"))
assert KAQ.off["pos"] == 64 and KAQ.size == 96


UKG = int(os.environ.get("DBMH_UKG", "256"))                # uk: tokens a CTA (token groups; 64 no faster)
STAGE = os.environ.get("DBMH_STAGE", "0") == "1"            # uk: the output through LDS, whole lines (no faster)


def source_uk(N=64, q8=False):
    """CTA = (head h, 128 l rows c, token group g of UKG): the group's q rows of head h (192 nope values, 384 B) DMA'd
    into LDS once (2 rows an instruction), wave = 2 row tiles (32 l) x 192 p in registers, 2 token tiles an iteration
    (4 independent MFMA chains), the next iteration's LDS reads in flight. CTA b: g = b / 4 N, the rest as before (a
    head's chunks and groups on one XCD: the weights re-read from L2)"""
    assert N & (N - 1) == 0 and N >= 8
    R, TT = 2, 2
    vw = V_ACC + 4 * R * TT
    xb = [vw + 24 * R, vw + 24 * R + 24 * TT]
    nv = xb[1] + 24 * TT
    assert nv <= 256, nv
    S_COL, S_G, S_R0, S_R1, S_R2 = 32, 36, 42, 44, 45        # S_COL, S_COL + 1: the two row tiles' first l
    S_POS, S_CS, S_QSP, S_CSRS, S_INV = 48, 50, 52, 54, 56   # (q8)
    S_SB = 58                                                 # 58:59 the staged stores' base (and a temp)
    name = (f"dbmh_uk{'q' if q8 else ''}_n{N}" + ("_s" if STAGE else "") + (f"_g{UKG}" if UKG != 256 else "")
            + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
    S_GB = 47                                                 # the CTA's token group
    MAXM = UKG
    c = []
    A = c.append
    A("  s_load_dwordx8 s[4:11], s[0:1], 0")
    A("  s_load_dwordx8 s[12:19], s[0:1], 32")
    if q8:
        A(f"  s_load_dwordx8 s[{S_POS}:{S_POS + 7}], s[0:1], 64")
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")      # saturating fp8 converts
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L16}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    # CTA b -> g = b / 4 N; b' = b % 4 N -> XCD b' % 8 = h % 8 (as uv); b' / 8 = h / 8 x 4 + c
    A(f"  s_lshr_b32 s{S_GB}, s2, {(4 * N).bit_length() - 1}")
    A(f"  s_and_b32 s{S_TMP + 2}, s2, {4 * N - 1}")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP + 2}, 3")
    A(f"  s_and_b32 s{S_C}, s{S_TMP}, 3")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, 2")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 3")
    A(f"  s_and_b32 s{S_H}, s{S_TMP + 2}, 7")
    A(f"  s_or_b32 s{S_H}, s{S_H}, s{S_TMP}")
    A("  s_waitcnt lgkmcnt(0)")
    if q8:                                                    # 1 / q_scale: rcp + a Newton step (exact for 2^k)
        A(f"  s_load_dword s{S_INV}, s[{S_QSP}:{S_QSP + 1}], 0")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_mov_b32 v{V_T0}, s{S_INV}")
        A(f"  v_rcp_f32 v{V_T1}, v{V_T0}")
        A("  s_nop 0")
        A(f"  v_fma_f32 v{V_T2}, -v{V_T0}, v{V_T1}, 1.0")
        A(f"  v_fma_f32 v{V_T1}, v{V_T2}, v{V_T1}, v{V_T1}")
        A("  s_nop 0")
        A(f"  v_readfirstlane_b32 s{S_INV}, v{V_T1}")
    for base, ptr, hs in ((S_X0, S_X, S_XHS), (S_W0, S_W, S_WHS), (S_O0, S_OUT, S_OHS)):
        A(f"  s_mul_i32 s{S_TMP}, s{S_H}, s{hs}")
        A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_H}, s{hs}")
        A(f"  s_add_u32 s{base}, s{ptr}, s{S_TMP}")
        A(f"  s_addc_u32 s{base + 1}, s{ptr + 1}, s{S_TMP + 1}")
    # the token group: rows g UKG .. (M becomes the group's row count; q / out / positions bases move to its first row)
    A(f"  s_mul_i32 s{S_TMP + 2}, s{S_GB}, {UKG}")
    A(f"  s_sub_u32 s{S_M}, s{S_M}, s{S_TMP + 2}")
    A(f"  s_min_u32 s{S_M}, s{S_M}, {UKG}")
    for base, rs in ((S_X0, S_XRS), (S_O0, S_ORS)):
        A(f"  s_mul_i32 s{S_TMP}, s{S_TMP + 2}, s{rs}")
        A(f"  s_add_u32 s{base}, s{base}, s{S_TMP}")
        A(f"  s_addc_u32 s{base + 1}, s{base + 1}, 0")
    if q8:
        A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP + 2}, 3")
        A(f"  s_add_u32 s{S_POS}, s{S_POS}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_POS + 1}, s{S_POS + 1}, 0")
    A(f"  s_sub_u32 s{S_M1}, s{S_M}, 1")
    # q8: the RoPE part (prefetched): CTA c, thread t < UKG: the group's token UKG / 4 c + t / 4, pairs 8 (t % 4) ..
    VXP, VCS, VO8, VPOS, VTK = nv, nv + 8, nv + 16, nv + 20, nv + 21
    # the output tile staging: lane bases of the LDS writes / reads, the store offsets
    VLB, VLR, VST = nv + 22, nv + 23, nv + 24
    nv2 = nv + 26
    e = 1 if q8 else 2                                         # output bytes an element
    RB = 128 * e                                               # a token's 128 l of this CTA
    STG = MAXM * QP                                            # 2 x 32 tokens x RB staging after q's rows
    CPT = RB // 16                                             # 16 B chunks a token

    def q8_exec(lab):
        # threads t < UKG whose token UKG / 4 c + t / 4 < M (the group's); else to lab
        A(f"  v_lshrrev_b32 v{VTK}, 2, v{V_TID}")
        A(f"  v_cmp_gt_u32 s[{S_SB}:{S_SB + 1}], {UKG // 4}, v{VTK}")
        A(f"  s_lshl_b32 s46, s{S_C}, {(UKG // 4).bit_length() - 1}")   # (s46: S_TMP + 2 / 3 alias S_COL)
        A(f"  v_add_u32 v{VTK}, s46, v{VTK}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{VTK}")
        A(f"  s_and_b64 vcc, vcc, s[{S_SB}:{S_SB + 1}]")
        A(f"  s_and_saveexec_b64 s[{S_TMP + 4}:{S_TMP + 5}], vcc")
        A(f"  s_cbranch_execz {lab}")

    if q8:
        q8_exec(".Lpf1")
        A(f"  v_lshlrev_b32 v{V_T0}, 3, v{VTK}")
        A(f"  global_load_dword v{VPOS}, v{V_T0}, s[{S_POS}:{S_POS + 1}]")
        A(f"  v_mul_lo_u32 v{V_T1}, v{VTK}, s{S_XRS}")
        A(f"  v_and_b32 v{V_T2}, 3, v{V_TID}")
        A(f"  v_lshl_add_u32 v{V_T1}, v{V_T2}, 5, v{V_T1}")                # + 32 g
        for j in range(2):
            A(f"  global_load_dwordx4 v[{VXP + 4 * j}:{VXP + 4 * j + 3}], v{V_T1}, s[{S_X0}:{S_X0 + 1}] offset:{384 + 16 * j}")
        A(".Lpf1:")
        A("  s_mov_b64 exec, -1")
    # row tiles 2 (4 c + wave) + r: l rows 16 (..) ..; w lane offset (16 t0 + l16) w_rs + 96 q
    A(f"  s_lshl_b32 s{S_TMP}, s{S_C}, 2")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_WAVE}")
    A(f"  s_lshl_b32 s{S_COL}, s{S_TMP}, 5")
    A(f"  s_add_u32 s{S_COL + 1}, s{S_COL}, 16")
    A(f"  v_add_u32 v{V_T0}, s{S_COL}, v{V_L16}")
    A(f"  v_mul_lo_u32 v{V_WOFF}, v{V_T0}, s{S_WRS}")
    A(f"  v_mul_u32_u24 v{V_T1}, 96, v{V_Q}")
    A(f"  v_add_u32 v{V_WOFF}, v{V_WOFF}, v{V_T1}")
    A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_WRS}, 4")              # 16 rows of w
    for r in range(R):
        for j in range(6):
            A(f"  global_load_dwordx4 v[{vw + 24 * r + 4 * j}:{vw + 24 * r + 4 * j + 3}], v{V_WOFF}, "
              f"s[{S_W0}:{S_W0 + 1}] offset:{16 * j}")
        if r + 1 < R:
            A(f"  v_add_u32 v{V_WOFF}, s{S_TMP + 1}, v{V_WOFF}")
    # q rows: DMA instruction n = wave + 4 i moves rows 2 n (lanes 0-23) and 2 n + 1 (lanes 25-48) to LDS 2 n QP +
    # 16 lane; lane's chunk = lane - 25 [lane >= 25]; token = min(row, M - 1); n < M / 2 (rounded up)
    A(f"  v_cmp_le_u32 vcc, 25, v{V_L}")
    A(f"  v_cndmask_b32 v{V_T0}, 0, 1, vcc")                  # second row of the pair
    A(f"  v_subrev_u32 v{V_T1}, 25, v{V_L}")
    A(f"  v_cndmask_b32 v{V_T1}, v{V_L}, v{V_T1}, vcc")       # chunk 0..23
    A(f"  v_lshlrev_b32 v{V_T1}, 4, v{V_T1}")
    A(f"  v_cmp_ne_u32 vcc, 24, v{V_L}")
    A(f"  v_cmp_gt_u32 s[{S_R0}:{S_R0 + 1}], 49, v{V_L}")
    A(f"  s_and_b64 s[{S_R0}:{S_R0 + 1}], s[{S_R0}:{S_R0 + 1}], vcc")   # the DMA lanes
    A(f"  s_lshl_b32 s{S_R1}, s{S_WAVE}, 1")                         # the wave's first row (2 n)
    A(f"  s_mul_i32 s{S_R2}, s{S_R1}, {QP}")                        # its LDS row
    A(f"  v_add_u32 v{V_T0}, s{S_R1}, v{V_T0}")
    A(f"  s_mov_b64 exec, s[{S_R0}:{S_R0 + 1}]")
    for i in range(MAXM // 8):
        if i:
            A(f"  s_add_u32 s{S_TMP}, s{S_R1}, {8 * i}")
            A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_M}")
            A("  s_cbranch_scc0 .Ldma_done")
        A(f"  v_add_u32 v{V_T2}, {8 * i}, v{V_T0}")
        A(f"  v_min_u32 v{V_T2}, s{S_M1}, v{V_T2}")
        A(f"  v_mul_lo_u32 v{V_T2}, v{V_T2}, s{S_XRS}")
        A(f"  v_add_u32 v{xb[0] + i}, v{V_T2}, v{V_T1}")      # (a register per instruction: no reuse while it issues)
        A(f"  s_add_u32 m0, s{S_R2}, {8 * QP * i}")
        A("  s_nop 0")
        if "lds" not in KNOCK:
            A(f"  global_load_lds_dwordx4 v{xb[0] + i}, s[{S_X0}:{S_X0 + 1}]")
    A(".Ldma_done:")
    A("  s_mov_b64 exec, -1")
    A(f"  v_mul_u32_u24 v{V_XQ}, {QP}, v{V_L16}")
    A(f"  v_mul_u32_u24 v{V_T1}, 96, v{V_Q}")
    A(f"  v_add_u32 v{V_XQ}, v{V_XQ}, v{V_T1}")               # LDS lane base: token l16, + 96 q
    A(f"  v_add_u32 v{V_XQ2}, {min(128, MAXM) * QP}, v{V_XQ}")  # (tokens >= 128: DS offsets are 16-bit)
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    if q8:
        q8_exec(".Lpf2")
        A(f"  v_mul_lo_u32 v{V_T0}, v{VPOS}, s{S_CSRS}")
        A(f"  v_and_b32 v{V_T2}, 3, v{V_TID}")
        A(f"  v_lshl_add_u32 v{V_T0}, v{V_T2}, 4, v{V_T0}")                # + 16 g: cos 8 g ..
        A(f"  global_load_dwordx4 v[{VCS}:{VCS + 3}], v{V_T0}, s[{S_CS}:{S_CS + 1}]")
        A(f"  global_load_dwordx4 v[{VCS + 4}:{VCS + 7}], v{V_T0}, s[{S_CS}:{S_CS + 1}] offset:64")
        A(".Lpf2:")
        A("  s_mov_b64 exec, -1")
    A(f"  s_mov_b32 s{S_G}, 0")
    # staging lanes: write (token l16, l 32 w + 4 q (+ 16 r)): STG + l16 RB + (32 w + 4 q) e; read / store: thread t,
    # token t / CPT, chunk t % CPT (16 B; bf16: a second one at + 128 tokens' worth of threads: chunk + 8)
    A(f"  v_mul_u32_u24 v{VLB}, {RB}, v{V_L16}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_WAVE}, 5")
    A(f"  v_lshl_add_u32 v{V_T0}, v{V_Q}, 2, s{S_TMP}")
    A(f"  v_mad_u32_u24 v{VLB}, v{V_T0}, {e}, v{VLB}")
    A(f"  v_add_u32 v{VLB}, {STG}, v{VLB}")
    A(f"  v_lshrrev_b32 v{V_T0}, 3, v{V_TID}")                                          # token (32 x 8 chunks)
    A(f"  v_and_b32 v{V_T1}, 7, v{V_TID}")                                              # chunk (bf16: + 8 too)
    A(f"  v_mul_u32_u24 v{VLR}, {RB}, v{V_T0}")
    A(f"  v_lshl_add_u32 v{VLR}, v{V_T1}, 4, v{VLR}")
    A(f"  v_add_u32 v{VLR}, {STG}, v{VLR}")
    A(f"  v_mul_lo_u32 v{VST}, v{V_T0}, s{S_ORS}")
    A(f"  v_lshl_add_u32 v{VST}, v{V_T1}, 4, v{VST}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_C}, {7 + e - 1}")                                    # the CTA's columns: 128 c e
    A(f"  v_add_u32 v{VST}, s{S_TMP}, v{VST}")
    A(f"  v_mov_b32 v{VST + 1}, v{V_T0}")                                               # the thread's token (rel.)

    def xreads(it):
        b = xb[it % 2]
        base, it0 = (V_XQ, 0) if it < 4 else (V_XQ2, 4)
        for tt in range(TT):
            for j in range(6):
                A(f"  ds_read_b128 v[{b + 24 * tt + 4 * j}:{b + 24 * tt + 4 * j + 3}], v{base} "
                  f"offset:{QP * (32 * (it - it0) + 16 * tt) + 16 * j}")

    nit = MAXM // 32

    def direct(tt, r, regs):
        # (no staging) the tile's 4 values of token 32 it + 16 tt + l16 straight to out
        A(f"  v_add_u32 v{V_T1}, {32 * it + 16 * tt}, v{V_L16}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T1}")
        A(f"  s_and_saveexec_b64 s[{S_TMP + 4}:{S_TMP + 5}], vcc")
        A(f"  v_mul_lo_u32 v{V_T1}, v{V_T1}, s{S_ORS}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_COL + r}, {e - 1}")
        A(f"  v_add_u32 v{V_T1}, s{S_TMP}, v{V_T1}")
        A(f"  v_lshl_add_u32 v{V_T1}, v{V_Q}, {2 + e - 1}, v{V_T1}")
        if "store" not in KNOCK:
            A(f"  global_store_dword{'x2' if e == 2 else ''} v{V_T1}, v[{regs[0]}:{regs[-1]}], s[{S_O0}:{S_O0 + 1}]"
              if e == 2 else f"  global_store_dword v{V_T1}, v{regs[0]}, s[{S_O0}:{S_O0 + 1}]")
        A("  s_mov_b64 exec, -1")
    xreads(0)
    for it in range(nit):
        b = xb[it % 2]
        if it + 1 < nit:
            A(f"  s_cmp_lt_u32 {32 * (it + 1)}, s{S_M}")
            A(f"  s_cbranch_scc0 .Llast{it}")
            xreads(it + 1)
            A("  s_waitcnt lgkmcnt(12)")
            A(f"  s_branch .Lmm{it}")
            A(f".Llast{it}:")
        A("  s_waitcnt lgkmcnt(0)")
        A(f".Lmm{it}:")
        for j in range(6):
            for r in range(R):
                for tt in range(TT):
                    acc = V_ACC + 4 * (r * TT + tt)
                    cin = "0" if j == 0 else f"v[{acc}:{acc + 3}]"
                    if "mfma" not in KNOCK:
                        A(f"  v_mfma_f32_16x16x32_bf16 v[{acc}:{acc + 3}], v[{vw + 24 * r + 4 * j}:{vw + 24 * r + 4 * j + 3}], "
                          f"v[{b + 24 * tt + 4 * j}:{b + 24 * tt + 4 * j + 3}], {cin}")
        _nops(A, 12)
        par = (it % 2) * 32 * RB
        for tt in range(TT):
            for r in range(R):
                acc = V_ACC + 4 * (r * TT + tt)
                A(f"  v_cvt_pk_bf16_f32 v{V_T2}, v{acc}, v{acc + 1}")       # (vLLM rounds ql_nope to bf16 first)
                A(f"  v_cvt_pk_bf16_f32 v{V_T3}, v{acc + 2}, v{acc + 3}")
                off = par + 16 * tt * RB + 16 * r * e
                if q8:                                        # fp8 (x / q_scale) at [token][h][l]
                    A(f"  v_lshlrev_b32 v{acc}, 16, v{V_T2}")
                    A(f"  v_and_b32 v{acc + 1}, 0xffff0000, v{V_T2}")
                    A(f"  v_lshlrev_b32 v{acc + 2}, 16, v{V_T3}")
                    A(f"  v_and_b32 v{acc + 3}, 0xffff0000, v{V_T3}")
                    for i in range(4):
                        A(f"  v_mul_f32 v{acc + i}, s{S_INV}, v{acc + i}")
                    A(f"  v_cvt_pk_fp8_f32 v{V_T2}, v{acc}, v{acc + 1}")
                    A(f"  v_cvt_pk_fp8_f32 v{V_T2}, v{acc + 2}, v{acc + 3} op_sel:[0,0,1]")
                    if STAGE:
                        A(f"  ds_write_b32 v{VLB}, v{V_T2} offset:{off}")
                    else:
                        direct(tt, r, [V_T2])
                elif STAGE:
                    A(f"  ds_write_b64 v{VLB}, v[{V_T2}:{V_T3}] offset:{off}")
                else:
                    direct(tt, r, [V_T2, V_T3])
        if not STAGE:
            if it + 1 < nit:
                A(f"  s_cmp_lt_u32 {32 * (it + 1)}, s{S_M}")
                A("  s_cbranch_scc0 .Lend")
            continue
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        # 32 tokens x the CTA's 128 l: whole lines, tokens < M
        A(f"  s_mul_i32 s{S_SB}, s{S_ORS}, {32 * it}")
        A(f"  s_add_u32 s{S_SB}, s{S_O0}, s{S_SB}")
        A(f"  s_addc_u32 s{S_SB + 1}, s{S_O0 + 1}, 0")
        A(f"  v_add_u32 v{V_T1}, {32 * it}, v{VST + 1}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T1}")
        A(f"  s_and_saveexec_b64 s[{S_TMP + 4}:{S_TMP + 5}], vcc")
        for half in range(1 if q8 else 2):                    # (bf16: a token's second 128 B)
            A(f"  ds_read_b128 v[{V_ACC + 4 * half}:{V_ACC + 4 * half + 3}], v{VLR} offset:{par + 128 * half}")
        A("  s_waitcnt lgkmcnt(0)")
        for half in range(1 if q8 else 2):
            if "store" not in KNOCK:
                A(f"  global_store_dwordx4 v{VST}, v[{V_ACC + 4 * half}:{V_ACC + 4 * half + 3}], s[{S_SB}:{S_SB + 1}] "
                  f"offset:{128 * half}")
        A("  s_mov_b64 exec, -1")
        if it + 1 < nit:
            A(f"  s_cmp_lt_u32 {32 * (it + 1)}, s{S_M}")
            A("  s_cbranch_scc0 .Lend")
    A(".Lend:")
    if q8:
        # the head's q_pe (q[t][h][192 ..], 64 bf16 = 32 interleaved pairs) RoPE'd and fp8'd into out[t][h][512 ..]:
        # the CTA of row chunk 0, thread = token (vLLM's _fused_q_kernel pid 0: r1 = x1 c - x2 s, r2 = x2 c + x1 s)
        q8_exec(".Lq8_done")
        A("  s_waitcnt vmcnt(0)")
        t = V_ACC                                              # (the accumulators are free now)
        for i in range(8):
            cw, hi = VCS + i // 2, i % 2
            sw = VCS + 4 + i // 2
            if hi:
                A(f"  v_and_b32 v{t + 2}, 0xffff0000, v{cw}")
                A(f"  v_and_b32 v{t + 3}, 0xffff0000, v{sw}")
            else:
                A(f"  v_lshlrev_b32 v{t + 2}, 16, v{cw}")
                A(f"  v_lshlrev_b32 v{t + 3}, 16, v{sw}")
            A(f"  v_lshlrev_b32 v{t}, 16, v{VXP + i}")
            A(f"  v_and_b32 v{t + 1}, 0xffff0000, v{VXP + i}")
            A(f"  v_mul_f32 v{t + 4}, v{t + 1}, v{t + 3}")
            A(f"  v_mul_f32 v{t + 5}, v{t}, v{t + 3}")
            A(f"  v_fma_f32 v{t + 4}, v{t}, v{t + 2}, -v{t + 4}")
            A(f"  v_fma_f32 v{t + 5}, v{t + 1}, v{t + 2}, v{t + 5}")
            A(f"  v_mul_f32 v{t + 4}, s{S_INV}, v{t + 4}")
            A(f"  v_mul_f32 v{t + 5}, s{S_INV}, v{t + 5}")
            A(f"  v_cvt_pk_fp8_f32 v{VO8 + i // 2}, v{t + 4}, v{t + 5}" + (" op_sel:[0,0,1]" if hi else ""))
        A("  s_nop 1")
        A(f"  v_mul_lo_u32 v{V_T1}, v{VTK}, s{S_ORS}")
        A(f"  v_and_b32 v{V_T2}, 3, v{V_TID}")
        A(f"  v_lshl_add_u32 v{V_T1}, v{V_T2}, 4, v{V_T1}")
        A(f"  global_store_dwordx4 v{V_T1}, v[{VO8}:{VO8 + 3}], s[{S_O0}:{S_O0 + 1}] offset:512")
        A(".Lq8_done:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KAQ if q8 else KA, lds=MAXM * QP + 2 * 32 * RB, vgprs=nv2, agprs=0,
                               sgprs=60,
                               block=256)


XP = 1040                                                   # uv: LDS row pitch of x (1 KB + 16: ds_read_b128 lanes 0-15 of
#                                                             16 tokens hit distinct banks)


def source_uv(N=64):
    """CTA = (token group g of 64, head h, 64 v rows c): the group's x rows of head h DMA'd into LDS once (16 rows a
    wave, one `global_load_lds_dwordx4` per row), the 4 waves read their B operands from there"""
    assert N & (N - 1) == 0 and N >= 8
    vd = V_ACC + 4                                           # 4 block partials (16)
    vwb = vd + 16
    xb = [vwb + 64, vwb + 128]
    nv = xb[1] + 64
    assert nv <= 256, nv
    S_COL, S_G, S_ROW, S_R0, S_R1 = 32, 33, 40, 42, 43
    name = f"dbmh_uv_n{N}" + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    c = []
    A = c.append
    A("  s_load_dwordx8 s[4:11], s[0:1], 0")
    A("  s_load_dwordx8 s[12:19], s[0:1], 32")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L16}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    # CTA b -> XCD b % 8 = h % 8: a head's 4 v chunks and token groups share one L2 (x rows, weights); b / 8 = (g N / 8
    # + h / 8) 4 + c
    A(f"  s_lshr_b32 s{S_TMP}, s2, 3")
    A(f"  s_and_b32 s{S_C}, s{S_TMP}, 3")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, 2")
    A(f"  s_lshr_b32 s{S_G}, s{S_TMP}, {(N // 8).bit_length() - 1}")
    A(f"  s_and_b32 s{S_TMP}, s{S_TMP}, {N // 8 - 1}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 3")
    A(f"  s_and_b32 s{S_H}, s2, 7")
    A(f"  s_or_b32 s{S_H}, s{S_H}, s{S_TMP}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_sub_u32 s{S_M1}, s{S_M}, 1")
    for base, ptr, hs in ((S_X0, S_X, S_XHS), (S_W0, S_W, S_WHS), (S_O0, S_OUT, S_OHS)):
        A(f"  s_mul_i32 s{S_TMP}, s{S_H}, s{hs}")
        A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_H}, s{hs}")
        A(f"  s_add_u32 s{base}, s{ptr}, s{S_TMP}")
        A(f"  s_addc_u32 s{base + 1}, s{ptr + 1}, s{S_TMP + 1}")
    # row tile t = 4 c + wave: v rows 16 t ..; the head's v rows start at 448 h + 192 (w_hs = 448 rows)
    A(f"  s_lshl_b32 s{S_TMP}, s{S_C}, 2")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_WAVE}")
    A(f"  s_lshl_b32 s{S_COL}, s{S_TMP}, 4")
    A(f"  s_mul_i32 s{S_TMP}, s{S_WRS}, 192")
    A(f"  s_add_u32 s{S_W0}, s{S_W0}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_W0 + 1}, s{S_W0 + 1}, 0")
    A(f"  v_add_u32 v{V_T0}, s{S_COL}, v{V_L16}")
    A(f"  v_mul_lo_u32 v{V_WOFF}, v{V_T0}, s{S_WRS}")
    A(f"  v_lshl_add_u32 v{V_WOFF}, v{V_Q}, 5, v{V_WOFF}")    # + 32 q
    st = xb[1]                                               # fp8 rows staged in the second token buffer
    for j in range(8):
        A(f"  global_load_dwordx4 v[{st + 4 * j}:{st + 4 * j + 3}], v{V_WOFF}, s[{S_W0}:{S_W0 + 1}] "
          f"offset:{128 * (j // 2) + 16 * (j % 2)}")
    # block scales ws[(448 h + 192 + 16 t) / 128][0..3]
    A(f"  s_mul_i32 s{S_TMP}, s{S_H}, 448")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_COL}")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, 192")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, 7")
    A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, s{S_WSRS}")
    A(f"  s_load_dwordx4 s[{S_SC}:{S_SC + 3}], s[{S_WS}:{S_WS + 1}], s{S_TMP}")
    # x rows 64 g + 16 wave + i (clamped to M - 1) -> LDS row 16 wave + i (pitch XP)
    A(f"  v_lshlrev_b32 v{V_T3}, 4, v{V_L}")
    A(f"  s_lshl_b32 s{S_R0}, s{S_G}, 6")
    A(f"  s_lshl_b32 s{S_R1}, s{S_WAVE}, 4")
    A(f"  s_add_u32 s{S_R0}, s{S_R0}, s{S_R1}")       # first token of the wave's rows
    A(f"  s_mul_i32 s{S_R1}, s{S_R1}, {XP}")              # its LDS row
    for i in range(16):
        A(f"  s_add_u32 s{S_TMP}, s{S_R0}, {i}")
        A(f"  s_min_u32 s{S_TMP}, s{S_TMP}, s{S_M1}")
        A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, s{S_XRS}")
        A(f"  s_add_u32 s{S_ROW}, s{S_X0}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_ROW + 1}, s{S_X0 + 1}, 0")
        A(f"  s_add_u32 m0, s{S_R1}, {XP * i}")
        A("  s_nop 0")
        A(f"  global_load_lds_dwordx4 v{V_T3}, s[{S_ROW}:{S_ROW + 1}]")
    A(f"  v_mov_b32 v{V_ONE}, 1.0")
    A(f"  v_mul_u32_u24 v{V_XQ}, {XP}, v{V_L16}")
    A(f"  v_lshl_add_u32 v{V_XQ}, v{V_Q}, 6, v{V_XQ}")          # LDS lane base: token l16, + 64 q
    A("  s_waitcnt vmcnt(0) lgkmcnt(0)")
    for kb in range(4):                                      # fp8 -> bf16 (exact: scale 1.0)
        for d in range(8):
            src = st + 8 * kb + d
            A(f"  v_cvt_scalef32_pk_bf16_fp8 v{vwb + 16 * kb + 2 * d}, v{src}, v{V_ONE}")
            A(f"  v_cvt_scalef32_pk_bf16_fp8 v{vwb + 16 * kb + 2 * d + 1}, v{src}, v{V_ONE} op_sel:[1,0,0]")
    A("  s_barrier")
    A(f"  s_lshl_b32 s{S_G}, s{S_G}, 6")                    # the group's first token

    def xreads(tt, js=range(16)):
        b = xb[tt % 2]
        for j in (js if "lds" not in KNOCK else ()):
            A(f"  ds_read_b128 v[{b + 4 * j}:{b + 4 * j + 3}], v{V_XQ} offset:{16 * XP * tt + 256 * (j // 4) + 16 * (j % 4)}")

    xreads(0)
    for tt in range(4):
        b = xb[tt % 2]
        if tt + 1 < 4:
            A(f"  s_add_u32 s{S_TMP}, s{S_G}, {16 * (tt + 1)}")
            A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_M}")
            A(f"  s_cbranch_scc0 .Llast{tt}")
            xreads(tt + 1, range(12))                        # (lgkmcnt counts to 15: the rest after the MFMAs)
            A("  s_waitcnt lgkmcnt(12)")
            A(f"  s_branch .Lmm{tt}")
            A(f".Llast{tt}:")
        A("  s_waitcnt lgkmcnt(0)")
        A(f".Lmm{tt}:")
        for i in range(4):
            A(f"  v_mov_b32 v{V_ACC + i}, 0")
        for j in range(4 if "mfma" not in KNOCK else 0):     # the 4 blocks' chains interleaved (no dependent stalls)
            for kb in range(4):
                d = vd + 4 * kb
                cin = "0" if j == 0 else f"v[{d}:{d + 3}]"
                A(f"  v_mfma_f32_16x16x32_bf16 v[{d}:{d + 3}], v[{vwb + 16 * kb + 4 * j}:{vwb + 16 * kb + 4 * j + 3}], "
                  f"v[{b + 16 * kb + 4 * j}:{b + 16 * kb + 4 * j + 3}], {cin}")
        if "mfma" not in KNOCK:
            _nops(A, 12)
            for kb in range(4):
                for i in range(4):
                    A(f"  v_fmac_f32 v{V_ACC + i}, s{S_SC + kb}, v{vd + 4 * kb + i}")
        if tt + 1 < 4:
            A(f"  s_add_u32 s{S_TMP}, s{S_G}, {16 * (tt + 1)}")
            A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_M}")
            A(f"  s_cbranch_scc0 .Lst{tt}")
            xreads(tt + 1, range(12, 16))
            A(f".Lst{tt}:")
        # tokens g 64 + 16 tt + l16 < M: out[token][h][16 t + 4 q + i]
        A(f"  v_add_u32 v{V_T1}, s{S_G}, v{V_L16}")
        A(f"  v_add_u32 v{V_T1}, {16 * tt}, v{V_T1}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T1}")
        A(f"  s_and_saveexec_b64 s[{S_TMP + 4}:{S_TMP + 5}], vcc")
        A(f"  v_mul_lo_u32 v{V_T1}, v{V_T1}, s{S_ORS}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_COL}, 1")
        A(f"  v_add_u32 v{V_T1}, s{S_TMP}, v{V_T1}")
        A(f"  v_lshl_add_u32 v{V_T1}, v{V_Q}, 3, v{V_T1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T2}, v{V_ACC}, v{V_ACC + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T3}, v{V_ACC + 2}, v{V_ACC + 3}")
        if "store" not in KNOCK:
            A(f"  global_store_dwordx2 v{V_T1}, v[{V_T2}:{V_T3}], s[{S_O0}:{S_O0 + 1}]")
        A("  s_mov_b64 exec, -1")
        if tt + 1 < 4:
            A(f"  s_add_u32 s{S_TMP}, s{S_G}, {16 * (tt + 1)}")
            A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_M}")
            A("  s_cbranch_scc0 .Lend")
    A(".Lend:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=64 * XP, vgprs=nv, agprs=0, sgprs=48, block=256)


_k = {}


def kernel(kind, **kw):
    key = (kind, tuple(sorted(kw.items())))
    if key not in _k:
        name, src = source_uk(**kw) if kind == "uk" else source_uv(**kw)
        _k[key] = Kernel(name, src, KAQ if kw.get("q8") else KA)
    return _k[key]


def supported(M, N):
    return 0 < M <= MAXM and N >= 4 and N & (N - 1) == 0


def uk(q, w_uk_t, out=None):
    """q [M, N, >= 192] bf16 (q_b's output over all heads), w_uk_t = vLLM's W_UK_T ([N, P, L] view of a bf16 [L, N, P + V]
    or [N, P, L] weight) -> ql_nope [N, M, L] bf16 (torch.bmm's layout; callers transpose(0, 1))"""
    import torch

    M, N, _ = q.shape
    P, L = w_uk_t.shape[1], w_uk_t.shape[2]
    assert (P, L) == (192, 512) and supported(M, N) and q.stride(2) == 1 and q.dtype == torch.bfloat16
    w = w_uk_t.permute(2, 0, 1)                              # [L, N, P]: P contiguous
    assert w.stride(2) == 1 and w.dtype == torch.bfloat16
    if out is None:
        out = torch.empty((N, M, L), dtype=torch.bfloat16, device=q.device)
    e = 2
    kernel("uk", N=N)(N * 4 * (-(-M // UKG)), 256, x=q, w=w, ws=w, out=out, m=M, x_rs=q.stride(0) * e,
                      x_hs=q.stride(1) * e, w_rs=w.stride(0) * e, w_hs=w.stride(1) * e, o_rs=out.stride(1) * e,
                      o_hs=out.stride(0) * e, ws_rs=0)
    return out


def ukq(q, w_uk_t, out, positions, cos_sin, q_scale):
    """uk with vLLM's fused_q MQA part folded in: out [M, N, 576] fp8 = [ql_nope / q_scale | RoPE(q_pe) / q_scale]
    (q_pe = q[:, :, 192:256], interleaved pairs, cos_sin bf16 [pos][32 cos | 32 sin]); positions int64 [M]"""
    import torch

    M, N, _ = q.shape
    P, L = w_uk_t.shape[1], w_uk_t.shape[2]
    assert (P, L) == (192, 512) and supported(M, N) and q.stride(2) == 1 and q.dtype == torch.bfloat16
    assert q.shape[2] >= 256 and out.shape == (M, N, 576) and out.dtype == torch.float8_e4m3fn and out.stride(2) == 1
    assert positions.dtype == torch.int64 and positions.shape[0] >= M and positions.stride(0) == 1
    assert cos_sin.dtype == torch.bfloat16 and cos_sin.shape[1] == 64 and cos_sin.stride(1) == 1
    assert q_scale.dtype == torch.float32 and q_scale.numel() == 1
    w = w_uk_t.permute(2, 0, 1)
    assert w.stride(2) == 1 and w.dtype == torch.bfloat16
    e = 2
    kernel("uk", N=N, q8=True)(N * 4 * (-(-M // UKG)), 256, x=q, w=w, ws=w, out=out, m=M, x_rs=q.stride(0) * e,
                               x_hs=q.stride(1) * e, w_rs=w.stride(0) * e, w_hs=w.stride(1) * e, o_rs=out.stride(0),
                               o_hs=out.stride(1), ws_rs=0, pos=positions, cs=cos_sin, qsp=q_scale,
                               cs_rs=cos_sin.stride(0) * e)
    return out


def uv(x, w_fp8, ws, out):
    """x [M, N, 512] bf16 (the attention output / partial), w_fp8 = kv_b_proj's FP8 weight over the N heads [N 448, 512]
    (any row pitch), ws its fp32 block scales [N 448 / 128, 4] -> out [M, N, 256] (a view: row / head strides any)"""
    import torch

    M, N, L = x.shape
    assert L == 512 and supported(M, N) and x.stride(2) == 1 and x.dtype == torch.bfloat16 and w_fp8.stride(1) == 1
    assert w_fp8.shape == (N * 448, 512) and ws.dtype == torch.float32 and ws.stride(1) == 1 and ws.shape[1] == 4
    assert out.stride(2) == 1 and out.dtype == torch.bfloat16
    kernel("uv", N=N)(N * 4 * (-(-M // 64)), 256, x=x, w=w_fp8, ws=ws, out=out, m=M, x_rs=x.stride(0) * 2, x_hs=x.stride(1) * 2,
                 w_rs=w_fp8.stride(0), w_hs=448 * w_fp8.stride(0), o_rs=out.stride(0) * 2, o_hs=out.stride(1) * 2,
                 ws_rs=ws.stride(0) * 4)
    return out
