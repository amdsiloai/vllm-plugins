"""The decode FP8 block-scale projections without split-K, gfx950 asm:

    out[m, n] = sum_kb x_scale[m, kb] w_scale[n / 128, kb] sum_{k in kb} xq[m, k] w[n, k]

Two inputs: `gemm_q` takes bf16 x [M <= 64, K] and quantizes it inside (vLLM's dynamic 1 x 128 rule as aiter / dska:
a drop-in for quant + aiter's `gemm_a8w8_blockscale`); `gemm` takes the quantized xq fp8 [M <= 256, K] + x_scale
fp32 [M, K / 128] (a drop-in for the GEMM alone). K a multiple of 512.

Why not dska's split-K: a split-K CTA chains ~4 dependent memory round trips (operands, partial store, ticket, the last
arriver's reload) plus the launch. Here a CTA owns a BM x BN output tile (BM = 16 MT tokens, BN = 16 NT columns) over
the whole K, and its 4 waves split K among themselves (wave w: K blocks w, w + 4, ..). A wave keeps P blocks in
flight in its LDS slots: whole rows gathered straight into LDS (`global_load_lds_dwordx4`; a gather of 16 rows x 64 B
costs ~50 CU cycles a KB against ~18 for whole rows), the 16 B chunks XOR-swizzled on the global side so the operand
reads are bank-conflict free: w / fp8 x tile instruction j: lane l -> row 8 j + l / 8, chunk
(l % 8) ^ (l / 8) (LDS [row][chunk ^ row % 8]); bf16 x tile instruction j: lane l -> token 4 j + l / 16, chunk
(l % 16) ^ 2 (row % 8). Per block: `ds_read_b128` into the MFMA operands (lane r = l % 16, q = l / 16: row r's chunks
q, q + 4: A = w rows, B = x tokens), bf16 x quantized in registers (the 4 lanes of a token meet for the amax), MT NT
`v_mfma_f32_16x16x128_f8f6f4` into D, acc += D x_scale w_scale (a w scale per 16-column tile: BN 48 straddles 128-column
blocks). Each CTA walks K from a rotated start. End: the 4 waves' fp32 tiles meet in LDS (summed in wave order), bf16
out. The time is ~(a CU's bytes / the LDS in flight) memory latencies: the planner picks the tiles that need the
fewest bytes a CU over the fewest rounds of CTAs.

Grid: CTA b, XCD x = b % 8, j = b / 8: token group mg = j % MG, column tile nt = x + 8 (j / MG) (a w tile's MG
readers share an XCD); tokens >= M read row M - 1 and are never stored, columns >= N read row N - 1.
"""

import os

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("x", "ptr"), ("w", "ptr"), ("ws", "ptr"), ("out", "ptr"), ("xs", "ptr"), ("m", "u32"), ("n", "u32"),
           ("kb", "u32"), ("wpitch", "u32"), ("x_rs", "u32"), ("o_rs", "u32"), ("ntl", "u32"), ("wsrs", "u32"),
           ("xs_rs", "u32"))
assert KA.off["m"] == 40 and KA.off["xs_rs"] == 72 and KA.size == 80

KNOCK = frozenset(x for x in os.environ.get("DPG_KNOCK", "").split(",") if x)
# timing only: quant, mfma, fma, x, w, loop, empty, norot
INV448 = "0x3b124925"
AMAX_MIN = "0x2edbe6ff"   # fp32 1e-10: vLLM's amax floor (eps); FLT_MIN / 448 is a denormal, 1 / it inf, an all-zero
#                           block NaN
MAXM_Q, MAXM = 64, 256                             # bf16 x (quant inside) / pre-quantized x

S_X, S_W, S_WS, S_OUT, S_XSP = 4, 6, 8, 10, 12
S_M, S_N, S_KB, S_WP, S_XRS, S_ORS, S_NTL, S_WSRS, S_XSRS = 14, 15, 16, 17, 18, 19, 20, 21, 22
S_WAVE, S_M0, S_N0, S_MM1, S_NM1, S_ROT, S_LB = 24, 25, 26, 27, 28, 29, 30
S_T = 32                                           # 32..39
S_XB = 40                                          # 40:41 x of the block being loaded
S_WB = 42                                          # 42:43 w
S_XSB = 44                                         # 44:45 x scales (pre-quantized x)
S_EXEC = 46                                        # 46:47
S_WSV = 48                                         # 48.. the wave's w scales (NB NT), then the block counter
V_TID, V_L, V_R, V_Q = 0, 1, 2, 3
V_T = 4                                            # 4..11
V_XD = 12                                          # 12..19 x DMA lane offsets (4 MT bf16 / 2 MT fp8)
V_WD = 20                                          # 20..27 w DMA lane offsets (2 NT)
V_RW = 28                                          # 28..29 w / fp8 x operand reads (chunks q, q + 4 of row r)
V_RX = 30                                          # 30..33 bf16 x operand reads (chunks 2 q, 2 q + 1, 8 + 2 q, 9 + 2 q)
V_XSO = 34                                         # 34..37 x scale lane offsets (MT)
V_XS = 38                                          # 38..53 x scales: bf16 MT (the block's), fp8 P MT (a slot's)
V_ACC = 56                                         # 4 MT NT (<= 64)
V_D = 120                                          # 4 MT NT
V_OPW = 184                                        # 8 NT: the block's w operands
V_OPX = 216                                        # 16 MT bf16 (fp8 after the quant in the first 8) / 8 MT fp8
NV = 248
LDSMAX = 160 * 1024


def _xtile(xq):
    return 2048 if xq else 4096


def depth(mt, nt, nb, xq):
    """blocks a wave keeps in flight (LDS slots of 2 KB a w tile + an x tile, 4 waves)"""
    return min(4, nb, LDSMAX // (4 * (2048 * nt + _xtile(xq) * mt)))


def plan(M, N, K, xq=False):
    """(MT, NT, MG, WT): the fewest CTA rounds x bytes a CU (bf16 x counts double), K-split CTAs on a tie. WT: the
    wave-tiled CTA (pre-quantized x: 2 x 2 waves of MT x NT tiles each, BM = 32 MT, BN = 32 NT: half the bytes a CU at
    large M N)"""
    if os.environ.get("DPG_PLAN"):                 # timing only: "MT,NT,MG,WT"
        mt, nt, mg, wt = map(int, os.environ["DPG_PLAN"].split(","))
        return mt, nt, mg, bool(wt)
    best = None
    for mt in ((1, 2, 4) if xq else (1, 2)):
        if 16 * mt > 2 * max(M, 16) and mt > 1:
            continue
        mg = -(-M // (16 * mt))
        mg = 1 << (mg - 1).bit_length()           # (a power of two: the CTA index's bits; extra groups exit)
        if mg > 16:
            continue
        for nt in (1, 2, 3, 4):
            if S_WSV + (K // 512) * nt + 1 > 100:
                continue
            ctas = mg * -(-N // (16 * nt))
            cost = -(-ctas // 256) * ((16 if xq else 32) * mt + 16 * nt) * K
            if best is None or cost < best[0]:
                best = (cost, mt, nt, mg, False)
    if xq and os.environ.get("DPG_WT", "") != "0":
        for mt in (2, 4):
            mg = -(-M // (32 * mt))
            mg = 1 << (mg - 1).bit_length()
            if mg > 16 or 16 * mt > 2 * max(M, 32) or S_WSV + K // 128 + 1 > 100:
                continue
            for nt in (2, 4):
                ctas = mg * -(-N // (32 * nt))
                cost = -(-ctas // 256) * (32 * mt + 32 * nt) * K
                if cost < best[0] or os.environ.get("DPG_WT") == "1" and not best[4]:
                    best = (cost, mt, nt, mg, True)
    return best[1:]


def source(kb, mt, nt, mg, xq):
    assert kb % 4 == 0 and 1 <= nt <= 4 and mg in (1, 2, 4, 8, 16) and (mt in (1, 2, 4) if xq else mt in (1, 2))
    nb = kb // 4                                   # blocks a wave
    assert S_WSV + nb * nt + 1 <= 100
    P = int(os.environ.get("DPG_P", "0")) or depth(mt, nt, nb, xq)
    XT = _xtile(xq)
    SLOT = 2048 * nt + XT * mt                     # a block's LDS: w tiles [16 rows][128 B], x tiles [16][128 / 256 B]
    NR = 4 * mt * nt
    assert 4 * P * SLOT <= LDSMAX and P * SLOT <= 65536 and 4 * NR * 256 <= 4 * P * SLOT and P * mt <= 16
    lpb = (2 if xq else 4) * mt + 2 * nt + (mt if xq else 0)    # loads a block
    S_CB = S_WSV + nb * nt                         # the block counter (the K walk's wrap)
    XSTEP = 512 if xq else 1024                    # x bytes per 4 K blocks
    name = (f"dpg{'8' if xq else 'q'}_k{kb}_m{mt}_n{nt}_g{mg}_p{P}"
            + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    if "empty" in KNOCK:
        A("  s_endpgm")
    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A("  s_load_dwordx4 s[20:23], s[0:1], 64")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    # b -> (mg, nt)
    A(f"  s_and_b32 s{S_T}, s2, 7")
    A(f"  s_lshr_b32 s{S_T + 1}, s2, 3")
    A(f"  s_and_b32 s{S_T + 2}, s{S_T + 1}, {mg - 1}")
    A(f"  s_lshr_b32 s{S_T + 1}, s{S_T + 1}, {mg.bit_length() - 1}")
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_T + 1}, 3")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")                     # nt
    # the K walk starts at block group rot = (nt + 3 mg) mod NB
    A(f"  s_mul_i32 s{S_ROT}, s{S_T + 2}, 3")
    A(f"  s_add_u32 s{S_ROT}, s{S_ROT}, s{S_T}")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_ROT}, {(65536 + nb - 1) // nb}")
    A(f"  s_lshr_b32 s{S_T + 3}, s{S_T + 3}, 16")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_T + 3}, {nb}")
    A(f"  s_sub_u32 s{S_ROT}, s{S_ROT}, s{S_T + 3}")
    if "norot" in KNOCK:
        A(f"  s_mov_b32 s{S_ROT}, 0")
    A(f"  s_mul_i32 s{S_M0}, s{S_T + 2}, {16 * mt}")
    A(f"  s_mul_i32 s{S_N0}, s{S_T}, {16 * nt}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_T}, s{S_NTL}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_cmp_ge_u32 s{S_M0}, s{S_M}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_sub_u32 s{S_MM1}, s{S_M}, 1")
    A(f"  s_sub_u32 s{S_NM1}, s{S_N}, 1")
    # DMA lane offsets (whole rows, chunks swizzled)
    A(f"  v_lshrrev_b32 v{V_T + 1}, 3, v{V_L}")                     # l / 8
    A(f"  v_and_b32 v{V_T + 2}, 7, v{V_L}")
    A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T + 1}")            # chunk
    for cc in range(nt):
        for j in range(2):
            A(f"  v_add_u32 v{V_T}, s{S_N0}, v{V_T + 1}")
            if 16 * cc + 8 * j:
                A(f"  v_add_u32 v{V_T}, {16 * cc + 8 * j}, v{V_T}")
            A(f"  v_min_u32 v{V_T}, s{S_NM1}, v{V_T}")
            A(f"  v_mul_lo_u32 v{V_WD + 2 * cc + j}, v{V_T}, s{S_WP}")
            A(f"  v_lshl_add_u32 v{V_WD + 2 * cc + j}, v{V_T + 2}, 4, v{V_WD + 2 * cc + j}")
    if xq:
        for t in range(mt):
            for j in range(2):
                A(f"  v_add_u32 v{V_T}, s{S_M0}, v{V_T + 1}")
                if 16 * t + 8 * j:
                    A(f"  v_add_u32 v{V_T}, {16 * t + 8 * j}, v{V_T}")
                A(f"  v_min_u32 v{V_T}, s{S_MM1}, v{V_T}")
                A(f"  v_mul_lo_u32 v{V_XD + 2 * t + j}, v{V_T}, s{S_XRS}")
                A(f"  v_lshl_add_u32 v{V_XD + 2 * t + j}, v{V_T + 2}, 4, v{V_XD + 2 * t + j}")
            A(f"  v_add_u32 v{V_T}, s{S_M0}, v{V_R}")                  # x scales: token m0 + 16 t + r, 4 B
            if t:
                A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_T}")
            A(f"  v_min_u32 v{V_T}, s{S_MM1}, v{V_T}")
            A(f"  v_mul_lo_u32 v{V_XSO + t}, v{V_T}, s{S_XSRS}")
            A(f"  v_lshlrev_b32 v{V_XSO + t}, 2, v{V_XSO + t}")
    else:
        A(f"  v_lshrrev_b32 v{V_T + 1}, 4, v{V_L}")                 # l / 16
        A(f"  v_and_b32 v{V_T + 3}, 15, v{V_L}")
        for t in range(mt):
            for j in range(4):
                A(f"  v_add_u32 v{V_T + 2}, {4 * j}, v{V_T + 1}")      # token in the tile
                A(f"  v_and_b32 v{V_T + 4}, 7, v{V_T + 2}")
                A(f"  v_lshlrev_b32 v{V_T + 4}, 1, v{V_T + 4}")
                A(f"  v_xor_b32 v{V_T + 4}, v{V_T + 4}, v{V_T + 3}")   # chunk
                A(f"  v_add_u32 v{V_T}, s{S_M0}, v{V_T + 2}")
                if t:
                    A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_T}")
                A(f"  v_min_u32 v{V_T}, s{S_MM1}, v{V_T}")
                A(f"  v_mul_lo_u32 v{V_XD + 4 * t + j}, v{V_T}, s{S_XRS}")
                A(f"  v_lshl_add_u32 v{V_XD + 4 * t + j}, v{V_T + 4}, 4, v{V_XD + 4 * t + j}")
    # operand reads (lane r = l % 16, q = l / 16), + the wave's LDS base
    A(f"  s_mul_i32 s{S_LB}, s{S_WAVE}, {P * SLOT}")
    A(f"  v_and_b32 v{V_T}, 7, v{V_R}")                              # r % 8
    A(f"  v_lshlrev_b32 v{V_T + 1}, 7, v{V_R}")
    A(f"  v_add_u32 v{V_T + 1}, s{S_LB}, v{V_T + 1}")               # 128 r + base
    for k, add in enumerate((0, 4)):
        A(f"  v_add_u32 v{V_T + 2}, {add}, v{V_Q}")
        A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_RW + k}, v{V_T + 2}, 4, v{V_T + 1}")
    if not xq:
        A(f"  v_lshlrev_b32 v{V_T + 3}, 1, v{V_T}")                 # 2 (r % 8)
        A(f"  v_lshlrev_b32 v{V_T + 1}, 8, v{V_R}")
        A(f"  v_add_u32 v{V_T + 1}, s{S_LB}, v{V_T + 1}")           # 256 r + base
        for k, add in enumerate((0, 1, 8, 9)):
            A(f"  v_lshl_add_u32 v{V_T + 2}, v{V_Q}, 1, {add}")
            A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T + 3}")
            A(f"  v_lshl_add_u32 v{V_RX + k}, v{V_T + 2}, 4, v{V_T + 1}")
    # w scales of the wave's blocks, per column tile: s[S_WSV + nt i + cc] = ws[(n0 + 16 cc) / 128][wave + 4 ((rot + i)
    # mod NB)]
    for cc in range(nt):
        A(f"  s_add_u32 s{S_T}, s{S_N0}, {16 * cc}")
        A(f"  s_lshr_b32 s{S_T}, s{S_T}, 7")
        A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_WSRS}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_WAVE}")
        A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
        for i in range(nb):
            A(f"  s_add_u32 s{S_T + 1}, s{S_ROT}, {i}")
            A(f"  s_sub_u32 s{S_T + 2}, s{S_T + 1}, {nb}")
            A(f"  s_cmp_ge_u32 s{S_T + 1}, {nb}")
            A(f"  s_cselect_b32 s{S_T + 1}, s{S_T + 2}, s{S_T + 1}")
            A(f"  s_lshl_b32 s{S_T + 1}, s{S_T + 1}, 4")
            A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, s{S_T}")
            A(f"  s_load_dword s{S_WSV + nt * i + cc}, s[{S_WS}:{S_WS + 1}], s{S_T + 1}")
    # the block pointers: kb = wave + 4 rot first, + 4 a block, wrapping at NB
    A(f"  s_lshl_b32 s{S_T}, s{S_ROT}, 2")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_WAVE}")                       # kb
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, {8 if not xq else 7}")
    A(f"  s_add_u32 s{S_XB}, s{S_X}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_XB + 1}, s{S_X + 1}, 0")
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 7")
    A(f"  s_add_u32 s{S_WB}, s{S_W}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_WB + 1}, s{S_W + 1}, 0")
    if xq:
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 2")
        A(f"  s_add_u32 s{S_XSB}, s{S_XSP}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_XSB + 1}, s{S_XSP + 1}, 0")
    A(f"  s_mov_b32 s{S_CB}, s{S_ROT}")
    for i in range(NR):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    if not xq:
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")      # fp8 conversions saturate (aiter's quant)

    def xbuf(t):
        return V_OPX + (8 if xq else 16) * t

    def wbuf(cc):
        return V_OPW + 8 * cc

    def xscale(i, t):
        return V_XS + ((i % P) * mt + t if xq else t)

    def advance(sb, step):
        # (64-bit) s[sb] += step, or step - NB step at the wrap (SCC from the block counter's compare)
        A(f"  s_mov_b32 s{S_T + 3}, {step}")
        A(f"  s_cselect_b32 s{S_T + 3}, {step - step * nb}, s{S_T + 3}")
        A(f"  s_ashr_i32 s{S_T + 5}, s{S_T + 3}, 31")
        A(f"  s_add_u32 s{sb}, s{sb}, s{S_T + 3}")
        A(f"  s_addc_u32 s{sb + 1}, s{sb + 1}, s{S_T + 5}")

    def loads(i):
        # block i -> LDS slot i % P (M0 = the wave's base + slot + tile + 1 KB an instruction)
        sb = (i % P) * SLOT
        xb = f"s[{S_XB}:{S_XB + 1}]" if "x" not in KNOCK else f"s[{S_X}:{S_X + 1}]"
        wb = f"s[{S_WB}:{S_WB + 1}]" if "w" not in KNOCK else f"s[{S_W}:{S_W + 1}]"
        nx = 2 if xq else 4
        for t in range(mt):
            for j in range(nx):
                A(f"  s_add_u32 m0, s{S_LB}, {sb + 2048 * nt + XT * t + 1024 * j}")
                A("  s_nop 0")
                A(f"  global_load_lds_dwordx4 v{V_XD + nx * t + j}, {xb}")
        for cc in range(nt):
            for j in range(2):
                A(f"  s_add_u32 m0, s{S_LB}, {sb + 2048 * cc + 1024 * j}")
                A("  s_nop 0")
                A(f"  global_load_lds_dwordx4 v{V_WD + 2 * cc + j}, {wb}")
        if xq:
            for t in range(mt):
                A(f"  global_load_dword v{xscale(i, t)}, v{V_XSO + t}, s[{S_XSB}:{S_XSB + 1}]")
        A(f"  s_add_u32 s{S_CB}, s{S_CB}, 1")
        A(f"  s_cmp_eq_u32 s{S_CB}, {nb}")
        A(f"  s_cselect_b32 s{S_CB}, 0, s{S_CB}")
        for sbp, step in ((S_XB, XSTEP), (S_WB, 512)) + (((S_XSB, 16),) if xq else ()):
            A(f"  s_cmp_eq_u32 s{S_CB}, 0")
            advance(sbp, step)

    def quant(st, xs):
        # aiter's rule (dska): scale = max(amax, FLT_MIN) / 448, xq = RNE fp8 (x x (1 / scale)), saturated
        if "quant" in KNOCK:
            A(f"  v_mov_b32 v{xs}, 1.0")
            return
        tl_, th_, ax, ay, iv, sc = V_T, V_T + 1, V_T + 2, V_T + 3, V_T + 4, V_T + 5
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
        A(f"  v_mul_f32 v{sc}, {INV448}, v{ax}")
        A(f"  v_rcp_f32 v{ay}, v{sc}")
        nops(1)
        A(f"  v_fma_f32 v{tl_}, -v{sc}, v{ay}, 1.0")
        A(f"  v_fma_f32 v{iv}, v{tl_}, v{ay}, v{ay}")
        A(f"  v_mov_b32 v{xs}, v{sc}")
        for e in range(8):
            for h in range(2):
                src = st + 2 * e + h
                A(f"  v_lshlrev_b32 v{tl_}, 16, v{src}")
                A(f"  v_and_b32 v{th_}, 0xffff0000, v{src}")
                A(f"  v_mul_f32 v{tl_}, v{tl_}, v{iv}")
                A(f"  v_mul_f32 v{th_}, v{th_}, v{iv}")
                A(f"  v_cvt_pk_fp8_f32 v{st + e}, v{tl_}, v{th_}" + (" op_sel:[0,0,1]" if h else ""))

    for i in range(P if "loop" not in KNOCK else 0):
        loads(i)
    A("  s_waitcnt lgkmcnt(0)")                                   # the w scales
    for i in range(nb if "loop" not in KNOCK else 0):
        later = min(P - 1, nb - 1 - i)
        A(f"  s_waitcnt vmcnt({later * lpb})")
        sb = (i % P) * SLOT
        for t in range(mt):
            if xq:
                for k in range(2):
                    A(f"  ds_read_b128 v[{xbuf(t) + 4 * k}:{xbuf(t) + 4 * k + 3}], v{V_RW + k} "
                      f"offset:{sb + 2048 * nt + XT * t}")
            else:
                for k in range(4):
                    A(f"  ds_read_b128 v[{xbuf(t) + 4 * k}:{xbuf(t) + 4 * k + 3}], v{V_RX + k} "
                      f"offset:{sb + 2048 * nt + XT * t}")
        for cc in range(nt):
            for k in range(2):
                A(f"  ds_read_b128 v[{wbuf(cc) + 4 * k}:{wbuf(cc) + 4 * k + 3}], v{V_RW + k} offset:{sb + 2048 * cc}")
        A("  s_waitcnt lgkmcnt(0)")
        if not xq:
            for t in range(mt):
                quant(xbuf(t), xscale(i, t))
        for cc in range(nt):
            for t in range(mt):
                d = V_D + 4 * (cc * mt + t)
                if "mfma" in KNOCK:
                    for k in range(4):
                        A(f"  v_mov_b32 v{d + k}, v{xbuf(t) + k}")
                    continue
                a = wbuf(cc)
                A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{d}:{d + 3}], v[{a}:{a + 7}], v[{xbuf(t)}:{xbuf(t) + 7}], 0")
        if i + P < nb and not xq:
            loads(i + P)                     # into this block's LDS slot (its reads are done)
        nops(12)
        for t in range(mt if "fma" not in KNOCK else 0):
            for cc in range(nt):
                if cc == 0 or 128 % (16 * nt):
                    A(f"  v_mul_f32 v{V_T + 6}, s{S_WSV + nt * i + cc}, v{xscale(i, t)}")
                d = V_D + 4 * (cc * mt + t)
                for k in range(4):
                    A(f"  v_fmac_f32 v{V_ACC + 4 * (cc * mt + t) + k}, v{d + k}, v{V_T + 6}")
        if i + P < nb and xq:
            loads(i + P)                     # (after the FMAs: the slot's x scale registers are reloaded)
    if not xq:
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")                                               # (every wave past its slots)
    # the 4 waves' tiles -> LDS [wave][reg][lane], then sub-tile s = cc MT + t summed by wave s % 4 in wave order
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_L}")
    A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, {NR * 256}")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T}, v{V_T}")
    for k in range(NR):
        A(f"  ds_write_b32 v{V_T + 1}, v{V_ACC + k} offset:{256 * k}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    for s in range(mt * nt):
        cc, t = s // mt, s % mt
        A(f"  s_cmp_eq_u32 s{S_WAVE}, {s % 4}")
        A(f"  s_cbranch_scc0 .Lsub{s}")
        for wv in range(4):
            for k in range(4):
                A(f"  ds_read_b32 v{V_D + 4 * wv + k}, v{V_T} offset:{wv * NR * 256 + (4 * s + k) * 256}")
        A("  s_waitcnt lgkmcnt(0)")
        for k in range(4):
            A(f"  v_add_f32 v{V_T + 2 + k}, v{V_D + k}, v{V_D + 4 + k}")
            A(f"  v_add_f32 v{V_T + 2 + k}, v{V_T + 2 + k}, v{V_D + 8 + k}")
            A(f"  v_add_f32 v{V_T + 2 + k}, v{V_T + 2 + k}, v{V_D + 12 + k}")
        # out[m0 + 16 t + r][n0 + 16 cc + 4 q ..]: tokens < M, columns < N
        A(f"  v_add_u32 v{V_T + 6}, s{S_M0}, v{V_R}")
        if t:
            A(f"  v_add_u32 v{V_T + 6}, {16 * t}, v{V_T + 6}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T + 6}")
        A(f"  v_lshl_add_u32 v{V_T + 7}, v{V_Q}, 2, s{S_N0}")
        if cc:
            A(f"  v_add_u32 v{V_T + 7}, {16 * cc}, v{V_T + 7}")
        A(f"  v_cmp_gt_u32 s[{S_T}:{S_T + 1}], s{S_N}, v{V_T + 7}")
        A(f"  s_and_b64 vcc, vcc, s[{S_T}:{S_T + 1}]")
        A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
        A(f"  v_mul_lo_u32 v{V_T + 6}, v{V_T + 6}, s{S_ORS}")
        A(f"  v_lshl_add_u32 v{V_T + 6}, v{V_T + 7}, 1, v{V_T + 6}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{V_T + 2}, v{V_T + 3}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 3}, v{V_T + 4}, v{V_T + 5}")
        A(f"  global_store_dwordx2 v{V_T + 6}, v[{V_T + 2}:{V_T + 3}], s[{S_OUT}:{S_OUT + 1}]")
        A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
        A(f".Lsub{s}:")
    A(".Lend:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=4 * P * SLOT, vgprs=NV, agprs=0, sgprs=S_CB + 4, block=256)


def source_wt(kb, mt, nt, mg):
    """the wave-tiled CTA (pre-quantized x): BM = 32 MT tokens x BN = 32 NT columns, wave w = (wm, wn) = (w % 2, w / 2)
    owns MT x NT 16 x 16 tiles; every wave walks every K block. The block's records sit in a ring of P CTA-shared LDS
    slots (x tiles [2 MT][16 rows][128 B], then w tiles [2 NT][16 rows][128 B], whole rows swizzled as in source()),
    wave w gathering a quarter of each; one barrier a block: it also frees the slot read a block earlier for the next
    gather. No cross-wave reduce: each wave stores its tiles."""
    assert mt in (2, 4) and nt in (2, 4) and mg in (1, 2, 4, 8, 16)
    nb = kb                                        # every block, every wave
    assert S_WSV + nb + 1 <= 100
    SLOT = 4096 * (mt + nt)
    P = int(os.environ.get("DPG_P", "0")) or min(4, nb, LDSMAX // SLOT)
    assert 2 <= P and P * SLOT <= LDSMAX and P * mt <= 16
    xpw, wpw = mt // 2, nt // 2                    # x / w tiles a wave gathers
    lpb = 2 * xpw + 2 * wpw + mt                   # loads a block (+ its tokens' x scales)
    S_CB = S_WSV + nb
    name = f"dpgw_k{kb}_m{mt}_n{nt}_g{mg}_p{P}" + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    # VGPRs (this mode's own map)
    W_XD, W_WD, W_SLX, W_SLW, W_XSO, W_XS = 12, 16, 20, 28, 36, 40
    W_ACC, W_D, W_OPW, W_OPX, NVW = 58, 122, 186, 218, 250
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    if "empty" in KNOCK:
        A("  s_endpgm")
    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A("  s_load_dwordx4 s[20:23], s[0:1], 64")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A(f"  s_and_b32 s{S_T}, s2, 7")
    A(f"  s_lshr_b32 s{S_T + 1}, s2, 3")
    A(f"  s_and_b32 s{S_T + 2}, s{S_T + 1}, {mg - 1}")
    A(f"  s_lshr_b32 s{S_T + 1}, s{S_T + 1}, {mg.bit_length() - 1}")
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_T + 1}, 3")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")                     # nt
    A(f"  s_mul_i32 s{S_ROT}, s{S_T + 2}, 3")
    A(f"  s_add_u32 s{S_ROT}, s{S_ROT}, s{S_T}")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_ROT}, {(65536 + nb - 1) // nb}")
    A(f"  s_lshr_b32 s{S_T + 3}, s{S_T + 3}, 16")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_T + 3}, {nb}")
    A(f"  s_sub_u32 s{S_ROT}, s{S_ROT}, s{S_T + 3}")
    if "norot" in KNOCK:
        A(f"  s_mov_b32 s{S_ROT}, 0")
    A(f"  s_mul_i32 s{S_M0}, s{S_T + 2}, {32 * mt}")
    A(f"  s_mul_i32 s{S_N0}, s{S_T}, {32 * nt}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_T}, s{S_NTL}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_cmp_ge_u32 s{S_M0}, s{S_M}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_sub_u32 s{S_MM1}, s{S_M}, 1")
    A(f"  s_sub_u32 s{S_NM1}, s{S_N}, 1")
    # gathers: wave w's x tiles xpw w + u, w tiles wpw w + u (rows 8 j + l / 8, chunk (l % 8) ^ (l / 8))
    A(f"  v_lshrrev_b32 v{V_T + 1}, 3, v{V_L}")
    A(f"  v_and_b32 v{V_T + 2}, 7, v{V_L}")
    A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T + 1}")
    for (dst, per, s0, lim, pitch) in ((W_XD, xpw, S_M0, S_MM1, S_XRS), (W_WD, wpw, S_N0, S_NM1, S_WP)):
        A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, {16 * per}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{s0}")
        for u in range(per):
            for j in range(2):
                A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T + 1}")
                if 16 * u + 8 * j:
                    A(f"  v_add_u32 v{V_T}, {16 * u + 8 * j}, v{V_T}")
                A(f"  v_min_u32 v{V_T}, s{lim}, v{V_T}")
                A(f"  v_mul_lo_u32 v{dst + 2 * u + j}, v{V_T}, s{pitch}")
                A(f"  v_lshl_add_u32 v{dst + 2 * u + j}, v{V_T + 2}, 4, v{dst + 2 * u + j}")
    # this wave's tokens / columns: wm = w % 2, wn = w / 2
    A(f"  s_and_b32 s{S_T + 4}, s{S_WAVE}, 1")
    A(f"  s_lshr_b32 s{S_T + 5}, s{S_WAVE}, 1")
    A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 4}, {16 * mt}")
    A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_M0}")                 # the wave's first token
    A(f"  s_mul_i32 s{S_T + 7}, s{S_T + 5}, {16 * nt}")
    A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, s{S_N0}")                 # its first column
    for t in range(mt):                                               # x scales: token + 16 t + r, 4 B
        A(f"  v_add_u32 v{V_T}, s{S_T + 6}, v{V_R}")
        if t:
            A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_T}")
        A(f"  v_min_u32 v{V_T}, s{S_MM1}, v{V_T}")
        A(f"  v_mul_lo_u32 v{W_XSO + t}, v{V_T}, s{S_XSRS}")
        A(f"  v_lshlrev_b32 v{W_XSO + t}, 2, v{W_XSO + t}")
    # operand reads, per slot: x tiles wm MT + t, w tiles wn NT + cc (row r, chunks q, q + 4)
    A(f"  v_and_b32 v{V_T}, 7, v{V_R}")
    A(f"  v_lshlrev_b32 v{V_T + 1}, 7, v{V_R}")
    for k, add in enumerate((0, 4)):
        A(f"  v_add_u32 v{V_T + 2}, {add}, v{V_Q}")
        A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_T + 3 + k}, v{V_T + 2}, 4, v{V_T + 1}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_T + 4}, {2048 * mt}")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 5}, {2048 * nt}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {4096 * mt}")
    for sl in range(P):
        for k in range(2):
            A(f"  v_add_u32 v{W_SLX + 2 * sl + k}, s{S_T + 1}, v{V_T + 3 + k}")
            A(f"  v_add_u32 v{W_SLX + 2 * sl + k}, {sl * SLOT}, v{W_SLX + 2 * sl + k}")
            A(f"  v_add_u32 v{W_SLW + 2 * sl + k}, s{S_T + 2}, v{V_T + 3 + k}")
            A(f"  v_add_u32 v{W_SLW + 2 * sl + k}, {sl * SLOT}, v{W_SLW + 2 * sl + k}")
    # w scales: ws[col0 / 128][(rot + i) mod NB] (a wave's 16 NT <= 64 columns sit in one 128-column block)
    A(f"  s_lshr_b32 s{S_T}, s{S_T + 7}, 7")
    A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_WSRS}")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
    for i in range(nb):
        A(f"  s_add_u32 s{S_T + 1}, s{S_ROT}, {i}")
        A(f"  s_sub_u32 s{S_T + 2}, s{S_T + 1}, {nb}")
        A(f"  s_cmp_ge_u32 s{S_T + 1}, {nb}")
        A(f"  s_cselect_b32 s{S_T + 1}, s{S_T + 2}, s{S_T + 1}")
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T + 1}, 2")
        A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, s{S_T}")
        A(f"  s_load_dword s{S_WSV + i}, s[{S_WS}:{S_WS + 1}], s{S_T + 1}")
    # block pointers: kb = rot first, + 1 a block, wrapping at NB
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_ROT}, 7")
    A(f"  s_add_u32 s{S_XB}, s{S_X}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_XB + 1}, s{S_X + 1}, 0")
    A(f"  s_add_u32 s{S_WB}, s{S_W}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_WB + 1}, s{S_W + 1}, 0")
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_ROT}, 2")
    A(f"  s_add_u32 s{S_XSB}, s{S_XSP}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_XSB + 1}, s{S_XSP + 1}, 0")
    A(f"  s_mov_b32 s{S_CB}, s{S_ROT}")
    A(f"  s_mul_i32 s{S_LB}, s{S_WAVE}, {2048 * xpw}")                # this wave's x gather offset in a slot
    A(f"  s_mul_i32 s{S_T + 7}, s{S_WAVE}, {2048 * wpw}")
    A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, {4096 * mt}")
    A(f"  s_mov_b32 s{S_EXEC}, s{S_T + 7}")                           # (its w gather offset; S_EXEC free until the end)
    for i in range(4 * mt * nt):
        A(f"  v_mov_b32 v{W_ACC + i}, 0")

    def xscale(i, t):
        return W_XS + (i % P) * mt + t

    def advance(sb, step):
        A(f"  s_mov_b32 s{S_T + 3}, {step}")
        A(f"  s_cselect_b32 s{S_T + 3}, {step - step * nb}, s{S_T + 3}")
        A(f"  s_ashr_i32 s{S_T + 5}, s{S_T + 3}, 31")
        A(f"  s_add_u32 s{sb}, s{sb}, s{S_T + 3}")
        A(f"  s_addc_u32 s{sb + 1}, s{sb + 1}, s{S_T + 5}")

    def loads(i):
        sb = (i % P) * SLOT
        xb = f"s[{S_XB}:{S_XB + 1}]" if "x" not in KNOCK else f"s[{S_X}:{S_X + 1}]"
        wb = f"s[{S_WB}:{S_WB + 1}]" if "w" not in KNOCK else f"s[{S_W}:{S_W + 1}]"
        for u in range(xpw):
            for j in range(2):
                A(f"  s_add_u32 m0, s{S_LB}, {sb + 2048 * u + 1024 * j}")
                A("  s_nop 0")
                A(f"  global_load_lds_dwordx4 v{W_XD + 2 * u + j}, {xb}")
        for u in range(wpw):
            for j in range(2):
                A(f"  s_add_u32 m0, s{S_EXEC}, {sb + 2048 * u + 1024 * j}")
                A("  s_nop 0")
                A(f"  global_load_lds_dwordx4 v{W_WD + 2 * u + j}, {wb}")
        for t in range(mt):
            A(f"  global_load_dword v{xscale(i, t)}, v{W_XSO + t}, s[{S_XSB}:{S_XSB + 1}]")
        A(f"  s_add_u32 s{S_CB}, s{S_CB}, 1")
        A(f"  s_cmp_eq_u32 s{S_CB}, {nb}")
        A(f"  s_cselect_b32 s{S_CB}, 0, s{S_CB}")
        for sbp, step in ((S_XB, 128), (S_WB, 128), (S_XSB, 4)):
            A(f"  s_cmp_eq_u32 s{S_CB}, 0")
            advance(sbp, step)

    for i in range(P - 1 if "loop" not in KNOCK else 0):
        loads(i)
    A("  s_waitcnt lgkmcnt(0)")                                   # the w scales
    for i in range(nb if "loop" not in KNOCK else 0):
        later = min(P - 2, nb - 1 - i)
        A(f"  s_waitcnt vmcnt({later * lpb})")
        A("  s_barrier")                                         # every wave's part of block i; block i - 1 read
        if i + P - 1 < nb:
            loads(i + P - 1)                 # into block i - 1's slot
        sl = i % P
        for t in range(mt):
            for k in range(2):
                A(f"  ds_read_b128 v[{W_OPX + 8 * t + 4 * k}:{W_OPX + 8 * t + 4 * k + 3}], v{W_SLX + 2 * sl + k} "
                  f"offset:{2048 * t}")
        for cc in range(nt):
            for k in range(2):
                A(f"  ds_read_b128 v[{W_OPW + 8 * cc + 4 * k}:{W_OPW + 8 * cc + 4 * k + 3}], v{W_SLW + 2 * sl + k} "
                  f"offset:{2048 * cc}")
        A("  s_waitcnt lgkmcnt(0)")
        for cc in range(nt):
            for t in range(mt):
                d = W_D + 4 * (cc * mt + t)
                if "mfma" in KNOCK:
                    for k in range(4):
                        A(f"  v_mov_b32 v{d + k}, v{W_OPX + 8 * t + k}")
                    continue
                A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{d}:{d + 3}], v[{W_OPW + 8 * cc}:{W_OPW + 8 * cc + 7}], "
                  f"v[{W_OPX + 8 * t}:{W_OPX + 8 * t + 7}], 0")
        nops(12)
        for t in range(mt if "fma" not in KNOCK else 0):
            A(f"  s_waitcnt vmcnt({min(P - 2, nb - 1 - i) * lpb + (lpb if i + P - 1 < nb else 0)})")
            A(f"  v_mul_f32 v{V_T + 6}, s{S_WSV + i}, v{xscale(i, t)}")
            for cc in range(nt):
                d = W_D + 4 * (cc * mt + t)
                for k in range(4):
                    A(f"  v_fmac_f32 v{W_ACC + 4 * (cc * mt + t) + k}, v{d + k}, v{V_T + 6}")
    A("  s_waitcnt vmcnt(0)")
    # out[tok0 + 16 t + r][col0 + 16 cc + 4 q ..]
    A(f"  s_and_b32 s{S_T + 4}, s{S_WAVE}, 1")
    A(f"  s_lshr_b32 s{S_T + 5}, s{S_WAVE}, 1")
    A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 4}, {16 * mt}")
    A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_M0}")
    A(f"  s_mul_i32 s{S_T + 7}, s{S_T + 5}, {16 * nt}")
    A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, s{S_N0}")
    for s_ in range(mt * nt):
        cc, t = s_ // mt, s_ % mt
        acc = W_ACC + 4 * s_
        A(f"  v_add_u32 v{V_T + 6}, s{S_T + 6}, v{V_R}")
        if t:
            A(f"  v_add_u32 v{V_T + 6}, {16 * t}, v{V_T + 6}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T + 6}")
        A(f"  v_lshl_add_u32 v{V_T + 7}, v{V_Q}, 2, s{S_T + 7}")
        if cc:
            A(f"  v_add_u32 v{V_T + 7}, {16 * cc}, v{V_T + 7}")
        A(f"  v_cmp_gt_u32 s[{S_T}:{S_T + 1}], s{S_N}, v{V_T + 7}")
        A(f"  s_and_b64 vcc, vcc, s[{S_T}:{S_T + 1}]")
        A(f"  s_and_saveexec_b64 s[{S_T + 2}:{S_T + 3}], vcc")
        A(f"  v_mul_lo_u32 v{V_T + 6}, v{V_T + 6}, s{S_ORS}")
        A(f"  v_lshl_add_u32 v{V_T + 6}, v{V_T + 7}, 1, v{V_T + 6}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{acc}, v{acc + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 3}, v{acc + 2}, v{acc + 3}")
        A(f"  global_store_dwordx2 v{V_T + 6}, v[{V_T + 2}:{V_T + 3}], s[{S_OUT}:{S_OUT + 1}]")
        A(f"  s_mov_b64 exec, s[{S_T + 2}:{S_T + 3}]")
    A(".Lend:")
    A("  s_endpgm")
    assert NVW <= 256
    return name, kernel_source(name, c, KA, lds=P * SLOT, vgprs=NVW, agprs=0, sgprs=S_CB + 4, block=256)


_k = {}


def _key(kb, mt, nt, mg, wt, xq):
    return (kb, mt, nt, mg, wt, xq, KNOCK, os.environ.get("DPG_P"))


def kernel(kb, mt, nt, mg, wt=False, xq=False):
    key = _key(kb, mt, nt, mg, wt, xq)
    if key not in _k:
        name, src = source_wt(kb, mt, nt, mg) if wt else source(kb, mt, nt, mg, xq)
        _k[key] = Kernel(name, src, KA)
    return _k[key]


FRAG = False


def supported(M, N, K):
    """pre-quantized x (gemm)"""
    return 1 <= M <= MAXM and N % 16 == 0 and K % 512 == 0 and K // 128 <= 64


def supported_q(M, N, K):
    """bf16 x, the quant inside (gemm_q)"""
    return 1 <= M <= MAXM_Q and supported(M, N, K)


def _launch(x, w, ws, out, xs, M, N, K, xq):
    mt, nt, mg, wt = plan(M, N, K, xq)
    ntl = -(-N // ((32 if wt else 16) * nt))
    grid = 8 * mg * -(-ntl // 8)
    kernel(K // 128, mt, nt, mg, wt, xq)(grid, 256, x=x, w=w, ws=ws, out=out, xs=xs if xs is not None else x, m=M, n=N,
                                     kb=K // 128, wpitch=w.stride(0), x_rs=x.stride(0) * x.element_size(),
                                     o_rs=out.stride(0) * 2, ntl=ntl, wsrs=ws.stride(0),
                                     xs_rs=xs.stride(0) if xs is not None else 0)
    return out


def gemm_q(x, w, ws, out=None):
    """bf16 x [M, K] (rows contiguous), fp8 w [N, >= K] (row pitch any), fp32 ws [ceil(N / 128), K / 128] -> bf16 [M, N]"""
    import torch

    M, K = x.shape
    N = w.shape[0]
    assert supported_q(M, N, K) and x.dtype == torch.bfloat16 and x.stride(1) == 1 and w.stride(1) == 1
    assert ws.dtype == torch.float32 and ws.stride(1) == 1 and ws.shape[1] >= K // 128
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    return _launch(x, w, ws, out, None, M, N, K, False)


def gemm(x, w, xs, ws, out=None):
    """fp8 x [M, K] + fp32 xs [M, K / 128] (row-major, any row stride) -> bf16 [M, N]"""
    import torch

    M, K = x.shape
    N = w.shape[0]
    assert supported(M, N, K) and x.element_size() == 1 and x.stride(1) == 1 and w.stride(1) == 1
    assert xs.dtype == torch.float32 and xs.stride(1) == 1 and xs.shape[0] >= M and xs.shape[1] >= K // 128
    assert ws.dtype == torch.float32 and ws.stride(1) == 1 and ws.shape[1] >= K // 128
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    return _launch(x, w, ws, out, xs, M, N, K, True)


def prepare(N, K, xq=False):
    """build every variant the planner picks for this shape (outside graph capture)"""
    for M in range(1, (MAXM if xq else MAXM_Q) + 1):
        kernel(K // 128, *plan(M, N, K, xq), xq=xq)


def ready(M, N, K, xq=False):
    return _key(K // 128, *plan(M, N, K, xq), xq) in _k


def preferred(M, N, K):
    """pre-quantized x above 64 rows: ours where it beats or ties aiter's tuned CK (cold weights, aiter with the
    plugin's table): the K 6144 shape (qkv_a: 11.6-17.8 vs 19.7-20.2 µs) at every row count, the rest up to 128 rows
    (above, CK's large-tile kernels tie or win: QREP's q_b over 64 heads, o_proj, wq_b)"""
    return K >= 6144 or M <= 128
