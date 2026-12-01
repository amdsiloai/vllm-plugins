"""The decode FP8 linears as a GEMV, gfx950 asm (asm/kmod). A drop-in for aiter's
`gemm_a8w8_blockscale(x, w, x_scale, w_scale, [128, 128], output_dtype=bf16)` at small M (<= 32):

    out[m, n] = sum_kb x_scale[m, kb] * w_scale[n / 128, kb] * sum_{k in kb} x[m, k] * w[n, k]   (kb: 128-wide)

x fp8 [M, K] (row-major), x_scale fp32 [M, K / 128]; w fp8 [N, K] with row pitch `wpitch` bytes (vLLM pads rows:
K + 256), w_scale fp32 [ceil(N / 128), K / 128]; out bf16 [M, N].

Grid: N / 16 CTAs of NW waves; CTA b owns output columns n0 = 16 b .. + 15; wave w the K blocks [w KBS, (w + 1) KBS)
(KBS = KB / NW, a compile-time constant). Per K block one `v_mfma_f32_16x16x128_f8f6f4` per 16-token tile (MT <= 2):
A = w (lane l: row n0 + l % 16, bytes 16 (l / 16) and 64 + 16 (l / 16) of the block: one wave instruction reads 64
contiguous bytes of each of 16 rows), B = x (lane l: token l % 16 (+ 16 mt), same K bytes), D lane l: token l % 16,
rows n0 + 4 (l / 16) + i; then acc += D x (x_scale[token, kb] x w_scale[n0 / 128, kb]) in fp32. Every load of the
wave is issued up front (<= 6 K blocks: the whole matrix in flight GPU-wide). Tokens >= M read row M - 1 (never
stored). The NW partials meet in LDS; wave 0 sums them in slice order (deterministic), bf16, stores tokens < M.

v1: correctness first (conservative s_nop after the MFMAs).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("x", "ptr"), ("xs", "ptr"), ("w", "ptr"), ("ws", "ptr"), ("out", "ptr"),
           ("m", "u32"), ("n", "u32"), ("kb", "u32"), ("wpitch", "u32"))
assert KA.off["m"] == 40

NW = 8                                  # waves per CTA = K slices
KNOCK = frozenset(x for x in os.environ.get("DGEMV_KNOCK", "").split(",") if x)   # timing only: x, w, mfma
MASKX = os.environ.get("DGEMV_MASKX", "1") == "1"   # v1.1: x loads only by the lanes of tokens < M

# SGPRs
S_X, S_XS, S_W, S_WS, S_OUT = 4, 6, 8, 10, 12
S_M, S_N, S_KB, S_WP = 16, 17, 18, 19              # (s_load_dwordx4: 4-aligned)
S_WAVE, S_N0, S_KB0, S_T = 20, 21, 22, 24         # S_T: temps 24..31
S_WSV = 32                                         # 32..: the wave's w_scale values (KBS of them)
# VGPRs
V_TID, V_L, V_L16, V_Q = 0, 1, 2, 3
V_WOFF, V_XOFF = 4, 5                             # this lane's byte offsets: w row + 16 q, x row + 16 q (mt 0)
V_XS = 6                                           # x_scale element offset (token row x KB), mt 0
V_T = (8, 9, 10, 11)                               # V_T[2:4] an even pair (64-bit stores)
V_WOFF2 = 7                                        # NT 2: the second tile's w offset (+ 16 rows)
V_ACC = 12                                         # 12 ..: 4 NT MT accumulators, then D (4 NT MT), then the x_scale
#                                                    values (KBS MT), then w (A: 8 per kb and N tile), x (B)
RED = os.environ.get("DGEMV_RED", "par")           # par: the reduction over all waves (v2.1); w0: wave 0 alone (v1)
FRAG = os.environ.get("DGEMV_FRAG", "0") == "1"   # w in fragment order (frag_w): every w load one contiguous 1 KB
QV = int(os.environ.get("DGEMV_QV", "4"))          # in-kernel quant: 3 (v3: f32 clamp + convert), 4 (v4: abs-bits
#                                                    amax with v_pk_max_u16, v_pk_mul_f32, MODE.FP16_OVFL saturation)


def _map(kbs, mt, nt, q=False):
    """q (v3, mt 1): x arrives bf16, 16 VGPRs per kb (32 values), quantized in place: the B operand is the first 8"""
    n = 4 * nt * mt
    vd = V_ACC + n
    vsa = vd + max(n, 4)
    va = -(-(vsa + kbs * mt) // 8) * 8               # 8-aligned operand blocks
    vb = va + 8 * kbs * nt
    return vd, vsa, va, vb, vb + (16 if q else 8) * kbs * mt


def _regs(kbs, mt, nt, q=False):
    m = _map(kbs, mt, nt, q)
    return m[3], m[4]


def nt_for(kbs, mt, q=False):
    """two N tiles per CTA (x loaded once for both, half the CTAs) when the registers allow"""
    return 2 if _regs(kbs, mt, 2, q)[1] <= 256 else 1


INV448 = "0x3b124925"                               # fp32(1 / 448): aiter's scale = amax x (1 / FP8_MAX)
AMAX_MIN = "0x2edbe6ff"                             # fp32 1e-10: vLLM's amax floor (eps); FLT_MIN / 448 is a
#                                                     denormal, 1 / it inf, an all-zero block NaN


def source(kbs, mt, nt=None, name=None, q=False, epi=None):
    """q (v3): x is bf16 [M, K] (no x_scale): each lane quantizes its 32 values of each 128-block like aiter's
    dynamic per-group quant (amax over the block's 4 lanes, scale = amax x 1/448, x x 1/scale clamped to +-448, RNE
    fp8), the scale kept for the dequant; one launch less per linear (vLLM's separate quant kernel).
    epi (RED "par", mt 1): the CTA's bf16 tile [token 16][16 nt columns] goes to LDS at 1024 nt mt NW (32 nt B a
    token) instead of out, then epi.emit(A, ctx) appends its code (epi.ka / .lds / .vgprs / .sgprs / .name)"""
    assert epi is None or (RED == "par" and mt == 1)
    nt = nt or nt_for(kbs, mt, q)
    assert mt in (1, 2) and nt in (1, 2) and 1 <= kbs <= 12 and (mt == 1 or not q)
    V_D, V_SA, V_A, vb, nv = _map(kbs, mt, nt, q)
    assert nv <= 256, (kbs, mt, nt, nv)
    name = name or (f"dgemv{'q' + str(QV) if q else ''}{'f' if FRAG else ''}_k{kbs}_m{mt}_n{nt}_{RED}" + ("_mx" if MASKX else "")
                     + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    A("  s_load_dwordx8 s[4:11], s[0:1], 0")
    A("  s_load_dwordx2 s[12:13], s[0:1], 32")
    A("  s_load_dwordx4 s[16:19], s[0:1], 40")
    if epi is not None:
        epi.pre(A)                                   # (its loads overlap the GEMV)
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L16}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A(f"  s_lshl_b32 s{S_N0}, s2, {4 + nt - 1}")          # n0 = 16 NT b
    A(f"  s_mul_i32 s{S_KB0}, s{S_WAVE}, {kbs}")
    A("  s_waitcnt lgkmcnt(0)")
    if epi is not None:
        epi.pre2(A)
    if "ex0" in KNOCK:
        A("  s_endpgm")
    if FRAG:   # frag_w: [N / 16][KB][2][lane 64][16 B]: row block n0 / 16 at n0 K bytes, kb at 2 KB, lane at 16 l
        A(f"  s_lshl_b32 s{S_T}, s{S_KB}, 7")                     # K bytes
        A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_N0}")
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_KB0}, 11")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")
        A(f"  v_lshlrev_b32 v{V_WOFF}, 4, v{V_L}")
        A(f"  v_add_u32 v{V_WOFF}, s{S_T}, v{V_WOFF}")
        if nt == 2:
            A(f"  s_lshl_b32 s{S_T + 3}, s{S_KB}, 11")              # 16 rows x K bytes
            A(f"  v_add_u32 v{V_WOFF2}, s{S_T + 3}, v{V_WOFF}")
    else:
        A(f"  v_add_u32 v{V_T[0]}, s{S_N0}, v{V_L16}")
        A(f"  v_mul_lo_u32 v{V_WOFF}, v{V_T[0]}, s{S_WP}")
        A(f"  s_lshl_b32 s{S_T}, s{S_KB0}, 7")
        A(f"  v_add_u32 v{V_WOFF}, s{S_T}, v{V_WOFF}")
        A(f"  v_lshl_add_u32 v{V_WOFF}, v{V_Q}, 4, v{V_WOFF}")
        if nt == 2:
            A(f"  s_lshl_b32 s{S_T + 3}, s{S_WP}, 4")
            A(f"  v_add_u32 v{V_WOFF2}, s{S_T + 3}, v{V_WOFF}")
    A(f"  s_sub_u32 s{S_T + 1}, s{S_M}, 1")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_KB}, {8 if q else 7}")      # x row bytes: K (fp8) or 2 K (bf16)
    if q:
        A(f"  s_lshl_b32 s{S_T}, s{S_KB0}, 8")                    # kb0 x 128 x 2 B
    for tt in range(mt):
        A(f"  v_add_u32 v{V_T[1]}, {16 * tt}, v{V_L16}")
        A(f"  v_min_u32 v{V_T[1]}, s{S_T + 1}, v{V_T[1]}")
        xo, so = (V_XOFF, V_XS) if tt == 0 else (V_T[2], V_T[3])
        A(f"  v_mul_lo_u32 v{xo}, v{V_T[1]}, s{S_T + 2}")
        A(f"  v_add_u32 v{xo}, s{S_T}, v{xo}")
        A(f"  v_lshl_add_u32 v{xo}, v{V_Q}, {5 if q else 4}, v{xo}")   # + 16 q elements
        A(f"  v_mul_lo_u32 v{so}, v{V_T[1]}, s{S_KB}")
        A(f"  v_add_u32 v{so}, s{S_KB0}, v{so}")
        A(f"  v_lshlrev_b32 v{so}, 2, v{so}")
    if MASKX:
        for t in range(mt):
            A(f"  v_add_u32 v{V_T[0]}, {16 * t}, v{V_L16}")
            A(f"  v_cmp_gt_u32 s[{28 + 2 * t}:{29 + 2 * t}], s{S_M}, v{V_T[0]}")
    def wloads(j):
        if FRAG:
            A(f"  s_add_u32 s{S_T + 2}, s{S_W}, {2048 * j}")
            A(f"  s_addc_u32 s{S_T + 3}, s{S_W + 1}, 0")
        for u in range(nt):
            a = V_A + 8 * (j * nt + u)
            wo = V_WOFF if u == 0 else V_WOFF2
            if "w" not in KNOCK or j == 0:
                if FRAG:
                    A(f"  global_load_dwordx4 v[{a}:{a + 3}], v{wo}, s[{S_T + 2}:{S_T + 3}]")
                    A(f"  global_load_dwordx4 v[{a + 4}:{a + 7}], v{wo}, s[{S_T + 2}:{S_T + 3}] offset:1024")
                else:
                    A(f"  global_load_dwordx4 v[{a}:{a + 3}], v{wo}, s[{S_W}:{S_W + 1}] offset:{128 * j}")
                    A(f"  global_load_dwordx4 v[{a + 4}:{a + 7}], v{wo}, s[{S_W}:{S_W + 1}] offset:{128 * j + 64}")

    nw_loads = sum(2 for j in range(kbs) for u in range(nt) if "w" not in KNOCK or j == 0)
    for j in range(kbs):
        if not q:
            wloads(j)
        for t in range(mt):
            b = vb + 8 * (j * mt + t)
            xo, so = (V_XOFF, V_XS) if t == 0 else (V_T[2], V_T[3])
            if MASKX:
                A(f"  s_mov_b64 exec, s[{28 + 2 * t}:{29 + 2 * t}]")
            if q:                     # 32 bf16: elements 16 q .. + 15 and 64 + 16 q .. + 15 of the block
                b = vb + 16 * j
                for c4, off in enumerate((0, 16, 128, 144)):
                    A(f"  global_load_dwordx4 v[{b + 4 * c4}:{b + 4 * c4 + 3}], v{xo}, s[{S_X}:{S_X + 1}] "
                      f"offset:{256 * j + off}")
            else:
                if "x" not in KNOCK or j == 0:
                    A(f"  global_load_dwordx4 v[{b}:{b + 3}], v{xo}, s[{S_X}:{S_X + 1}] offset:{128 * j}")
                    A(f"  global_load_dwordx4 v[{b + 4}:{b + 7}], v{xo}, s[{S_X}:{S_X + 1}] offset:{128 * j + 64}")
                A(f"  global_load_dword v{V_SA + j * mt + t}, v{so}, s[{S_XS}:{S_XS + 1}] offset:{4 * j}")
            if MASKX:
                A("  s_mov_b64 exec, -1")
    if q:                             # the w loads after every x load: the quant runs while they land
        for j in range(kbs):
            wloads(j)
    A(f"  s_lshr_b32 s{S_T}, s{S_N0}, 7")
    A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_KB}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_KB0}")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
    for j in range(kbs):
        A(f"  s_load_dword s{S_WSV + j}, s[{S_WS}:{S_WS + 1}], s{S_T}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, 4")
    if "ex1" in KNOCK:
        A("  s_endpgm")
    nacc = 4 * nt * mt
    for i in range(nacc):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    A(f"  s_waitcnt vmcnt({nw_loads if q else 0}) lgkmcnt(0)")     # q: the x loads (issued first)
    if "ex2" in KNOCK:
        A("  s_endpgm")
    if q and "quant" in KNOCK:
        pass
    elif q and QV == 4:
        # v4: amax from the bf16 bits (abs = bits & 0x7fff7fff, unsigned max = float max for non-negative values;
        # v_pk_max_u16 per half), saturation by MODE.FP16_OVFL instead of the 2 v_med3 per pair
        # (finite > 464 -> +-448, the rest RNE: aiter's clamp to +-448 then RNE)
        tl_, th_, ax, ay = V_T[0], V_T[1], V_T[2], V_T[3]
        iv = V_D                                                # 1 / scale (V_D: free until the MFMAs)
        if "med3" in KNOCK:
            A(f"  v_mov_b32 v{V_D + 2}, 0xc3e00000")
            A(f"  v_mov_b32 v{V_D + 3}, 0x43e00000")
        if "nomode" not in KNOCK:
            A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")
            nops(2)
        for j in range(kbs):
            b = vb + 16 * j
            if "amax3" in KNOCK:
                A(f"  v_mov_b32 v{ax}, 0")
                for d in range(16):
                    A(f"  v_lshlrev_b32 v{tl_}, 16, v{b + d}")
                    A(f"  v_and_b32 v{th_}, 0xffff0000, v{b + d}")
                    A(f"  v_max3_f32 v{ax}, v{ax}, |v{tl_}|, |v{th_}|")
            else:
                A(f"  v_and_b32 v{ax}, 0x7fff7fff, v{b}")
                for d in range(1, 16):
                    A(f"  v_and_b32 v{tl_}, 0x7fff7fff, v{b + d}")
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
            A(f"  v_mul_f32 v{V_SA + j}, {INV448}, v{ax}")
            A(f"  v_rcp_f32 v{ay}, v{V_SA + j}")
            nops(1)
            A(f"  v_fma_f32 v{tl_}, -v{V_SA + j}, v{ay}, 1.0")
            A(f"  v_fma_f32 v{iv}, v{tl_}, v{ay}, v{ay}")
            # fp8 dword e from bf16 dwords 2 e, 2 e + 1: per source dword (lo, hi) x inv, one packing convert
            for e in range(8):
                for h in range(2):
                    src = b + 2 * e + h
                    A(f"  v_lshlrev_b32 v{tl_}, 16, v{src}")
                    A(f"  v_and_b32 v{th_}, 0xffff0000, v{src}")
                    A(f"  v_mul_f32 v{tl_}, v{tl_}, v{iv}")
                    A(f"  v_mul_f32 v{th_}, v{th_}, v{iv}")
                    if "med3" in KNOCK:
                        A(f"  v_med3_f32 v{tl_}, v{tl_}, v{V_D + 2}, v{V_D + 3}")
                        A(f"  v_med3_f32 v{th_}, v{th_}, v{V_D + 2}, v{V_D + 3}")
                    A(f"  v_cvt_pk_fp8_f32 v{b + e}, v{tl_}, v{th_}" + (" op_sel:[0,0,1]" if h else ""))
        if "nomode" not in KNOCK:
            nops(8)
            A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0")
    elif q:
        tl_, th_, ax, ay = V_T[0], V_T[1], V_T[2], V_T[3]
        lo_, hi_ = V_D, V_D + 1                                 # -448 / 448 (VOP3 takes no literals on gfx9)
        A(f"  v_mov_b32 v{lo_}, 0xc3e00000")
        A(f"  v_mov_b32 v{hi_}, 0x43e00000")
        for j in range(kbs):
            b = vb + 16 * j
            # amax over the lane's 32 values (bf16 pairs: lo = d << 16, hi = d & 0xffff0000), then over the 4 lanes
            # holding the block (l, l ^ 16, l ^ 32, l ^ 48)
            A(f"  v_mov_b32 v{ax}, 0")
            for d in range(16):
                A(f"  v_lshlrev_b32 v{tl_}, 16, v{b + d}")
                A(f"  v_and_b32 v{th_}, 0xffff0000, v{b + d}")
                A(f"  v_max3_f32 v{ax}, v{ax}, |v{tl_}|, |v{th_}|")
            for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
                A(f"  v_mov_b32 v{ay}, v{ax}")
                nops(2)
                A(f"  {sw} v{ax}, v{ay}")
                nops(4)
                A(f"  v_max_f32 v{ax}, v{ax}, v{ay}")
            A(f"  v_max_f32 v{ax}, {AMAX_MIN}, v{ax}")           # the floor (an all-zero block: finite 1 / scale)
            A(f"  v_mul_f32 v{V_SA + j}, {INV448}, v{ax}")      # the dequant scale (aiter: amax x 1/448)
            # 1 / scale: rcp + one Newton step
            A(f"  v_rcp_f32 v{ay}, v{V_SA + j}")
            nops(1)
            A(f"  v_fma_f32 v{tl_}, -v{V_SA + j}, v{ay}, 1.0")
            A(f"  v_fma_f32 v{ay}, v{tl_}, v{ay}, v{ay}")
            # in place: fp8 dword e (bytes 0..3 = values 4e .. 4e + 3) from bf16 dwords 2e, 2e + 1
            for e in range(8):
                for h in range(2):
                    src = b + 2 * e + h
                    A(f"  v_lshlrev_b32 v{tl_}, 16, v{src}")
                    A(f"  v_and_b32 v{th_}, 0xffff0000, v{src}")
                    A(f"  v_mul_f32 v{tl_}, v{tl_}, v{ay}")
                    A(f"  v_mul_f32 v{th_}, v{th_}, v{ay}")
                    A(f"  v_med3_f32 v{tl_}, v{tl_}, v{lo_}, v{hi_}")
                    A(f"  v_med3_f32 v{th_}, v{th_}, v{lo_}, v{hi_}")
                    A(f"  v_cvt_pk_fp8_f32 v{b + e}, v{tl_}, v{th_}" + (" op_sel:[0,0,1]" if h else ""))
    if q:
        A("  s_waitcnt vmcnt(0)")                               # now the w loads (every quant variant)
    for j in range(kbs):
        for u in range(nt):
            a = V_A + 8 * (j * nt + u)
            for t in range(mt if "mfma" not in KNOCK else 0):
                b = vb + (16 * j if q else 8 * (j * mt + t))
                d = V_D + 4 * (u * mt + t)
                A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{d}:{d + 3}], v[{a}:{a + 7}], v[{b}:{b + 7}], 0")
        nops(12)
        for t in range(mt):
            A(f"  v_mul_f32 v{V_T[0]}, s{S_WSV + j}, v{V_SA + j * mt + t}")
            for u in range(nt):
                d = V_D + 4 * (u * mt + t)
                acc = V_ACC + 4 * (u * mt + t)
                for i in range(4):
                    A(f"  v_fmac_f32 v{acc + i}, v{d + i}, v{V_T[0]}")
    if "ex3" in KNOCK:
        A("  s_endpgm")
    # partials -> LDS [wave][u][t][lane][4]; barrier
    per = 1024 * nt * mt
    A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, {per}")
    A(f"  v_lshlrev_b32 v{V_T[0]}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T[0]}, s{S_T}, v{V_T[0]}")
    for i in range(nt * mt):
        A(f"  ds_write_b128 v{V_T[0]}, v[{V_ACC + 4 * i}:{V_ACC + 4 * i + 3}] offset:{1024 * i}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    if RED == "par":
        # wave w sums floats [w F / NW, (w + 1) F / NW) of the partials (F = per / 4) over the NW waves in slice
        # order: one float per lane per round (F / NW / 64 rounds = NT MT / 2: lanes < 32 at NT MT 1); float f =
        # (u mt + t) 256 + 4 lane' + i -> token 16 t + lane' % 16, column n0 + 16 u + 4 (lane' / 16) + i
        F = per // 4
        chunk = F // NW
        rounds = -(-chunk // 64)
        for r in range(rounds):
            act = min(64, chunk - 64 * r)
            A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, {chunk}")
            A(f"  s_add_u32 s{S_T}, s{S_T}, {64 * r}")
            A(f"  v_add_u32 v{V_T[1]}, s{S_T}, v{V_L}")                 # f
            if act < 64:
                A(f"  v_cmp_gt_u32 vcc, {act}, v{V_L}")
                A("  s_and_saveexec_b64 s[30:31], vcc")
            A(f"  v_lshlrev_b32 v{V_T[0]}, 2, v{V_T[1]}")
            for w in range(NW):
                A(f"  ds_read_b32 v{V_D + w}, v{V_T[0]} offset:{per * w}")
            A("  s_waitcnt lgkmcnt(0)")
            for w in range(1, NW):
                A(f"  v_add_f32 v{V_D}, v{V_D}, v{V_D + w}")
            # f -> (tile tu = f / 256, lane' = (f / 4) % 64, i = f % 4)
            A(f"  v_lshrrev_b32 v{V_T[2]}, 8, v{V_T[1]}")                # tile index u mt + t
            A(f"  v_lshrrev_b32 v{V_T[3]}, 2, v{V_T[1]}")
            A(f"  v_and_b32 v{V_T[3]}, 63, v{V_T[3]}")                   # lane'
            A(f"  v_and_b32 v{V_T[0]}, 15, v{V_T[3]}")                   # lane' % 16
            if mt == 2:                                                  # token = 16 (tile % 2) + lane' % 16
                A(f"  v_and_b32 v{V_D + 1}, 1, v{V_T[2]}")
                A(f"  v_lshl_add_u32 v{V_T[0]}, v{V_D + 1}, 4, v{V_T[0]}")
            A(f"  v_cmp_gt_u32 s[{S_T}:{S_T + 1}], s{S_M}, v{V_T[0]}")    # token < M
            A(f"  s_and_b64 exec, exec, s[{S_T}:{S_T + 1}]")
            if epi is not None:                                          # LDS tile: token 16 nt + column (local)
                A(f"  v_lshlrev_b32 v{V_T[0]}, {4 + nt - 1}, v{V_T[0]}")
            else:
                A(f"  v_mul_lo_u32 v{V_T[0]}, v{V_T[0]}, s{S_N}")
                A(f"  v_add_u32 v{V_T[0]}, s{S_N0}, v{V_T[0]}")
            if nt == 2:                                                  # + 16 u (u = tile / mt)
                A(f"  v_lshrrev_b32 v{V_D + 1}, {mt - 1}, v{V_T[2]}")
                A(f"  v_lshl_add_u32 v{V_T[0]}, v{V_D + 1}, 4, v{V_T[0]}")
            A(f"  v_lshrrev_b32 v{V_D + 1}, 4, v{V_T[3]}")               # lane' / 16
            A(f"  v_lshl_add_u32 v{V_T[0]}, v{V_D + 1}, 2, v{V_T[0]}")
            A(f"  v_and_b32 v{V_D + 1}, 3, v{V_T[1]}")                   # i
            A(f"  v_add_u32 v{V_T[0]}, v{V_T[0]}, v{V_D + 1}")
            A(f"  v_lshlrev_b32 v{V_T[0]}, 1, v{V_T[0]}")
            A(f"  v_cvt_pk_bf16_f32 v{V_D}, v{V_D}, v{V_D}")
            if epi is not None:
                A(f"  v_add_u32 v{V_T[0]}, {per * NW}, v{V_T[0]}")
                A(f"  ds_write_b16 v{V_T[0]}, v{V_D}")
            else:
                A(f"  global_store_short v{V_T[0]}, v{V_D}, s[{S_OUT}:{S_OUT + 1}]")
            A("  s_mov_b64 exec, -1")
    else:
        A(f"  s_cmp_eq_u32 s{S_WAVE}, 0")
        A("  s_cbranch_scc0 .Lend")
        A(f"  v_lshlrev_b32 v{V_T[0]}, 4, v{V_L}")
        for w in range(1, NW):
            for i in range(nt * mt):
                A(f"  ds_read_b128 v[{V_D + 4 * i}:{V_D + 4 * i + 3}], v{V_T[0]} offset:{per * w + 1024 * i}")
            A("  s_waitcnt lgkmcnt(0)")
            for i in range(nacc):
                A(f"  v_add_f32 v{V_ACC + i}, v{V_ACC + i}, v{V_D + i}")
        for u in range(nt):
            for t in range(mt):
                acc = V_ACC + 4 * (u * mt + t)
                A(f"  v_add_u32 v{V_T[1]}, {16 * t}, v{V_L16}")
                A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T[1]}")
                A("  s_and_saveexec_b64 s[30:31], vcc")
                A(f"  v_mul_lo_u32 v{V_T[1]}, v{V_T[1]}, s{S_N}")
                A(f"  v_add_u32 v{V_T[1]}, s{S_N0}, v{V_T[1]}")
                A(f"  v_add_u32 v{V_T[1]}, {16 * u}, v{V_T[1]}")
                A(f"  v_lshl_add_u32 v{V_T[1]}, v{V_Q}, 2, v{V_T[1]}")
                A(f"  v_lshlrev_b32 v{V_T[1]}, 1, v{V_T[1]}")
                A(f"  v_cvt_pk_bf16_f32 v{V_T[2]}, v{acc}, v{acc + 1}")
                A(f"  v_cvt_pk_bf16_f32 v{V_T[3]}, v{acc + 2}, v{acc + 3}")
                A(f"  global_store_dwordx2 v{V_T[1]}, v[{V_T[2]}:{V_T[3]}], s[{S_OUT}:{S_OUT + 1}]")
                A("  s_mov_b64 exec, -1")
    if epi is not None:
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        epi.emit(A, dict(stg=per * NW, nt=nt, nops=nops))
        return kernel_source(epi.name, c, epi.ka, lds=per * NW + epi.lds, vgprs=max(nv, epi.vgprs), agprs=0,
                             sgprs=max(S_WSV + kbs + 2, epi.sgprs), block=64 * NW)
    A(".Lend:")
    A("  s_endpgm")
    return kernel_source(name, c, KA, lds=1024 * nt * mt * NW, vgprs=nv, agprs=0, sgprs=S_WSV + kbs + 2,
                         block=64 * NW)


_k = {}


def kernel(kbs, mt, nt, q=False):
    if (kbs, mt, nt, q) not in _k:
        src = source(kbs, mt, nt, q=q)
        _k[(kbs, mt, nt, q)] = Kernel(src.split(".globl ")[1].split()[0], src, KA)
    return _k[(kbs, mt, nt, q)]


def frag_w(w):
    """w [N, K] fp8 (any row pitch) -> fragment order [N / 16][K / 128][2][64][16 B] (contiguous, no padding): lane
    l = 16 g + r of load h of K block j reads row 16 nb + r, bytes 128 j + 64 h + 16 g"""
    N, K = w.shape
    return w.contiguous().view(N // 16, 16, K // 128, 2, 4, 16).permute(0, 2, 3, 4, 1, 5).contiguous().view(N, K)


def supported(M, N, K):
    kb = K // 128
    return 0 < M <= 32 and N % 16 == 0 and K % 128 == 0 and kb % NW == 0 and kb // NW <= 12


def gemm(x, w, xs, ws, out=None):
    """aiter's gemm_a8w8_blockscale (block 128 x 128, bf16 out) for M <= 32"""
    import torch

    M, K = x.shape
    N = w.shape[0]
    assert supported(M, N, K), (M, N, K)
    assert x.stride(1) == 1 and x.stride(0) == K and w.stride(1) == 1 and xs.is_contiguous() and ws.is_contiguous()
    assert xs.dtype == torch.float32 and ws.dtype == torch.float32
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    kbs, mt = K // 128 // NW, 1 if M <= 16 else 2
    nt = nt_for(kbs, mt) if N % 32 == 0 and N // 32 >= 128 else 1      # qkv_a's 82 CTAs at NT 2 were slower
    nt = int(os.environ.get("DGEMV_NT", nt)) if N % 32 == 0 else 1
    kernel(kbs, mt, nt)(N // (16 * nt), 64 * NW, x=x, xs=xs, w=w, ws=ws, out=out, m=M, n=N, kb=K // 128, wpitch=w.stride(0))
    return out


def supported_q(M, N, K):
    return supported(M, N, K) and M <= 16 and _regs(K // 128 // NW, 1, 1, True)[1] <= 256


def gemm_q(x, w, ws, out=None):
    """v3: bf16 x [M, K] (M <= 16) quantized in the kernel (vLLM's group quant + aiter's gemm_a8w8_blockscale in one
    launch)"""
    import torch

    M, K = x.shape
    N = w.shape[0]
    assert supported_q(M, N, K), (M, N, K)
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and w.stride(1) == 1 and ws.is_contiguous()
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    kbs = K // 128 // NW
    nt = nt_for(kbs, 1, True) if N % 32 == 0 and N // 32 >= 128 else 1
    nt = int(os.environ.get("DGEMV_NT", nt)) if N % 32 == 0 else 1
    kernel(kbs, 1, nt, True)(N // (16 * nt), 64 * NW, x=x, xs=ws, w=w, ws=ws, out=out, m=M, n=N, kb=K // 128,
                             wpitch=w.stride(0))
    return out
