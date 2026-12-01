"""The decode FP8 block-scale projections of the wide shapes at 65-512 rows (pre-quantized x), gfx950 asm:

    out[m, n] = sum_kb x_scale[m, kb] w_scale[n / 128, kb] sum_{k in kb} xq[m, k] w[n, k]

dpg's tiles (BM <= 128 tokens) read every weight row once per token group: 3-4 times at 384-512 rows. Here a CTA owns
BN = 16 NT columns over all M tokens (M <= 128 MTW), so each weight row is read once from HBM and only the small fp8
x (M x K bytes, L2-resident) is re-read by the CTAs. 8 waves split the tokens (wave w: token tiles MTW w .. + MTW - 1
of 16) and every wave covers all NT column tiles. K walks in blocks of 128 through a ring of P CTA-shared LDS slots
(x tiles [8 MTW][16 rows][128 B], then w tiles [NT][16 rows][128 B], whole rows gathered straight into LDS by
`global_load_lds_dwordx4`, the 16 B chunks XOR-swizzled as in dpg: LDS [row][chunk ^ row % 8]); wave w gathers its own
x tiles and one 1 KB half of a w tile (waves past 2 NT repeat one: the same bytes to the same place). One barrier a
block, which also frees the slot read a block earlier for the next gather. Per block: `ds_read_b128` operands (lane
r = l % 16, q = l / 16: row r's chunks q, q + 4; A = w rows, B = x tokens), NT MTW `v_mfma_f32_16x16x128_f8f6f4` into D,
acc += D x_scale w_scale (BN <= 64: one w scale a block). The x scales are loaded once (a token tile's [16][K / 128]
fp32 rows as one contiguous dwordx4 run: lane r + 16 q holds token r's blocks q K / 512 ..; a scattered dword load a
block costs as much CU address-path time as the x gathers) and handed to each lane per block by `ds_bpermute`.
Tokens >= M read row M - 1 and are never stored; columns >= N read row N - 1.
"""

import os

from ...asm.kmod import KArgs, Kernel, kernel_source
from .dpg import KA as _KA

KA = KArgs(*_KA.args, ("x_bs", "u32"))         # dpg's arguments + x's K-block stride (bytes: 128 row-major; a
#                                                 K-block-major x was no faster)
assert KA.off["x_bs"] == 76 and KA.size == 80     # (s23: loaded with s[20:23])

KNOCK = frozenset(x for x in os.environ.get("DBM_KNOCK", "").split(",") if x)   # timing only: mfma, fma, x, w,
# lds (no operand reads), dmax / dmaw (no x / w gathers), bar (no barrier), noswz (x gathers unswizzled: wrong results),
# store (no output)
LDSMAX = 160 * 1024
NW = 8                                             # waves a CTA
MAXM = 16 * NW * 4

S_X, S_W, S_WS, S_OUT, S_XSP = 4, 6, 8, 10, 12
S_M, S_N, S_KB, S_WP, S_XRS, S_ORS, S_NTL, S_WSRS, S_XSRS = 14, 15, 16, 17, 18, 19, 20, 21, 22
S_XBS, S_WAVE, S_N0, S_MM1, S_NM1 = 23, 25, 26, 27, 28
S_T = 30                                           # 30..37
S_XB, S_WB = 38, 40                                # pairs: x / w of the block being loaded
S_WSV = 44                                         # the w scales, one a block
V_TID, V_L, V_R, V_Q = 0, 1, 2, 3
V_T = 4                                            # 4..11


def ring(mtw, nt):
    """(LDS bytes a slot, slots)"""
    slot = 2048 * (NW * mtw + nt)
    return slot, min(3, LDSMAX // slot)


def source(kb, mtw, nt):
    assert mtw in (1, 2, 3, 4) and nt in (1, 2, 4) and S_WSV + kb <= 100 and kb % 16 == 0
    nb = kb
    SLOT, P = ring(mtw, nt)
    P = min(P, nb)
    assert P >= 2
    XR = NW * mtw * 2048                            # the w region's offset in a slot
    lpb = (2 * mtw if "dmax" not in KNOCK else 0) + (1 if "dmaw" not in KNOCK else 0)   # a wave's loads a block
    KQ = kb // 4                                    # x scale dwords a lane holds per token tile
    name = f"dbm_k{kb}_m{mtw}_n{nt}_p{P}" + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    # VGPRs
    W_XD = 12                                       # 2 MTW x gather lane offsets
    W_WD = W_XD + 2 * mtw                           # 1 w gather lane offset
    W_SLX = W_WD + 1                                # 2 P: operand addresses (x) per slot
    W_SLW = W_SLX + 2 * P                           # 2 P: (w)
    W_BPA = W_SLW + 2 * P                           # 4: ds_bpermute addresses (lane r + 16 q, q < 4)
    W_XSV = W_BPA + 4                               # MTW: this block's x scale per tile
    W_XS = (W_XSV + mtw + 3) // 4 * 4               # MTW KQ: the x scales (lane r + 16 q: blocks q KQ ..)
    W_OPX = W_XS + mtw * KQ                         # 8 MTW
    W_OPW = W_OPX + 8 * mtw                         # 8 NT
    W_D = W_OPW + 8 * nt                            # 4 NT MTW
    W_ACC = W_D + 4 * nt * mtw                      # 4 NT MTW
    NV = W_ACC + 4 * nt * mtw
    assert NV <= 256, NV
    S_CB = S_WSV + nb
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
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A(f"  s_mul_i32 s{S_N0}, s2, {16 * nt}")                         # the CTA's first column
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s2, s{S_NTL}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_sub_u32 s{S_MM1}, s{S_M}, 1")
    A(f"  s_sub_u32 s{S_NM1}, s{S_N}, 1")
    # gather lanes: row 8 j + l / 8 of a tile, chunk (l % 8) ^ (l / 8)
    A(f"  v_lshrrev_b32 v{V_T + 1}, 3, v{V_L}")
    A(f"  v_and_b32 v{V_T + 2}, 7, v{V_L}")
    A(f"  v_and_b32 v{V_T + 6}, 7, v{V_L}")                          # (noswz: the unswizzled chunk)
    A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T + 1}")
    A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, {16 * mtw}")                  # the wave's first token
    for t in range(mtw):
        for j in range(2):
            A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T + 1}")
            if 16 * t + 8 * j:
                A(f"  v_add_u32 v{V_T}, {16 * t + 8 * j}, v{V_T}")
            A(f"  v_min_u32 v{V_T}, s{S_MM1}, v{V_T}")
            A(f"  v_mul_lo_u32 v{W_XD + 2 * t + j}, v{V_T}, s{S_XRS}")
            A(f"  v_lshl_add_u32 v{W_XD + 2 * t + j}, v{V_T + 2 if 'noswz' not in KNOCK else V_T + 6}, 4, "
              f"v{W_XD + 2 * t + j}")
    # the w half this wave gathers: g = w % 2 NT: tile g / 2, rows 8 (g % 2) ..
    A(f"  s_and_b32 s{S_T + 1}, s{S_WAVE}, {2 * nt - 1}")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 1}, 3")                     # 8 g = 16 (g / 2) + 8 (g % 2)
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_N0}")
    A(f"  v_add_u32 v{V_T}, s{S_T + 2}, v{V_T + 1}")
    A(f"  v_min_u32 v{V_T}, s{S_NM1}, v{V_T}")
    A(f"  v_mul_lo_u32 v{W_WD}, v{V_T}, s{S_WP}")
    A(f"  v_lshl_add_u32 v{W_WD}, v{V_T + 2}, 4, v{W_WD}")
    A(f"  s_lshl_b32 s{S_T + 3}, s{S_T + 1}, 10")
    A(f"  s_add_u32 s{S_T + 3}, s{S_T + 3}, {XR}")                   # its LDS offset in a slot (1 KB halves)
    A(f"  s_mul_i32 s{S_T + 4}, s{S_WAVE}, {2048 * mtw}")            # the wave's x tiles in a slot
    # x scales, once: token 16 t + r of the wave, blocks q KQ .. q KQ + KQ - 1 (dwordx4 runs)
    A(f"  v_mul_u32_u24 v{V_T + 5}, {4 * KQ}, v{V_Q}")
    for t in range(mtw):
        A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_R}")
        if t:
            A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_T}")
        A(f"  v_min_u32 v{V_T}, s{S_MM1}, v{V_T}")
        A(f"  v_mul_lo_u32 v{V_T + 3}, v{V_T}, s{S_XSRS}")
        A(f"  v_lshl_add_u32 v{V_T + 3}, v{V_T + 3}, 2, v{V_T + 5}")
        for g in range(KQ // 4):
            A(f"  global_load_dwordx4 v[{W_XS + KQ * t + 4 * g}:{W_XS + KQ * t + 4 * g + 3}], v{V_T + 3}, "
              f"s[{S_XSP}:{S_XSP + 1}] offset:{16 * g}")
    A(f"  v_lshlrev_b32 v{W_BPA}, 2, v{V_R}")                        # bpermute addresses: lane r + 16 q
    for q in range(1, 4):
        A(f"  v_add_u32 v{W_BPA + q}, {64 * q}, v{W_BPA}")
    # operand reads: row r, chunks q, q + 4 (swizzled)
    A(f"  v_and_b32 v{V_T}, 7, v{V_R}")
    A(f"  v_lshlrev_b32 v{V_T + 1}, 7, v{V_R}")
    for k, add in enumerate((0, 4)):
        A(f"  v_add_u32 v{V_T + 2}, {add}, v{V_Q}")
        A(f"  v_xor_b32 v{V_T + 2}, v{V_T + 2}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_T + 3 + k}, v{V_T + 2}, 4, v{V_T + 1}")
    for sl in range(P):
        for k in range(2):
            A(f"  v_add_u32 v{W_SLX + 2 * sl + k}, s{S_T + 4}, v{V_T + 3 + k}")
            A(f"  v_add_u32 v{W_SLX + 2 * sl + k}, {sl * SLOT}, v{W_SLX + 2 * sl + k}")
            A(f"  v_add_u32 v{W_SLW + 2 * sl + k}, {sl * SLOT + XR}, v{V_T + 3 + k}")
    # w scales: ws[col0 / 128][i]
    A(f"  s_lshr_b32 s{S_T + 5}, s{S_N0}, 7")
    A(f"  s_mul_i32 s{S_T + 5}, s{S_T + 5}, s{S_WSRS}")
    A(f"  s_lshl_b32 s{S_T + 5}, s{S_T + 5}, 2")
    for i in range(nb):
        A(f"  s_add_u32 s{S_T + 6}, s{S_T + 5}, {4 * i}")
        A(f"  s_load_dword s{S_WSV + i}, s[{S_WS}:{S_WS + 1}], s{S_T + 6}")
    A(f"  s_mov_b64 s[{S_XB}:{S_XB + 1}], s[{S_X}:{S_X + 1}]")
    A(f"  s_mov_b64 s[{S_WB}:{S_WB + 1}], s[{S_W}:{S_W + 1}]")
    for i in range(4 * nt * mtw):
        A(f"  v_mov_b32 v{W_ACC + i}, 0")

    def loads(i):
        """block i's gathers into its slot, then the pointer advances"""
        out = []
        sb = (i % P) * SLOT
        xb = f"s[{S_XB}:{S_XB + 1}]" if "x" not in KNOCK else f"s[{S_X}:{S_X + 1}]"
        wb = f"s[{S_WB}:{S_WB + 1}]" if "w" not in KNOCK else f"s[{S_W}:{S_W + 1}]"
        if "dmaw" not in KNOCK:
            out.append([f"  s_add_u32 m0, s{S_T + 3}, {sb}", "  s_nop 0", f"  global_load_lds_dwordx4 v{W_WD}, {wb}"])
        for t in range(mtw if "dmax" not in KNOCK else 0):
            for j in range(2):
                out.append([f"  s_add_u32 m0, s{S_T + 4}, {sb + 2048 * t + 1024 * j}", "  s_nop 0",
                            f"  global_load_lds_dwordx4 v{W_XD + 2 * t + j}, {xb}"])
        adv = []
        for sbp, step in ((S_XB, f"s{S_XBS}"), (S_WB, 128)):
            adv += [f"  s_add_u32 s{sbp}, s{sbp}, {step}", f"  s_addc_u32 s{sbp + 1}, s{sbp + 1}, 0"]
        for ins in [i for g in out for i in g] + adv:
            A(ins)

    A("  s_waitcnt vmcnt(0)")                                     # the x scales
    for i in range(P - 1):
        loads(i)
    A("  s_waitcnt lgkmcnt(0)")                                   # the w scales
    for i in range(nb):
        later = min(P - 2, nb - 1 - i)
        A(f"  s_waitcnt vmcnt({later * lpb})")
        if "bar" not in KNOCK:
            A("  s_barrier")                                         # every wave's part of block i; block i - 1 read
        if i + P - 1 < nb:
            loads(i + P - 1)                                     # into block i - 1's slot (issued between the
        sl = i % P                                               # MFMAs: slower, the issue stalls the MFMA waves)
        for t in range(mtw if "lds" not in KNOCK else 0):
            for k in range(2):
                A(f"  ds_read_b128 v[{W_OPX + 8 * t + 4 * k}:{W_OPX + 8 * t + 4 * k + 3}], v{W_SLX + 2 * sl + k} "
                  f"offset:{2048 * t}")
        for cc in range(nt if "lds" not in KNOCK else 0):
            for k in range(2):
                A(f"  ds_read_b128 v[{W_OPW + 8 * cc + 4 * k}:{W_OPW + 8 * cc + 4 * k + 3}], v{W_SLW + 2 * sl + k} "
                  f"offset:{2048 * cc}")
        for t in range(mtw):                                     # token r's scale of block i, from lane r + 16 q
            A(f"  ds_bpermute_b32 v{W_XSV + t}, v{W_BPA + i // KQ}, v{W_XS + KQ * t + i % KQ}")
        A("  s_waitcnt lgkmcnt(0)")
        for cc in range(nt):
            for t in range(mtw):
                d = W_D + 4 * (cc * mtw + t)
                if "mfma" in KNOCK:
                    for k in range(4):
                        A(f"  v_mov_b32 v{d + k}, v{W_OPX + 8 * t + k}")
                else:
                    A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{d}:{d + 3}], v[{W_OPW + 8 * cc}:{W_OPW + 8 * cc + 7}], "
                      f"v[{W_OPX + 8 * t}:{W_OPX + 8 * t + 7}], 0")
        nops(12)
        for t in range(mtw if "fma" not in KNOCK else 0):
            A(f"  v_mul_f32 v{V_T + 6}, s{S_WSV + i}, v{W_XSV + t}")
            for cc in range(nt):
                d = W_D + 4 * (cc * mtw + t)
                for k in range(4):
                    A(f"  v_fmac_f32 v{W_ACC + 4 * (cc * mtw + t) + k}, v{d + k}, v{V_T + 6}")
    A("  s_waitcnt vmcnt(0)")
    # out[tok0 + 16 t + r][col0 + 16 cc + 4 q ..]
    A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, {16 * mtw}")
    for s_ in range(mtw * nt):
        cc, t = s_ // mtw, s_ % mtw
        acc = W_ACC + 4 * s_
        A(f"  v_add_u32 v{V_T + 6}, s{S_T}, v{V_R}")
        if t:
            A(f"  v_add_u32 v{V_T + 6}, {16 * t}, v{V_T + 6}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T + 6}")
        A(f"  v_lshl_add_u32 v{V_T + 7}, v{V_Q}, 2, s{S_N0}")
        if cc:
            A(f"  v_add_u32 v{V_T + 7}, {16 * cc}, v{V_T + 7}")
        A(f"  v_cmp_gt_u32 s[{S_T + 2}:{S_T + 3}], s{S_N}, v{V_T + 7}")
        A(f"  s_and_b64 vcc, vcc, s[{S_T + 2}:{S_T + 3}]")
        A(f"  s_and_saveexec_b64 s[{S_T + 4}:{S_T + 5}], vcc")
        A(f"  v_mul_lo_u32 v{V_T + 6}, v{V_T + 6}, s{S_ORS}")
        A(f"  v_lshl_add_u32 v{V_T + 6}, v{V_T + 7}, 1, v{V_T + 6}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{acc}, v{acc + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 3}, v{acc + 2}, v{acc + 3}")
        if "store" not in KNOCK:
            A(f"  global_store_dwordx2 v{V_T + 6}, v[{V_T + 2}:{V_T + 3}], s[{S_OUT}:{S_OUT + 1}]")
        A(f"  s_mov_b64 exec, s[{S_T + 4}:{S_T + 5}]")
    A(".Lend:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=P * SLOT, vgprs=NV, agprs=0, sgprs=S_CB + 4, block=64 * NW)


_k = {}


def kernel(kb, mtw, nt):
    key = (kb, mtw, nt, KNOCK)
    if key not in _k:
        name, src = source(kb, mtw, nt)
        _k[key] = Kernel(name, src, KA)
    return _k[key]


def plan(M, N, K):
    """(MTW, NT): token tiles a wave by rows; NT = 4 (BN 64) when that still gives >= 192 CTAs, else narrower"""
    if os.environ.get("DBM_PLAN"):                 # timing only: "MTW,NT"
        return tuple(map(int, os.environ["DBM_PLAN"].split(",")))
    mtw = -(-M // (16 * NW))
    for nt in (4, 2, 1):
        if -(-N // (16 * nt)) >= 192:
            return mtw, nt
    return mtw, 1


def supported(M, N, K):
    return 1 <= M <= MAXM and N % 16 == 0 and K % 128 == 0 and S_WSV + K // 128 <= 100


def gemm(x, w, xs, ws, out=None):
    """fp8 x [M, K] + fp32 xs [M, K / 128] (row-major, any row stride), fp8 w [N, >= K] (row pitch any), fp32 ws
    [ceil(N / 128), K / 128] -> bf16 [M, N] (as dpg.gemm)"""
    import torch

    M, K = x.shape
    N = w.shape[0]
    assert supported(M, N, K) and x.element_size() == 1 and x.stride(1) == 1 and w.stride(1) == 1
    assert xs.dtype == torch.float32 and xs.stride(1) == 1 and xs.shape[0] >= M and xs.shape[1] >= K // 128
    assert ws.dtype == torch.float32 and ws.stride(1) == 1 and ws.shape[1] >= K // 128
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    mtw, nt = plan(M, N, K)
    ntl = -(-N // (16 * nt))
    kernel(K // 128, mtw, nt)(ntl, 64 * NW, x=x, w=w, ws=ws, out=out, xs=xs, m=M, n=N, kb=K // 128,
                              wpitch=w.stride(0), x_rs=x.stride(0), o_rs=out.stride(0) * 2, ntl=ntl,
                              wsrs=ws.stride(0), xs_rs=xs.stride(0), x_bs=128)
    return out


def ready(M, N, K):
    return (K // 128, *plan(M, N, K), KNOCK) in _k


def prepare(N, K, rows=(65, 512)):
    """the variants for rows[0] .. rows[1] (outside graph capture)"""
    for p in sorted({plan(m, N, K) for m in range(rows[0], rows[1] + 1)}):
        kernel(K // 128, *p)
