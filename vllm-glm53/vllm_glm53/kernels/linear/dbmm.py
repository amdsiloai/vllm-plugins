"""The MLA absorption matmuls of decode, per head, as batched GEMVs (gfx950 asm, kmod), replacing vLLM's bf16
`torch.bmm` (hipBLASLt, ~8.7 µs per call profiled, 156 per step) in `_compute_ql_nope` / `_compute_uv_out`:

  uk: ql[m, h, l] = sum_p q[m, h, p] W_UK[l, h, p]        p < 192, l < 512; W_UK = vLLM's bf16 [L, N, P + V] view
  uv: o[m, h, v]  = sum_l x[m, h, l] W[h 448 + 192 + v, l] l < 512, v < 256; W = kv_b_proj's FP8 rows ([N 448, L], 128 x
      128 fp32 block scales ws): converted to bf16 in registers (exact), the block scale on each 128-K partial in fp32;
      vLLM's bf16 W_UV is the same weight dequantized and rounded to bf16, so this is at least as exact

One wave per 16 output rows of a head (no split-K: K is 192 / 512); the tokens (<= 16 per tile, MT tiles) are the MFMA
B side, `v_mfma_f32_16x16x32_bf16` (A = 16 weight rows x 32 K, D lane l: token l % 16, rows 4 (l / 16) + i).
K order is free in a dot product: lane group q (= l / 16) takes a contiguous K run (uk: p in [48 q, 48 q + 48);
uv: l in [128 kb + 32 q, + 32) per 128-block), and MFMA j uses elements 8 j .. 8 j + 7 of every lane's run, for the
weights and the activations alike: every load is one contiguous dwordx4 per lane. Tokens >= M read row M - 1 and
aren't stored. CTA = 4 waves = 4 row tiles of one head. G 2 (33-64 tokens): the CTAs come in two token groups (CTA
index bits 0 .. log2 G - 1), rows 32 g .. 32 g + 31 each (the weights read G times, mostly from L2 after the first;
G 4 / 8 for 65-128 / 129-256 rows).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("x", "ptr"), ("w", "ptr"), ("ws", "ptr"), ("out", "ptr"),
           ("m", "u32"), ("x_rs", "u32"), ("x_hs", "u32"), ("w_rs", "u32"), ("w_hs", "u32"), ("o_rs", "u32"),
           ("o_hs", "u32"), ("ws_rs", "u32"))
assert KA.off["m"] == 32

# SGPRs: s[4:11] x, w, ws, out; s[12:19] m, x_rs, x_hs, w_rs, w_hs, o_rs, o_hs, ws_rs
S_X, S_W, S_WS, S_OUT = 4, 6, 8, 10
S_M, S_XRS, S_XHS, S_WRS, S_WHS, S_ORS, S_OHS, S_WSRS = 12, 13, 14, 15, 16, 17, 18, 19
S_WAVE, S_H, S_T, S_X0, S_W0 = 20, 21, 22, 24, 26        # S_X0 / S_W0: s[24:25] / s[26:27] head bases
S_TMP = 28                                               # 28..31
S_SC = 32                                                # uv: the tile's 4 block scales
S_CTA, S_GRP = 38, 39                                    # G 2: the CTA index without the group bit, the group
# VGPRs
V_TID, V_L, V_L16, V_Q, V_T0, V_T1, V_T2, V_T3 = 0, 1, 2, 3, 4, 5, 6, 7
V_ONE = 8                                                # uv: 1.0 (the conversion's scale)
V_ACC = 12                                               # 4 MT
V_D = 20                                                 # 4 MT (uv: the block's partial)
V_W = 32


def source(kind, mt, g=1):
    assert kind in ("uk", "uv") and mt in (1, 2) and g in (1, 2, 4, 8) and (g == 1 or mt == 2)
    nkb = 6 if kind == "uk" else 4                       # uk: 6 MFMAs over the 48-run; uv: 4 blocks x 4 MFMAs
    wregs = 24 if kind == "uk" else 8                    # uk: 6 dwordx4 (bf16); uv: per block 2 dwordx4 (fp8)
    vw = V_W
    vx = vw + (wregs if kind == "uk" else 8 * nkb)       # uv: all 4 blocks' fp8 rows (8 VGPRs each)
    xregs = 24 if kind == "uk" else 16 * nkb             # uk: 6 dwordx4 per tile; uv: 4 dwordx4 per block per tile
    vcv = vx + xregs * mt                                # uv: one block's converted bf16 weights (16 VGPRs)
    nv = vcv + (16 if kind == "uv" else 0)
    assert nv <= 256, nv
    tiles = 32 if kind == "uk" else 16                   # 16-row tiles per head (512 / 256 rows)
    name = f"dbmm_{kind}_m{mt}" + (f"_g{g}" if g > 1 else "")
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    A("  s_load_dwordx8 s[4:11], s[0:1], 0")
    A("  s_load_dwordx8 s[12:19], s[0:1], 32")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L16}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_Q}, 4, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    cpt = tiles // 4                                     # CTAs per head
    A("  s_waitcnt lgkmcnt(0)")
    if g > 1:                                            # token group: rows 32 g ..; M -= 32 g (none left: done)
        A(f"  s_and_b32 s{S_GRP}, s2, {g - 1}")
        A(f"  s_lshr_b32 s{S_CTA}, s2, {g.bit_length() - 1}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_GRP}, 5")
        A(f"  s_sub_u32 s{S_M}, s{S_M}, s{S_TMP}")
        A(f"  s_cmp_lt_i32 s{S_M}, 1")
        A("  s_cbranch_scc1 .Lend")
        for ptr, rs in ((S_X, S_XRS), (S_OUT, S_ORS)):
            A(f"  s_mul_i32 s{S_TMP + 1}, s{S_TMP}, s{rs}")
            A(f"  s_add_u32 s{ptr}, s{ptr}, s{S_TMP + 1}")
            A(f"  s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0")
    else:
        A(f"  s_mov_b32 s{S_CTA}, s2")
    A(f"  s_lshr_b32 s{S_H}, s{S_CTA}, {cpt.bit_length() - 1}")                 # head
    A(f"  s_and_b32 s{S_T}, s{S_CTA}, {cpt - 1}")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_WAVE}")                           # row tile
    A("  s_waitcnt lgkmcnt(0)")
    # head bases: x + h x_hs, w + h w_hs (uv: the head's v rows start at h 448 + 192: w_hs = 448 rows, + 192 rows)
    for base, ptr, hs in ((S_X0, S_X, S_XHS), (S_W0, S_W, S_WHS)):
        A(f"  s_mul_i32 s{S_TMP}, s{S_H}, s{hs}")
        A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_H}, s{hs}")
        A(f"  s_add_u32 s{base}, s{ptr}, s{S_TMP}")
        A(f"  s_addc_u32 s{base + 1}, s{ptr + 1}, s{S_TMP + 1}")
    if kind == "uv":
        A(f"  s_mul_i32 s{S_TMP}, s{S_WRS}, 192")
        A(f"  s_add_u32 s{S_W0}, s{S_W0}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_W0 + 1}, s{S_W0 + 1}, 0")
    # w: row 16 t + l % 16 of the head; run of lane group q (uk: 96 B at 96 q; uv: 32 B at 32 q per 128-block)
    A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 4")
    A(f"  v_add_u32 v{V_T0}, s{S_TMP}, v{V_L16}")
    A(f"  v_mul_lo_u32 v{V_T0}, v{V_T0}, s{S_WRS}")
    A(f"  v_mul_u32_u24 v{V_T1}, {96 if kind == 'uk' else 32}, v{V_Q}")
    A(f"  v_add_u32 v{V_T0}, v{V_T0}, v{V_T1}")                           # w lane offset
    for j in range(nkb if kind == "uk" else 2 * nkb):
        off = 16 * j if kind == "uk" else 128 * (j // 2) + 16 * (j % 2)
        A(f"  global_load_dwordx4 v[{vw + 4 * j}:{vw + 4 * j + 3}], v{V_T0}, s[{S_W0}:{S_W0 + 1}] offset:{off}")
    # x: token min(16 tt + l % 16, M - 1), run of q (uk: 96 B at 96 q; uv: 64 B at 64 q per 256 B block)
    A(f"  s_sub_u32 s{S_TMP + 2}, s{S_M}, 1")
    for tt in range(mt):
        A(f"  v_add_u32 v{V_T2}, {16 * tt}, v{V_L16}")
        A(f"  v_min_u32 v{V_T2}, s{S_TMP + 2}, v{V_T2}")
        A(f"  v_mul_lo_u32 v{V_T2}, v{V_T2}, s{S_XRS}")
        A(f"  v_mul_u32_u24 v{V_T3}, {96 if kind == 'uk' else 64}, v{V_Q}")
        A(f"  v_add_u32 v{V_T2}, v{V_T2}, v{V_T3}")
        for j in range(nkb if kind == "uk" else 4 * nkb):
            off = 16 * j if kind == "uk" else 256 * (j // 4) + 16 * (j % 4)
            b = vx + xregs * tt + 4 * j
            A(f"  global_load_dwordx4 v[{b}:{b + 3}], v{V_T2}, s[{S_X0}:{S_X0 + 1}] offset:{off}")
    if kind == "uv":                                     # the tile's block scales ws[(h 448 + 192 + 16 t) / 128][kb]
        A(f"  s_mul_i32 s{S_TMP}, s{S_H}, 448")
        A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_T}, 4")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_TMP + 1}")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, 192")
        A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, 7")
        A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, s{S_WSRS}")
        A(f"  s_load_dwordx4 s[{S_SC}:{S_SC + 3}], s[{S_WS}:{S_WS + 1}], s{S_TMP}")
        A(f"  v_mov_b32 v{V_ONE}, 1.0")
    for i in range(4 * mt):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    A("  s_waitcnt vmcnt(0) lgkmcnt(0)")
    if kind == "uk":
        for j in range(nkb):
            for tt in range(mt):
                b = vx + xregs * tt + 4 * j
                acc = V_ACC + 4 * tt
                A(f"  v_mfma_f32_16x16x32_bf16 v[{acc}:{acc + 3}], v[{vw + 4 * j}:{vw + 4 * j + 3}], v[{b}:{b + 3}], "
                  f"v[{acc}:{acc + 3}]")
            nops(8)
        nops(4)
    else:
        for kb in range(nkb):
            # fp8 row bytes of this block: 8 dwords (32 values) -> 16 bf16 VGPRs (exact: scale 1.0)
            for d in range(8):
                src = vw + 8 * kb + d
                A(f"  v_cvt_scalef32_pk_bf16_fp8 v{vcv + 2 * d}, v{src}, v{V_ONE}")
                A(f"  v_cvt_scalef32_pk_bf16_fp8 v{vcv + 2 * d + 1}, v{src}, v{V_ONE} op_sel:[1,0,0]")
            for tt in range(mt):
                d_ = V_D + 4 * tt
                for j in range(4):
                    b = vx + xregs * tt + 16 * kb + 4 * j
                    cin = "0" if j == 0 else f"v[{d_}:{d_ + 3}]"
                    A(f"  v_mfma_f32_16x16x32_bf16 v[{d_}:{d_ + 3}], v[{vcv + 4 * j}:{vcv + 4 * j + 3}], v[{b}:{b + 3}], "
                      f"{cin}")
                    nops(8)
            nops(4)
            for tt in range(mt):
                for i in range(4):
                    A(f"  v_fmac_f32 v{V_ACC + 4 * tt + i}, s{S_SC + kb}, v{V_D + 4 * tt + i}")
    # out[m][h][16 t + 4 q + i], tokens < M
    A(f"  s_mul_i32 s{S_TMP}, s{S_H}, s{S_OHS}")
    A(f"  s_add_u32 s{S_TMP + 2}, s{S_OUT}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_TMP + 3}, s{S_OUT + 1}, 0")
    for tt in range(mt):
        acc = V_ACC + 4 * tt
        A(f"  v_add_u32 v{V_T1}, {16 * tt}, v{V_L16}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T1}")
        A("  s_and_saveexec_b64 s[36:37], vcc")                            # (s[30:31] holds the output base)
        A(f"  v_mul_lo_u32 v{V_T1}, v{V_T1}, s{S_ORS}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 5")                            # 16 t x 2 B
        A(f"  v_add_u32 v{V_T1}, s{S_TMP}, v{V_T1}")
        A(f"  v_lshl_add_u32 v{V_T1}, v{V_Q}, 3, v{V_T1}")               # + 4 q x 2 B
        A(f"  v_cvt_pk_bf16_f32 v{V_T2}, v{acc}, v{acc + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T3}, v{acc + 2}, v{acc + 3}")
        A(f"  global_store_dwordx2 v{V_T1}, v[{V_T2}:{V_T3}], s[{S_TMP + 2}:{S_TMP + 3}]")
        A("  s_mov_b64 exec, -1")
    A(".Lend:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=0, vgprs=nv, agprs=0, sgprs=40, block=256)


_k = {}


def kernel(kind, mt, g=1):
    if (kind, mt, g) not in _k:
        name, src = source(kind, mt, g)
        _k[(kind, mt, g)] = Kernel(name, src, KA)
    return _k[(kind, mt, g)]


def _mtg(M):
    """(tiles, token groups of 32 rows) for M <= 256 rows"""
    return (1, 1) if M <= 16 else (2, 1) if M <= 32 else (2, 2) if M <= 64 else (2, 4) if M <= 128 else (2, 8)


def uk(q, w_uk_t, out=None):
    """q [M, N, >= 192] bf16 (q_b's output: q_nope = q[..., :192]), w_uk_t = vLLM's W_UK_T ([N, P, L] view of the
    bf16 [L, N, P + V] weight) -> ql_nope [N, M, L] bf16 (vLLM's bmm result layout; callers transpose(0, 1))"""
    import torch

    M, N, _ = q.shape
    P, L = w_uk_t.shape[1], w_uk_t.shape[2]
    assert (P, L) == (192, 512) and N <= 64 and M <= 256 and q.stride(2) == 1 and q.dtype == torch.bfloat16
    w = w_uk_t.permute(2, 0, 1)                          # [L, N, P]: P contiguous
    assert w.stride(2) == 1 and w.dtype == torch.bfloat16
    if out is None:
        out = torch.empty((N, M, L), dtype=torch.bfloat16, device=q.device)
    mt, g = _mtg(M)
    e = 2
    kernel("uk", mt, g)(N * 8 * g, 256, x=q, w=w, ws=w, out=out, m=M, x_rs=q.stride(0) * e, x_hs=q.stride(1) * e,
                     w_rs=w.stride(0) * e, w_hs=w.stride(1) * e, o_rs=out.stride(1) * e, o_hs=out.stride(0) * e,
                     ws_rs=0)
    return out


def uv(x, w_fp8, ws, out):
    """x [M, N, 512] bf16 (the attention output), w_fp8 = kv_b_proj's FP8 weight [N 448, 512] (row pitch any),
    ws its fp32 block scales [ceil(N 448 / 128), 4] -> out [M, N, 256] (a view: row / head strides any)"""
    import torch

    M, N, L = x.shape
    assert L == 512 and M <= 256 and x.stride(2) == 1 and x.dtype == torch.bfloat16 and w_fp8.stride(1) == 1
    assert w_fp8.shape == (N * 448, 512) and ws.dtype == torch.float32 and ws.stride(1) == 1 and ws.shape[1] == 4
    assert out.stride(2) == 1 and out.dtype == torch.bfloat16
    mt, g = _mtg(M)
    kernel("uv", mt, g)(N * 4 * g, 256, x=x, w=w_fp8, ws=ws, out=out, m=M, x_rs=x.stride(0) * 2, x_hs=x.stride(1) * 2,
                     w_rs=w_fp8.stride(0), w_hs=448 * w_fp8.stride(0), o_rs=out.stride(0) * 2,
                     o_hs=out.stride(1) * 2, ws_rs=ws.stride(0) * 4)
    return out
