"""Own decode MoE, TP layout, gfx950 asm: MXFP8 activations x vLLM's MXFP4 expert weights (aiter's "sep"
shuffle, read in place) through `v_mfma_scale_f32_16x16x128_f8f6f4`. Rows (tokens) M <= 32 (MT = 1 or 2 column
groups of 16).

    out = dmoe.Moe(...)(x, topk_ids, topk_w)        # x bf16 [M, 6144], ids / weights [M, 9] (8 routed + shared 256)

Pieces:
- prep (torch for now): x -> MXFP8 (E8M0 2^ceil(log2(amax / 448)) per 32), xq [M, 6144] fp8, xs [M][4 g][48 kb] (lane
  (g, t) of K block kb reads one dword, byte kb % 4); the touched experts in ascending id order and, per touched
  expert and token, its pick p = t 9 + slot or -1 (`picks` [ne][32]).
- I = the rank's intermediate slice: 512 at TP4, 256 at TP8 (`set_inter`; ug2 and down take either).
- ug: CTA = (touched expert i, 32-row block jj of the 512-wide intermediate), 8 waves = 8 K slices of 6 x 128;
  per K block 4 MFMAs (gate rows 32 jj + 0..15, + 16..31, up rows 512 + the same) with the tokens as the B side (all
  M tokens: columns of tokens that didn't pick the expert are computed and dropped). Wave sums through LDS in wave
  order; wave 0: h = silu(g) u x the pick's weight, MXFP8 per the block's 32 values (amax over the 4 lane groups),
  h' [P, 512] fp8 + hs [P][4 g][4 kb] (the picks' rows; P = M 9, plus a zero row at P for non-picks).
- down: CTA = 16-row block of the 6144 outputs, 4 waves take the touched experts round robin; per expert 4 MFMAs (w2
  tile x h' of the tokens that picked it, the zero row otherwise), so D[rows, tokens] sums over experts directly (the
  routing weight is inside h'); waves add through LDS in order; bf16 out [M, 6144] (the rank's partial).
Deterministic: fixed expert order, fixed wave order.

Layouts (aiter shuffle_weight(layout=(16, 16)) / shuffle_scale, is_guinterleave=False; dmoe_ref.py checks them):
- w13 [257, 1024, 3072] B: per 16-row block (48 KB) tiles [K / 32][16 rows][16 B]; K block kb (128 values) = tiles
  4 kb .. 4 kb + 3 = 1 KB, lane l = 16 g + r: row r, values 32 (4 kb + g) .. + 31: one contiguous 1 KB per load.
  The fp8 B side (x, h') goes in the standard 16x16x128 layout: lane (g, t) bytes 16 g and 64 + 16 g of the K block
  (fp4 A tiles of 32 contiguous values per lane group pair with it), scale of 32-block g.
- w2 [257, 6144, 256] B: per 16-row block 4 KB, the same tiles.
- scales: the 2-D [E N, K / 32] view stored [N / 32][K / 256][4 g][16 r][2 q][2 p] (row 32 a + 16 p + r, block
  8 b + 4 q + g): lane l's dword at (a (K / 256) + b) 256 + 4 l covers 2 K blocks x 2 row tiles, byte 2 q + p.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

H, I, E, TOPK = 6144, 512, 257, 9     # I: the rank's intermediate slice (512 at TP4, 256 at TP8: set_inter)
KB1, KB2 = H // 128, I // 128          # 48, 4
NW_DN = int(os.environ.get("DMOE_NWDN", "8"))   # down: waves per CTA (experts round robin)


def nw_ug(mt):
    return 8 if mt == 1 else 4
W13_E = 2 * I * H // 2                  # bytes per expert
W2_E = H * I // 2
S13_E = 2 * I * (H // 32)
S2_E = H * (I // 32)


def set_inter(i):
    """the intermediate slice per rank (TP4 512, TP8 256): rebinds the derived constants; before Moe / _kernel"""
    global I, KB2, W13_E, W2_E, S13_E, S2_E
    assert i in (256, 512), i
    if i != I:
        I, KB2 = i, i // 128
        W13_E, W2_E, S13_E, S2_E = 2 * I * H // 2, H * I // 2, 2 * I * (H // 32), H * (I // 32)
        _k.clear()
        _scr.clear()


def _isfx():
    return "" if I == 512 else f"_i{I}"
MAXM = 32
NT_W = os.environ.get("DMOE_NT", "1") == "1"   # ug2 / dn: expert weights by nt loads (c4 ug -3 µs)
KNOCK = frozenset(x for x in os.environ.get("DMOE_KNOCK", "").split(",") if x)

KA_UG = KArgs(("w13", "ptr"), ("s13", "ptr"), ("xq", "ptr"), ("xs", "ptr"), ("elist", "ptr"), ("picks", "ptr"),
              ("tw", "ptr"), ("hq", "ptr"), ("hs", "ptr"), ("m", "u32"), ("tmask", "ptr"))
KA_DN = KArgs(("w2", "ptr"), ("s2", "ptr"), ("hq", "ptr"), ("hs", "ptr"), ("elist", "ptr"), ("picks", "ptr"),
              ("out", "ptr"), ("m", "u32"), ("pad", "u32"), ("tmask", "ptr"), ("nep", "ptr"))
assert KA_UG.off["tmask"] == 80 and KA_DN.off["tmask"] == 64 and KA_DN.off["nep"] == 72


def _nops(A, n):
    for _ in range(n // 8):
        A("  s_nop 7")
    if n % 8:
        A(f"  s_nop {n % 8 - 1}")


def _exec_tokens(A, msk, tg, tmp):
    """exec = the lanes (any g) of the tokens 16 tg .. 16 tg + 15 whose bit is set in SGPR msk"""
    A(f"  s_lshr_b32 s{tmp}, s{msk}, {16 * tg}")
    A(f"  s_and_b32 s{tmp}, s{tmp}, 0xffff")
    A(f"  s_lshl_b32 s{tmp + 1}, s{tmp}, 16")
    A(f"  s_or_b32 s{tmp}, s{tmp}, s{tmp + 1}")
    A(f"  s_mov_b32 exec_lo, s{tmp}")
    A(f"  s_mov_b32 exec_hi, s{tmp}")


def _mfma(A, acc, a, b, cin, sa, sb, sel_a, sel_b, blgp=0):
    A(f"  v_mfma_scale_f32_16x16x128_f8f6f4 {acc}, {a}, {b}, {cin}, v{sa}, v{sb} "
      f"op_sel:[{sel_a & 1},{sel_b & 1},0] op_sel_hi:[{sel_a >> 1},{sel_b >> 1},0] cbsz:4 blgp:{blgp}")


ACT = os.environ.get("DMOE_ACT", "fp8")       # x (gate / up B operand) as MXFP8 or MXFP6 (e2m3: full fp4 MFMA rate)
XROW = H if ACT == "fp8" else H * 3 // 4      # bytes per x row


def source_ug(mt, name=None):
    """CTA b: touched expert i = b / 16, row block jj = b % 16; wave w: K blocks 6 w .. 6 w + 5"""
    assert I == 512, "ug v1: the 512 slice only (ug2 is the generic one)"
    name = name or f"dmoe_ug_m{mt}" + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    nw = nw_ug(mt)                                            # MT 2: 4 waves (512 registers each), K slices of 12
    kbs = KB1 // nw
    nsb = 4                                                   # x scale dwords per column group
    c = []
    A = c.append
    # SGPRs: s[4:19] w13 s13 xq xs elist picks tw hq; s[20:21] hs; s22 m
    S_W13, S_S13, S_XQ, S_XS, S_EL, S_PK, S_TW, S_HQ, S_HS, S_M = 4, 6, 8, 10, 12, 14, 16, 18, 20, 22
    S_WV, S_I, S_JJ, S_E, S_T = 23, 24, 25, 26, 28            # S_T: 28..39 temps
    S_WB, S_SB = 40, 42                                       # 64-bit bases: expert's w13, s13
    S_MSK, S_TM = 44, 46                                      # the expert's token mask; tmask pointer (46:47)
    # VGPRs
    V_TID, V_L, V_R, V_G = 0, 1, 2, 3
    V_T = 4                                                   # 4..11
    V_XO = 12                                                 # MT x offsets
    V_XSO = 14                                                # MT xs offsets
    V_SA = 16                                                 # kbs: A scales (gate kbs / 2, up kbs / 2)
    V_SB = V_SA + kbs                                         # MT x nsb: x scale dwords
    V_ACC = V_SB + nsb * mt                                   # 4 tiles x MT x 4
    V_B = V_ACC + 16 * mt                                     # x operands (fp8): kb j < jv in VGPRs, the rest in
    jv = kbs if mt == 1 else 9                                # AGPRs after the A operands (MT 2: 3 K blocks)
    nv = V_B + jv * mt * 8

    def breg(j, t, n=8):
        if j < jv:
            r = V_B + 8 * (j * mt + t)
            return f"v[{r}:{r + n - 1}]", r
        r = 16 * kbs + 8 * ((j - jv) * mt + t)
        return f"a[{r}:{r + n - 1}]", r
    V_E = nv                                                  # epilogue temps (24)
    nv += 24
    # AGPRs: A operands, kbs x 4 tiles x 4
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx2 s[20:21], s[0:1], 0x40")
    A("  s_load_dword s22, s[0:1], 0x48")
    A(f"  s_load_dwordx2 s[{S_TM}:{S_TM + 1}], s[0:1], 0x50")
    A(f"  v_readfirstlane_b32 s{S_WV}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A(f"  s_lshr_b32 s{S_I}, s2, 4")
    A(f"  s_and_b32 s{S_JJ}, s2, 15")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_lshl_b32 s{S_T}, s{S_I}, 2")
    A(f"  s_load_dword s{S_E}, s[{S_EL}:{S_EL + 1}], s{S_T}")
    A(f"  s_load_dword s{S_MSK}, s[{S_TM}:{S_TM + 1}], s{S_T}")
    # x operands: lane (g, t): xq[min(t, M - 1)][128 kb + 32 g .. + 32]; x scales: xs[t][g][48] dwords
    A(f"  s_sub_u32 s{S_T}, s{S_M}, 1")
    for t in range(mt):
        A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_R}")
        A(f"  v_min_u32 v{V_T}, s{S_T}, v{V_T}")
        A(f"  v_mul_u32_u24 v{V_XO + t}, {H}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_XO + t}, v{V_G}, 4, v{V_XO + t}")
        A(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {kbs * 128}")
        A(f"  v_add_u32 v{V_XO + t}, s{S_T + 1}, v{V_XO + t}")
        A(f"  v_mul_u32_u24 v{V_XSO + t}, {4 * KB1}, v{V_T}")
        A(f"  v_mul_u32_u24 v{V_T + 1}, {KB1}, v{V_G}")
        A(f"  v_add_u32 v{V_XSO + t}, v{V_T + 1}, v{V_XSO + t}")
        A(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {kbs}")
        A(f"  s_and_b32 s{S_T + 1}, s{S_T + 1}, -4")                 # first dword of the wave's K blocks
        A(f"  v_add_u32 v{V_XSO + t}, s{S_T + 1}, v{V_XSO + t}")
    # x of the tokens that picked the expert only (exec from its token mask); the rest zero (their h columns are
    # dropped; zero keeps them finite), scales 1.0
    for t in range(mt):
        for j in range(kbs):
            _, b = breg(j, t)
            for i in range(8):
                A(f"  v_mov_b32 v{b + i}, 0" if j < jv else f"  v_accvgpr_write_b32 a{b + i}, 0")
        for q in range(nsb):
            A(f"  v_mov_b32 v{V_SB + nsb * t + q}, 0x7f7f7f7f")
    A("  s_waitcnt lgkmcnt(0)")
    for t in range(mt):
        _exec_tokens(A, S_MSK, t, S_T + 8)
        for j in range(kbs):
            _, b = breg(j, t)
            rk = "v" if j < jv else "a"
            A(f"  global_load_dwordx4 {rk}[{b}:{b + 3}], v{V_XO + t}, s[{S_XQ}:{S_XQ + 1}] offset:{128 * j}")
            A(f"  global_load_dwordx4 {rk}[{b + 4}:{b + 7}], v{V_XO + t}, s[{S_XQ}:{S_XQ + 1}] offset:{128 * j + 64}")
        for q in range(nsb if kbs > 6 else 2):
            A(f"  global_load_dword v{V_SB + nsb * t + q}, v{V_XSO + t}, s[{S_XS}:{S_XS + 1}] offset:{4 * q}")
        A("  s_mov_b64 exec, -1")
    A("  s_waitcnt lgkmcnt(0)")
    # w13 tiles: expert base + row block n16 x 48 KB + kb KB + 16 l; gate n16 = 2 jj + p, up 32 + 2 jj + p
    A(f"  s_mul_i32 s{S_T}, s{S_E}, {W13_E}")
    A(f"  s_mul_hi_u32 s{S_T + 1}, s{S_E}, {W13_E}")
    A(f"  s_add_u32 s{S_WB}, s{S_W13}, s{S_T}")
    A(f"  s_addc_u32 s{S_WB + 1}, s{S_W13 + 1}, s{S_T + 1}")
    A(f"  s_mul_i32 s{S_T}, s{S_E}, {S13_E}")
    A(f"  s_add_u32 s{S_SB}, s{S_S13}, s{S_T}")
    A(f"  s_addc_u32 s{S_SB + 1}, s{S_S13 + 1}, 0")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")                          # 16 l
    A(f"  s_mul_i32 s{S_T}, s{S_JJ}, {2 * 16 * H // 2}")             # gate block 2 jj
    A(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {kbs * 1024}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T}, v{V_T}")                     # gate tile 0, K block 6 w
    if "w" not in KNOCK:
        for j in range(kbs):
            for ti in range(4):                                       # g0 g1 u0 u1
                off = (ti % 2) * 16 * H // 2 + (ti // 2) * 32 * 16 * H // 2 + j * 1024
                a = 16 * j + 4 * ti
                # offsets past 4 KB: an SGPR base per (tile, K block) pair
                A(f"  s_add_u32 s{S_T + 2}, s{S_WB}, {off}")
                A(f"  s_addc_u32 s{S_T + 3}, s{S_WB + 1}, 0")
                A(f"  global_load_dwordx4 a[{a}:{a + 3}], v{V_T + 1}, s[{S_T + 2}:{S_T + 3}]")
    # A scales: row R = 32 a + 16 p + r (gate a = jj, up a = 16 + jj), dword (a 24 + kb / 2) 256 + 4 l
    A(f"  v_lshlrev_b32 v{V_T + 2}, 2, v{V_L}")
    for gu in range(2):
        A(f"  s_add_u32 s{S_T + 4}, s{S_JJ}, {16 * gu}")
        A(f"  s_mul_i32 s{S_T + 4}, s{S_T + 4}, {24 * 256}")
        A(f"  s_mul_i32 s{S_T + 5}, s{S_WV}, {kbs // 2 * 256}")
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, s{S_T + 5}")
        A(f"  v_add_u32 v{V_T + 3}, s{S_T + 4}, v{V_T + 2}")
        for q in range(kbs // 2):
            A(f"  global_load_dword v{V_SA + kbs // 2 * gu + q}, v{V_T + 3}, s[{S_SB}:{S_SB + 1}] offset:{256 * q}")
    for i in range(16 * mt):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    A("  s_waitcnt vmcnt(0)")
    # MFMAs: tile ti, column group t: acc V_ACC + 4 (ti mt + t)
    if "mfma" not in KNOCK:
        # x scale of K block 6 w + j: dword (2 par + j) / 4, byte (2 par + j) % 4 of the wave's 2 dwords from
        # (6 w) & ~3; par = w % 2 ((6 w) % 4 = 2 par): one code path per parity
        rels = sorted({(kbs * w) % 4 for w in range(nw)})
        A(f"  s_mul_i32 s{S_T}, s{S_WV}, {kbs}")
        A(f"  s_and_b32 s{S_T}, s{S_T}, 3")
        for rel in rels:
            A(f"  s_cmp_eq_u32 s{S_T}, {rel}")
            A(f"  s_cbranch_scc0 .Lrel{rel}")
            for j in range(kbs):
                kbm = rel + j                                         # kb - ((kbs w) & ~3)
                for ti in range(4):
                    sel_a = (j % 2) * 2 + (ti % 2)                    # q = kb % 2 (kbs w even), p = tile in pair
                    sa = V_SA + kbs // 2 * (ti // 2) + j // 2
                    for t in range(mt):
                        acc = V_ACC + 4 * (ti * mt + t)
                        _mfma(A, f"v[{acc}:{acc + 3}]", f"a[{16 * j + 4 * ti}:{16 * j + 4 * ti + 3}]",
                              breg(j, t)[0], f"v[{acc}:{acc + 3}]",
                              sa, V_SB + nsb * t + kbm // 4, sel_a, kbm % 4)
            A("  s_branch .Lmfma_done")
            A(f".Lrel{rel}:")
        A(".Lmfma_done:")
    _nops(A, 20)
    # partials -> LDS [wave][tile ti][t][lane][16 B]; wave 0 sums in wave order
    per = 4 * mt * 1024
    A(f"  s_mul_i32 s{S_T}, s{S_WV}, {per}")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    for i in range(4 * mt):
        A(f"  ds_write_b128 v{V_T}, v[{V_ACC + 4 * i}:{V_ACC + 4 * i + 3}] offset:{1024 * i}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lend")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for w in range(1, nw):
        for i in range(4 * mt):
            A(f"  ds_read_b128 v[{V_B + 4 * i}:{V_B + 4 * i + 3}], v{V_T} offset:{per * w + 1024 * i}")
        A("  s_waitcnt lgkmcnt(0)")
        for i in range(16 * mt):
            A(f"  v_add_f32 v{V_ACC + i}, v{V_ACC + i}, v{V_B + i}")
    # epilogue per column group t: lane (g, t): rows 4 g + i of tile 0 / 1 (block rows 4 g + i, 16 + 4 g + i)
    T = V_E
    for t in range(mt):
        gs = [V_ACC + 4 * (0 * mt + t) + i for i in range(4)] + [V_ACC + 4 * (1 * mt + t) + i for i in range(4)]
        us = [V_ACC + 4 * (2 * mt + t) + i for i in range(4)] + [V_ACC + 4 * (3 * mt + t) + i for i in range(4)]
        # pick p = picks[i][16 t + r] (-1: none); weight tw[p]
        A(f"  v_add_u32 v{T}, {16 * t}, v{V_R}")
        A(f"  s_lshl_b32 s{S_T}, s{S_I}, 7")                         # picks row: 32 ints
        A(f"  v_lshlrev_b32 v{T}, 2, v{T}")
        A(f"  v_add_u32 v{T}, s{S_T}, v{T}")
        A(f"  global_load_dword v{T + 1}, v{T}, s[{S_PK}:{S_PK + 1}]")
        A("  s_waitcnt vmcnt(0)")
        A(f"  v_max_i32 v{T + 2}, 0, v{T + 1}")
        A(f"  v_lshlrev_b32 v{T + 2}, 2, v{T + 2}")
        A(f"  global_load_dword v{T + 3}, v{T + 2}, s[{S_TW}:{S_TW + 1}]")
        A(f"  v_cmp_gt_i32 s[{S_T + 2}:{S_T + 3}], 0, v{T + 1}")      # no pick: weight 0
        # h = silu(g) u (8 values)
        ex = [T + 8 + i for i in range(8)]
        for g_, x_ in zip(gs, ex):
            A(f"  v_mul_f32 v{x_}, 0xbfb8aa3b, v{g_}")              # -log2(e) g
        for x_ in ex:
            A(f"  v_exp_f32 v{x_}, v{x_}")
        _nops(A, 1)
        for x_ in ex:
            A(f"  v_add_f32 v{x_}, 1.0, v{x_}")
        for x_ in ex:
            A(f"  v_rcp_f32 v{x_}, v{x_}")
        _nops(A, 1)
        A("  s_waitcnt vmcnt(0)")
        A(f"  v_cndmask_b32_e64 v{T + 3}, v{T + 3}, 0, s[{S_T + 2}:{S_T + 3}]")
        for g_, u_, x_ in zip(gs, us, ex):
            A(f"  v_mul_f32 v{g_}, v{g_}, v{x_}")
            A(f"  v_mul_f32 v{g_}, v{g_}, v{u_}")
            A(f"  v_mul_f32 v{g_}, v{g_}, v{T + 3}")                 # x the routing weight
        # MXFP8 of the block's 32 values (8 per lane, lanes l, l ^ 16, l ^ 32, l ^ 48)
        am, y = T + 4, T + 5
        A(f"  v_max_f32 v{am}, |v{gs[0]}|, |v{gs[1]}|")
        for g_ in gs[2:]:
            A(f"  v_max_f32 v{am}, v{am}, |v{g_}|")
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            A(f"  v_mov_b32 v{y}, v{am}")
            _nops(A, 2)
            A(f"  {sw} v{am}, v{y}")
            _nops(A, 4)
            A(f"  v_max_f32 v{am}, v{am}, v{y}")
        A(f"  v_max_f32 v{am}, 0x00800000, v{am}")
        e_, m_ = T + 6, T + 7
        A(f"  v_frexp_exp_i32_f32 v{e_}, v{am}")
        A(f"  v_frexp_mant_f32 v{m_}, v{am}")
        A(f"  v_cmp_lt_f32 vcc, 0x3f600000, v{m_}")
        A(f"  v_addc_co_u32 v{e_}, vcc, -9, v{e_}, vcc")            # ceil(log2(amax / 448))
        A(f"  v_max_i32 v{e_}, 0xffffff81, v{e_}")
        A(f"  v_min_i32 v{e_}, 0x7f, v{e_}")
        A(f"  v_sub_u32 v{m_}, 0, v{e_}")
        for g_ in gs:
            A(f"  v_ldexp_f32 v{g_}, v{g_}, v{m_}")
        A(f"  v_cvt_pk_fp8_f32 v{ex[0]}, v{gs[0]}, v{gs[1]}")
        A(f"  v_cvt_pk_fp8_f32 v{ex[0]}, v{gs[2]}, v{gs[3]} op_sel:[0,0,1]")
        A(f"  v_cvt_pk_fp8_f32 v{ex[1]}, v{gs[4]}, v{gs[5]}")
        A(f"  v_cvt_pk_fp8_f32 v{ex[1]}, v{gs[6]}, v{gs[7]} op_sel:[0,0,1]")
        # store for every token < M (weight 0 for tokens that didn't pick the expert: h' = 0): dense [i][32 t][512]
        # hq[i 32 + t][32 jj + 4 g (+ 16)], hs[i 32 + t][g' = jj % 4][kb' = jj / 4] (lane g 0)
        A(f"  v_add_u32 v{T}, {16 * t}, v{V_R}")
        A(f"  s_mov_b64 s[{S_T + 4}:{S_T + 5}], exec")
        _exec_tokens(A, S_MSK, t, S_T + 8)
        A(f"  s_lshl_b32 s{S_T}, s{S_I}, 5")
        A(f"  v_add_u32 v{T + 1}, s{S_T}, v{T}")                     # dense row i 32 + t
        A(f"  v_lshlrev_b32 v{T + 2}, 9, v{T + 1}")
        A(f"  s_lshl_b32 s{S_T}, s{S_JJ}, 5")
        A(f"  v_add_u32 v{T + 2}, s{S_T}, v{T + 2}")
        A(f"  v_lshl_add_u32 v{T + 2}, v{V_G}, 2, v{T + 2}")
        A(f"  global_store_dword v{T + 2}, v{ex[0]}, s[{S_HQ}:{S_HQ + 1}]")
        A(f"  global_store_dword v{T + 2}, v{ex[1]}, s[{S_HQ}:{S_HQ + 1}] offset:16")
        A(f"  v_cmp_eq_u32 vcc, 0, v{V_G}")
        A("  s_and_b64 exec, exec, vcc")
        A(f"  v_lshlrev_b32 v{T + 2}, 4, v{T + 1}")                  # row 16
        A(f"  s_and_b32 s{S_T}, s{S_JJ}, 3")
        A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
        A(f"  s_lshr_b32 s{S_T + 1}, s{S_JJ}, 2")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")
        A(f"  v_add_u32 v{T + 2}, s{S_T}, v{T + 2}")
        A(f"  v_add_u32 v{e_}, 0x7f, v{e_}")
        A(f"  global_store_byte v{T + 2}, v{e_}, s[{S_HS}:{S_HS + 1}]")
        A(f"  s_mov_b64 exec, s[{S_T + 4}:{S_T + 5}]")
        A("  s_mov_b64 exec, -1")
    A(".Lend:")
    A("  s_endpgm")
    agprs = 16 * kbs + 8 * mt * (kbs - jv)
    return name, kernel_source(name, c, KA_UG, lds=nw * per, vgprs=nv, agprs=agprs, sgprs=48, block=64 * nw)


KA_UG2 = KArgs(("w13", "ptr"), ("s13", "ptr"), ("xq", "ptr"), ("xs", "ptr"), ("elist", "ptr"), ("picks", "ptr"),
               ("wtab", "ptr"), ("hq", "ptr"), ("hs", "ptr"), ("m", "u32"), ("tmask", "ptr"), ("nep", "ptr"),
               ("ncta", "u32"))
assert KA_UG2.off["tmask"] == 80 and KA_UG2.off["nep"] == 88 and KA_UG2.off["ncta"] == 96
KA_UGG = KArgs(*KA_UG2.args, ("stok", "ptr"))                 # gather mode: + the sorted slots' token ids


def source_ug2(mt, name=None, fused=None, gather=False):
    """ug v2, persistent: CTA b walks units [b nu / grid, (b + 1) nu / grid) (unit u = touched expert u / 16, 32-row
    block u % 16), so consecutive units share the expert and x stays in the registers. The next unit's loads go out
    right after this unit's MFMAs issue (operand registers are free then), its epilogue (LDS sum, silu x u x weight,
    MXFP8, h' stores) runs while they land. wtab [i][32 t] fp32: the routing weight (0 = no pick).
    fused = {ne, el, ti, w: LDS byte offsets}: the body of dmf.py's fused kernel (-> the instruction list, nv, agprs):
    ne / expert ids / token masks by touched index and the weights [expert id][16 t] from LDS, x and its scales by sc1
    loads (other XCDs quantized them in the same launch).
    gather (KA_UGG; 17-256 rows): the touched index is an expert-group (one expert, <= 16 mt of its tokens in
    ascending order): elist = its expert id, tmask = the low n bits (its n tokens), picks = its first sorted slot;
    lane column j's x row = stok[slot + j] (loaded when the group changes), its weight = wtab[slot + j], h' rows by
    slot: an expert's tokens are consecutive rows (the down kernel's B)."""
    name = name or f"dmoe_ug2_m{mt}" + ("_g" if gather else "") + ("_nt" if NT_W else "") + _isfx() + ("_x6" if ACT == "fp6" else "") + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    f6 = ACT == "fp6"
    nw = nw_ug(mt)
    kbs = KB1 // nw
    nsb = 4
    xsc = " sc1" if fused else ""
    hst = " sc0 sc1" if fused and fused.get("dn") else ""      # h' read by the fused down phase on other XCDs
    wnt = " nt" if (fused.get("nt") if fused else NT_W) else ""   # w13 as a non-temporal stream
    assert not (fused and (f6 or mt != 1)), "fused: MXFP8, <= 16 rows"
    c = []
    A = c.append
    S_W13, S_S13, S_XQ, S_XS, S_EL, S_PK, S_WT, S_HQ, S_HS, S_M, S_TM, S_NEP, S_NU, S_GR = (
        4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 60, 61)
    S_WV, S_U, S_UE, S_I, S_JJ, S_E, S_MSK = 28, 29, 30, 31, 32, 33, 34
    S_NI, S_NJJ, S_NE, S_NMSK, S_PI = 35, 36, 37, 38, 39
    S_T = 40                                                  # 40..55
    S_WB, S_SB = 56, 58
    V_TID, V_L, V_R, V_G = 0, 1, 2, 3
    V_T = 4                                                   # 4..11
    V_XO, V_XSO = 12, 14
    V_W, V_WN = 16, 18                                        # routing weight per column group: current, next
    V_SA = 20
    V_SB = V_SA + kbs
    V_ACC = V_SB + nsb * mt
    V_B = V_ACC + 16 * mt
    jv = kbs if mt == 1 else 9
    V_E = V_B + jv * mt * 8                                   # epilogue temps (24; the LDS sum reads here too)
    nv = V_E + 24

    def breg(j, t):
        if j < jv:
            r = V_B + 8 * (j * mt + t)
            return f"v[{r}:{r + 7}]", r, "v"
        r = 16 * kbs + 8 * ((j - jv) * mt + t)
        return f"a[{r}:{r + 7}]", r, "a"

    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx8 s[20:27], s[0:1], 0x40")
    A(f"  s_load_dword s{S_GR}, s[0:1], 0x60")
    S_SS, S_NSS, S_STOK = 62, 63, 64                         # gather: the group's first slot (current, next); stok
    if gather:
        A(f"  s_load_dwordx2 s[{S_STOK}:{S_STOK + 1}], s[0:1], {hex(KA_UGG.off['stok'])}")
    A(f"  v_readfirstlane_b32 s{S_WV}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A("  s_waitcnt lgkmcnt(0)")
    nb = I // 32                                              # 32-row blocks per expert
    lnb = nb.bit_length() - 1
    if fused:
        A(f"  v_mov_b32 v{V_T}, {fused['ne']}")
        A(f"  ds_read_b32 v{V_T}, v{V_T}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S_NU}, v{V_T}")
    else:
        A(f"  s_load_dword s{S_NU}, s[{S_NEP}:{S_NEP + 1}], 0x0")          # ne (device): units = nb ne
        A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_lshl_b32 s{S_NU}, s{S_NU}, {lnb}")
    # unit range of this CTA
    A(f"  s_mul_i32 s{S_U}, s2, s{S_NU}")
    A(f"  v_cvt_f32_u32 v{V_T}, s{S_GR}")
    A(f"  v_rcp_f32 v{V_T}, v{V_T}")
    _nops(A, 1)
    for dst, mul in ((S_U, 0), (S_UE, 1)):
        A(f"  s_add_u32 s{S_T}, s2, {mul}")
        A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_NU}")            # (b + mul) nu
        A(f"  v_cvt_f32_u32 v{V_T + 1}, s{S_T}")
        A(f"  v_mul_f32 v{V_T + 1}, v{V_T + 1}, v{V_T}")
        A(f"  v_cvt_u32_f32 v{V_T + 1}, v{V_T + 1}")
        _nops(A, 1)
        A(f"  v_readfirstlane_b32 s{dst}, v{V_T + 1}")
        # exact floor: fix the estimate by +-1 (small integers)
        A(f"  s_mul_i32 s{S_T + 1}, s{dst}, s{S_GR}")
        A(f"  s_cmp_gt_u32 s{S_T + 1}, s{S_T}")
        A(f"  s_cselect_b32 s{S_T + 2}, 1, 0")
        A(f"  s_sub_u32 s{dst}, s{dst}, s{S_T + 2}")
        A(f"  s_add_u32 s{S_T + 1}, s{dst}, 1")
        A(f"  s_mul_i32 s{S_T + 1}, s{S_T + 1}, s{S_GR}")
        A(f"  s_cmp_le_u32 s{S_T + 1}, s{S_T}")
        A(f"  s_cselect_b32 s{S_T + 2}, 1, 0")
        A(f"  s_add_u32 s{dst}, s{dst}, s{S_T + 2}")
    A(f"  s_cmp_ge_u32 s{S_U}, s{S_UE}")
    A("  s_cbranch_scc1 .Lend")
    def x_offsets(o, t, vrow):
        """V_XO / V_XSO of column group t from the token row in vrow"""
        o.append(f"  v_mul_u32_u24 v{V_XO + t}, {XROW}, v{vrow}")
        if f6:                                                    # lane group g: block 4 kb + g, 24 B
            o.append(f"  v_mul_u32_u24 v{V_T + 2}, 24, v{V_G}")
            o.append(f"  v_add_u32 v{V_XO + t}, v{V_T + 2}, v{V_XO + t}")
        else:
            o.append(f"  v_lshl_add_u32 v{V_XO + t}, v{V_G}, 4, v{V_XO + t}")
        o.append(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {kbs * (96 if f6 else 128)}")
        o.append(f"  v_add_u32 v{V_XO + t}, s{S_T + 1}, v{V_XO + t}")
        o.append(f"  v_mul_u32_u24 v{V_XSO + t}, {4 * KB1}, v{vrow}")
        o.append(f"  v_mul_u32_u24 v{V_T + 1}, {KB1}, v{V_G}")
        o.append(f"  v_add_u32 v{V_XSO + t}, v{V_T + 1}, v{V_XSO + t}")
        o.append(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {kbs}")
        o.append(f"  s_and_b32 s{S_T + 1}, s{S_T + 1}, -4")
        o.append(f"  v_add_u32 v{V_XSO + t}, s{S_T + 1}, v{V_XSO + t}")

    # x offsets (unit independent; gather: per group, in loads)
    A(f"  s_sub_u32 s{S_T}, s{S_M}, 1")
    for t in range(mt if not gather else 0):
        A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_R}")
        A(f"  v_min_u32 v{V_T}, s{S_T}, v{V_T}")
        x_offsets(c, t, V_T)
    A(f"  s_mov_b32 s{S_PI}, -1")

    def scalars(u_sgpr, I_, JJ, Eid, MSK, tag, SS=None):
        """unit -> (I, JJ); expert id + token mask by scalar loads (waited); gather: + the group's first slot"""
        o = [f"  s_lshr_b32 s{I_}, s{u_sgpr}, {lnb}", f"  s_and_b32 s{JJ}, s{u_sgpr}, {nb - 1}",
             f"  s_lshl_b32 s{S_T}, s{I_}, 2"]
        if gather:
            o.append(f"  s_load_dword s{SS}, s[{S_PK}:{S_PK + 1}], s{S_T}")
        if fused:
            o += [f"  v_mov_b32 v{V_T + 4}, s{S_T}", f"  ds_read_b32 v{V_T + 5}, v{V_T + 4} offset:{fused['el']}",
                  f"  ds_read_b32 v{V_T + 6}, v{V_T + 4} offset:{fused['ti']}", "  s_waitcnt lgkmcnt(0)",
                  f"  v_readfirstlane_b32 s{Eid}, v{V_T + 5}", f"  v_readfirstlane_b32 s{MSK}, v{V_T + 6}"]
        else:
            o += [f"  s_load_dword s{Eid}, s[{S_EL}:{S_EL + 1}], s{S_T}",
                  f"  s_load_dword s{MSK}, s[{S_TM}:{S_TM + 1}], s{S_T}", "  s_waitcnt lgkmcnt(0)"]
        return o

    def loads(I_, JJ, Eid, MSK, tag, SS=None):
        o = []
        # x (only when the expert changes): zero, then the picking tokens' rows
        o += [f"  s_cmp_eq_u32 s{I_}, s{S_PI}", f"  s_cbranch_scc1 .Lsamex{tag}"]
        if gather:                                                # the group's token rows (stok has >= 32 slack)
            for t in range(mt):
                o += [f"  v_add_u32 v{V_T + 4 + t}, {16 * t}, v{V_R}", f"  v_add_u32 v{V_T + 4 + t}, s{SS}, v{V_T + 4 + t}",
                      f"  v_lshlrev_b32 v{V_T + 4 + t}, 2, v{V_T + 4 + t}",
                      f"  global_load_dword v{V_T + 4 + t}, v{V_T + 4 + t}, s[{S_STOK}:{S_STOK + 1}]"]
            o.append("  s_waitcnt vmcnt(0)")
            for t in range(mt):
                x_offsets(o, t, V_T + 4 + t)
        for t in range(mt):
            for j in range(kbs):
                _, b, rk = breg(j, t)
                for i in range(8):
                    o.append(f"  v_mov_b32 v{b + i}, 0" if rk == "v" else f"  v_accvgpr_write_b32 a{b + i}, 0")
            for q in range(nsb):
                o.append(f"  v_mov_b32 v{V_SB + nsb * t + q}, 0x7f7f7f7f")
        for t in range(mt):
            _exec_tokens(o.append, MSK, t, S_T + 8)
            for j in range(kbs):
                _, b, rk = breg(j, t)
                if f6:
                    for q in range(3):
                        o.append(f"  global_load_dwordx2 {rk}[{b + 2 * q}:{b + 2 * q + 1}], v{V_XO + t}, "
                                 f"s[{S_XQ}:{S_XQ + 1}] offset:{96 * j + 8 * q}")
                else:
                    o.append(f"  global_load_dwordx4 {rk}[{b}:{b + 3}], v{V_XO + t}, s[{S_XQ}:{S_XQ + 1}] offset:{128 * j}"
                             + xsc)
                    o.append(f"  global_load_dwordx4 {rk}[{b + 4}:{b + 7}], v{V_XO + t}, s[{S_XQ}:{S_XQ + 1}] "
                             f"offset:{128 * j + 64}" + xsc)
            for q in range(nsb if kbs > 6 else 2):
                o.append(f"  global_load_dword v{V_SB + nsb * t + q}, v{V_XSO + t}, s[{S_XS}:{S_XS + 1}] offset:{4 * q}"
                         + xsc)
            o.append("  s_mov_b64 exec, -1")
        o.append(f"  s_mov_b32 s{S_PI}, s{I_}")
        o.append(f".Lsamex{tag}:")
        # weights wtab[I 32 + 16 t + r] -> V_WN (fused: LDS [Eid][16 t + r])
        for t in range(mt):
            if fused:
                o.append(f"  s_lshl_b32 s{S_T}, s{Eid}, 6")
                o.append(f"  v_lshlrev_b32 v{V_T}, 2, v{V_R}")
                o.append(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
                o.append(f"  ds_read_b32 v{V_WN + t}, v{V_T} offset:{fused['w']}")
                continue
            o.append(f"  v_add_u32 v{V_T}, {16 * t}, v{V_R}")
            if gather:
                o.append(f"  v_add_u32 v{V_T}, s{SS}, v{V_T}")
            else:
                o.append(f"  s_lshl_b32 s{S_T}, s{I_}, 5")
                o.append(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
            o.append(f"  v_lshlrev_b32 v{V_T}, 2, v{V_T}")
            o.append(f"  global_load_dword v{V_WN + t}, v{V_T}, s[{S_WT}:{S_WT + 1}]")
        # w13 tiles and scales of expert Eid, block JJ
        o += [f"  s_mul_i32 s{S_T}, s{Eid}, {W13_E}", f"  s_mul_hi_u32 s{S_T + 1}, s{Eid}, {W13_E}",
              f"  s_add_u32 s{S_WB}, s{S_W13}, s{S_T}", f"  s_addc_u32 s{S_WB + 1}, s{S_W13 + 1}, s{S_T + 1}",
              f"  s_mul_i32 s{S_T}, s{Eid}, {S13_E}", f"  s_add_u32 s{S_SB}, s{S_S13}, s{S_T}",
              f"  s_addc_u32 s{S_SB + 1}, s{S_S13 + 1}, 0",
              f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}",
              f"  s_mul_i32 s{S_T}, s{JJ}, {2 * 16 * H // 2}", f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {kbs * 1024}",
              f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}", f"  v_add_u32 v{V_T + 1}, s{S_T}, v{V_T}"]
        if "w" not in KNOCK:
            for j in range(kbs):
                for ti in range(4):
                    off = (ti % 2) * 16 * H // 2 + (ti // 2) * I * H // 2 + j * 1024
                    a = 16 * j + 4 * ti
                    o += [f"  s_add_u32 s{S_T + 2}, s{S_WB}, {off}", f"  s_addc_u32 s{S_T + 3}, s{S_WB + 1}, 0",
                          f"  global_load_dwordx4 a[{a}:{a + 3}], v{V_T + 1}, s[{S_T + 2}:{S_T + 3}]" + wnt]
        o.append(f"  v_lshlrev_b32 v{V_T + 2}, 2, v{V_L}")
        for gu in range(2):
            o += [f"  s_add_u32 s{S_T + 4}, s{JJ}, {nb * gu}", f"  s_mul_i32 s{S_T + 4}, s{S_T + 4}, {H // 256 * 256}",
                  f"  s_mul_i32 s{S_T + 5}, s{S_WV}, {kbs // 2 * 256}", f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, s{S_T + 5}",
                  f"  v_add_u32 v{V_T + 3}, s{S_T + 4}, v{V_T + 2}"]
            for q in range(kbs // 2):
                o.append(f"  global_load_dword v{V_SA + kbs // 2 * gu + q}, v{V_T + 3}, s[{S_SB}:{S_SB + 1}] "
                         f"offset:{256 * q}")
        return o

    c += scalars(S_U, S_I, S_JJ, S_E, S_MSK, "p", S_SS)
    c += loads(S_I, S_JJ, S_E, S_MSK, "p", S_SS)
    per = 4 * mt * 1024
    A(".Lloop:")
    A("  s_waitcnt vmcnt(0)" + (" lgkmcnt(0)" if fused else ""))
    for t in range(mt):
        A(f"  v_mov_b32 v{V_W + t}, v{V_WN + t}")
    if "mfma" not in KNOCK:
        rels = sorted({(kbs * w) % 4 for w in range(nw)})
        A(f"  s_mul_i32 s{S_T}, s{S_WV}, {kbs}")
        A(f"  s_and_b32 s{S_T}, s{S_T}, 3")
        for rel in rels:
            A(f"  s_cmp_eq_u32 s{S_T}, {rel}")
            A(f"  s_cbranch_scc0 .Lrel{rel}")
            for j in range(kbs):
                kbm = rel + j
                for ti in range(4):
                    sel_a = (j % 2) * 2 + (ti % 2)
                    sa = V_SA + kbs // 2 * (ti // 2) + j // 2
                    for t in range(mt):
                        acc = V_ACC + 4 * (ti * mt + t)
                        bref = breg(j, t)
                        bop = bref[0] if not f6 else f"{bref[2]}[{bref[1]}:{bref[1] + 5}]"
                        _mfma(A, f"v[{acc}:{acc + 3}]", f"a[{16 * j + 4 * ti}:{16 * j + 4 * ti + 3}]",
                              bop, "0" if j == 0 else f"v[{acc}:{acc + 3}]",
                              sa, V_SB + nsb * t + kbm // 4, sel_a, kbm % 4, 2 if f6 else 0)
            A("  s_branch .Lmfma_done")
            A(f".Lrel{rel}:")
        A(".Lmfma_done:")
    # the next unit's loads (operand registers are free once the MFMAs issued)
    A(f"  s_add_u32 s{S_T + 12}, s{S_U}, 1")
    A(f"  s_cmp_ge_u32 s{S_T + 12}, s{S_UE}")
    A("  s_cbranch_scc1 .Lnonext")
    c += scalars(S_T + 12, S_NI, S_NJJ, S_NE, S_NMSK, "n", S_NSS)
    c += loads(S_NI, S_NJJ, S_NE, S_NMSK, "n", S_NSS)
    A(".Lnonext:")
    _nops(A, 20)
    # epilogue of the current unit
    A(f"  s_mul_i32 s{S_T}, s{S_WV}, {per}")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    for i in range(4 * mt):
        A(f"  ds_write_b128 v{V_T}, v[{V_ACC + 4 * i}:{V_ACC + 4 * i + 3}] offset:{1024 * i}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lepi_done")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for w in range(1, nw):
        for i in range(4 * mt):
            A(f"  ds_read_b128 v[{V_E + 4 * (i % 4)}:{V_E + 4 * (i % 4) + 3}], v{V_T} offset:{per * w + 1024 * i}")
            if i % 4 == 3:
                A("  s_waitcnt lgkmcnt(0)")
                for q in range(16):
                    r_ = V_ACC + 4 * (i - 3) + q
                    A(f"  v_add_f32 v{r_}, v{r_}, v{V_E + q}")
    T = V_E
    for t in range(mt):
        gs = [V_ACC + 4 * (0 * mt + t) + i for i in range(4)] + [V_ACC + 4 * (1 * mt + t) + i for i in range(4)]
        us = [V_ACC + 4 * (2 * mt + t) + i for i in range(4)] + [V_ACC + 4 * (3 * mt + t) + i for i in range(4)]
        ex = [T + 8 + i for i in range(8)]
        for g_, x_ in zip(gs, ex):
            A(f"  v_mul_f32 v{x_}, 0xbfb8aa3b, v{g_}")
        for x_ in ex:
            A(f"  v_exp_f32 v{x_}, v{x_}")
        _nops(A, 1)
        for x_ in ex:
            A(f"  v_add_f32 v{x_}, 1.0, v{x_}")
        for x_ in ex:
            A(f"  v_rcp_f32 v{x_}, v{x_}")
        _nops(A, 1)
        for g_, u_, x_ in zip(gs, us, ex):
            A(f"  v_mul_f32 v{g_}, v{g_}, v{x_}")
            A(f"  v_mul_f32 v{g_}, v{g_}, v{u_}")
            A(f"  v_mul_f32 v{g_}, v{g_}, v{V_W + t}")
        am, y = T + 4, T + 5
        A(f"  v_max_f32 v{am}, |v{gs[0]}|, |v{gs[1]}|")
        for g_ in gs[2:]:
            A(f"  v_max_f32 v{am}, v{am}, |v{g_}|")
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            A(f"  v_mov_b32 v{y}, v{am}")
            _nops(A, 2)
            A(f"  {sw} v{am}, v{y}")
            _nops(A, 4)
            A(f"  v_max_f32 v{am}, v{am}, v{y}")
        A(f"  v_max_f32 v{am}, 0x00800000, v{am}")
        e_, m_ = T + 6, T + 7
        A(f"  v_frexp_exp_i32_f32 v{e_}, v{am}")
        A(f"  v_frexp_mant_f32 v{m_}, v{am}")
        A(f"  v_cmp_lt_f32 vcc, 0x3f600000, v{m_}")
        A(f"  v_addc_co_u32 v{e_}, vcc, -9, v{e_}, vcc")
        A(f"  v_max_i32 v{e_}, 0xffffff81, v{e_}")
        A(f"  v_min_i32 v{e_}, 0x7f, v{e_}")
        A(f"  v_sub_u32 v{m_}, 0, v{e_}")
        for g_ in gs:
            A(f"  v_ldexp_f32 v{g_}, v{g_}, v{m_}")
        A(f"  v_cvt_pk_fp8_f32 v{ex[0]}, v{gs[0]}, v{gs[1]}")
        A(f"  v_cvt_pk_fp8_f32 v{ex[0]}, v{gs[2]}, v{gs[3]} op_sel:[0,0,1]")
        A(f"  v_cvt_pk_fp8_f32 v{ex[1]}, v{gs[4]}, v{gs[5]}")
        A(f"  v_cvt_pk_fp8_f32 v{ex[1]}, v{gs[6]}, v{gs[7]} op_sel:[0,0,1]")
        A(f"  v_add_u32 v{T}, {16 * t}, v{V_R}")
        _exec_tokens(A, S_MSK, t, S_T + 8)
        if gather:                                                    # h' row = the slot
            A(f"  v_add_u32 v{T + 1}, s{S_SS}, v{T}")
        else:
            A(f"  s_lshl_b32 s{S_T}, s{S_I}, 5")
            A(f"  v_add_u32 v{T + 1}, s{S_T}, v{T}")
        A(f"  v_lshlrev_b32 v{T + 2}, {I.bit_length() - 1}, v{T + 1}")
        A(f"  s_lshl_b32 s{S_T}, s{S_JJ}, 5")
        A(f"  v_add_u32 v{T + 2}, s{S_T}, v{T + 2}")
        A(f"  v_lshl_add_u32 v{T + 2}, v{V_G}, 2, v{T + 2}")
        A(f"  global_store_dword v{T + 2}, v{ex[0]}, s[{S_HQ}:{S_HQ + 1}]" + hst)
        A(f"  global_store_dword v{T + 2}, v{ex[1]}, s[{S_HQ}:{S_HQ + 1}] offset:16" + hst)
        A(f"  v_cmp_eq_u32 vcc, 0, v{V_G}")
        A("  s_and_b64 exec, exec, vcc")
        A(f"  v_lshlrev_b32 v{T + 2}, {lnb}, v{T + 1}")                # hs row: I / 32 bytes, [4 g][KB2 kb]
        A(f"  s_and_b32 s{S_T}, s{S_JJ}, 3")
        A(f"  s_lshl_b32 s{S_T}, s{S_T}, {KB2.bit_length() - 1}")
        A(f"  s_lshr_b32 s{S_T + 1}, s{S_JJ}, 2")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")
        A(f"  v_add_u32 v{T + 2}, s{S_T}, v{T + 2}")
        A(f"  v_add_u32 v{e_}, 0x7f, v{e_}")
        A(f"  global_store_byte v{T + 2}, v{e_}, s[{S_HS}:{S_HS + 1}]" + hst)
        A("  s_mov_b64 exec, -1")
    A(".Lepi_done:")
    A("  s_barrier")
    # advance
    A(f"  s_add_u32 s{S_U}, s{S_U}, 1")
    A(f"  s_cmp_ge_u32 s{S_U}, s{S_UE}")
    A("  s_cbranch_scc1 .Lend")
    for a_, b_ in ((S_I, S_NI), (S_JJ, S_NJJ), (S_E, S_NE), (S_MSK, S_NMSK)) + (((S_SS, S_NSS),) if gather else ()):
        A(f"  s_mov_b32 s{a_}, s{b_}")
    A("  s_branch .Lloop")
    A(".Lend:")
    A("  s_waitcnt vmcnt(0)")
    A("  s_endpgm")
    agprs = 16 * kbs + 8 * mt * (kbs - jv)
    if fused:
        return c, nv, agprs
    return name, kernel_source(name, c, KA_UGG if gather else KA_UG2, lds=nw * per, vgprs=nv, agprs=agprs,
                               sgprs=72 if gather else 64, block=64 * nw)


DSLOTS = int(os.environ.get("DMOE_DSLOTS", "2"))
DN_NT = int(os.environ.get("DMOE_DNT", "2"))


def source_dn(mt, name=None, fused=None):
    """CTA b: output rows 16 b .. 16 b + 15; wave w: touched experts k = w, w + NW, ...; per expert 4 MFMAs (K 512) with
    B = the dense h' rows [k 32 + t] (only the picking tokens' lanes load, the rest zero), so D[rows, tokens] sums the
    experts. DSLOTS operand slots in AGPRs: experts k + NW .. k + (DSLOTS - 1) NW are in flight while k's MFMAs run
    (past the end: dummies with an empty token mask, zero B). Expert ids / masks by scalar loads, one slot ahead.
    fused = {kbase, ne, el, ti}: dmf's down phase (-> the instruction list, nv, agprs): kernargs at kbase, ne / ids /
    masks by touched index from LDS (ids valid and masks zero past ne), h' by sc1 loads (other XCDs wrote it)."""
    kb = fused["kbase"] if fused else 0
    hsc = " sc1" if fused else ""
    wnt = " nt" if (fused.get("nt") if fused else NT_W) else ""   # w2 as a non-temporal stream
    D = DSLOTS
    NT = DN_NT                                                    # 16-row output tiles per CTA (B shared by them)
    name = name or f"dmoe_dn3_m{mt}_s{D}_t{NT}" + ("_nt" if NT_W else "") + _isfx() + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    NW = NW_DN
    c = []
    A = c.append
    S_W2, S_S2, S_HQ, S_HS, S_EL, S_PK, S_OUT, S_M, S_NE = 4, 6, 8, 10, 12, 14, 16, 18, 19
    S_WV, S_K, S_T = 20, 21, 24                                   # S_T: 24..37
    S_P = 38
    S_TM, S_NEP = 40, 42                                          # 40:41 tmask, 42:43 ne pointer
    S_E = list(range(46, 46 + D))                                 # per slot: expert id, token mask
    S_MS = list(range(46 + D, 46 + 2 * D))
    V_TID, V_L, V_R, V_G = 0, 1, 2, 3
    V_T = 4                                                       # 4..7
    V_WO, V_SO, V_WO2 = 8, 9, 7                                   # (V_WO2 = V_T + 3: NT 2 only uses V_T .. + 2)
    V_HO, V_HSO = 10, 12
    V_EID, V_EMS = 14, 15                                         # lane j: id / token mask of expert w + NW j
    V_ACC = 16                                                    # NT x MT x 4
    V_SC = V_ACC + 4 * mt * NT                                    # per slot: SA 2, SB MT
    nsc = 2 + mt
    nv = V_SC + nsc * D + 8
    aslot = 4 * KB2 * NT + 8 * KB2 * mt                           # AGPRs per slot: A 4 KB2 NT, B 8 KB2 MT

    def sl(slot):
        return dict(a=aslot * slot, b=aslot * slot + 4 * KB2 * NT, sa=V_SC + nsc * slot, sb=V_SC + nsc * slot + 2)

    nsa = max(1, KB2 // 2)                                        # scale dwords: 2 K blocks each
    tb = 16 * I // 2                                              # bytes per 16-row w2 tile
    n_loads = KB2 * NT + nsa + (2 * KB2 * mt + mt if "b" not in KNOCK else 0)
    A(f"  s_load_dwordx16 s[4:19], s[0:1], {hex(kb)}")
    A(f"  s_load_dwordx4 s[{S_TM}:{S_TM + 3}], s[0:1], {hex(kb + 0x40)}")
    A(f"  v_readfirstlane_b32 s{S_WV}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_WO}, 4, v{V_L}")
    A(f"  s_lshl_b32 s{S_T}, s2, {tb.bit_length() - 1 + NT - 1}")     # NT tiles x tb
    A(f"  v_add_u32 v{V_WO}, s{S_T}, v{V_WO}")
    A(f"  v_lshlrev_b32 v{V_SO}, 2, v{V_L}")
    if NT == 1:
        A(f"  s_lshr_b32 s{S_T}, s2, 1")
        A(f"  s_and_b32 s{S_P}, s2, 1")
        A(f"  s_lshl_b32 s{S_P}, s{S_P}, 3")
    else:                                                         # the CTA's 32 rows = one scale row group
        A(f"  s_mov_b32 s{S_T}, s2")
        A(f"  s_mov_b32 s{S_P}, 0")
    A(f"  s_mul_i32 s{S_T}, s{S_T}, {I // 256 * 256}")
    A(f"  v_add_u32 v{V_SO}, s{S_T}, v{V_SO}")
    for t in range(mt):
        A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_R}")
        A(f"  v_lshlrev_b32 v{V_HO + t}, {I.bit_length() - 1}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_HO + t}, v{V_G}, 4, v{V_HO + t}")
        A(f"  v_lshlrev_b32 v{V_HSO + t}, {(I // 32).bit_length() - 1}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_HSO + t}, v{V_G}, {KB2.bit_length() - 1}, v{V_HSO + t}")
    for i in range(4 * mt * NT):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    A("  s_waitcnt lgkmcnt(0)")
    if fused:
        A(f"  v_mov_b32 v{V_T}, {fused['ne']}")
        A(f"  ds_read_b32 v{V_T}, v{V_T}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S_NE}, v{V_T}")
    else:
        A(f"  s_load_dword s{S_NE}, s[{S_NEP}:{S_NEP + 1}], 0x0")           # ne (device)
        A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_mov_b32 s{S_K}, s{S_WV}")
    A(f"  s_cmp_ge_u32 s{S_K}, s{S_NE}")
    A("  s_cbranch_scc1 .Ldone")
    # the wave's expert ids and token masks, lane j = expert w + NW j (elist / tmask have slack past ne)
    A(f"  v_mul_u32_u24 v{V_T}, {NW}, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_WV}, v{V_T}")
    A(f"  v_min_u32 v{V_T}, {E + 63}, v{V_T}")
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_T}")
    if fused:
        A(f"  ds_read_b32 v{V_EID}, v{V_T} offset:{fused['el']}")
        A(f"  ds_read_b32 v{V_EMS}, v{V_T} offset:{fused['ti']}")
        A("  s_waitcnt lgkmcnt(0)")
    else:
        A(f"  global_load_dword v{V_EID}, v{V_T}, s[{S_EL}:{S_EL + 1}]")
        A(f"  global_load_dword v{V_EMS}, v{V_T}, s[{S_TM}:{S_TM + 1}]")
        A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b32 s{S_T + 11}, 0")                                # j of expert k

    def ids(slot, k_off):
        """id / mask of expert k + k_off (lane j + k_off / NW of the prologue's VGPRs) into slot's SGPRs"""
        return [f"  s_add_u32 s{S_T + 12}, s{S_T + 11}, {k_off // NW}", "  s_nop 4",     # SALU -> lane select
                f"  v_readlane_b32 s{S_E[slot]}, v{V_EID}, s{S_T + 12}",
                f"  v_readlane_b32 s{S_MS[slot]}, v{V_EMS}, s{S_T + 12}", "  s_nop 4"]

    def loads(slot, k_off):
        r = sl(slot)
        o = [f"  s_add_u32 s{S_T + 13}, s{S_K}, {k_off}"]
        for i in range(8 * KB2 * mt if "z" not in KNOCK else 0):
            o.append(f"  v_accvgpr_write_b32 a{r['b'] + i}, 0")
        for t in range(mt):
            o.append(f"  v_mov_b32 v{r['sb'] + t}, 0x7f7f7f7f")
        e = S_E[slot]
        o += [f"  s_mul_i32 s{S_T}, s{e if 'w' not in KNOCK else S_P}, {W2_E}",
              f"  s_mul_hi_u32 s{S_T + 1}, s{e if 'w' not in KNOCK else S_P}, {W2_E}",
              f"  s_add_u32 s{S_T}, s{S_W2}, s{S_T}", f"  s_addc_u32 s{S_T + 1}, s{S_W2 + 1}, s{S_T + 1}"]
        for u in range(NT):
            for kb in range(KB2):
                ar = r['a'] + 4 * KB2 * u + 4 * kb
                o.append(f"  global_load_dwordx4 a[{ar}:{ar + 3}], v{V_WO if u == 0 else V_WO2}, "
                         f"s[{S_T}:{S_T + 1}] offset:{1024 * kb}" + wnt)
        o += [f"  s_mul_i32 s{S_T + 2}, s{e}, {S2_E}", f"  s_add_u32 s{S_T + 2}, s{S_S2}, s{S_T + 2}",
              f"  s_addc_u32 s{S_T + 3}, s{S_S2 + 1}, 0"]
        for q in range(nsa):
            o.append(f"  global_load_dword v{r['sa'] + q}, v{V_SO}, s[{S_T + 2}:{S_T + 3}] offset:{256 * q}")
        o += [f"  s_mul_i32 s{S_T + 4}, s{S_T + 13}, {32 * I}", f"  s_add_u32 s{S_T + 4}, s{S_HQ}, s{S_T + 4}",
              f"  s_addc_u32 s{S_T + 5}, s{S_HQ + 1}, 0",
              f"  s_mul_i32 s{S_T + 6}, s{S_T + 13}, {I}", f"  s_add_u32 s{S_T + 6}, s{S_HS}, s{S_T + 6}",
              f"  s_addc_u32 s{S_T + 7}, s{S_HS + 1}, 0"]
        for t in range(mt if "b" not in KNOCK else 0):
            _exec_tokens(o.append, S_MS[slot], t, S_T + 8)
            for kb in range(KB2):
                b = r["b"] + 8 * KB2 * t + 8 * kb
                o.append(f"  global_load_dwordx4 a[{b}:{b + 3}], v{V_HO + t}, s[{S_T + 4}:{S_T + 5}] offset:{128 * kb}"
                         + hsc)
                o.append(f"  global_load_dwordx4 a[{b + 4}:{b + 7}], v{V_HO + t}, s[{S_T + 4}:{S_T + 5}] "
                         f"offset:{128 * kb + 64}" + hsc)
            o.append(f"  global_load_{'dword' if KB2 == 4 else 'ushort'} v{r['sb'] + t}, v{V_HSO + t}, "
                     f"s[{S_T + 6}:{S_T + 7}]" + hsc)
            o.append("  s_mov_b64 exec, -1")
        return o

    def mfmas(slot):
        r = sl(slot)
        o = []
        if "mfma" in KNOCK:
            return o
        if NT == 1:
            for q in range(nsa):
                o.append(f"  v_lshrrev_b32 v{r['sa'] + q}, s{S_P}, v{r['sa'] + q}")
            _nops(o.append, 2)
        for u in range(NT):
            for kb in range(KB2):
                for t in range(mt):
                    acc = V_ACC + 4 * (u * mt + t)
                    ar = r['a'] + 4 * KB2 * u + 4 * kb
                    bb = r['b'] + 8 * KB2 * t + 8 * kb
                    _mfma(o.append, f"v[{acc}:{acc + 3}]", f"a[{ar}:{ar + 3}]",
                          f"a[{bb}:{bb + 7}]", f"v[{acc}:{acc + 3}]",
                          r["sa"] + kb // 2, r["sb"] + t, (kb % 2) * 2 + (u if NT == 2 else 0), kb)
        return o

    # prologue: ids of k .. k + (D - 1) NW, then their loads (slots 0 .. D - 2), the last slot's ids loaded
    if NT == 2:
        A(f"  v_add_u32 v{V_WO2}, {tb}, v{V_WO}")
    for sl_ in range(D):
        c += ids(sl_, sl_ * NW)
    for sl_ in range(D - 1):
        c += loads(sl_, sl_ * NW)
    assert (D - 1) * n_loads <= 63, "vmcnt holds 63: fewer slots"
    A(".Lloop:")
    for slot in range(D):
        nxt = (slot + D - 1) % D                                 # the slot that gets expert k + (D - 1) NW
        c += loads(nxt, (D - 1) * NW)                            # its id / mask were loaded one round ago
        A(f"  s_waitcnt vmcnt({(D - 1) * n_loads})")
        c += mfmas(slot)
        c += ids(slot, D * NW)                                   # slot's next expert: k + D NW
        A(f"  s_add_u32 s{S_K}, s{S_K}, {NW}")
        A(f"  s_add_u32 s{S_T + 11}, s{S_T + 11}, 1")
        A(f"  s_cmp_ge_u32 s{S_K}, s{S_NE}")
        A("  s_cbranch_scc1 .Ldone")
    A("  s_branch .Lloop")
    A(".Ldone:")
    A("  s_waitcnt vmcnt(0)")
    _nops(A, 20)
    per = mt * NT * 1024
    A(f"  s_mul_i32 s{S_T}, s{S_WV}, {per}")
    A("  s_mov_b64 exec, -1")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    for t in range(mt * NT):
        A(f"  ds_write_b128 v{V_T}, v[{V_ACC + 4 * t}:{V_ACC + 4 * t + 3}] offset:{1024 * t}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Lend")
    rb = V_SC
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for w in range(1, NW):
        for t in range(mt * NT):
            A(f"  ds_read_b128 v[{rb + 4 * t}:{rb + 4 * t + 3}], v{V_T} offset:{per * w + 1024 * t}")
        A("  s_waitcnt lgkmcnt(0)")
        for i in range(4 * mt * NT):
            A(f"  v_add_f32 v{V_ACC + i}, v{V_ACC + i}, v{rb + i}")
    for ut in range(mt * NT):
        u, t = divmod(ut, mt)
        acc = V_ACC + 4 * ut
        A(f"  v_add_u32 v{V_T}, {16 * t}, v{V_R}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T}")
        A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
        A(f"  v_mul_u32_u24 v{V_T}, {2 * H}, v{V_T}")
        A(f"  s_lshl_b32 s{S_T + 2}, s2, {5 + NT - 1}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {32 * u}")
        A(f"  v_add_u32 v{V_T}, s{S_T + 2}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_T}, v{V_G}, 3, v{V_T}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{acc}, v{acc + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 3}, v{acc + 2}, v{acc + 3}")
        A(f"  global_store_dwordx2 v{V_T}, v[{V_T + 2}:{V_T + 3}], s[{S_OUT}:{S_OUT + 1}]")
        A("  s_mov_b64 exec, -1")
    A(".Lend:")
    A("  s_endpgm")
    if fused:
        return [ln.replace(".L", ".Ld_") for ln in c], max(nv, rb + 4 * mt * NT), aslot * D
    return name, kernel_source(name, c, KA_DN, lds=NW * per, vgprs=max(nv, rb + 4 * mt * NT), agprs=aslot * D,
                               sgprs=64, block=64 * NW)


_k = {}


def _kernel(kind, mt):
    key = (kind, mt, KNOCK)
    if key not in _k:
        fn, ka = {"ug": (source_ug, KA_UG), "ug2": (source_ug2, KA_UG2), "dn": (source_dn, KA_DN)}[kind]
        name, src = fn(mt)
        _k[key] = Kernel(name, src, ka)
    return _k[key]


UG = os.environ.get("DMOE_UG", "ug2")
GRID_UG = int(os.environ.get("DMOE_GRID", "256"))


def mxfp8_x(x):
    """x bf16 [M, 6144] -> xq fp8 [M, 6144], xs E8M0 [M][4 g][48 kb] (block c = 4 kb + g)"""
    import torch

    M = x.shape[0]
    g = x.float().view(M, H // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    e = torch.ceil(torch.log2(amax / 448)).clamp(-127, 127)
    q = (g / torch.exp2(e)).clamp(-448, 448).to(torch.float8_e4m3fn).view(M, H)
    s = (e.squeeze(-1) + 127).to(torch.uint8).view(M, KB1, 4).transpose(1, 2).contiguous()
    return q, s


def mxfp6_x(x):
    """x bf16 [M, 6144] -> xq e2m3 [M, 4608] uint8 (block c: 24 B at 24 c, element i at bits 6 i), xs as mxfp8_x's"""
    import torch

    from . import dmoe_ref

    M = x.shape[0]
    q = dmoe_ref.mxfp6(x)                                            # on the grid x 2^e
    g = x.double().view(M, H // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    e = torch.ceil(torch.log2(amax / 7.5)).clamp(-127, 127)
    v = q.double().view(M, H // 32, 32) / torch.exp2(e)
    grid = torch.tensor([m / 8 for m in range(8)] + [(1 + m / 8) * 2 ** k for k in range(3) for m in range(8)],
                        dtype=torch.float64, device=x.device)
    code = torch.searchsorted(grid, v.abs()) | ((v < 0).long() << 5)
    c4 = code.view(M, H // 32, 8, 4)
    w = c4[..., 0] | (c4[..., 1] << 6) | (c4[..., 2] << 12) | (c4[..., 3] << 18)
    b = torch.stack([w & 255, (w >> 8) & 255, w >> 16], -1).to(torch.uint8).view(M, H * 3 // 4)
    s = (e.squeeze(-1) + 127).to(torch.uint8).view(M, KB1, 4).transpose(1, 2).contiguous()
    return b, s


class Scratch:
    """the tables and intermediates of one MoE call (<= MAXM rows); one per device: the layers run one after another"""

    def __init__(self, device):
        import torch

        self.hq = torch.zeros(E * 32, I, dtype=torch.uint8, device=device)        # dense [touched i][32 t][512]
        self.hs = torch.full((E * 32, I // 32), 127, dtype=torch.uint8, device=device)
        self.picks = torch.empty(E, 32, dtype=torch.int32, device=device)
        self.elist = torch.zeros(E + 64, dtype=torch.int32, device=device)          # + slack: ids read 2 ahead
        self.tmask = torch.zeros(E + 64, dtype=torch.int32, device=device)          # per touched expert: tokens
        self.wtab = torch.zeros(E, 32, dtype=torch.float32, device=device)          # its routing weight per token
        self.ne = torch.zeros(1, dtype=torch.int32, device=device)                  # touched experts (device)
        self.xq = torch.empty(MAXM, H, dtype=torch.float8_e4m3fn, device=device)
        self.xs = torch.empty(MAXM, 4, KB1, dtype=torch.uint8, device=device)
        from . import dprep

        self.pw = dprep.Work(device)


_scr = {}


class Moe(Scratch):
    """per-rank weights in vLLM's layout (w13 / w2 fp4x2, scales uint8) + the device's shared scratch"""

    def __init__(self, w13, w2, s13, s2, device, wg=None, bias=None, scale=1.0):
        key = str(device)
        if key not in _scr:
            _scr[key] = Scratch(device)
        self.__dict__.update(_scr[key].__dict__)
        # a TP8 slice under TP4's I (or the reverse) reads past the weights: a GPU fault + a hung process, not an error
        assert (tuple(w13.shape) == (E, 2 * I, H // 2) and tuple(w2.shape) == (E, H, I // 2)
                and tuple(s13.shape) == (E, 2 * I, H // 32) and tuple(s2.shape) == (E, H, I // 32)), \
            f"weights {tuple(w13.shape)} / {tuple(w2.shape)} vs I {I}: set_inter(w2.shape[2] * 2) first"
        self.w13, self.w2, self.s13, self.s2 = w13, w2, s13, s2
        self.wg, self.bias, self.scale = wg, bias, scale

    def forward(self, x, out=None):
        """the whole MoE on the GPU (graph-capturable): prep (router, top-8, table, x quant), gate/up, down"""
        import torch

        from . import dprep

        M = x.shape[0]
        assert M <= MAXM
        mt = 1 if M <= 16 else 2
        out = torch.empty(M, H, dtype=torch.bfloat16, device=x.device) if out is None else out
        dprep.prep(x, self.wg, self.bias, self.scale, self.pw, self, self.xq, self.xs)
        self.ug(mt, self.xq, self.xs, None, M, None)
        _kernel("dn", mt)(H // (16 * DN_NT), 64 * NW_DN, w2=self.w2, s2=self.s2, hq=self.hq, hs=self.hs,
                          elist=self.elist, picks=self.picks, out=out, m=M, pad=0, tmask=self.tmask, nep=self.ne)
        return out

    def prep(self, x, ids, tw):
        """torch prep (host sync: ne): MXFP8 (MXFP6) x, touched experts, picks"""
        import torch

        M = x.shape[0]
        xq, xs = mxfp8_x(x) if ACT == "fp8" else mxfp6_x(x)
        el = torch.unique(ids)
        ne = el.numel()
        self.elist[:ne] = el.int()
        self.picks.fill_(-1)
        flat = ids.reshape(-1)
        pos = torch.searchsorted(el, flat)
        tok = torch.arange(M, device=x.device).repeat_interleave(TOPK)
        p = torch.arange(M * TOPK, device=x.device, dtype=torch.int32)
        self.picks[pos, tok] = p
        self.wtab.zero_()
        self.wtab[pos, tok] = tw.float().reshape(-1)
        self.tmask.zero_()                                                       # (past ne: the down kernel's dummies)
        bits = torch.zeros(ne, dtype=torch.int64, device=x.device)
        bits.index_add_(0, pos, (1 << tok).to(torch.int64))
        self.tmask[:ne] = bits.to(torch.int32) if M < 32 else (bits - ((bits >> 31) << 32)).to(torch.int32)
        self.ne.fill_(ne)
        return xq, xs, ne

    def ug(self, mt, xq, xs, ne, M, twf):
        if UG == "ug2":
            g = GRID_UG
            _kernel("ug2", mt)(g, 64 * nw_ug(mt), w13=self.w13, s13=self.s13, xq=xq, xs=xs, elist=self.elist,
                               picks=self.picks, wtab=self.wtab, hq=self.hq, hs=self.hs, m=M, tmask=self.tmask,
                               nep=self.ne, ncta=g)
        else:
            _kernel("ug", mt)(ne * 16, 64 * nw_ug(mt), w13=self.w13, s13=self.s13, xq=xq, xs=xs, elist=self.elist,
                              picks=self.picks, tw=twf, hq=self.hq, hs=self.hs, m=M, tmask=self.tmask)

    def __call__(self, x, ids, tw, out=None):
        import torch

        M = x.shape[0]
        assert M <= MAXM and ids.shape == (M, TOPK)
        mt = 1 if M <= 16 else 2
        out = torch.empty(M, H, dtype=torch.bfloat16, device=x.device) if out is None else out
        xq, xs, ne = self.prep(x, ids, tw)
        twf = tw.float().contiguous()
        self.ug(mt, xq, xs, ne, M, twf)
        _kernel("dn", mt)(H // (16 * DN_NT), 64 * NW_DN, w2=self.w2, s2=self.s2, hq=self.hq, hs=self.hs, elist=self.elist,
                          picks=self.picks, out=out, m=M, pad=0, tmask=self.tmask, nep=self.ne)
        return out
