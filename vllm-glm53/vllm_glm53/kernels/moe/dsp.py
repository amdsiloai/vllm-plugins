"""Decode MoE routing + sort for 17-128 rows in aiter's a4w4 "aux" layout, gfx950 asm, one persistent launch:
replaces vLLM's router GEMM (hipBLASLt), aiter's biased grouped top-k and its two Opus sort launches (+ the output
fill) in front of aiter's `flydsl_mxmoe_g1...f16in` / `flydsl_moe2_layout...atomic_sbm16` expert stages.

    dsp.route(x, wg, bias, scale, ws)         # -> ws's sorted buffers; ws.out zeroed (the stages accumulate into it)

Phases (256 CTAs, one per CU, 8 waves):
- P: router partials part[S][t][e] (16 expert tiles x 4 K splits x the 16-token tiles, a CTA loops over its items;
  bf16 MFMA, the 8 waves summed in order, dmf's phase P); every CTA zeroes its share of the output and the masks.
- grid barrier (dmf's).
- T: row t on wave t % 8 of CTA t / 8: the 4 partials summed in split order, sigmoid + bias, top-8 on 64-bit keys
  (ties to the lowest id), weights s / sum x scale; per pick: atomic_or of the token's bit into mask[e], weight and
  slot into wt[e][t] / sl[e][t].
- grid barrier.
- S (wave 0 of CTA e, CTA 0 also the shared expert 256): counts by popcount, a wave scan of the 16-row blocks, the
  expert's rows in token order: sorted_token_ids = t | slot << 24, sorted_weights, m_indices = t; padding to 16 rows
  with M | 9 << 24, 0, M; sorted_expert_ids per block; CTA 0: num_valid_ids = (16 x blocks, M).
"""

import os

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402
from . import dmf

H, NE, TOPK, MAXR, NCTA, NW = 6144, 257, 9, 256, 256, 8
_B = {"blk": 16, "ntt": 1, "big": False}                         # sort block (16 / 32), token tiles an item, > 128
#                                                                   rows' router (phase_p_big); source()
NSB = 16                                                          # K splits of phase_p_big
KNOCK = frozenset(x for x in os.environ.get("DSP_KNOCK", "").split(",") if x)   # timing only: zero, gemm, bar
KA = KArgs(("x", "ptr"), ("wg", "ptr"), ("bias", "ptr"), ("part", "ptr"), ("bar", "ptr"), ("scale", "u32"), ("m", "u32"),
           ("mask", "ptr"), ("wt", "ptr"), ("sl", "ptr"), ("sids", "ptr"), ("sw", "ptr"), ("seids", "ptr"),
           ("nvalid", "ptr"), ("midx", "ptr"), ("out", "ptr"), ("tids", "ptr"), ("tws", "ptr"))
assert KA.off["m"] == 44 and KA.off["out"] == 112 and KA.off["tws"] == 128
S_X, S_WG, S_BI, S_PA, S_SC, S_M, S_MK, S_WT, S_SL = 4, 6, 8, 10, 14, 15, 16, 18, 20
S_SI, S_SW, S_SE, S_NV, S_MI, S_OUT, S_TI, S_TW = 22, 24, 26, 28, 30, 32, 34, 36
S_BAR, S_WV, S_T, S_EJ = dmf.S_BAR, dmf.S_WV, dmf.S_T, dmf.S_EJ   # 38:39, 42, 44..59, 60..67 (the barrier's own)
MKW = MAXR // 32                                                  # mask dwords per expert
PSTR = MAXR * 256 * 4                                             # bytes per K split of the partials


def _nops(A, n):
    for _ in range(n // 8):
        A("  s_nop 7")
    if n % 8:
        A(f"  s_nop {n % 8 - 1}")


def phase_p(A):
    KJ = 1536 // NW // 32
    V_L, V_R, V_G, V_T, V_ACC, V_A = 1, 2, 3, 4, 8, 24             # acc 4 NTT (<= 16), gate rows 4 KJ
    V_B = V_A + 4 * KJ                                            # x: 4 KJ NTT
    A(f"  v_and_b32 v{V_L}, 63, v0")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    # zero the output [M, 6144] bf16 (48 M B a CTA: thread i: 16 B at b 48 M + 16 i) and the masks (sc0 sc1)
    A(f"  s_mul_i32 s{S_T}, s{S_M}, {0 if 'zero' in KNOCK else 48}")
    A(f"  s_mul_i32 s{S_T + 1}, s2, s{S_T}")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v0")
    A(f"  v_cmp_gt_u32 vcc, s{S_T}, v{V_T}")
    A(f"  v_add_u32 v{V_T}, s{S_T + 1}, v{V_T}")
    for i in range(4):
        A(f"  v_mov_b32 v{V_ACC + i}, 0")
    for q in range(-(-48 * MAXR // (64 * NW * 16))):                 # passes of 8 KB
        if q:
            A(f"  v_add_u32 v{V_T + 2}, {64 * NW * 16 * q}, v{V_T + 3}")
            A(f"  v_cmp_gt_u32 vcc, s{S_T}, v{V_T + 2}")
            A(f"  v_add_u32 v{V_T + 2}, s{S_T + 1}, v{V_T + 2}")
        else:
            A(f"  v_lshlrev_b32 v{V_T + 3}, 4, v0")
            A(f"  v_mov_b32 v{V_T + 2}, v{V_T}")
        A(f"  s_and_saveexec_b64 s[{S_T + 2}:{S_T + 3}], vcc")
        A(f"  global_store_dwordx4 v{V_T + 2}, v[{V_ACC}:{V_ACC + 3}], s[{S_OUT}:{S_OUT + 1}]")
        A(f"  s_mov_b64 exec, s[{S_T + 2}:{S_T + 3}]")
        A("  s_mov_b64 exec, -1")
    A(f"  s_cmp_eq_u32 s2, 0")                                     # CTA 0: the masks (257 x MKW dwords)
    A("  s_cbranch_scc0 .Ld_nomask")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v0")
    for q in range(-(-NE * MKW * 4 // (64 * NW * 16))):
        A(f"  v_cmp_gt_u32 vcc, {NE * MKW * 4 - 64 * NW * 16 * q}, v{V_T}")
        A(f"  s_and_saveexec_b64 s[{S_T + 2}:{S_T + 3}], vcc")
        A(f"  global_store_dwordx4 v{V_T}, v[{V_ACC}:{V_ACC + 3}], s[{S_MK}:{S_MK + 1}] offset:{0} sc0 sc1"
          if q == 0 else f"  global_store_dwordx4 v{V_T + 1}, v[{V_ACC}:{V_ACC + 3}], s[{S_MK}:{S_MK + 1}] sc0 sc1")
        A(f"  s_mov_b64 exec, -1")
        A(f"  v_add_u32 v{V_T + 1}, {64 * NW * 16 * (q + 1)}, v{V_T}")
    A(".Ld_nomask:")
    A("  s_mov_b64 exec, -1")
    if "gemm" in KNOCK:
        A(".Ld_pdone:")
        A("  s_waitcnt vmcnt(0)")
        return
    if _B["big"]:
        phase_p_big(A)
        return
    # router items it = b, b + 256, ... < 64 ceil(M / (16 NTT)): expert tile it % 16, K split (it / 16) % 4, token
    # group it / 64 = NTT tiles of 16 sharing the gate rows (NTT = 1 / 2 / 4 at <= 64 / 128 / 256 rows: <= 256 items)
    NTT = _B["ntt"]
    A(f"  s_add_u32 s{S_T + 12}, s{S_M}, {16 * NTT - 1}")
    A(f"  s_lshr_b32 s{S_T + 12}, s{S_T + 12}, {(16 * NTT).bit_length() - 1}")
    A(f"  s_lshl_b32 s{S_T + 12}, s{S_T + 12}, 6")                  # items
    A(f"  s_mov_b32 s{S_T + 13}, s2")
    A(".Ld_ploop:")
    A(f"  s_cmp_ge_u32 s{S_T + 13}, s{S_T + 12}")
    A("  s_cbranch_scc1 .Ld_pdone")
    A(f"  s_and_b32 s{S_T + 14}, s{S_T + 13}, 15")                 # expert tile
    A(f"  s_bfe_u32 s{S_T + 15}, s{S_T + 13}, 0x20004")             # split (bits 4..5)
    A(f"  s_lshr_b32 s{S_T + 11}, s{S_T + 13}, 6")
    A(f"  s_mul_i32 s{S_T + 11}, s{S_T + 11}, {NTT}")               # first 16-token tile
    A(f"  s_mul_i32 s{S_T}, s{S_T + 15}, {1536 * 2}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_WV}, {1536 // NW * 2}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")                    # k0 bytes
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_G}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 14}, 4")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_R}")                # expert row
    A(f"  v_mul_u32_u24 v{V_T + 1}, {H * 2}, v{V_T + 1}")
    A(f"  v_add_u32 v{V_T + 1}, v{V_T}, v{V_T + 1}")
    for j in range(KJ):
        A(f"  global_load_dwordx4 v[{V_A + 4 * j}:{V_A + 4 * j + 3}], v{V_T + 1}, s[{S_WG}:{S_WG + 1}] offset:{64 * j}")
    A(f"  s_sub_u32 s{S_T + 3}, s{S_M}, 1")
    for tt in range(NTT):
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 11}, {tt}")
        A(f"  s_lshl_b32 s{S_T + 4}, s{S_T + 4}, 4")
        A(f"  v_add_u32 v{V_T + 2}, s{S_T + 4}, v{V_R}")            # token 16 tile + r, clamped
        A(f"  v_min_u32 v{V_T + 2}, s{S_T + 3}, v{V_T + 2}")
        A(f"  v_mul_u32_u24 v{V_T + 2}, {H * 2}, v{V_T + 2}")
        A(f"  v_add_u32 v{V_T + 2}, v{V_T}, v{V_T + 2}")
        for j in range(KJ):
            b = V_B + 4 * (KJ * tt + j)
            A(f"  global_load_dwordx4 v[{b}:{b + 3}], v{V_T + 2}, s[{S_X}:{S_X + 1}] offset:{64 * j}")
    A("  s_waitcnt vmcnt(0)")
    for tt in range(NTT):
        acc = V_ACC + 4 * tt
        for j in range(KJ):
            A(f"  v_mfma_f32_16x16x32_bf16 v[{acc}:{acc + 3}], v[{V_A + 4 * j}:{V_A + 4 * j + 3}], "
              f"v[{V_B + 4 * (KJ * tt + j)}:{V_B + 4 * (KJ * tt + j) + 3}], " + ("0" if j == 0 else f"v[{acc}:{acc + 3}]"))
    _nops(A, 16)
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  s_mul_i32 s{S_T}, s{S_WV}, {1024 * NTT}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")
    for tt in range(NTT):
        A(f"  ds_write_b128 v{V_T}, v[{V_ACC + 4 * tt}:{V_ACC + 4 * tt + 3}] offset:{1024 * tt}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Ld_pnext")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for w in range(1, NW):
        for tt in range(NTT):
            A(f"  ds_read_b128 v[{V_A + 4 * tt}:{V_A + 4 * tt + 3}], v{V_T} offset:{1024 * (NTT * w + tt)}")
        A("  s_waitcnt lgkmcnt(0)")
        for i in range(4 * NTT):
            A(f"  v_add_f32 v{V_ACC + i}, v{V_ACC + i}, v{V_A + i}")
    # part[S][t][16 T + 4 g + i] for t = 16 tile + r < M
    for tt in range(NTT):
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 11}, {tt}")
        A(f"  s_lshl_b32 s{S_T + 4}, s{S_T + 4}, 4")
        A(f"  v_add_u32 v{V_T + 1}, s{S_T + 4}, v{V_R}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T + 1}")
        A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
        A(f"  v_lshlrev_b32 v{V_T + 1}, 10, v{V_T + 1}")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 15}, {PSTR}")
        A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_T + 1}")
        A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 14}, 6")
        A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_T + 1}")
        A(f"  v_lshl_add_u32 v{V_T + 1}, v{V_G}, 4, v{V_T + 1}")
        A(f"  global_store_dwordx4 v{V_T + 1}, v[{V_ACC + 4 * tt}:{V_ACC + 4 * tt + 3}], s[{S_PA}:{S_PA + 1}] sc0 sc1")
        A("  s_mov_b64 exec, -1")
    A(".Ld_pnext:")
    A("  s_barrier")                                                # (LDS reused by the next item)
    A(f"  s_add_u32 s{S_T + 13}, s{S_T + 13}, {NCTA}")
    A("  s_branch .Ld_ploop")
    A(".Ld_pdone:")
    A("  s_waitcnt vmcnt(0)")


def phase_p_big(A):
    """> 128 rows: one item a CTA, b = (K split S of 384 = b / 16, token tile ti of 64 = (b / 4) % 4,
    expert tile ei of 64 = b % 4): x and gate rows read once a split (~144 KB a CU, not ~240 KB of 16 x 16 tiles x 4
    splits). Wave = (K quarter kq = w % 4 of 96, expert half hf = w / 4): 2 expert x 4 token tiles of 16, 3 K steps,
    operands straight from memory (rows past M read row M - 1); the 4 quarters summed in order through LDS, wave (hf,
    kq) storing tiles 2 kq, 2 kq + 1 of its half to part[S][t][e]"""
    V_L, V_R, V_G, V_T = 1, 2, 3, 4                               # V_T .. + 7
    V_ACC, V_A, V_B = 12, 44, 68                                  # 8 tiles x 4; gate 2 x 3 x 4; x 4 x 3 x 4
    A(f"  s_bfe_u32 s{S_T + 11}, s2, 0x20002")                    # ti
    A(f"  s_lshl_b32 s{S_T + 11}, s{S_T + 11}, 6")                # t0
    A(f"  s_cmp_ge_u32 s{S_T + 11}, s{S_M}")
    A("  s_cbranch_scc1 .Ld_pdone")
    A(f"  s_and_b32 s{S_T + 14}, s2, 3")                          # ei
    A(f"  s_lshr_b32 s{S_T + 15}, s2, 4")                         # S
    A(f"  s_and_b32 s{S_T + 9}, s{S_WV}, 3")                      # kq
    A(f"  s_lshr_b32 s{S_T + 10}, s{S_WV}, 2")                    # hf
    A(f"  s_mul_i32 s{S_T}, s{S_T + 15}, {6144 // NSB * 2}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_T + 9}, {6144 // NSB // 4 * 2}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")                  # k0 bytes
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_G}")
    A(f"  v_add_u32 v{V_T}, s{S_T}, v{V_T}")                      # + 16 g
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 14}, 6")
    A(f"  s_lshl_b32 s{S_T + 3}, s{S_T + 10}, 5")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")          # the wave's first expert
    A(f"  v_add_u32 v{V_T + 1}, s{S_T + 2}, v{V_R}")
    A(f"  v_mul_u32_u24 v{V_T + 1}, {H * 2}, v{V_T + 1}")
    A(f"  v_add_u32 v{V_T + 1}, v{V_T}, v{V_T + 1}")
    A(f"  v_add_u32 v{V_T + 2}, {16 * H * 2}, v{V_T + 1}")
    for et in range(2):
        for j in range(3):
            a = V_A + 12 * et + 4 * j
            A(f"  global_load_dwordx4 v[{a}:{a + 3}], v{V_T + 1 + et}, s[{S_WG}:{S_WG + 1}] offset:{64 * j}")
    A(f"  s_sub_u32 s{S_T + 3}, s{S_M}, 1")
    for tt in range(4):
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 11}, {16 * tt}")
        A(f"  v_add_u32 v{V_T + 3}, s{S_T + 4}, v{V_R}")
        A(f"  v_min_u32 v{V_T + 3}, s{S_T + 3}, v{V_T + 3}")
        A(f"  v_mul_u32_u24 v{V_T + 3}, {H * 2}, v{V_T + 3}")
        A(f"  v_add_u32 v{V_T + 4 + tt}, v{V_T}, v{V_T + 3}")
        for j in range(3):
            b = V_B + 12 * tt + 4 * j
            A(f"  global_load_dwordx4 v[{b}:{b + 3}], v{V_T + 4 + tt}, s[{S_X}:{S_X + 1}] offset:{64 * j}")
    A("  s_waitcnt vmcnt(0)")
    for j in range(3):
        for et in range(2):
            for tt in range(4):
                acc = V_ACC + 4 * (4 * et + tt)
                A(f"  v_mfma_f32_16x16x32_bf16 v[{acc}:{acc + 3}], v[{V_A + 12 * et + 4 * j}:{V_A + 12 * et + 4 * j + 3}], "
                  f"v[{V_B + 12 * tt + 4 * j}:{V_B + 12 * tt + 4 * j + 3}], " + ("0" if j == 0 else f"v[{acc}:{acc + 3}]"))
    _nops(A, 16)
    # LDS [w = 4 hf + kq][tile 8][lane] x 16 B
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  s_lshl_b32 s{S_T}, s{S_WV}, 13")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T}, v{V_T}")
    for tl in range(8):
        A(f"  ds_write_b128 v{V_T + 1}, v[{V_ACC + 4 * tl}:{V_ACC + 4 * tl + 3}] offset:{1024 * tl}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    # tiles 2 kq + u of half hf: the quarters q = 0..3 at (4 hf + q) 8 KB + (2 kq + u) KB, summed in order
    A(f"  s_lshl_b32 s{S_T}, s{S_T + 10}, 15")
    A(f"  s_lshl_b32 s{S_T + 1}, s{S_T + 9}, 11")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")
    A(f"  v_add_u32 v{V_T + 1}, s{S_T}, v{V_T}")
    for u in range(2):
        for q in range(4):
            r = V_B + 4 * (4 * u + q)
            A(f"  ds_read_b128 v[{r}:{r + 3}], v{V_T + 1} offset:{8192 * q + 1024 * u}")
    A("  s_waitcnt lgkmcnt(0)")
    for u in range(2):
        for i in range(4):
            d = V_ACC + 4 * u + i
            A(f"  v_add_f32 v{d}, v{V_B + 16 * u + i}, v{V_B + 16 * u + 4 + i}")
            for q in (2, 3):
                A(f"  v_add_f32 v{d}, v{d}, v{V_B + 16 * u + 4 * q + i}")
    # part[S][t][e]: tile 2 kq + u = (et = kq / 2, tt = 2 (kq % 2) + u): t = t0 + 16 tt + l16 (< M), e = 64 ei + 32 hf
    # + 16 et + 4 g
    A(f"  s_lshr_b32 s{S_T + 5}, s{S_T + 9}, 1")                  # et
    A(f"  s_lshl_b32 s{S_T + 5}, s{S_T + 5}, 4")
    A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, s{S_T + 2}")          # the tile's first expert
    A(f"  s_lshl_b32 s{S_T + 5}, s{S_T + 5}, 2")
    A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 15}, {PSTR}")
    A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, s{S_T + 6}")          # + S PSTR
    A(f"  s_and_b32 s{S_T + 7}, s{S_T + 9}, 1")
    A(f"  s_lshl_b32 s{S_T + 7}, s{S_T + 7}, 5")
    A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, s{S_T + 11}")         # t0 + 32 (kq % 2)
    for u in range(2):
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 7}, {16 * u}")
        A(f"  v_add_u32 v{V_T + 2}, s{S_T + 4}, v{V_R}")
        A(f"  v_cmp_gt_u32 vcc, s{S_M}, v{V_T + 2}")
        A(f"  s_and_saveexec_b64 s[{S_T}:{S_T + 1}], vcc")
        A(f"  v_lshlrev_b32 v{V_T + 2}, 10, v{V_T + 2}")
        A(f"  v_add_u32 v{V_T + 2}, s{S_T + 5}, v{V_T + 2}")
        A(f"  v_lshl_add_u32 v{V_T + 2}, v{V_G}, 4, v{V_T + 2}")
        A(f"  global_store_dwordx4 v{V_T + 2}, v[{V_ACC + 4 * u}:{V_ACC + 4 * u + 3}], s[{S_PA}:{S_PA + 1}] sc0 sc1")
        A("  s_mov_b64 exec, -1")
    A(".Ld_pdone:")
    A("  s_waitcnt vmcnt(0)")


def phase_t(A):
    """row t = 8 b + w: top-8 into the global tables"""
    V_L, V_TT = 1, 4
    VB4, VS4, VQ4, VX = 24, 28, 32, 36                            # bias, s, s + bias, partials 4 x 4
    K, M_, T_ = 56, 64, 66                                        # 4 keys (f64), max, temp
    V_E4, V_Z, V_NI = V_TT + 9, V_TT + 10, V_TT + 11
    A(f"  s_lshl_b32 s{S_T + 10}, s2, 3")
    A(f"  s_add_u32 s{S_T + 10}, s{S_T + 10}, s{S_WV}")             # row t
    A(f"  s_cmp_ge_u32 s{S_T + 10}, s{S_M}")
    A("  s_cbranch_scc1 .Ld_tdone")
    A(f"  v_lshlrev_b32 v{V_TT}, 4, v{V_L}")
    A(f"  global_load_dwordx4 v[{VB4}:{VB4 + 3}], v{V_TT}, s[{S_BI}:{S_BI + 1}]")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 10}, 10")
    A(f"  v_add_u32 v{V_TT + 1}, s{S_T + 2}, v{V_TT}")
    NS = NSB if _B["big"] else 4
    VP = 100 if _B["big"] else VX                                 # the splits' partials (16 x 4 past the keys)
    for S in range(NS):
        if S:
            A(f"  v_add_u32 v{V_TT + 1}, {PSTR}, v{V_TT + 1}")
        A(f"  global_load_dwordx4 v[{VP + 4 * S}:{VP + 4 * S + 3}], v{V_TT + 1}, s[{S_PA}:{S_PA + 1}] sc0 sc1")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_lshlrev_b32 v{V_E4}, 2, v{V_L}")
    A(f"  v_mov_b32 v{V_Z}, 0")
    A(f"  v_mov_b32 v{V_NI}, 0xfff00000")
    for i in range(4):
        x_ = VX + i
        if VP != VX:
            A(f"  v_mov_b32 v{x_}, v{VP + i}")
        for S in range(1, NS):
            A(f"  v_add_f32 v{x_}, v{x_}, v{VP + 4 * S + i}")
        A(f"  v_mul_f32 v{VS4 + i}, 0xbfb8aa3b, v{x_}")
        A(f"  v_exp_f32 v{VS4 + i}, v{VS4 + i}")
        A("  s_nop 0")
        A(f"  v_add_f32 v{VS4 + i}, 1.0, v{VS4 + i}")
        A(f"  v_rcp_f32 v{VS4 + i}, v{VS4 + i}")
        A("  s_nop 0")
        A(f"  v_add_f32 v{VQ4 + i}, v{VS4 + i}, v{VB4 + i}")
    # s -> LDS [w][256] (this wave's row) for the weights
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_WV}, 10")
    A(f"  v_lshlrev_b32 v{V_TT + 2}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_TT + 2}, s{S_T + 2}, v{V_TT + 2}")
    A(f"  ds_write_b128 v{V_TT + 2}, v[{VS4}:{VS4 + 3}]")
    for i in range(4):
        k = K + 2 * i
        A(f"  v_cvt_f64_f32 v[{k}:{k + 1}], v{VQ4 + i}")
        A(f"  v_sub_u32 v{V_TT + 4}, {255 - i}, v{V_E4}")
        A(f"  v_add_u32 v{V_TT + 5}, {i}, v{V_E4}")
        A(f"  v_cmp_gt_f32 vcc, 0, v{VQ4 + i}")
        A(f"  v_cndmask_b32 v{V_TT + 4}, v{V_TT + 4}, v{V_TT + 5}, vcc")
        A(f"  v_or_b32 v{k}, v{k}, v{V_TT + 4}")
    for j in range(8):
        A(f"  v_max_f64 v[{M_}:{M_ + 1}], v[{K}:{K + 1}], v[{K + 2}:{K + 3}]")
        A(f"  v_max_f64 v[{T_}:{T_ + 1}], v[{K + 4}:{K + 5}], v[{K + 6}:{K + 7}]")
        A(f"  v_max_f64 v[{M_}:{M_ + 1}], v[{M_}:{M_ + 1}], v[{T_}:{T_ + 1}]")
        for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_ror:4", "row_ror:8"):
            A("  s_nop 1")
            A(f"  v_mov_b32_dpp v{T_}, v{M_} {ctl} row_mask:0xf bank_mask:0xf")
            A(f"  v_mov_b32_dpp v{T_ + 1}, v{M_ + 1} {ctl} row_mask:0xf bank_mask:0xf")
            A(f"  v_max_f64 v[{M_}:{M_ + 1}], v[{M_}:{M_ + 1}], v[{T_}:{T_ + 1}]")
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            A(f"  v_mov_b32 v{T_}, v{M_}")
            A(f"  v_mov_b32 v{T_ + 1}, v{M_ + 1}")
            A("  s_nop 1")
            A(f"  {sw} v{M_}, v{T_}")
            A(f"  {sw} v{M_ + 1}, v{T_ + 1}")
            A("  s_nop 3")
            A(f"  v_max_f64 v[{M_}:{M_ + 1}], v[{M_}:{M_ + 1}], v[{T_}:{T_ + 1}]")
        A("  s_nop 0")
        A(f"  v_readfirstlane_b32 s{S_T + 2}, v{M_}")
        A(f"  v_readfirstlane_b32 s{S_T + 3}, v{M_ + 1}")
        for i in range(4):
            k = K + 2 * i
            A(f"  v_cmp_eq_f64 vcc, v[{k}:{k + 1}], v[{M_}:{M_ + 1}]")
            A(f"  v_cndmask_b32 v{k}, v{k}, v{V_Z}, vcc")
            A(f"  v_cndmask_b32 v{k + 1}, v{k + 1}, v{V_NI}, vcc")
        A("  s_nop 4")
        A(f"  s_and_b32 s{S_T + 6}, s{S_T + 2}, 255")
        A(f"  s_sub_u32 s{S_T + 7}, 255, s{S_T + 6}")
        A(f"  s_cmp_lt_i32 s{S_T + 3}, 0")
        A(f"  s_cselect_b32 s{S_EJ + j}, s{S_T + 6}, s{S_T + 7}")
    # lane 0: s of the picks from LDS, weights s / sum x scale (dprep's order); tables + the mask bit (device scope)
    SV, T0, T1, T2, T3 = K, M_, M_ + 1, T_, T_ + 1
    A("  s_mov_b64 exec, 1")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_WV}, 10")
    for j in range(8):
        A(f"  s_lshl_b32 s{S_T + 3}, s{S_EJ + j}, 2")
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
    A(f"  s_and_b32 s{S_T + 4}, s{S_T + 10}, 31")
    A(f"  s_lshl_b32 s{S_T + 4}, 1, s{S_T + 4}")
    A(f"  v_mov_b32 v{T1}, s{S_T + 4}")                              # the token's bit
    A(f"  s_lshr_b32 s{S_T + 5}, s{S_T + 10}, 5")
    A(f"  s_lshl_b32 s{S_T + 5}, s{S_T + 5}, 2")                    # its mask dword offset
    for j in range(8):
        A(f"  v_mul_f32 v{T2}, v{SV + j}, v{T0}")
        A(f"  s_mul_i32 s{S_T + 6}, s{S_EJ + j}, {MKW * 4}")
        A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_T + 5}")
        A(f"  v_mov_b32 v{T3}, s{S_T + 6}")
        A(f"  global_atomic_or v{T3}, v{T1}, s[{S_MK}:{S_MK + 1}] sc1")
        A(f"  s_mul_i32 s{S_T + 6}, s{S_EJ + j}, {MAXR * 4}")       # wt / sl [e][t]
        A(f"  s_lshl_b32 s{S_T + 7}, s{S_T + 10}, 2")
        A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_T + 7}")
        A(f"  v_mov_b32 v{T3}, s{S_T + 6}")
        A(f"  global_store_dword v{T3}, v{T2}, s[{S_WT}:{S_WT + 1}] sc0 sc1")
        A(f"  v_mov_b32 v{T2}, {j}")
        A(f"  global_store_dword v{T3}, v{T2}, s[{S_SL}:{S_SL + 1}] sc0 sc1")
    # vLLM's top-k [t][9] (slot j = our pick order; 8 = the shared expert 256, weight 1)
    A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 10}, {4 * TOPK}")
    for j in range(TOPK):
        A(f"  v_mov_b32 v{T3}, s{S_T + 6}")
        if j < 8:
            A(f"  v_mul_f32 v{T2}, v{SV + j}, v{T0}")
            A(f"  v_mov_b32 v{T1}, s{S_EJ + j}")
        else:
            A(f"  v_mov_b32 v{T2}, 1.0")
            A(f"  v_mov_b32 v{T1}, 256")
        A(f"  global_store_dword v{T3}, v{T1}, s[{S_TI}:{S_TI + 1}] offset:{4 * j}")
        A(f"  global_store_dword v{T3}, v{T2}, s[{S_TW}:{S_TW + 1}] offset:{4 * j}")
    A("  s_mov_b64 exec, -1")
    A(".Ld_tdone:")
    A("  s_waitcnt vmcnt(0)")


def phase_s(A):
    """wave 0 of CTA b: expert b's rows (CTA 0 also the shared expert's, last)"""
    V_L = 1
    V_C, V_SC, V_TMP = 4, 12, 20                                  # counts of experts 4 l .. 4 l + 3; scan; temps
    A(f"  s_cmp_eq_u32 s{S_WV}, 0")
    A("  s_cbranch_scc0 .Ld_sdone")
    # counts: lane l, experts 4 l + i (masks: MKW dwords each, 16 B loads)
    A(f"  v_mul_u32_u24 v{V_TMP}, {4 * MKW * 4}, v{V_L}")
    for i in range(4):
        for q in range(MKW // 4):
            A(f"  global_load_dwordx4 v[{V_TMP + 4 + 4 * q}:{V_TMP + 7 + 4 * q}], v{V_TMP}, s[{S_MK}:{S_MK + 1}] "
              f"offset:{MKW * 4 * i + 16 * q} sc0 sc1")
        A("  s_waitcnt vmcnt(0)")
        A(f"  v_bcnt_u32_b32 v{V_C + i}, v{V_TMP + 4}, 0")
        for d in range(1, MKW):
            A(f"  v_bcnt_u32_b32 v{V_C + i}, v{V_TMP + 4 + d}, v{V_C + i}")
    # blocks per expert, the lane's sum, an inclusive wave scan (row_shr 1 2 4 8, row_bcast 15 / 31)
    BLK, LB = _B["blk"], _B["blk"].bit_length() - 1
    for i in range(4):
        A(f"  v_add_u32 v{V_C + 4 + i}, {BLK - 1}, v{V_C + i}")
        A(f"  v_lshrrev_b32 v{V_C + 4 + i}, {LB}, v{V_C + 4 + i}")
    A(f"  v_add_u32 v{V_SC}, v{V_C + 4}, v{V_C + 5}")
    A(f"  v_add3_u32 v{V_SC}, v{V_SC}, v{V_C + 6}, v{V_C + 7}")
    A(f"  v_mov_b32 v{V_SC + 1}, v{V_SC}")                           # the lane's own sum
    for ctl in ("row_shr:1", "row_shr:2", "row_shr:4", "row_shr:8"):
        A("  s_nop 1")
        A(f"  v_add_u32_dpp v{V_SC}, v{V_SC}, v{V_SC} {ctl} row_mask:0xf bank_mask:0xf bound_ctrl:0")
    A("  s_nop 1")
    A(f"  v_add_u32_dpp v{V_SC}, v{V_SC}, v{V_SC} row_bcast:15 row_mask:0xa bank_mask:0xf")
    A("  s_nop 1")
    A(f"  v_add_u32_dpp v{V_SC}, v{V_SC}, v{V_SC} row_bcast:31 row_mask:0xc bank_mask:0xf")
    A("  s_nop 1")
    A(f"  v_sub_u32 v{V_SC + 2}, v{V_SC}, v{V_SC + 1}")              # exclusive: blocks before expert 4 l
    A("  s_nop 4")
    A(f"  v_readlane_b32 s{S_T + 8}, v{V_SC}, 63")                    # routed blocks in all
    # expert e = b (b < 256): its count and first block: lane e / 4, slot e % 4
    A(f"  s_lshr_b32 s{S_T + 9}, s2, 2")
    A(f"  s_and_b32 s{S_T + 10}, s2, 3")
    A("  s_nop 4")
    A(f"  v_readlane_b32 s{S_T + 2}, v{V_SC + 2}, s{S_T + 9}")
    for i in range(4):
        A(f"  v_readlane_b32 s{S_T + 3 + i}, v{V_C + i}, s{S_T + 9}")
    A("  s_nop 4")
    # first block = exclusive + the blocks of slots < e % 4; count = slot e % 4's
    A(f"  s_mov_b32 s{S_T + 1}, s{S_T + 2}")                         # (first block / count: SGPRs emit_rows keeps)
    A(f"  s_mov_b32 s{S_T + 12}, s{S_T + 3}")
    for i in range(1, 4):
        A(f"  s_add_u32 s{S_T + 11}, s{S_T + 2 + i}, {BLK - 1}")
        A(f"  s_lshr_b32 s{S_T + 11}, s{S_T + 11}, {LB}")
        A(f"  s_cmp_ge_u32 s{S_T + 10}, {i}")
        A(f"  s_cselect_b32 s{S_T}, s{S_T + 11}, 0")
        A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, s{S_T}")
        A(f"  s_cmp_eq_u32 s{S_T + 10}, {i}")
        A(f"  s_cselect_b32 s{S_T + 12}, s{S_T + 3 + i}, s{S_T + 12}")
    emit_rows(A, f"s{S_T + 1}", f"s{S_T + 12}", "s2", shared=False)
    A(f"  s_cmp_eq_u32 s2, 0")
    A("  s_cbranch_scc0 .Ld_sdone")
    A(f"  s_mov_b32 s{S_T + 1}, s{S_T + 8}")                         # the shared expert: after every routed block
    A(f"  s_mov_b32 s{S_T + 12}, s{S_M}")
    A(f"  s_mov_b32 s{S_T + 9}, 256")
    emit_rows(A, f"s{S_T + 1}", f"s{S_T + 12}", f"s{S_T + 9}", shared=True)
    # num_valid_ids = (16 x all blocks, M)
    A(f"  s_add_u32 s{S_T + 2}, s{S_M}, {BLK - 1}")
    A(f"  s_lshr_b32 s{S_T + 2}, s{S_T + 2}, {LB}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 8}")
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 2}, {LB}")
    A("  s_mov_b64 exec, 1")
    A(f"  v_mov_b32 v{V_TMP}, 0")
    A(f"  v_mov_b32 v{V_TMP + 2}, s{S_T + 2}")                        # (64-bit tuples: even registers)
    A(f"  v_mov_b32 v{V_TMP + 3}, s{S_M}")
    A(f"  global_store_dwordx2 v{V_TMP}, v[{V_TMP + 2}:{V_TMP + 3}], s[{S_NV}:{S_NV + 1}]")
    A("  s_mov_b64 exec, -1")
    A(".Ld_sdone:")


_tag = [0]


def emit_rows(A, s_blk, s_cnt, s_e, shared):
    """expert s_e's rows from block s_blk on: its s_cnt tokens in order (mask bits; shared: 0 .. M - 1), padding to 16,
    sorted_expert_ids for its blocks"""
    _tag[0] += 1
    tg = _tag[0]
    V_L, V_T = 1, 20
    A(f"  s_cmp_eq_u32 {s_cnt}, 0")
    A(f"  s_cbranch_scc1 .Ld_rdone{tg}")
    BLK, LB = _B["blk"], _B["blk"].bit_length() - 1
    A(f"  s_lshl_b32 s{S_T + 13}, {s_blk}, {LB}")                  # first row
    A(f"  s_mov_b32 s{S_T + 14}, 0")                                 # rows so far
    if not shared:                                                    # the mask (MKW dwords) into v T + 8 ..
        A(f"  s_mul_i32 s{S_T + 15}, {s_e}, {MKW * 4}")
        A(f"  v_mov_b32 v{V_T}, s{S_T + 15}")
        for q in range(MKW // 4):
            A(f"  global_load_dwordx4 v[{V_T + 8 + 4 * q}:{V_T + 11 + 4 * q}], v{V_T}, s[{S_MK}:{S_MK + 1}] "
              f"offset:{16 * q} sc0 sc1")
        A("  s_waitcnt vmcnt(0)")
    for c in range(MAXR // 64):                                       # tokens 64 c + l
        A(f"  v_add_u32 v{V_T + 1}, {64 * c}, v{V_L}")
        A(f"  v_cmp_gt_u32 s[{S_T + 4}:{S_T + 5}], s{S_M}, v{V_T + 1}")
        if not shared:                                                # bit t of the mask: dword t / 32 (c 2 + l / 32)
            A(f"  v_lshrrev_b32 v{V_T + 2}, 5, v{V_L}")
            A(f"  v_cmp_eq_u32 vcc, 0, v{V_T + 2}")
            A(f"  v_cndmask_b32 v{V_T + 3}, v{V_T + 9 + 2 * c}, v{V_T + 8 + 2 * c}, vcc")
            A(f"  v_lshrrev_b32 v{V_T + 3}, v{V_L}, v{V_T + 3}")       # (shift counts mod 32)
            A(f"  v_and_b32 v{V_T + 3}, 1, v{V_T + 3}")
            A(f"  v_cmp_ne_u32 s[{S_T + 2}:{S_T + 3}], 0, v{V_T + 3}")
            _nops(A, 5)
            A(f"  s_and_b64 s[{S_T + 4}:{S_T + 5}], s[{S_T + 4}:{S_T + 5}], s[{S_T + 2}:{S_T + 3}]")
        _nops(A, 5)
        A(f"  s_mov_b64 exec, s[{S_T + 4}:{S_T + 5}]")
        A(f"  s_cbranch_execz .Ld_rskip{tg}_{c}")
        A(f"  v_mbcnt_lo_u32_b32 v{V_T + 4}, s{S_T + 4}, 0")
        A(f"  v_mbcnt_hi_u32_b32 v{V_T + 4}, s{S_T + 5}, v{V_T + 4}")
        A(f"  v_add_u32 v{V_T + 4}, s{S_T + 14}, v{V_T + 4}")
        A(f"  v_add_u32 v{V_T + 4}, s{S_T + 13}, v{V_T + 4}")          # row
        A(f"  v_lshlrev_b32 v{V_T + 4}, 2, v{V_T + 4}")
        if shared:
            A(f"  v_mov_b32 v{V_T + 5}, 1.0")
            A(f"  v_or_b32 v{V_T + 6}, {8 << 24}, v{V_T + 1}")
        else:                                                         # weight / slot of (e, t)
            A(f"  s_mul_i32 s{S_T + 15}, {s_e}, {MAXR * 4}")
            A(f"  v_lshlrev_b32 v{V_T + 7}, 2, v{V_T + 1}")
            A(f"  v_add_u32 v{V_T + 7}, s{S_T + 15}, v{V_T + 7}")
            A(f"  global_load_dword v{V_T + 5}, v{V_T + 7}, s[{S_WT}:{S_WT + 1}] sc0 sc1")
            A(f"  global_load_dword v{V_T + 6}, v{V_T + 7}, s[{S_SL}:{S_SL + 1}] sc0 sc1")
            A("  s_waitcnt vmcnt(0)")
            A(f"  v_lshlrev_b32 v{V_T + 6}, 24, v{V_T + 6}")
            A(f"  v_or_b32 v{V_T + 6}, v{V_T + 6}, v{V_T + 1}")
        A(f"  global_store_dword v{V_T + 4}, v{V_T + 6}, s[{S_SI}:{S_SI + 1}]")
        A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_SW}:{S_SW + 1}]")
        A(f"  global_store_dword v{V_T + 4}, v{V_T + 1}, s[{S_MI}:{S_MI + 1}]")
        A(f".Ld_rskip{tg}_{c}:")
        A(f"  s_bcnt1_i32_b64 s{S_T + 6}, s[{S_T + 4}:{S_T + 5}]")
        A(f"  s_add_u32 s{S_T + 14}, s{S_T + 14}, s{S_T + 6}")
        A("  s_mov_b64 exec, -1")
    # padding rows cnt .. 16 blocks - 1 (lanes j < pad) and the blocks' expert ids (lanes j < blocks)
    A(f"  s_add_u32 s{S_T + 6}, {s_cnt}, {BLK - 1}")
    A(f"  s_lshr_b32 s{S_T + 6}, s{S_T + 6}, {LB}")                   # blocks
    A(f"  s_lshl_b32 s{S_T + 7}, s{S_T + 6}, {LB}")
    A(f"  s_sub_u32 s{S_T + 7}, s{S_T + 7}, {s_cnt}")                 # padding rows (< BLK)
    A(f"  v_cmp_gt_u32 vcc, s{S_T + 7}, v{V_L}")
    A(f"  s_and_saveexec_b64 s[{S_T + 4}:{S_T + 5}], vcc")
    A(f"  s_cbranch_execz .Ld_rnopad{tg}")
    A(f"  v_add_u32 v{V_T + 4}, s{S_T + 13}, v{V_L}")
    A(f"  v_add_u32 v{V_T + 4}, {s_cnt}, v{V_T + 4}")
    A(f"  v_lshlrev_b32 v{V_T + 4}, 2, v{V_T + 4}")
    A(f"  v_mov_b32 v{V_T + 5}, 0")
    A(f"  v_mov_b32 v{V_T + 6}, s{S_M}")
    A(f"  v_or_b32 v{V_T + 7}, {TOPK << 24}, v{V_T + 6}")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 7}, s[{S_SI}:{S_SI + 1}]")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_SW}:{S_SW + 1}]")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 6}, s[{S_MI}:{S_MI + 1}]")
    A(f".Ld_rnopad{tg}:")
    A("  s_mov_b64 exec, -1")
    A(f"  v_cmp_gt_u32 vcc, s{S_T + 6}, v{V_L}")
    A(f"  s_and_saveexec_b64 s[{S_T + 4}:{S_T + 5}], vcc")
    A(f"  v_add_u32 v{V_T + 4}, {s_blk}, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_T + 4}, 2, v{V_T + 4}")
    A(f"  v_mov_b32 v{V_T + 5}, {s_e}")
    A(f"  global_store_dword v{V_T + 4}, v{V_T + 5}, s[{S_SE}:{S_SE + 1}]")
    A("  s_mov_b64 exec, -1")
    A(f".Ld_rdone{tg}:")


def source(blk, ntt, big=False):
    _B["blk"], _B["ntt"], _B["big"] = blk, ntt, big
    c = []
    A = c.append
    name = (f"dsp_route_b{blk}_t{ntt}" + ("_big" if big else "") + (f"_stop{os.environ['DSP_STOP']}" if os.environ.get("DSP_STOP") else "")
            + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx16 s[20:35], s[0:1], 0x40")
    A("  s_load_dwordx2 s[36:37], s[0:1], 0x80")
    A(f"  v_readfirstlane_b32 s{S_WV}, v0")
    A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_mov_b64 s[{S_BAR}:{S_BAR + 1}], s[12:13]")
    stop = os.environ.get("DSP_STOP", "")                       # timing only: end after phase p / t
    phase_p(A)
    if stop == "p":
        A("  s_endpgm")
    if "bar" not in KNOCK:
        dmf.grid_barrier(A, 1)
    phase_t(A)
    if stop == "t":
        A("  s_endpgm")
    if "bar" not in KNOCK:
        dmf.grid_barrier(A, 2)
    phase_s(A)
    A("  s_endpgm")
    return name, kernel_source(name, c, KA, lds=64 * 1024, vgprs=164 if big else max(80, 24 + 4 * (1536 // NW // 32) * (1 + ntt)),
                               agprs=0, sgprs=72, block=64 * NW)


_k = {}


def kernel(blk=16, ntt=1, big=False):
    if (blk, ntt, big) not in _k:
        name, src = source(blk, ntt, big)
        _k[(blk, ntt, big)] = Kernel(name, src, KA)
    return _k[(blk, ntt, big)]


BIG = os.environ.get("DSP_BIG", "1") == "1"                       # > 128 rows: phase_p_big


def ntt_for(M):
    return 1 if M <= 64 else 2 if M <= 128 else 4


def big_for(M):
    return BIG and M > 128


class Work:
    """the routing and sort buffers for <= MAXR rows (aiter's aux sizes at M = MAXR, block 16)"""

    def __init__(self, device):
        import torch

        self.part = torch.empty(NSB * MAXR * 256, dtype=torch.float32, device=device)
        self.bar = torch.zeros(dmf.BAR_BYTES // 4, dtype=torch.int32, device=device)
        self.mask = torch.zeros(NE * MKW, dtype=torch.int32, device=device)
        self.wt = torch.zeros(NE * MAXR, dtype=torch.float32, device=device)
        self.sl = torch.zeros(NE * MAXR, dtype=torch.int32, device=device)
        mx = (MAXR * TOPK + NE * 32 - TOPK + 31) // 32 * 32            # (block 32 needs the most)
        self.sids = torch.empty(mx, dtype=torch.int32, device=device)
        self.sw = torch.empty(mx, dtype=torch.float32, device=device)
        self.seids = torch.empty(mx // 16, dtype=torch.int32, device=device)
        self.nvalid = torch.empty(2, dtype=torch.int32, device=device)
        self.midx = torch.empty(mx, dtype=torch.int32, device=device)
        self.out = torch.empty(MAXR, H, dtype=torch.bfloat16, device=device)
        self.tids = torch.empty(MAXR, TOPK, dtype=torch.int32, device=device)
        self.tws = torch.empty(MAXR, TOPK, dtype=torch.float32, device=device)


# aiter's tuned stages for this shape (aiter/configs/model_configs/glm5_fp4_tuned_fmoe.csv, block 16) by padded M
_K128 = ("flydsl_mxmoe_g1_a4w4_16x128x256_f16in_hpf_nt_xcd4", "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x128_atomic_sbm16")
STAGES = {32: _K128, 64: ("flydsl_mxmoe_g1_a4w4_16x256x256_f16in_nt", _K128[1]), 128: _K128, 256: _K128}


def kernel_names(M):
    p = max(32, 1 << (M - 1).bit_length())
    return STAGES[p]


def route(x, wg, bias, scale, ws, out=None, blk=16):
    """x [M <= 128, 6144] bf16 -> ws.sids / sw / seids / nvalid / midx (aiter's aux sort); out (default ws.out[:M]) zeroed"""
    import struct

    M = x.shape[0]
    assert M <= MAXR
    kernel(blk, ntt_for(M), big_for(M))(NCTA, 64 * NW, x=x, wg=wg, bias=bias, part=ws.part, bar=ws.bar,
             scale=struct.unpack("<I", struct.pack("<f", scale))[0], m=M, mask=ws.mask, wt=ws.wt, sl=ws.sl,
             sids=ws.sids, sw=ws.sw, seids=ws.seids, nvalid=ws.nvalid, midx=ws.midx,
             out=ws.out if out is None else out, tids=ws.tids, tws=ws.tws)
    return ws


def experts(x, w1, w2, w1s, w2s, ws, out):
    """aiter's a4w4 stages on ws's sort: out [M, 6144] bf16 (zeroed by route) += the MoE"""
    from aiter.fused_moe import _mxfp4_a4w4_stage1_fw, _mxfp4_a4w4_stage2_fw

    k1, k2 = kernel_names(x.shape[0])
    a2, a2s = _mxfp4_a4w4_stage1_fw(x, w1, w2, ws.sids, ws.seids, ws.nvalid, None, TOPK, block_m=16, w1_scale=w1s,
                                    sorted_weights=ws.sw, kernelName1=k1, m_indices=ws.midx, moe_buf=out,
                                    interleave=False, swiglu_limit=0.0)
    _mxfp4_a4w4_stage2_fw(a2, w1, w2, ws.sids, ws.seids, ws.nvalid, out, TOPK, w2_scale=w2s, a2_scale=a2s, block_m=16,
                          sorted_weights=ws.sw, kernelName2=k2)
    return out
