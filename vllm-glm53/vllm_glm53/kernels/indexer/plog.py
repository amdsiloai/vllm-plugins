"""The indexer's prefill logits with K tiles shared by 32 rows, gfx950 asm (asm/kmod).

    logits[i, j] = s[j] * sum_h w[i, h] relu(q[i, h] . k[j])     (s[j] > 0: the per-key scale moves out of the sum)

for every key j of the tiles that cover row i's block (the [klo, khi) of its 32-row block; keys outside a row's own
window are written with whatever comes out: aiter's clean_logits=False contract). Output rows have `ostride` floats
(aiter's allocation: N rounded up to 256), so the 256-key tiles never write past a row.

Grid: one CTA of 8 waves per block of <= 32 consecutive rows (blk[b] = row0, nrows, klo (multiple of 256), khi).
Wave w holds rows 4w .. 4w + 3: q as MFMA A operands (32 heads x 128 dims, 16 VGPRs per row) and the head weights of
the lane's 16 output heads. Per tile of 256 keys (32 KB of K + 1 KB of scales, staged in LDS by direct-to-LDS loads,
two buffers; 16-byte chunks XOR-swizzled by key % 8 so the B-operand reads spread over the banks), per 32-key group:
the group's B operands (4 ds_read_b128), per row 2 x v_mfma_f32_32x32x64_f8f6f4 (dims 0-63, 64-127) -> D [32 heads x
32 keys] (lane l: key l % 32, heads 8 (j / 4) + 4 (l / 32) + j % 4), the fold sum_j w_j max(D_j, 0) per lane, then per
row pair one v_permlane32_swap + add (row a in lanes 0-31, row b in 32-63), x the key scale, one store.

v0: correctness first (conservative s_nop after the MFMAs, no MFMA / VALU interleaving).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("q", "ptr"), ("k", "ptr"), ("ksc", "ptr"), ("w", "ptr"), ("out", "ptr"), ("blk", "ptr"),
           ("n_keys", "u32"), ("ostride", "u32"), ("nblk", "u32"))
assert KA.off["blk"] == 40 and KA.off["n_keys"] == 48 and KA.size == 64

KA3 = KArgs(("q", "ptr"), ("k", "ptr"), ("ksc", "ptr"), ("w", "ptr"), ("out", "ptr"), ("blk", "ptr"),
            ("n_keys", "u32"), ("ostride", "u32"), ("nblk", "u32"), ("qp", "ptr"), ("qs", "ptr"), ("mpad", "u32"))
assert KA3.off["qp"] == 64 and KA3.off["mpad"] == 80

VERSION = int(os.environ.get("PLOG_V", "1"))
SPLIT = VERSION in (3, 4)             # the split fold (linear half by scaled MFMAs)
SIDE = VERSION == 4                   # side reads one group ahead
TOPK = VERSION in (5, 6)              # P2: the streaming top-2048 instead of the logits (v2's main loop)
SPLITK = VERSION == 6                 # P2 with key pieces: per-CTA candidates and (value, position) partials, merged after
NOP_V1 = int(os.environ.get("PLOG_NOP", "18"))
KNOCK = frozenset(x for x in os.environ.get("PLOG_KNOCK", "").split(",") if x)   # timing only: fold, mfma, store, dma, lin (v3)   # wait states between the last MFMA and the first fold read
TILE = 256
SBUF = (0, 1024)                      # key-scale buffers (1 KB each)
KBUF = (2048, 34816)                  # K tile buffers (32 KB each); every ds_read immediate offset < 65536
LDS = 67584
# v3 (split fold): q' parts of the CTA's 32 rows [part][row][128 B], the tile's linear half [group][row][key] fp32
QP = 67584                            # 16 KB
LIN = QP + 16384                      # 32 KB
LDS3 = LIN + 32768

# VGPRs
V_TID, V_L, V_L32, V_H = 0, 1, 2, 3   # tid, lane, lane % 32, lane / 32
V_DMA = 4                             # direct-to-LDS source offset of this lane (fixed per tile)
V_BR = (5, 6, 7)                      # B-operand LDS offsets of chunks 1-3 (chunk 0: V_BR0)
V_BR0 = 8
V_SC = 9                              # key-scale LDS offset (4 (l % 32))
V_ST = (10, 11)                       # per row pair: store byte offset of this lane's row
QA = [16 + 16 * r for r in range(4)]  # 16..79
WV = [80 + 16 * r for r in range(4)]  # 80..143
KB = 144                              # 144..159: B operands of the group (MFMA0: 144..151, MFMA1: 152..159)
KB2 = 232                             # 232..247: v2: the next group's B operands (prefetched during this group's MFMAs)
ACCS = [160 + 16 * r for r in range(4)]   # 160..223: one accumulator per row (v1: the group's 8 MFMAs back to back)
ACC = ACCS[0]
T0, T1, T2, T3 = 224, 225, 226, 227
NV = 248
# v3
V_QPR = 228                           # QP + 128 (L % 32) + 16 (L / 32): this lane's A-operand bytes of q' row L % 32
V_LINR = 229                          # LIN + 512 w + 4 L: the linear half of row 4w + 2p + L / 32, key L % 32 (+ 256 p)
V_LINW = 230                          # LIN + 4096 w + 512 (L / 32) + 4 (L % 32): D of the wave's group -> LIN
V_QS = 231                            # e8m0 scales of q' row L % 32, parts 0..3 in bytes 0..3
V_ONE = 248                           # 0x7f7f7f7f: B scale 2^0
LV = (249, 250)                       # per row pair: the linear half of this lane's (row, key)
LV2 = (251, 252)                      # v4: the other group parity's (side reads one group ahead)
NV3 = 253
S_QP, S_QS, S_MPAD = 48, 50, 52

# P2 (TOPK, PLOG_V=5): the streaming top-2048 (fp8 keys with per-key scales). Rows' candidates (value, key) in global
# buffers of CAP entries (cand + row * CAP * 8), compacted by the owning wave through a two-level 11-bit histogram in
# its own 8 KB of LDS; the exact top-2048 at the end (a third level), positions to tk + row * tks (int32), -1 padded.
TOPK_N = 2048
CAP = int(os.environ.get("PTOPK_CAP", "4096"))
HIST = LDS                            # 8 waves x 2048 u32 bins
LDS5 = HIST + 8 * 8192
KA5 = KArgs(("q", "ptr"), ("k", "ptr"), ("ksc", "ptr"), ("w", "ptr"), ("cand", "ptr"), ("blk", "ptr"),
            ("n_keys", "u32"), ("tks", "u32"), ("nblk", "u32"), ("tk", "ptr"), ("ke", "ptr"))
assert KA5.off["cand"] == 32 and KA5.off["tk"] == 64 and KA5.off["ke"] == 72
KA6 = KArgs(("q", "ptr"), ("k", "ptr"), ("ksc", "ptr"), ("w", "ptr"), ("cand", "ptr"), ("blk", "ptr"),
            ("n_keys", "u32"), ("tks", "u32"), ("nblk", "u32"), ("tk", "ptr"), ("ke", "ptr"), ("tg", "ptr"))
assert KA6.off["tg"] == 80
S_TG = 38                             # v6: s[38:39] the rows' shared taus (sortable u32 keys, atomic max)
V_TGA, V_TGV = 249, 250               # v6: lanes 0-3: the wave's rows' tau addresses / loaded values
V_8L, V_4L, V_16L, V_ONE5 = 12, 13, 14, 15
VT = (228, 229)                       # per row pair: tau (lanes 0-31 row 2p, 32-63 row 2p + 1)
VRE = (230, 231)                      # per row pair: the rows' key ends
VP = 248
EP = [ACCS[0] + 2 * i for i in range(8)] + [ACCS[1] + 2 * i for i in range(8)]   # subroutine: 16 (key, pos) pairs
ZQ = ACCS[2]
XA, XB, XC, XD, XE, XF = range(ACCS[3], ACCS[3] + 6)
NV5 = 249
S_TK, S_KE = 48, 50
S_RB, S_CNT, S_TAU = 52, 60, 64       # per row slot: buffer base (2 SGPRs), count, tau (fp32 bits)
S_HB, S_XR, S_XF, S_DIAG = 68, 69, 70, 71
S_RET, S_RE0 = 72, 74
R_M, R_CB, R_REM, R_RB = 75, 76, 77, 78          # subroutine: count, chunk base, entries from it, row base (78:79)
R_NEED, R_TOT, R_BIN, R_ABV = 80, 81, 82, 83
R_TAU, R_POS, R_ABOVE, R_TKR = 84, 85, 86, 88    # cut key, written, above the cut, the tk row (88:89)
R_S, R_X, R_Y, R_P, R_C2 = 90, 92, 93, 94, 96    # scratch: pair, single, single, compare pair, chunk + 4096 pair

# SGPRs: s[0:1] kernargs, s2 workgroup id
S_Q, S_K, S_KSC, S_W, S_OUT, S_BLK = 4, 6, 8, 10, 12, 14
S_N, S_OSTR, S_NBLK = 16, 17, 18
S_WAVE = 20
S_ROW0, S_NROWS, S_KLO, S_KHI = 24, 25, 26, 27
S_K0 = 28                             # current tile's first key
S_KB = 30                             # s[30:31] K source base of this wave's 4 direct-to-LDS instructions
S_OB = 32                             # s[32:33] output base (out + 4 k0)
S_MSK = (34, 36)                      # per row pair: store exec mask
S_T = 40                              # temps 40..47


def source(name=None):
    name = name or f"plog_v{VERSION}" + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    # ---------------------------------------------------------------- prologue
    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L32}, 31, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_H}, 5, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s2, s{S_NBLK}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_lshl_b32 s{S_T}, s2, 4")
    A(f"  s_load_dwordx4 s[{S_ROW0}:{S_KHI}], s[{S_BLK}:{S_BLK + 1}], s{S_T}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_KLO}, s{S_KHI}")                # an empty key piece
    A("  s_cbranch_scc1 .Lend")
    # direct-to-LDS source offset: lane L of an instruction covering keys 8i .. 8i + 7 fills LDS byte 16 L =
    # (key L / 8, slot L % 8) with the key's chunk c = slot ^ (key % 8) = (L & 7) ^ (L >> 3): (L >> 3) * 128 + c * 16
    A(f"  v_lshrrev_b32 v{T0}, 3, v{V_L}")
    A(f"  v_and_b32 v{T1}, 7, v{V_L}")
    A(f"  v_xor_b32 v{T1}, v{T1}, v{T0}")
    A(f"  v_lshlrev_b32 v{T1}, 4, v{T1}")
    A(f"  v_lshlrev_b32 v{T0}, 7, v{T0}")
    A(f"  v_add_u32 v{V_DMA}, v{T0}, v{T1}")
    # B-operand reads: lane L, key n = 32 g + L % 32, chunks c = h + 2m (m = 0..3) at n * 128 + ((c ^ (L % 8)) * 16)
    A(f"  v_lshlrev_b32 v{T0}, 7, v{V_L32}")              # (L % 32) * 128
    A(f"  v_and_b32 v{T1}, 7, v{V_L}")                     # L % 8
    for m in range(4):
        dst = V_BR0 if m == 0 else V_BR[m - 1]
        A(f"  v_add_u32 v{T2}, {2 * m}, v{V_H}")           # c = h + 2m
        A(f"  v_xor_b32 v{T2}, v{T2}, v{T1}")
        A(f"  v_lshlrev_b32 v{T2}, 4, v{T2}")
        A(f"  v_add_u32 v{dst}, v{T0}, v{T2}")
    A(f"  v_lshlrev_b32 v{V_SC}, 2, v{V_L32}")
    A("  s_waitcnt lgkmcnt(0)")
    # q and w of the wave's 4 rows (rows past nrows: row0, never stored)
    for r in range(4):
        A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, 4")
        A(f"  s_add_u32 s{S_T}, s{S_T}, {r}")                # row index in the block
        A(f"  s_cmp_lt_u32 s{S_T}, s{S_NROWS}")
        A(f"  s_cselect_b32 s{S_T}, s{S_T}, 0")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_ROW0}")          # row
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 12")             # q row: 32 x 128 B
        A(f"  s_add_u32 s{S_T + 2}, s{S_Q}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_T + 3}, s{S_Q + 1}, 0")
        A(f"  v_lshlrev_b32 v{T0}, 7, v{V_L32}")              # head * 128
        A(f"  v_lshl_add_u32 v{T0}, v{V_H}, 4, v{T0}")        # + 16 h
        for ch in range(4):
            A(f"  global_load_dwordx4 v[{QA[r] + 4 * ch}:{QA[r] + 4 * ch + 3}], v{T0}, s[{S_T + 2}:{S_T + 3}] "
              f"offset:{32 * ch}")
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 7")              # w row: 32 x 4 B
        A(f"  s_add_u32 s{S_T + 2}, s{S_W}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_T + 3}, s{S_W + 1}, 0")
        A(f"  v_lshlrev_b32 v{T1}, 4, v{V_H}")                # heads 8 jj + 4 h .. +3: byte (8 jj + 4 h) * 4
        for jj in range(4):
            A(f"  global_load_dwordx4 v[{WV[r] + 4 * jj}:{WV[r] + 4 * jj + 3}], v{T1}, s[{S_T + 2}:{S_T + 3}] "
              f"offset:{32 * jj}")
    # store offsets and masks per row pair p: this lane's row = 4w + 2p + h
    for p in range(2):
        A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, 4")
        A(f"  s_add_u32 s{S_T}, s{S_T}, {2 * p}")
        A(f"  v_add_u32 v{T0}, s{S_T}, v{V_H}")                 # row index in the block
        A(f"  v_cmp_gt_u32 vcc, s{S_NROWS}, v{T0}")
        A(f"  s_mov_b64 s[{S_MSK[p]}:{S_MSK[p] + 1}], vcc")
        A(f"  v_add_u32 v{T0}, s{S_ROW0}, v{T0}")
        A(f"  v_mul_lo_u32 v{T0}, v{T0}, s{S_OSTR}")
        A(f"  v_add_u32 v{T0}, v{T0}, v{V_L32}")
        A(f"  v_lshlrev_b32 v{V_ST[p]}, 2, v{T0}")
    if SPLIT:
        A(f"  s_load_dwordx4 s[{S_QP}:{S_QP + 3}], s[0:1], 64")
        A(f"  s_load_dword s{S_MPAD}, s[0:1], 80")
        A(f"  v_mov_b32 v{V_ONE}, 0x7f7f7f7f")
        A(f"  v_lshlrev_b32 v{T0}, 7, v{V_L32}")
        A(f"  v_lshl_add_u32 v{T0}, v{V_H}, 4, v{T0}")
        A(f"  v_add_u32 v{V_QPR}, {QP}, v{T0}")
        A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, 512")
        A(f"  v_lshlrev_b32 v{T0}, 2, v{V_L}")
        A(f"  v_add_u32 v{T0}, s{S_T}, v{T0}")
        A(f"  v_add_u32 v{V_LINR}, {LIN}, v{T0}")
        A(f"  s_lshl_b32 s{S_T}, s{S_WAVE}, 12")
        A(f"  v_lshlrev_b32 v{T0}, 9, v{V_H}")
        A(f"  v_lshl_add_u32 v{T0}, v{V_L32}, 2, v{T0}")
        A(f"  v_add_u32 v{T0}, s{S_T}, v{T0}")
        A(f"  v_add_u32 v{V_LINW}, {LIN}, v{T0}")
        A("  s_waitcnt lgkmcnt(0)")
        # the q' part scales of row row0 + L % 32
        A(f"  v_add_u32 v{T0}, s{S_ROW0}, v{V_L32}")
        A(f"  v_lshlrev_b32 v{T0}, 2, v{T0}")
        A(f"  global_load_dword v{V_QS}, v{T0}, s[{S_QS}:{S_QS + 1}]")
        # q' parts of the 32 rows -> LDS QP (16 direct-to-LDS loads of 1 KB, 2 per wave: part w / 2, quarters
        # 2 (w % 2) + i): source qp + (p * mpad + row0) * 128 + q * 1024; 16-byte chunks swizzled by row % 8 as the K
        # tiles (the same per-lane source offsets V_DMA), so the A-operand reads use the B reads' offsets V_BR*
        A(f"  v_mov_b32 v{T0}, v{V_DMA}")
        for i in range(2):
            A(f"  s_lshr_b32 s{S_T}, s{S_WAVE}, 1")                    # part
            A(f"  s_and_b32 s{S_T + 1}, s{S_WAVE}, 1")
            A(f"  s_lshl_b32 s{S_T + 1}, s{S_T + 1}, 1")
            A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, {i}")               # quarter
            A(f"  s_mul_i32 s{S_T + 2}, s{S_T}, s{S_MPAD}")
            A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ROW0}")
            A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 2}, 7")
            A(f"  s_lshl_b32 s{S_T + 3}, s{S_T + 1}, 10")
            A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")
            A(f"  s_add_u32 s{S_T + 4}, s{S_QP}, s{S_T + 2}")
            A(f"  s_addc_u32 s{S_T + 5}, s{S_QP + 1}, 0")
            A(f"  s_lshl_b32 s{S_T + 6}, s{S_T}, 12")                  # LDS: QP + part * 4096 + quarter * 1024
            A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_T + 3}")
            A(f"  s_add_u32 m0, s{S_T + 6}, {QP}")
            A(f"  global_load_lds_dwordx4 v{T0}, s[{S_T + 4}:{S_T + 5}]")
    if TOPK:
        A(f"  s_load_dwordx4 s[{S_TK}:{S_KE + 1}], s[0:1], 64")
        A(f"  v_lshlrev_b32 v{V_8L}, 3, v{V_L}")
        A(f"  v_lshlrev_b32 v{V_4L}, 2, v{V_L}")
        A(f"  v_lshlrev_b32 v{V_16L}, 4, v{V_L}")
        A(f"  v_mov_b32 v{V_ONE5}, 1")
        A(f"  s_lshl_b32 s{S_HB}, s{S_WAVE}, 13")
        A(f"  s_add_u32 s{S_HB}, s{S_HB}, {HIST}")
        A("  s_waitcnt lgkmcnt(0)")
        for r in range(4):
            A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, 4")
            A(f"  s_add_u32 s{S_T}, s{S_T}, {r}")
            A(f"  s_cmp_lt_u32 s{S_T}, s{S_NROWS}")
            A(f"  s_mov_b32 s{S_TAU + r}, 0x7f800000")                 # +inf: rows past the block never append
            A(f"  s_cmov_b32 s{S_TAU + r}, 0xff800000")                # -inf
            A(f"  s_cselect_b32 s{S_T + 1}, s{S_T}, 0")
            if SPLITK:                                                   # the CTA's own buffer: (CTA, local row)
                A(f"  s_lshl_b32 s{S_T + 4}, s2, 5")
                A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, s{S_T + 1}")
            A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, s{S_ROW0}")          # the row (clamped)
            cb = S_T + 4 if SPLITK else S_T + 1
            A(f"  s_mul_i32 s{S_T + 2}, s{cb}, {CAP * 8}")
            A(f"  s_mul_hi_u32 s{S_T + 3}, s{cb}, {CAP * 8}")
            A(f"  s_add_u32 s{S_RB + 2 * r}, s{S_OUT}, s{S_T + 2}")
            A(f"  s_addc_u32 s{S_RB + 2 * r + 1}, s{S_OUT + 1}, s{S_T + 3}")
            A(f"  s_mov_b32 s{S_CNT + r}, 0")
            A(f"  s_lshl_b32 s{S_T + 2}, s{S_T + 1}, 2")
            A(f"  s_load_dword s{R_S + r}, s[{S_KE}:{S_KE + 1}], s{S_T + 2}")   # its key end (90..93: init only)
        A(f"  s_lshl_b32 s{S_T}, s{S_ROW0}, 2")
        A(f"  s_load_dword s{S_RE0}, s[{S_KE}:{S_KE + 1}], s{S_T}")             # the block's lowest key end
        if SPLITK:                    # lane i < 4: the byte offset of row row0 + 4 wave + i's shared tau
            A(f"  s_load_dwordx2 s[{S_TG}:{S_TG + 1}], s[0:1], 80")
            A(f"  s_lshl_b32 s{S_T + 1}, s{S_WAVE}, 2")
            A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, s{S_ROW0}")
            A(f"  v_and_b32 v{V_TGA}, 3, v{V_L}")
            A(f"  v_add_u32 v{V_TGA}, s{S_T + 1}, v{V_TGA}")
            A(f"  v_lshlrev_b32 v{V_TGA}, 2, v{V_TGA}")
        A("  s_waitcnt lgkmcnt(0)")
        for p in range(2):
            A(f"  v_mov_b32 v{VT[p]}, s{S_TAU + 2 * p + 1}")
            A(f"  v_mov_b32 v{VRE[p]}, s{R_S + 2 * p + 1}")
            A("  s_mov_b32 exec_hi, 0")
            A(f"  v_mov_b32 v{VT[p]}, s{S_TAU + 2 * p}")
            A(f"  v_mov_b32 v{VRE[p]}, s{R_S + 2 * p}")
            A("  s_mov_b32 exec_hi, -1")
    A("  s_waitcnt vmcnt(0)")
    if TOPK:                                    # newest tile first: the running tau rises early
        A(f"  s_sub_u32 s{S_K0}, s{S_KHI}, 1")
        A(f"  s_lshr_b32 s{S_K0}, s{S_K0}, 8")
        A(f"  s_lshl_b32 s{S_K0}, s{S_K0}, 8")
    else:
        A(f"  s_mov_b32 s{S_K0}, s{S_KLO}")

    def dma(b):
        """tile at S_K0 -> buffers b: wave w fills keys 32w .. 32w + 31 (4 instructions of 8 keys); wave 0 also the
        tile's 256 key scales (one instruction)."""
        A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, 32")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_K0}")             # first key
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 7")
        A(f"  s_lshr_b32 s{S_T + 2}, s{S_T}, 25")             # high bits of key * 128
        A(f"  s_add_u32 s{S_KB}, s{S_K}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_KB + 1}, s{S_K + 1}, s{S_T + 2}")
        A(f"  s_mul_i32 s{S_T + 3}, s{S_WAVE}, 4096")
        A(f"  s_add_u32 m0, s{S_T + 3}, {KBUF[b]}")          # the immediate offset applies to the LDS side too
        for j in range(4 if "dma" not in KNOCK else 0):
            A(f"  global_load_lds_dwordx4 v{V_DMA}, s[{S_KB}:{S_KB + 1}] offset:{1024 * j}")
        A(f"  s_cmp_eq_u32 s{S_WAVE}, 0")
        A(f"  s_cbranch_scc0 .Ldma{b}_{len(c)}")
        skip = f".Ldma{b}_{len(c) - 1}"
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_K0}, 2")
        A(f"  s_add_u32 s{S_T + 4}, s{S_KSC}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_T + 5}, s{S_KSC + 1}, 0")
        A(f"  v_lshlrev_b32 v{T0}, 4, v{V_L}")
        A(f"  s_mov_b32 m0, {SBUF[b]}")
        A(f"  global_load_lds_dwordx4 v{T0}, s[{S_T + 4}:{S_T + 5}]")
        A(f"{skip}:")

    def fold(acc, r, dst):
        if "fold" in KNOCK:
            A(f"  v_mov_b32 v{dst}, v{acc}")
            return
        if SPLIT:                   # the abs half: sum_j (w_j / 2) |D_j|
            for j in range(16):
                if j == 0:
                    A(f"  v_mul_f32_e64 v{dst}, |v{acc}|, v{WV[r]}")
                else:
                    A(f"  v_fma_f32 v{dst}, |v{acc + j}|, v{WV[r] + j}, v{dst}")
            return
        for j in range(16):
            A(f"  v_max_f32 v{T2}, 0, v{acc + j}")
            if j == 0:
                A(f"  v_mul_f32 v{dst}, v{T2}, v{WV[r] + j}")
            else:
                A(f"  v_fmac_f32 v{dst}, v{T2}, v{WV[r] + j}")

    def side(g):
        """v4: the registers of group g's key scale and linear values (two sets by parity)"""
        if SIDE:
            return (T3, LV) if g % 2 == 0 else (T2, LV2)
        return T3, LV

    def side_reads(b, g):
        sc, lv = side(g)
        A(f"  ds_read_b32 v{sc}, v{V_SC} offset:{SBUF[b] + 128 * g}")
        if SPLIT:
            for pp in range(2):
                A(f"  ds_read_b32 v{lv[pp]}, v{V_LINR} offset:{4096 * g + 256 * pp}")

    def pair_store(p, g):
        sc, lv = side(g)
        A("  s_nop 1")
        A(f"  v_permlane32_swap_b32 v{T0}, v{T1}")
        A("  s_nop 4")
        A(f"  v_add_f32 v{T0}, v{T0}, v{T1}")
        if SPLIT:
            A(f"  v_add_f32 v{T0}, v{T0}, v{lv[p]}")
        A(f"  v_mul_f32 v{T0}, v{T0}, v{sc}")
        if "store" in KNOCK:
            return
        if TOPK:
            filt(p, g)
            return
        A(f"  s_mov_b64 exec, s[{S_MSK[p]}:{S_MSK[p] + 1}]")
        A(f"  global_store_dword v{V_ST[p]}, v{T0}, s[{S_OB}:{S_OB + 1}] offset:{128 * g}")
        A("  s_mov_b64 exec, -1")

    lbl = [0]

    def L(pfx="L"):
        lbl[0] += 1
        return f".{pfx}{lbl[0]}"

    def filt(p, g):
        """P2: the pair's values (T0: row 2p in lanes 0-31, 2p + 1 in 32-63) >= tau (and key < row end in the tiles
        that reach a row end) -> (value, key) appended to the rows' buffers at their counts (no atomics: the rows are
        this wave's)"""
        skip, nd, hi, cnt = L("Lfs"), L("Lnd"), L("Lfh"), L("Lfc")
        A(f"  v_add_u32 v{T1}, s{S_K0}, v{V_L32}")
        A(f"  v_add_u32 v{T1}, {32 * g}, v{T1}")                   # key
        A(f"  v_cmp_ge_f32 vcc, v{T0}, v{VT[p]}")
        A(f"  s_cmp_eq_u32 s{S_DIAG}, 0")
        A(f"  s_cbranch_scc1 {nd}")
        A(f"  v_cmp_lt_u32 s[{R_P}:{R_P + 1}], v{T1}, v{VRE[p]}")
        A(f"  s_and_b64 vcc, vcc, s[{R_P}:{R_P + 1}]")
        A(f"{nd}:")
        A(f"  s_cbranch_vccz {skip}")
        A("  s_mov_b64 exec, vcc")
        A(f"  v_mbcnt_lo_u32_b32 v{VP}, exec_lo, 0")
        A(f"  v_mbcnt_hi_u32_b32 v{VP}, exec_hi, v{VP}")
        A(f"  s_bcnt1_i32_b32 s{R_S}, exec_lo")
        A(f"  s_bcnt1_i32_b32 s{R_S + 1}, exec_hi")
        A(f"  s_cmp_eq_u32 s{R_S}, 0")
        A(f"  s_cbranch_scc1 {hi}")
        A("  s_mov_b32 exec_hi, 0")
        A(f"  v_add_u32 v{T2}, s{S_CNT + 2 * p}, v{VP}")
        A(f"  v_lshlrev_b32 v{T2}, 3, v{T2}")
        A(f"  global_store_dwordx2 v{T2}, v[{T0}:{T1}], s[{S_RB + 4 * p}:{S_RB + 4 * p + 1}]")
        A("  s_mov_b64 exec, vcc")
        A(f"{hi}:")
        A(f"  s_cmp_eq_u32 s{R_S + 1}, 0")
        A(f"  s_cbranch_scc1 {cnt}")
        A("  s_mov_b32 exec_lo, 0")
        A(f"  v_subrev_u32 v{T2}, s{R_S}, v{VP}")
        A(f"  v_add_u32 v{T2}, s{S_CNT + 2 * p + 1}, v{T2}")
        A(f"  v_lshlrev_b32 v{T2}, 3, v{T2}")
        A(f"  global_store_dwordx2 v{T2}, v[{T0}:{T1}], s[{S_RB + 4 * p + 2}:{S_RB + 4 * p + 3}]")
        A(f"{cnt}:")
        A("  s_mov_b64 exec, -1")
        A(f"  s_add_u32 s{S_CNT + 2 * p}, s{S_CNT + 2 * p}, s{R_S}")
        A(f"  s_add_u32 s{S_CNT + 2 * p + 1}, s{S_CNT + 2 * p + 1}, s{R_S + 1}")
        A(f"{skip}:")

    def call_sub(r, final=False):
        """compact row slot r if its count reached CAP - 64 (a group adds <= 32 per row), or (final) select"""
        skip, gp = L("Lnc"), L("Lgp")
        if not final:
            A(f"  s_cmp_lt_u32 s{S_CNT + r}, {CAP - 64}")
            A(f"  s_cbranch_scc1 {skip}")
        A(f"  s_mov_b32 s{S_XR}, {r}")
        A(f"  s_mov_b32 s{S_XF}, {1 if final else 0}")
        A(f"  s_getpc_b64 s[{R_S}:{R_S + 1}]")
        A(f"{gp}:")
        A(f"  s_add_u32 s{R_S}, s{R_S}, .Lsub-{gp}")
        A(f"  s_addc_u32 s{R_S + 1}, s{R_S + 1}, 0")
        A(f"  s_swappc_b64 s[{S_RET}:{S_RET + 1}], s[{R_S}:{R_S + 1}]")
        A(f"{skip}:")

    def compute(b):
        """the tile in buffers b: 8 groups x 4 rows"""
        if TOPK:
            A(f"  s_add_u32 s{S_T}, s{S_K0}, {TILE}")
            A(f"  s_cmp_gt_u32 s{S_T}, s{S_RE0}")
            A(f"  s_cselect_b32 s{S_DIAG}, 1, 0")
        A(f"  s_lshl_b32 s{S_T}, s{S_K0}, 2")
        A(f"  s_add_u32 s{S_OB}, s{S_OUT}, s{S_T}")
        A(f"  s_addc_u32 s{S_OB + 1}, s{S_OUT + 1}, 0")
        def reads(g, kb):
            base = KBUF[b] + 4096 * g
            for m in range(4):
                src = V_BR0 if m == 0 else V_BR[m - 1]
                A(f"  ds_read_b128 v[{kb + 4 * m}:{kb + 4 * m + 3}], v{src} offset:{base}")

        if SPLIT:
            # the linear half of the wave's group w for all 32 rows: B = group w's K, A = q' part p (4 parts x 2 K
            # halves, scaled by the rows' e8m0 part scales), 8 MFMAs into one accumulator -> LIN; then a barrier
            A(f"  s_lshl_b32 s{S_T}, s{S_WAVE}, 12")
            for m in range(4):
                src = V_BR0 if m == 0 else V_BR[m - 1]
                A(f"  v_add_u32 v{T0 + m}, s{S_T}, v{src}")
            for m in range(4):
                A(f"  ds_read_b128 v[{KB + 4 * m}:{KB + 4 * m + 3}], v{T0 + m} offset:{KBUF[b]}")
            for m in range(4):
                src = V_BR0 if m == 0 else V_BR[m - 1]
                A(f"  v_add_u32 v{T0 + m}, {QP}, v{src}")
            stage = [ACCS[1], ACCS[2], ACCS[3], KB2]
            for pp in range(4):
                for m in range(4):
                    A(f"  ds_read_b128 v[{stage[pp] + 4 * m}:{stage[pp] + 4 * m + 3}], v{T0 + m} offset:{4096 * pp}")
            A("  s_waitcnt lgkmcnt(0)")
            if "lin" not in KNOCK:
                for pp in range(4):
                    for kh in range(2):
                        first = pp == 0 and kh == 0
                        A(f"  v_mfma_scale_f32_32x32x64_f8f6f4 v[{ACC}:{ACC + 15}], v[{stage[pp] + 8 * kh}:"
                          f"{stage[pp] + 8 * kh + 7}], v[{KB + 8 * kh}:{KB + 8 * kh + 7}], "
                          f"{0 if first else f'v[{ACC}:{ACC + 15}]'}, v{V_QS}, v{V_ONE} "
                          f"op_sel:[{pp & 1},0,0] op_sel_hi:[{pp >> 1},0,0] cbsz:0 blgp:0")
                nops(NOP_V1)
            for j in range(16):
                A(f"  ds_write_b32 v{V_LINW}, v{ACC + j} offset:{(8 * (j // 4) + j % 4) * 128}")
            A("  s_waitcnt lgkmcnt(0)")
            A("  s_barrier")
        kbs = [KB, KB2] if VERSION >= 2 else [KB, KB]
        if VERSION >= 2:
            reads(0, kbs[0])
        if SIDE:
            side_reads(b, 0)
        for g in range(8):
            kb = kbs[g % 2]
            if VERSION < 2:
                reads(g, kb)
            if not SIDE:
                side_reads(b, g)
            A("  s_waitcnt lgkmcnt(0)")       # v4: only the reads issued one group ago
            if VERSION == 0:
                for p in range(2):
                    for rr in range(2):
                        r = 2 * p + rr
                        A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{ACC}:{ACC + 15}], v[{QA[r]}:{QA[r] + 7}], "
                          f"v[{KB}:{KB + 7}], 0")
                        nops(20)                                   # v0: the chained SrcC, conservatively
                        A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{ACC}:{ACC + 15}], v[{QA[r] + 8}:{QA[r] + 15}], "
                          f"v[{KB + 8}:{KB + 15}], v[{ACC}:{ACC + 15}]")
                        nops(24)
                        fold(ACC, r, T0 if rr == 0 else T1)
                    pair_store(p, g)
            else:
                # v1: the 8 MFMAs back to back (each second half 4 MFMAs after its first: the chained SrcC is long
                # done), then each row's fold while the later MFMAs run
                for r in range(4 if "mfma" not in KNOCK else 0):
                    A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{ACCS[r]}:{ACCS[r] + 15}], v[{QA[r]}:{QA[r] + 7}], "
                      f"v[{kb}:{kb + 7}], 0")
                for r in range(4 if "mfma" not in KNOCK else 0):
                    A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{ACCS[r]}:{ACCS[r] + 15}], v[{QA[r] + 8}:{QA[r] + 15}], "
                      f"v[{kb + 8}:{kb + 15}], v[{ACCS[r]}:{ACCS[r] + 15}]")
                if VERSION >= 2 and g < 7:
                    reads(g + 1, kbs[(g + 1) % 2])        # the other register set: free since group g - 1's MFMAs
                    if SIDE:
                        side_reads(b, g + 1)              # the other parity's scale / linear registers
                nops(NOP_V1)
                for p in range(2):
                    for rr in range(2):
                        fold(ACCS[2 * p + rr], 2 * p + rr, T0 if rr == 0 else T1)
                    pair_store(p, g)
                if TOPK and "sub" not in KNOCK:
                    for r in range(4):
                        call_sub(r)

    def adopt_taus():
        """v6: tau_r <- max(tau_r, shared tau_r) in the sortable-key domain (a cut of any key piece is a lower bound on
        the row's 2048th value), then the filter's per-pair vectors"""
        for r in range(4):
            A(f"  v_readlane_b32 s{S_T}, v{V_TGV}, {r}")
            A(f"  s_ashr_i32 s{S_T + 1}, s{S_TAU + r}, 31")        # own fp32 bits -> key
            A(f"  s_or_b32 s{S_T + 1}, s{S_T + 1}, 0x80000000")
            A(f"  s_xor_b32 s{S_T + 1}, s{S_T + 1}, s{S_TAU + r}")
            A(f"  s_max_u32 s{S_T}, s{S_T}, s{S_T + 1}")
            A(f"  s_ashr_i32 s{S_T + 1}, s{S_T}, 31")               # key -> fp32 bits
            A(f"  s_not_b32 s{S_T + 1}, s{S_T + 1}")
            A(f"  s_or_b32 s{S_T + 1}, s{S_T + 1}, 0x80000000")
            A(f"  s_xor_b32 s{S_TAU + r}, s{S_T + 1}, s{S_T}")
        for p in range(2):
            A(f"  v_mov_b32 v{VT[p]}, s{S_TAU + 2 * p + 1}")
            A("  s_mov_b32 exec_hi, 0")
            A(f"  v_mov_b32 v{VT[p]}, s{S_TAU + 2 * p}")
            A("  s_mov_b32 exec_hi, -1")

    # ---------------------------------------------------------------- tiles: pairs (buffer 0, buffer 1)
    if TOPK:
        dma(0)
        A("  s_waitcnt vmcnt(0)")
        A("  s_barrier")
        A(".Ltile:")
        for b in (0, 1):
            A(f"  s_sub_u32 s{S_T + 6}, s{S_K0}, {TILE}")
            A(f"  s_cmp_ge_i32 s{S_T + 6}, s{S_KLO}")
            A(f"  s_cbranch_scc0 .Lnodma{b}")
            A(f"  s_mov_b32 s{S_T + 7}, s{S_K0}")
            A(f"  s_mov_b32 s{S_K0}, s{S_T + 6}")
            dma(1 - b)
            A(f"  s_mov_b32 s{S_K0}, s{S_T + 7}")
            A(f".Lnodma{b}:")
            if SPLITK:                                         # the rows' shared taus (other pieces' cuts)
                A("  s_mov_b64 exec, 15")
                A(f"  global_load_dword v{V_TGV}, v{V_TGA}, s[{S_TG}:{S_TG + 1}] sc0 sc1")
                A("  s_mov_b64 exec, -1")
            compute(b)
            A("  s_waitcnt vmcnt(0)")                          # the DMA (and the appends)
            if SPLITK:
                adopt_taus()
            A("  s_barrier")
            A(f"  s_sub_u32 s{S_K0}, s{S_K0}, {TILE}")
            A(f"  s_cmp_ge_i32 s{S_K0}, s{S_KLO}")
            A("  s_cbranch_scc0 .Lfinal")
        A("  s_branch .Ltile")
        A(".Lfinal:")
        for r in range(4 if "final" not in KNOCK else 0):
            sk = L("Lfn")
            A(f"  s_mul_i32 s{S_T}, s{S_WAVE}, 4")
            A(f"  s_add_u32 s{S_T}, s{S_T}, {r}")
            A(f"  s_cmp_ge_u32 s{S_T}, s{S_NROWS}")
            A(f"  s_cbranch_scc1 {sk}")
            call_sub(r, final=True)
            A(f"{sk}:")
        A(".Lend:")
        A("  s_endpgm")
        c.extend(compact_source(L))
        return kernel_source(name, c, KA6 if SPLITK else KA5, lds=LDS5, vgprs=NV5 + 2 if SPLITK else NV5, agprs=0,
                             sgprs=102, block=512)
    dma(0)
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    A(".Ltile:")
    for b in (0, 1):
        A(f"  s_add_u32 s{S_T + 6}, s{S_K0}, {TILE}")
        A(f"  s_cmp_lt_u32 s{S_T + 6}, s{S_KHI}")
        A(f"  s_cbranch_scc0 .Lnodma{b}")
        A(f"  s_mov_b32 s{S_T + 7}, s{S_K0}")
        A(f"  s_mov_b32 s{S_K0}, s{S_T + 6}")
        dma(1 - b)
        A(f"  s_mov_b32 s{S_K0}, s{S_T + 7}")
        A(f".Lnodma{b}:")
        compute(b)
        A(f"  s_waitcnt vmcnt({16 if VERSION >= 2 and 'store' not in KNOCK else 0})")   # v2: the DMA only
        A("  s_barrier")
        A(f"  s_add_u32 s{S_K0}, s{S_K0}, {TILE}")
        A(f"  s_cmp_lt_u32 s{S_K0}, s{S_KHI}")
        A("  s_cbranch_scc0 .Lend")
    A("  s_branch .Ltile")
    A(".Lend:")
    A("  s_endpgm")
    if SPLIT:
        return kernel_source(name, c, KA3, lds=LDS3, vgprs=NV3, agprs=0, sgprs=64, block=512)
    return kernel_source(name, c, KA, lds=LDS, vgprs=NV, agprs=0, sgprs=64, block=512)


def compact_source(L):
    """P2's compaction / final selection subroutine (top-2048, global addressing): row slot s[S_XR], mode s[S_XF]
    (0 compact, 1 final); returns with s_setpc_b64 s[S_RET]. The row's buffer is walked in chunks of 1024 entries
    (lane l, slot i: entry chunk + 64 i + l -> EP pairs (value -> monotone u32 key in place, position)); histogram
    passes accumulate over the chunks, write-back / output passes reload."""
    c = []
    A = c.append
    A(".Lsub:")
    A(f"  s_mov_b32 m0, s{S_XR}")
    A("  s_nop 0")                                   # SALU m0 write -> s_movrel
    A(f"  s_movrels_b32 s{R_M}, s{S_CNT}")
    A(f"  s_lshl_b32 m0, s{S_XR}, 1")
    A("  s_nop 0")
    A(f"  s_movrels_b64 s[{R_RB}:{R_RB + 1}], s[{S_RB}:{S_RB + 1}]")
    A("  s_waitcnt vmcnt(0)")                         # the row's appends (and anything else in flight)
    A(f"  s_movk_i32 s{R_NEED}, {TOPK_N}")

    def chunks(body):
        top, out, nxt = L("Lct"), L("Lcx"), L("Lcn")
        A(f"  s_mov_b32 s{R_CB}, 0")
        A(f"{top}:")
        A(f"  s_cmp_ge_u32 s{R_CB}, s{R_M}")
        A(f"  s_cbranch_scc1 {out}")
        A(f"  s_sub_u32 s{R_REM}, s{R_M}, s{R_CB}")
        A("  s_mov_b64 exec, -1")
        A(f"  s_lshl_b32 s{R_X}, s{R_CB}, 3")
        A(f"  s_add_u32 s{R_S}, s{R_RB}, s{R_X}")
        A(f"  s_addc_u32 s{R_S + 1}, s{R_RB + 1}, 0")
        A(f"  s_add_u32 s{R_C2}, s{R_S}, 4096")
        A(f"  s_addc_u32 s{R_C2 + 1}, s{R_S + 1}, 0")
        for i, e in enumerate(EP):
            base = R_S if i < 8 else R_C2
            A(f"  global_load_dwordx2 v[{e}:{e + 1}], v{V_8L}, s[{base}:{base + 1}] offset:{512 * (i % 8)} sc0 sc1")
        A("  s_waitcnt vmcnt(0)")
        for e in EP:                                  # key = monotone u32 of the value
            A(f"  v_ashrrev_i32 v{XA}, 31, v{e}")
            A(f"  v_or_b32 v{XA}, 0x80000000, v{XA}")
            A(f"  v_xor_b32 v{e}, v{XA}, v{e}")
        body(nxt)
        A(f"{nxt}:")
        A("  s_mov_b64 exec, -1")
        A(f"  s_addk_i32 s{R_CB}, 0x400")
        A(f"  s_branch {top}")
        A(f"{out}:")
        A("  s_mov_b64 exec, -1")

    def valid(i, extra=None):
        """exec <- lanes with entry chunk + 64 i + l < m (and the extra compare into s[R_P])"""
        A("  s_mov_b64 exec, -1")
        A(f"  s_sub_i32 s{R_X}, s{R_REM}, {64 * i}")
        A(f"  v_cmp_gt_i32 vcc, s{R_X}, v{V_L}")
        if extra:
            A(extra)
            A(f"  s_and_b64 vcc, vcc, s[{R_P}:{R_P + 1}]")
        A("  s_mov_b64 exec, vcc")

    def slot_guard(i, nxt):
        A(f"  s_cmp_ge_u32 {64 * i}, s{R_REM}")
        A(f"  s_cbranch_scc1 {nxt}")

    def zero_hist():
        for r in range(4):
            A(f"  v_mov_b32 v{ZQ + r}, 0")
        A(f"  v_add_u32 v{XA}, s{S_HB}, v{V_16L}")
        for k in range(8):
            A(f"  ds_write_b128 v{XA}, v[{ZQ}:{ZQ + 3}] offset:{1024 * k}")

    def hist(level):
        """bins of the valid entries (1: key >> 21; 2: (key >> 10) & 2047 within level-1 bin R_TAU; 3: key & 1023
        within (key >> 10) = R_TAU)"""
        zero_hist()

        def body(nxt):
            for i, e in enumerate(EP):
                slot_guard(i, nxt)
                if level == 1:
                    valid(i)
                    A(f"  v_lshrrev_b32 v{XB}, 21, v{e}")
                elif level == 2:
                    A("  s_mov_b64 exec, -1")
                    A(f"  v_lshrrev_b32 v{XB}, 21, v{e}")
                    valid(i, f"  v_cmp_eq_u32 s[{R_P}:{R_P + 1}], s{R_TAU}, v{XB}")
                    A(f"  v_bfe_u32 v{XB}, v{e}, 10, 11")
                else:
                    A("  s_mov_b64 exec, -1")
                    A(f"  v_lshrrev_b32 v{XB}, 10, v{e}")
                    valid(i, f"  v_cmp_eq_u32 s[{R_P}:{R_P + 1}], s{R_TAU}, v{XB}")
                    A(f"  v_and_b32 v{XB}, 0x3ff, v{e}")
                A(f"  v_lshlrev_b32 v{XB}, 2, v{XB}")
                A(f"  v_add_u32 v{XB}, s{S_HB}, v{XB}")
                A(f"  ds_add_u32 v{XB}, v{V_ONE5}")

        chunks(body)
        A("  s_waitcnt lgkmcnt(0)")

    def find():
        """the bin holding the R_NEED-th largest: R_BIN, R_ABV entries above it, R_TOT the total; R_BIN = -1 if the
        total is below R_NEED"""
        found = L("Lfd")
        A(f"  v_lshlrev_b32 v{XB}, 7, v{V_L}")
        A(f"  v_add_u32 v{XB}, s{S_HB}, v{XB}")
        A(f"  v_mov_b32 v{XC}, 0")
        for k in range(8):
            A(f"  ds_read_b128 v[{ZQ}:{ZQ + 3}], v{XB} offset:{16 * k}")
            A("  s_waitcnt lgkmcnt(0)")
            A(f"  v_add3_u32 v{XC}, v{ZQ}, v{ZQ + 1}, v{XC}")
            A(f"  v_add3_u32 v{XC}, v{ZQ + 2}, v{ZQ + 3}, v{XC}")
        A(f"  v_mov_b32 v{XD}, v{XC}")                    # inclusive prefix over lanes
        for ctl in ("row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_bcast:15 row_mask:0xa bank_mask:0xf",
                    "row_bcast:31 row_mask:0xc bank_mask:0xf"):
            A("  s_nop 1")
            A(f"  v_add_u32_dpp v{XD}, v{XD}, v{XD} {ctl}")
        A("  s_nop 1")
        A(f"  v_readlane_b32 s{R_TOT}, v{XD}, 63")
        A(f"  s_mov_b32 s{R_BIN}, -1")
        A(f"  s_mov_b32 s{R_ABV}, s{R_TOT}")
        A(f"  s_cmp_lt_u32 s{R_TOT}, s{R_NEED}")
        A(f"  s_cbranch_scc1 {found}")
        A(f"  v_sub_u32 v{XE}, s{R_TOT}, v{XD}")          # X_l: entries in the bins of lanes above l
        A(f"  v_cmp_gt_u32 vcc, s{R_NEED}, v{XE}")
        A(f"  v_add_u32 v{XF}, v{XE}, v{XC}")
        A(f"  v_cmp_le_u32 s[{R_P}:{R_P + 1}], s{R_NEED}, v{XF}")
        A(f"  s_and_b64 vcc, vcc, s[{R_P}:{R_P + 1}]")
        A(f"  s_ff1_i32_b64 s{R_S + 1}, vcc")             # lane L
        A("  s_nop 3")
        A(f"  v_readlane_b32 s{R_S}, v{XE}, s{R_S + 1}")  # X_L
        # lane L's 32 bins from the top: lane j < 32 reads bin 32 L + 31 - j
        A(f"  s_lshl_b32 s{R_X}, s{R_S + 1}, 7")
        A(f"  s_add_u32 s{R_X}, s{R_X}, s{S_HB}")
        A(f"  s_add_u32 s{R_X}, s{R_X}, 124")
        A("  s_mov_b32 exec_hi, 0")
        A(f"  v_sub_u32 v{XB}, s{R_X}, v{V_4L}")
        A(f"  ds_read_b32 v{XC}, v{XB}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_mov_b32 v{XD}, v{XC}")
        for ctl in ("row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0",
                    "row_bcast:15 row_mask:0xa bank_mask:0xf"):
            A("  s_nop 1")
            A(f"  v_add_u32_dpp v{XD}, v{XD}, v{XD} {ctl}")
        A("  s_nop 1")
        A(f"  v_add_u32 v{XE}, s{R_S}, v{XD}")            # X_L + Q_j
        A(f"  v_cmp_le_u32 vcc, s{R_NEED}, v{XE}")
        A(f"  v_sub_u32 v{XF}, v{XE}, v{XC}")             # X_L + Q_j - c_j
        A(f"  v_cmp_gt_u32 s[{R_P}:{R_P + 1}], s{R_NEED}, v{XF}")
        A(f"  s_and_b64 vcc, vcc, s[{R_P}:{R_P + 1}]")
        A(f"  s_ff1_i32_b64 s{R_X}, vcc")                 # J
        A("  s_nop 3")
        A(f"  v_readlane_b32 s{R_ABV}, v{XF}, s{R_X}")
        A(f"  s_lshl_b32 s{R_BIN}, s{R_S + 1}, 5")
        A(f"  s_add_u32 s{R_BIN}, s{R_BIN}, 31")
        A(f"  s_sub_u32 s{R_BIN}, s{R_BIN}, s{R_X}")      # bin = 32 L + 31 - J
        A("  s_mov_b64 exec, -1")
        A(f"{found}:")

    def write_back():
        """keep the valid entries with key >= R_TAU (values restored) from position 0 (a chunk's kept entries land
        below its own start); R_POS = the count"""
        A(f"  s_mov_b32 s{R_POS}, 0")

        def body(nxt):
            for i, e in enumerate(EP):
                done = L("Lwd")
                slot_guard(i, nxt)
                valid(i, f"  v_cmp_le_u32 s[{R_P}:{R_P + 1}], s{R_TAU}, v{e}")
                A(f"  s_cbranch_execz {done}")
                A(f"  v_mbcnt_lo_u32_b32 v{XB}, exec_lo, 0")
                A(f"  v_mbcnt_hi_u32_b32 v{XB}, exec_hi, v{XB}")
                A(f"  v_add_u32 v{XB}, s{R_POS}, v{XB}")
                A(f"  v_lshlrev_b32 v{XB}, 3, v{XB}")
                A(f"  v_ashrrev_i32 v{XA}, 31, v{e}")
                A(f"  v_not_b32 v{XA}, v{XA}")
                A(f"  v_or_b32 v{XA}, 0x80000000, v{XA}")
                A(f"  v_xor_b32 v{e}, v{XA}, v{e}")
                A(f"  global_store_dwordx2 v{XB}, v[{e}:{e + 1}], s[{R_RB}:{R_RB + 1}]")
                A(f"  s_bcnt1_i32_b64 s{R_X}, exec")
                A(f"  s_add_u32 s{R_POS}, s{R_POS}, s{R_X}")
                A(f"{done}:")

        chunks(body)

    def out_base():
        """s[R_TKR] <- tk + row * tks * 4 (v6: the partial buffer + (CTA * 32 + local row) * 2048 * 8)"""
        A(f"  s_lshl_b32 s{R_X}, s{S_WAVE}, 2")
        A(f"  s_add_u32 s{R_X}, s{R_X}, s{S_XR}")
        if SPLITK:
            A(f"  s_lshl_b32 s{R_Y}, s2, 5")
            A(f"  s_add_u32 s{R_X}, s{R_X}, s{R_Y}")
            A(f"  s_mov_b32 s{R_S + 1}, 0")
            A(f"  s_mov_b32 s{R_S}, s{R_X}")
            A(f"  s_lshl_b64 s[{R_S}:{R_S + 1}], s[{R_S}:{R_S + 1}], 14")
        else:
            A(f"  s_add_u32 s{R_X}, s{R_X}, s{S_ROW0}")
            A(f"  s_mul_i32 s{R_S}, s{R_X}, s{S_OSTR}")
            A(f"  s_mul_hi_u32 s{R_S + 1}, s{R_X}, s{S_OSTR}")
            A(f"  s_lshl_b64 s[{R_S}:{R_S + 1}], s[{R_S}:{R_S + 1}], 2")
        A(f"  s_add_u32 s{R_TKR}, s{S_TK}, s{R_S}")
        A(f"  s_addc_u32 s{R_TKR + 1}, s{S_TK + 1}, s{R_S + 1}")

    def store_out(e):
        """entry e at index v[XB] of the output row: its position (v5), or (value, position) (v6)"""
        if SPLITK:
            A(f"  v_lshlrev_b32 v{XB}, 3, v{XB}")
            A(f"  global_store_dwordx2 v{XB}, v[{e}:{e + 1}], s[{R_TKR}:{R_TKR + 1}]")
        else:
            A(f"  v_lshlrev_b32 v{XB}, 2, v{XB}")
            A(f"  global_store_dword v{XB}, v{e + 1}, s[{R_TKR}:{R_TKR + 1}]")

    # ---- levels 1 and 2: the compaction's tau / the final's coarse cut
    hist(1)
    find()
    final_all = L("Lfa")
    A(f"  s_cmp_eq_u32 s{R_BIN}, -1")
    A(f"  s_cbranch_scc1 {final_all}")                 # fewer than TOPK_N entries: keep / take them all
    A(f"  s_mov_b32 s{R_TAU}, s{R_BIN}")
    A(f"  s_mov_b32 s{R_ABOVE}, s{R_ABV}")
    A(f"  s_sub_u32 s{R_NEED}, s{R_NEED}, s{R_ABV}")
    hist(2)
    find()
    A(f"  s_lshl_b32 s{R_TAU}, s{R_TAU}, 11")
    A(f"  s_or_b32 s{R_TAU}, s{R_TAU}, s{R_BIN}")      # (b1 << 11) | b2: key >> 10 of the cut
    A(f"  s_add_u32 s{R_ABOVE}, s{R_ABOVE}, s{R_ABV}")
    A(f"  s_cmp_eq_u32 s{S_XF}, 0")
    final = L("Lfx")
    A(f"  s_cbranch_scc0 {final}")
    # ---- compaction: keep key >= (b1 << 21 | b2 << 10)
    A(f"  s_lshl_b32 s{R_TAU}, s{R_TAU}, 10")
    write_back()
    A(f"  s_mov_b32 m0, s{S_XR}")
    A("  s_nop 0")
    A(f"  s_movreld_b32 s{S_CNT}, s{R_POS}")
    A(f"  s_ashr_i32 s{R_X}, s{R_TAU}, 31")             # tau key -> fp32 bits
    A(f"  s_not_b32 s{R_X}, s{R_X}")
    A(f"  s_or_b32 s{R_X}, s{R_X}, 0x80000000")
    A(f"  s_xor_b32 s{R_X}, s{R_X}, s{R_TAU}")
    A(f"  s_movreld_b32 s{S_TAU}, s{R_X}")
    if SPLITK:                                         # publish the row's cut (key domain) to the other pieces
        A(f"  s_lshl_b32 s{R_Y}, s{S_WAVE}, 2")
        A(f"  s_add_u32 s{R_Y}, s{R_Y}, s{S_XR}")
        A(f"  s_add_u32 s{R_Y}, s{R_Y}, s{S_ROW0}")
        A(f"  s_lshl_b32 s{R_Y}, s{R_Y}, 2")
        A("  s_mov_b64 exec, 1")
        A(f"  v_mov_b32 v{XE}, s{R_Y}")
        A(f"  v_mov_b32 v{XF}, s{R_TAU}")
        A(f"  global_atomic_umax v{XE}, v{XF}, s[{S_TG}:{S_TG + 1}]")
        A("  s_mov_b64 exec, -1")
    p1, vd = L("Lvp"), L("Lvd")
    A(f"  s_cmp_ge_u32 s{S_XR}, 2")
    A(f"  s_cbranch_scc1 {p1}")
    for p, lab in ((0, None), (1, p1)):
        if lab:
            A(f"{lab}:")
        A(f"  v_mov_b32 v{VT[p]}, s{S_TAU + 2 * p + 1}")
        A("  s_mov_b32 exec_hi, 0")
        A(f"  v_mov_b32 v{VT[p]}, s{S_TAU + 2 * p}")
        A("  s_mov_b32 exec_hi, -1")
        A(f"  s_branch {vd}")
    A(f"{vd}:")
    A(f"  s_setpc_b64 s[{S_RET}:{S_RET + 1}]")

    # ---- final: level 3 -> the exact cut, then the positions (ties at the cut by buffer order)
    A(f"{final}:")
    A(f"  s_sub_u32 s{R_NEED}, s{R_NEED}, s{R_ABV}")
    hist(3)
    find()
    A(f"  s_lshl_b32 s{R_TAU}, s{R_TAU}, 10")
    A(f"  s_or_b32 s{R_TAU}, s{R_TAU}, s{R_BIN}")      # the exact cut key
    A(f"  s_add_u32 s{R_ABOVE}, s{R_ABOVE}, s{R_ABV}")  # entries strictly above it
    A(f"  s_movk_i32 s{R_TOT}, {TOPK_N}")
    A(f"  s_sub_u32 s{R_TOT}, s{R_TOT}, s{R_ABOVE}")    # ties to take
    out_base()
    A(f"  s_mov_b32 s{R_POS}, 0")                       # > cut written
    A(f"  s_mov_b32 s{R_BIN}, 0")                       # ties taken

    def out_body(nxt):
        for i, e in enumerate(EP):
            slot_guard(i, nxt)
            valid(i, f"  v_cmp_lt_u32 s[{R_P}:{R_P + 1}], s{R_TAU}, v{e}")
            A(f"  v_mbcnt_lo_u32_b32 v{XB}, exec_lo, 0")
            A(f"  v_mbcnt_hi_u32_b32 v{XB}, exec_hi, v{XB}")
            A(f"  v_add_u32 v{XB}, s{R_POS}, v{XB}")
            store_out(e)
            A(f"  s_bcnt1_i32_b64 s{R_X}, exec")
            A(f"  s_add_u32 s{R_POS}, s{R_POS}, s{R_X}")
            valid(i, f"  v_cmp_eq_u32 s[{R_P}:{R_P + 1}], s{R_TAU}, v{e}")
            A(f"  v_mbcnt_lo_u32_b32 v{XB}, exec_lo, 0")
            A(f"  v_mbcnt_hi_u32_b32 v{XB}, exec_hi, v{XB}")
            A(f"  s_bcnt1_i32_b64 s{R_X}, exec")
            A(f"  v_add_u32 v{XB}, s{R_BIN}, v{XB}")
            A(f"  v_cmp_gt_u32 vcc, s{R_TOT}, v{XB}")
            A("  s_and_b64 exec, exec, vcc")
            A(f"  v_add_u32 v{XB}, s{R_ABOVE}, v{XB}")
            store_out(e)
            A(f"  s_add_u32 s{R_BIN}, s{R_BIN}, s{R_X}")

    chunks(out_body)
    A(f"  s_setpc_b64 s[{S_RET}:{S_RET + 1}]")

    # ---- fewer than TOPK_N entries: compaction keeps all (not reached: m >= CAP - 64); final writes them, -1 after
    A(f"{final_all}:")
    A(f"  s_cmp_eq_u32 s{S_XF}, 0")
    ret = L("Lret")
    A(f"  s_cbranch_scc1 {ret}")
    out_base()
    A(f"  s_mov_b32 s{R_POS}, 0")

    def all_body(nxt):
        for i, e in enumerate(EP):
            slot_guard(i, nxt)
            valid(i)
            A(f"  v_mbcnt_lo_u32_b32 v{XB}, exec_lo, 0")
            A(f"  v_mbcnt_hi_u32_b32 v{XB}, exec_hi, v{XB}")
            A(f"  v_add_u32 v{XB}, s{R_POS}, v{XB}")
            store_out(e)
            A(f"  s_bcnt1_i32_b64 s{R_X}, exec")
            A(f"  s_add_u32 s{R_POS}, s{R_POS}, s{R_X}")

    chunks(all_body)
    if SPLITK:                                      # padding (value 0: below any entry, position -1)
        A(f"  v_mov_b32 v{XC}, 0")
        A(f"  v_mov_b32 v{XD}, -1")
    else:
        A(f"  v_mov_b32 v{XC}, -1")
    for k in range(TOPK_N // 64):
        A(f"  v_add_u32 v{XB}, {64 * k}, v{V_L}")
        A(f"  v_cmp_le_u32 vcc, s{R_POS}, v{XB}")
        A(f"  s_and_saveexec_b64 s[{R_P}:{R_P + 1}], vcc")
        if SPLITK:
            A(f"  v_lshlrev_b32 v{XB}, 3, v{XB}")
            A(f"  global_store_dwordx2 v{XB}, v[{XC}:{XD}], s[{R_TKR}:{R_TKR + 1}]")
        else:
            A(f"  v_lshlrev_b32 v{XB}, 2, v{XB}")
            A(f"  global_store_dword v{XB}, v{XC}, s[{R_TKR}:{R_TKR + 1}]")
        A(f"  s_mov_b64 exec, s[{R_P}:{R_P + 1}]")
    A(f"{ret}:")
    A("  s_mov_b64 exec, -1")
    A(f"  s_setpc_b64 s[{S_RET}:{S_RET + 1}]")
    return c


_k = {}


def kernel():
    if VERSION not in _k:
        src = source()
        _k[VERSION] = Kernel(src.split(".globl ")[1].split()[0], src,
                             KA6 if SPLITK else KA5 if TOPK else KA3 if SPLIT else KA)
    return _k[VERSION]


def blocks(cu_starts, cu_ends, n_keys, rows=32, split=8192):
    """blk table [nblk, 4] int32: row0, nrows, klo, khi per (block of 32 rows, key range of <= split keys): klo a
    multiple of 256 from the block's lowest row start, khi up to its highest row end. Splitting the key range keeps
    the GPU busy on vLLM's sub-calls (~600-1200 rows: 20-40 row blocks)."""
    import torch

    M = cu_starts.shape[0]
    nb = (M + rows - 1) // rows
    pad = nb * rows - M
    ks = torch.nn.functional.pad(cu_starts.int(), (0, pad), value=2**30).view(nb, rows)
    ke = torch.nn.functional.pad(cu_ends.int(), (0, pad), value=0).view(nb, rows)
    row0 = torch.arange(nb, device=cu_starts.device, dtype=torch.int32) * rows
    nrows = torch.clamp(M - row0, max=rows)
    klo = (ks.min(1).values // TILE) * TILE
    khi = ke.max(1).values
    # pieces [klo + i * split, min(khi, klo + (i + 1) * split)) for i < ceil((khi - klo) / split); a fixed count per
    # call (the widest block's) keeps this on the GPU without a sync: empty pieces get klo >= khi (the kernel exits)
    nsp = (n_keys + TILE + split - 1) // split                  # an upper bound from the key count: no host sync
    i = torch.arange(max(nsp, 1), device=cu_starts.device, dtype=torch.int64)
    lo = klo[:, None].long() + i[None, :] * split
    hi = torch.minimum(khi[:, None].long(), lo + split)
    t = torch.stack([row0[:, None].expand_as(lo).long(), nrows[:, None].expand_as(lo).long(), lo, hi], 2)
    return t.reshape(-1, 4).int().contiguous()


def fp8_mqa_logits(Q, KV, kv_scales, weights, cu_starts, cu_ends, clean_logits=False):
    """aiter's signature; KV / kv_scales must stay readable up to 256 rows past the last key (a tile's tail)."""
    import torch

    assert not clean_logits
    M, H, D = Q.shape
    assert H == 32 and D == 128, (H, D)
    N = KV.shape[0]
    ostride = (N + TILE - 1) // TILE * TILE
    out = torch.empty((M, ostride), dtype=torch.float32, device=Q.device)[:, :N]
    s = kv_scales.reshape(-1)
    if s.dtype != torch.float32:
        s = s.contiguous().view(torch.float32).reshape(-1)
    blk = blocks(cu_starts, cu_ends, N)
    if SPLIT:
        qp, qs, w2 = qprep(Q, weights)
        kernel()(blk.shape[0], 512, q=Q.contiguous(), k=KV, ksc=s, w=w2, out=out, blk=blk, n_keys=N,
                 ostride=ostride, nblk=blk.shape[0], qp=qp, qs=qs, mpad=qp.shape[1])
        return out
    kernel()(blk.shape[0], 512, q=Q.contiguous(), k=KV, ksc=s, w=weights.contiguous().float(), out=out, blk=blk,
             n_keys=N, ostride=ostride, nblk=blk.shape[0])
    return out


_cand = {}


def topk(Q, KV, kv_scales, weights, cu_starts, cu_ends, tk):
    """P2 (PLOG_V=5): each row's top-2048 key positions over its window [cu_starts, cu_ends) into tk [M, >= 2048]
    int32 rows (-1 padded), without the logits. One key range per CTA (no key split: every key of a row in one CTA);
    rows' windows must start at their block's first tile (one request: cu_starts all 0). KV / kv_scales readable up to
    256 keys past the last."""
    import torch

    assert TOPK
    M, H, D = Q.shape
    assert H == 32 and D == 128 and tk.stride(1) == 1 and tk.dtype == torch.int32
    N = KV.shape[0]
    s = kv_scales.reshape(-1)
    if s.dtype != torch.float32:
        s = s.contiguous().view(torch.float32).reshape(-1)
    blk = blocks(cu_starts, cu_ends, N, split=1 << 30)
    need = (M + 32) * CAP * 8
    cb = _cand.get(Q.device)
    if cb is None or cb.numel() < need:
        cb = _cand[Q.device] = torch.empty(need, dtype=torch.uint8, device=Q.device)
    kernel()(blk.shape[0], 512, q=Q.contiguous(), k=KV, ksc=s, w=weights.contiguous().float(), cand=cb, blk=blk,
             n_keys=N, tks=tk.stride(0), nblk=blk.shape[0], tk=tk, ke=cu_ends.int().contiguous())
    return tk


_merge_k = {}


def _merge_kernel():
    if not _merge_k:
        import triton
        import triton.language as tl

        @triton.jit
        def merge(part, blk, tk, tks, M, nsp, PP: tl.constexpr):
            """One row: the top-2048 by value over its key pieces' partial top-2048 (value, position) lists (empty
            pieces: klo >= khi, skipped; padding (0, -1) sorts last); positions to tk[row, :2048], -1 padded."""
            row = tl.program_id(0)
            rb = row // 32
            loc = row % 32
            j = tl.arange(0, PP * 2048)
            pc = j // 2048
            b = rb * nsp + pc
            ok = pc < nsp
            klo = tl.load(blk + b * 4 + 2, mask=ok, other=0)
            khi = tl.load(blk + b * 4 + 3, mask=ok, other=0)
            ok = ok & (klo < khi)
            off = ((b.to(tl.int64) * 32 + loc) * 2048 + j % 2048) * 2
            v = tl.load(part + off, mask=ok, other=0).to(tl.uint32).to(tl.int64)
            pos = tl.load(part + off + 1, mask=ok, other=-1)
            # the 2048th largest value: a binary search on its bits (counts of v >= t), no sort
            t = tl.zeros((), tl.int64)
            for bit in tl.static_range(31, -1, -1):
                c = t | (1 << bit)
                if tl.sum((v >= c).to(tl.int32), 0) >= 2048:
                    t = c
            gt = v > t
            ngt = tl.sum(gt.to(tl.int32), 0)
            eq = v == t
            sel = gt | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= 2048 - ngt))
            idx = tl.cumsum(sel.to(tl.int32), 0) - 1
            tl.store(tk + row.to(tl.int64) * tks + idx, pos, mask=sel & (row < M))

        _merge_k["k"] = merge
    return _merge_k["k"]


_part = {}


def topk_split(Q, KV, kv_scales, weights, cu_starts, cu_ends, tk, pieces=4):
    """P2 with each 32-row block's key range in `pieces` pieces (PLOG_V=6): per (block, piece) CTA the piece's
    top-2048 (value, position), then a merge per row (for few rows: a rank's own quarter of a sub-batch).
    Same contract as topk()."""
    import torch
    import triton

    assert SPLITK
    M, H, D = Q.shape
    assert H == 32 and D == 128 and tk.stride(1) == 1 and tk.dtype == torch.int32
    N = KV.shape[0]
    s = kv_scales.reshape(-1)
    if s.dtype != torch.float32:
        s = s.contiguous().view(torch.float32).reshape(-1)
    split = max(TILE, (N + TILE + pieces - 1) // pieces + TILE - 1) // TILE * TILE
    blk = blocks(cu_starts, cu_ends, N, split=split)
    nb = blk.shape[0]
    nsp = (N + TILE + split - 1) // split
    dev = Q.device
    need = (nb * 32 + 32) * CAP * 8
    cb = _cand.get(dev)
    if cb is None or cb.numel() < need:
        cb = _cand[dev] = torch.empty(need, dtype=torch.uint8, device=dev)
    pb = _part.get(dev)
    if pb is None or pb.numel() < nb * 32 * 2048 * 2:
        pb = _part[dev] = torch.empty(nb * 32 * 2048 * 2, dtype=torch.int32, device=dev)
    tg = torch.zeros(M + 32, dtype=torch.int32, device=dev)
    kernel()(nb, 512, q=Q.contiguous(), k=KV, ksc=s, w=weights.contiguous().float(), cand=cb, blk=blk,
             n_keys=N, tks=0, nblk=nb, tk=pb, ke=cu_ends.int().contiguous(), tg=tg)
    _merge_kernel()[(M,)](pb, blk, tk, tk.stride(0), M, nsp, PP=triton.next_power_of_2(nsp), num_warps=8)
    return tk


PARTS = 4


_qk = {}


def _qprep_kernel():
    if not _qk:
        import triton
        import triton.language as tl

        @triton.jit
        def k(q, w, qp, ex, w2, M, Mpad, BR: tl.constexpr, PARTS: tl.constexpr):
            """BR rows per program: r = 1/2 sum_h w_h q_h (fp32), then PARTS fp8 parts with e8m0 scales."""
            rows = tl.program_id(0) * BR + tl.arange(0, BR)
            rm = rows < M
            d = tl.arange(0, 128)
            hh = tl.arange(0, 32)
            wt = tl.load(w + rows[:, None] * 32 + hh[None, :], mask=rm[:, None], other=0.0)      # [BR, 32]
            tl.store(w2 + rows[:, None] * 32 + hh[None, :], 0.5 * wt, mask=rm[:, None])
            r = tl.zeros((BR, 128), tl.float32)
            for h in tl.static_range(32):
                wh = tl.sum(tl.where(hh[None, :] == h, wt, 0.0), 1)                                # [BR]
                qh = tl.load(q + rows[:, None] * 4096 + h * 128 + d[None, :], mask=rm[:, None], other=0.0)
                r += wh[:, None] * qh.to(tl.float32)
            r = 0.5 * r
            packed = tl.zeros((BR,), tl.int32)
            for p in tl.static_range(PARTS):
                mx = tl.maximum(tl.max(tl.abs(r), 1), 1e-30)
                e = tl.minimum(tl.maximum(tl.math.ceil(tl.math.log2(mx / 448.0)), -127.0), 127.0)
                sc = tl.math.exp2(e)
                c = (r / sc[:, None]).to(tl.float8e4nv)
                tl.store(qp + p * Mpad * 128 + rows[:, None] * 128 + d[None, :], c, mask=rm[:, None])
                packed = packed | ((e.to(tl.int32) + 127) << (8 * p))
                r = r - c.to(tl.float32) * sc[:, None]
            tl.store(ex + rows, packed, mask=rm)

        _qk["k"] = k
    return _qk["k"]


def qprep(Q, weights):
    """v3: q' = 1/2 sum_h w_h q_h per row as PARTS fp8 parts with power-of-two (e8m0) per-row scales (4 parts
    keep the exact top-2048 sets, 3.4e-7 of the row max), laid out [part][row][128] with 32 zero rows of padding;
    the scales packed one byte per part into an int32 per row; and w / 2. One Triton kernel (qprep_ref: the torch
    version, ~0.4 ms per call of ~630 rows)."""
    import torch

    M = Q.shape[0]
    assert PARTS <= 4 and Q.is_contiguous()
    qp = torch.zeros((PARTS, M + 32, 128), dtype=torch.float8_e4m3fn, device=Q.device)
    ex = torch.zeros((M + 32,), dtype=torch.int32, device=Q.device)
    w2 = torch.empty((M, 32), dtype=torch.float32, device=Q.device)
    BR = 16
    _qprep_kernel()[((M + BR - 1) // BR,)](Q, weights.float().contiguous(), qp, ex, w2, M, M + 32, BR=BR,
                                            PARTS=PARTS, num_warps=4)
    return qp, ex, w2


def qprep_ref(Q, weights):
    """v3: q' = 1/2 sum_h w_h q_h per row as PARTS fp8 parts with power-of-two (e8m0) per-row scales (4 parts
    keep the exact top-2048 sets, 3.4e-7 of the row max), laid out [part][row][128] with 32 zero rows of padding;
    the scales packed one byte per part into an int32 per row; and w / 2."""
    import torch

    M = Q.shape[0]
    w = weights.float()
    r = 0.5 * torch.einsum("mh,mhd->md", w, Q.float())
    qp = torch.zeros((PARTS, M + 32, 128), dtype=torch.float8_e4m3fn, device=Q.device)
    ex = torch.zeros((M + 32, 4), dtype=torch.uint8, device=Q.device)
    for p in range(PARTS):
        e = torch.ceil(torch.log2(r.abs().amax(1).clamp_min(1e-30) / 448.0)).clamp(-127, 127)
        sc = torch.exp2(e)[:, None]
        c = (r / sc).to(torch.float8_e4m3fn)
        qp[p, :M] = c
        ex[:M, p] = (e + 127).to(torch.uint8)
        r = r - c.float() * sc
    return qp, ex.view(torch.int32).reshape(-1), (0.5 * w).contiguous()
