"""The indexer's decode logits from the paged FP8 K cache, gfx950 asm (asm/kmod).
A drop-in for vLLM's `rocm_fp8_paged_mqa_logits` on its decode call (next_n 1: R = B * NN rows, each with its own
seq_len and block-table row; NN = 1 + MTP tokens):

    logits[r, t] = s[t] * sum_h w[r, h] relu(q[r, h] . k[t]),   t < seq_lens[r]   (s[t] > 0: out of the sum)

into vLLM's workspace contract ([R, max_model_len] fp32, columns past a row's length are scratch). Rows NN b ..
NN b + NN - 1 are one request (MTP: consecutive lengths, the same pages): its K is read once, through the block
table of its last (longest) row, for all NN rows; stock reads it once per row.

Page layout (vLLM's SHUFFLE indexer-K cache, block size 64): 64 x 128 fp8 as [4 tiles, 8 chunks of 16 B,
16 tokens, 16 B] (token t, chunk c at 2048 (t / 16) + 256 c + 16 (t % 16)), then 64 fp32 scales: 8448 B.

Grid: B * S CTAs of 4 waves (S = 2^slog per request). CTA x: request b = x >> slog, slot j = x & (S - 1); wave w
takes the request's 32-key groups g = 4 j + w + 4 S k, k = 0, 1, ... < its count (page ids by SMEM a group ahead,
not in one VGPR, lane k, which allowed <= 64 groups a wave). Per group the B operands come straight from the page
(lane L: token 32 (g % 2) + L % 32, chunks h + 2m, h = L / 32: 4 dwordx4, + its scale), two groups in flight ahead
(a ring of 3); per row 2 x v_mfma_f32_32x32x64_f8f6f4 (A = the row's q, 32 heads x 128 dims: 16 VGPRs) -> D
[32 heads x 32 keys] (lane l: key l % 32, heads 8 (j / 4) + 4 (l / 32) + j % 4), the fold sum_j w_j max(D_j, 0);
per row pair one v_permlane32_swap + add, x the key scale, one store (row 2p in lanes 0-31, 2p + 1 in 32-63). No LDS.

v1: correctness first (conservative s_nop after the MFMAs). Correct, 1.2-1.4x stock, ~2.5x its byte floor: one wave
per SIMD with 2 groups in registers ahead keeps only ~8 MB of loads in flight GPU-wide (memory-latency bound).
v2: the groups' bytes go to an LDS ring by direct-to-LDS loads (D = 8 groups per wave in flight, 4352 B each:
139 KB per CTA, ~35 MB GPU-wide), ds_read into one B-operand set; per group the 8 MFMAs back to back into 4
accumulators (rows), one wait, the 4 folds (plog v1's order).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("q", "ptr"), ("w", "ptr"), ("kv", "ptr"), ("bt", "ptr"), ("lens", "ptr"), ("out", "ptr"),
           ("ostride", "u32"), ("bt_stride", "u32"), ("page_bytes", "u32"), ("slog", "u32"))
assert KA.off["ostride"] == 48 and KA.size == 64
KA3 = KArgs(*KA.args, ("hist", "ptr"))                 # v3: + the rows' global 11-bit key histograms [R, 2048] u32
assert KA3.off["hist"] == 64

VERSION = int(os.environ.get("DLOG_V", "1"))
HIST = VERSION == 3                   # v3 = v1 + the top-k's first histogram (indexer/dtopk.py) on the fly
NHC = 16                              # v3: histogram copies per row [R, NHC, 2048]: CTA x adds into copy x % NHC.
# CTAs go to the 8 XCDs round-robin (x % 8), so a copy is only touched from one XCD: the plain (L2, non-coherent
# across XCDs) atomics are exact, and same-address contention drops NHC-fold
NN = 4                                # rows per request (1 + MTP 3)
BS = 64                               # tokens per page
NOP = int(os.environ.get("DLOG_NOP", "20"))       # wait states after an MFMA (v1: plog v0's conservative counts)
RING = 3                              # groups in registers: the current one + two in flight
KNOCK = frozenset(x for x in os.environ.get("DLOG_KNOCK", "").split(",") if x)   # timing only: mfma, fold, store, load,
# seq (v1: pages g / 2 from the pool's start instead of the block table's: consecutive pages)
S_G0 = 49                             # this wave's first group (seq knock-out)
S_KT, S_PIDN, S_BTR, S_HGS, S_G0B = 52, 53, 54, 56, 57
S_LN = 44                             # v3: s[44:47] the request's NN row lengths   # v1 / v3: K, the next group's page id, s[54:55] the bt row,
#                                                          GS / 2 x 4 B, g0 / 2 x 4 B
S_HIST = 50                           # v3: s[50:51] hist
V_RE = (9, 10)                        # v3: per row pair, this lane's row end
V_HB = (11, 12)                       # v3: per row pair, this lane's row's LDS histogram base (8192 (2p + h))
V_ONE = 13

# SGPRs
S_Q, S_W, S_KV, S_BT, S_LENS, S_OUT = 4, 6, 8, 10, 12, 14
S_OSTR, S_BTS, S_PGB, S_SLOG = 16, 17, 18, 19
S_WAVE, S_B, S_J, S_N, S_G, S_NG, S_K, S_GS = 20, 21, 22, 23, 24, 25, 26, 27
S_PB = (28, 30, 32)                   # per ring slot: page base s[x:x+1]
S_OB = 34                             # s[34:35] output base of the current group (out + 128 g)
S_T = 40                              # temps 40..47
S_GL = 48                             # group of the slot loads (k of the next load)

# VGPRs
V_TID, V_L, V_L32, V_H = 0, 1, 2, 3
V_KOFF = 4                            # lane's byte offset in a page (token, chunk h)
V_SOFF = 5                            # lane's key-scale offset (8192 + 4 token)
V_BTV = 6                             # lane k: page id of the wave's k-th group
V_ST = (7, 8)                         # per row pair: store offset of this lane's (row, key % 32)
QA = [16 + 16 * r for r in range(NN)]         # 16..79
WV = [80 + 16 * r for r in range(NN)]         # 80..143
KB = [144 + 20 * i for i in range(RING)]      # 144..203: 16 B-operand VGPRs + 1 scale (+3 pad) per slot
ACC = 204                                     # 204..219
F = 220                                       # 220..223: per row its folded value
T0, T1, T2, T3 = 224, 225, 226, 227
NV = 228


def source(name=None, rs=NN, off=0, nr=NN):
    """v1 / v3; rs rows a request (1 + MTP), this launch's rows [off, off + nr) of each (nr 2 or 4, even off): MTP 5's
    6 rows as rows 0-3 then rows 4-5 (two launches: each request's K read twice, vLLM's reads it 6 times)."""
    assert nr in (2, 4) and off % 2 == 0 and off + nr <= rs, (rs, off, nr)
    std = (rs, off, nr) == (NN, 0, NN)
    name = name or (f"dlog_v{VERSION}" + ("" if std else f"_rs{rs}o{off}n{nr}")
                    + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else ""))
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
    END = ".Ltail" if HIST else ".Lend"
    if HIST:                                              # zero the CTA's 4 x 2048-bin histogram (32 KB), barrier
        A(f"  s_load_dwordx2 s[{S_HIST}:{S_HIST + 1}], s[0:1], 64")
        for i in range(4):
            A(f"  v_mov_b32 v{ACC + i}, 0")
        A(f"  v_lshlrev_b32 v{T0}, 4, v{V_TID}")
        for i in range(8):
            A(f"  ds_write_b128 v{T0}, v[{ACC}:{ACC + 3}] offset:{4096 * i}")
        A(f"  v_mov_b32 v{V_ONE}, 1")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
    A(f"  s_lshr_b32 s{S_B}, s2, s{S_SLOG}")              # request
    A(f"  s_lshl_b32 s{S_T}, 1, s{S_SLOG}")
    A(f"  s_sub_u32 s{S_T}, s{S_T}, 1")
    A(f"  s_and_b32 s{S_J}, s2, s{S_T}")                  # slot
    A(f"  s_lshl_b32 s{S_GS}, 4, s{S_SLOG}")              # group stride 4 S
    # n = the request's last row's length; G = ceil(n / 32); this wave's first group g0 = 4 j + w
    A(f"  s_mul_i32 s{S_T}, s{S_B}, {4 * rs}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {4 * (off + nr - 1)}")
    A(f"  s_load_dword s{S_N}, s[{S_LENS}:{S_LENS + 1}], s{S_T}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S_NG}, s{S_N}, 31")
    A(f"  s_lshr_b32 s{S_NG}, s{S_NG}, 5")
    A(f"  s_lshl_b32 s{S_G}, s{S_J}, 2")
    A(f"  s_add_u32 s{S_G}, s{S_G}, s{S_WAVE}")
    A(f"  s_cmp_ge_u32 s{S_G}, s{S_NG}")
    A(f"  s_cbranch_scc1 {END}")
    # K = this wave's group count = ceil((G - g0) / GS)
    A(f"  s_sub_u32 s{S_T}, s{S_NG}, s{S_G}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_GS}")
    A(f"  s_sub_u32 s{S_T}, s{S_T}, 1")
    A(f"  s_add_u32 s{S_T + 1}, s{S_SLOG}, 2")
    A(f"  s_lshr_b32 s{S_K}, s{S_T}, s{S_T + 1}")          # K (GS = 2^(slog + 2))
    # page ids (v3.1): one SMEM load per group, issued a group ahead (load()): bt row (NN b + NN - 1), entry
    # (g0 + k GS) / 2 = g0 / 2 + k GS / 2 (GS even); k >= K: the first group's page. v1 / v3 held the wave's page ids
    # in one VGPR (lane k), which capped a wave at 64 groups and slog at log2(max_model_len / 32 / 256) (7 at 1M):
    # at many requests x short contexts most CTAs then had one group and the histogram overhead
    A(f"  s_mov_b32 s{S_KT}, s{S_K}")
    A(f"  s_mul_i32 s{S_T}, s{S_B}, {rs}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {off + nr - 1}")
    A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_BTS}")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 2")
    A(f"  s_add_u32 s{S_BTR}, s{S_BT}, s{S_T}")
    A(f"  s_addc_u32 s{S_BTR + 1}, s{S_BT + 1}, 0")
    A(f"  s_lshl_b32 s{S_HGS}, s{S_GS}, 1")               # (GS / 2) x 4 B
    A(f"  s_lshr_b32 s{S_G0B}, s{S_G}, 1")
    A(f"  s_lshl_b32 s{S_G0B}, s{S_G0B}, 2")              # (g0 / 2) x 4 B
    A(f"  s_load_dword s{S_PIDN}, s[{S_BTR}:{S_BTR + 1}], s{S_G0B}")
    # lane offsets in a page: token t = 32 (g0 % 2) + L % 32 (GS is even: every group of the wave has g0's parity)
    A(f"  s_and_b32 s{S_T}, s{S_G}, 1")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 5")
    A(f"  v_add_u32 v{T0}, s{S_T}, v{V_L32}")              # t
    A(f"  v_lshrrev_b32 v{T1}, 4, v{T0}")
    A(f"  v_lshlrev_b32 v{T1}, 11, v{T1}")                 # 2048 (t / 16)
    A(f"  v_and_b32 v{T2}, 15, v{T0}")
    A(f"  v_lshl_add_u32 v{T1}, v{T2}, 4, v{T1}")          # + 16 (t % 16)
    A(f"  v_lshl_add_u32 v{V_KOFF}, v{V_H}, 8, v{T1}")     # + 256 h (chunk h; chunk h + 2m at + 512 m)
    A(f"  v_lshlrev_b32 v{V_SOFF}, 2, v{T0}")
    A(f"  v_add_u32 v{V_SOFF}, {BS * 128}, v{V_SOFF}")
    # q and w of the group's nr rows
    for r in range(nr):
        A(f"  s_mul_i32 s{S_T}, s{S_B}, {rs}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, {off + r}")          # row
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
        A(f"  v_lshlrev_b32 v{T1}, 4, v{V_H}")                # heads 8 jj + 4 h .. + 3
        for jj in range(4):
            A(f"  global_load_dwordx4 v[{WV[r] + 4 * jj}:{WV[r] + 4 * jj + 3}], v{T1}, s[{S_T + 2}:{S_T + 3}] "
              f"offset:{32 * jj}")
    # store offsets per row pair p: row NN b + 2p + h, key L % 32
    if HIST:                                              # the nr rows' own lengths (not n - nr + 1 + r,
        if std:                                           # consecutive: under DCP a rank's local lengths grow by 0
            A(f"  s_lshl_b32 s{S_T}, s{S_B}, {(4 * NN).bit_length() - 1}")   # or 1 and the histogram would
        else:                                                                # undercount the compaction's keys)
            A(f"  s_mul_i32 s{S_T}, s{S_B}, {4 * rs}")
            if off:
                A(f"  s_add_u32 s{S_T}, s{S_T}, {4 * off}")
        A(f"  s_load_dwordx{nr} s[{S_LN}:{S_LN + nr - 1}], s[{S_LENS}:{S_LENS + 1}], s{S_T}")
        A("  s_waitcnt lgkmcnt(0)")
    for p in range(nr // 2):
        A(f"  s_mul_i32 s{S_T}, s{S_B}, {rs}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, {off + 2 * p}")
        A(f"  v_add_u32 v{T0}, s{S_T}, v{V_H}")
        A(f"  v_mul_lo_u32 v{T0}, v{T0}, s{S_OSTR}")
        A(f"  v_add_u32 v{T0}, v{T0}, v{V_L32}")
        A(f"  v_lshlrev_b32 v{V_ST[p]}, 2, v{T0}")
        if HIST:                                          # row end lens[NN b + 2p + h], LDS base 8192 (2p + h)
            A(f"  v_mov_b32 v{V_RE[p]}, s{S_LN + 2 * p}")
            A(f"  v_mov_b32 v{T1}, s{S_LN + 2 * p + 1}")
            A(f"  v_cmp_eq_u32 vcc, 1, v{V_H}")
            A(f"  v_cndmask_b32 v{V_RE[p]}, v{V_RE[p]}, v{T1}, vcc")
            A(f"  v_lshlrev_b32 v{V_HB[p]}, 13, v{V_H}")
            A(f"  v_add_u32 v{V_HB[p]}, {8192 * 2 * p}, v{V_HB[p]}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b32 s{S_GL}, 0")
    A(f"  s_mov_b32 s{S_G0}, s{S_G}")

    def load(slot):
        """group k = S_GL's B operands + scale -> ring slot; S_GL += 1 (k >= K: the first group again, discarded)"""
        pb = S_PB[slot]
        if "seq" in KNOCK:
            A(f"  s_mul_i32 s{S_T}, s{S_GL}, s{S_GS}")
            A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_G0}")
            A(f"  s_lshr_b32 s{S_T}, s{S_T}, 1")
        else:                                                   # this group's page id (fetched a load ago),
            A("  s_waitcnt lgkmcnt(0)")                         # then the next one's
            A(f"  s_mov_b32 s{S_T}, s{S_PIDN}")
            A(f"  s_add_u32 s{S_T + 1}, s{S_GL}, 1")
            A(f"  s_cmp_lt_u32 s{S_T + 1}, s{S_KT}")
            A(f"  s_cselect_b32 s{S_T + 1}, s{S_T + 1}, 0")
            A(f"  s_mul_i32 s{S_T + 1}, s{S_T + 1}, s{S_HGS}")
            A(f"  s_add_u32 s{S_T + 1}, s{S_T + 1}, s{S_G0B}")
            A(f"  s_load_dword s{S_PIDN}, s[{S_BTR}:{S_BTR + 1}], s{S_T + 1}")
        A(f"  s_mul_i32 s{pb}, s{S_T}, s{S_PGB}")
        A(f"  s_mul_hi_u32 s{pb + 1}, s{S_T}, s{S_PGB}")
        A(f"  s_add_u32 s{pb}, s{pb}, s{S_KV}")
        A(f"  s_addc_u32 s{pb + 1}, s{pb + 1}, s{S_KV + 1}")
        kb = KB[slot]
        n_ld = 0 if "load" in KNOCK else 4
        for m in range(n_ld):
            A(f"  global_load_dwordx4 v[{kb + 4 * m}:{kb + 4 * m + 3}], v{V_KOFF}, s[{pb}:{pb + 1}] offset:{512 * m}")
        for _ in range(5 - n_ld - 1):
            A(f"  global_load_dword v{kb + 16}, v{V_SOFF}, s[{pb}:{pb + 1}]")      # knock-out: keep vmcnt counts
        A(f"  global_load_dword v{kb + 16}, v{V_SOFF}, s[{pb}:{pb + 1}]")
        A(f"  s_add_u32 s{S_GL}, s{S_GL}, 1")

    def fold(r, dst):
        for j in range(16):
            A(f"  v_max_f32 v{T2}, 0, v{ACC + j}")
            if j == 0:
                A(f"  v_mul_f32 v{dst}, v{T2}, v{WV[r] + j}")
            else:
                A(f"  v_fmac_f32 v{dst}, v{T2}, v{WV[r] + j}")

    def body(slot, wait):
        """group k (S_G) from ring slot; loads group k + 2 into slot (slot + 2) % 3; stores; k += 1"""
        kb = KB[slot]
        A(f"  s_waitcnt vmcnt({wait})")
        load((slot + 2) % RING)
        for r in range(nr):
            if "mfma" not in KNOCK:
                A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{ACC}:{ACC + 15}], v[{QA[r]}:{QA[r] + 7}], v[{kb}:{kb + 7}], 0")
                nops(NOP)
                A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{ACC}:{ACC + 15}], v[{QA[r] + 8}:{QA[r] + 15}], "
                  f"v[{kb + 8}:{kb + 15}], v[{ACC}:{ACC + 15}]")
                nops(NOP + 4)
            if "fold" in KNOCK:
                A(f"  v_mov_b32 v{F + r}, v{ACC}")
            else:
                fold(r, F + r)
        A(f"  s_lshl_b32 s{S_T}, s{S_G}, 7")                   # out + 128 g
        A(f"  s_add_u32 s{S_OB}, s{S_OUT}, s{S_T}")
        A(f"  s_addc_u32 s{S_OB + 1}, s{S_OUT + 1}, 0")
        for p in range(nr // 2):
            A(f"  v_mov_b32 v{T0}, v{F + 2 * p}")
            A(f"  v_mov_b32 v{T1}, v{F + 2 * p + 1}")
            A("  s_nop 1")
            A(f"  v_permlane32_swap_b32 v{T0}, v{T1}")
            A("  s_nop 4")
            A(f"  v_add_f32 v{T0}, v{T0}, v{T1}")
            A(f"  v_mul_f32 v{T0}, v{T0}, v{kb + 16}")
            if "store" in KNOCK:          # keep the vmcnt accounting: a load of the scale instead
                A(f"  global_load_dword v{T3}, v{V_SOFF}, s[{S_KV}:{S_KV + 1}]")
            else:
                A(f"  global_store_dword v{V_ST[p]}, v{T0}, s[{S_OB}:{S_OB + 1}]")
            if HIST:                      # bin = orderable key >> 21 of keys below the row's end -> LDS histogram
                A(f"  v_ashrrev_i32 v{T1}, 31, v{T0}")
                A(f"  v_or_b32 v{T1}, 0x80000000, v{T1}")
                A(f"  v_xor_b32 v{T1}, v{T1}, v{T0}")
                A(f"  v_lshrrev_b32 v{T1}, 21, v{T1}")
                A(f"  v_lshl_add_u32 v{T1}, v{T1}, 2, v{V_HB[p]}")
                A(f"  s_lshl_b32 s{S_T}, s{S_G}, 5")
                A(f"  v_add_u32 v{T2}, s{S_T}, v{V_L32}")
                A(f"  v_cmp_gt_u32 vcc, v{V_RE[p]}, v{T2}")
                A("  s_mov_b64 exec, vcc")
                if "dsadd" not in KNOCK:
                    A(f"  ds_add_u32 v{T1}, v{V_ONE}")
                A("  s_mov_b64 exec, -1")
        A(f"  s_add_u32 s{S_G}, s{S_G}, s{S_GS}")
        A(f"  s_sub_u32 s{S_K}, s{S_K}, 1")
        A(f"  s_cmp_eq_u32 s{S_K}, 0")
        A(f"  s_cbranch_scc1 {END}")

    # in flight at a body's wait, after its group's 5 loads: k = 0: group 1's loads (5); k = 1: group 2's loads +
    # group 0's stores (5 + nr / 2); then group k - 1's stores, group k + 1's loads, group k - 2's... in issue order:
    # [loads k] [stores k - 2] [loads k + 1] [stores k - 1] -> nr + 5
    load(0)
    load(1)
    body(0, 5)
    body(1, 5 + nr // 2)
    A(".Lloop:")
    for i in range(RING):
        body((2 + i) % RING, 5 + nr)
    A("  s_branch .Lloop")
    if HIST:
        # every wave (also those without groups) here: the histogram is complete after the barrier; wave w = row w
        # of the group (waves >= nr: none), lane l adds its 32 bins 32 l .. that are nonzero to
        # hist[rs b + off + w][x % NHC][bin]
        A(".Ltail:")
        A("  s_waitcnt vmcnt(0) lgkmcnt(0)")              # the ring's loads ahead land in the registers reused below
        A("  s_barrier")
        if nr < 4:
            A(f"  s_cmp_ge_u32 s{S_WAVE}, {nr}")
            A("  s_cbranch_scc1 .Lend")
        A(f"  v_lshlrev_b32 v{T3}, 7, v{V_TID}")              # 128 t: the LDS bytes of this lane's 32 bins
        H = KB[0]                                           # the ring's registers are free here: 32 bins
        for i in range(8):
            A(f"  ds_read_b128 v[{H + 4 * i}:{H + 4 * i + 3}], v{T3} offset:{16 * i}")
        A(f"  v_lshlrev_b32 v{T3}, 7, v{V_L}")                # 128 l within the row's copy
        A(f"  s_mul_i32 s{S_T}, s{S_B}, {rs}")
        if off:
            A(f"  s_add_u32 s{S_T}, s{S_T}, {off}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_WAVE}")          # row
        A(f"  s_mul_i32 s{S_T}, s{S_T}, {NHC}")
        A(f"  s_and_b32 s{S_T + 1}, s2, {NHC - 1}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_T + 1}")          # row NHC + copy
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 13")             # x 2048 bins x 4 B
        A(f"  s_lshr_b32 s{S_T}, s{S_T}, 19")
        A(f"  s_add_u32 s{S_T + 2}, s{S_HIST}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_T + 3}, s{S_HIST + 1}, s{S_T}")
        A("  s_waitcnt lgkmcnt(0)")
        for j in range(32 if "flush" not in KNOCK else 0):
            A(f"  v_cmp_ne_u32 vcc, 0, v{H + j}")
            A("  s_mov_b64 exec, vcc")
            A(f"  global_atomic_add v{T3}, v{H + j}, s[{S_T + 2}:{S_T + 3}] offset:{4 * j}")
            A("  s_mov_b64 exec, -1")
    A(".Lend:")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_endpgm")
    return kernel_source(name, c, KA3 if HIST else KA, lds=32768 if HIST else 0, vgprs=NV, agprs=0, sgprs=64,
                         block=256)


# v2 registers / LDS
D2 = int(os.environ.get("DLOG_D", "8"))              # groups in flight per wave
SLOT = 4096 + 256                                    # a group's B operands (4 x 1 KB, lane-major) + 64 x 4 B scales
WLDS = D2 * SLOT                                     # per wave
V2_KB = 144                                          # 144..160: the group's B operands + scale (from LDS)
V2_ACC = [164 + 16 * r for r in range(NN)]           # 164..227
V2_F = 228                                           # 228..231
V2_T = (232, 233, 234, 235)
V2_RD = 236                                          # 16 L: this lane's B-operand LDS byte offset in a slot
V2_RS = 237                                          # 4096 + 4 (L % 32): its key scale
NV2 = 240


def source_v2(name=None):
    name = name or f"dlog_v2_d{D2}"
    c = []
    A = c.append
    T0, T1, T2, T3 = V2_T

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    # prologue: as v1 (request, slot, n, G, this wave's g0 and count K, page ids, q / w)
    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L32}, 31, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_H}, 5, v{V_L}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_lshr_b32 s{S_B}, s2, s{S_SLOG}")
    A(f"  s_lshl_b32 s{S_T}, 1, s{S_SLOG}")
    A(f"  s_sub_u32 s{S_T}, s{S_T}, 1")
    A(f"  s_and_b32 s{S_J}, s2, s{S_T}")
    A(f"  s_lshl_b32 s{S_GS}, 4, s{S_SLOG}")
    A(f"  s_mul_i32 s{S_T}, s{S_B}, {4 * NN}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {4 * (NN - 1)}")
    A(f"  s_load_dword s{S_N}, s[{S_LENS}:{S_LENS + 1}], s{S_T}")
    # q and w of the request's NN rows (issued before the wait on n: independent of it)
    for r in range(NN):
        A(f"  s_mul_i32 s{S_T}, s{S_B}, {NN}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, {r}")
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 12")
        A(f"  s_add_u32 s{S_T + 2}, s{S_Q}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_T + 3}, s{S_Q + 1}, 0")
        A(f"  v_lshlrev_b32 v{T0}, 7, v{V_L32}")
        A(f"  v_lshl_add_u32 v{T0}, v{V_H}, 4, v{T0}")
        for ch in range(4):
            A(f"  global_load_dwordx4 v[{QA[r] + 4 * ch}:{QA[r] + 4 * ch + 3}], v{T0}, s[{S_T + 2}:{S_T + 3}] "
              f"offset:{32 * ch}")
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_T}, 7")
        A(f"  s_add_u32 s{S_T + 2}, s{S_W}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_T + 3}, s{S_W + 1}, 0")
        A(f"  v_lshlrev_b32 v{T1}, 4, v{V_H}")
        for jj in range(4):
            A(f"  global_load_dwordx4 v[{WV[r] + 4 * jj}:{WV[r] + 4 * jj + 3}], v{T1}, s[{S_T + 2}:{S_T + 3}] "
              f"offset:{32 * jj}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S_NG}, s{S_N}, 31")
    A(f"  s_lshr_b32 s{S_NG}, s{S_NG}, 5")
    A(f"  s_lshl_b32 s{S_G}, s{S_J}, 2")
    A(f"  s_add_u32 s{S_G}, s{S_G}, s{S_WAVE}")
    A(f"  s_cmp_ge_u32 s{S_G}, s{S_NG}")
    A("  s_cbranch_scc1 .Lend")
    A(f"  s_sub_u32 s{S_T}, s{S_NG}, s{S_G}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_GS}")
    A(f"  s_sub_u32 s{S_T}, s{S_T}, 1")
    A(f"  s_add_u32 s{S_T + 1}, s{S_SLOG}, 2")
    A(f"  s_lshr_b32 s{S_K}, s{S_T}, s{S_T + 1}")
    A(f"  v_mul_u32_u24 v{T0}, s{S_GS}, v{V_L}")
    A(f"  v_add_u32 v{T0}, s{S_G}, v{T0}")
    A(f"  v_cmp_gt_u32 vcc, s{S_K}, v{V_L}")
    A(f"  v_mov_b32 v{T1}, s{S_G}")
    A(f"  v_cndmask_b32 v{T0}, v{T1}, v{T0}, vcc")
    A(f"  v_lshrrev_b32 v{T0}, 1, v{T0}")
    A(f"  s_mul_i32 s{S_T}, s{S_B}, {NN}")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {NN - 1}")
    A(f"  s_mul_i32 s{S_T}, s{S_T}, s{S_BTS}")
    A(f"  v_add_u32 v{T0}, s{S_T}, v{T0}")
    A(f"  v_lshlrev_b32 v{T0}, 2, v{T0}")
    A(f"  global_load_dword v{V_BTV}, v{T0}, s[{S_BT}:{S_BT + 1}]")
    A(f"  s_and_b32 s{S_T}, s{S_G}, 1")
    A(f"  s_lshl_b32 s{S_T}, s{S_T}, 5")
    A(f"  v_add_u32 v{T0}, s{S_T}, v{V_L32}")
    A(f"  v_lshrrev_b32 v{T1}, 4, v{T0}")
    A(f"  v_lshlrev_b32 v{T1}, 11, v{T1}")
    A(f"  v_and_b32 v{T2}, 15, v{T0}")
    A(f"  v_lshl_add_u32 v{T1}, v{T2}, 4, v{T1}")
    A(f"  v_lshl_add_u32 v{V_KOFF}, v{V_H}, 8, v{T1}")
    A(f"  v_lshlrev_b32 v{V_SOFF}, 2, v{T0}")
    A(f"  v_add_u32 v{V_SOFF}, {BS * 128}, v{V_SOFF}")
    for p in range(NN // 2):
        A(f"  s_mul_i32 s{S_T}, s{S_B}, {NN}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, {2 * p}")
        A(f"  v_add_u32 v{T0}, s{S_T}, v{V_H}")
        A(f"  v_mul_lo_u32 v{T0}, v{T0}, s{S_OSTR}")
        A(f"  v_add_u32 v{T0}, v{T0}, v{V_L32}")
        A(f"  v_lshlrev_b32 v{V_ST[p]}, 2, v{T0}")
    # LDS read offsets: this wave's ring at WLDS * wave; slot i at + SLOT i
    A(f"  s_mul_i32 s{S_T + 7}, s{S_WAVE}, {WLDS}")          # s47: the wave's ring base (kept)
    A(f"  v_lshlrev_b32 v{V2_RD}, 4, v{V_L}")
    A(f"  v_add_u32 v{V2_RD}, s{S_T + 7}, v{V2_RD}")
    A(f"  v_lshlrev_b32 v{V2_RS}, 2, v{V_L32}")
    A(f"  v_add_u32 v{V2_RS}, s{S_T + 7}, v{V2_RS}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b32 s{S_GL}, 0")

    def load(slot):
        """group k = S_GL -> LDS slot (direct-to-LDS: instruction m's lanes land at slot + 1024 m + 16 L, the
        global immediate offset 512 m applies to the LDS side too, so M0 = slot + 512 m); S_GL += 1"""
        pb = S_PB[0]
        A(f"  s_cmp_lt_u32 s{S_GL}, 64")
        A(f"  s_cselect_b32 s{S_T}, s{S_GL}, 0")
        A("  s_nop 3")
        A(f"  v_readlane_b32 s{S_T}, v{V_BTV}, s{S_T}")
        A("  s_nop 1")
        A(f"  s_mul_i32 s{pb}, s{S_T}, s{S_PGB}")
        A(f"  s_mul_hi_u32 s{pb + 1}, s{S_T}, s{S_PGB}")
        A(f"  s_add_u32 s{pb}, s{pb}, s{S_KV}")
        A(f"  s_addc_u32 s{pb + 1}, s{pb + 1}, s{S_KV + 1}")
        for m in range(4):
            A(f"  s_add_u32 m0, s{S_T + 7}, {SLOT * slot + 512 * m}")
            A("  s_nop 0")
            A(f"  global_load_lds_dwordx4 v{V_KOFF}, s[{pb}:{pb + 1}] offset:{512 * m}")
        A(f"  s_add_u32 m0, s{S_T + 7}, {SLOT * slot + 4096}")
        A("  s_nop 0")
        A(f"  global_load_lds_dword v{V_SOFF}, s[{pb}:{pb + 1}]")
        A(f"  s_add_u32 s{S_GL}, s{S_GL}, 1")

    def fold(r, dst):
        acc = V2_ACC[r]
        for j in range(16):
            A(f"  v_max_f32 v{T2}, 0, v{acc + j}")
            if j == 0:
                A(f"  v_mul_f32 v{dst}, v{T2}, v{WV[r] + j}")
            else:
                A(f"  v_fmac_f32 v{dst}, v{T2}, v{WV[r] + j}")

    def body(k, wait):
        """group k from LDS slot k % D; loads group k + D - 1 into slot (k - 1) % D (consumed by the previous
        body); stores; next group"""
        slot = k % D2
        A(f"  s_waitcnt vmcnt({wait})")
        load((k + D2 - 1) % D2)
        kb = V2_KB
        for m in range(4):
            A(f"  ds_read_b128 v[{kb + 4 * m}:{kb + 4 * m + 3}], v{V2_RD} offset:{SLOT * slot + 1024 * m}")
        A(f"  ds_read_b32 v{kb + 16}, v{V2_RS} offset:{SLOT * slot + 4096}")
        A("  s_waitcnt lgkmcnt(0)")
        for r in range(NN):
            A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{V2_ACC[r]}:{V2_ACC[r] + 15}], v[{QA[r]}:{QA[r] + 7}], "
              f"v[{kb}:{kb + 7}], 0")
        for r in range(NN):
            A(f"  v_mfma_f32_32x32x64_f8f6f4 v[{V2_ACC[r]}:{V2_ACC[r] + 15}], v[{QA[r] + 8}:{QA[r] + 15}], "
              f"v[{kb + 8}:{kb + 15}], v[{V2_ACC[r]}:{V2_ACC[r] + 15}]")
        nops(NOP)
        for r in range(NN):
            fold(r, V2_F + r)
        A(f"  s_lshl_b32 s{S_T}, s{S_G}, 7")
        A(f"  s_add_u32 s{S_OB}, s{S_OUT}, s{S_T}")
        A(f"  s_addc_u32 s{S_OB + 1}, s{S_OUT + 1}, 0")
        for p in range(NN // 2):
            A(f"  v_mov_b32 v{T0}, v{V2_F + 2 * p}")
            A(f"  v_mov_b32 v{T1}, v{V2_F + 2 * p + 1}")
            A("  s_nop 1")
            A(f"  v_permlane32_swap_b32 v{T0}, v{T1}")
            A("  s_nop 4")
            A(f"  v_add_f32 v{T0}, v{T0}, v{T1}")
            A(f"  v_mul_f32 v{T0}, v{T0}, v{kb + 16}")
            A(f"  global_store_dword v{V_ST[p]}, v{T0}, s[{S_OB}:{S_OB + 1}]")
        A(f"  s_add_u32 s{S_G}, s{S_G}, s{S_GS}")
        A(f"  s_sub_u32 s{S_K}, s{S_K}, 1")
        A(f"  s_cmp_eq_u32 s{S_K}, 0")
        A("  s_cbranch_scc1 .Lend")

    # vmcnt at body k (5 ops per group load, NN / 2 stores per body): issue order L0 .. L(D-2), then per body
    # [L(k + D - 1), S(k)]; after L(k): min(5 (D - 2) + (5 + NN/2) k ... ) -> see wait()
    st = NN // 2

    def wait(k):
        return min(5 * (D2 - 2 - k) + (5 + st) * k, (5 + st) * (D2 - 2) + st) if k < D2 - 1 else (5 + st) * (D2 - 2) + st

    for k in range(D2 - 1):
        load(k)
    for k in range(D2 - 1):                   # peeled: the waits grow until the ring is full
        body(k, wait(k))
    A(".Lloop:")
    for i in range(D2):
        body(D2 - 1 + i, wait(D2 - 1))
    A("  s_branch .Lloop")
    A(".Lend:")
    A("  s_endpgm")
    return kernel_source(name, c, KA, lds=4 * WLDS, vgprs=NV2, agprs=0, sgprs=64, block=256)


_k = {}


def kernel(rs=NN, off=0, nr=NN):
    key = (VERSION, rs, off, nr)
    if key not in _k:
        assert VERSION != 2 or (rs, off, nr) == (NN, 0, NN), "v2: 4 rows a request only"
        src = source_v2() if VERSION == 2 else source(rs=rs, off=off, nr=nr)
        _k[key] = Kernel(src.split(".globl ")[1].split()[0], src, KA3 if HIST else KA)
    return _k[key]


def parts(nn: int):
    """the launches for nn rows a request: (off, nr) groups of 4 rows, then 2 (nn even; 4: the one standard launch)"""
    assert nn % 2 == 0 and nn > 0, nn
    return [(o, min(4, nn - o)) for o in range(0, nn, 4)]


def reset():
    """forget the built kernel (after changing DLOG_* knobs in-process)"""
    _k.clear()


def slog_for(n_req: int, max_model_len: int) -> int:
    """S = 2^slog CTAs per request: about 256 CTAs (1024 waves) in all, from the request count only (static under a
    FULL graph). v2 also needs >= ceil(max groups / (4 x 64)) (a wave's page ids in one VGPR)."""
    want = max(0, (max(1, 256 // max(n_req, 1)) - 1).bit_length())
    if VERSION != 2:          # v1 / v3: page ids by SMEM, any group count per wave
        return want
    g = (max_model_len + 31) // 32
    lo = max(0, (-(-g // 256) - 1).bit_length())
    return max(lo, want)


def check_rows(seq_lens, block_table, nn: int = NN) -> bool:
    """The kernel's assumption (eager checks only, it syncs): rows nn b .. nn b + nn - 1 are one request whose
    pages are the last row's, the last row the longest. Lengths are consecutive without DCP; under DCP (a rank's
    local lengths) they grow by 0 or 1 from row to row, which the kernel handles the same way (every row is
    masked at its own length)."""
    import torch

    r = seq_lens.shape[0]
    if r % nn:
        return False
    sl = seq_lens.view(-1, nn).long()
    d = sl[:, 1:] - sl[:, :-1]
    if not bool(((d == 0) | (d == 1)).all()):
        return False
    npg = (sl[:, -1] + BS - 1) // BS
    bt = block_table.view(-1, nn, block_table.shape[1])
    col = torch.arange(bt.shape[2], device=bt.device)[None, None]
    need = col < ((sl + BS - 1) // BS)[:, :, None]
    return bool(((bt == bt[:, -1:]) | ~need).all()) and int(npg.max()) <= bt.shape[2]


def paged_mqa_logits(q_fp8, kv_cache, weights, context_lens, block_tables, schedule_metadata=None,
                     max_model_len=None, out=None, slog=None, hist=None, nn=NN, **_):
    """vLLM's `rocm_fp8_paged_mqa_logits` (decode call: q [R, 1, 32, 128] fp8, kv_cache [pages, 64, 132] uint8,
    weights [R, 32] fp32, context_lens [R], block_tables [R, W]) -> [R, max_model_len] fp32; nn rows a request
    (1 + MTP, even: one launch per parts(nn) group)."""
    import torch

    R, nxt, H, D = q_fp8.shape
    assert nxt == 1 and H == 32 and D == 128 and R % nn == 0, q_fp8.shape
    assert kv_cache.shape[1] == BS and kv_cache.dtype == torch.uint8, (kv_cache.shape, kv_cache.dtype)
    mml = max_model_len or block_tables.shape[1] * BS
    if out is None:
        out = torch.empty((R, mml), dtype=torch.float32, device=q_fp8.device)
    assert out.stride(1) == 1 and R * out.stride(0) * 4 < 2**31
    page_bytes = kv_cache.stride(0) * kv_cache.element_size()
    B = R // nn
    sl = slog_for(B, mml) if slog is None else slog
    extra = {}
    if HIST:
        assert hist is not None and hist.numel() >= R * NHC * 2048, "v3 needs the zeroed [R, NHC, 2048] histograms"
        extra = {"hist": hist}
    if block_tables.dtype != torch.int32 or block_tables.stride(1) != 1:
        block_tables = block_tables.int().contiguous()
    q, w, lens = q_fp8.contiguous(), weights.contiguous().float(), context_lens.int().reshape(-1).contiguous()
    for off, nr in parts(nn):
        kernel(nn, off, nr)(B << sl, 256, q=q, w=w, kv=kv_cache, bt=block_tables, lens=lens, out=out,
                            ostride=out.stride(0), bt_stride=block_tables.stride(0), page_bytes=page_bytes, slog=sl,
                            **extra)
    return out
