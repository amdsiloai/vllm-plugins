"""Own decode sparse MLA, gfx950 asm v1: one launch instead of aiter's asm `mla_a8w8_qh16_qseqlen1` +
its reduce. Same inputs as vLLM's `mla_decode_fwd` call: q fp8 [rows, 16, 576] (per-tensor q_scale), the fp8 latent cache
[slots, 576] (per-tensor kv_scale; dims 0..511 = V, 512..575 rope), row r's slots kv_indices[kv_indptr[r] ..
kv_indptr[r + 1]]. Out bf16 [rows, 16, 512]. QK in fp8 straight from the raw records.

Grid 8 S ceil(rows / 8) CTAs of 4 waves, S = 2^slog key splits per row: CTA b, XCD x = b % 8, j = b / 8, row
t = x + 8 (j >> slog), split s = j % S, so a row's splits share one XCD (their combine stays in its L2). Row t's keys
in 16-key tiles; split s takes tiles [s TT / S, (s + 1) TT / S) in rounds of 4 (wave w: tile lo + 4 r + w).
Per round (3 barriers):
- wave w: its tile's records (fetched 2 rounds ahead into a 3-slot VGPR ring: lane l = key l % 16, 16 B runs at
  16 g and 64 + 16 g of every 128-dim block, g = l / 16: exactly the A operand of `v_mfma_f32_16x16x128_f8f6f4`);
  S = K q^T (5 MFMAs; heads = MFMA columns; the rope block's upper half zero); the tile's raw V rows -> LDS; scores x
  scale (log2 units), keys past the row masked; per-head tile max -> LDS;  B1
- every wave: the round max of the 4 tiles, m' = max(m, it), O and l rescaled by exp2(m - m') when m moved,
  P = exp2(x - m') (bf16) of its tile -> LDS;  B2
- PV: wave w owns dims 128 w .. 128 w + 127 of O^T (8 blocks x 4 AGPRs): `v_mfma_f32_16x16x32_bf16`, A = V^T from
  `ds_read_b64_tr_b8` of the raw fp8 rows (K slot 8 g + 4 u + j = key 4 g + j of tile 2 i + u) converted to bf16
  (exact), B = P of two tiles (that lane's own S layout);  B3
End: l summed over lane groups and waves; (m, l, O fp32) -> the row's partial slot s (plain stores, same XCD); a row
barrier: wave 0 adds 32 / S to cnt[t] (L2-local atomic) and polls it (sc0: past vL1) until it reaches the next
multiple of 32 (monotonic, wrap-safe signed compare: graph replays need no reset, S may change between calls). Then CTA s merges its 32 / S of the 32 output
units (unit u = 16 dims of one wave's range, all heads): M = max m_s, f_s = exp2(m_s - M), L = sum f_s l_s; wave k sums
f_s O_s over the splits s = k mod 4 (8 dwordx4 per wave whatever S), the 4 waves add through LDS in wave order
(deterministic), O / L -> bf16. The row barrier needs a row's S CTAs co-resident: at most 128 CTAs are active (rows S
<= 128, one CTA per CU fits), so the GPU always holds them all.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("q", "ptr"), ("kv", "ptr"), ("ip", "ptr"), ("idx", "ptr"), ("out", "ptr"), ("part", "ptr"),
           ("cnt", "ptr"), ("rows", "u32"), ("slog", "u32"), ("q_rs", "u32"), ("kv_rs", "u32"), ("o_rs", "u32"),
           ("scale", "u32"), ("vscale", "u32"), ("qsp", "ptr"), ("ksp", "ptr"), ("idx_n", "u32"))
# scale: f32 bits of sm_scale log2(e); qsp / ksp: the per-tensor q / kv scales (f32 on the GPU: no host sync);
# vscale unused (the kv scale comes from ksp)
assert KA.off["rows"] == 56 and KA.off["q_rs"] == 64 and KA.off["qsp"] == 88

H, D, ROW = 16, 512, 576
PITCH = 528                           # LDS row pitch of the raw V rows (16 x odd; = 16 mod 64 for the b8 TR reads)
VT = 16 * PITCH                       # one tile
PBUF = 4 * VT                         # P: [tile][lane] 8 B
MAXB = PBUF + 4 * 512                 # tile maxima [wave][head] f32
LBUF = MAXB + 256                     # l [wave][head]
MBUF = 0                              # merge: [wave][unit 8][lane 64][16 B] (32 KB over the V tiles: rounds done)
LDS = LBUF + 256
MAXR = 16                             # rounds per split (S >= 2)
PSTRIDE = 32768 + 128                 # partial: O fp32 [unit 32 = wave 4 x block 8][lane 64][16 B], m [16], l [16]
POFF = 32768
NR = int(os.environ.get("DMLA_NR", "2"))   # record ring depth (tiles per wave in flight); 2 fits 2 CTAs per CU
MAX_ACTIVE = 256 if NR == 2 else 128  # rows S: half the CTAs the GPU holds at once (the row barrier needs them all
                                      # resident: 1 CTA per CU at NR 3 (280 registers per lane), 2 at NR 2 (240))

# SGPRs: s[0:1] kernargs, s2 workgroup
S_Q, S_KV, S_IP, S_IDX, S_OUT, S_PART, S_CNT = 4, 6, 8, 10, 12, 14, 16
S_ROWS, S_SLOG, S_QRS, S_KVRS, S_ORS, S_SCALE, S_VS = 18, 19, 20, 21, 22, 23, 24
S_W, S_T, S_S, S_NSPL = 25, 26, 27, 28
S_IP0, S_IP1 = 30, 31                 # indptr[t], indptr[t + 1]
S_N, S_TT, S_LO, S_HI, S_R = 32, 33, 34, 35, 36
S_TMP = 40                            # 40..47
S_BASE = 48                           # 48:49
S_EXEC = 50                           # 50:51
S_OLD = 52                            # 52..55: barrier target, poll value, temps
S_CNTR = 56                           # 56..71: key count of wave tile r
S_RIP = 74                            # 74:75 the real indptr[t], indptr[t + 1] (the slot loads go out on a guess)
S_CAP = 76                            # entries in kv_indices (the guess's loads are clamped to it)
SPEC = os.environ.get("DMLA_SPEC", "0") == "1"   # no gain measured
# VGPRs
V_TID, V_L, V_R, V_G = 0, 1, 2, 3
V_T = 4                               # 4..11 temps
V_SLOT = 12                           # 12..27 slot id of wave tile r (lane = key)
V_KA = 28                             # 28:29 record address
V_G16, V_G4 = 30, 31
RING = 32                             # NR x 40: tile slot k at 32 + 40 k (36..39 zero: the rope block's upper half)
_E = 40 * (NR - 3)                    # register shift for the ring depth
V_S = 152 + _E                             # 4 scores (MFMA D)
V_X = 156 + _E                             # 4 scaled scores / P
V_PK = 160 + _E                            # 2 P bf16
V_PB = 164 + _E                            # 8: B operands of the 2 PV steps
V_TR = 172 + _E                            # 16: one step's 8 TR reads
V_CV = 188 + _E                            # 8: two converted A operands
V_M, V_LS, V_AL, V_ONE, V_NEG = (x + _E for x in (196, 197, 198, 199, 200))
V_WA, V_TRA, V_PBA, V_MXA = (x + _E for x in (201, 202, 203, 204))
VGPRS = 208 + _E
A_O, A_Q = 0, 32                      # O^T a[0:31]; q a[32:71] (block b at 32 + 8 b; a[68:71] zero)
AGPRS = 72
# merge (the ring is free then): m / l of up to 32 splits, 8 partial loads, the wave's sums
M_ACC, M_M, M_L, M_BUF = 12, 44, 76, 108      # below V_M / V_LS at either ring depth
assert M_BUF + 32 <= V_M   # the merge uses only V_T, V_M, V_LS besides these

KNOCK = frozenset(x for x in os.environ.get("DMLA_KNOCK", "").split(",") if x)   # timing only: pv, qk, merge, nobar
# cache bits of the row barrier and the partials: device scope (coherent whatever XCD a split runs on)
PST = os.environ.get("DMLA_PST", "sc0 sc1")      # partial stores
PLD = os.environ.get("DMLA_PLD", "sc0 sc1")      # partial loads and the poll
ATM = os.environ.get("DMLA_ATM", "sc0 sc1")      # the barrier atomic (sc0: return the old value)


def source(name="dmla"):
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    # ---------------- prologue
    if "empty" in KNOCK:
        A("  s_endpgm")
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx4 s[20:23], s[0:1], 0x40")
    A("  s_load_dword s24, s[0:1], 0x50")
    A(f"  s_load_dwordx4 s[{S_TMP}:{S_TMP + 3}], s[0:1], 0x58")
    A(f"  s_load_dword s{S_CAP}, s[0:1], {KA.off['idx_n']:#x}")
    A(f"  v_readfirstlane_b32 s{S_W}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_W}, s{S_W}, 6")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_G16}, 4, v{V_G}")
    A(f"  v_lshlrev_b32 v{V_G4}, 2, v{V_G}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_load_dword s{S_VS}, s[{S_TMP + 2}:{S_TMP + 3}], 0")         # kv scale
    A(f"  s_load_dword s{S_OLD}, s[{S_TMP}:{S_TMP + 1}], 0")            # q scale
    A(f"  s_and_b32 s{S_T}, s2, 7")
    A(f"  s_lshr_b32 s{S_S}, s2, 3")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_S}, s{S_SLOG}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 3")
    A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_TMP}")
    A(f"  s_lshl_b32 s{S_NSPL}, 1, s{S_SLOG}")
    A(f"  s_sub_u32 s{S_TMP}, s{S_NSPL}, 1")
    A(f"  s_and_b32 s{S_S}, s{S_S}, s{S_TMP}")
    A(f"  s_cmp_ge_u32 s{S_T}, s{S_ROWS}")
    A("  s_cbranch_scc1 .Lexit")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 2")
    A(f"  s_load_dwordx2 s[{S_RIP}:{S_RIP + 1}], s[{S_IP}:{S_IP + 1}], s{S_TMP}")
    # q (row t, head l % 16) -> AGPRs in the MFMA B layout
    A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_QRS}")
    A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_T}, s{S_QRS}")
    A(f"  s_add_u32 s{S_BASE}, s{S_Q}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_Q + 1}, s{S_TMP + 1}")
    A(f"  v_mul_u32_u24 v{V_T}, {ROW}, v{V_R}")
    A(f"  v_add_u32 v{V_T}, v{V_G16}, v{V_T}")
    A(f"  v_mov_b32 v{V_T + 1}, 0")
    A(f"  v_lshl_add_u64 v[{V_T + 2}:{V_T + 3}], v[{V_T}:{V_T + 1}], 0, s[{S_BASE}:{S_BASE + 1}]")
    for b in range(4):
        for hh in range(2):
            a0 = A_Q + 8 * b + 4 * hh
            A(f"  global_load_dwordx4 a[{a0}:{a0 + 3}], v[{V_T + 2}:{V_T + 3}], off offset:{128 * b + 64 * hh}")
    A(f"  global_load_dwordx4 a[{A_Q + 32}:{A_Q + 35}], v[{V_T + 2}:{V_T + 3}], off offset:512")
    for i in range(A_Q + 36, A_Q + 40):
        A(f"  v_accvgpr_write_b32 a{i}, 0")
    for i in range(A_O, A_O + 32):
        A(f"  v_accvgpr_write_b32 a{i}, 0")
    for k in range(NR):
        for i in range(36, 40):
            A(f"  v_mov_b32 v{RING + 40 * k + i}, 0")

    def slots():
        # (S_IP0, S_N set) tiles TT, this split's tiles [LO, HI), rounds R
        A(f"  s_add_u32 s{S_TT}, s{S_N}, 15")
        A(f"  s_lshr_b32 s{S_TT}, s{S_TT}, 4")
        A(f"  s_mul_i32 s{S_LO}, s{S_S}, s{S_TT}")
        A(f"  s_lshr_b32 s{S_LO}, s{S_LO}, s{S_SLOG}")
        A(f"  s_add_u32 s{S_HI}, s{S_S}, 1")
        A(f"  s_mul_i32 s{S_HI}, s{S_HI}, s{S_TT}")
        A(f"  s_lshr_b32 s{S_HI}, s{S_HI}, s{S_SLOG}")
        A(f"  s_sub_u32 s{S_R}, s{S_HI}, s{S_LO}")
        A(f"  s_add_u32 s{S_R}, s{S_R}, 3")
        A(f"  s_lshr_b32 s{S_R}, s{S_R}, 2")
        # slot ids of the wave's tiles (lane = key; keys past the tile's count read its last key; a missing tile reads
        # the row's first key with count 0, so every load is valid and every V row finite)
        for r in range(MAXR):
            A(f"  s_add_u32 s{S_TMP}, s{S_LO}, s{S_W}")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {4 * r}")             # tile
            A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_TMP}, 4")               # its first key
            A(f"  s_sub_u32 s{S_TMP + 2}, s{S_N}, s{S_TMP + 1}")
            A(f"  s_min_u32 s{S_TMP + 2}, s{S_TMP + 2}, 16")
            A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_HI}")
            A(f"  s_cselect_b32 s{S_CNTR + r}, s{S_TMP + 2}, 0")
            A(f"  s_cselect_b32 s{S_TMP + 1}, s{S_TMP + 1}, 0")
            A(f"  s_max_u32 s{S_TMP + 2}, s{S_CNTR + r}, 1")
            A(f"  s_sub_u32 s{S_TMP + 2}, s{S_TMP + 2}, 1")
            A(f"  s_add_u32 s{S_TMP + 1}, s{S_TMP + 1}, s{S_IP0}")
            A(f"  v_min_u32 v{V_T}, s{S_TMP + 2}, v{V_R}")
            A(f"  v_add_u32 v{V_T}, s{S_TMP + 1}, v{V_T}")
            A(f"  v_min_u32 v{V_T}, s{S_CAP}, v{V_T}")
            A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_T}")
            A(f"  global_load_dword v{V_SLOT + r}, v{V_T}, s[{S_IDX}:{S_IDX + 1}]")
    if SPEC:   # guess: indptr[t] = 2048 t, 2048 keys (a full decode row); the loads go out before indptr lands
        A(f"  s_lshl_b32 s{S_IP0}, s{S_T}, 11")
        A(f"  s_mov_b32 s{S_N}, 2048")
        slots()
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_mov_b32 v{V_T}, s{S_SCALE}")
    A(f"  v_mul_f32 v{V_T}, s{S_OLD}, v{V_T}")
    A(f"  v_mul_f32 v{V_T}, s{S_VS}, v{V_T}")
    A("  s_nop 1")
    A(f"  v_readfirstlane_b32 s{S_SCALE}, v{V_T}")                    # sm_scale log2(e) q_scale kv_scale
    if SPEC:   # wrong guess: drain the guessed loads, the real ones
        A(f"  s_sub_u32 s{S_TMP}, s{S_RIP + 1}, s{S_RIP}")
        A(f"  s_cmp_eq_u32 s{S_TMP}, s{S_N}")
        A("  s_cselect_b32 s{0}, 0, 1".format(S_TMP + 1))
        A(f"  s_cmp_eq_u32 s{S_RIP}, s{S_IP0}")
        A("  s_cselect_b32 s{0}, s{0}, 1".format(S_TMP + 1))
        A(f"  s_cmp_eq_u32 s{S_TMP + 1}, 0")
        A("  s_cbranch_scc1 .Lspec_ok")
        A("  s_waitcnt vmcnt(0)")
    A(f"  s_mov_b32 s{S_IP0}, s{S_RIP}")
    A(f"  s_sub_u32 s{S_N}, s{S_RIP + 1}, s{S_RIP}")
    slots()
    A(".Lspec_ok:")
    # LDS addresses: V writes (wave w's tile, row l % 16, 16 g), TR reads, P, maxima
    A(f"  s_mul_i32 s{S_TMP}, s{S_W}, {VT}")
    A(f"  v_mul_u32_u24 v{V_WA}, {PITCH}, v{V_R}")
    A(f"  v_add_u32 v{V_WA}, s{S_TMP}, v{V_WA}")
    A(f"  v_add_u32 v{V_WA}, v{V_G16}, v{V_WA}")
    # TR (lane p = l % 16 of group g): tile u = p / 8, row 4 g + (p / 2) % 4, byte 128 w + 8 (p % 2)
    A(f"  v_lshrrev_b32 v{V_T}, 3, v{V_R}")
    A(f"  v_mul_u32_u24 v{V_TRA}, {VT}, v{V_T}")
    A(f"  v_bfe_u32 v{V_T}, v{V_R}, 1, 2")
    A(f"  v_add_u32 v{V_T}, v{V_G4}, v{V_T}")
    A(f"  v_mul_u32_u24 v{V_T}, {PITCH}, v{V_T}")
    A(f"  v_add_u32 v{V_TRA}, v{V_T}, v{V_TRA}")
    A(f"  v_and_b32 v{V_T}, 1, v{V_R}")
    A(f"  v_lshl_add_u32 v{V_TRA}, v{V_T}, 3, v{V_TRA}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 7")
    A(f"  v_add_u32 v{V_TRA}, s{S_TMP}, v{V_TRA}")
    A(f"  v_lshlrev_b32 v{V_PBA}, 3, v{V_L}")
    A(f"  v_add_u32 v{V_PBA}, {PBUF}, v{V_PBA}")
    A(f"  v_lshlrev_b32 v{V_MXA}, 2, v{V_R}")
    A(f"  v_add_u32 v{V_MXA}, {MAXB}, v{V_MXA}")
    A(f"  v_mov_b32 v{V_M}, 0xf149f2ca")                          # -1e30
    A(f"  v_mov_b32 v{V_LS}, 0")
    A(f"  v_mov_b32 v{V_ONE}, 1.0")
    A(f"  v_mov_b32 v{V_NEG}, 0xff800000")
    A("  s_waitcnt vmcnt(0)")

    def kload(r):
        base = RING + 40 * (r % NR)
        A(f"  v_mov_b32 v{V_T}, s{S_KVRS}")
        A(f"  v_mad_u64_u32 v[{V_KA}:{V_KA + 1}], s[{S_TMP}:{S_TMP + 1}], v{V_SLOT + r}, v{V_T}, s[{S_KV}:{S_KV + 1}]")
        A(f"  v_add_co_u32 v{V_KA}, vcc, v{V_KA}, v{V_G16}")
        A(f"  v_addc_co_u32 v{V_KA + 1}, vcc, 0, v{V_KA + 1}, vcc")
        for b in range(4):
            for hh in range(2):
                d = base + 8 * b + 4 * hh
                A(f"  global_load_dwordx4 v[{d}:{d + 3}], v[{V_KA}:{V_KA + 1}], off offset:{128 * b + 64 * hh}")
        A(f"  global_load_dwordx4 v[{base + 32}:{base + 35}], v[{V_KA}:{V_KA + 1}], off offset:512")

    if "pro" in KNOCK:
        A("  s_endpgm")
    for r in range(NR):
        A(f"  s_cmp_le_u32 s{S_R}, {r}")
        A(f"  s_cbranch_scc1 .Lpre_done")
        kload(r)
    A(".Lpre_done:")
    if "pre" in KNOCK:
        A("  s_waitcnt vmcnt(0)")
        A("  s_endpgm")

    for r in range(MAXR):
        base = RING + 40 * (r % NR)
        A(f"  s_cmp_le_u32 s{S_R}, {r}")
        A("  s_cbranch_scc1 .Lrounds_done")
        # wait for this tile: later tiles in flight = min(NR - 1, R - 1 - r), 9 loads each
        A(f"  s_sub_u32 s{S_TMP}, s{S_R}, {r + 1}")
        for k in range(NR - 1, 0, -1):
            A(f"  s_cmp_ge_u32 s{S_TMP}, {k}")
            A(f"  s_cbranch_scc1 .Lw{k}_{r}")
        A("  s_waitcnt vmcnt(0)")
        A(f"  s_branch .Lwd_{r}")
        for k in range(1, NR):
            A(f".Lw{k}_{r}:")
            A(f"  s_waitcnt vmcnt({9 * k})")
            A(f"  s_branch .Lwd_{r}")
        A(f".Lwd_{r}:")
        # S = K q^T
        if "qk" in KNOCK:
            for i in range(4):
                A(f"  v_mov_b32 v{V_S + i}, 0")
        else:
            for b in range(5):
                cin = "0" if b == 0 else f"v[{V_S}:{V_S + 3}]"
                A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{V_S}:{V_S + 3}], v[{base + 8 * b}:{base + 8 * b + 7}], "
                  f"a[{A_Q + 8 * b}:{A_Q + 8 * b + 7}], {cin}")
        # the raw V rows -> LDS (wave w's tile)
        for b in range(4):
            for hh in range(2):
                d = base + 8 * b + 4 * hh
                A(f"  ds_write_b128 v{V_WA}, v[{d}:{d + 3}] offset:{128 * b + 64 * hh}")
        # tile r + NR into this ring slot (A / B registers are free once the MFMA issued; the ds_writes read them:
        # wait for those first)
        A(f"  s_cmp_le_u32 s{S_R}, {r + NR}")
        A(f"  s_cbranch_scc1 .Lnl_{r}")
        if r + NR < MAXR:
            A("  s_waitcnt lgkmcnt(0)")
            kload(r + NR)
        A(f".Lnl_{r}:")
        nops(20)
        # scores (log2 units), keys >= count masked, tile max per head
        for i in range(4):
            A(f"  v_mul_f32 v{V_X + i}, s{S_SCALE}, v{V_S + i}")
        for i in range(4):
            A(f"  v_add_u32 v{V_T}, {i}, v{V_G4}")
            A(f"  v_cmp_gt_u32 vcc, s{S_CNTR + r}, v{V_T}")
            A(f"  v_cndmask_b32 v{V_X + i}, v{V_NEG}, v{V_X + i}, vcc")
        A(f"  v_max3_f32 v{V_T}, v{V_X}, v{V_X + 1}, v{V_X + 2}")
        A(f"  v_max_f32 v{V_T}, v{V_T}, v{V_X + 3}")
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            A(f"  v_mov_b32 v{V_T + 1}, v{V_T}")
            nops(2)
            A(f"  {sw} v{V_T}, v{V_T + 1}")
            nops(4)
            A(f"  v_max_f32 v{V_T}, v{V_T}, v{V_T + 1}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 6")
        A(f"  v_add_u32 v{V_T + 1}, s{S_TMP}, v{V_MXA}")
        A(f"  ds_write_b32 v{V_T + 1}, v{V_T}")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        # round max, rescale, P
        for k in range(4):
            A(f"  ds_read_b32 v{V_T + k}, v{V_MXA} offset:{64 * k}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_max3_f32 v{V_T}, v{V_T}, v{V_T + 1}, v{V_T + 2}")
        A(f"  v_max3_f32 v{V_T}, v{V_T}, v{V_T + 3}, v{V_M}")
        A(f"  v_sub_f32 v{V_T + 1}, v{V_M}, v{V_T}")
        A(f"  v_exp_f32 v{V_AL}, v{V_T + 1}")
        A(f"  v_mov_b32 v{V_M}, v{V_T}")
        for i in range(4):
            A(f"  v_sub_f32 v{V_X + i}, v{V_X + i}, v{V_M}")
            A(f"  v_exp_f32 v{V_X + i}, v{V_X + i}")
        A("  s_nop 0")
        A(f"  v_mul_f32 v{V_LS}, v{V_LS}, v{V_AL}")
        for i in range(4):
            A(f"  v_add_f32 v{V_LS}, v{V_LS}, v{V_X + i}")
        A(f"  v_cvt_pk_bf16_f32 v{V_PK}, v{V_X}, v{V_X + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_PK + 1}, v{V_X + 2}, v{V_X + 3}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 9")
        A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_PBA}")
        A(f"  ds_write_b64 v{V_T}, v[{V_PK}:{V_PK + 1}]")
        A(f"  v_cmp_neq_f32 vcc, 1.0, v{V_AL}")
        A(f"  s_cbranch_vccz .Lnors_{r}")
        for i in range(A_O, A_O + 32):
            A(f"  v_accvgpr_read_b32 v{V_T + 1}, a{i}")
            nops(1)
            A(f"  v_mul_f32 v{V_T + 1}, v{V_T + 1}, v{V_AL}")
            A(f"  v_accvgpr_write_b32 a{i}, v{V_T + 1}")
        A(f".Lnors_{r}:")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        # PV: B = P of tiles (2 i, 2 i + 1); A = V^T of wave w's 8 dim blocks
        for k in range(4):
            A(f"  ds_read_b64 v[{V_PB + 2 * k}:{V_PB + 2 * k + 1}], v{V_PBA} offset:{512 * k}")
        if "pv" not in KNOCK:
            for i in range(2):
                for blk in range(8):
                    A(f"  ds_read_b64_tr_b8 v[{V_TR + 2 * blk}:{V_TR + 2 * blk + 1}], v{V_TRA} "
                      f"offset:{2 * VT * i + 16 * blk}")
                A("  s_waitcnt lgkmcnt(0)")

                def cvt(blk):
                    cv = V_CV + 4 * (blk % 2)
                    for d in range(2):
                        A(f"  v_cvt_scalef32_pk_bf16_fp8 v{cv + 2 * d}, v{V_TR + 2 * blk + d}, v{V_ONE}")
                        A(f"  v_cvt_scalef32_pk_bf16_fp8 v{cv + 2 * d + 1}, v{V_TR + 2 * blk + d}, v{V_ONE} op_sel:[1,0,0]")

                cvt(0)
                cvt(1)
                for blk in range(8):
                    cv = V_CV + 4 * (blk % 2)
                    A(f"  v_mfma_f32_16x16x32_bf16 a[{A_O + 4 * blk}:{A_O + 4 * blk + 3}], v[{cv}:{cv + 3}], "
                      f"v[{V_PB + 4 * i}:{V_PB + 4 * i + 3}], a[{A_O + 4 * blk}:{A_O + 4 * blk + 3}]")
                    if blk + 2 < 8:
                        cvt(blk + 2)
                    else:
                        nops(2)
        else:
            A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
    A(".Lrounds_done:")
    nops(12)
    # l over lane groups and waves
    for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
        A(f"  v_mov_b32 v{V_T + 1}, v{V_LS}")
        nops(2)
        A(f"  {sw} v{V_LS}, v{V_T + 1}")
        nops(4)
        A(f"  v_add_f32 v{V_LS}, v{V_LS}, v{V_T + 1}")
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_R}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 6")
    A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T}")
    A(f"  ds_write_b32 v{V_T}, v{V_LS} offset:{LBUF}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_R}")
    for k in range(4):
        A(f"  ds_read_b32 v{V_T + 1 + k}, v{V_T} offset:{LBUF + 64 * k}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_add_f32 v{V_LS}, v{V_T + 1}, v{V_T + 2}")
    A(f"  v_add_f32 v{V_LS}, v{V_LS}, v{V_T + 3}")
    A(f"  v_add_f32 v{V_LS}, v{V_LS}, v{V_T + 4}")
    # partial (t, s): O fp32 (unit 8 w + blk at 1 KB each), m, l
    A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_NSPL}")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_S}")
    A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, {PSTRIDE}")
    A(f"  s_add_u32 s{S_BASE}, s{S_PART}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_PART + 1}, 0")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 13")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T}")
    A(f"  v_add_u32 v{V_T + 1}, 4096, v{V_T}")
    for blk in range(8):
        d = RING + 4 * blk
        for i in range(4):
            A(f"  v_accvgpr_read_b32 v{d + i}, a{A_O + 4 * blk + i}")
    nops(2)
    for blk in range(8):
        d = RING + 4 * blk
        A(f"  global_store_dwordx4 v{V_T + blk // 4}, v[{d}:{d + 3}], s[{S_BASE}:{S_BASE + 1}] offset:{1024 * (blk % 4)} {PST}")
    A(f"  v_lshlrev_b32 v{V_T + 2}, 2, v{V_R}")
    A(f"  v_add_u32 v{V_T + 2}, {POFF}, v{V_T + 2}")
    A(f"  global_store_dword v{V_T + 2}, v{V_M}, s[{S_BASE}:{S_BASE + 1}] {PST}")
    A(f"  global_store_dword v{V_T + 2}, v{V_LS}, s[{S_BASE}:{S_BASE + 1}] offset:64 {PST}")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    # row barrier (wave 0 lane 0): cnt[t] += 1, then poll until it reaches the next multiple of S
    A(f"  s_cmp_eq_u32 s{S_W}, 0")
    A("  s_cbranch_scc0 .Lrb_wait")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 2")
    A(f"  v_mov_b32 v{V_T + 1}, s{S_TMP}")
    A(f"  s_lshr_b32 s{S_TMP}, 32, s{S_SLOG}")
    A(f"  v_mov_b32 v{V_T}, s{S_TMP}")                                 # 32 / S: every call adds 32 per row
    A(f"  s_mov_b64 s[{S_EXEC}:{S_EXEC + 1}], exec")
    A("  s_mov_b64 exec, 1")
    A(f"  global_atomic_add v{V_T + 2}, v{V_T + 1}, v{V_T}, s[{S_CNT}:{S_CNT + 1}] {ATM}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_OLD}, v{V_T + 2}")
    A(f"  s_andn2_b32 s{S_OLD}, s{S_OLD}, 31")
    A(f"  s_add_u32 s{S_OLD}, s{S_OLD}, 32")                            # target (S changes between calls are fine)
    if "nobar" in KNOCK:
        A("  s_branch .Lrb_done")
    A(".Lrb_poll:")
    A(f"  global_load_dword v{V_T + 2}, v{V_T + 1}, s[{S_CNT}:{S_CNT + 1}] {PLD}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_readfirstlane_b32 s{S_OLD + 1}, v{V_T + 2}")
    A(f"  s_sub_u32 s{S_OLD + 1}, s{S_OLD + 1}, s{S_OLD}")
    A(f"  s_cmp_lt_i32 s{S_OLD + 1}, 0")
    A("  s_cbranch_scc0 .Lrb_done")
    A("  s_sleep 1")
    A("  s_branch .Lrb_poll")
    A(".Lrb_done:")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(".Lrb_wait:")
    A("  s_barrier")
    if "merge" in KNOCK:
        A("  s_branch .Lexit")
    # m, l of every split (lane: head l % 16) -> M, f_s, L
    A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_NSPL}")
    A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, {PSTRIDE}")
    A(f"  s_add_u32 s{S_BASE}, s{S_PART}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_PART + 1}, 0")              # partial 0 of row t
    A(f"  v_lshlrev_b32 v{V_T + 2}, 2, v{V_R}")
    A(f"  v_add_u32 v{V_T + 2}, {POFF}, v{V_T + 2}")
    A(f"  s_mov_b64 s[{S_TMP}:{S_TMP + 1}], s[{S_BASE}:{S_BASE + 1}]")
    for k in range(32):
        A(f"  s_cmp_le_u32 s{S_NSPL}, {k}")
        A("  s_cbranch_scc1 .Lml_done")
        A(f"  global_load_dword v{M_M + k}, v{V_T + 2}, s[{S_TMP}:{S_TMP + 1}] {PLD}")
        A(f"  global_load_dword v{M_L + k}, v{V_T + 2}, s[{S_TMP}:{S_TMP + 1}] offset:64 {PLD}")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {PSTRIDE}")
        A(f"  s_addc_u32 s{S_TMP + 1}, s{S_TMP + 1}, 0")
    A(".Lml_done:")
    # this CTA's units [s U, s U + U), U = 32 / S; wave k: splits k, k + 4, ... (S / 4 of them, U loads each)
    A(f"  s_lshr_b32 s{S_OLD + 2}, 32, s{S_SLOG}")                    # U
    A(f"  s_mul_i32 s{S_OLD + 3}, s{S_S}, s{S_OLD + 2}")             # first unit
    A(f"  s_lshl_b32 s{S_OLD + 3}, s{S_OLD + 3}, 10")                # its byte offset
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_OLD + 3}, v{V_T}")
    # the wave's partial loads: n-th load = split k + 4 (n / U), unit n % U (8 loads; S U = 32)
    A(f"  s_mul_i32 s{S_TMP + 2}, s{S_W}, {PSTRIDE}")
    A(f"  s_add_u32 s{S_TMP}, s{S_BASE}, s{S_TMP + 2}")
    A(f"  s_addc_u32 s{S_TMP + 1}, s{S_BASE + 1}, 0")
    A(f"  s_mov_b32 s{S_TMP + 3}, 0")                                # n % U
    for n in range(8):
        A(f"  s_lshl_b32 s{S_TMP + 4}, s{S_TMP + 3}, 10")
        A(f"  v_add_u32 v{V_T + 1}, s{S_TMP + 4}, v{V_T}")
        A(f"  global_load_dwordx4 v[{M_BUF + 4 * n}:{M_BUF + 4 * n + 3}], v{V_T + 1}, s[{S_TMP}:{S_TMP + 1}] {PLD}")
        A(f"  s_add_u32 s{S_TMP + 3}, s{S_TMP + 3}, 1")
        A(f"  s_cmp_eq_u32 s{S_TMP + 3}, s{S_OLD + 2}")
        A(f"  s_cbranch_scc0 .Lpl_{n}")
        A(f"  s_mov_b32 s{S_TMP + 3}, 0")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {4 * PSTRIDE}")
        A(f"  s_addc_u32 s{S_TMP + 1}, s{S_TMP + 1}, 0")
        A(f".Lpl_{n}:")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_mov_b32 v{V_M}, v{M_M}")
    for k in range(1, 32):
        A(f"  s_cmp_le_u32 s{S_NSPL}, {k}")
        A("  s_cbranch_scc1 .Lmx_done")
        A(f"  v_max_f32 v{V_M}, v{V_M}, v{M_M + k}")
    A(".Lmx_done:")
    A(f"  v_mov_b32 v{V_LS}, 0")
    for k in range(32):
        A(f"  s_cmp_le_u32 s{S_NSPL}, {k}")
        A("  s_cbranch_scc1 .Lf_done")
        A(f"  v_sub_f32 v{M_M + k}, v{M_M + k}, v{V_M}")
        A(f"  v_exp_f32 v{M_M + k}, v{M_M + k}")
        A("  s_nop 0")
        A(f"  v_fmac_f32 v{V_LS}, v{M_L + k}, v{M_M + k}")
    A(".Lf_done:")
    # acc[unit j] = sum over the wave's splits (in order) of f_s O_s[unit j]; f_s by a runtime index: v_movrels
    # isn't worth it, the 8 loads map to (split k + 4 (n / U), unit n % U) with U in {1, 2, 4, 8, 16}: unrolled per U
    for i in range(32):
        A(f"  v_mov_b32 v{M_ACC + i}, 0")
    for slog in (2, 3, 4, 5):
        U = 32 >> slog
        A(f"  s_cmp_eq_u32 s{S_SLOG}, {slog}")
        A(f"  s_cbranch_scc0 .Lu_{slog}")
        for w in range(4):
            A(f"  s_cmp_eq_u32 s{S_W}, {w}")
            A(f"  s_cbranch_scc0 .Luw_{slog}_{w}")
            for n in range(8):
                k, j = w + 4 * (n // U), n % U
                for i in range(4):
                    A(f"  v_fmac_f32 v{M_ACC + 4 * j + i}, v{M_M + k}, v{M_BUF + 4 * n + i}")
            A(f".Luw_{slog}_{w}:")
        A(f".Lu_{slog}:")
    # waves -> LDS [wave][unit][lane]; wave 0 adds them in wave order, scales, stores
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 13")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T}")
    for j in range(8):
        A(f"  s_cmp_le_u32 s{S_OLD + 2}, {j}")
        A("  s_cbranch_scc1 .Lmw_done")
        A(f"  ds_write_b128 v{V_T}, v[{M_ACC + 4 * j}:{M_ACC + 4 * j + 3}] offset:{MBUF + 1024 * j}")
    A(".Lmw_done:")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  s_cmp_eq_u32 s{S_W}, 0")
    A("  s_cbranch_scc0 .Lexit")
    A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_L}")
    for j in range(8):
        A(f"  s_cmp_le_u32 s{S_OLD + 2}, {j}")
        A("  s_cbranch_scc1 .Lmr_done")
        for w in range(4):
            A(f"  ds_read_b128 v[{M_BUF + 4 * w}:{M_BUF + 4 * w + 3}], v{V_T} offset:{MBUF + 8192 * w + 1024 * j}")
        A("  s_waitcnt lgkmcnt(0)")
        for i in range(4):
            d = M_ACC + 4 * j + i
            A(f"  v_add_f32 v{d}, v{M_BUF + i}, v{M_BUF + 4 + i}")
            A(f"  v_add_f32 v{d}, v{d}, v{M_BUF + 8 + i}")
            A(f"  v_add_f32 v{d}, v{d}, v{M_BUF + 12 + i}")
    A(".Lmr_done:")
    # out[t][h][16 u + 4 g + i] = acc vscale / L, u = s U + j (unit u: wave range u / 8, block u % 8)
    A(f"  v_max_f32 v{V_LS}, 0x00800000, v{V_LS}")
    A(f"  v_rcp_f32 v{V_LS}, v{V_LS}")
    A("  s_nop 0")
    A(f"  v_mul_f32 v{V_LS}, s{S_VS}, v{V_LS}")
    A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_ORS}")
    A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_T}, s{S_ORS}")
    A(f"  s_add_u32 s{S_BASE}, s{S_OUT}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_OUT + 1}, s{S_TMP + 1}")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_OLD + 3}, 5")                     # first unit x 32 B
    A(f"  s_add_u32 s{S_BASE}, s{S_BASE}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_BASE + 1}, 0")
    A(f"  v_lshlrev_b32 v{V_T}, 10, v{V_R}")                       # head x 1024 B
    A(f"  v_lshl_add_u32 v{V_T}, v{V_G}, 3, v{V_T}")                # + 8 g
    for j in range(8):
        A(f"  s_cmp_le_u32 s{S_OLD + 2}, {j}")
        A("  s_cbranch_scc1 .Lexit")
        d = M_ACC + 4 * j
        for i in range(4):
            A(f"  v_mul_f32 v{d + i}, v{d + i}, v{V_LS}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{d}, v{d + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 3}, v{d + 2}, v{d + 3}")
        A(f"  global_store_dwordx2 v{V_T}, v[{V_T + 2}:{V_T + 3}], s[{S_BASE}:{S_BASE + 1}] offset:{32 * j}")
    A(".Lexit:")
    A("  s_endpgm")
    return kernel_source(name, c, KA, lds=LDS, vgprs=VGPRS, agprs=AGPRS, sgprs=80, block=256)


_k = {}


def kernel():
    key = (KNOCK, PST, PLD, ATM, NR, SPEC)
    if key not in _k:
        _k[key] = Kernel("dmla", source(), KA)
    return _k[key]


class Work:
    """Partials for up to MAX_ACTIVE (row, split) pairs, and the per-row barrier counters (zeroed once)."""

    def __init__(self, rows, device):
        import torch

        self.rows = rows
        self.part = torch.empty(MAX_ACTIVE * PSTRIDE, dtype=torch.uint8, device=device)
        self.cnt = torch.zeros(rows, dtype=torch.int32, device=device)
        self.sc = torch.ones(2, dtype=torch.float32, device=device)
        self.scv = [1.0, 1.0]

    def scale(self, x, i):
        """a device pointer to the scale: x itself (an f32 tensor) or a float kept on the GPU (set outside capture)"""
        import torch

        if torch.is_tensor(x):
            assert x.dtype == torch.float32 and x.numel() == 1
            return x.data_ptr()
        x = 1.0 if x is None else float(x)
        if x != self.scv[i]:
            self.sc[i] = x
            self.scv[i] = x
        return self.sc[i:].data_ptr()


_work = {}


def slog_for(rows):
    """S = 2^slog splits: as many as fit rows S <= MAX_ACTIVE, at most 32 (one round per split)."""
    s = 5
    while rows << s > MAX_ACTIVE:
        s -= 1
    return s


def _bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", x))[0]


def fwd(q, kv, kv_indptr, kv_indices, sm_scale, q_scale, kv_scale, out, slog=None, work=None):
    """q_scale / kv_scale: f32 tensors of one element on q's device (read by the kernel) or floats."""
    import math

    import torch

    rows = q.shape[0]
    slog = slog_for(rows) if slog is None else slog
    assert 2 <= slog <= 5 and rows << slog <= MAX_ACTIVE and q.shape[1:] == (H, ROW) and out.shape[1:] == (H, D)
    assert q.stride(2) == 1 and q.stride(1) == ROW and out.stride(2) == 1 and out.stride(1) == D
    if work is None:
        work = _work.get(q.device)
        if work is None:
            work = _work[q.device] = Work(64, q.device)
    kv2 = kv.view(-1, kv.shape[-1])
    assert kv2.shape[1] == ROW and kv2.stride(1) == 1
    grid = 8 * (1 << slog) * ((rows + 7) // 8)
    kernel()(grid, 256, q=q.data_ptr(), kv=kv2.data_ptr(), ip=kv_indptr.data_ptr(), idx=kv_indices.data_ptr(),
             out=out.data_ptr(), part=work.part.data_ptr(), cnt=work.cnt.data_ptr(), rows=rows, slog=slog,
             q_rs=q.stride(0), kv_rs=kv2.stride(0), o_rs=out.stride(0) * 2,
             scale=_bits(sm_scale * math.log2(math.e)), vscale=0, qsp=work.scale(q_scale, 0), ksp=work.scale(kv_scale, 1),
             idx_n=kv_indices.numel() - 1)
    return out
