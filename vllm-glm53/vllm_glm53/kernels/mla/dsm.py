"""DCP decode sparse MLA over all 64 heads, gfx950 asm v2: in place of aiter's `triton_sparse_mla_fwd`
as glm_dcp.py calls it at decode (dot_precision bf16, return_lse). q fp8 [R, 64, 576] (per-tensor q_scale), the fp8
latent cache [slots, 576] (per-tensor kv_scale; dims 0..511 = V, 512..575 rope), row r's local slots
idx[ip[r] .. ip[r + 1]] (~256 a row at DCP8, at most MAXK used). Out: O bf16 [R, 64, 512] normalized, lse f32 [R, 64]
(natural log; -inf and O = 0 for a row without local keys).

One CTA of 4 waves per (row, head part): hs parts of 64 / hs heads (G = 4 / hs head groups; waves >= G skip QK) fill
the GPU at few rows without a merge. A row's parts and a request's 4 MTP rows run on one XCD (their keys coincide:
L2). The row's slots go to an LDS table first. Keys in rounds of 64 (4 tiles of 16), each round's records in LDS
(triple buffer, 36 KB a round: wave w gathers tile w straight into LDS with 9 `global_load_lds_dwordx4`, lane l = key
l % 16, 16 B runs at 16 g and 64 + 16 g of every 128-dim block, g = l / 16, so a `ds_read_b128` at 16 l of a 1 KB
block is the A operand of `v_mfma_f32_16x16x128_f8f6f4`).
- QK + softmax of a round, wave w = head group w (q in AGPRs): S = K q^T of the 4 tiles (5 MFMAs a tile, K read from
  LDS), scores x scale (log2 units), keys past the row masked, the online max with a lazy threshold (m only moves when
  the round max passes it by TH: P <= 2^TH, rescales rare), P bf16 and alpha -> LDS (double-buffered by round parity);
- PV of a round, wave w = dims 128 w .. + 127 of O^T for all the CTA's heads (G head groups x 8 blocks x 4 AGPRs):
  alpha rescale per head group when it moved, A = V^T from `ds_read_b64_tr_b8` of the same LDS records (converted to
  bf16, exact), shared by the head groups' MFMAs, B = P of a head group (two tiles).
Pipeline (one barrier a round): the prologue gathers rounds 0 and 1 and runs QK + softmax of round 0; round r then
(after the barrier) sends round r + 2's gather, reads round r's P / alpha, runs QK of round r + 1, and PV of round r
with round r + 1's softmax spread between its MFMAs (VALU beside the MFMA pipe).
End: l summed over lane groups, exchanged through LDS; O ks / l -> bf16 staged in LDS and stored as whole 1 KB head
rows; lse = (m + log2 l) ln 2.
"""

import os

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

KA = KArgs(("q", "ptr"), ("kv", "ptr"), ("ip", "ptr"), ("idx", "ptr"), ("out", "ptr"), ("lse", "ptr"),
           ("qsp", "ptr"), ("ksp", "ptr"), ("rows", "u32"), ("q_rs", "u32"), ("kv_rs", "u32"), ("o_rs", "u32"),
           ("scale", "u32"), ("idx_n", "u32"))
assert KA.off["rows"] == 64 and KA.off["scale"] == 80
# poll mode: q from this rank's dcomm v2 q landing (kernels/dcp/fqp.py pushed it), + its flags
KAP = KArgs(*KA.args, ("qland", "ptr"), ("qflg", "ptr"))
assert KAP.off["qland"] == 88
# key splits: + the fp32 partials [unit][split][16 heads][512], their LSE [unit][split][16], tickets
KAS = KArgs(*KA.args, ("pbuf", "ptr"), ("plse", "ptr"), ("cnt", "ptr"))
assert KAS.off["pbuf"] == 88
# + push: O / LSE to the owner ranks' dcomm v2 cb landings (cland[W], read on demand), own cb flags, own rank
KAPP = KArgs(*KAP.args, ("cflg", "ptr"), *[(f"cland{d}", "ptr") for d in range(8)], ("me", "u32"))
from ..dcp.dcomm import MAXR  # noqa: E402  (dcomm's landing rows)
POLLS = int(os.environ.get("GLM_POLLS", os.environ.get("DCOMM_POLLS", "0")))   # 0: wait for peers forever
# (NCCL-style); n: give up after n polls (err[row] set, the row wrong)
SENT = 0x80808080
LOG2E = "0x3fb8aa3b"
# scale: f32 bits of sm_scale log2(e); qsp / ksp: the per-tensor scales (f32 on the GPU)

H, D, ROW = 64, 512, 576
TILE = 9 * 1024                       # a tile's records: 9 blocks of [lane 64][16 B]
RB = 4 * TILE                         # a round
NBUF = 3
IDXT = NBUF * RB                      # the row's slots (<= MAXK)
MAXK = 2048                           # keys a row (a rank's share of the top-2048); more are dropped
PSZ, ASZ = 8192, 256                  # P: [head group 4][pair 2][lane 64][16 B], alpha [head group][16] f32
PBUF = IDXT + 4 * MAXK                # P [parity 2]
ABUF = PBUF + 2 * PSZ                 # alpha [parity 2]
FIN = ABUF + 2 * ASZ                  # l [head group][16]
LDS = FIN + 256
OP = 1040                             # out staging: a head row of 1 KB bf16 + 16 B (bank spread), at 0 after the loop
assert 64 * OP <= IDXT
TH = float(os.environ.get("DSM_TH", "8"))
KS_SC = "sc0" if os.environ.get("DSM_KS_L2") == "1" else "sc0 sc1"   # split partials / ticket: device scope (default) or
#                                                                       the XCD's L2 (a unit's splits share an XCD)
KNOCK = frozenset(x for x in os.environ.get("DSM_KNOCK", "").split(",") if x)   # timing only: qk, pv, fetch, out, empty

# SGPRs: s[0:1] kernargs, s2 workgroup
S_Q, S_KV, S_IP, S_IDX, S_OUT, S_LSE, S_QSP, S_KSP = 4, 6, 8, 10, 12, 14, 16, 18
S_ROWS, S_QRS, S_KVRS, S_ORS, S_SCALE, S_IDXN = 20, 21, 22, 23, 24, 25
S_W, S_T, S_IP0, S_IP1, S_N, S_NM1, S_R, S_RD = 26, 27, 28, 29, 30, 31, 32, 33
S_BUF, S_DBUF, S_KS, S_QS = 34, 35, 36, 37
S_CNT = 38                            # 38..41 the round's tile key counts
S_TMP = 42                            # 42..49
S_BASE = 50                           # 50:51
S_KQ = 52                             # key base of the next slot load (64 round + 16 w)
S_HB = 53                             # the CTA's first head
S_EXEC = 54                           # 54:55
S_QBUF, S_PAR = 56, 57                # the QK round's buffer; the PV round's P parity
# VGPRs
V_TID, V_L, V_R, V_G = 0, 1, 2, 3
V_KI = 4                              # 4..7: 4 g + i
V_T = 8                               # 8..15 temps
V_SL = 16                             # the next round's slot id (lane = key l % 16 of tile w)
V_KA = 18                             # 18:19 record address
V_M, V_LS, V_ONE, V_NEG = 20, 21, 22, 23
V_KL, V_TRL, V_KB, V_TRB = 24, 25, 26, 27     # K / TR lane offsets, + the round's buffer
V_PW, V_AW, V_PR, V_AR = 28, 29, 30, 31       # P / alpha write and read addresses
V_KR = (32, 72)                       # 2 x 40: K A operands (36..39 zero: the rope block's upper half)
V_S = 112                             # 16: S of the 4 tiles (MFMA D), then P
V_PK = 128                            # 8: P bf16 (tile t at 128 + 2 t)
V_PB = 136                            # 32: P B operands [head group][pair]
V_AL = 168                            # 4: alpha per head group, then 1 / l
V_TR = 172                            # 16: 8 TR reads
V_CV = 188                            # 32: 8 converted A operands
V_PWC, V_AWC, V_PRC, V_ARC = 220, 221, 222, 223   # the P / alpha addresses of a parity
VGPRS = 224
# AGPRs: O^T a[0:32 G] (head group h, block blk at 32 h + 4 blk), q a[32 G: 32 G + 40]


def hs_for(rows):
    """CTAs a row (each 64 / hs heads): fill the GPU at few rows, no K / V re-reads at many"""
    v = os.environ.get("DSM_HS")
    if v:
        return int(v)
    return 4 if rows <= 64 else 2 if rows <= 128 else 1


def source(name="dsm", hs=1, poll=None, push=False, ks=1):
    """hs CTAs a row, CTA (row t, part p) = heads 16 G p .. + 16 G, G = 4 / hs head groups (waves w >= G skip QK).
    poll = (W, Hr): q not from `q` but from this rank's v2 q landing [par][src][MAXR][Hr 576] (par = the row's dcomm
    seq & 1, head h at src h / Hr): the loads (sc1) wait until no dword holds SENT (the slot-table load in between),
    then reset what they read to SENT; a poll that gives up stores the seq to err[row] (dcomm's errors()).
    push (with poll): O and the LSE not to out / lse but to their owner ranks' dcomm v2 cb landings
    [par][me][row][Hr 1 KB | Hr LSE] (par = (the cb seq of the row + 1) & 1: the merge kernel, dcomm `cbr`, counts
    the call), every dword equal to SENT stored as 0; `sc1` stores"""
    assert hs in (1, 2, 4)
    if poll:
        PW, PH = poll
        QB = 576 * PH
        CTR_OFF = PW * MAXR * 4
        ERR_OFF = CTR_OFF + MAXR * 4
        S_SEQ, S_POLL, S_QL, S_QF, S_PT = 58, 59, 60, 62, 64
        CSLOT = PH * 1024 + max(64, 4 * PH)               # dcomm Geo(W, H).CSLOT at D 512
        S_CF, S_CSEQ, S_CD = 66, 68, 70                      # own cb flags (pair), the cb parity, a dest pointer (pair)
    assert not push or poll
    # ks key splits (hs 4 only): unit = (row, part); CTA = (unit, split s): the row's rounds split in ks
    # contiguous ranges, the split's normalized O (fp32) and LSE to pbuf / plse, a ticket per unit (global_atomic_inc
    # wrapping at ks - 1: self-resetting); the last arriver merges the ks partials in split order into out / lse
    assert ks in (1, 2, 4, 8) and (ks == 1 or (hs == 4 and not poll))
    if ks > 1:
        S_SPL, S_UNIT, S_PB, S_PL, S_CTP = 58, 59, 60, 62, 64
    G = 4 // hs
    A_O, A_Q = 0, 32 * G
    AGPRS = A_Q + 40
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    def fbits(x):
        import struct

        return f"0x{struct.unpack('<I', struct.pack('<f', x))[0]:08x}"

    VQS, VQA = 32, V_TR                   # poll mode: q staged in v[32:67] (V_KR's, free until the loop), lane address

    def qload():
        for b in range(4):
            for hh in range(2):
                v0 = VQS + 8 * b + 4 * hh
                A(f"  global_load_dwordx4 v[{v0}:{v0 + 3}], v{VQA}, s[{S_BASE}:{S_BASE + 1}] offset:{128 * b + 64 * hh} sc1")
        A(f"  global_load_dwordx4 v[{VQS + 32}:{VQS + 35}], v{VQA}, s[{S_BASE}:{S_BASE + 1}] offset:512 sc1")

    def qpoll(x=""):
        # waves < G: until no q dword is SENT (a peer's push not landed yet), then q -> AGPRs, SENT back (sc0 sc1)
        A(f"  s_cmp_ge_u32 s{S_W}, {G}")
        A(f"  s_cbranch_scc1 .Lqp_done{x}")
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        A(f"  s_mov_b32 s{S_PT}, {SENT:#x}")
        A(f".Lqpoll{x}:")
        A("  s_waitcnt vmcnt(0)")
        A(f"  s_mov_b64 s[{S_TMP + 2}:{S_TMP + 3}], 0")
        for i in range(36):
            A(f"  v_cmp_eq_u32 vcc, s{S_PT}, v{VQS + i}")
            A(f"  s_or_b64 s[{S_TMP + 2}:{S_TMP + 3}], s[{S_TMP + 2}:{S_TMP + 3}], vcc")
        A(f"  s_cmp_eq_u64 s[{S_TMP + 2}:{S_TMP + 3}], 0")
        A(f"  s_cbranch_scc1 .Lqgot{x}")
        if POLLS:
            A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
            A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
            A(f"  s_cbranch_scc1 .Lqtimeout{x}")
        A("  s_sleep 0")
        qload()
        A(f"  s_branch .Lqpoll{x}")
        A(f".Lqtimeout{x}:")
        A(f"  v_mov_b32 v{VQA + 1}, s{S_SEQ}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 2")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {ERR_OFF}")
        A(f"  v_mov_b32 v{VQA + 2}, s{S_TMP}")
        A(f"  s_mov_b64 s[{S_TMP + 2}:{S_TMP + 3}], exec")
        A("  s_mov_b64 exec, 1")
        A(f"  global_store_dword v{VQA + 2}, v{VQA + 1}, s[{S_QF}:{S_QF + 1}]")
        A(f"  s_mov_b64 exec, s[{S_TMP + 2}:{S_TMP + 3}]")
        A(f".Lqgot{x}:")
        for i in range(36):
            A(f"  v_accvgpr_write_b32 a{A_Q + i}, v{VQS + i}")
        for i in range(4):
            A(f"  v_mov_b32 v{V_CV + i}, s{S_PT}")
        for b in range(4):
            for hh in range(2):
                A(f"  global_store_dwordx4 v{VQA}, v[{V_CV}:{V_CV + 3}], s[{S_BASE}:{S_BASE + 1}] "
                  f"offset:{128 * b + 64 * hh} sc0 sc1")
        A(f"  global_store_dwordx4 v{VQA}, v[{V_CV}:{V_CV + 3}], s[{S_BASE}:{S_BASE + 1}] offset:512 sc0 sc1")
        A(f".Lqp_done{x}:")

    def split_tail():
        # (ks > 1, G 1) the split's O ks / l (fp32) -> pbuf[unit ks + s][head l % 16][128 w + 16 blk + 4 (l / 16) ..]
        A(f"  s_lshl_b32 s{S_TMP}, s{S_UNIT}, {ks.bit_length() - 1}")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_SPL}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 15")
        A(f"  s_add_u32 s{S_BASE}, s{S_PB}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_PB + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_T}, 11, v{V_R}")
        A(f"  v_lshl_add_u32 v{V_T}, v{V_G}, 4, v{V_T}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 9")
        A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T}")
        for blk in range(8):
            d = V_CV + 4 * blk
            for i in range(4):
                A(f"  v_accvgpr_read_b32 v{d + i}, a{A_O + 4 * blk + i}")
        A("  s_nop 2")
        for blk in range(8):
            d = V_CV + 4 * blk
            for i in range(4):
                A(f"  v_mul_f32 v{d + i}, v{d + i}, v{V_AL}")
            A(f"  global_store_dwordx4 v{V_T}, v[{d}:{d + 3}], s[{S_BASE}:{S_BASE + 1}] offset:{64 * blk} {KS_SC}")
        A("  s_waitcnt vmcnt(0)")
        A("  s_barrier")
        # ticket (wave 0, one lane): the unit's ks-th arrival merges; the verdict to every wave through LDS
        A(f"  s_cmp_eq_u32 s{S_W}, 0")
        A("  s_cbranch_scc0 .Ltk_done")
        A(f"  v_mov_b32 v{V_T + 1}, {ks - 1}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_UNIT}, 2")
        A(f"  v_mov_b32 v{V_T + 2}, s{S_TMP}")
        A(f"  s_mov_b64 s[{S_EXEC}:{S_EXEC + 1}], exec")
        A("  s_mov_b64 exec, 1")
        A(f"  global_atomic_inc v{V_T + 3}, v{V_T + 2}, v{V_T + 1}, s[{S_CTP}:{S_CTP + 1}] {KS_SC}")
        A("  s_waitcnt vmcnt(0)")
        A(f"  v_mov_b32 v{V_T + 2}, 0")
        A(f"  ds_write_b32 v{V_T + 2}, v{V_T + 3}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
        A(".Ltk_done:")
        A("  s_barrier")
        A(f"  v_mov_b32 v{V_T + 2}, 0")
        A(f"  ds_read_b32 v{V_T + 3}, v{V_T + 2}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S_TMP}, v{V_T + 3}")
        A(f"  s_cmp_eq_u32 s{S_TMP}, {ks - 1}")
        A("  s_cbranch_scc0 .Lexit")
        # merge (last arriver): thread t: head hh = t / 16, dims 32 (t % 16) ..; the ks LSE, weights, O in split order
        VLS, VB = V_KR[0], V_KR[0] + 8                  # ks LSE, then 2 x 32 loaded values
        VACC = V_CV
        A(f"  v_lshrrev_b32 v{V_T}, 4, v{V_TID}")                      # hh
        A(f"  v_and_b32 v{V_T + 1}, 15, v{V_TID}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_UNIT}, {ks.bit_length() - 1 + 6}")
        A(f"  s_add_u32 s{S_BASE}, s{S_PL}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_PL + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_T + 2}, 2, v{V_T}")
        for sp in range(ks):
            A(f"  global_load_dword v{VLS + sp}, v{V_T + 2}, s[{S_BASE}:{S_BASE + 1}] offset:{64 * sp} {KS_SC}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_UNIT}, {ks.bit_length() - 1 + 15}")
        A(f"  s_add_u32 s{S_BASE}, s{S_PB}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_PB + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_T + 2}, 11, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_T + 2}, v{V_T + 1}, 7, v{V_T + 2}")      # hh 2048 + 128 (t % 16)
        def oload(sp):
            b0 = VB + 32 * (sp % 2)
            A(f"  v_add_u32 v{V_T + 3}, {32768 * sp}, v{V_T + 2}")
            for j in range(8):
                A(f"  global_load_dwordx4 v[{b0 + 4 * j}:{b0 + 4 * j + 3}], v{V_T + 3}, s[{S_BASE}:{S_BASE + 1}] "
                  f"offset:{16 * j} {KS_SC}")
        oload(0)
        A(f"  s_waitcnt vmcnt(8)")                                          # the LSE
        A(f"  v_mov_b32 v{V_T + 4}, 0xf149f2ca")                             # M = max(lse_s, -1e30)
        for sp in range(ks):
            A(f"  v_max_f32 v{V_T + 4}, v{V_T + 4}, v{VLS + sp}")
        for sp in range(ks):                                               # w_s = 2^((lse_s - M) log2 e)
            A(f"  v_sub_f32 v{VLS + sp}, v{VLS + sp}, v{V_T + 4}")
            A(f"  v_mul_f32 v{VLS + sp}, {LOG2E}, v{VLS + sp}")
            A(f"  v_exp_f32 v{VLS + sp}, v{VLS + sp}")
        A("  s_nop 0")
        A(f"  v_mov_b32 v{V_T + 5}, 0")
        for sp in range(ks):
            A(f"  v_add_f32 v{V_T + 5}, v{V_T + 5}, v{VLS + sp}")
        for i in range(32):
            A(f"  v_mov_b32 v{VACC + i}, 0")
        for sp in range(ks):
            if sp + 1 < ks:
                oload(sp + 1)
                A("  s_waitcnt vmcnt(8)")
            else:
                A("  s_waitcnt vmcnt(0)")
            b0 = VB + 32 * (sp % 2)
            for i in range(32):
                A(f"  v_fmac_f32 v{VACC + i}, v{VLS + sp}, v{b0 + i}")
        A(f"  v_max_f32 v{V_T + 6}, 0x00800000, v{V_T + 5}")
        A(f"  v_rcp_f32 v{V_T + 6}, v{V_T + 6}")
        A(f"  v_log_f32 v{V_T + 5}, v{V_T + 5}")
        A("  s_nop 0")
        A(f"  v_mul_f32 v{V_T + 5}, 0x3f317218, v{V_T + 5}")                # ln 2
        A(f"  v_add_f32 v{V_T + 5}, v{V_T + 4}, v{V_T + 5}")                # lse = M + ln sum w
        for i in range(16):
            A(f"  v_mul_f32 v{VACC + 2 * i}, v{VACC + 2 * i}, v{V_T + 6}")
            A(f"  v_mul_f32 v{VACC + 2 * i + 1}, v{VACC + 2 * i + 1}, v{V_T + 6}")
            A(f"  v_cvt_pk_bf16_f32 v{VB + i}, v{VACC + 2 * i}, v{VACC + 2 * i + 1}")
        # out[row][hb + hh][32 (t % 16) ..] bf16; lse[row][hb + hh] (t % 16 == 0)
        A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_ORS}")
        A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_T}, s{S_ORS}")
        A(f"  s_add_u32 s{S_BASE}, s{S_OUT}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_OUT + 1}, s{S_TMP + 1}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_HB}, 10")
        A(f"  s_add_u32 s{S_BASE}, s{S_BASE}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_BASE + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_T + 2}, 10, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_T + 2}, v{V_T + 1}, 6, v{V_T + 2}")
        for j in range(4):
            A(f"  global_store_dwordx4 v{V_T + 2}, v[{VB + 4 * j}:{VB + 4 * j + 3}], s[{S_BASE}:{S_BASE + 1}] offset:{16 * j}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 6")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 2")
        A(f"  s_add_u32 s{S_BASE}, s{S_LSE}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_LSE + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_T + 2}, 2, v{V_T}")
        A(f"  v_cmp_eq_u32 vcc, 0, v{V_T + 1}")
        A("  s_and_saveexec_b64 s[{0}:{1}], vcc".format(S_EXEC, S_EXEC + 1))
        A(f"  global_store_dword v{V_T + 2}, v{V_T + 5}, s[{S_BASE}:{S_BASE + 1}]")
        A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
        A(".Lexit:")
        A("  s_endpgm")

    if "empty" in KNOCK:
        A("  s_endpgm")
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx4 s[20:23], s[0:1], 0x40")
    A("  s_load_dwordx2 s[24:25], s[0:1], 0x50")
    if ks > 1:
        A(f"  s_load_dwordx4 s[{S_PB}:{S_PB + 3}], s[0:1], 0x58")
        A(f"  s_load_dwordx2 s[{S_CTP}:{S_CTP + 1}], s[0:1], 0x68")
    if poll:
        A(f"  s_load_dwordx4 s[{S_QL}:{S_QF + 1}], s[0:1], 0x58")
    A(f"  v_readfirstlane_b32 s{S_W}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_W}, s{S_W}, 6")
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_R}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    for i in range(4):
        A(f"  v_lshl_add_u32 v{V_KI + i}, v{V_G}, 2, {i}")
    # row: CTA b, XCD x = b % 8, j = b / 8 -> 4 (x + 8 (j / 4)) + j % 4
    A(f"  s_and_b32 s{S_TMP}, s2, 7")
    A(f"  s_lshr_b32 s{S_TMP + 1}, s2, 3")
    A(f"  s_lshr_b32 s{S_TMP + 2}, s{S_TMP + 1}, 2")
    A(f"  s_lshl_b32 s{S_TMP + 2}, s{S_TMP + 2}, 3")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_TMP + 2}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 2")
    A(f"  s_and_b32 s{S_TMP + 1}, s{S_TMP + 1}, 3")
    A(f"  s_add_u32 s{S_T}, s{S_TMP}, s{S_TMP + 1}")
    if ks > 1:                                # (a unit's ks splits: consecutive, so on one XCD for ks <= 4)
        A(f"  s_and_b32 s{S_SPL}, s{S_T}, {ks - 1}")
        A(f"  s_lshr_b32 s{S_T}, s{S_T}, {ks.bit_length() - 1}")
        A(f"  s_mov_b32 s{S_UNIT}, s{S_T}")
    A(f"  s_and_b32 s{S_HB}, s{S_T}, {hs - 1}")
    A(f"  s_lshr_b32 s{S_T}, s{S_T}, {hs.bit_length() - 1}")
    A(f"  s_mul_i32 s{S_HB}, s{S_HB}, {16 * G}")                     # the CTA's first head
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_T}, s{S_ROWS}")
    A("  s_cbranch_scc1 .Lexit")
    A(f"  s_load_dword s{S_KS}, s[{S_KSP}:{S_KSP + 1}], 0")
    A(f"  s_load_dword s{S_QS}, s[{S_QSP}:{S_QSP + 1}], 0")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 2")
    A(f"  s_load_dwordx2 s[{S_IP0}:{S_IP1}], s[{S_IP}:{S_IP + 1}], s{S_TMP}")
    if poll:
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {CTR_OFF}")
        A(f"  s_load_dword s{S_SEQ}, s[{S_QF}:{S_QF + 1}], s{S_TMP} glc")
    if push:
        A(f"  s_load_dwordx2 s[{S_CF}:{S_CF + 1}], s[0:1], {KAPP.off['cflg']:#x}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  s_load_dword s{S_CSEQ}, s[{S_CF}:{S_CF + 1}], s{S_TMP} glc")
    # q (row t, head hb + 16 w + l % 16) -> AGPRs in the MFMA B layout (waves < G)
    A(f"  s_cmp_ge_u32 s{S_W}, {G}")
    A("  s_cbranch_scc1 .Lq_done")
    if poll:
        # base = qland + (par W MAXR + row) QB; lane: head hh = hb + 16 w + l % 16 at (hh / Hr) MAXR QB + (hh % Hr) 576
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  s_and_b32 s{S_TMP}, s{S_SEQ}, 1")
        A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, {PW * MAXR}")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_T}")
        A(f"  s_mul_i32 s{S_TMP}, s{S_TMP}, {QB}")
        A(f"  s_add_u32 s{S_BASE}, s{S_QL}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_QL + 1}, 0")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 4")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
        A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_R}")
        A(f"  v_lshrrev_b32 v{V_T + 1}, {PH.bit_length() - 1}, v{V_T}")
        A(f"  v_and_b32 v{V_T}, {PH - 1}, v{V_T}")
        A(f"  v_mul_u32_u24 v{V_T}, {ROW}, v{V_T}")
        A(f"  s_mov_b32 s{S_TMP}, {MAXR * QB}")
        A(f"  v_mad_u32_u24 v{V_T}, s{S_TMP}, v{V_T + 1}, v{V_T}")
        A(f"  v_lshl_add_u32 v{VQA}, v{V_G}, 4, v{V_T}")
        qload()
    else:
        A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_QRS}")
        A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_T}, s{S_QRS}")
        A(f"  s_add_u32 s{S_BASE}, s{S_Q}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_Q + 1}, s{S_TMP + 1}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 4")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
        A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_R}")
        A(f"  v_mul_u32_u24 v{V_T}, {ROW}, v{V_T}")
        A(f"  v_lshl_add_u32 v{V_T}, v{V_G}, 4, v{V_T}")
        for b in range(4):
            for hh in range(2):
                a0 = A_Q + 8 * b + 4 * hh
                A(f"  global_load_dwordx4 a[{a0}:{a0 + 3}], v{V_T}, s[{S_BASE}:{S_BASE + 1}] offset:{128 * b + 64 * hh}")
        A(f"  global_load_dwordx4 a[{A_Q + 32}:{A_Q + 35}], v{V_T}, s[{S_BASE}:{S_BASE + 1}] offset:512")
    A(".Lq_done:")
    for i in range(A_Q + 36, A_Q + 40):
        A(f"  v_accvgpr_write_b32 a{i}, 0")
    for i in range(A_O, A_O + 32 * G):
        A(f"  v_accvgpr_write_b32 a{i}, 0")
    for kr in V_KR:
        for i in range(36, 40):
            A(f"  v_mov_b32 v{kr + i}, 0")
    # lane addresses
    A(f"  v_lshlrev_b32 v{V_KL}, 4, v{V_L}")
    # TR (lane p = l % 16 of group g): tile p / 8 (of a pair), key 4 g + (p / 2) % 4, byte 8 (p % 2) of a 16-dim run;
    # wave w's dims 128 w ..: blocks 2 w, 2 w + 1
    A(f"  v_lshrrev_b32 v{V_T}, 3, v{V_R}")
    A(f"  v_mul_u32_u24 v{V_TRL}, {TILE}, v{V_T}")
    A(f"  v_bfe_u32 v{V_T}, v{V_R}, 1, 2")
    A(f"  v_lshl_add_u32 v{V_T}, v{V_G}, 2, v{V_T}")
    A(f"  v_lshl_add_u32 v{V_TRL}, v{V_T}, 4, v{V_TRL}")
    A(f"  v_and_b32 v{V_T}, 1, v{V_R}")
    A(f"  v_lshl_add_u32 v{V_TRL}, v{V_T}, 3, v{V_TRL}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 11")
    A(f"  v_add_u32 v{V_TRL}, s{S_TMP}, v{V_TRL}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 11")
    A(f"  v_add_u32 v{V_PW}, s{S_TMP}, v{V_KL}")
    A(f"  v_add_u32 v{V_PW}, {PBUF}, v{V_PW}")
    A(f"  v_add_u32 v{V_PR}, {PBUF}, v{V_KL}")
    A(f"  v_lshlrev_b32 v{V_AR}, 2, v{V_R}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 6")
    A(f"  v_add_u32 v{V_AW}, s{S_TMP}, v{V_AR}")
    A(f"  v_add_u32 v{V_AR}, {ABUF}, v{V_AR}")
    A(f"  v_add_u32 v{V_AW}, {ABUF}, v{V_AW}")
    A(f"  v_mov_b32 v{V_M}, 0xf149f2ca")                          # -1e30
    A(f"  v_mov_b32 v{V_LS}, 0")
    A(f"  v_mov_b32 v{V_ONE}, 1.0")
    A(f"  v_mov_b32 v{V_NEG}, 0xff800000")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_mov_b32 v{V_T}, s{S_SCALE}")
    A(f"  v_mul_f32 v{V_T}, s{S_QS}, v{V_T}")
    A(f"  v_mul_f32 v{V_T}, s{S_KS}, v{V_T}")
    A("  s_nop 1")
    A(f"  v_readfirstlane_b32 s{S_SCALE}, v{V_T}")                    # sm_scale log2(e) q_scale kv_scale
    A(f"  s_sub_u32 s{S_N}, s{S_IP1}, s{S_IP0}")
    if ks > 1:
        # this split's keys: C = 64 ceil(ceil(N / 64) / ks) from s C (N capped at MAXK)
        A(f"  s_min_u32 s{S_N}, s{S_N}, {MAXK}")
        A(f"  s_add_u32 s{S_TMP}, s{S_N}, 63")
        A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, 6")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {ks - 1}")
        A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, {ks.bit_length() - 1}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 6")
        A(f"  s_mul_i32 s{S_TMP + 1}, s{S_TMP}, s{S_SPL}")
        A(f"  s_add_u32 s{S_IP0}, s{S_IP0}, s{S_TMP + 1}")
        A(f"  s_sub_i32 s{S_N}, s{S_N}, s{S_TMP + 1}")
        A(f"  s_max_i32 s{S_N}, s{S_N}, 0")
        A(f"  s_min_u32 s{S_N}, s{S_N}, s{S_TMP}")
    A(f"  s_cmp_eq_u32 s{S_N}, 0")
    A("  s_cbranch_scc1 .Lempty" if poll else "  s_cbranch_scc1 .Lepi")
    A(f"  s_min_u32 s{S_N}, s{S_N}, {MAXK}")
    A(f"  s_sub_u32 s{S_NM1}, s{S_N}, 1")
    A(f"  s_add_u32 s{S_R}, s{S_N}, 63")
    A(f"  s_lshr_b32 s{S_R}, s{S_R}, 6")
    # the row's slots -> LDS (one latency, then every gather address is an LDS read away)
    for j in range(MAXK // 256):
        if j:
            A(f"  s_cmp_ge_u32 s{S_N}, {256 * j + 1}")
            A("  s_cbranch_scc0 .Lil_done")
        A(f"  v_add_u32 v{V_T}, {256 * j}, v{V_TID}")
        A(f"  v_min_u32 v{V_T}, s{S_NM1}, v{V_T}")
        A(f"  v_add_u32 v{V_T}, s{S_IP0}, v{V_T}")
        A(f"  v_min_u32 v{V_T}, s{S_IDXN}, v{V_T}")
        A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_T}")
        A(f"  global_load_dword v{V_CV + j}, v{V_T}, s[{S_IDX}:{S_IDX + 1}]")
    A(".Lil_done:")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_TID}")
    A(f"  v_add_u32 v{V_T}, {IDXT}, v{V_T}")                         # (DS offsets are 16-bit)
    for j in range(MAXK // 256):
        if j:
            A(f"  s_cmp_ge_u32 s{S_N}, {256 * j + 1}")
            A("  s_cbranch_scc0 .Liw_done")
        A(f"  ds_write_b32 v{V_T}, v{V_CV + j} offset:{1024 * j}")
    A(".Liw_done:")
    A("  s_waitcnt lgkmcnt(0)")
    if poll:
        qpoll()
    A("  s_barrier")

    def fetch():
        # wave w's tile of round S_KQ / 64 (slot of key min(S_KQ + l % 16, n - 1) from the table) -> LDS at
        # S_DBUF; S_KQ += 64 (no other LDS reads in flight)
        A(f"  v_add_u32 v{V_T}, s{S_KQ}, v{V_R}")
        A(f"  v_min_u32 v{V_T}, s{S_NM1}, v{V_T}")
        A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_T}")
        A(f"  v_add_u32 v{V_T}, {IDXT}, v{V_T}")
        A(f"  ds_read_b32 v{V_SL}, v{V_T}")
        A(f"  s_add_u32 s{S_KQ}, s{S_KQ}, 64")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_mov_b32 v{V_T}, s{S_KVRS}")
        A(f"  v_mad_u64_u32 v[{V_KA}:{V_KA + 1}], s[{S_TMP}:{S_TMP + 1}], v{V_SL}, v{V_T}, s[{S_KV}:{S_KV + 1}]")
        A(f"  v_lshlrev_b32 v{V_T}, 4, v{V_G}")
        A(f"  v_add_co_u32 v{V_KA}, vcc, v{V_KA}, v{V_T}")
        A(f"  v_addc_co_u32 v{V_KA + 1}, vcc, 0, v{V_KA + 1}, vcc")
        A(f"  s_mul_i32 s{S_TMP}, s{S_W}, {TILE}")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_DBUF}")
        if "fetch" in KNOCK:
            return
        for k in range(9):                    # block k = 2 b + hh: global offset 64 k, LDS M0 + 64 k + 16 l = 1024 k + ..
            A(f"  s_add_u32 m0, s{S_TMP}, {960 * k}")
            A("  s_nop 0")
            A(f"  global_load_lds_dwordx4 v[{V_KA}:{V_KA + 1}], off offset:{64 * k}")

    def kread(t, kr):
        for k in range(9):
            A(f"  ds_read_b128 v[{kr + 4 * k}:{kr + 4 * k + 3}], v{V_KB} offset:{t * TILE + 1024 * k}")

    def cvt(blk, out):
        cv = V_CV + 4 * blk
        for d in range(2):
            out.append(f"  v_cvt_scalef32_pk_bf16_fp8 v{cv + 2 * d}, v{V_TR + 2 * blk + d}, v{V_ONE}")
            out.append(f"  v_cvt_scalef32_pk_bf16_fp8 v{cv + 2 * d + 1}, v{V_TR + 2 * blk + d}, v{V_ONE} op_sel:[1,0,0]")

    def tr(i, out):
        for blk in range(8):
            out.append(f"  ds_read_b64_tr_b8 v[{V_TR + 2 * blk}:{V_TR + 2 * blk + 1}], v{V_TRB} "
                       f"offset:{2 * TILE * i + 1024 * (blk // 4) + 256 * (blk % 4)}")

    def counts(off):
        # key counts of round S_RD + off's tiles
        for t in range(4):
            A(f"  s_lshl_b32 s{S_TMP}, s{S_RD}, 6")
            A(f"  s_sub_i32 s{S_TMP}, s{S_N}, s{S_TMP}")
            if 64 * off + 16 * t:
                A(f"  s_sub_i32 s{S_TMP}, s{S_TMP}, {64 * off + 16 * t}")
            A(f"  s_max_i32 s{S_TMP}, s{S_TMP}, 0")
            A(f"  s_min_i32 s{S_CNT + t}, s{S_TMP}, 16")

    def qk():
        # S = K q^T of the round in S_QBUF, wave w = head group w (w < G)
        A(f"  v_add_u32 v{V_KB}, s{S_QBUF}, v{V_KL}")
        if "qk" in KNOCK:
            for i in range(16):
                A(f"  v_mov_b32 v{V_S + i}, 0")
            return
        kread(0, V_KR[0])
        kread(1, V_KR[1])
        for t in range(4):
            kr = V_KR[t % 2]
            A(f"  s_waitcnt lgkmcnt({9 if t < 3 else 0})")
            for b in range(5):
                cin = "0" if b == 0 else f"v[{V_S + 4 * t}:{V_S + 4 * t + 3}]"
                A(f"  v_mfma_f32_16x16x128_f8f6f4 v[{V_S + 4 * t}:{V_S + 4 * t + 3}], v[{kr + 8 * b}:{kr + 8 * b + 7}], "
                  f"a[{A_Q + 8 * b}:{A_Q + 8 * b + 7}], {cin}")
            if t + 2 < 4:
                kread(t + 2, kr)
        nops(20)

    def softmax():
        # (wave-local: the wave holds every key of the round for its heads) -> P bf16 in V_PK, alpha in V_T + 2
        o = []
        B = o.append
        for t in range(4):
            for i in range(4):
                s = V_S + 4 * t + i
                B(f"  v_mul_f32 v{s}, s{S_SCALE}, v{s}")
                B(f"  v_cmp_gt_u32 vcc, s{S_CNT + t}, v{V_KI + i}")
                B(f"  v_cndmask_b32 v{s}, v{V_NEG}, v{s}, vcc")
        B(f"  v_max3_f32 v{V_T}, v{V_S}, v{V_S + 1}, v{V_S + 2}")
        for k in range(3, 16, 2):
            if k + 1 < 16:
                B(f"  v_max3_f32 v{V_T}, v{V_T}, v{V_S + k}, v{V_S + k + 1}")
            else:
                B(f"  v_max_f32 v{V_T}, v{V_T}, v{V_S + k}")
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            B(f"  v_mov_b32 v{V_T + 1}, v{V_T}")
            B("  s_nop 1")
            B(f"  {sw} v{V_T}, v{V_T + 1}")
            B("  s_nop 3")
            B(f"  v_max_f32 v{V_T}, v{V_T}, v{V_T + 1}")
        # m' = round max if it passes m by TH, else m; alpha = exp2(m - m')
        B(f"  v_sub_f32 v{V_T + 1}, v{V_T}, v{V_M}")
        B(f"  v_cmp_lt_f32 vcc, {fbits(TH)}, v{V_T + 1}")
        B(f"  v_cndmask_b32 v{V_T}, v{V_M}, v{V_T}, vcc")
        B(f"  v_sub_f32 v{V_T + 1}, v{V_M}, v{V_T}")
        B(f"  v_exp_f32 v{V_T + 2}, v{V_T + 1}")
        B(f"  v_mov_b32 v{V_M}, v{V_T}")
        for i in range(16):
            B(f"  v_sub_f32 v{V_S + i}, v{V_S + i}, v{V_M}")
            B(f"  v_exp_f32 v{V_S + i}, v{V_S + i}")
        B("  s_nop 0")
        B(f"  v_mul_f32 v{V_LS}, v{V_LS}, v{V_T + 2}")
        for i in range(16):
            B(f"  v_add_f32 v{V_LS}, v{V_LS}, v{V_S + i}")
        for t in range(4):
            B(f"  v_cvt_pk_bf16_f32 v{V_PK + 2 * t}, v{V_S + 4 * t}, v{V_S + 4 * t + 1}")
            B(f"  v_cvt_pk_bf16_f32 v{V_PK + 2 * t + 1}, v{V_S + 4 * t + 2}, v{V_S + 4 * t + 3}")
        return o

    def pwrite(par_sgpr):
        # P and alpha of the softmax just done -> the LDS slot of parity par_sgpr (offsets in S_TMP + 2 / + 3)
        A(f"  s_mul_i32 s{S_TMP + 2}, s{par_sgpr}, {PSZ}")
        A(f"  s_mul_i32 s{S_TMP + 3}, s{par_sgpr}, {ASZ}")
        A(f"  v_add_u32 v{V_PWC}, s{S_TMP + 2}, v{V_PW}")
        A(f"  v_add_u32 v{V_AWC}, s{S_TMP + 3}, v{V_AW}")
        for i in range(2):
            A(f"  ds_write_b128 v{V_PWC}, v[{V_PK + 4 * i}:{V_PK + 4 * i + 3}] offset:{1024 * i}")
        A(f"  ds_write_b32 v{V_AWC}, v{V_T + 2}")

    def pv(sm):
        # PV of the round in S_BUF (P / alpha read, tr(0) in flight), the next round's softmax instructions sm
        # spread between its MFMAs (independent registers: VALU beside the MFMA pipe)
        o = []
        if "pv" not in KNOCK:
            for i in range(2):
                cvt(0, o)
                cvt(1, o)
                for blk in range(8):
                    for h in range(4):
                        p = V_PB + 8 * h + 4 * i
                        a0 = A_O + 32 * h + 4 * blk
                        cv = V_CV + 4 * blk
                        if h < G:
                            o.append(f"  v_mfma_f32_16x16x32_bf16 a[{a0}:{a0 + 3}], v[{cv}:{cv + 3}], v[{p}:{p + 3}], "
                                     f"a[{a0}:{a0 + 3}]")
                        if blk + 2 < 8:
                            cv2 = V_CV + 4 * (blk + 2)
                            d, hi = h // 2, h % 2
                            o.append(f"  v_cvt_scalef32_pk_bf16_fp8 v{cv2 + 2 * d + hi}, v{V_TR + 2 * (blk + 2) + d}, "
                                     f"v{V_ONE}" + (" op_sel:[1,0,0]" if hi else ""))
                    if blk == 5 and i == 0:
                        tr(1, o)
                if i == 0:
                    o.append("  s_waitcnt lgkmcnt(0)")
        nm = sum("v_mfma" in x for x in o)
        sm = list(sm)
        per = -(-len(sm) // nm) if nm else len(sm)
        for x in o:
            A(x)
            if "v_mfma" in x:
                for _ in range(min(per, len(sm))):
                    A(sm.pop(0))
        for x in sm:
            A(x)

    nrs = [0]

    def rescale():
        # O x alpha of the PV round, per head group where it moved (not in round 0: O is still zero)
        nrs[0] += 1
        lab = f".Lnors{nrs[0]}"
        A(f"  s_cmp_eq_u32 s{S_RD}, 0")
        A(f"  s_cbranch_scc1 {lab}")
        for h in range(G):
            A(f"  v_cmp_neq_f32 vcc, 1.0, v{V_AL + h}")
            A(f"  s_cbranch_vccz {lab}_{h}")
            for i in range(A_O + 32 * h, A_O + 32 * h + 32):
                A(f"  v_accvgpr_read_b32 v{V_T + 1}, a{i}")
                nops(1)
                A(f"  v_mul_f32 v{V_T + 1}, v{V_T + 1}, v{V_AL + h}")
                A(f"  v_accvgpr_write_b32 a{i}, v{V_T + 1}")
            A(f"{lab}_{h}:")
        A(f"{lab}:")

    # prologue: rounds 0 and 1 gathered, QK + softmax of round 0, its P -> parity 0
    A(f"  s_lshl_b32 s{S_KQ}, s{S_W}, 4")
    A(f"  s_mov_b32 s{S_DBUF}, 0")
    fetch()
    A(f"  s_cmp_le_u32 s{S_R}, 1")
    A("  s_cbranch_scc1 .Lpro1")
    A(f"  s_mov_b32 s{S_DBUF}, {RB}")
    fetch()
    A("  s_waitcnt vmcnt(9)")
    A("  s_branch .Lpro2")
    A(".Lpro1:")
    A("  s_waitcnt vmcnt(0)")
    A(".Lpro2:")
    A("  s_barrier")
    A(f"  s_mov_b32 s{S_RD}, 0")
    A(f"  s_mov_b32 s{S_PAR}, 0")
    A(f"  s_mov_b32 s{S_QBUF}, 0")
    if G < 4:
        A(f"  s_cmp_ge_u32 s{S_W}, {G}")
        A("  s_cbranch_scc1 .Lpro_sm")
    counts(0)
    qk()
    for x in softmax():
        A(x)
    pwrite(S_PAR)
    A(".Lpro_sm:")
    A(f"  s_mov_b32 s{S_BUF}, 0")
    A(f"  s_mov_b32 s{S_QBUF}, {RB}")
    A(f"  s_mov_b32 s{S_DBUF}, {2 * RB}")

    # round r = S_RD: PV of r (buffer S_BUF, P parity S_PAR), QK + softmax of r + 1 (S_QBUF, P -> parity 1 - S_PAR),
    # the gather of r + 2 (S_DBUF); one barrier
    A(".Lround:")
    A("  s_waitcnt vmcnt(0) lgkmcnt(0)")          # round r + 1's gather; this wave's P writes
    A("  s_barrier")
    A(f"  s_add_u32 s{S_TMP}, s{S_RD}, 2")
    A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_R}")
    A("  s_cbranch_scc0 .Lnofetch")
    fetch()
    A(".Lnofetch:")
    A(f"  s_mul_i32 s{S_TMP + 2}, s{S_PAR}, {PSZ}")
    A(f"  s_mul_i32 s{S_TMP + 3}, s{S_PAR}, {ASZ}")
    A(f"  v_add_u32 v{V_PRC}, s{S_TMP + 2}, v{V_PR}")
    A(f"  v_add_u32 v{V_ARC}, s{S_TMP + 3}, v{V_AR}")
    for h in range(G):
        A(f"  ds_read_b32 v{V_AL + h}, v{V_ARC} offset:{64 * h}")
    for h in range(G):
        for i in range(2):
            p = V_PB + 8 * h + 4 * i
            A(f"  ds_read_b128 v[{p}:{p + 3}], v{V_PRC} offset:{1024 * (2 * h + i)}")
    A(f"  v_add_u32 v{V_TRB}, s{S_BUF}, v{V_TRL}")
    t0 = []
    if "pv" not in KNOCK:
        tr(0, t0)
    for x in t0:
        A(x)
    A(f"  s_add_u32 s{S_TMP}, s{S_RD}, 1")
    A(f"  s_cmp_lt_u32 s{S_TMP}, s{S_R}")
    A("  s_cbranch_scc0 .Llast")
    if G < 4:
        A(f"  s_cmp_ge_u32 s{S_W}, {G}")
        A("  s_cbranch_scc1 .Llast")
    # full: QK of r + 1 (its K reads queue behind the P / TR reads), rescale, PV of r with softmax of r + 1
    counts(1)
    qk()
    A(f"  s_waitcnt lgkmcnt(0)")
    rescale()
    pv(softmax())
    A(f"  s_xor_b32 s{S_TMP}, s{S_PAR}, 1")
    pwrite(S_TMP)
    A("  s_branch .Lnext")
    A(".Llast:")
    A("  s_waitcnt lgkmcnt(0)")
    rescale()
    pv([])
    A(".Lnext:")
    A(f"  s_add_u32 s{S_RD}, s{S_RD}, 1")
    A(f"  s_xor_b32 s{S_PAR}, s{S_PAR}, 1")
    for s_ in (S_BUF, S_QBUF, S_DBUF):
        A(f"  s_add_u32 s{s_}, s{s_}, {RB}")
        A(f"  s_cmp_eq_u32 s{s_}, {NBUF * RB}")
        A(f"  s_cselect_b32 s{s_}, 0, s{s_}")
    A(f"  s_cmp_lt_u32 s{S_RD}, s{S_R}")
    A("  s_cbranch_scc1 .Lround")
    if poll:                                  # a row without local keys still takes (and resets) its q
        A("  s_branch .Lepi")
        A(".Lempty:")
        qpoll("e")
    A(".Lepi:")
    A("  s_waitcnt vmcnt(0)")                 # the gathers past the end land before the LDS goes away
    nops(16)
    for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
        A(f"  v_mov_b32 v{V_T + 1}, v{V_LS}")
        nops(2)
        A(f"  {sw} v{V_LS}, v{V_T + 1}")
        nops(4)
        A(f"  v_add_f32 v{V_LS}, v{V_LS}, v{V_T + 1}")
    A(f"  v_add_u32 v{V_T}, {FIN - ABUF}, v{V_AW}")
    A(f"  ds_write_b32 v{V_T}, v{V_LS}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    for h in range(G):
        A(f"  ds_read_b32 v{V_AL + h}, v{V_AR} offset:{FIN - ABUF + 64 * h}")
    # lse (wave w < G, lanes 0..15: heads hb + 16 w + l)
    A(f"  v_log_f32 v{V_T}, v{V_LS}")
    A("  s_nop 0")
    A(f"  v_add_f32 v{V_T}, v{V_M}, v{V_T}")
    A(f"  v_mul_f32 v{V_T}, 0x3f317218, v{V_T}")                      # ln 2
    A(f"  s_lshl_b32 s{S_TMP}, s{S_T}, 6")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 2")
    A(f"  s_add_u32 s{S_BASE}, s{S_LSE}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_LSE + 1}, 0")
    A(f"  v_subrev_u32 v{V_T + 1}, {ABUF}, v{V_AW}")
    A(f"  s_mov_b64 s[{S_EXEC}:{S_EXEC + 1}], exec")
    if push:
        # the slot of (me, row) in a landing: S_CSEQ <- ((par W + me) MAXR + row) CSLOT (par of the cb seq + 1)
        A(f"  s_add_u32 s{S_CSEQ}, s{S_CSEQ}, 1")
        A(f"  s_and_b32 s{S_CSEQ}, s{S_CSEQ}, 1")
        A(f"  s_mul_i32 s{S_CSEQ}, s{S_CSEQ}, {PW}")
        A(f"  s_load_dword s{S_TMP + 4}, s[0:1], {KAPP.off['me']:#x}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  s_add_u32 s{S_CSEQ}, s{S_CSEQ}, s{S_TMP + 4}")
        A(f"  s_mul_i32 s{S_CSEQ}, s{S_CSEQ}, {MAXR}")
        A(f"  s_add_u32 s{S_CSEQ}, s{S_CSEQ}, s{S_T}")
        A(f"  s_mul_i32 s{S_CSEQ}, s{S_CSEQ}, {CSLOT}")
        A(f"  s_mov_b32 s{S_PT}, {SENT:#x}")
        A(f"  v_mov_b32 v{V_T + 2}, 0")
        A(f"  v_cmp_eq_u32 vcc, s{S_PT}, v{V_T}")
        A(f"  v_cndmask_b32 v{V_T}, v{V_T}, v{V_T + 2}, vcc")
        # lanes 0..15 of waves < G: head hh = hb + 16 w + l -> rank hh / Hr, LSE at + Hr 1 KB + 4 (hh % Hr)
        A(f"  s_cmp_lt_u32 s{S_W}, {G}")
        A("  s_cbranch_scc0 .Llse_done")
        for part in range(16 // min(16, PH)):
            lanes = min(16, PH)
            A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 4")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {part * lanes}")
            A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, {PH.bit_length() - 1}")      # dest rank
            A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 3")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {KAPP.off['cland0']}")
            A(f"  s_load_dwordx2 s[{S_CD}:{S_CD + 1}], s[0:1], s{S_TMP}")
            A("  s_waitcnt lgkmcnt(0)")
            A(f"  s_add_u32 s{S_CD}, s{S_CD}, s{S_CSEQ}")
            A(f"  s_addc_u32 s{S_CD + 1}, s{S_CD + 1}, 0")
            A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 4")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
            A(f"  s_and_b32 s{S_TMP}, s{S_TMP}, {PH - 1}")
            A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 2")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {PH * 1024}")
            A(f"  v_and_b32 v{V_T + 1}, {lanes - 1}, v{V_L}")
            A(f"  v_lshl_add_u32 v{V_T + 1}, v{V_T + 1}, 2, s{S_TMP}")
            A(f"  s_mov_b64 exec, {((1 << lanes) - 1) << (part * lanes):#x}")
            A(f"  global_store_dword v{V_T + 1}, v{V_T}, s[{S_CD}:{S_CD + 1}] sc1")
            A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
        A(".Llse_done:")
    elif ks > 1:                              # plse[(unit ks + s) 16 + l] (G 1: wave 0, lanes 0..15)
        A(f"  s_lshl_b32 s{S_TMP}, s{S_UNIT}, {ks.bit_length() - 1}")
        A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_SPL}")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 6")
        A(f"  s_add_u32 s{S_BASE}, s{S_PL}, s{S_TMP}")
        A(f"  s_addc_u32 s{S_BASE + 1}, s{S_PL + 1}, 0")
        A(f"  v_lshlrev_b32 v{V_T + 1}, 2, v{V_L}")
        A(f"  s_cmp_lt_u32 s{S_W}, {G}")
        A("  s_cselect_b64 exec, 0xffff, 0")
        A(f"  global_store_dword v{V_T + 1}, v{V_T}, s[{S_BASE}:{S_BASE + 1}] {KS_SC}")
        A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    else:
        A(f"  s_cmp_lt_u32 s{S_W}, {G}")
        A("  s_cselect_b64 exec, 0xffff, 0")
        A(f"  global_store_dword v{V_T + 1}, v{V_T}, s[{S_BASE}:{S_BASE + 1}]")
        A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A("  s_waitcnt lgkmcnt(0)")
    for h in range(G):
        A(f"  v_max_f32 v{V_AL + h}, 0x00800000, v{V_AL + h}")
        A(f"  v_rcp_f32 v{V_AL + h}, v{V_AL + h}")
    A("  s_nop 0")
    for h in range(G):
        A(f"  v_mul_f32 v{V_AL + h}, s{S_KS}, v{V_AL + h}")
    if ks > 1:
        split_tail()
        return kernel_source(name, c, KAS, lds=LDS, vgprs=VGPRS, agprs=AGPRS, sgprs=72, block=256)
    # O ks / l -> bf16 rows in LDS (the record buffers are free: every wave is past its loop), then each wave stores
    # 16 whole head rows (1 KB, 16 B a lane): full lines instead of 32 B pieces
    A(f"  v_mul_u32_u24 v{V_T}, {OP}, v{V_R}")
    A(f"  v_lshl_add_u32 v{V_T}, v{V_G}, 3, v{V_T}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_W}, 8")
    A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T}")                       # [16 h + l % 16][128 w + 4 g]
    for h in range(G):
        for blk in range(8):
            o = A_O + 32 * h + 4 * blk
            d = V_CV + 4 * blk
            for i in range(4):
                A(f"  v_accvgpr_read_b32 v{d + i}, a{o + i}")
        nops(2)
        for blk in range(8):
            d = V_CV + 4 * blk
            for i in range(4):
                A(f"  v_mul_f32 v{d + i}, v{d + i}, v{V_AL + h}")
            A(f"  v_cvt_pk_bf16_f32 v{V_TR + 2 * blk}, v{d}, v{d + 1}")
            A(f"  v_cvt_pk_bf16_f32 v{V_TR + 2 * blk + 1}, v{d + 2}, v{d + 3}")
            A(f"  ds_write_b64 v{V_T}, v[{V_TR + 2 * blk}:{V_TR + 2 * blk + 1}] offset:{16 * OP * h + 32 * blk}")
        A("  s_waitcnt lgkmcnt(0)")                                    # (V_TR reused)
    A("  s_barrier")
    # wave w: the CTA's heads 4 G w + j (j < 4 G), lane l: bytes 16 l
    A(f"  s_mul_i32 s{S_TMP}, s{S_T}, s{S_ORS}")
    A(f"  s_mul_hi_u32 s{S_TMP + 1}, s{S_T}, s{S_ORS}")
    A(f"  s_add_u32 s{S_BASE}, s{S_OUT}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_OUT + 1}, s{S_TMP + 1}")
    A(f"  s_mul_i32 s{S_TMP}, s{S_W}, {4 * G}")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 10")
    A(f"  s_add_u32 s{S_BASE}, s{S_BASE}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_BASE + 1}, s{S_BASE + 1}, 0")
    A(f"  s_mul_i32 s{S_TMP}, s{S_W}, {4 * G * OP}")
    A(f"  v_lshlrev_b32 v{V_T + 1}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T + 1}")
    for half in range((4 * G + 7) // 8):
        rb = (V_PB, V_CV)[half]
        nj = min(8, 4 * G)
        for j in range(nj):
            A(f"  ds_read_b128 v[{rb + 4 * j}:{rb + 4 * j + 3}], v{V_T} offset:{OP * (8 * half + j)}")
        A("  s_waitcnt lgkmcnt(0)")
        for j in range(nj):
            jj = 8 * half + j
            if push:
                if jj % 4 == 0:                   # 4 heads: one rank (Hr >= 8): its landing slot + (hh % Hr) 1 KB
                    A(f"  s_mul_i32 s{S_TMP}, s{S_W}, {4 * G}")
                    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_HB}")
                    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {jj}")
                    A(f"  s_lshr_b32 s{S_TMP + 1}, s{S_TMP}, {PH.bit_length() - 1}")
                    A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_TMP + 1}, 3")
                    A(f"  s_add_u32 s{S_TMP + 1}, s{S_TMP + 1}, {KAPP.off['cland0']}")
                    A(f"  s_load_dwordx2 s[{S_CD}:{S_CD + 1}], s[0:1], s{S_TMP + 1}")
                    A(f"  s_and_b32 s{S_TMP}, s{S_TMP}, {PH - 1}")
                    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 10")
                    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_CSEQ}")
                    A("  s_waitcnt lgkmcnt(0)")
                    A(f"  s_add_u32 s{S_CD}, s{S_CD}, s{S_TMP}")
                    A(f"  s_addc_u32 s{S_CD + 1}, s{S_CD + 1}, 0")
                for i in range(4):
                    A(f"  v_cmp_eq_u32 vcc, s{S_PT}, v{rb + 4 * j + i}")
                    A(f"  v_cndmask_b32 v{rb + 4 * j + i}, v{rb + 4 * j + i}, v{V_T + 2}, vcc")
                A(f"  global_store_dwordx4 v{V_T + 1}, v[{rb + 4 * j}:{rb + 4 * j + 3}], s[{S_CD}:{S_CD + 1}] "
                  f"offset:{1024 * (jj % 4)} sc1")
                continue
            if jj and jj % 4 == 0:
                A(f"  s_add_u32 s{S_BASE}, s{S_BASE}, 4096")
                A(f"  s_addc_u32 s{S_BASE + 1}, s{S_BASE + 1}, 0")
            if "out" not in KNOCK:
                A(f"  global_store_dwordx4 v{V_T + 1}, v[{rb + 4 * j}:{rb + 4 * j + 3}], s[{S_BASE}:{S_BASE + 1}] "
                  f"offset:{1024 * (jj % 4)}")
    A(".Lexit:")
    A("  s_endpgm")
    return kernel_source(name, c, KAPP if push else KAP if poll else KA, lds=LDS, vgprs=VGPRS, agprs=AGPRS,
                         sgprs=72 if poll else 64, block=256)


_k = {}


def kernel(hs=1, poll=None, push=False, ks=1):
    key = (KNOCK, TH, hs, poll, push, ks)
    if key not in _k:
        nm = f"dsm{hs}" + (f"p{poll[0]}x{poll[1]}" if poll else "") + ("c" if push else "") + (f"s{ks}" if ks > 1 else "")
        _k[key] = Kernel(nm, source(nm, hs, poll, push, ks), KAS if ks > 1 else KAPP if push else KAP if poll else KA)
    return _k[key]


KS_ROWS = 32                          # key splits up to this many rows (scratch sized for it at ks 4)
_scr = {}


def ks_for(rows):
    """key splits a row (off unless DSM_KS: correct and deterministic but slower at 1-16 rows, the per-CTA latency
    chain dominates and the merge costs more than the rounds it saves)"""
    v = os.environ.get("DSM_KS")
    return int(v) if v and rows <= KS_ROWS else 1


def scratch(dev):
    """the split partials, their LSE and the tickets (zeroed once; the tickets reset themselves): allocate outside
    graph capture (glm_dcp builds it with the kernels)"""
    import torch

    if dev not in _scr:
        units = KS_ROWS * 4 * 4
        _scr[dev] = (torch.empty(units * 16 * 512, dtype=torch.float32, device=dev),
                     torch.empty(units * 16, dtype=torch.float32, device=dev),
                     torch.zeros(KS_ROWS * 4, dtype=torch.int32, device=dev))
    return _scr[dev]


def _bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", x))[0]


def forward(q, kv, q_scale, kv_scale, sm_scale, indptr, indices, out, lse=None, hs=None, poll=None, push=None, ks=None):
    """q [R, 64, 576] fp8, kv [slots, 576] fp8 (any view with rows of 576), q_scale / kv_scale f32 tensors of one
    element, indptr int32 [R + 1], indices int32 slots; out bf16 [R, 64, 512] (rows contiguous). Returns lse [R, 64].
    poll = (W, Hr, qland, qflg, R): q is None, read from this rank's dcomm v2 q landing (kernels/dcp/fqp.py).
    push = DComm.push_args() (with poll): O / LSE go to the owner ranks' cb landings (out / lse unwritten; dcomm
    cbr merges)."""
    import math

    import torch

    if poll is not None:
        PW, PH, qland, qflg, R = poll
        assert q is None and PW * PH == H
    else:
        R = q.shape[0]
        assert q.shape[1:] == (H, ROW) and q.stride(2) == 1 and q.stride(1) == ROW and q.element_size() == 1
    dev = out.device
    assert out.shape == (R, H, D) and out.stride(2) == 1 and out.stride(1) == D and out.dtype == torch.bfloat16
    assert indptr.dtype == torch.int32 and indices.dtype == torch.int32 and indptr.numel() >= R + 1
    assert q_scale.dtype == torch.float32 and kv_scale.dtype == torch.float32
    kv2 = kv.view(-1, kv.shape[-1])
    assert kv2.shape[1] == ROW and kv2.stride(1) == 1
    if lse is None:
        lse = torch.empty((R, H), dtype=torch.float32, device=dev)
    assert lse.is_contiguous() and lse.shape == (R, H)
    if R == 0:
        return lse
    hs = hs_for(R) if hs is None else hs
    ks = (ks_for(R) if hs == 4 and poll is None else 1) if ks is None else ks
    grid = 32 * ((R * hs * ks + 31) // 32)
    kw = dict(kv=kv2.data_ptr(), ip=indptr.data_ptr(), idx=indices.data_ptr(), out=out.data_ptr(), lse=lse.data_ptr(),
              qsp=q_scale.data_ptr(), ksp=kv_scale.data_ptr(), rows=R, kv_rs=kv2.stride(0), o_rs=out.stride(0) * 2,
              scale=_bits(sm_scale * math.log2(math.e)), idx_n=max(indices.numel() - 1, 0))
    if ks > 1:
        assert hs == 4 and poll is None and R <= KS_ROWS and ks <= 4
        pb, pl, cnt = scratch(dev)
        kernel(hs, ks=ks)(grid, 256, q=q.data_ptr(), q_rs=q.stride(0), pbuf=pb, plse=pl, cnt=cnt, **kw)
    elif push is not None:
        assert poll is not None
        kernel(hs, (PW, PH), True)(grid, 256, q=0, q_rs=0, qland=qland, qflg=qflg, **push, **kw)
    elif poll is not None:
        kernel(hs, (PW, PH))(grid, 256, q=0, q_rs=0, qland=qland, qflg=qflg, **kw)
    else:
        kernel(hs)(grid, 256, q=q.data_ptr(), q_rs=q.stride(0), **kw)
    return lse
