"""o_proj with the all-reduce + residual add + RMSNorm folded in (TP8), gfx950 asm, one launch for 1-16 rows in place
of dgemv's fused-quant GEMV + arn8:

    out, res_out = RMSNorm(res_out) * w, res_out = bf16(bf16(sum_ranks bf16(x W^T)) + res)

bitwise what dgemv.gemm_q + arn8 (ts / ts3) give: the same GEMV (dgemv.source with an epilogue: its bf16 tile kept in
LDS), arn8 ts3's two-shot over 8 B units (4 bf16; SENT 0x80808080 = not landed, readers reset it) with its sums and
its norm code (same lanes, same order):

- push: CTA b (32 columns = 8 units of slice d = b / 24) sends its tile's units of every row to rank d's landing1
  [par][me][row][slice unit] (its own rank too); wave 0 alone, lane l: unit l % 8 of rows l / 8 and l / 8 + 8 (two
  waves on rows 0-7 / 8-15 lost pushes now and then, never explained);
- owner (d == me): CTA b polls the 8 sources' units of its columns, sums them in rank order (fp32), rounds, adds the
  residual, rounds (= res_out) and sends the result to every rank's landing2 [par][row][unit] (a <= 8-row path and
  a 9-16-row one);
- norm: CTA r < M polls row r of its landing2 (waves 0-3: arn8 ts3's lanes, units t + 256 k), norms it with ts3's
  code, stores out / res_out.

The epilogue's setup (its kernargs, the seq, the landing pointers) is issued in the GEMV's prologue (dgemv.source
`epi.pre` / `pre2`): done in the epilogue it put ~2 µs between a CTA's GEMV end and its push (in-kernel stamps,
DGAR_TRACE). Seq per CTA (ctr[b]: every rank launches the same 192 CTAs every call), landing slots by its parity.
Reuse safety as arn8's: a rank's next push into a slot comes after its previous launch ended, which waited for every
owner's result of that call, which each owner sent after reading its landing1 slots. Every CTA must be resident at
once (norm CTAs poll the owners of their own grid): 192 CTAs of 512 threads, one a CU.

    g = DGAR(rank, cpu_group)                         # once per process, outside graph capture (IPC buffers)
    out, res_out = g(x, w, ws, res, nw, eps)          # x bf16 [M, 2048] (M <= 16), w fp8 [6144, 2048], ws f32 blocks
"""

import ctypes
import os

from ...asm.kmod import KArgs, Kernel
from ..linear import dgemv
from .arn import f32, ipc_alloc
from .arn8 import H, SENT

W = 8
MAXR = 16
U3 = 2 * H // 8                                  # 1536 units a row
SL3 = U3 // W                                    # 192 a slice
NCTA = H // 32                                   # 192 (dgemv NT 2: 32 columns a CTA)
CPS = NCTA // W                                  # 24 CTAs a slice
L1 = 0                                           # [par][src][row][SL3][8 B]
L2 = L1 + 2 * W * MAXR * SL3 * 8                 # [par][row][U3][8 B]
LAND = L2 + 2 * MAXR * U3 * 8
CTR_OFF, ERR_OFF = 0, NCTA * 4                   # own flags: ctr [NCTA], err [NCTA]
FLAGB = 2 * NCTA * 4
# GLM_POLLS 0: wait for peers forever (NCCL-style); n: give up after n polls (err[row] set, the row wrong)
POLLS = int(os.environ.get("GLM_POLLS", os.environ.get("DCOMM_POLLS", "0")))
KNOCK = frozenset(x for x in os.environ.get("DGAR_KNOCK", "").split(",") if x)   # timing only: ar (GEMV + staging),
#                                                                                   norm (no norm stage)
SLEEP = int(os.environ.get("DGAR_SLEEP", "0"))   # s_sleep in the polls
KA = KArgs(*dgemv.KA.args, ("res", "ptr"), ("nw", "ptr"), ("rout", "ptr"), *[(f"land{d}", "ptr") for d in range(W)],
           ("flg", "ptr"), ("me", "u32"), ("eps", "u32"), ("trc", "ptr"))
assert KA.off["res"] == 56 and KA.off["me"] == 152 and KA.off["trc"] == 160 and KA.size == 168
TRACE = os.environ.get("DGAR_TRACE") == "1"      # timing only: s_memrealtime per CTA at the stage edges -> trc[b][8]


class _Epi:
    """the epilogue for dgemv.source: push, owner sum, norm (s[40:65] = the kernargs from res on)"""

    ka, lds, vgprs, sgprs = KA, MAXR * 64, 112, 102          # (lds: the staged tile [16 rows][64 B])

    def __init__(self, name):
        self.name = name

    def pre(self, A):
        A("  s_load_dwordx16 s[40:55], s[0:1], 0x38")
        A("  s_load_dwordx8 s[56:63], s[0:1], 0x78")
        A("  s_load_dwordx2 s[64:65], s[0:1], 0x98")

    def pre2(self, A):
        # (after dgemv's first lgkmcnt(0)): this CTA's seq (ctr[b], glc: the previous launch's vector store), own
        # landing, the slice owner's landing: ready long before the GEMV ends
        A("  s_lshl_b32 s76, s2, 2")
        A("  s_load_dword s67, s[62:63], s76 glc")
        for d in range(W):
            A(f"  s_cmp_eq_u32 s64, {d}")
            A(f"  s_cselect_b64 s[72:73], s[{46 + 2 * d}:{47 + 2 * d}], s[72:73]")
        A("  s_mul_i32 s69, s2, 2731")
        A("  s_lshr_b32 s69, s69, 16")
        for d in range(W):
            A(f"  s_cmp_eq_u32 s69, {d}")
            A(f"  s_cselect_b64 s[92:93], s[{46 + 2 * d}:{47 + 2 * d}], s[92:93]")

    def emit(self, A, ctx):
        STG, nops = ctx["stg"], ctx["nops"]
        assert ctx["nt"] == 2
        S_RES, S_NW, S_ROUT, S_LAND, S_FLG, S_ME, S_EPS = 40, 42, 44, [46 + 2 * d for d in range(W)], 62, 64, 65
        S_OUT, S_M = dgemv.S_OUT, dgemv.S_M
        S_B, S_SEQ, S_PAR, S_D, S_WV = 66, 67, 68, 69, 70
        S_LSELF, S_X, S_T, S_EX, S_POLL, S_ACC, S_SR, S_DP = 72, 74, 76, 84, 86, 88, 90, 92
        V_TID = 0
        VO = 2                                    # 6 unit offsets (norm)
        VP, VR, VW, VL = 8, 20, 32, 44            # 12 each: out, res_out, weight, landed (norm)
        VS8 = 56                                  # 16: the owner's 8 pieces
        VA = 72                                   # 24 f32
        VT = 96                                   # 8 temps
        VSN, VZ = 104, 106
        if "ar" in KNOCK:
            A("  s_endpgm")
            return
        # (kernargs s[40:65], S_SEQ, S_LSELF, S_D, S_DP: loaded / set in pre / pre2, during the GEMV)
        S_TRC = 96                                # (trace: 96..99 = ptr, stamp)

        def stamp(i):
            if not TRACE:
                return
            A("  s_memrealtime s[98:99]")
            A("  s_waitcnt lgkmcnt(0)")
            A(f"  s_mul_i32 s{S_TRC + 2 - 2}, s2, 64")                    # (s96: offset b 64 + 8 i)
            A(f"  s_add_u32 s96, s96, {8 * i}")
            A("  s_load_dwordx2 s[100:101], s[0:1], 0xa0")
            A("  s_waitcnt lgkmcnt(0)")
            A("  s_store_dwordx2 s[98:99], s[100:101], s96 glc")
            A("  s_waitcnt lgkmcnt(0)")

        self.stamp = stamp
        stamp(0)
        A(f"  s_mov_b32 s{S_B}, s2")
        A(f"  v_readfirstlane_b32 s{S_WV}, v{V_TID}")
        A(f"  s_lshr_b32 s{S_WV}, s{S_WV}, 6")
        A(f"  s_mov_b32 s{S_SR}, {SENT:#x}")
        A(f"  v_mov_b32 v{VSN}, s{S_SR}")
        A(f"  v_mov_b32 v{VSN + 1}, s{S_SR}")
        A(f"  v_mov_b32 v{VZ}, 0")
        # (pre2: the slice d = b / 24 ((b 2731) >> 16, exact for b < 192) in S_D, its owner's landing in S_DP)
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  s_add_u32 s{S_SEQ}, s{S_SEQ}, 1")
        A(f"  s_and_b32 s{S_PAR}, s{S_SEQ}, 1")
        # wave 0, lane l: unit j = l % 8 of the CTA's 8 for rows ra = l / 8 and rb = ra + 8 (masks S_EX / S_EXB);
        # VT + 3 / VT + 7: landing1 offsets (row 192 8 + 8 (8 b - 192 d + j)); VT + 6 / VO: residual = landing2 offsets
        S_EXB = 94
        A(f"  s_cmp_ge_u32 s{S_WV}, 1")
        A("  s_cbranch_scc1 .Lpushed")
        stamp(1)
        A(f"  v_lshrrev_b32 v{VT + 1}, 3, v{V_TID}")
        A(f"  v_and_b32 v{VT + 2}, 7, v{V_TID}")
        A(f"  s_mul_i32 s{S_T}, s{S_D}, {SL3}")
        A(f"  s_lshl_b32 s{S_T + 1}, s{S_B}, 3")
        A(f"  s_sub_u32 s{S_T + 1}, s{S_T + 1}, s{S_T}")                 # 8 b - 192 d
        A(f"  v_add_u32 v{VT + 3}, s{S_T + 1}, v{VT + 2}")
        A(f"  v_lshlrev_b32 v{VT + 3}, 3, v{VT + 3}")
        A(f"  v_mul_u32_u24 v{VT + 4}, {SL3 * 8}, v{VT + 1}")
        A(f"  v_add_u32 v{VT + 3}, v{VT + 3}, v{VT + 4}")
        A(f"  v_add_u32 v{VT + 7}, {8 * SL3 * 8}, v{VT + 3}")
        A(f"  v_cmp_gt_u32 s[{S_EX}:{S_EX + 1}], s{S_M}, v{VT + 1}")
        A(f"  v_add_u32 v{VT + 4}, 8, v{VT + 1}")
        A(f"  v_cmp_gt_u32 s[{S_EXB}:{S_EXB + 1}], s{S_M}, v{VT + 4}")
        # push: tile rows ra / rb -> landing1 of rank d [par][me][row][unit]
        A(f"  v_lshlrev_b32 v{VT + 5}, 6, v{VT + 1}")
        A(f"  v_lshl_add_u32 v{VT + 5}, v{VT + 2}, 3, v{VT + 5}")
        A(f"  s_mov_b64 exec, s[{S_EX}:{S_EX + 1}]")
        A(f"  ds_read_b64 v[{VP}:{VP + 1}], v{VT + 5} offset:{STG}")
        A(f"  s_mov_b64 exec, s[{S_EXB}:{S_EXB + 1}]")
        A(f"  ds_read_b64 v[{VP + 2}:{VP + 3}], v{VT + 5} offset:{STG + 8 * 64}")
        A("  s_mov_b64 exec, -1")
        A(f"  s_mul_i32 s{S_T}, s{S_PAR}, {W}")
        A(f"  s_add_u32 s{S_T}, s{S_T}, s{S_ME}")
        A(f"  s_mul_i32 s{S_T}, s{S_T}, {MAXR * SL3 * 8}")
        A(f"  s_add_u32 s{S_X}, s{S_DP}, s{S_T}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_DP + 1}, 0")
        A("  s_waitcnt lgkmcnt(0)")
        for x in range(VP, VP + 4):
            A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{x}")
            A(f"  v_cndmask_b32 v{x}, v{x}, v{VZ}, vcc")
        A(f"  s_mov_b64 exec, s[{S_EX}:{S_EX + 1}]")
        A(f"  global_store_dwordx2 v{VT + 3}, v[{VP}:{VP + 1}], s[{S_X}:{S_X + 1}] sc1")
        A(f"  s_mov_b64 exec, s[{S_EXB}:{S_EXB + 1}]")
        A(f"  global_store_dwordx2 v{VT + 7}, v[{VP + 2}:{VP + 3}], s[{S_X}:{S_X + 1}] sc1")
        A("  s_mov_b64 exec, -1")
        stamp(2)
        def owner(two):
            x_ = 'B' if two else 'A'
            # owner: poll the 8 sources' pieces of both rows, sum in rank order, + residual, push to every landing2
            A(f"  s_cmp_eq_u32 s{S_D}, s{S_ME}")
            A("  s_cbranch_scc0 .Lpushed")
            A(f"  s_or_b64 s[{S_T + 6}:{S_T + 7}], s[{S_EX}:{S_EX + 1}], s[{S_EXB}:{S_EXB + 1}]")
            A(f"  s_cmp_eq_u64 s[{S_T + 6}:{S_T + 7}], 0")
            A("  s_cbranch_scc1 .Lpushed")
            A(f"  v_mul_u32_u24 v{VT + 6}, {2 * H}, v{VT + 1}")
            A(f"  s_lshl_b32 s{S_T}, s{S_B}, 6")
            A(f"  v_add_u32 v{VT + 6}, s{S_T}, v{VT + 6}")
            A(f"  v_lshl_add_u32 v{VT + 6}, v{VT + 2}, 3, v{VT + 6}")
            A(f"  v_add_u32 v{VO}, {8 * 2 * H}, v{VT + 6}")
            A(f"  s_mov_b64 exec, s[{S_EX}:{S_EX + 1}]")
            A(f"  global_load_dwordx2 v[{VR}:{VR + 1}], v{VT + 6}, s[{S_RES}:{S_RES + 1}]")
            A(f"  s_mov_b64 exec, s[{S_EXB}:{S_EXB + 1}]")
            A(f"  global_load_dwordx2 v[{VR + 2}:{VR + 3}], v{VO}, s[{S_RES}:{S_RES + 1}]")
            A("  s_mov_b64 exec, -1")
            VSA, VSB = VS8, VA                                     # 16 + 16: the 8 sources' pieces of rows ra / rb
            for x in range(VSA, VSA + 16):
                A(f"  v_mov_b32 v{x}, 0")
            for x in (range(VSB, VSB + 16) if two else ()):
                A(f"  v_mov_b32 v{x}, 0")
            A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W * MAXR * SL3 * 8}")       # landing1 [par][0]
            A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
            A(f".Lpo{x_}:")
            for regs, off, ex in ((VSA, VT + 3, S_EX), (VSB, VT + 7, S_EXB))[:2 if two else 1]:
                A(f"  s_mov_b64 exec, s[{ex}:{ex + 1}]")
                A(f"  s_mov_b32 s{S_T + 4}, s{S_T + 2}")
                for src in range(W):
                    A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 4}")
                    A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
                    A(f"  global_load_dwordx2 v[{regs + 2 * src}:{regs + 2 * src + 1}], v{off}, s[{S_X}:{S_X + 1}] sc1")
                    A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXR * SL3 * 8}")
            A("  s_mov_b64 exec, -1")
            A("  s_waitcnt vmcnt(0)")
            A(f"  s_mov_b64 s[{S_ACC}:{S_ACC + 1}], 0")
            for x in list(range(VSA, VSA + 16)) + (list(range(VSB, VSB + 16)) if two else []):
                A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{x}")
                A(f"  s_or_b64 s[{S_ACC}:{S_ACC + 1}], s[{S_ACC}:{S_ACC + 1}], vcc")
            A(f"  s_cmp_eq_u64 s[{S_ACC}:{S_ACC + 1}], 0")
            A(f"  s_cbranch_scc1 .Lgo{x_}")
            if POLLS:
                A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
                A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
                A(f"  s_cbranch_scc1 .Lto{x_}")
            A(f"  s_sleep {SLEEP}")
            A(f"  s_branch .Lpo{x_}")
            A(f".Lto{x_}:")
            self._err(A, S_B, S_SEQ, S_FLG, 96, VW + 5 - 6, V_TID)        # (temps VW + 5 / + 6: VT + 6 / + 7 are live)
            A(f".Lgo{x_}:")
            stamp(3)
            for off, ex in ((VT + 3, S_EX), (VT + 7, S_EXB))[:2 if two else 1]:
                A(f"  s_mov_b64 exec, s[{ex}:{ex + 1}]")
                A(f"  s_mov_b32 s{S_T + 4}, s{S_T + 2}")
                for src in range(W):
                    A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 4}")
                    A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
                    A(f"  global_store_dwordx2 v{off}, v[{VSN}:{VSN + 1}], s[{S_X}:{S_X + 1}] sc0 sc1")
                    A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXR * SL3 * 8}")
            A("  s_mov_b64 exec, -1")
            lo, hi, ta, tb, tc = VW, VW + 1, VW + 2, VW + 3, VW + 4      # (VW: free until the norm)
            for regs, rr in ((VSA, VR), (VSB, VR + 2))[:2 if two else 1]:
                for j in range(2):                    # arn8 ts3's owner arithmetic
                    for src in range(W):
                        x = regs + 2 * src + j
                        A(f"  v_lshlrev_b32 v{ta}, 16, v{x}")
                        A(f"  v_and_b32 v{tb}, 0xffff0000, v{x}")
                        if src == 0:
                            A(f"  v_mov_b32 v{lo}, v{ta}")
                            A(f"  v_mov_b32 v{hi}, v{tb}")
                        else:
                            A(f"  v_add_f32 v{lo}, v{lo}, v{ta}")
                            A(f"  v_add_f32 v{hi}, v{hi}, v{tb}")
                    r = rr + j
                    A(f"  v_cvt_pk_bf16_f32 v{tc}, v{lo}, v{hi}")
                    A(f"  v_lshlrev_b32 v{lo}, 16, v{tc}")
                    A(f"  v_and_b32 v{hi}, 0xffff0000, v{tc}")
                    A(f"  v_lshlrev_b32 v{ta}, 16, v{r}")
                    A(f"  v_and_b32 v{tb}, 0xffff0000, v{r}")
                    A(f"  v_add_f32 v{lo}, v{lo}, v{ta}")
                    A(f"  v_add_f32 v{hi}, v{hi}, v{tb}")
                    A(f"  v_cvt_pk_bf16_f32 v{r}, v{lo}, v{hi}")
                    A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{r}")
                    A(f"  v_cndmask_b32 v{r}, v{r}, v{VZ}, vcc")
            A(f"  s_mul_i32 s{S_T + 5}, s{S_PAR}, {MAXR * U3 * 8}")
            A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, {L2}")
            for d in range(W):
                A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 5}")
                A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
                A(f"  s_mov_b64 exec, s[{S_EX}:{S_EX + 1}]")
                A(f"  global_store_dwordx2 v{VT + 6}, v[{VR}:{VR + 1}], s[{S_X}:{S_X + 1}] sc1")
                if two:
                    A(f"  s_mov_b64 exec, s[{S_EXB}:{S_EXB + 1}]")
                    A(f"  global_store_dwordx2 v{VO}, v[{VR + 2}:{VR + 3}], s[{S_X}:{S_X + 1}] sc1")
            A("  s_mov_b64 exec, -1")

        A(f"  s_cmp_eq_u32 s{S_D}, s{S_ME}")
        A("  s_cbranch_scc0 .Lpushed")
        A(f"  s_cmp_gt_u32 s{S_M}, 8")
        A("  s_cbranch_scc1 .LownB")
        owner(False)
        A("  s_branch .Lpushed")
        A(".LownB:")
        owner(True)
        A(".Lpushed:")
        A("  s_waitcnt vmcnt(0)")
        # norm: CTA b < M takes row b (waves 0-3: arn8 ts3's lanes; waves 4-7 only step through its barrier)
        if "norm" in KNOCK:
            A("  s_branch .Lctr")
        A(f"  s_cmp_ge_u32 s{S_B}, s{S_M}")
        A("  s_cbranch_scc1 .Lctr")
        A(f"  s_cmp_ge_u32 s{S_WV}, 4")
        A("  s_cbranch_scc1 .Lspare")
        for k in range(6):
            A(f"  v_add_u32 v{VT}, {256 * k}, v{V_TID}")
            A(f"  v_lshlrev_b32 v{VO + k}, 3, v{VT}")
        A(f"  s_mul_i32 s{S_T + 1}, s{S_B}, {2 * H}")
        A(f"  s_add_u32 s{S_X}, s{S_NW}, 0")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_NW + 1}, 0")
        for k in range(6):
            A(f"  global_load_dwordx2 v[{VW + 2 * k}:{VW + 2 * k + 1}], v{VO + k}, s[{S_X}:{S_X + 1}]")
        A(f"  s_mul_i32 s{S_T + 5}, s{S_PAR}, {MAXR * U3 * 8}")
        A(f"  s_mul_i32 s{S_T + 4}, s{S_B}, {U3 * 8}")
        A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, s{S_T + 4}")
        A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, {L2}")
        A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 5}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        A(".Lp2:")
        for k in range(6):
            A(f"  global_load_dwordx2 v[{VL + 2 * k}:{VL + 2 * k + 1}], v{VO + k}, s[{S_X}:{S_X + 1}] sc1")
        A("  s_waitcnt vmcnt(0)")
        A(f"  s_mov_b64 s[{S_ACC}:{S_ACC + 1}], 0")
        for x in range(VL, VL + 12):
            A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{x}")
            A(f"  s_or_b64 s[{S_ACC}:{S_ACC + 1}], s[{S_ACC}:{S_ACC + 1}], vcc")
        A(f"  s_cmp_eq_u64 s[{S_ACC}:{S_ACC + 1}], 0")
        A("  s_cbranch_scc1 .Lg2")
        if POLLS:
            A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
            A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
            A("  s_cbranch_scc1 .Lt2")
        A(f"  s_sleep {SLEEP}")
        A("  s_branch .Lp2")
        A(".Lt2:")
        self._err(A, S_B, S_SEQ, S_FLG, 94, VT, V_TID)
        A(".Lg2:")
        stamp(4)
        for k in range(6):
            A(f"  global_store_dwordx2 v{VO + k}, v[{VSN}:{VSN + 1}], s[{S_X}:{S_X + 1}] sc0 sc1")
        for k in range(6):
            for j in range(2):
                lo, hi = VA + 4 * k + 2 * j, VA + 4 * k + 2 * j + 1
                A(f"  v_mov_b32 v{VR + 2 * k + j}, v{VL + 2 * k + j}")
                A(f"  v_lshlrev_b32 v{lo}, 16, v{VL + 2 * k + j}")
                A(f"  v_and_b32 v{hi}, 0xffff0000, v{VL + 2 * k + j}")
        # arn8 ts3's RMSNorm (same lanes, same order)
        ss, y = VT + 4, VT + 5
        A(f"  v_mul_f32 v{ss}, v{VA}, v{VA}")
        for i in range(1, 24):
            A(f"  v_fmac_f32 v{ss}, v{VA + i}, v{VA + i}")
        for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_ror:4", "row_ror:8"):
            A(f"  v_mov_b32 v{y}, v{ss}")
            nops(2)
            A(f"  v_add_f32_dpp v{ss}, v{y}, v{ss} {ctl} row_mask:0xf bank_mask:0xf")
        for sw in ("v_permlane32_swap_b32", "v_permlane16_swap_b32"):
            A(f"  v_mov_b32 v{y}, v{ss}")
            nops(2)
            A(f"  {sw} v{ss}, v{y}")
            nops(4)
            A(f"  v_add_f32 v{ss}, v{ss}, v{y}")
        A(f"  s_lshl_b32 s{S_T}, s{S_WV}, 2")
        A(f"  v_mov_b32 v{VT}, s{S_T}")
        A(f"  ds_write_b32 v{VT}, v{ss}")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_barrier")
        A(f"  v_mov_b32 v{VT}, 0")
        A(f"  ds_read_b128 v[{VT}:{VT + 3}], v{VT}")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_add_f32 v{ss}, v{VT}, v{VT + 1}")
        A(f"  v_add_f32 v{ss}, v{ss}, v{VT + 2}")
        A(f"  v_add_f32 v{ss}, v{ss}, v{VT + 3}")
        A(f"  v_mul_f32 v{ss}, {f32(1.0 / H):#x}, v{ss}")
        A(f"  v_add_f32 v{ss}, s{S_EPS}, v{ss}")
        A(f"  v_rsq_f32 v{ss}, v{ss}")
        A("  s_nop 0")
        for k in range(6):
            for j in range(2):
                lo, hi = VA + 4 * k + 2 * j, VA + 4 * k + 2 * j + 1
                wv = VW + 2 * k + j
                A(f"  v_mul_f32 v{lo}, v{lo}, v{ss}")
                A(f"  v_mul_f32 v{hi}, v{hi}, v{ss}")
                A(f"  v_lshlrev_b32 v{VT}, 16, v{wv}")
                A(f"  v_and_b32 v{VT + 1}, 0xffff0000, v{wv}")
                A(f"  v_mul_f32 v{lo}, v{lo}, v{VT}")
                A(f"  v_mul_f32 v{hi}, v{hi}, v{VT + 1}")
                A(f"  v_cvt_pk_bf16_f32 v{VP + 2 * k + j}, v{lo}, v{hi}")
        for base, src_ in ((S_OUT, VP), (S_ROUT, VR)):
            A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
            A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
            for k in range(6):
                A(f"  global_store_dwordx2 v{VO + k}, v[{src_ + 2 * k}:{src_ + 2 * k + 1}], s[{S_X}:{S_X + 1}]")
        A("  s_branch .Lctr")
        A(".Lspare:")
        A("  s_barrier")
        A(".Lctr:")
        stamp(5)
        A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
        A(f"  s_and_saveexec_b64 s[{S_T + 6}:{S_T + 7}], vcc")
        A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
        A(f"  s_lshl_b32 s{S_T}, s{S_B}, 2")
        A(f"  v_mov_b32 v{VT + 1}, s{S_T}")
        A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S_FLG}:{S_FLG + 1}] offset:{CTR_OFF}")
        A(f"  s_mov_b64 exec, s[{S_T + 6}:{S_T + 7}]")
        A("  s_endpgm")

    @staticmethod
    def _err(A, S_B, S_SEQ, S_FLG, S_EX2, VT, V_TID):
        """a poll gave up: err[b] = seq (one lane), then on with what landed"""
        A(f"  s_mov_b64 s[{S_EX2}:{S_EX2 + 1}], exec")
        A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
        A("  s_and_b64 exec, exec, vcc")
        A(f"  s_lshl_b32 s{S_EX2 + 2}, s{S_B}, 2")
        A(f"  s_add_u32 s{S_EX2 + 2}, s{S_EX2 + 2}, {ERR_OFF}")
        A(f"  v_mov_b32 v{VT + 7}, s{S_EX2 + 2}")
        A(f"  v_mov_b32 v{VT + 6}, s{S_SEQ}")
        A(f"  global_store_dword v{VT + 7}, v{VT + 6}, s[{S_FLG}:{S_FLG + 1}]")
        A(f"  s_mov_b64 exec, s[{S_EX2}:{S_EX2 + 1}]")


KBS = 2048 // 128 // dgemv.NW


def source(name="dgar_w8"):
    return dgemv.source(KBS, 1, 2, name=name, q=True, epi=_Epi(name))


class DGAR:
    def __init__(self, rank, cpu_group):
        import torch

        from .arn import _hip

        self.rank = rank
        every = ipc_alloc(dict(land=LAND, flags=FLAGB), rank, cpu_group, W,
                          uncached=("land",) if os.environ.get("DGAR_UC", "1") == "1" else ())
        _hip().hipMemset(ctypes.c_void_p(every["land"][rank]), 0x80, LAND)
        torch.cuda.synchronize()
        torch.distributed.barrier(group=cpu_group)
        self.land = [every["land"][d] for d in range(W)]
        self.flags = every["flags"][rank]
        self.k = Kernel("dgar_w8", source(), KA)
        self.trc = torch.zeros(NCTA * 8, dtype=torch.int64, device="cuda")
        torch.cuda.synchronize()

    @staticmethod
    def supported(M, N, K):
        return 1 <= M <= MAXR and N == H and K == 2048

    def __call__(self, x, w, ws, res, nw, eps, out=None, res_out=None):
        import torch

        M, K = x.shape
        assert self.supported(M, w.shape[0], K) and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert w.stride(1) == 1 and ws.is_contiguous() and res.is_contiguous() and res.shape == (M, H)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device) if out is None else out
        res_out = torch.empty_like(res) if res_out is None else res_out
        self.k(NCTA, 64 * dgemv.NW, x=x, xs=ws, w=w, ws=ws, out=out, m=M, n=H, kb=K // 128, wpitch=w.stride(0),
               res=res, nw=nw, rout=res_out, flg=self.flags, me=self.rank, eps=f32(eps), trc=self.trc,
               **{f"land{d}": self.land[d] for d in range(W)})
        return out, res_out

    def errors(self):
        import torch

        from .arn import _hip

        f = torch.empty(FLAGB // 4, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        _hip().hipMemcpy(ctypes.c_void_p(f.data_ptr()), ctypes.c_void_p(self.flags), FLAGB, 3)
        return int((f[ERR_OFF // 4:] != 0).sum())
