"""vLLM's `fused_q` for DCP decode steps on dcomm's v2 rows, with the query all-gather's send folded in, gfx950 asm
(parked: not faster than fused_q + qg2, and QREP now covers every decode row count). In place of `fused_q(...)` +
`dcomm.qg` when the attention is dsm in poll mode (dsm.py): the packed fp8 query rows go straight into every rank's
v2 q landing (own rank included) and dsm reads them there, so the gather's launch and its local copy are gone and the
hop overlaps dsm's slot-table load.

CTA b < r: the MQA query of row b (H heads x [ql_nope 512 | q_pe 64] -> fp8 / q_scale, q_pe RoPE'd (interleaved
pairs, vLLM's `_fused_q_kernel` pid 0 / 2)): 16 B units u = t + 256 k (36 a head; units 32-35 the RoPE part), every
payload dword equal to SENT rewritten to 0 (fp8 -0.0 -> +0.0), pushed to land[d] + ((par W + me) MAXR + row) QB + 16 u
for every d with `sc1` stores, then ctr[row] = seq (dcomm's qg2 bookkeeping: dsm reads the parity from it).
CTA r + b (has_indexer): the indexer query of row b, vLLM's pid 1: 32 heads x 128, RoPE on dims 0..63 (interleaved),
per head ue8m0 fp8 (scale = 2^ceil(log2(max(amax, 1e-4) / 448))), weights_out = w x scale x softmax_scale x head_scale.
Thread t: head t / 8, dims 16 (t % 8) .. + 15.

Numerics: RoPE as x1 c - x2 s in fp32 (fma(x1, c, -(x2 s))), quant by x x (1 / q_scale) (q_scale is 1 in the recipe:
exact), saturated RNE fp8 (MODE.FP16_OVFL); max(amax, 1e-4) / 448 by a corrected reciprocal product (the RNE quotient
except at rare ties).
"""

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402
from .dcomm import MAXR, SENT, _al, _nops, _S, _sg  # noqa: E402

INV448 = "0x3b124925"
IH, ID = 32, 128                      # indexer heads, head dim
ROT = 32                              # RoPE pairs (64 dims): q_pe all of it, the indexer's first 64 dims


def ka_for(W):
    lands = [(f"land{d}", "ptr") for d in range(W)]
    return KArgs(("pos", "ptr"), ("qpe", "ptr"), ("ql", "ptr"), ("cs", "ptr"), ("iq", "ptr"), ("ics", "ptr"),
                 ("iw", "ptr"), ("iq8", "ptr"), ("iwo", "ptr"), ("qsp", "ptr"), *lands, ("flg", "ptr"),
                 ("r", "u32"), ("me", "u32"), ("qpe_rs", "u32"), ("qpe_hs", "u32"), ("ql_rs", "u32"),
                 ("ql_hs", "u32"), ("cs_rs", "u32"), ("ics_rs", "u32"), ("iq_rs", "u32"), ("iq_hs", "u32"),
                 ("iw_rs", "u32"), ("smsc", "u32"), ("hsc", "u32"))


def source(W, H, name="fqp", index_only=False):
    """W ranks, H query heads a rank (QB = 576 H bytes a row and rank). index_only (`fqi`): every CTA is the indexer
    part of row b (the MQA part is dbmh.ukq's); kernargs as W = 2 (land0 / flg / qpe / ql / cs unused)"""
    QB = 576 * H
    NU = 36 * H
    KU = (NU + 255) // 256
    ka = ka_for(W)
    S = _S(ka)
    c = []
    A = c.append
    nops = _nops(A)
    sg = lambda n: _sg(ka, n)  # noqa: E731
    me, r_ = sg("me"), sg("r")
    # SGPRs above S's layout's temps: S.n is the first free one
    S_PART, S_POS = S.n, S.n + 1
    S_B0, S_B1, S_B2 = S.n + 2, S.n + 4, S.n + 6           # row bases (pairs)
    S_MV, S_MR, S_MN = S.n + 8, S.n + 10, S.n + 12         # valid / RoPE / ql_nope lanes (pairs)
    S_INV = S.n + 14
    NS = S.n + 15
    assert NS <= 102, NS
    # VGPRs
    V_TID = 0
    VU, VH, VJ, VON, VOR, VCS, VT = 1, 2, 3, 4, 5, 6, 7    # (VT .. VT + 7 temps)
    VK0 = _al(VT + 8)
    PK = 24                                                 # per k: x 8, cos 4, sin 4, out 4, (4 spare)
    VSN = VK0 + PK * KU
    VZ = VSN + 4
    nv = VZ + 1

    # kernargs, the part and the row
    o = 0
    for n in (16, 8, 4, 2, 1):
        while ka.size - o >= 4 * n:
            A(f"  s_load_dword{'x' + str(n) if n > 1 else ''} s[{4 + o // 4}:{4 + o // 4 + n - 1}], s[0:1], {o:#x}"
              if n > 1 else f"  s_load_dword s{4 + o // 4}, s[0:1], {o:#x}")
            o += 4 * n
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_mov_b32 s{S.ROW}, s2")
    A(f"  s_mov_b32 s{S_PART}, 0")
    if index_only:
        A(f"  s_cmp_ge_u32 s{S.ROW}, s{r_}")
        A("  s_cbranch_scc1 .Lexit")
        A(f"  s_mov_b32 s{S_PART}, 1")
    A(f"  s_cmp_ge_u32 s{S.ROW}, s{r_}")
    A(f"  s_cbranch_scc0 {'.Lpart1' if index_only else '.Lpart0'}")
    A(f"  s_sub_u32 s{S.ROW}, s{S.ROW}, s{r_}")
    A(f"  s_mov_b32 s{S_PART}, 1")
    A(".Lpart0:")
    if index_only:
        A(".Lpart1:")
    A(f"  s_lshl_b32 s{S.T}, s{S.ROW}, 3")
    pos = sg("pos")
    A(f"  s_load_dword s{S_POS}, s[{pos}:{pos + 1}], s{S.T}")
    A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")          # saturating fp8 converts
    A(f"  s_cmp_eq_u32 s{S_PART}, 1")
    A("  s_cbranch_scc1 .Lindex")

    def row_base(dst, ptr, rs, row):
        A(f"  s_mul_i32 s{S.T}, s{row}, s{rs}")
        A(f"  s_mul_hi_u32 s{S.T + 1}, s{row}, s{rs}")
        A(f"  s_add_u32 s{dst}, s{ptr}, s{S.T}")
        A(f"  s_addc_u32 s{dst + 1}, s{ptr + 1}, s{S.T + 1}")

    def rope_quant(xb, cb, sb, ob, inv):
        """8 dwords of bf16 pairs at xb (pair i = dword i: x1 lo, x2 hi), cos / sin pairs at cb / sb (8 bf16 each) ->
        16 fp8 at ob (4 dwords), each value x inv (inv None: values already scaled)"""
        t = VT
        for i in range(8):
            cw, hi = cb + i // 2, i % 2
            sw = sb + i // 2
            if hi:
                A(f"  v_and_b32 v{t + 2}, 0xffff0000, v{cw}")
                A(f"  v_and_b32 v{t + 3}, 0xffff0000, v{sw}")
            else:
                A(f"  v_lshlrev_b32 v{t + 2}, 16, v{cw}")
                A(f"  v_lshlrev_b32 v{t + 3}, 16, v{sw}")
            A(f"  v_lshlrev_b32 v{t}, 16, v{xb + i}")
            A(f"  v_and_b32 v{t + 1}, 0xffff0000, v{xb + i}")
            A(f"  v_mul_f32 v{t + 4}, v{t + 1}, v{t + 3}")                  # x2 s
            A(f"  v_mul_f32 v{t + 5}, v{t}, v{t + 3}")                      # x1 s
            A(f"  v_fma_f32 v{t + 4}, v{t}, v{t + 2}, -v{t + 4}")           # r1 = x1 c - x2 s
            A(f"  v_fma_f32 v{t + 5}, v{t + 1}, v{t + 2}, v{t + 5}")        # r2 = x2 c + x1 s
            if inv is not None:
                A(f"  v_mul_f32 v{t + 4}, s{inv}, v{t + 4}")
                A(f"  v_mul_f32 v{t + 5}, s{inv}, v{t + 5}")
            A(f"  v_cvt_pk_fp8_f32 v{ob + i // 2}, v{t + 4}, v{t + 5}" + (" op_sel:[0,0,1]" if hi else ""))

    # ------------------------------------------------------------ part 0: the MQA query, pushed
    A(f"  s_mov_b64 s[{S.FSELF}:{S.FSELF + 1}], s[{sg('flg')}:{sg('flg') + 1}]")
    A(f"  s_lshl_b32 s{S.T}, s{S.ROW}, 2")
    from .dcomm import Geo  # (CTR_OFF / ERR_OFF of the q flags: the same buffer layout as dcomm's)

    geo = Geo(W, H)
    A(f"  s_add_u32 s{S.T}, s{S.T}, {geo.CTR_OFF}")
    A(f"  s_load_dword s{S.SEQ}, s[{S.FSELF}:{S.FSELF + 1}], s{S.T} glc")
    qsp = sg("qsp")
    A(f"  s_load_dword s{S_INV}, s[{qsp}:{qsp + 1}], 0")
    row_base(S_B0, sg("ql"), sg("ql_rs"), S.ROW)
    row_base(S_B1, sg("qpe"), sg("qpe_rs"), S.ROW)
    A("  s_waitcnt lgkmcnt(0)")
    row_base(S_B2, sg("cs"), sg("cs_rs"), S_POS)
    A(f"  s_mov_b32 s{S.T + 4}, {SENT:#x}")
    for i in range(4):
        A(f"  v_mov_b32 v{VSN + i}, s{S.T + 4}")
    A(f"  v_mov_b32 v{VZ}, 0")
    for k in range(KU):
        vk = VK0 + PK * k
        A(f"  v_add_u32 v{VU}, {256 * k}, v{V_TID}")
        A(f"  v_mul_u32_u24 v{VH}, 1821, v{VU}")                         # u / 36 (exact below 2^16 / 1821 x 36)
        A(f"  v_lshrrev_b32 v{VH}, 16, v{VH}")
        A(f"  v_mul_u32_u24 v{VT}, 36, v{VH}")
        A(f"  v_sub_u32 v{VJ}, v{VU}, v{VT}")
        A(f"  s_movk_i32 s{S.T + 5}, {NU}")
        A(f"  v_cmp_gt_u32 s[{S_MV}:{S_MV + 1}], s{S.T + 5}, v{VU}")
        A(f"  v_cmp_le_u32 s[{S_MR}:{S_MR + 1}], 32, v{VJ}")
        A(f"  s_and_b64 s[{S_MR}:{S_MR + 1}], s[{S_MR}:{S_MR + 1}], s[{S_MV}:{S_MV + 1}]")
        A(f"  s_andn2_b64 s[{S_MN}:{S_MN + 1}], s[{S_MV}:{S_MV + 1}], s[{S_MR}:{S_MR + 1}]")
        A(f"  v_mul_lo_u32 v{VON}, s{sg('ql_hs')}, v{VH}")
        A(f"  v_lshl_add_u32 v{VON}, v{VJ}, 5, v{VON}")
        A(f"  v_mul_lo_u32 v{VOR}, s{sg('qpe_hs')}, v{VH}")
        A(f"  v_lshl_add_u32 v{VOR}, v{VJ}, 5, v{VOR}")
        A(f"  v_subrev_u32 v{VOR}, 1024, v{VOR}")
        A(f"  v_lshlrev_b32 v{VCS}, 4, v{VJ}")
        A(f"  v_subrev_u32 v{VCS}, 512, v{VCS}")
        A(f"  s_mov_b64 exec, s[{S_MN}:{S_MN + 1}]")
        A(f"  global_load_dwordx4 v[{vk}:{vk + 3}], v{VON}, s[{S_B0}:{S_B0 + 1}]")
        A(f"  global_load_dwordx4 v[{vk + 4}:{vk + 7}], v{VON}, s[{S_B0}:{S_B0 + 1}] offset:16")
        for i in range(4):
            A(f"  v_mov_b32 v{vk + 8 + i}, 0x3f803f80")                  # cos 1, sin 0: r = x
            A(f"  v_mov_b32 v{vk + 12 + i}, 0")
        A(f"  s_mov_b64 exec, s[{S_MR}:{S_MR + 1}]")
        A(f"  global_load_dwordx4 v[{vk}:{vk + 3}], v{VOR}, s[{S_B1}:{S_B1 + 1}]")
        A(f"  global_load_dwordx4 v[{vk + 4}:{vk + 7}], v{VOR}, s[{S_B1}:{S_B1 + 1}] offset:16")
        A(f"  global_load_dwordx4 v[{vk + 8}:{vk + 11}], v{VCS}, s[{S_B2}:{S_B2 + 1}]")
        A(f"  global_load_dwordx4 v[{vk + 12}:{vk + 15}], v{VCS}, s[{S_B2}:{S_B2 + 1}] offset:{2 * ROT}")
        A("  s_mov_b64 exec, -1")
    # 1 / q_scale (rcp + a Newton step; exact for powers of two), the seq + parity
    A(f"  v_mov_b32 v{VT}, s{S_INV}")
    A(f"  v_rcp_f32 v{VT + 1}, v{VT}")
    nops(1)
    A(f"  v_fma_f32 v{VT + 2}, -v{VT}, v{VT + 1}, 1.0")
    A(f"  v_fma_f32 v{VT + 1}, v{VT + 2}, v{VT + 1}, v{VT + 1}")
    nops(1)
    A(f"  v_readfirstlane_b32 s{S_INV}, v{VT + 1}")
    A(f"  s_add_u32 s{S.SEQ}, s{S.SEQ}, 1")
    A(f"  s_and_b32 s{S.PAR}, s{S.SEQ}, 1")
    A("  s_waitcnt vmcnt(0)")
    for k in range(KU):
        vk = VK0 + PK * k
        rope_quant(vk, vk + 8, vk + 12, vk + 16, S_INV)
        nops(2)
        for i in range(4):
            A(f"  v_cmp_eq_u32 vcc, s{S.T + 4}, v{vk + 16 + i}")
            A(f"  v_cndmask_b32 v{vk + 16 + i}, v{vk + 16 + i}, v{VZ}, vcc")
    # push: every rank's landing [par][me][row], own included (dsm reads every source from its landing)
    A(f"  s_mul_i32 s{S.T + 2}, s{S.PAR}, {W}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{me}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {MAXR}")
    A(f"  s_add_u32 s{S.T + 2}, s{S.T + 2}, s{S.ROW}")
    A(f"  s_mul_i32 s{S.T + 2}, s{S.T + 2}, {QB}")
    for k in range(KU):
        A(f"  v_add_u32 v{VU}, {256 * k}, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VON + k}, 4, v{VU}")                      # (VON .. VON + 2: free by now)
    assert KU <= 3, KU
    for d in range(W):
        land = sg(f"land{d}")
        A(f"  s_add_u32 s{S.X}, s{land}, s{S.T + 2}")
        A(f"  s_addc_u32 s{S.X + 1}, s{land + 1}, 0")
        for k in range(KU):
            vk = VK0 + PK * k
            if 256 * (k + 1) > NU:
                A(f"  v_cmp_gt_u32 vcc, {NU - 256 * k}, v{V_TID}")
                A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
            A(f"  global_store_dwordx4 v{VON + k}, v[{vk + 16}:{vk + 19}], s[{S.X}:{S.X + 1}] sc1")
            if 256 * (k + 1) > NU:
                A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    # ctr[row] = seq (thread 0)
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
    A(f"  v_mov_b32 v{VT}, s{S.SEQ}")
    A(f"  s_lshl_b32 s{S.T}, s{S.ROW}, 2")
    A(f"  s_add_u32 s{S.T}, s{S.T}, {geo.CTR_OFF}")
    A(f"  v_mov_b32 v{VT + 1}, s{S.T}")
    A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S.FSELF}:{S.FSELF + 1}]")
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A("  s_branch .Lexit")

    # ------------------------------------------------------------ part 1: the indexer query (local)
    A(".Lindex:")
    vk = VK0
    VX = VK0 + 16                                           # 16 f32 roped values
    VQ = VX + 16                                            # 4 fp8 dwords
    VA = VQ + 4
    nvi = VA + 4
    row_base(S_B0, sg("iq"), sg("iq_rs"), S.ROW)
    A("  s_waitcnt lgkmcnt(0)")
    row_base(S_B2, sg("ics"), sg("ics_rs"), S_POS)
    A(f"  v_lshrrev_b32 v{VH}, 3, v{V_TID}")                            # head
    A(f"  v_and_b32 v{VJ}, 7, v{V_TID}")                                # dims 16 j ..
    A(f"  v_mul_lo_u32 v{VON}, s{sg('iq_hs')}, v{VH}")
    A(f"  v_lshl_add_u32 v{VON}, v{VJ}, 5, v{VON}")
    A(f"  v_lshlrev_b32 v{VCS}, 4, v{VJ}")
    A(f"  global_load_dwordx4 v[{vk}:{vk + 3}], v{VON}, s[{S_B0}:{S_B0 + 1}]")
    A(f"  global_load_dwordx4 v[{vk + 4}:{vk + 7}], v{VON}, s[{S_B0}:{S_B0 + 1}] offset:16")
    for i in range(4):
        A(f"  v_mov_b32 v{vk + 8 + i}, 0x3f803f80")
        A(f"  v_mov_b32 v{vk + 12 + i}, 0")
    A(f"  v_cmp_gt_u32 vcc, {2 * ROT // 16}, v{VJ}")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
    A(f"  global_load_dwordx4 v[{vk + 8}:{vk + 11}], v{VCS}, s[{S_B2}:{S_B2 + 1}]")
    A(f"  global_load_dwordx4 v[{vk + 12}:{vk + 15}], v{VCS}, s[{S_B2}:{S_B2 + 1}] offset:{2 * ROT}")
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A("  s_waitcnt vmcnt(0)")
    # RoPE in fp32 (rope_quant's math, kept unquantized), amax over the head's 8 lanes
    t = VT
    for i in range(8):
        cw, hi = vk + 8 + i // 2, i % 2
        sw = vk + 12 + i // 2
        if hi:
            A(f"  v_and_b32 v{t + 2}, 0xffff0000, v{cw}")
            A(f"  v_and_b32 v{t + 3}, 0xffff0000, v{sw}")
        else:
            A(f"  v_lshlrev_b32 v{t + 2}, 16, v{cw}")
            A(f"  v_lshlrev_b32 v{t + 3}, 16, v{sw}")
        A(f"  v_lshlrev_b32 v{t}, 16, v{vk + i}")
        A(f"  v_and_b32 v{t + 1}, 0xffff0000, v{vk + i}")
        A(f"  v_mul_f32 v{t + 4}, v{t + 1}, v{t + 3}")
        A(f"  v_mul_f32 v{t + 5}, v{t}, v{t + 3}")
        A(f"  v_fma_f32 v{VX + 2 * i}, v{t}, v{t + 2}, -v{t + 4}")
        A(f"  v_fma_f32 v{VX + 2 * i + 1}, v{t + 1}, v{t + 2}, v{t + 5}")
    A(f"  v_max_f32 v{VA}, |v{VX}|, |v{VX + 1}|")
    for i in range(2, 16):
        A(f"  v_max_f32 v{VA}, v{VA}, |v{VX + i}|")
    for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror"):
        nops(2)
        A(f"  v_max_f32_dpp v{VA}, v{VA}, v{VA} {ctl} row_mask:0xf bank_mask:0xf")
    nops(2)
    # s = RN(max(amax, 1e-4) / 448): q0 = a / 448 by the reciprocal, one residual correction
    A(f"  v_max_f32 v{VA}, 0x38d1b717, v{VA}")                         # 1e-4
    A(f"  v_mul_f32 v{VA + 1}, {INV448}, v{VA}")
    A(f"  v_mov_b32 v{VA + 3}, 0x43e00000")                            # 448
    A(f"  v_fma_f32 v{VA + 2}, -v{VA + 1}, v{VA + 3}, v{VA}")
    A(f"  v_mov_b32 v{VA + 3}, {INV448}")
    A(f"  v_fma_f32 v{VA + 1}, v{VA + 2}, v{VA + 3}, v{VA + 1}")
    # scale = 2^ceil(log2 s): the biased exponent, + 1 unless s is a power of two
    A(f"  v_bfe_u32 v{VA + 2}, v{VA + 1}, 23, 8")
    A(f"  v_and_b32 v{VA + 3}, 0x7fffff, v{VA + 1}")
    A(f"  v_cmp_ne_u32 vcc, 0, v{VA + 3}")
    A(f"  v_addc_co_u32 v{VA + 2}, vcc, 0, v{VA + 2}, vcc")
    A(f"  v_lshlrev_b32 v{VA}, 23, v{VA + 2}")                          # scale
    A(f"  v_sub_u32 v{VA + 2}, 254, v{VA + 2}")
    A(f"  v_lshlrev_b32 v{VA + 1}, 23, v{VA + 2}")                      # 1 / scale (exact)
    for i in range(8):
        A(f"  v_mul_f32 v{VX + 2 * i}, v{VX + 2 * i}, v{VA + 1}")
        A(f"  v_mul_f32 v{VX + 2 * i + 1}, v{VX + 2 * i + 1}, v{VA + 1}")
        A(f"  v_cvt_pk_fp8_f32 v{VQ + i // 2}, v{VX + 2 * i}, v{VX + 2 * i + 1}" + (" op_sel:[0,0,1]" if i % 2 else ""))
    nops(2)
    iq8, iwo, iw = sg("iq8"), sg("iwo"), sg("iw")
    A(f"  s_mul_i32 s{S.T}, s{S.ROW}, {IH * ID}")
    A(f"  s_add_u32 s{S_B1}, s{iq8}, s{S.T}")
    A(f"  s_addc_u32 s{S_B1 + 1}, s{iq8 + 1}, 0")
    A(f"  v_lshlrev_b32 v{VON}, 4, v{V_TID}")
    A(f"  global_store_dwordx4 v{VON}, v[{VQ}:{VQ + 3}], s[{S_B1}:{S_B1 + 1}]")
    # weights (lanes j == 0): w x scale x softmax_scale x head_scale
    A(f"  v_cmp_eq_u32 vcc, 0, v{VJ}")
    A(f"  s_and_saveexec_b64 s[{S.EXEC}:{S.EXEC + 1}], vcc")
    row_base(S_B0, iw, sg("iw_rs"), S.ROW)
    A(f"  v_lshlrev_b32 v{VON}, 1, v{VH}")
    A(f"  global_load_ushort v{VA + 2}, v{VON}, s[{S_B0}:{S_B0 + 1}]")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_lshlrev_b32 v{VA + 2}, 16, v{VA + 2}")
    A(f"  v_mul_f32 v{VA + 2}, v{VA + 2}, v{VA}")
    A(f"  v_mul_f32 v{VA + 2}, s{sg('smsc')}, v{VA + 2}")
    A(f"  v_mul_f32 v{VA + 2}, s{sg('hsc')}, v{VA + 2}")
    A(f"  s_lshl_b32 s{S.T}, s{S.ROW}, {(IH * 4).bit_length() - 1}")
    A(f"  s_add_u32 s{S_B1}, s{iwo}, s{S.T}")
    A(f"  s_addc_u32 s{S_B1 + 1}, s{iwo + 1}, 0")
    A(f"  v_lshlrev_b32 v{VON}, 2, v{VH}")
    A(f"  global_store_dword v{VON}, v{VA + 2}, s[{S_B1}:{S_B1 + 1}]")
    A(f"  s_mov_b64 exec, s[{S.EXEC}:{S.EXEC + 1}]")
    A(".Lexit:")
    A("  s_endpgm")
    return kernel_source(name, c, ka, lds=16, vgprs=max(nv, nvi), agprs=0, sgprs=NS, block=256)


_k = {}


def kernel_fqi():
    if "fqi" not in _k:
        _k["fqi"] = Kernel("fqi", source(2, 8, "fqi", index_only=True), ka_for(2))
    return _k["fqi"]


def fqi(positions, index_q, ics, index_weights, sm_scale, head_scale):
    """vLLM's fused_q indexer part alone: index_q bf16 [r, 32, 128] -> (fp8 [r, 32, 128] with the
    interleaved RoPE on dims 0..63 and a ue8m0 scale per head, weights_out f32 [r, 32] = w x scale x sm x head)"""
    import torch

    from .dcomm import _f32

    r = index_q.shape[0]
    assert index_q.shape[1:] == (IH, ID) and index_q.dtype == torch.bfloat16 and index_q.stride(2) == 1
    assert ics.dtype == torch.bfloat16 and ics.shape[1] == 64 and ics.stride(1) == 1
    assert index_weights.dtype == torch.bfloat16 and index_weights.shape[:2] == (r, IH) and index_weights.stride(1) == 1
    assert positions.dtype == torch.int64 and positions.stride(0) == 1 and positions.shape[0] >= r
    iq8 = torch.empty((r, IH, ID), dtype=torch.float8_e4m3fn, device=index_q.device)
    iwo = torch.empty((r, IH), dtype=torch.float32, device=index_q.device)
    e = 2
    kernel_fqi()(r, 256, pos=positions, qpe=0, ql=0, cs=0, qsp=0, land0=0, land1=0, flg=0, r=r, me=0, qpe_rs=0, qpe_hs=0,
                 ql_rs=0, ql_hs=0, cs_rs=0, iq=index_q, ics=ics, iw=index_weights, iq8=iq8, iwo=iwo,
                 ics_rs=ics.stride(0) * e, iq_rs=index_q.stride(0) * e, iq_hs=index_q.stride(1) * e,
                 iw_rs=index_weights.stride(0) * e, smsc=_f32(sm_scale), hsc=_f32(head_scale))
    return iq8, iwo


def kernel(W, H):
    if (W, H) not in _k:
        _k[(W, H)] = Kernel(f"fqp_w{W}h{H}", source(W, H, f"fqp_w{W}h{H}"), ka_for(W))
    return _k[(W, H)]
