"""W_UK over all heads, GEMM-shaped (DCP's QREP steps of 257-512 rows), gfx950 asm: dbmh.ukq's job (the fp8 attention
query [M, N, 576] = [ql_nope / q_scale | RoPE(q_pe) / q_scale], vLLM's fused_q MQA part folded in) shaped for many
rows, where dbmh's loop (32 W rows a wave, all tokens DMA'd before the first MFMA, dword stores) is latency-bound
(at 384 rows 23 µs vs 17.5 here; at <= 256 rows the two tie, dbmh runs there).

    ql[m, h, l] = sum_p q[m, h, p] W_UK[l, h, p]        p < 192, l < 512

CTA = (head h, 128 columns n, token group g of 64 gch): b = (4 g + n) N + h (a head's CTAs on one XCD: b % 8 = h %
8). Wave w =
(columns 64 (w & 1) .., token blocks of parity w >> 1): its 64 W rows x 192 p live in 96 VGPRs (loaded once, MFMA A
layout, lane group g = lane / 16 the K run 48 g .. + 47, step j its 16 B chunk j: dbmh's sums), so a wave reads only q
from LDS, half dbmh's LDS bytes per output. q goes to LDS in 64-token chunks by direct-to-LDS loads (2 rows of 384 B
an instruction at a 400 B pitch, dbmh's trick), double-buffered: chunk c + 2 is issued once every wave is past chunk
c. Chunk c = token blocks 2 c, 2 c + 1 of 32; the wave pair w >> 1 takes one each (all 4 SIMDs busy from one chunk
on). A block: 6 K steps x 8 `v_mfma_f32_16x16x32_bf16` (4 column x 2 token tiles), the next step's q read while they
run; epilogue: bf16 round (as vLLM's ql_nope), / q_scale, saturated fp8, through a wave-private LDS tile (no barrier)
to 16 B a lane, a token's 64 B by 4 lanes. Rows past M: the q DMA clamps them to row M - 1 and so do the stores (the
same bytes again), so every wave issues the same memory instructions and each vmcnt is static: the code is unrolled
per chunk count (1-4). CTA n also does the RoPE + fp8 of q_pe for tokens 64 n .. + 63 (4 threads a token, loads issued
first, cos / sin once the positions are in).
"""

import os

from ...asm.kmod import Kernel, kernel_source
from .dbmh import KAQ

GCH = int(os.environ.get("DBG_GCH", "0"))        # chunks a CTA (token group 64 GCH; 0: by M, see ukq)
KNOCK = frozenset(x for x in os.environ.get("DBG_KNOCK", "").split(",") if x)   # timing only: mfma, store, lds, rope,
# empty (exit after the kernargs)
P, L, ROW = 192, 512, 384
PITCH = 400
CH = 64                                          # tokens a chunk (two blocks of 32)
QBUF = CH * PITCH                                # 25 600 a buffer
STG = 2 * QBUF                                   # wave-private [32 tokens][64 B] output tiles
LDS = STG + 4 * 2048                             # 59 392
MAXM = 512

# SGPRs: kernargs s[4:27] (KAQ: x w ws out | m x_rs x_hs w_rs w_hs o_rs o_hs ws_rs | pos cs qsp | cs_rs)
S_X, S_W, S_OUT = 4, 6, 10
S_M, S_XRS, S_XHS, S_WRS, S_WHS, S_ORS, S_OHS = 12, 13, 14, 15, 16, 17, 18
S_POS, S_CS, S_QSP, S_CSRS = 20, 22, 24, 26
S_WAVE, S_H, S_N, S_INV, S_M1, S_GR = 28, 29, 30, 31, 32, 33
S_XB, S_WB, S_OB = 34, 36, 38                    # the head's bases (pairs)
S_TMP = 40                                       # 40..47
S_EX = 48                                        # pair: the DMA lanes
NSG = 52
# VGPRs
V_TID, V_L, V_L16, V_G = 0, 1, 2, 3
V_T = 4                                          # 4..11 temps
V_BB, V_PR, V_CH, V_ST = 12, 13, 14, 15          # q read base; DMA pair row / chunk bytes; staging write base
V_ACC = 16                                       # 4 column x 2 token tiles x 4
VW = 48                                          # 4 column tiles x 6 K steps x 4: 96
V_OP = 144                                       # 2 x (2 token tiles x 4)
V_DMA = 160                                      # a VGPR per DMA instruction of a chunk (8)
VXP, VCS, VO8, VPOS, VTK = 168, 176, 184, 188, 189
V_SR, V_CB, V_SD = 190, 191, 192                 # staging read base, store column bytes, staged data (8)
V_G96 = 200                                      # 96 g: the lane group's K run in bytes
NV = 201


def source(N=64, gch=2, name=None):
    name = name or f"dbg_ukq_n{N}_g{gch}" + ("_k" + "_".join(sorted(KNOCK)) if KNOCK else "")
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    A("  s_load_dwordx16 s[4:19], s[0:1], 0")
    A("  s_load_dwordx8 s[20:27], s[0:1], 64")
    A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")      # saturating fp8 converts
    A(f"  v_and_b32 v{V_L}, 63, v{V_TID}")
    A(f"  v_and_b32 v{V_L16}, 15, v{V_L}")
    A(f"  v_lshrrev_b32 v{V_G}, 4, v{V_L}")
    A(f"  v_mul_u32_u24 v{V_G96}, 96, v{V_G}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    lg = N.bit_length() - 1
    A(f"  s_and_b32 s{S_H}, s2, {N - 1}")
    A(f"  s_lshr_b32 s{S_N}, s2, {lg}")
    A(f"  s_and_b32 s{S_N}, s{S_N}, 3")
    A(f"  s_lshr_b32 s{S_GR}, s2, {lg + 2}")
    A(f"  s_mul_i32 s{S_GR}, s{S_GR}, {CH * gch}")                     # the group's first token t0
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_GR}, s{S_M}")
    A("  s_cbranch_scc1 .Lexit")
    if "empty" in KNOCK:
        A("  s_branch .Lexit")
    A(f"  s_load_dword s{S_INV}, s[{S_QSP}:{S_QSP + 1}], 0")         # (waited for after the first block)
    # the group: M = min(M - t0, 64 gch) its rows; x / out / positions bases move to t0
    A(f"  s_sub_u32 s{S_M}, s{S_M}, s{S_GR}")
    A(f"  s_min_u32 s{S_M}, s{S_M}, {CH * gch}")
    A(f"  s_sub_u32 s{S_M1}, s{S_M}, 1")
    for ptr, rs in ((S_X, S_XRS), (S_OUT, S_ORS)):
        A(f"  s_mul_i32 s{S_TMP}, s{S_GR}, s{rs}")
        A(f"  s_add_u32 s{ptr}, s{ptr}, s{S_TMP}")
        A(f"  s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_GR}, 3")
    A(f"  s_add_u32 s{S_POS}, s{S_POS}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_POS + 1}, s{S_POS + 1}, 0")
    # head bases: x + h x_hs; out + h o_hs; w + h w_hs + 128 n w_rs
    for base, ptr, hs in ((S_XB, S_X, S_XHS), (S_OB, S_OUT, S_OHS)):
        A(f"  s_mul_i32 s{S_TMP}, s{S_H}, s{hs}")
        A(f"  s_add_u32 s{base}, s{ptr}, s{S_TMP}")
        A(f"  s_addc_u32 s{base + 1}, s{ptr + 1}, 0")
    A(f"  s_mul_i32 s{S_TMP}, s{S_H}, s{S_WHS}")
    A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_N}, 7")
    A(f"  s_mul_i32 s{S_TMP + 1}, s{S_TMP + 1}, s{S_WRS}")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_TMP + 1}")
    A(f"  s_add_u32 s{S_WB}, s{S_W}, s{S_TMP}")
    A(f"  s_addc_u32 s{S_WB + 1}, s{S_W + 1}, 0")
    # DMA lanes: lane < 49, lane != 24; second row of the pair for lane >= 25; chunk (lane or lane - 25) 16 B
    A(f"  v_cmp_le_u32 vcc, 25, v{V_L}")
    A(f"  v_cndmask_b32 v{V_PR}, 0, 1, vcc")
    A(f"  v_subrev_u32 v{V_CH}, 25, v{V_L}")
    A(f"  v_cndmask_b32 v{V_CH}, v{V_L}, v{V_CH}, vcc")
    A(f"  v_lshlrev_b32 v{V_CH}, 4, v{V_CH}")
    A(f"  v_cmp_ne_u32 vcc, 24, v{V_L}")
    A(f"  v_cmp_gt_u32 s[{S_EX}:{S_EX + 1}], 49, v{V_L}")
    A(f"  s_and_b64 s[{S_EX}:{S_EX + 1}], s[{S_EX}:{S_EX + 1}], vcc")
    # q read base: token 32 (w >> 1) + l16 of the chunk, + 96 g
    A(f"  s_lshr_b32 s{S_TMP}, s{S_WAVE}, 1")
    A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 5")
    A(f"  v_add_u32 v{V_BB}, s{S_TMP}, v{V_L16}")
    A(f"  v_mul_u32_u24 v{V_BB}, {PITCH}, v{V_BB}")
    A(f"  v_add_u32 v{V_BB}, v{V_G96}, v{V_BB}")
    # staging: write (token l16 (+ 16 tt), columns 16 ct + 4 g) at STG + 2048 w + 64 l16 + 4 g; read 16 B at + 16 l
    # (+ 1024: tokens 16 ..): lane l = token l / 4, its 16 B l % 4
    A(f"  s_lshl_b32 s{S_TMP}, s{S_WAVE}, 11")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {STG}")
    A(f"  v_lshlrev_b32 v{V_ST}, 6, v{V_L16}")
    A(f"  v_lshl_add_u32 v{V_ST}, v{V_G}, 2, v{V_ST}")
    A(f"  v_add_u32 v{V_ST}, s{S_TMP}, v{V_ST}")
    A(f"  v_lshlrev_b32 v{V_SR}, 4, v{V_L}")
    A(f"  v_add_u32 v{V_SR}, s{S_TMP}, v{V_SR}")
    # store columns: 128 n + 64 (w & 1) + 16 (l & 3)
    A(f"  s_lshl_b32 s{S_TMP}, s{S_N}, 7")
    A(f"  s_and_b32 s{S_TMP + 1}, s{S_WAVE}, 1")
    A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_TMP + 1}, 6")
    A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, s{S_TMP + 1}")
    A(f"  v_and_b32 v{V_CB}, 3, v{V_L}")
    A(f"  v_lshlrev_b32 v{V_CB}, 4, v{V_CB}")
    A(f"  v_add_u32 v{V_CB}, s{S_TMP}, v{V_CB}")
    # the variant by chunk count
    A(f"  s_add_u32 s{S_TMP}, s{S_M}, {CH - 1}")
    A(f"  s_lshr_b32 s{S_TMP}, s{S_TMP}, 6")
    for k in range(1, gch):
        A(f"  s_cmp_eq_u32 s{S_TMP}, {k}")
        A(f"  s_cbranch_scc1 .Lv{k}")
    A(f"  s_branch .Lv{gch}")

    def variant(nch):
        q = []                                                           # vector memory instructions in issue order

        def issue(tag, n):
            q.append((tag, n))

        def wait_for(tag):
            idx = [i for i, (t, _) in enumerate(q) if t == tag]
            if idx:
                A(f"  s_waitcnt vmcnt({min(63, sum(n for _, n in q[idx[-1] + 1:]))})")

        rope = "rope" not in KNOCK
        A(f".Lv{nch}:")
        if rope:                     # thread t: token min(64 n + t / 4, M - 1), pairs 8 (t % 4) ..
            A(f"  v_lshrrev_b32 v{VTK}, 2, v{V_TID}")
            A(f"  s_lshl_b32 s{S_TMP}, s{S_N}, 6")
            A(f"  v_add_u32 v{VTK}, s{S_TMP}, v{VTK}")
            A(f"  v_min_u32 v{VTK}, s{S_M1}, v{VTK}")
            A(f"  v_lshlrev_b32 v{V_T}, 3, v{VTK}")
            A(f"  global_load_dword v{VPOS}, v{V_T}, s[{S_POS}:{S_POS + 1}]")
            A(f"  v_mul_lo_u32 v{V_T + 1}, v{VTK}, s{S_XRS}")
            A(f"  v_and_b32 v{V_T + 2}, 3, v{V_TID}")
            A(f"  v_lshl_add_u32 v{V_T + 1}, v{V_T + 2}, 5, v{V_T + 1}")
            for j in range(2):
                A(f"  global_load_dwordx4 v[{VXP + 4 * j}:{VXP + 4 * j + 3}], v{V_T + 1}, s[{S_XB}:{S_XB + 1}] "
                  f"offset:{384 + 16 * j}")
            issue("rope", 3)
        # W: column tile ct row 64 (w & 1) + 16 ct + l16, K step j at 96 g + 16 j
        A(f"  s_and_b32 s{S_TMP}, s{S_WAVE}, 1")
        A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 6")
        A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_L16}")
        A(f"  v_mul_lo_u32 v{V_T}, v{V_T}, s{S_WRS}")
        A(f"  v_add_u32 v{V_T}, v{V_G96}, v{V_T}")
        A(f"  s_lshl_b32 s{S_TMP + 1}, s{S_WRS}, 4")                     # 16 rows
        for ct in range(4):
            vb = V_T + (ct % 2)
            if ct:
                A(f"  v_add_u32 v{vb}, s{S_TMP + 1}, v{V_T + (ct - 1) % 2}")
            for j in range(6):
                A(f"  global_load_dwordx4 v[{VW + 24 * ct + 4 * j}:{VW + 24 * ct + 4 * j + 3}], v{vb}, "
                  f"s[{S_WB}:{S_WB + 1}] offset:{16 * j}")
        issue("w", 24)

        def dma(ch, buf):
            if "lds" in KNOCK:
                return
            A(f"  s_mov_b64 exec, s[{S_EX}:{S_EX + 1}]")
            for k in range(8):                                           # pair 4 k + w: rows 2 (4 k + w) + pr
                A(f"  s_lshl_b32 s{S_TMP}, s{S_WAVE}, 1")
                A(f"  s_add_u32 s{S_TMP + 1}, s{S_TMP}, {8 * k}")
                A(f"  s_add_u32 s{S_TMP}, s{S_TMP + 1}, {CH * ch}")
                A(f"  v_add_u32 v{V_T + 2}, s{S_TMP}, v{V_PR}")
                A(f"  v_min_u32 v{V_T + 2}, s{S_M1}, v{V_T + 2}")        # rows >= M read row M - 1
                A(f"  v_mul_lo_u32 v{V_T + 2}, v{V_T + 2}, s{S_XRS}")
                A(f"  v_add_u32 v{V_DMA + k}, v{V_T + 2}, v{V_CH}")
                A(f"  s_mul_i32 s{S_TMP + 1}, s{S_TMP + 1}, {PITCH}")
                A(f"  s_add_u32 m0, s{S_TMP + 1}, {QBUF * buf}")
                A("  s_nop 0")
                A(f"  global_load_lds_dwordx4 v{V_DMA + k}, s[{S_XB}:{S_XB + 1}]")
            A("  s_mov_b64 exec, -1")
            issue(f"d{ch}", 8)

        dma(0, 0)
        if rope:                                                         # cos / sin once the positions are in
            wait_for("rope")
            A(f"  v_mul_lo_u32 v{V_T}, v{VPOS}, s{S_CSRS}")
            A(f"  v_and_b32 v{V_T + 2}, 3, v{V_TID}")
            A(f"  v_lshl_add_u32 v{V_T}, v{V_T + 2}, 4, v{V_T}")
            A(f"  global_load_dwordx4 v[{VCS}:{VCS + 3}], v{V_T}, s[{S_CS}:{S_CS + 1}]")
            A(f"  global_load_dwordx4 v[{VCS + 4}:{VCS + 7}], v{V_T}, s[{S_CS}:{S_CS + 1}] offset:64")
            issue("cs", 2)
        if nch > 1:
            dma(1, 1)

        def reads(ch_buf, j, rb):
            o = V_OP + 8 * rb
            for tt in range(2):
                A(f"  ds_read_b128 v[{o + 4 * tt}:{o + 4 * tt + 3}], v{V_BB} "
                  f"offset:{QBUF * ch_buf + 16 * PITCH * tt + 16 * j}")

        for ch in range(nch):
            buf = ch % 2
            wait_for(f"d{ch}")
            if ch == 0:
                wait_for("w")
            A("  s_barrier")
            reads(buf, 0, 0)
            for j in range(6):
                if j + 1 < 6:
                    reads(buf, j + 1, (j + 1) % 2)
                    A("  s_waitcnt lgkmcnt(2)")
                else:
                    A("  s_waitcnt lgkmcnt(0)")
                o = V_OP + 8 * (j % 2)
                for ct in range(4):
                    for tt in range(2):
                        acc = V_ACC + 4 * (ct * 2 + tt)
                        cin = "0" if j == 0 else f"v[{acc}:{acc + 3}]"
                        if "mfma" not in KNOCK:
                            A(f"  v_mfma_f32_16x16x32_bf16 v[{acc}:{acc + 3}], v[{VW + 24 * ct + 4 * j}:"
                              f"{VW + 24 * ct + 4 * j + 3}], v[{o + 4 * tt}:{o + 4 * tt + 3}], {cin}")
                        elif j == 0:
                            for i in range(4):
                                A(f"  v_mov_b32 v{acc + i}, 0")
            if ch + 2 < nch:                                             # every wave past buf: chunk ch + 2 into it
                A("  s_barrier")
                dma(ch + 2, buf)
            nops(18)
            if ch == 0:
                A(f"  v_mov_b32 v{V_T}, s{S_INV}")                         # 1 / q_scale: rcp + a Newton step
                A(f"  v_rcp_f32 v{V_T + 1}, v{V_T}")
                A("  s_nop 0")
                A(f"  v_fma_f32 v{V_T + 2}, -v{V_T}, v{V_T + 1}, 1.0")
                A(f"  v_fma_f32 v{V_T + 1}, v{V_T + 2}, v{V_T + 1}, v{V_T + 1}")
                A("  s_nop 0")
                A(f"  v_readfirstlane_b32 s{S_INV}, v{V_T + 1}")
            # epilogue: D lane = token l16 (+ 16 tt), columns 16 ct + 4 g + i
            for ct in range(4):
                for tt in range(2):
                    acc = V_ACC + 4 * (ct * 2 + tt)
                    A(f"  v_cvt_pk_bf16_f32 v{V_T}, v{acc}, v{acc + 1}")
                    A(f"  v_cvt_pk_bf16_f32 v{V_T + 1}, v{acc + 2}, v{acc + 3}")
                    A(f"  v_lshlrev_b32 v{acc}, 16, v{V_T}")
                    A(f"  v_and_b32 v{acc + 1}, 0xffff0000, v{V_T}")
                    A(f"  v_lshlrev_b32 v{acc + 2}, 16, v{V_T + 1}")
                    A(f"  v_and_b32 v{acc + 3}, 0xffff0000, v{V_T + 1}")
                    for i in range(4):
                        A(f"  v_mul_f32 v{acc + i}, s{S_INV}, v{acc + i}")
                    A(f"  v_cvt_pk_fp8_f32 v{V_T}, v{acc}, v{acc + 1}")
                    A(f"  v_cvt_pk_fp8_f32 v{V_T}, v{acc + 2}, v{acc + 3} op_sel:[0,0,1]")
                    A(f"  ds_write_b32 v{V_ST}, v{V_T} offset:{1024 * tt + 16 * ct}")
            A("  s_waitcnt lgkmcnt(0)")
            A(f"  ds_read_b128 v[{V_SD}:{V_SD + 3}], v{V_SR}")
            A(f"  ds_read_b128 v[{V_SD + 4}:{V_SD + 7}], v{V_SR} offset:1024")
            # tokens min(64 ch + 32 (w >> 1) + l / 4 (+ 16), M - 1)
            A(f"  s_lshr_b32 s{S_TMP}, s{S_WAVE}, 1")
            A(f"  s_lshl_b32 s{S_TMP}, s{S_TMP}, 5")
            A(f"  s_add_u32 s{S_TMP}, s{S_TMP}, {CH * ch}")
            A(f"  v_lshrrev_b32 v{V_T}, 2, v{V_L}")
            A(f"  v_add_u32 v{V_T}, s{S_TMP}, v{V_T}")
            A(f"  v_add_u32 v{V_T + 1}, 16, v{V_T}")
            for i in range(2):
                A(f"  v_min_u32 v{V_T + i}, s{S_M1}, v{V_T + i}")
                A(f"  v_mul_lo_u32 v{V_T + i}, v{V_T + i}, s{S_ORS}")
                A(f"  v_add_u32 v{V_T + i}, v{V_T + i}, v{V_CB}")
            A("  s_waitcnt lgkmcnt(0)")
            if "store" not in KNOCK:
                for i in range(2):
                    A(f"  global_store_dwordx4 v{V_T + i}, v[{V_SD + 4 * i}:{V_SD + 4 * i + 3}], s[{S_OB}:{S_OB + 1}]")
                issue(f"s{ch}", 2)
            if rope and ch == min(1, nch - 1):
                wait_for("cs")
                t = V_OP
                for i in range(8):
                    cw, hi = VCS + i // 2, i % 2
                    sw = VCS + 4 + i // 2
                    if hi:
                        A(f"  v_and_b32 v{t + 2}, 0xffff0000, v{cw}")
                        A(f"  v_and_b32 v{t + 3}, 0xffff0000, v{sw}")
                    else:
                        A(f"  v_lshlrev_b32 v{t + 2}, 16, v{cw}")
                        A(f"  v_lshlrev_b32 v{t + 3}, 16, v{sw}")
                    A(f"  v_lshlrev_b32 v{t}, 16, v{VXP + i}")
                    A(f"  v_and_b32 v{t + 1}, 0xffff0000, v{VXP + i}")
                    A(f"  v_mul_f32 v{t + 4}, v{t + 1}, v{t + 3}")
                    A(f"  v_mul_f32 v{t + 5}, v{t}, v{t + 3}")
                    A(f"  v_fma_f32 v{t + 4}, v{t}, v{t + 2}, -v{t + 4}")
                    A(f"  v_fma_f32 v{t + 5}, v{t + 1}, v{t + 2}, v{t + 5}")
                    A(f"  v_mul_f32 v{t + 4}, s{S_INV}, v{t + 4}")
                    A(f"  v_mul_f32 v{t + 5}, s{S_INV}, v{t + 5}")
                    A(f"  v_cvt_pk_fp8_f32 v{VO8 + i // 2}, v{t + 4}, v{t + 5}" + (" op_sel:[0,0,1]" if hi else ""))
                A("  s_nop 1")
                A(f"  v_mul_lo_u32 v{V_T + 1}, v{VTK}, s{S_ORS}")
                A(f"  v_and_b32 v{V_T + 2}, 3, v{V_TID}")
                A(f"  v_lshl_add_u32 v{V_T + 1}, v{V_T + 2}, 4, v{V_T + 1}")
                A(f"  global_store_dwordx4 v{V_T + 1}, v[{VO8}:{VO8 + 3}], s[{S_OB}:{S_OB + 1}] offset:512")
                issue("ro", 1)
        A("  s_branch .Lexit")

    for nch in range(1, gch + 1):
        variant(nch)
    A(".Lexit:")
    A("  s_endpgm")
    return name, kernel_source(name, c, KAQ, lds=LDS, vgprs=NV, agprs=0, sgprs=NSG, block=256)


_k = {}


def kernel(N=64, gch=2):
    key = (N, gch, KNOCK)
    if key not in _k:
        name, src = source(N, gch)
        _k[key] = Kernel(name, src, KAQ)
    return _k[key]


def gch_for(M):
    """chunks a CTA by rows (cold µs at 384 / 512 rows, gch 2 / 3 / 4: 20.2 / 17.5 / 17.8, 23.8 / 23.2 / 19.5)"""
    return GCH or (1 if M <= 128 else 2 if M <= 256 else 3 if M <= 384 else 4)


def prepare(N, rows=(257, 512)):
    """the variants for rows[0] .. rows[1] (outside graph capture)"""
    for g in sorted({gch_for(m) for m in range(rows[0], rows[1] + 1)}):
        kernel(N, g)


def supported(M, N):
    return 0 < M <= MAXM and N in (16, 32, 64)


def ukq(q, w_uk_t, out, positions, cos_sin, q_scale):
    """as dbmh.ukq (same arguments, same bits)"""
    import torch

    M, N, _ = q.shape
    assert supported(M, N) and q.stride(2) == 1 and q.dtype == torch.bfloat16 and q.shape[2] >= 256
    assert w_uk_t.shape[1:] == (P, L) and out.shape == (M, N, 576) and out.dtype == torch.float8_e4m3fn
    assert out.stride(2) == 1 and positions.dtype == torch.int64 and positions.stride(0) == 1
    assert cos_sin.dtype == torch.bfloat16 and cos_sin.shape[1] == 64 and cos_sin.stride(1) == 1
    w = w_uk_t.permute(2, 0, 1)                                          # [L, N, P]: P contiguous
    assert w.stride(2) == 1 and w.dtype == torch.bfloat16
    e = 2
    gch = gch_for(M)
    kernel(N, gch)(N * 4 * (-(-M // (CH * gch))), 256, x=q, w=w, ws=w, out=out, m=M, x_rs=q.stride(0) * e, x_hs=q.stride(1) * e,
              w_rs=w.stride(0) * e, w_hs=w.stride(1) * e, o_rs=out.stride(0), o_hs=out.stride(1), ws_rs=0,
              pos=positions, cs=cos_sin, qsp=q_scale, cs_rs=cos_sin.stride(0) * e)
    return out
