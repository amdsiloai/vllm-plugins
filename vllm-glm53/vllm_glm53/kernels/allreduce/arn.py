"""Decode all-reduce + residual add + RMSNorm across the 4 TP ranks, gfx950 asm: one launch in place of aiter's
one-stage fused kernel (`allreduce_fusion_kernel_1stage`, ~10 µs per call profiled at c1, 158 per step).

    arn = ARN(rank, cpu_group)                         # once per process, outside graph capture (IPC buffers)
    out, res_out = arn(part, res, w, eps)              # part / res [M, 6144] bf16, M <= MAXM

out = RMSNorm(bf16(sum_ranks part + res)) * w, res_out = bf16(sum_ranks part + res); the rank sum in fp32 in rank
order (every rank computes the same bits).

One CTA per row (256 threads, 3 granules of 16 B each): push the row's partial to the 3 peers' landing buffers (`sc1`
stores, one hop), `vmcnt(0)`, a flag (seq) per (source, row) into each peer's flags; poll the 3 peers' flags for this
row (`sc1`), read the 3 landed rows (`sc1`), sum, add, the row's sum of squares (wave DPP / permlane reduce, then the 4
waves through LDS in order), scale, store. Per-row sequence counters live in the flags buffer (graph replays need no
host input; every rank makes the same calls); landing buffers alternate by seq parity, so a rank's next-but-one push
into a peer's slot waits behind that peer's flag of the call between (it reads its landing before it sends that flag).
Polls wait for the peers forever, as NCCL does; GLM_POLLS=n gives up after n polls instead (a rank that stopped
calling): the row comes out wrong and err[row] is set.
"""

import ctypes
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm.kmod import KArgs, Kernel, kernel_source  # noqa: E402

H = 6144
ROWB = 2 * H                          # bytes per row
MAXM = 64
VER = int(os.environ.get("ARN_VER", "2"))
UNITS = H // 6                        # v2: 12 B of data + the seq per 16 B unit
LAND = 2 * 4 * MAXM * (UNITS * 16 if VER == 2 else ROWB)   # [parity][source][row][...]
CTR_OFF = 4 * MAXM * 4                # flags: [source][row] seq, then ctr [row], err [row]
ERR_OFF = CTR_OFF + MAXM * 4
FLAGB = ERR_OFF + MAXM * 4
# GLM_POLLS 0: wait for peers forever (NCCL-style); n: give up after n polls (err[row] set, the row wrong)
POLLS = int(os.environ.get("GLM_POLLS", os.environ.get("DCOMM_POLLS", "0")))

KA = KArgs(("part", "ptr"), ("res", "ptr"), ("w", "ptr"), ("out", "ptr"), ("res_out", "ptr"),
           ("land0", "ptr"), ("land1", "ptr"), ("land2", "ptr"), ("land3", "ptr"),
           ("flg0", "ptr"), ("flg1", "ptr"), ("flg2", "ptr"), ("flg3", "ptr"),
           ("m", "u32"), ("me", "u32"), ("eps", "u32"))
assert KA.off["land3"] == 64 and KA.off["flg3"] == 96 and KA.off["m"] == 104

# SGPRs
S_PART, S_RES, S_W, S_OUT, S_ROUT = 4, 6, 8, 10, 12
S_LAND = (14, 16, 18, 20)
S_FLG = (22, 24, 26, 28)
S_M, S_ME, S_EPS = 30, 31, 32
S_ROW = 33
S_SEQ, S_PAR = 34, 35
S_LSELF, S_FSELF = 36, 38             # my landing / flags
S_T = 40                              # 40..47 temps
S_X = 48                              # 48:49 address
S_EXEC = 50
S_POLL = 52
# VGPRs
V_TID, V_W = 0, 1
V_OFF = 4                             # 4..6: 16 j + 4096 k
V_P = 8                               # 12: my partial (3 granules)
V_R = 20                              # 12: residual
V_WT = 32                             # 12: norm weight
V_L = 44                              # 4 x 12: the 4 ranks' partials in rank order (mine copied in)
V_A = 92                              # 24 f32: the sum, then h
V_T = 116                             # temps
VGPRS = 128


def f32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def source(name="arn"):
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx8 s[20:27], s[0:1], 0x40")
    A("  s_load_dwordx4 s[28:31], s[0:1], 0x60")
    A(f"  s_load_dword s{S_EPS}, s[0:1], 0x70")
    A(f"  s_mov_b32 s{S_ROW}, s2")
    A(f"  v_readfirstlane_b32 s{S_T}, v{V_TID}")
    A(f"  v_lshlrev_b32 v{V_OFF}, 4, v{V_TID}")
    A(f"  v_add_u32 v{V_OFF + 1}, 4096, v{V_OFF}")
    A(f"  v_add_u32 v{V_OFF + 2}, 8192, v{V_OFF}")
    A(f"  v_lshrrev_b32 v{V_W}, 6, v{V_TID}")                       # wave (for the LDS sum)
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_ROW}, s{S_M}")
    A("  s_cbranch_scc1 .Lexit")
    # my landing / flags: by rank (branches: SGPR pairs can't be indexed)
    for d in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cselect_b64 s[{S_LSELF}:{S_LSELF + 1}], s[{S_LAND[d]}:{S_LAND[d] + 1}], s[{S_LSELF}:{S_LSELF + 1}]")
        A(f"  s_cselect_b64 s[{S_FSELF}:{S_FSELF + 1}], s[{S_FLG[d]}:{S_FLG[d] + 1}], s[{S_FSELF}:{S_FSELF + 1}]")
    # seq = ctr[row] + 1 (own flags, glc: written by the previous launch's vector store)
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {CTR_OFF}")
    A(f"  s_load_dword s{S_SEQ}, s[{S_FSELF}:{S_FSELF + 1}], s{S_T} glc")
    # row loads: part, res (row r), w
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    A(f"  s_add_u32 s{S_X}, s{S_PART}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_X + 1}, s{S_PART + 1}, 0")
    for k in range(3):
        A(f"  global_load_dwordx4 v[{V_P + 4 * k}:{V_P + 4 * k + 3}], v{V_OFF + k}, s[{S_X}:{S_X + 1}]")
    A(f"  s_add_u32 s{S_X}, s{S_RES}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_X + 1}, s{S_RES + 1}, 0")
    for k in range(3):
        A(f"  global_load_dwordx4 v[{V_R + 4 * k}:{V_R + 4 * k + 3}], v{V_OFF + k}, s[{S_X}:{S_X + 1}]")
    for k in range(3):
        A(f"  global_load_dwordx4 v[{V_WT + 4 * k}:{V_WT + 4 * k + 3}], v{V_OFF + k}, s[{S_W}:{S_W + 1}]")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S_SEQ}, s{S_SEQ}, 1")
    A(f"  s_and_b32 s{S_PAR}, s{S_SEQ}, 1")
    # push my partial into each peer's landing [parity][me][row]
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_PAR}, 2")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ME}")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {MAXM}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ROW}")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {ROWB}")                  # slot offset (< 6.3 MB)
    A("  s_waitcnt vmcnt(6)")                                           # my partial (the first 3 of 9 loads)
    for d in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cbranch_scc1 .Lnopush{d}")
        A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 2}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
        for k in range(3):
            A(f"  global_store_dwordx4 v{V_OFF + k}, v[{V_P + 4 * k}:{V_P + 4 * k + 3}], s[{S_X}:{S_X + 1}] sc1")
        A(f".Lnopush{d}:")
    A("  s_waitcnt vmcnt(0)")
    A("  s_barrier")
    # thread 0: seq -> flags_d[me][row] of every peer; then poll mine [src][row] for the 3 peers
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
    A(f"  s_cbranch_execz .Lflags_done")
    A(f"  v_mov_b32 v{V_T}, s{S_SEQ}")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_ME}, {MAXM}")
    A(f"  s_add_u32 s{S_T + 3}, s{S_T + 3}, s{S_ROW}")
    A(f"  s_lshl_b32 s{S_T + 3}, s{S_T + 3}, 2")
    A(f"  v_mov_b32 v{V_T + 1}, s{S_T + 3}")
    for d in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cbranch_scc1 .Lnoflag{d}")
        A(f"  global_store_dword v{V_T + 1}, v{V_T}, s[{S_FLG[d]}:{S_FLG[d] + 1}] sc0 sc1")
        A(f".Lnoflag{d}:")
    for src in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {src}")
        A(f"  s_cbranch_scc1 .Lnopoll{src}")
        A(f"  v_mov_b32 v{V_T + 1}, {4 * (src * MAXM)}")
        A(f"  s_lshl_b32 s{S_T + 3}, s{S_ROW}, 2")
        A(f"  v_add_u32 v{V_T + 1}, s{S_T + 3}, v{V_T + 1}")
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        A(f".Lpoll{src}:")
        A(f"  global_load_dword v{V_T + 2}, v{V_T + 1}, s[{S_FSELF}:{S_FSELF + 1}] sc1")
        A("  s_waitcnt vmcnt(0)")
        A(f"  v_readfirstlane_b32 s{S_T + 4}, v{V_T + 2}")
        A(f"  s_sub_u32 s{S_T + 4}, s{S_T + 4}, s{S_SEQ}")
        A(f"  s_cmp_lt_i32 s{S_T + 4}, 0")
        A(f"  s_cbranch_scc0 .Lnopoll{src}")
        if POLLS:
            A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
            A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
            A(f"  s_cbranch_scc1 .Ltimeout")
        A("  s_sleep 1")
        A(f"  s_branch .Lpoll{src}")
        A(f".Lnopoll{src}:")
    A("  s_branch .Lflags_done")
    A(".Ltimeout:")
    A(f"  s_lshl_b32 s{S_T + 3}, s{S_ROW}, 2")
    A(f"  v_mov_b32 v{V_T + 1}, s{S_T + 3}")
    A(f"  global_store_dword v{V_T + 1}, v{V_T}, s[{S_FSELF}:{S_FSELF + 1}] offset:{ERR_OFF}")
    A(".Lflags_done:")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A("  s_barrier")
    # the peers' partials from my landing [parity][src][row]; mine copied into slot me
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_PAR}, 2")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {MAXM * ROWB}")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_ROW}, {ROWB}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")              # [parity][0][row]
    for src in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {src}")
        A(f"  s_cbranch_scc1 .Lmine{src}")
        A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 2}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
        for k in range(3):
            d = V_L + 12 * src + 4 * k
            A(f"  global_load_dwordx4 v[{d}:{d + 3}], v{V_OFF + k}, s[{S_X}:{S_X + 1}] sc1")
        A(f"  s_branch .Lsrc{src}")
        A(f".Lmine{src}:")
        for i in range(12):
            A(f"  v_mov_b32 v{V_L + 12 * src + i}, v{V_P + i}")
        A(f".Lsrc{src}:")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {MAXM * ROWB}")
    A("  s_waitcnt vmcnt(0)")
    # h = (p0 + p1 + p2 + p3) + res in f32, rank order; res_out = bf16(h); hn = f32(res_out)
    for i in range(12):
        lo, hi = V_A + 2 * i, V_A + 2 * i + 1
        for src in range(4):
            x = V_L + 12 * src + i
            A(f"  v_lshlrev_b32 v{V_T}, 16, v{x}")
            A(f"  v_and_b32 v{V_T + 1}, 0xffff0000, v{x}")
            if src == 0:
                A(f"  v_mov_b32 v{lo}, v{V_T}")
                A(f"  v_mov_b32 v{hi}, v{V_T + 1}")
            else:
                A(f"  v_add_f32 v{lo}, v{lo}, v{V_T}")
                A(f"  v_add_f32 v{hi}, v{hi}, v{V_T + 1}")
        # the all-reduce result in bf16 (vLLM's all-reduce returns bf16), then + residual
        A(f"  v_cvt_pk_bf16_f32 v{V_T + 2}, v{lo}, v{hi}")
        A(f"  v_lshlrev_b32 v{lo}, 16, v{V_T + 2}")
        A(f"  v_and_b32 v{hi}, 0xffff0000, v{V_T + 2}")
        A(f"  v_lshlrev_b32 v{V_T}, 16, v{V_R + i}")
        A(f"  v_and_b32 v{V_T + 1}, 0xffff0000, v{V_R + i}")
        A(f"  v_add_f32 v{lo}, v{lo}, v{V_T}")
        A(f"  v_add_f32 v{hi}, v{hi}, v{V_T + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_R + i}, v{lo}, v{hi}")                 # res_out (bf16 pair)
        A(f"  v_lshlrev_b32 v{lo}, 16, v{V_R + i}")
        A(f"  v_and_b32 v{hi}, 0xffff0000, v{V_R + i}")
    # sum of squares: thread, wave (DPP + permlane), the 4 waves through LDS in order
    ss = V_T + 4
    A(f"  v_mul_f32 v{ss}, v{V_A}, v{V_A}")
    for i in range(1, 24):
        A(f"  v_fmac_f32 v{ss}, v{V_A + i}, v{V_A + i}")
    y = V_T + 5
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
    A(f"  v_lshlrev_b32 v{V_T}, 2, v{V_W}")
    A(f"  ds_write_b32 v{V_T}, v{ss}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_barrier")
    A(f"  v_mov_b32 v{V_T}, 0")
    A(f"  ds_read_b128 v[{V_T}:{V_T + 3}], v{V_T}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  v_add_f32 v{ss}, v{V_T}, v{V_T + 1}")
    A(f"  v_add_f32 v{ss}, v{ss}, v{V_T + 2}")
    A(f"  v_add_f32 v{ss}, v{ss}, v{V_T + 3}")
    A(f"  v_mul_f32 v{ss}, {f32(1.0 / H):#x}, v{ss}")
    A(f"  v_add_f32 v{ss}, s{S_EPS}, v{ss}")
    A(f"  v_rsq_f32 v{ss}, v{ss}")
    A("  s_nop 0")
    # out = bf16(hn rstd w)
    for i in range(12):
        lo, hi = V_A + 2 * i, V_A + 2 * i + 1
        A(f"  v_mul_f32 v{lo}, v{lo}, v{ss}")
        A(f"  v_mul_f32 v{hi}, v{hi}, v{ss}")
        A(f"  v_lshlrev_b32 v{V_T}, 16, v{V_WT + i}")
        A(f"  v_and_b32 v{V_T + 1}, 0xffff0000, v{V_WT + i}")
        A(f"  v_mul_f32 v{lo}, v{lo}, v{V_T}")
        A(f"  v_mul_f32 v{hi}, v{hi}, v{V_T + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{V_P + i}, v{lo}, v{hi}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    A(f"  s_add_u32 s{S_X}, s{S_OUT}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_X + 1}, s{S_OUT + 1}, 0")
    for k in range(3):
        A(f"  global_store_dwordx4 v{V_OFF + k}, v[{V_P + 4 * k}:{V_P + 4 * k + 3}], s[{S_X}:{S_X + 1}]")
    A(f"  s_add_u32 s{S_X}, s{S_ROUT}, s{S_T + 1}")
    A(f"  s_addc_u32 s{S_X + 1}, s{S_ROUT + 1}, 0")
    for k in range(3):
        A(f"  global_store_dwordx4 v{V_OFF + k}, v[{V_R + 4 * k}:{V_R + 4 * k + 3}], s[{S_X}:{S_X + 1}]")
    # ctr[row] = seq (thread 0)
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
    A(f"  v_mov_b32 v{V_T}, s{S_SEQ}")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  v_mov_b32 v{V_T + 1}, s{S_T}")
    A(f"  global_store_dword v{V_T + 1}, v{V_T}, s[{S_FSELF}:{S_FSELF + 1}] offset:{CTR_OFF}")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(".Lexit:")
    A("  s_endpgm")
    return kernel_source(name, c, KA, lds=16, vgprs=VGPRS, agprs=0, sgprs=56, block=256)


def source2(name="arn2"):
    """v2, flag-free: each 16 B unit pushed to a peer carries 12 B of the row (6 bf16) and the call's seq in its last
    dword; the reader polls its units until every seq matches (no store-ack wait, no flag round trip). Thread j: units
    j + 256 k, k < 4 (elements 6 u .. 6 u + 5)."""
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    U = 4                                     # units per thread
    VO = 4                                    # 4..7: 12 u byte offsets (rows), 8..11: 16 u (landing)
    VP = 12                                   # 4 x 4: my units (data + seq)
    VR = 28                                   # 4 x 4: residual (3 used; x3 tuples must be even-aligned)
    VW = 44                                   # 4 x 4: weight
    VL = 60                                   # 4 ranks x 4 units x 4: landed (mine copied in)
    VA = 124                                  # 24 f32
    VT = 148                                  # temps (8)
    nv = 156
    A("  s_load_dwordx16 s[4:19], s[0:1], 0x0")
    A("  s_load_dwordx8 s[20:27], s[0:1], 0x40")
    A("  s_load_dwordx4 s[28:31], s[0:1], 0x60")
    A(f"  s_load_dword s{S_EPS}, s[0:1], 0x70")
    A(f"  s_mov_b32 s{S_ROW}, s2")
    for k in range(U):
        A(f"  v_add_u32 v{VT}, {256 * k}, v{V_TID}")
        A(f"  v_mul_u32_u24 v{VO + k}, 12, v{VT}")
        A(f"  v_lshlrev_b32 v{VO + 4 + k}, 4, v{VT}")
    A(f"  v_lshrrev_b32 v{V_W}, 6, v{V_TID}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_ROW}, s{S_M}")
    A("  s_cbranch_scc1 .Lexit")
    for d in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cselect_b64 s[{S_LSELF}:{S_LSELF + 1}], s[{S_LAND[d]}:{S_LAND[d] + 1}], s[{S_LSELF}:{S_LSELF + 1}]")
        A(f"  s_cselect_b64 s[{S_FSELF}:{S_FSELF + 1}], s[{S_FLG[d]}:{S_FLG[d] + 1}], s[{S_FSELF}:{S_FSELF + 1}]")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {CTR_OFF}")
    A(f"  s_load_dword s{S_SEQ}, s[{S_FSELF}:{S_FSELF + 1}], s{S_T} glc")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    for base, dst, n in ((S_PART, VP, 4), (S_RES, VR, 4), (None, VW, 4)):
        if base is not None:
            A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
            A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
        sb = f"s[{S_X}:{S_X + 1}]" if base is not None else f"s[{S_W}:{S_W + 1}]"
        for k in range(U):
            A(f"  global_load_dwordx3 v[{dst + n * k}:{dst + n * k + 2}], v{VO + k}, {sb}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S_SEQ}, s{S_SEQ}, 1")
    A(f"  s_and_b32 s{S_PAR}, s{S_SEQ}, 1")
    for k in range(U):
        A(f"  v_mov_b32 v{VP + 4 * k + 3}, s{S_SEQ}")
    # slot [parity][src][row]: ((par 4 + src) MAXM + row) UNITS 16
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_PAR}, 2")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ME}")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {MAXM}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ROW}")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {UNITS * 16}")
    A(f"  s_waitcnt vmcnt({2 * U})")                                   # my units (the first U of 3 U loads)
    for d in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cbranch_scc1 .Lnopush{d}")
        A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 2}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
        for k in range(U):
            A(f"  global_store_dwordx4 v{VO + 4 + k}, v[{VP + 4 * k}:{VP + 4 * k + 3}], s[{S_X}:{S_X + 1}] sc1")
        A(f".Lnopush{d}:")
    # mine into the rank-order array
    for d in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cbranch_scc0 .Lnomine{d}")
        for i in range(4 * U):
            A(f"  v_mov_b32 v{VL + 16 * d + i}, v{VP + i}")
        A(f".Lnomine{d}:")
    # poll the peers' units in my landing [parity][src][row] until every seq matches
    A(f"  s_lshl_b32 s{S_T + 2}, s{S_PAR}, 2")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {MAXM * UNITS * 16}")
    A(f"  s_mul_i32 s{S_T + 3}, s{S_ROW}, {UNITS * 16}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")              # [parity][0][row]
    A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
    A(".Lpoll:")
    A(f"  s_mov_b32 s{S_T + 4}, s{S_T + 2}")
    for src in range(4):
        A(f"  s_cmp_eq_u32 s{S_ME}, {src}")
        A(f"  s_cbranch_scc1 .Lpl{src}")
        A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 4}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
        for k in range(U):
            d = VL + 16 * src + 4 * k
            A(f"  global_load_dwordx4 v[{d}:{d + 3}], v{VO + 4 + k}, s[{S_X}:{S_X + 1}] sc1")
        A(f".Lpl{src}:")
        A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXM * UNITS * 16}")
    A("  s_waitcnt vmcnt(0)")
    A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
    A("  s_mov_b64 vcc, exec")
    A(f"  s_mov_b64 s[{S_EXEC}:{S_EXEC + 1}], exec")
    for src in range(4):
        for k in range(U):
            A(f"  v_cmp_eq_u32 s[{S_T + 6}:{S_T + 7}], v{VT}, v{VL + 16 * src + 4 * k + 3}")
            A(f"  s_and_b64 s[{S_EXEC}:{S_EXEC + 1}], s[{S_EXEC}:{S_EXEC + 1}], s[{S_T + 6}:{S_T + 7}]")
    A(f"  s_cmp_eq_u64 s[{S_EXEC}:{S_EXEC + 1}], exec")
    A("  s_cbranch_scc1 .Lready")
    if POLLS:
        A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
        A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
        A("  s_cbranch_scc1 .Ltimeout")
    A("  s_sleep 0")
    A("  s_branch .Lpoll")
    A(".Ltimeout:")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
    A(f"  s_lshl_b32 s{S_T + 3}, s{S_ROW}, 2")
    A(f"  v_mov_b32 v{VT + 1}, s{S_T + 3}")
    A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S_FSELF}:{S_FSELF + 1}] offset:{ERR_OFF}")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(".Lready:")
    # h = (p0 + p1 + p2 + p3) + res; the all-reduce result rounded to bf16 first (vLLM's all-reduce is bf16)
    for k in range(U):
        for j in range(3):
            lo, hi = VA + 6 * k + 2 * j, VA + 6 * k + 2 * j + 1
            for src in range(4):
                x = VL + 16 * src + 4 * k + j
                A(f"  v_lshlrev_b32 v{VT}, 16, v{x}")
                A(f"  v_and_b32 v{VT + 1}, 0xffff0000, v{x}")
                if src == 0:
                    A(f"  v_mov_b32 v{lo}, v{VT}")
                    A(f"  v_mov_b32 v{hi}, v{VT + 1}")
                else:
                    A(f"  v_add_f32 v{lo}, v{lo}, v{VT}")
                    A(f"  v_add_f32 v{hi}, v{hi}, v{VT + 1}")
            r = VR + 4 * k + j
            A(f"  v_cvt_pk_bf16_f32 v{VT + 2}, v{lo}, v{hi}")
            A(f"  v_lshlrev_b32 v{lo}, 16, v{VT + 2}")
            A(f"  v_and_b32 v{hi}, 0xffff0000, v{VT + 2}")
            A(f"  v_lshlrev_b32 v{VT}, 16, v{r}")
            A(f"  v_and_b32 v{VT + 1}, 0xffff0000, v{r}")
            A(f"  v_add_f32 v{lo}, v{lo}, v{VT}")
            A(f"  v_add_f32 v{hi}, v{hi}, v{VT + 1}")
            A(f"  v_cvt_pk_bf16_f32 v{r}, v{lo}, v{hi}")
            A(f"  v_lshlrev_b32 v{lo}, 16, v{r}")
            A(f"  v_and_b32 v{hi}, 0xffff0000, v{r}")
    ss, y = VT + 4, VT + 5
    A(f"  v_mul_f32 v{ss}, v{VA}, v{VA}")
    for i in range(1, 6 * U):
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
    A(f"  v_lshlrev_b32 v{VT}, 2, v{V_W}")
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
    for k in range(U):
        for j in range(3):
            lo, hi = VA + 6 * k + 2 * j, VA + 6 * k + 2 * j + 1
            wv = VW + 4 * k + j
            A(f"  v_mul_f32 v{lo}, v{lo}, v{ss}")
            A(f"  v_mul_f32 v{hi}, v{hi}, v{ss}")
            A(f"  v_lshlrev_b32 v{VT}, 16, v{wv}")
            A(f"  v_and_b32 v{VT + 1}, 0xffff0000, v{wv}")
            A(f"  v_mul_f32 v{lo}, v{lo}, v{VT}")
            A(f"  v_mul_f32 v{hi}, v{hi}, v{VT + 1}")
            A(f"  v_cvt_pk_bf16_f32 v{VP + 4 * k + j}, v{lo}, v{hi}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    for base, src_, n in ((S_OUT, VP, 4), (S_ROUT, VR, 4)):
        A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
        for k in range(U):
            A(f"  global_store_dwordx3 v{VO + k}, v[{src_ + n * k}:{src_ + n * k + 2}], s[{S_X}:{S_X + 1}]")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
    A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  v_mov_b32 v{VT + 1}, s{S_T}")
    A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S_FSELF}:{S_FSELF + 1}] offset:{CTR_OFF}")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(".Lexit:")
    A("  s_endpgm")
    return kernel_source(name, c, KA, lds=16, vgprs=nv, agprs=0, sgprs=56, block=256)


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


def _hip():
    from ...asm.harness import hip

    h = hip()
    h.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    h.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    h.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    h.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    h.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return h


def ipc_alloc(sizes, rank, cpu_group, world=4, uncached=()):
    """hipMalloc'd zeroed buffers {name: bytes} on every rank, shared through IPC handles (collective over
    cpu_group) -> {name: [rank d's buffer as mapped in this process]}. Names in `uncached`: hipDeviceMallocUncached
    instead (buffers peers write and the owner polls: a coarse-grained line can keep serving stale L2 data)"""
    import torch
    import torch.distributed as dist
    from ...asm.harness import _check

    h = _hip()
    torch.cuda.synchronize()
    mine, handles = {}, {}
    for n, sz in sizes.items():
        p = ctypes.c_void_p()
        if n in uncached:
            h.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
            _check(h.hipExtMallocWithFlags(ctypes.byref(p), sz, 3), f"hipExtMallocWithFlags(uncached) {n}")
        else:
            _check(h.hipMalloc(ctypes.byref(p), sz), f"hipMalloc {n}")
        _check(h.hipMemset(p, 0, sz), f"hipMemset {n}")
        hd = _IpcHandle()
        _check(h.hipIpcGetMemHandle(ctypes.byref(hd), p), f"hipIpcGetMemHandle {n}")
        mine[n], handles[n] = p.value, ctypes.string_at(ctypes.addressof(hd), 64)
    torch.cuda.synchronize()
    gathered = [None] * world
    dist.all_gather_object(gathered, handles, group=cpu_group)
    every = {n: [] for n in sizes}
    for n in sizes:
        for d in range(world):
            if d == rank:
                every[n].append(mine[n])
                continue
            hd = _IpcHandle()
            ctypes.memmove(ctypes.addressof(hd), gathered[d][n], 64)
            p = ctypes.c_void_p()
            _check(h.hipIpcOpenMemHandle(ctypes.byref(p), hd, 1), f"hipIpcOpenMemHandle {n} of rank {d}")
            every[n].append(p.value)
    dist.barrier(group=cpu_group)
    return every


class ARN:
    def __init__(self, rank, cpu_group, world=4):
        import torch

        assert world == 4
        self.rank = rank
        every = ipc_alloc(dict(land=LAND, flags=FLAGB), rank, cpu_group, world)
        self.ptrs = {f"land{d}": every["land"][d] for d in range(4)}
        self.ptrs.update({f"flg{d}": every["flags"][d] for d in range(4)})
        self.flags_mine = every["flags"][rank]
        self.k = Kernel("arn2", source2(), KA) if VER == 2 else Kernel("arn", source(), KA)
        torch.distributed.barrier(group=cpu_group)

    def __call__(self, part, res, w, eps, out=None, res_out=None):
        import torch

        m = part.shape[0]
        assert part.dtype == torch.bfloat16 and part.shape[1] == H and 1 <= m <= MAXM and part.is_contiguous()
        assert res.shape == part.shape and res.is_contiguous() and w.numel() == H and w.is_contiguous()
        out = torch.empty_like(part) if out is None else out
        res_out = torch.empty_like(res) if res_out is None else res_out
        self.k(m, 256, part=part, res=res, w=w, out=out, res_out=res_out, m=m, me=self.rank, eps=f32(eps),
               **self.ptrs)
        return out, res_out

    def errors(self):
        """rows whose last timeout seq is nonzero (a poll gave up). Syncs."""
        import torch

        f = torch.empty(FLAGB // 4, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        _hip().hipMemcpy(ctypes.c_void_p(f.data_ptr()), ctypes.c_void_p(self.flags_mine), FLAGB, 3)
        return int((f[ERR_OFF // 4:] != 0).sum())
