"""Decode all-reduce + residual add + RMSNorm across W TP ranks (W = 8 at TP8), gfx950 asm, one launch in place
of aiter's one-stage fused kernel (<= 10 rows at TP8) or its custom all-reduce + add-RMSNorm pair (above).

    a = ARN8(rank, cpu_group, world)                  # once per process, outside graph capture (IPC buffers)
    out, res_out = a(part, res, w, eps)               # part / res [M, 6144] bf16, M <= MAXM

out = RMSNorm(res_out) * w, res_out = bf16(bf16(sum_ranks part) + res), the rank sum in fp32 in rank order (every rank
computes the same bits; the all-reduce rounded to bf16 first, as vLLM's all-reduce + norm does).

The unit protocol of arn.py v2: a row is 1024 units of 12 B (6 bf16); a unit pushed to a peer is 16 B, the call's seq
in its last dword, and the reader polls its units until every seq matches (no flags, no store acks). One CTA per row,
256 threads, thread t owns units t + 256 k (k < 4). Per-row seq counters in the rank's own flags buffer (graph replays
need no host input; every rank makes the same calls), landing slots by seq parity (a rank's push two touches of a row
ahead waits behind the peer's data of the touch between, which the peer sends only after it finished reading).

  one-shot (M <= OS_MAX): every rank pushes its whole row to the W - 1 peers' landing [par][src][row]; each sums the W
             rows in rank order.                         per link: 1 row
  two-shot (M > OS_MAX): slice s (1024 / W units: 128 at W 8) of every row goes to rank s's landing1 [par][src][row]
             (its own too); the owner sums its slice's W pieces in rank order, rounds, adds the residual, rounds (=
             res_out), pushes that slice to every rank's landing2 [par][row] (its own too); every rank polls the whole
             row from its landing2 and norms it.          per link: 2 / W of a row
Polls wait for the peers forever, as NCCL does; GLM_POLLS=n gives up after n polls instead: the row comes out wrong
and err[row] is set.
"""

import ctypes
import os

from ...asm.kmod import KArgs, Kernel, kernel_source
from .arn import f32, ipc_alloc

H = 6144
ROWB = 2 * H
UNITS = H // 6                       # 1024
MAXM = 256
OS_MAX = int(os.environ.get("GLM_ARN8_OS_MAX", "0"))    # one-shot up to this many rows (0: two-shot always: faster
#                                                          at every M at 8 ranks)
OS_ROWS = 64                         # one-shot landing rows
TS3_MIN = int(os.environ.get("GLM_ARN8_TS3_MIN", "32"))   # ts3 (the sentinel two-shot) above this many rows (ts below:
#                                                            tied there; ts3 wins from 64 rows)
P8_MIN = int(os.environ.get("GLM_ARN8_P8_MIN", "128"))   # ts3 with phase 1 in fp8 above this many rows
# GLM_POLLS 0: wait for peers forever (NCCL-style); n: give up after n polls (err[row] set, the row wrong)
POLLS = int(os.environ.get("GLM_POLLS", os.environ.get("DCOMM_POLLS", "0")))


def geo(W):
    sl = UNITS // W                                                 # units per slice (two-shot)
    os_b = 2 * W * OS_ROWS * UNITS * 16                             # [par][src][row][units]
    t1_b = 2 * W * MAXM * sl * 16                                   # [par][src][row][slice units]
    t2_b = 2 * MAXM * UNITS * 16                                    # [par][row][units]
    return dict(sl=sl, os_off=0, t1_off=os_b, t2_off=os_b + t1_b, land=os_b + t1_b + t2_b)


CTR_OFF = 0                          # own flags: ctr [MAXM], err [MAXM]
ERR_OFF = MAXM * 4
FLAGB = 2 * MAXM * 4


def kargs(W, q8=False):
    return KArgs(*[(n, "ptr") for n in ("part", "res", "w", "out", "res_out")],
                 *[(f"land{d}", "ptr") for d in range(W)], ("flg", "ptr"), ("m", "u32"), ("me", "u32"),
                 ("eps", "u32"), *((("xq", "ptr"), ("xs", "ptr")) if q8 else ()))


def source(W=8, mode="os", name=None):
    """mode "os" (one-shot) or "ts" (two-shot), W ranks"""
    assert UNITS % W == 0 and 256 % (UNITS // W) == 0 or mode == "os"
    g = geo(W)
    ka = kargs(W)
    so = {n: 4 + ka.off[n] // 4 for n, _ in ka.args}               # kernarg dword -> SGPR (s[4:] = the kernargs)
    S_PART, S_RES, S_W, S_OUT, S_ROUT = (so[n] for n in ("part", "res", "w", "out", "res_out"))
    S_LAND = [so[f"land{d}"] for d in range(W)]
    S_FLG, S_M, S_ME, S_EPS = so["flg"], so["m"], so["me"], so["eps"]
    nka = (ka.size + 3) // 4
    s0 = 4 + nka + (4 + nka) % 2                                    # first free (even) SGPR
    S_ROW, S_SEQ, S_PAR = s0, s0 + 1, s0 + 2
    S_LSELF = s0 + 4                                                # pair
    S_T = s0 + 6                                                    # 8 temps
    S_X = s0 + 14                                                   # pair
    S_EXEC = s0 + 16                                                # pair
    S_POLL = s0 + 18
    S_EX2 = s0 + 20                                                 # pair
    nsg = s0 + 24
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    U = 4
    V_TID, V_W = 0, 1
    VO = 4                                    # 4..7: 12 u byte offsets (rows), 8..11: 16 u
    VS = 12                                   # 16 (t & (sl - 1)) (two-shot slice offset)
    VP = 16                                   # 4 x 4: my units (data + seq)
    VR = 32                                   # 4 x 4: residual -> res_out (3 used)
    VW = 48                                   # 4 x 4: weight
    VL = 64                                   # W x 4 x 4 (one-shot) / W x 4 (two-shot owner) landed units
    VA = VL + 16 * W                          # 24 f32
    VT = VA + 24                              # temps (8)
    nv = VT + 8
    # kernargs: dwordx16 loads then dwords (the SGPR file is filled in order)
    o = 0
    while o < nka:                            # descending powers of two: every destination stays aligned
        n = 16
        while n > nka - o:
            n //= 2
        if n == 1:
            A(f"  s_load_dword s{4 + o}, s[0:1], {4 * o:#x}")
        else:
            A(f"  s_load_dwordx{n} s[{4 + o}:{4 + o + n - 1}], s[0:1], {4 * o:#x}")
        o += n
    A(f"  s_mov_b32 s{S_ROW}, s2")
    for k in range(U):
        A(f"  v_add_u32 v{VT}, {256 * k}, v{V_TID}")
        A(f"  v_mul_u32_u24 v{VO + k}, 12, v{VT}")
        A(f"  v_lshlrev_b32 v{VO + 4 + k}, 4, v{VT}")
    if mode == "ts":
        A(f"  v_and_b32 v{VS}, {g['sl'] - 1}, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VS}, 4, v{VS}")
    A(f"  v_lshrrev_b32 v{V_W}, 6, v{V_TID}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_ROW}, s{S_M}")
    A("  s_cbranch_scc1 .Lexit")
    # my landing (land[me])
    for d in range(W):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cselect_b64 s[{S_LSELF}:{S_LSELF + 1}], s[{S_LAND[d]}:{S_LAND[d] + 1}], s[{S_LSELF}:{S_LSELF + 1}]")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {CTR_OFF}")
    A(f"  s_load_dword s{S_SEQ}, s[{S_FLG}:{S_FLG + 1}], s{S_T} glc")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    for base, dst in ((S_PART, VP), (S_RES, VR), (None, VW)):
        if base is not None:
            A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
            A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
        sb = f"s[{S_X}:{S_X + 1}]" if base is not None else f"s[{S_W}:{S_W + 1}]"
        for k in range(U):
            A(f"  global_load_dwordx3 v[{dst + 4 * k}:{dst + 4 * k + 2}], v{VO + k}, {sb}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S_SEQ}, s{S_SEQ}, 1")
    A(f"  s_and_b32 s{S_PAR}, s{S_SEQ}, 1")
    for k in range(U):
        A(f"  v_mov_b32 v{VP + 4 * k + 3}, s{S_SEQ}")
    A(f"  s_waitcnt vmcnt({2 * U})")                                # my units (the first U of 3 U loads)

    def bf16_pair(x, lo, hi):
        A(f"  v_lshlrev_b32 v{lo}, 16, v{x}")
        A(f"  v_and_b32 v{hi}, 0xffff0000, v{x}")

    def poll_ready(regs_seq, done_label, fail_label, loop_label):
        """exec-masked: all lanes' seq dwords in regs_seq equal the seq -> done_label, else retry / fail"""
        A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
        A(f"  s_mov_b64 s[{S_EXEC}:{S_EXEC + 1}], exec")
        for r in regs_seq:
            A(f"  v_cmp_eq_u32 s[{S_T + 6}:{S_T + 7}], v{VT}, v{r}")
            A(f"  s_and_b64 s[{S_EXEC}:{S_EXEC + 1}], s[{S_EXEC}:{S_EXEC + 1}], s[{S_T + 6}:{S_T + 7}]")
        A(f"  s_cmp_eq_u64 s[{S_EXEC}:{S_EXEC + 1}], exec")
        A(f"  s_cbranch_scc1 {done_label}")
        if POLLS:
            A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
            A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
            A(f"  s_cbranch_scc1 {fail_label}")
        A("  s_sleep 0")
        A(f"  s_branch {loop_label}")

    def timeout(label, back):
        A(f"{label}:")
        A(f"  s_mov_b64 s[{S_T + 6}:{S_T + 7}], exec")             # (S_EX2 may hold the full mask: two-shot owner)
        A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
        A("  s_and_b64 exec, exec, vcc")
        A(f"  s_lshl_b32 s{S_T + 3}, s{S_ROW}, 2")
        A(f"  v_mov_b32 v{VT + 1}, s{S_T + 3}")
        A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
        A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S_FLG}:{S_FLG + 1}] offset:{ERR_OFF}")
        A(f"  s_mov_b64 exec, s[{S_T + 6}:{S_T + 7}]")
        A(f"  s_branch {back}")

    def rank_sum_into(units_of, k, lo, hi, j):
        """fp32 rank-order sum of the W landed dwords units_of(src) word j -> (lo, hi)"""
        for src in range(W):
            x = units_of(src) + j
            bf16_pair(x, VT, VT + 1)
            if src == 0:
                A(f"  v_mov_b32 v{lo}, v{VT}")
                A(f"  v_mov_b32 v{hi}, v{VT + 1}")
            else:
                A(f"  v_add_f32 v{lo}, v{lo}, v{VT}")
                A(f"  v_add_f32 v{hi}, v{hi}, v{VT + 1}")

    def add_res(lo, hi, r):
        """(lo, hi) = bf16(bf16(lo, hi) + res word r); r <- the bf16 pair (res_out); (lo, hi) its f32 values"""
        A(f"  v_cvt_pk_bf16_f32 v{VT + 2}, v{lo}, v{hi}")
        bf16_pair(VT + 2, lo, hi)
        bf16_pair(r, VT, VT + 1)
        A(f"  v_add_f32 v{lo}, v{lo}, v{VT}")
        A(f"  v_add_f32 v{hi}, v{hi}, v{VT + 1}")
        A(f"  v_cvt_pk_bf16_f32 v{r}, v{lo}, v{hi}")
        bf16_pair(r, lo, hi)

    if mode == "os":
        # slot [par][src][row]: ((par W + src) OS_ROWS + row) UNITS 16
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ME}")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {OS_ROWS}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ROW}")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {UNITS * 16}")
        for d in range(W):
            A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
            A(f"  s_cbranch_scc1 .Lnopush{d}")
            A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 2}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
            for k in range(U):
                A(f"  global_store_dwordx4 v{VO + 4 + k}, v[{VP + 4 * k}:{VP + 4 * k + 3}], s[{S_X}:{S_X + 1}] sc1")
            A(f".Lnopush{d}:")
        for d in range(W):
            A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
            A(f"  s_cbranch_scc0 .Lnomine{d}")
            for i in range(4 * U):
                A(f"  v_mov_b32 v{VL + 16 * d + i}, v{VP + i}")
            A(f".Lnomine{d}:")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W * OS_ROWS * UNITS * 16}")
        A(f"  s_mul_i32 s{S_T + 3}, s{S_ROW}, {UNITS * 16}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")       # [par][0][row]
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        A(".Lpoll:")
        A(f"  s_mov_b32 s{S_T + 4}, s{S_T + 2}")
        for src in range(W):
            A(f"  s_cmp_eq_u32 s{S_ME}, {src}")
            A(f"  s_cbranch_scc1 .Lpl{src}")
            A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 4}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
            for k in range(U):
                d = VL + 16 * src + 4 * k
                A(f"  global_load_dwordx4 v[{d}:{d + 3}], v{VO + 4 + k}, s[{S_X}:{S_X + 1}] sc1")
            A(f".Lpl{src}:")
            A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {OS_ROWS * UNITS * 16}")
        A("  s_waitcnt vmcnt(0)")
        poll_ready([VL + 16 * src + 4 * k + 3 for src in range(W) for k in range(U)], ".Lready", ".Ltimeout", ".Lpoll")
        timeout(".Ltimeout", ".Lready")
        A(".Lready:")
        for k in range(U):
            for j in range(3):
                lo, hi = VA + 6 * k + 2 * j, VA + 6 * k + 2 * j + 1
                rank_sum_into(lambda src: VL + 16 * src + 4 * k, k, lo, hi, j)
                add_res(lo, hi, VR + 4 * k + j)
    else:
        sl = g["sl"]
        per = 256 // sl                       # slices per k (2 at W 8)
        # phase 1: unit k of thread t (slice per * k + t // sl) -> owner's landing1 [par][me][row][t % sl]
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ME}")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {MAXM}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ROW}")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {sl * 16}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g['t1_off']}")
        A(f"  s_mov_b64 s[{S_EX2}:{S_EX2 + 1}], exec")
        for k in range(U):
            for h in range(per):
                d = per * k + h
                A(f"  v_lshrrev_b32 v{VT}, {sl.bit_length() - 1}, v{V_TID}")
                A(f"  v_cmp_eq_u32 vcc, {h}, v{VT}")
                A("  s_and_b64 exec, exec, vcc")
                A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 2}")
                A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
                A(f"  global_store_dwordx4 v{VS}, v[{VP + 4 * k}:{VP + 4 * k + 3}], s[{S_X}:{S_X + 1}] sc1")
                A(f"  s_mov_b64 exec, s[{S_EX2}:{S_EX2 + 1}]")
        # owner: k0 = me / per, lanes h0 = me % per: poll landing1 [par][src][row][t % sl] for every src, sum, + res
        A(f"  s_lshr_b32 s{S_T + 5}, s{S_ME}, {per.bit_length() - 1}")          # k0
        A(f"  s_and_b32 s{S_T + 4}, s{S_ME}, {per - 1}")                        # h0
        A(f"  v_lshrrev_b32 v{VT}, {sl.bit_length() - 1}, v{V_TID}")
        A(f"  v_cmp_eq_u32 vcc, s{S_T + 4}, v{VT}")
        A(f"  s_and_b64 exec, exec, vcc")
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W * MAXM * sl * 16}")
        A(f"  s_mul_i32 s{S_T + 3}, s{S_ROW}, {sl * 16}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g['t1_off']}")                 # [par][0][row]
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        A(".Lpoll1:")
        A(f"  s_mov_b32 s{S_T + 3}, s{S_T + 2}")
        for src in range(W):
            A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 3}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
            A(f"  global_load_dwordx4 v[{VL + 4 * src}:{VL + 4 * src + 3}], v{VS}, s[{S_X}:{S_X + 1}] sc1")
            A(f"  s_add_u32 s{S_T + 3}, s{S_T + 3}, {MAXM * sl * 16}")
        A("  s_waitcnt vmcnt(0)")
        poll_ready([VL + 4 * src + 3 for src in range(W)], ".Lready1", ".Ltimeout1", ".Lpoll1")
        timeout(".Ltimeout1", ".Lready1")
        A(".Lready1:")
        # the owned unit: k0 is scalar; the residual / result registers of unit k0 (VR + 4 k0): branch per k
        for k in range(U):
            A(f"  s_cmp_eq_u32 s{S_T + 5}, {k}")
            A(f"  s_cbranch_scc0 .Lnk{k}")
            for j in range(3):
                lo, hi = VA + 2 * j, VA + 2 * j + 1
                rank_sum_into(lambda src: VL + 4 * src, k, lo, hi, j)
                add_res(lo, hi, VR + 4 * k + j)
                A(f"  v_mov_b32 v{VP + j}, v{VR + 4 * k + j}")              # the res_out unit to push
            A(f".Lnk{k}:")
        A(f"  v_mov_b32 v{VP + 3}, s{S_SEQ}")
        # push the owned unit to every rank's landing2 [par][row][u], u = t + 256 k0
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {MAXM * UNITS * 16}")
        A(f"  s_mul_i32 s{S_T + 3}, s{S_ROW}, {UNITS * 16}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g['t2_off']}")
        A(f"  s_lshl_b32 s{S_T + 3}, s{S_T + 5}, 12")                          # 256 k0 16
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")
        A(f"  v_lshlrev_b32 v{VT}, 4, v{V_TID}")
        for d in range(W):
            A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 2}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
            A(f"  global_store_dwordx4 v{VT}, v[{VP}:{VP + 3}], s[{S_X}:{S_X + 1}] sc1")
        A(f"  s_mov_b64 exec, s[{S_EX2}:{S_EX2 + 1}]")
        A("  s_waitcnt vmcnt(0)")
        # phase 2: every thread polls its 4 units of the row in landing2 [par][row]
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {MAXM * UNITS * 16}")
        A(f"  s_mul_i32 s{S_T + 3}, s{S_ROW}, {UNITS * 16}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 3}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g['t2_off']}")
        A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 2}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        A(".Lpoll2:")
        for k in range(U):
            A(f"  global_load_dwordx4 v[{VL + 4 * k}:{VL + 4 * k + 3}], v{VO + 4 + k}, s[{S_X}:{S_X + 1}] sc1")
        A("  s_waitcnt vmcnt(0)")
        poll_ready([VL + 4 * k + 3 for k in range(U)], ".Lready2", ".Ltimeout2", ".Lpoll2")
        timeout(".Ltimeout2", ".Lready2")
        A(".Lready2:")
        for k in range(U):
            for j in range(3):
                lo, hi = VA + 6 * k + 2 * j, VA + 6 * k + 2 * j + 1
                A(f"  v_mov_b32 v{VR + 4 * k + j}, v{VL + 4 * k + j}")        # res_out
                bf16_pair(VR + 4 * k + j, lo, hi)
    # RMSNorm of the row (VA: 24 f32 a thread)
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
            bf16_pair(wv, VT, VT + 1)
            A(f"  v_mul_f32 v{lo}, v{lo}, v{VT}")
            A(f"  v_mul_f32 v{hi}, v{hi}, v{VT + 1}")
            A(f"  v_cvt_pk_bf16_f32 v{VP + 4 * k + j}, v{lo}, v{hi}")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    for base, src_ in ((S_OUT, VP), (S_ROUT, VR)):
        A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
        for k in range(U):
            A(f"  global_store_dwordx3 v{VO + k}, v[{src_ + 4 * k}:{src_ + 4 * k + 2}], s[{S_X}:{S_X + 1}]")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
    A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  v_mov_b32 v{VT + 1}, s{S_T}")
    A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S_FLG}:{S_FLG + 1}] offset:{CTR_OFF}")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(".Lexit:")
    A("  s_endpgm")
    name = name or f"arn8_{mode}_w{W}"
    return dict(name=name, src=kernel_source(name, c, ka, lds=16, vgprs=nv, agprs=0, sgprs=nsg, block=256), ka=ka)


# ---------------------------------------------------------------- ts3: the payload is the ready mark
# The two-shot with 8 B units of pure data (no seq dword): landings hold SENT until a push lands, a sender rewrites
# payload dwords equal to SENT to 0 (a bf16 pair of -1.2e-38: numerically nil), the reader polls until none is SENT,
# then writes SENT back (system scope). A row = 1536 units of 8 B; thread t (wave w, lane l): units u = t + 256 k
# (k < 6), so the 64 units of (w, k) lie in one slice (192 units: group w + 4 k, slice (w + 4 k) // 3): one destination
# a wave a unit. Per link 2 / W of a row of pure data (ts: 4/3 of that). W = 8 only.
SENT = 0x80808080
U3 = ROWB // 8                       # 1536 units a row
SL3 = U3 // 8                        # 192 a slice


SG3 = SL3 // 16                      # p8: scale groups a slice (16 units = 64 values a scale)


def geo3(g):
    """ts3's landings after the other modes': [par][src][row][SL3 x 8 B], [par][row][U3 x 8 B]; p8's phase 1:
    [par][src][row][SL3 x 4 B] fp8, [par][src][row][SG3 x 4 B] scales"""
    t31 = g["land"]
    t32 = t31 + 2 * 8 * MAXM * SL3 * 8
    t3p = t32 + 2 * MAXM * U3 * 8
    t3s = t3p + 2 * 8 * MAXM * SL3 * 4
    return dict(t31=t31, t32=t32, t3p=t3p, t3s=t3s, end=t3s + 2 * 8 * MAXM * SG3 * 4)


def source_ts3(W=8, name="arn8_ts3_w8", q8=False, p8=False):
    """q8: the normed row also quantized for the next FP8 block-scale GEMM (qkv_a), vLLM's dynamic 1 x 128 rule:
    xq [row][6144] fp8, xs [row][48] f32 (a 128-block = 32 units = 32 lanes of a k).
    p8: phase 1 (the partials to the slice owners) in fp8 e4m3, a scale per 16 lanes (64 values: amax / 448, floored
    at 1e-30), half its bytes; the owner dequantizes and sums in rank order in fp32; phase 2 (the rounded sum +
    residual) stays bf16, so every rank keeps the same exact residual"""
    assert W == 8
    g = geo(W)
    g3 = geo3(g)
    ka = kargs(W, q8)
    so = {n: 4 + ka.off[n] // 4 for n, _ in ka.args}
    S_PART, S_RES, S_W, S_OUT, S_ROUT = (so[n] for n in ("part", "res", "w", "out", "res_out"))
    S_LAND = [so[f"land{d}"] for d in range(W)]
    S_FLG, S_M, S_ME, S_EPS = so["flg"], so["m"], so["me"], so["eps"]
    nka = (ka.size + 3) // 4
    b = 4 + nka + (4 + nka) % 2
    S_ROW, S_SEQ, S_PAR, S_WAVE = b, b + 1, b + 2, b + 3
    S_LSELF = b + 4
    S_T = b + 6                       # 8 temps
    S_X = b + 14
    S_EXEC = b + 16
    S_POLL = b + 18
    S_ACC = b + 20
    S_DP = b + 22
    S_SR = b + 24
    S_D = b + 25
    S_EX2 = b + 26
    nsg = b + 32
    c = []
    A = c.append

    def nops(n):
        for _ in range(n // 8):
            A("  s_nop 7")
        if n % 8:
            A(f"  s_nop {n % 8 - 1}")

    V_TID, V_W = 0, 1
    VO = 2                            # 6: 8 u
    VP, VR, VW = 8, 20, 32            # 6 x 2 each: part / residual -> res_out / weight
    VL = 44                           # 6 x 2: phase 2's landed units
    VS8 = 56                          # 8 x 2: the owner's landed pieces
    VA = 72                           # 24 f32
    VT = 96                           # 8 temps
    VSN, VZ = 104, 106                # SENT pair, zero
    nv = 108
    S_EXL = b + 30                    # p8: lanes 0 / 16 / 32 / 48 (a scale group's first)
    o = 0
    while o < nka:
        n = 16
        while n > nka - o:
            n //= 2
        A(f"  s_load_dword s{4 + o}, s[0:1], {4 * o:#x}" if n == 1 else
          f"  s_load_dwordx{n} s[{4 + o}:{4 + o + n - 1}], s[0:1], {4 * o:#x}")
        o += n
    A(f"  s_mov_b32 s{S_ROW}, s2")
    for k in range(6):
        A(f"  v_add_u32 v{VT}, {256 * k}, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VO + k}, 3, v{VT}")
    A(f"  v_lshrrev_b32 v{V_W}, 6, v{V_TID}")
    A(f"  v_readfirstlane_b32 s{S_WAVE}, v{V_TID}")
    A(f"  s_lshr_b32 s{S_WAVE}, s{S_WAVE}, 6")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_cmp_ge_u32 s{S_ROW}, s{S_M}")
    A("  s_cbranch_scc1 .Lexit")
    for d in range(W):
        A(f"  s_cmp_eq_u32 s{S_ME}, {d}")
        A(f"  s_cselect_b64 s[{S_LSELF}:{S_LSELF + 1}], s[{S_LAND[d]}:{S_LAND[d] + 1}], s[{S_LSELF}:{S_LSELF + 1}]")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  s_add_u32 s{S_T}, s{S_T}, {CTR_OFF}")
    A(f"  s_load_dword s{S_SEQ}, s[{S_FLG}:{S_FLG + 1}], s{S_T} glc")
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    for base, dst in ((S_PART, VP), (S_RES, VR), (None, VW)):
        if base is not None:
            A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
            A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
        sb = f"s[{S_X}:{S_X + 1}]" if base is not None else f"s[{S_W}:{S_W + 1}]"
        for k in range(6):
            A(f"  global_load_dwordx2 v[{dst + 2 * k}:{dst + 2 * k + 1}], v{VO + k}, {sb}")
    A("  s_waitcnt lgkmcnt(0)")
    A(f"  s_add_u32 s{S_SEQ}, s{S_SEQ}, 1")
    A(f"  s_and_b32 s{S_PAR}, s{S_SEQ}, 1")
    A(f"  s_mov_b32 s{S_SR}, {SENT:#x}")
    A(f"  v_mov_b32 v{VSN}, s{S_SR}")
    A(f"  v_mov_b32 v{VSN + 1}, s{S_SR}")
    A(f"  v_mov_b32 v{VZ}, 0")
    A("  s_waitcnt vmcnt(0)")
    if p8:
        A(f"  s_mov_b32 s{S_EXL}, 0x10001")
        A(f"  s_mov_b32 s{S_EXL + 1}, 0x10001")
        A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")      # saturating fp8 converts
    else:
        for x in range(VP, VP + 12):                                # the payload: no SENT dword
            A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{x}")
            A(f"  v_cndmask_b32 v{x}, v{x}, v{VZ}, vcc")

    def dest(k):
        """S_D = slice of (wave, k) = ((wave + 4 k) 11) >> 5 (= // 3 below 24); S_DP = land[S_D]"""
        A(f"  s_add_u32 s{S_D}, s{S_WAVE}, {4 * k}")
        A(f"  s_mul_i32 s{S_D}, s{S_D}, 11")
        A(f"  s_lshr_b32 s{S_D}, s{S_D}, 5")
        for d in range(W):
            A(f"  s_cmp_eq_u32 s{S_D}, {d}")
            A(f"  s_cselect_b64 s[{S_DP}:{S_DP + 1}], s[{S_LAND[d]}:{S_LAND[d] + 1}], s[{S_DP}:{S_DP + 1}]")
        A(f"  s_mul_i32 s{S_T + 3}, s{S_D}, {SL3 * 8}")
        A(f"  v_subrev_u32 v{VT + 1}, s{S_T + 3}, v{VO + k}")       # 8 (u - 192 d): the slot in the slice

    # phase 1: unit k -> landing1 of its slice's owner [par][me][row][u - 192 d]
    A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ME}")
    A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {MAXM}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_ROW}")                 # (par W + me) MAXM + row
    if p8:
        A(f"  s_mul_i32 s{S_T + 6}, s{S_T + 2}, {SG3 * 4}")
        A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, {g3['t3s']}")           # scales [par][me][row]
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {SL3 * 4}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g3['t3p']}")           # fp8 [par][me][row]
    else:
        A(f"  s_mul_i32 s{S_T + 2}, s{S_T + 2}, {SL3 * 8}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g3['t31']}")
    for k in range(6):
        dest(k)
        A(f"  s_add_u32 s{S_X}, s{S_DP}, s{S_T + 2}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_DP + 1}, 0")
        if not p8:
            A(f"  global_store_dwordx2 v{VT + 1}, v[{VP + 2 * k}:{VP + 2 * k + 1}], s[{S_X}:{S_X + 1}] sc1")
            continue
        # the 16-lane group's scale: amax of its 64 values / 448 (>= 1e-30); 4 values -> an fp8 dword (SENT -> 0)
        ax, t1, t2, sc, iv, pq = VA, VA + 1, VA + 2, VA + 3, VA + 4, VA + 5
        A(f"  v_and_b32 v{ax}, 0x7fff7fff, v{VP + 2 * k}")
        A(f"  v_and_b32 v{t1}, 0x7fff7fff, v{VP + 2 * k + 1}")
        A(f"  v_pk_max_u16 v{ax}, v{ax}, v{t1}")
        A(f"  v_lshlrev_b32 v{t1}, 16, v{ax}")
        A(f"  v_and_b32 v{t2}, 0xffff0000, v{ax}")
        A(f"  v_max_f32 v{ax}, v{t1}, v{t2}")
        for n in (8, 4, 2, 1):
            nops(2)
            A(f"  v_max_f32_dpp v{ax}, v{ax}, v{ax} row_ror:{n} row_mask:0xf bank_mask:0xf")
        A(f"  v_mul_f32 v{sc}, 0x3b124925, v{ax}")                      # x 1 / 448
        A(f"  v_max_f32 v{sc}, 0x0da24260, v{sc}")                      # 1e-30
        A(f"  v_rcp_f32 v{t1}, v{sc}")
        nops(1)
        A(f"  v_fma_f32 v{t2}, -v{sc}, v{t1}, 1.0")
        A(f"  v_fma_f32 v{iv}, v{t2}, v{t1}, v{t1}")
        for e in range(2):
            src = VP + 2 * k + e
            A(f"  v_lshlrev_b32 v{t1}, 16, v{src}")
            A(f"  v_and_b32 v{t2}, 0xffff0000, v{src}")
            A(f"  v_mul_f32 v{t1}, v{t1}, v{iv}")
            A(f"  v_mul_f32 v{t2}, v{t2}, v{iv}")
            A(f"  v_cvt_pk_fp8_f32 v{pq}, v{t1}, v{t2}" + (" op_sel:[0,0,1]" if e else ""))
        nops(1)
        A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{pq}")
        A(f"  v_cndmask_b32 v{pq}, v{pq}, v{VZ}, vcc")
        A(f"  v_lshrrev_b32 v{t1}, 1, v{VT + 1}")                       # 4 B slots
        A(f"  global_store_dword v{t1}, v{pq}, s[{S_X}:{S_X + 1}] sc1")
        A(f"  s_add_u32 s{S_X}, s{S_DP}, s{S_T + 6}")
        A(f"  s_addc_u32 s{S_X + 1}, s{S_DP + 1}, 0")
        A(f"  v_lshrrev_b32 v{t1}, 5, v{VT + 1}")                       # 4 (slot / 16) (group-first lanes)
        A(f"  s_mov_b64 s[{S_EXEC}:{S_EXEC + 1}], exec")
        A(f"  s_mov_b64 exec, s[{S_EXL}:{S_EXL + 1}]")
        A(f"  global_store_dword v{t1}, v{sc}, s[{S_X}:{S_X + 1}] sc1")
        A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    # owner: the (wave, k) groups of my slice: poll the W pieces, sum in rank order, + residual -> push to every rank
    A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W * MAXM * SL3 * 8}")
    A(f"  s_mul_i32 s{S_T + 4}, s{S_ROW}, {SL3 * 8}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 4}")
    A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g3['t31']}")             # landing1 [par][0][row]
    if p8:
        A(f"  s_mul_i32 s{S_T + 2}, s{S_PAR}, {W * MAXM * SL3 * 4}")
        A(f"  s_mul_i32 s{S_T + 4}, s{S_ROW}, {SL3 * 4}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, s{S_T + 4}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_T + 2}, {g3['t3p']}")         # fp8 [par][0][row]
        A(f"  s_mul_i32 s{S_T + 6}, s{S_PAR}, {W * MAXM * SG3 * 4}")
        A(f"  s_mul_i32 s{S_T + 4}, s{S_ROW}, {SG3 * 4}")
        A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, s{S_T + 4}")
        A(f"  s_add_u32 s{S_T + 6}, s{S_T + 6}, {g3['t3s']}")         # scales [par][0][row]
    A(f"  s_mul_i32 s{S_T + 5}, s{S_PAR}, {MAXM * U3 * 8}")
    A(f"  s_mul_i32 s{S_T + 4}, s{S_ROW}, {U3 * 8}")
    A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, s{S_T + 4}")
    A(f"  s_add_u32 s{S_T + 5}, s{S_T + 5}, {g3['t32']}")             # landing2 [par][row]
    for k in range(6):
        dest(k)
        A(f"  s_cmp_eq_u32 s{S_D}, s{S_ME}")
        A(f"  s_cbranch_scc0 .Lnown{k}")
        A(f"  s_mov_b32 s{S_POLL}, {POLLS}")
        if p8:
            A(f"  v_lshrrev_b32 v{VT + 2}, 1, v{VT + 1}")                 # the fp8 dword's slot
            A(f"  v_lshrrev_b32 v{VT + 3}, 7, v{VT + 1}")
            A(f"  v_lshlrev_b32 v{VT + 3}, 2, v{VT + 3}")                 # its scale's
        A(f".Lpo{k}:")
        A(f"  s_mov_b32 s{S_T + 4}, s{S_T + 2}")
        if p8:
            A(f"  s_mov_b32 s{S_T + 7}, s{S_T + 6}")
        for src in range(W):
            A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 4}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
            if p8:
                A(f"  global_load_dword v{VS8 + src}, v{VT + 2}, s[{S_X}:{S_X + 1}] sc1")
                A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXM * SL3 * 4}")
                A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 7}")
                A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
                A(f"  global_load_dword v{VS8 + W + src}, v{VT + 3}, s[{S_X}:{S_X + 1}] sc1")
                A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, {MAXM * SG3 * 4}")
                continue
            A(f"  global_load_dwordx2 v[{VS8 + 2 * src}:{VS8 + 2 * src + 1}], v{VT + 1}, s[{S_X}:{S_X + 1}] sc1")
            A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXM * SL3 * 8}")
        A("  s_waitcnt vmcnt(0)")
        A(f"  s_mov_b64 s[{S_ACC}:{S_ACC + 1}], 0")
        for x in range(VS8, VS8 + 2 * W):
            A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{x}")
            A(f"  s_or_b64 s[{S_ACC}:{S_ACC + 1}], s[{S_ACC}:{S_ACC + 1}], vcc")
        A(f"  s_cmp_eq_u64 s[{S_ACC}:{S_ACC + 1}], 0")
        A(f"  s_cbranch_scc1 .Lgo{k}")
        if POLLS:
            A(f"  s_sub_u32 s{S_POLL}, s{S_POLL}, 1")
            A(f"  s_cmp_eq_u32 s{S_POLL}, 0")
            A(f"  s_cbranch_scc1 .Lto{k}")
        A("  s_sleep 0")
        A(f"  s_branch .Lpo{k}")
        A(f".Lto{k}:")
        _err3(A, S_ROW, S_SEQ, S_FLG, S_EX2, VT, V_TID)
        A(f".Lgo{k}:")
        # reset the pieces read, then h = bf16(bf16(sum in rank order) + res): VR + 2 k (res_out) and the push
        A(f"  s_mov_b32 s{S_T + 4}, s{S_T + 2}")
        if p8:
            A(f"  s_mov_b32 s{S_T + 7}, s{S_T + 6}")
        for src in range(W):
            A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 4}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
            if p8:
                A(f"  global_store_dword v{VT + 2}, v{VSN}, s[{S_X}:{S_X + 1}] sc0 sc1")
                A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXM * SL3 * 4}")
                A(f"  s_add_u32 s{S_X}, s{S_LSELF}, s{S_T + 7}")
                A(f"  s_addc_u32 s{S_X + 1}, s{S_LSELF + 1}, 0")
                A(f"  global_store_dword v{VT + 3}, v{VSN}, s[{S_X}:{S_X + 1}] sc0 sc1")
                A(f"  s_add_u32 s{S_T + 7}, s{S_T + 7}, {MAXM * SG3 * 4}")
                continue
            A(f"  global_store_dwordx2 v{VT + 1}, v[{VSN}:{VSN + 1}], s[{S_X}:{S_X + 1}] sc0 sc1")
            A(f"  s_add_u32 s{S_T + 4}, s{S_T + 4}, {MAXM * SL3 * 8}")
        for j in range(2):
            lo, hi = (VA, VA + 1) if p8 else (VT + 2, VT + 3)
            for src in range(W):
                if p8:                                               # fp8 pair j of the dword x its scale
                    x = VS8 + src
                    if j:
                        A(f"  v_lshrrev_b32 v{VT + 6}, 16, v{x}")
                    A(f"  v_cvt_pk_f32_fp8 v[{VT + 4}:{VT + 5}], v{VT + 6 if j else x}")
                    nops(1)
                    if src == 0:
                        A(f"  v_mul_f32 v{lo}, v{VT + 4}, v{VS8 + W + src}")
                        A(f"  v_mul_f32 v{hi}, v{VT + 5}, v{VS8 + W + src}")
                    else:
                        A(f"  v_fmac_f32 v{lo}, v{VT + 4}, v{VS8 + W + src}")
                        A(f"  v_fmac_f32 v{hi}, v{VT + 5}, v{VS8 + W + src}")
                    continue
                x = VS8 + 2 * src + j
                A(f"  v_lshlrev_b32 v{VT + 4}, 16, v{x}")
                A(f"  v_and_b32 v{VT + 5}, 0xffff0000, v{x}")
                if src == 0:
                    A(f"  v_mov_b32 v{lo}, v{VT + 4}")
                    A(f"  v_mov_b32 v{hi}, v{VT + 5}")
                else:
                    A(f"  v_add_f32 v{lo}, v{lo}, v{VT + 4}")
                    A(f"  v_add_f32 v{hi}, v{hi}, v{VT + 5}")
            r = VR + 2 * k + j
            A(f"  v_cvt_pk_bf16_f32 v{VT + 6}, v{lo}, v{hi}")
            A(f"  v_lshlrev_b32 v{lo}, 16, v{VT + 6}")
            A(f"  v_and_b32 v{hi}, 0xffff0000, v{VT + 6}")
            A(f"  v_lshlrev_b32 v{VT + 4}, 16, v{r}")
            A(f"  v_and_b32 v{VT + 5}, 0xffff0000, v{r}")
            A(f"  v_add_f32 v{lo}, v{lo}, v{VT + 4}")
            A(f"  v_add_f32 v{hi}, v{hi}, v{VT + 5}")
            A(f"  v_cvt_pk_bf16_f32 v{r}, v{lo}, v{hi}")
            A(f"  v_cmp_eq_u32 vcc, s{S_SR}, v{r}")
            A(f"  v_cndmask_b32 v{r}, v{r}, v{VZ}, vcc")
        for d in range(W):
            A(f"  s_add_u32 s{S_X}, s{S_LAND[d]}, s{S_T + 5}")
            A(f"  s_addc_u32 s{S_X + 1}, s{S_LAND[d] + 1}, 0")
            A(f"  global_store_dwordx2 v{VO + k}, v[{VR + 2 * k}:{VR + 2 * k + 1}], s[{S_X}:{S_X + 1}] sc1")
        A(f".Lnown{k}:")
    A("  s_waitcnt vmcnt(0)")
    # phase 2: my 6 units of the whole row from landing2 [par][row]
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
    A("  s_sleep 0")
    A("  s_branch .Lp2")
    A(".Lt2:")
    _err3(A, S_ROW, S_SEQ, S_FLG, S_EX2, VT, V_TID)
    A(".Lg2:")
    for k in range(6):
        A(f"  global_store_dwordx2 v{VO + k}, v[{VSN}:{VSN + 1}], s[{S_X}:{S_X + 1}] sc0 sc1")
    for k in range(6):
        for j in range(2):
            lo, hi = VA + 4 * k + 2 * j, VA + 4 * k + 2 * j + 1
            A(f"  v_mov_b32 v{VR + 2 * k + j}, v{VL + 2 * k + j}")
            A(f"  v_lshlrev_b32 v{lo}, 16, v{VL + 2 * k + j}")
            A(f"  v_and_b32 v{hi}, 0xffff0000, v{VL + 2 * k + j}")
    # RMSNorm of the row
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
    A(f"  s_mul_i32 s{S_T + 1}, s{S_ROW}, {ROWB}")
    for base, src_ in ((S_OUT, VP), (S_ROUT, VR)):
        A(f"  s_add_u32 s{S_X}, s{base}, s{S_T + 1}")
        A(f"  s_addc_u32 s{S_X + 1}, s{base + 1}, 0")
        for k in range(6):
            A(f"  global_store_dwordx2 v{VO + k}, v[{src_ + 2 * k}:{src_ + 2 * k + 1}], s[{S_X}:{S_X + 1}]")
    if q8:
        S_XQ, S_XS = so["xq"], so["xs"]
        ax, tl, th, ay, iv, sc, oq = VA, VA + 1, VA + 2, VA + 3, VA + 4, VA + 5, VA + 6
        A(f"  s_mul_i32 s{S_T + 2}, s{S_ROW}, {H}")
        A(f"  s_add_u32 s{S_T + 2}, s{S_XQ}, s{S_T + 2}")
        A(f"  s_addc_u32 s{S_T + 3}, s{S_XQ + 1}, 0")                  # xq row
        A(f"  s_mul_i32 s{S_T + 4}, s{S_ROW}, {H // 128 * 4}")
        A(f"  s_add_u32 s{S_T + 4}, s{S_XS}, s{S_T + 4}")
        A(f"  s_addc_u32 s{S_T + 5}, s{S_XS + 1}, 0")                  # xs row
        A(f"  v_lshrrev_b32 v{VA + 7}, 5, v{V_TID}")
        A(f"  v_lshlrev_b32 v{VA + 7}, 2, v{VA + 7}")                   # 4 (t / 32)
        A(f"  v_and_b32 v{VA + 8}, 31, v{V_TID}")
        A(f"  v_cmp_eq_u32 s[{S_EX2}:{S_EX2 + 1}], 0, v{VA + 8}")       # the block's first lane stores its scale
        for k in range(6):
            A(f"  v_and_b32 v{ax}, 0x7fff7fff, v{VP + 2 * k}")
            A(f"  v_and_b32 v{tl}, 0x7fff7fff, v{VP + 2 * k + 1}")
            A(f"  v_pk_max_u16 v{ax}, v{ax}, v{tl}")
            A(f"  v_lshlrev_b32 v{tl}, 16, v{ax}")
            A(f"  v_and_b32 v{th}, 0xffff0000, v{ax}")
            A(f"  v_max_f32 v{ax}, v{tl}, v{th}")
            for n in (8, 4, 2, 1):
                nops(2)
                A(f"  v_max_f32_dpp v{ax}, v{ax}, v{ax} row_ror:{n} row_mask:0xf bank_mask:0xf")
            A(f"  v_mov_b32 v{ay}, v{ax}")
            nops(2)
            A(f"  v_permlane16_swap_b32 v{ax}, v{ay}")
            nops(4)
            A(f"  v_max_f32 v{ax}, v{ax}, v{ay}")
            A(f"  v_max_f32 v{ax}, 0x2edbe6ff, v{ax}")                  # 1e-10 (vLLM's eps; FLT_MIN: 0 x inf NaN)
            A(f"  v_mul_f32 v{sc}, 0x3b124925, v{ax}")                  # x 1 / 448: the dequant scale
            A(f"  v_rcp_f32 v{ay}, v{sc}")
            nops(1)
            A(f"  v_fma_f32 v{tl}, -v{sc}, v{ay}, 1.0")
            A(f"  v_fma_f32 v{iv}, v{tl}, v{ay}, v{ay}")
            A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1")
            nops(2)
            for e in range(2):
                src = VP + 2 * k + e
                A(f"  v_lshlrev_b32 v{tl}, 16, v{src}")
                A(f"  v_and_b32 v{th}, 0xffff0000, v{src}")
                A(f"  v_mul_f32 v{tl}, v{tl}, v{iv}")
                A(f"  v_mul_f32 v{th}, v{th}, v{iv}")
                A(f"  v_cvt_pk_fp8_f32 v{oq}, v{tl}, v{th}" + (" op_sel:[0,0,1]" if e else ""))
            nops(2)
            A("  s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0")
            A(f"  v_lshrrev_b32 v{tl}, 1, v{VO + k}")                       # 4 u
            A(f"  global_store_dword v{tl}, v{oq}, s[{S_T + 2}:{S_T + 3}]")
            A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], s[{S_EX2}:{S_EX2 + 1}]")
            A(f"  global_store_dword v{VA + 7}, v{sc}, s[{S_T + 4}:{S_T + 5}] offset:{32 * k}")
            A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A(f"  s_and_saveexec_b64 s[{S_EXEC}:{S_EXEC + 1}], vcc")
    A(f"  v_mov_b32 v{VT}, s{S_SEQ}")
    A(f"  s_lshl_b32 s{S_T}, s{S_ROW}, 2")
    A(f"  v_mov_b32 v{VT + 1}, s{S_T}")
    A(f"  global_store_dword v{VT + 1}, v{VT}, s[{S_FLG}:{S_FLG + 1}] offset:{CTR_OFF}")
    A(f"  s_mov_b64 exec, s[{S_EXEC}:{S_EXEC + 1}]")
    A(".Lexit:")
    A("  s_endpgm")
    return dict(name=name, src=kernel_source(name, c, ka, lds=16, vgprs=nv, agprs=0, sgprs=nsg, block=256), ka=ka)


def _err3(A, S_ROW, S_SEQ, S_FLG, S_EX2, VT, V_TID):
    """a poll gave up: err[row] = seq (lane 0 of the wave), then on with what landed"""
    A(f"  s_mov_b64 s[{S_EX2}:{S_EX2 + 1}], exec")
    A(f"  v_cmp_eq_u32 vcc, 0, v{V_TID}")
    A("  s_and_b64 exec, exec, vcc")
    A(f"  s_lshl_b32 s{S_EX2 + 2}, s{S_ROW}, 2")
    A(f"  s_add_u32 s{S_EX2 + 2}, s{S_EX2 + 2}, {ERR_OFF}")
    A(f"  v_mov_b32 v{VT + 7}, s{S_EX2 + 2}")
    A(f"  v_mov_b32 v{VT + 6}, s{S_SEQ}")
    A(f"  global_store_dword v{VT + 7}, v{VT + 6}, s[{S_FLG}:{S_FLG + 1}]")
    A(f"  s_mov_b64 exec, s[{S_EX2}:{S_EX2 + 1}]")


class ARN8:
    def __init__(self, rank, cpu_group, world=8):
        import torch

        self.rank, self.world = rank, world
        g = geo(world)
        g3 = geo3(g) if world == 8 else None
        every = ipc_alloc(dict(land=g3["end"] if g3 else g["land"], flags=FLAGB), rank, cpu_group, world)
        if g3:                               # ts3's landings hold SENT before any push (own buffer; then the barrier)
            from .arn import _hip

            _hip().hipMemset(ctypes.c_void_p(every["land"][rank] + g3["t31"]), 0x80, g3["end"] - g3["t31"])
            torch.cuda.synchronize()
            torch.distributed.barrier(group=cpu_group)
        self.land = [every["land"][d] for d in range(world)]
        self.flags = every["flags"][rank]
        self.k = {}
        for mode in ("os", "ts"):
            s = source(world, mode)
            self.k[mode] = Kernel(s["name"], s["src"], s["ka"])
        if g3:
            s = source_ts3(world)
            self.k["ts3"] = Kernel(s["name"], s["src"], s["ka"])
            s = source_ts3(world, "arn8_ts3q_w8", q8=True)
            self.k["ts3q"] = Kernel(s["name"], s["src"], s["ka"])
            for nm, q8 in (("ts3p", False), ("ts3pq", True)):
                s = source_ts3(world, f"arn8_{nm}_w8", q8=q8, p8=True)
                self.k[nm] = Kernel(s["name"], s["src"], s["ka"])
            self.xq = torch.empty((MAXM, H), dtype=torch.float8_e4m3fn, device="cuda")
            self.xs = torch.empty((MAXM, H // 128), dtype=torch.float32, device="cuda")
        self._ka = kargs(world)
        torch.cuda.synchronize()

    def __call__(self, part, res, w, eps, out=None, res_out=None, mode=None, q8=False):
        """q8: also the normed rows quantized for the next FP8 projection when ts3 runs: returns (out, res_out,
        xq [m, H] fp8, xs [m, H / 128] f32) then (own buffers: valid until the next q8 call), else (out, res_out, None,
        None)"""
        import torch

        m = part.shape[0]
        assert part.shape[1] == H and m <= MAXM and part.is_contiguous() and res.is_contiguous()
        out = torch.empty_like(part) if out is None else out
        res_out = torch.empty_like(res) if res_out is None else res_out
        vals = dict(part=part, res=res, w=w, out=out, res_out=res_out, flg=self.flags, m=m, me=self.rank,
                    eps=f32(eps))
        for d in range(self.world):
            vals[f"land{d}"] = self.land[d]
        mode = mode or ("os" if m <= OS_MAX else ("ts3p" if m > P8_MIN else "ts3") if m > TS3_MIN and "ts3" in self.k
                        else "ts")
        assert mode != "os" or m <= OS_ROWS
        if q8 and mode in ("ts3", "ts3p") and mode + "q" in self.k:
            self.k[mode + "q"](m, 256, xq=self.xq, xs=self.xs, **vals)
            return out, res_out, self.xq[:m], self.xs[:m]
        self.k[mode](m, 256, **vals)
        if q8:
            return out, res_out, None, None
        return out, res_out

    def errors(self):
        import torch

        from .arn import _hip

        f = torch.empty(FLAGB // 4, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        _hip().hipMemcpy(ctypes.c_void_p(f.data_ptr()), ctypes.c_void_p(self.flags), FLAGB, 3)
        return int((f[ERR_OFF // 4:] != 0).sum())
