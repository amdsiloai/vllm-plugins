"""SDMA collectives between the TP ranks for the GLM prefill pipeline, for W ranks (TP8: 7 peers per rank, one
preferred engine each; the asm kernels walk tables of W - 1 peer addresses, the consume kernels take the landed pieces
by stride).

One SdmaComm per TP rank process; it holds that rank's copy-engine queues towards its peers (ROCr creates them in
the process on first use: one preferred engine per ordered pair) and moves every byte on the engines, no CU
involved except a small consume kernel per call (the reduce-scatter's sum, the all-gather's copy-out).

    comm = SdmaComm(group, device, pool_bytes)       # collective: every rank, same arguments
                                                      # mode "kernel" (default) / "stream", see below
    comm.all_gather(out, x, stream)                   # out [W * m, ...] <- every rank's x [m, ...]
    comm.reduce_scatter(out, x, stream)               # out [m, ...] = sum over ranks of x[rank * m : (rank + 1) * m]
    comm.all_reduce(x, out, stream)                   # reduce-scatter + all-gather

All work is enqueued on `stream` (eager; the caller orders it after the producer, as for RCCL on a comm stream).
Every rank must issue the same calls with the same shapes in the same order. When the stream passes a call, its
result is in `out` and x may be reused.

Protocol per call c (W ranks, P = W - 1 peers):
- Landing: a pool per rank (hipMalloc, IPC-shared once), used as a byte ring; call c reserves P pieces at the
  same offset on every rank (deterministic), sender s's piece at slot index(s among the receiver's peers).
- Copies: the host enqueues c's P outgoing copies (hsa_amd_memory_async_copy_on_engine) gated on one local
  dependency signal; each completes on the receiver's incoming signal for (sender, c % K) (an IPC signal the
  receiver owns, attached here).
- Stream: wait until every peer's ack >= the last call that used c's landing bytes or ring slot
  (hipStreamWaitValue64 Gte); release the dependency (hipStreamWriteValue64 0: the stream's earlier stores become
  visible to the engines); wait for the P incoming signals == 0; consume; reset them to 1; ack = c (this rank's IPC
  signal); wait until every peer's ack >= c (the outgoing copies are complete, x is free).
- The host recycles a dependency signal once every peer's ack has passed its call (host loads of the attached acks);
  it blocks only when `deps` calls are outstanding.

Modes: "stream" issues the stream steps above as hipStreamWaitValue64 / hipStreamWriteValue64 (ROCclr runs each as
a blit kernel, ~11 per call); "kernel" (default) as three small asm kernels per call: release
(wait for the acks, [wb: write back every XCD's L2 first], store 0 to the dependency), receive (wait for the
incoming completions), finish (reset them, ack, [wait for the peers' acks]); the consume is one Triton kernel (the
fp32 sum of the W row blocks in rank order, or the copy-out of the P landed pieces).
"""

import ctypes
import os
import struct
import sys
import time

import torch
import triton
import triton.language as tl



@triton.jit
def _sumN(o, own, land, n, R: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    """o = the fp32 sum, in rank order, of W row blocks: block R is `own`, block k != R the landed piece of sender k
    at land + idx(k) * n (idx = k's position among R's peers)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    acc = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(W):
        if k == R:
            acc += tl.load(own + offs, mask=m).to(tl.float32)
        else:
            acc += tl.load(land + (k - (k > R)) * n + offs, mask=m).to(tl.float32)
    tl.store(o + offs, acc.to(o.dtype.element_ty), mask=m)


@triton.jit
def _copyN(out, land, n, R: tl.constexpr, BLOCK: tl.constexpr):
    """out block k (k != R) <- the landed piece of sender k (int32 words; out and land contiguous, n words each)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    i = tl.program_id(1)                    # peer index
    k = i + (i >= R)                        # its rank
    tl.store(out + k * n + offs, tl.load(land + i * n + offs, mask=m), mask=m)


_POLL = 200000000          # polls before a kernel gives up (bit 30 of s99 set); minutes, never in normal operation


def _poll(label, addr, cond, value, sleep=0):
    """One wave (exec = lane 0, v1 = 0): poll the 64-bit value at s[addr] (sc0 sc1) until cond (ge / eq) value
    (an SGPR), the low dword compared (values < 2^32); sleep > 0: s_sleep between polls (64 clocks per unit)."""
    br = {"ge": "s_cmp_ge_u32 s8, " + value, "eq": "s_cmp_eq_u32 s8, " + value}[cond]
    return f"""
  s_mov_b32 s9, {_POLL}
.L{label}:{f"""
  s_sleep {sleep}""" if sleep else ""}
  global_load_dwordx2 v[2:3], v1, s[{addr}] sc0 sc1
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s8, v2
  {br}
  s_cbranch_scc1 .L{label}_ok
  s_sub_u32 s9, s9, 1
  s_cmp_eq_u32 s9, 0
  s_cbranch_scc0 .L{label}
  s_or_b32 s99, s99, 0x40000000
.L{label}_ok:"""


def _store(addr, value):
    """64-bit store of an SGPR value (high dword 0), system scope."""
    return f"""
  v_mov_b32 v2, {value}
  v_mov_b32 v3, 0
  global_store_dwordx2 v1, v[2:3], s[{addr}] sc0 sc1
  s_waitcnt vmcnt(0)"""


def _asm_kernels(wb, P):
    """P = peers. release: buf0 = [ack_0 .. ack_{P-1}, dep] (addresses, a row of 8 x int64), buf1 = the wb counter
    (uncached u32), p0 = threshold (0: no wait), p1 = counter target; with wb, 8 one-wave CTAs (one per XCD) write
    back their L2 first and CTA 0 waits for all. receive: buf0 = [inc_0 .. inc_{P-1}], wait each == 0. finish:
    buf0 = [inc_0 .. inc_{P-1}, my ack], buf1 = [ack_0 .. ack_{P-1}], p0 = call, p1 = 1: wait for the peers' acks
    >= call. Tables in s[20:35] (buf0's row) and s[36:51] (buf1's), P <= 7."""
    from .asm.harness import Kernel
    assert 1 <= P <= 7
    A = [f"{20 + 2 * i}:{21 + 2 * i}" for i in range(8)]       # buf0 row entries
    B = [f"{36 + 2 * i}:{37 + 2 * i}" for i in range(8)]       # buf1 row entries
    pre = """
  s_mov_b64 exec, 1
  v_mov_b32 v1, 0"""
    wbs = """
  buffer_wbl2 sc0 sc1
  s_waitcnt vmcnt(0)
  v_mov_b32 v2, 1
  global_atomic_add v1, v2, s[74:75] sc1
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s2, 0
  s_cbranch_scc0 .Lend
  s_mov_b32 s9, 200000000
.Lcnt:
  global_load_dword v3, v1, s[74:75] sc0 sc1
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s8, v3
  s_cmp_ge_u32 s8, s81
  s_cbranch_scc1 .Lcnt_ok
  s_sub_u32 s9, s9, 1
  s_cmp_eq_u32 s9, 0
  s_cbranch_scc0 .Lcnt
  s_or_b32 s99, s99, 0x40000000
.Lcnt_ok:""" if wb else ""
    release = pre + wbs + """
  s_load_dwordx16 s[20:35], s[72:73], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s80, 0
  s_cbranch_scc1 .Lrel""" + "".join(_poll(f"a{i}", A[i], "ge", "s80") for i in range(P)) + """
.Lrel:""" + _store(A[P], "0") + """
.Lend:"""
    receive = pre + """
  s_load_dwordx16 s[20:35], s[72:73], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s10, 0""" + "".join(_poll(f"i{i}", A[i], "eq", "s10") for i in range(P))
    finish = pre + """
  s_load_dwordx16 s[20:35], s[72:73], 0x0
  s_load_dwordx16 s[36:51], s[74:75], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s10, 1""" + "".join(_store(A[i], "s10") for i in range(P)) + _store(A[P], "s80") + """
  s_cmp_eq_u32 s81, 0
  s_cbranch_scc1 .Lfin""" + "".join(_poll(f"f{i}", B[i], "ge", "s80") for i in range(P)) + """
.Lfin:"""
    # lane-parallel variants (one lane per peer: one round trip per poll / store phase instead of P sequential
    # ones; release without wb only). Same contracts; finish stores the incoming resets before the ack (else a peer
    # could reuse the slot before the reset lands and its completion would be lost).
    def lanes(n):
        return f"""
  s_mov_b32 exec_lo, {(1 << n) - 1}
  s_mov_b32 exec_hi, 0"""

    def vpoll(label, cond, value):
        cmp = {"ge": f"v_cmp_le_u32 vcc, {value}, v4", "eq": "v_cmp_eq_u32 vcc, 0, v4"}[cond]
        return f"""
  s_mov_b32 s9, {_POLL}
.L{label}:
  global_load_dwordx2 v[4:5], v[2:3], off sc0 sc1
  s_waitcnt vmcnt(0)
  {cmp}
  s_nop 4
  s_cmp_eq_u64 vcc, exec
  s_cbranch_scc1 .L{label}_ok
  s_sub_u32 s9, s9, 1
  s_cmp_eq_u32 s9, 0
  s_cbranch_scc0 .L{label}
  s_or_b32 s99, s99, 0x40000000
.L{label}_ok:"""

    vpre = """
  v_and_b32 v10, 63, v0
  v_lshlrev_b32 v11, 3, v10"""
    vrelease = vpre + lanes(P + 1) + """
  global_load_dwordx2 v[2:3], v11, s[72:73]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s80, 0
  s_cbranch_scc1 .Lvrel""" + lanes(P) + vpoll("va", "ge", "s80") + """
.Lvrel:
  v_cmp_eq_u32 vcc, """ + str(P) + """, v10
  s_nop 4
  s_mov_b64 exec, vcc
  v_mov_b32 v6, 0
  v_mov_b32 v7, 0
  global_store_dwordx2 v[2:3], v[6:7], off sc0 sc1
  s_waitcnt vmcnt(0)"""
    vreceive = vpre + lanes(P) + """
  global_load_dwordx2 v[2:3], v11, s[72:73]
  s_waitcnt vmcnt(0)""" + vpoll("vi", "eq", "0")
    vfinish = vpre + lanes(P + 1) + """
  global_load_dwordx2 v[2:3], v11, s[72:73]
  s_waitcnt vmcnt(0)""" + lanes(P) + """
  v_mov_b32 v6, 1
  v_mov_b32 v7, 0
  global_store_dwordx2 v[2:3], v[6:7], off sc0 sc1
  s_waitcnt vmcnt(0)""" + lanes(P + 1) + """
  v_cmp_eq_u32 vcc, """ + str(P) + """, v10
  s_nop 4
  s_mov_b64 exec, vcc
  v_mov_b32 v6, s80
  v_mov_b32 v7, 0
  global_store_dwordx2 v[2:3], v[6:7], off sc0 sc1
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s81, 0
  s_cbranch_scc1 .Lvfin""" + lanes(P) + """
  global_load_dwordx2 v[2:3], v11, s[74:75]
  s_waitcnt vmcnt(0)""" + vpoll("vf", "ge", "s80") + """
.Lvfin:"""
    ks = [("release", release), ("receive", receive), ("finish", finish), ("vreceive", vreceive),
          ("vfinish", vfinish)]
    if not wb:
        ks.append(("vrelease", vrelease))
    return {k: Kernel(f"sdmacw{P}_{k}{'_wb' if wb and k == 'release' else ''}", body=b, vgprs=17) for k, b in ks}


PUSH_K = 4                 # 16-byte units per thread of a push kernel (a workgroup moves 256 x PUSH_K units)
PUSH_GMAX = 2048           # workgroups per push launch (its record ring)


def _push_kernel(P, R, kind, K=PUSH_K):
    """A split-phase call's copies by the CUs (SdmaComm.start(push=True)): this rank's piece(s) stored straight into
    the peers' landing pools (IPC-mapped), then each peer's incoming signal for the call's slot set to 0, as an
    engine's completion would (receive / finish / acks unchanged). kind "ag": one source (this rank's piece), every
    peer gets it at the same offset; "rs": the piece for rank e at src + e x piece bytes, landing at its index
    among e's peers. buf0 = [P peer pool bases .., the done counter at entry 7] (uncached), buf1 = the slot's row
    of the peers' incoming-signal value pointers, buf2 = src, buf3 = the peers' ack value pointers; p0 = 16-byte
    units per piece, p1 = the region's byte offset (ag: already + R x piece bytes), p2 = the counter target (its
    value after this launch's last workgroup), p3 = ack threshold (0: none; every workgroup's wave 0 waits for
    every peer's ack >= p3 before storing: the region's previous users are done). Workgroups of 4 waves, thread t
    of workgroup g moves units g 256 K + 256 k + t (k < K); `sc0 sc1` stores (system scope), vmcnt(0), then one
    counter add per workgroup: the one that completes the target stores the signals (every piece complete at the
    peers by then)."""
    from .asm.harness import Kernel
    assert 1 <= P <= 7 and kind in ("ag", "rs")
    W = P + 1
    D = [f"{20 + 2 * i}:{21 + 2 * i}" for i in range(P)]           # destination bases (peer order)
    SG = [f"{36 + 2 * i}:{37 + 2 * i}" for i in range(P)]          # incoming-signal pointers
    AK = [f"{52 + 2 * i}:{53 + 2 * i}" for i in range(P)]          # ack pointers, then (rs) source bases
    CNT = "34:35"
    peer = [i + (i >= R) for i in range(P)]                         # rank of peer slot i
    rsidx = [R - (R > e) for e in peer]                             # this rank's index among peer e's peers
    body = """
  s_load_dwordx16 s[20:35], s[72:73], 0x0
  s_load_dwordx16 s[36:51], s[74:75], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s83, 0
  s_cbranch_scc1 .Lnothr
  s_cmp_eq_u32 s84, 0
  s_cbranch_scc0 .Lthrbar
  s_mov_b64 exec, 1
  v_mov_b32 v1, 0
  s_load_dwordx16 s[52:67], s[78:79], 0x0
  s_waitcnt lgkmcnt(0)""" + "".join(_poll(f"a{i}", AK[i], "ge", "s83") for i in range(P)) + """
.Lthrbar:
  s_mov_b64 exec, -1
  s_barrier
.Lnothr:
  s_mov_b64 exec, -1
  s_lshl_b32 s10, s80, 4"""                                         # s10 = piece bytes
    for i in range(P):
        lo, hi = D[i].split(":")
        body += f"""
  s_add_u32 s{lo}, s{lo}, s81
  s_addc_u32 s{hi}, s{hi}, 0"""
        if kind == "rs":
            body += f"""
  s_mul_i32 s12, s10, {rsidx[i]}
  s_add_u32 s{lo}, s{lo}, s12
  s_addc_u32 s{hi}, s{hi}, 0"""
            slo, shi = AK[i].split(":")
            body += f"""
  s_mul_i32 s12, s10, {peer[i]}
  s_add_u32 s{slo}, s76, s12
  s_addc_u32 s{shi}, s77, 0"""
    nld = 1 if kind == "ag" else P                                  # loads per unit
    LD = lambda k, i: 8 + 4 * (k * nld + i)                         # noqa: E731
    IDX = 8 + 4 * K * nld
    OFF = IDX + 1
    body += f"""
  s_mul_i32 s12, s2, {256 * K}
  v_add_u32 v{IDX}, s12, v0"""
    # loads of all K units (lanes past the piece masked per unit), then the stores; vmcnt counts loads and stores
    # in issue order, so each unit's wait leaves the later loads and the earlier stores outstanding
    for k in range(K):
        body += f"""
  v_add_u32 v{OFF + k}, {256 * k}, v{IDX}
  v_cmp_gt_u32_e64 s[{14 + 2 * (k % 2)}:{15 + 2 * (k % 2)}], s80, v{OFF + k}
  v_lshlrev_b32 v{OFF + k}, 4, v{OFF + k}
  s_nop 4
  s_mov_b64 exec, s[{14 + 2 * (k % 2)}:{15 + 2 * (k % 2)}]
  s_mov_b64 s[{4 + 2 * k}:{5 + 2 * k}], exec"""
        for i in range(nld):
            src = "s[76:77]" if kind == "ag" else f"s[{AK[i]}]"
            body += f"""
  global_load_dwordx4 v[{LD(k, i)}:{LD(k, i) + 3}], v{OFF + k}, {src}"""
        body += """
  s_mov_b64 exec, -1"""
    for k in range(K):
        body += f"""
  s_waitcnt vmcnt({min(63, nld * (K - 1 - k) + P * k)})
  s_mov_b64 exec, s[{4 + 2 * k}:{5 + 2 * k}]"""
        for i in range(P):
            body += f"""
  global_store_dwordx4 v{OFF + k}, v[{LD(k, 0 if kind == 'ag' else i)}:{LD(k, 0 if kind == 'ag' else i) + 3}], s[{D[i]}] sc0 sc1"""
        body += """
  s_mov_b64 exec, -1"""
    body += f"""
  s_waitcnt vmcnt(0)
  s_barrier
  s_cmp_eq_u32 s84, 0
  s_cbranch_scc0 .Lend
  s_mov_b64 exec, 1
  v_mov_b32 v1, 0
  v_mov_b32 v2, 1
  global_atomic_add v3, v1, v2, s[{CNT}] sc0 sc1
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s8, v3
  s_add_u32 s8, s8, 1
  s_cmp_eq_u32 s8, s82
  s_cbranch_scc0 .Lend
  v_mov_b32 v2, 0
  v_mov_b32 v3, 0"""
    for i in range(P):
        body += f"""
  global_store_dwordx2 v1, v[2:3], s[{SG[i]}] sc0 sc1"""
    body += """
  s_waitcnt vmcnt(0)
.Lend:"""
    return Kernel(f"sdmacw{P}_push_{kind}_r{R}_k{K}", body=body, waves_per_wg=4, vgprs=OFF + K + 1)


def _recvsum_kernel(P, R, waves, sleep=0, U=1):
    """The reduce-scatter's receive + sum in one kernel of a few workgroups, launched right after the release so it
    is resident before the compute beside it fills the CUs (the separate `_sumN` waited up to ~0.8 ms for CU slots
    beside the MoE). Wave 0 of every workgroup polls the P incoming completions (== 0), then all
    waves sum the W = P + 1 row blocks in rank order in fp32 (block R = own rows, block k != R = the landed piece
    idx(k)), round to bf16 (RNE), and store: the same result as `_sumN`, bitwise. buf0 = the incoming-signal row,
    buf1 = own rows, buf2 = the landing base, buf3 = out; p0 = 16-byte units per piece, p1 = piece bytes, p2 = the
    grid stride in units (G x waves x 64). U units per lane per iteration (U x W loads in flight, the tail masked per
    unit). The landed pieces are read with sc1 loads (polled in this kernel: vL1 may be stale).
    s99 = poll-done memrealtime (low 30 bits; bit 30 = a poll timed out)."""
    from .asm.harness import Kernel
    W = P + 1
    A = [f"{20 + 2 * i}:{21 + 2 * i}" for i in range(P)]
    S = [f"{40 + 2 * k}:{41 + 2 * k}" for k in range(W)]          # source bases in rank order
    LD = lambda u, k: 8 + 32 * u + 4 * k                          # noqa: E731  loads of unit u, block k (4 VGPRs)
    OUT = 8 + 32 * U                                              # 4 VGPRs of results per unit
    ACC, TMP = OUT + 4 * U, OUT + 4 * U + 2
    OFF, IDX = TMP + 2, TMP + 2 + U                               # byte offset per unit, unit index per unit
    body = """
  s_cmp_eq_u32 s84, 0
  s_cbranch_scc0 .Lpolled
  s_mov_b64 exec, 1
  v_mov_b32 v1, 0
  s_load_dwordx16 s[20:35], s[72:73], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s10, 0""" + "".join(_poll(f"i{i}", A[i], "eq", "s10", sleep) for i in range(P)) + """
  s_mov_b64 exec, -1
.Lpolled:""" + ("""
  s_barrier""" if waves > 1 else "") + """
  s_memrealtime s[36:37]
  s_waitcnt lgkmcnt(0)
  s_and_b32 s36, s36, 0x3fffffff
  s_or_b32 s99, s99, s36"""
    for k in range(W):
        if k == R:
            body += f"""
  s_mov_b64 s[{S[k]}], s[74:75]"""
        else:
            i = k - (k > R)
            lo, hi = S[k].split(":")
            body += f"""
  s_mul_i32 s12, s81, {i}
  s_mul_hi_u32 s13, s81, {i}
  s_add_u32 s{lo}, s76, s12
  s_addc_u32 s{hi}, s77, s13"""
    body += f"""
  s_mul_i32 s15, s82, {U}
  v_mov_b32 v7, {waves * 64}
  v_mad_u32_u24 v{IDX}, s2, v7, v0
.Lloop:
  v_cmp_gt_u32 vcc, s80, v{IDX}
  s_nop 4
  s_and_b64 exec, exec, vcc
  s_cbranch_execz .Ldone
  s_mov_b64 s[16:17], exec"""
    for u in range(1, U):
        body += f"""
  v_add_u32 v{IDX + u}, s82, v{IDX + u - 1}
  v_cmp_gt_u32_e64 s[{56 + 2 * u}:{57 + 2 * u}], s80, v{IDX + u}"""
    for u in range(U):
        body += f"""
  v_lshlrev_b32 v{OFF + u}, 4, v{IDX + u}"""
    body += """
  s_nop 4"""
    for u in range(U):
        if u:
            body += f"""
  s_and_b64 exec, s[16:17], s[{56 + 2 * u}:{57 + 2 * u}]"""
        for k in range(W):
            body += f"""
  global_load_dwordx4 v[{LD(u, k)}:{LD(u, k) + 3}], v{OFF + u}, s[{S[k]}]{'' if k == R else ' sc1'}"""
    for u in range(U):
        body += f"""
  s_mov_b64 exec, s[16:17]""" if u == 0 else f"""
  s_and_b64 exec, s[16:17], s[{56 + 2 * u}:{57 + 2 * u}]"""
        body += f"""
  s_waitcnt vmcnt({(U - 1 - u) * W})"""
        for j in range(4):
            for k in range(W):
                d = f"v{LD(u, k) + j}"
                body += f"""
  v_lshlrev_b32 v{TMP}, 16, {d}
  v_and_b32 v{TMP + 1}, 0xffff0000, {d}"""
                src = "0" if k == 0 else f"v{ACC}"
                src1 = "0" if k == 0 else f"v{ACC + 1}"
                body += f"""
  v_add_f32 v{ACC}, {src}, v{TMP}
  v_add_f32 v{ACC + 1}, {src1}, v{TMP + 1}"""
            body += f"""
  v_cvt_pk_bf16_f32 v{OUT + 4 * u + j}, v{ACC}, v{ACC + 1}"""
        body += f"""
  global_store_dwordx4 v{OFF + u}, v[{OUT + 4 * u}:{OUT + 4 * u + 3}], s[78:79]"""
    body += f"""
  s_mov_b64 exec, s[16:17]
  v_add_u32 v{IDX}, s15, v{IDX}
  s_branch .Lloop
.Ldone:
  s_waitcnt vmcnt(0)"""
    return Kernel(f"sdmacw{P}_recvsum_r{R}_w{waves}_s{sleep}_u{U}", body=body, waves_per_wg=waves,
                  vgprs=OFF + 2 * U + 1)


c_u32, c_u64, c_i64, vp = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int64, ctypes.c_void_p


def _lib(name, fallback):
    with open("/proc/self/maps") as f:
        for line in f:
            if name in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL(fallback)


class IpcSig(ctypes.Structure):
    _fields_ = [("handle", c_u32 * 8)]


class IpcMem(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


class _Launch:
    """A harness-template kernel (64 B of kernargs: out, buf0-3, params 0-3) launched from a ring of kernarg slots
    with precomputed `extra` arrays: no Python objects per launch, and every slot's memory stays valid for RING
    launches (HIP may read kernargs after the launch call returns)."""
    RING = 4096

    def __init__(self, h, k):
        self.h, self.fn, self.block = h, k.func.value, k.waves_per_wg * 64
        self.ring = ctypes.create_string_buffer(128 * self.RING)
        self.base = ctypes.addressof(self.ring)
        for i in range(self.RING):
            b = self.base + i * 128
            struct.pack_into("<6Q", self.ring, i * 128 + 64, 1, b, 2, b + 104, 3, 64)
        self.n = 0

    def __call__(self, n_wg, stream, out, bufs=(), params=()):
        o = (self.n % self.RING) * 128
        self.n += 1
        b = [int(x) for x in bufs] + [0] * (4 - len(bufs))
        p = [int(x) & 0xFFFFFFFF for x in params] + [0] * (4 - len(params))
        struct.pack_into("<5Q4I", self.ring, o, out, *b, *p)
        _chk(self.h.hipModuleLaunchKernel(self.fn, n_wg, 1, 1, self.block, 1, 1, 0, stream, None, self.base + o + 64),
             "hipModuleLaunchKernel", self.h)


class _Ptr(int):
    """A raw device address the harness can pass as a buffer."""

    def data_ptr(self):
        return int(self)


def _chk(st, what, h=None):
    """A HIP (h: its library, for the error name) or HSA status: 0 is success, anything else raises (HIP's 1 is
    hipErrorInvalidValue)."""
    if st:
        name = f" {h.hipGetErrorName(st).decode()}" if h is not None else ""
        raise RuntimeError(f"{what}: status {st:#x}{name}")


_HSA_AGENT_INFO_DEVICE, _HSA_DEVICE_TYPE_GPU = 17, 1
_HSA_AMD_AGENT_INFO_BDFID, _HSA_AMD_AGENT_INFO_DOMAIN = 0xA006, 0xA00F
_PciLoc = tuple[int, int, int]   # (domain, bus, device)


def _pci(loc: _PciLoc) -> str:
    """A PCI location as lspci -D prints it (without the function)."""
    dom, bus, dev = loc
    return f"{dom:04x}:{bus:02x}:{dev:02x}"


def _rank_key(props: "torch._C._CudaDeviceProperties") -> _PciLoc:
    """The PCI location (domain, bus, device) of a rank's GPU.

    Torch has no PCI function: one GPU per location is assumed, so compute partitioning (several agents per location,
    e.g. CPX) collides and the lookup raises.
    """
    return props.pci_domain_id, props.pci_bus_id, props.pci_device_id


def _agent_key(hsa: ctypes.CDLL, agent: int) -> tuple[int, _PciLoc | None]:
    """(HSA status, the agent's _rank_key if it is a GPU and every query succeeded, else None)."""
    kind, dom, bdf = c_u32(), c_u32(), c_u32()
    st = hsa.hsa_agent_get_info(agent, _HSA_AGENT_INFO_DEVICE, ctypes.byref(kind))
    if st or kind.value != _HSA_DEVICE_TYPE_GPU:
        return st, None
    st = (hsa.hsa_agent_get_info(agent, _HSA_AMD_AGENT_INFO_DOMAIN, ctypes.byref(dom))
          or hsa.hsa_agent_get_info(agent, _HSA_AMD_AGENT_INFO_BDFID, ctypes.byref(bdf)))
    if st:
        return st, None
    return st, (dom.value, bdf.value >> 8, (bdf.value >> 3) & 0x1F)   # BDFID: bus << 8 | device << 3 | function


class SdmaComm:
    def __init__(self, group, device, pool_bytes=1 << 30, slots=64, deps=4096, mode="kernel", wb=False,
                 fused=0, fused_waves=4, fused_sleep=0, fused_unroll=1, stamp_calls=0):
        import torch.distributed as dist
        self.group, self.dev = group, torch.device(device)
        self.W, self.r = dist.get_world_size(group), dist.get_rank(group)
        self.peers = [e for e in range(self.W) if e != self.r]
        self.K = slots
        torch.cuda.set_device(self.dev)
        torch.zeros(1, device=self.dev)
        self.h = h = _lib("libamdhip64.so", "libamdhip64.so")
        self.H = H = _lib("libhsa-runtime64.so", "libhsa-runtime64.so.1")
        self._types()
        _chk(H.hsa_init(), "hsa_init")
        # agents of every rank's GPU, by PCI location (domain, bus, device): GPUs may share a bus across domains
        keys = [None] * self.W
        dist.all_gather_object(keys, _rank_key(torch.cuda.get_device_properties(self.dev)), group=group)
        gpus = {}

        def _agent(a, data):
            st, key = _agent_key(H, a)
            if key is not None:
                gpus.setdefault(key, []).append(a)
            return st   # nonzero stops the iteration, which returns it
        self._acb = self._AGENT_CB(_agent)
        _chk(H.hsa_iterate_agents(self._acb, None), "iterate agents")
        if any(len(gpus.get(k, [])) != 1 for k in keys):
            msg = (f"rank PCI locations {[_pci(k) for k in keys]} do not map to one HSA agent each "
                   f"(GPU agents: {[_pci(k) for k in sorted(gpus) for _ in gpus[k]]})")
            raise RuntimeError(msg)
        self.agent = [gpus[k][0] for k in keys]
        self.engine = {}
        for e in self.peers:
            m = c_u32()
            _chk(H.hsa_amd_memory_get_preferred_copy_engine(self.agent[e], self.agent[self.r], ctypes.byref(m)),
                 "preferred engine")
            if not m.value:
                raise RuntimeError(f"no preferred engine {self.r} -> {e}")
            self.engine[e] = (m.value & -m.value).bit_length() - 1
        # the landing pool: hipMalloc'd, not torch memory (with PYTORCH_HIP_ALLOC_CONF=expandable_segments:True torch's
        # memory has no IPC handle: hipIpcGetMemHandle fails), seen by torch through a view
        self.pool_bytes = pool_bytes
        pp = vp()
        _chk(h.hipMalloc(ctypes.byref(pp), pool_bytes), "hipMalloc landing pool", h)

        class _A:
            __cuda_array_interface__ = dict(shape=(pool_bytes,), typestr="|u1", data=(pp.value, False), version=3)
        self.pool = torch.as_tensor(_A(), device=self.dev)
        hm = IpcMem()
        _chk(h.hipIpcGetMemHandle(ctypes.byref(hm), pp), "hipIpcGetMemHandle", h)
        # signals: my ack, my incoming slots per sender
        self.ack = self._sig(0, 2)
        self.inc = {s: [self._sig(1, 2) for _ in range(slots)] for s in self.peers}
        mine = {"mem": bytes(hm), "ack": self._ipc(self.ack),
                "inc": {s: [self._ipc(x) for x in v] for s, v in self.inc.items()}}
        allx = [None] * self.W
        dist.all_gather_object(allx, mine, group=group)
        self.remote, self.ack_of, self.out_slot = {}, {}, {}
        for e in self.peers:
            p = vp()
            _chk(h.hipIpcOpenMemHandle(ctypes.byref(p), IpcMem.from_buffer_copy(allx[e]["mem"]), 1),
                 f"hipIpcOpenMemHandle {e}", h)
            self.remote[e] = p.value
            self.ack_of[e] = self._attach(allx[e]["ack"])
            self.out_slot[e] = [self._attach(x) for x in allx[e]["inc"][self.r]]
        self.ackp = {e: self._vptr(s) for e, s in self.ack_of.items()}
        self.myackp = self._vptr(self.ack)
        self.incp = {s: [self._vptr(x) for x in v] for s, v in self.inc.items()}
        # dependency signals (local)
        self.dep_free = [self._sig(1, 1) for _ in range(deps)]
        self.dep_busy = []                     # (call, signal), oldest first
        self.depp = {}
        self._rs_idx = None                    # start(): peer -> index of this rank's piece in its reduce-scatter region
        self._deparr = {}                      # dependency signal -> its 1-element ctypes array
        self.c = 0                             # calls issued
        self.head = 0                          # landing ring head (bytes)
        self.live = []                         # (start, end, call) of landing regions in use
        self.slot_call = [0] * slots           # last call per ring slot
        self.stalls = 0                        # host waits for a free dependency signal
        self.waited = 0                        # split phases: highest ack threshold already waited on (one stream)
        self.acked = 0                         # every call <= acked is done (the ack this rank publishes)
        self.inflight = set()                  # split phases: calls reserved and not done yet
        self.mode, self.wb = mode, wb
        if mode == "kernel":
            if not 2 <= self.W <= 8:
                raise NotImplementedError("kernel mode: 2-8 ranks (tables of up to 7 peers)")
            self.k = {name: _Launch(h, k) for name, k in _asm_kernels(wb, len(self.peers)).items()}
            # SDMA_VEC=1: the lane-parallel protocol kernels (NOT yet run: default off)
            vec = os.environ.get("SDMA_VEC", "0") == "1"
            self.krel = "vrelease" if vec and "vrelease" in self.k else "release"
            self.krecv, self.kfin = ("vreceive", "vfinish") if vec else ("receive", "finish")
            pad = [0] * (7 - len(self.peers))
            dv = self.dev
            # rows of 8 x int64 (64 B): the P peers' entries, then the call's own entry (my ack / the dependency) at
            # index P, zero padded
            P = len(self.peers)
            self.t_inc = torch.tensor([[self.incp[s_][j] for s_ in self.peers] + [self.myackp] + pad
                                       for j in range(slots)], dtype=torch.int64, device=dv)
            self.t_ack = torch.tensor([self.ackp[e] for e in self.peers] + [0] + pad, dtype=torch.int64, device=dv)
            self.scratch = self._sig(1, 1)     # a dependency nobody waits on: ackwait()'s release stores 0 to it
            self.t_dep = torch.tensor([[self.ackp[e] for e in self.peers] + [self._vptr(d)] + pad
                                       for d in self.dep_free + [self.scratch]], dtype=torch.int64, device=dv)
            self.scratch_row = len(self.dep_free)
            assert self.t_inc.shape[1] == 8 == P + 1 + len(pad)
            self.dep_row = {d: i for i, d in enumerate(self.dep_free)}
            self.t_inc_addr, self.t_dep_addr = self.t_inc.data_ptr(), self.t_dep.data_ptr()
            self.rec = torch.zeros(8 * 16, dtype=torch.int32, device=dv)          # the harness's per-wave records
            h.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(vp), ctypes.c_size_t, ctypes.c_uint]
            h.hipMemset.argtypes = [vp, ctypes.c_int, ctypes.c_size_t]
            cp = vp()
            _chk(h.hipExtMallocWithFlags(ctypes.byref(cp), 64, 3), "hipExtMallocWithFlags uncached", h)
            _chk(h.hipMemset(cp, 0, 64), "hipMemset", h)
            self.cnt = _Ptr(cp.value)
            self.nrel = 0
            # push mode (start(push=True), small steps): the CUs store the pieces (_push_kernel); its tables: peer
            # pool bases + the done counter (uncached, entry 7), per slot the peers' incoming-signal pointers
            pc = vp()
            _chk(h.hipExtMallocWithFlags(ctypes.byref(pc), 64, 3), "hipExtMallocWithFlags uncached", h)
            _chk(h.hipMemset(pc, 0, 64), "hipMemset", h)
            self.t_rem = torch.tensor([self.remote[e] for e in self.peers] + pad + [pc.value], dtype=torch.int64,
                                      device=dv)
            self.t_sig = torch.tensor([[self._vptr(self.out_slot[e][j]) for e in self.peers] + [0] + pad
                                       for j in range(slots)], dtype=torch.int64, device=dv)
            self.t_sig_addr = self.t_sig.data_ptr()
            self.k_push = {kd: _Launch(h, _push_kernel(P, self.r, kd)) for kd in ("ag", "rs")}
            self.prec = torch.zeros(PUSH_GMAX * 4 * 16, dtype=torch.int32, device=dv)
            self.ptgt = 0                      # the done counter's value after the last push launch
            self.kseam = False                 # start()'s default for push (glm_sp sets it per step)
            self.npush = 0
            # fused > 0: reduce-scatters (bf16) as one recvsum kernel of `fused` workgroups;
            # stamp_calls > 0: a ring of that many calls' per-wave records (memrealtime: start, poll done, end)
            self.fused, self.fwaves = fused, fused_waves
            self.nfs = 0
            if fused:
                self.k_rs = _Launch(h, _recvsum_kernel(P, self.r, fused_waves, fused_sleep, fused_unroll))
                self.stamp_calls = stamp_calls
                self.fsrec = torch.zeros(max(stamp_calls, 1) * fused * fused_waves * 16, dtype=torch.int32, device=dv)
            torch.cuda.synchronize(self.dev)
        dist.barrier(group=group)

    # ------------------------------------------------------------------ plumbing
    def _types(self):
        H, h = self.H, self.h
        self._AGENT_CB = ctypes.CFUNCTYPE(ctypes.c_int, c_u64, vp)
        H.hsa_iterate_agents.argtypes = [self._AGENT_CB, vp]
        H.hsa_agent_get_info.argtypes = [c_u64, ctypes.c_int, vp]
        H.hsa_amd_memory_get_preferred_copy_engine.argtypes = [c_u64, c_u64, ctypes.POINTER(c_u32)]
        H.hsa_amd_signal_create.argtypes = [c_i64, c_u32, vp, c_u64, ctypes.POINTER(c_u64)]
        H.hsa_amd_signal_value_pointer.argtypes = [c_u64, ctypes.POINTER(vp)]
        H.hsa_amd_ipc_signal_create.argtypes = [c_u64, ctypes.POINTER(IpcSig)]
        H.hsa_amd_ipc_signal_attach.argtypes = [ctypes.POINTER(IpcSig), ctypes.POINTER(c_u64)]
        H.hsa_signal_store_relaxed.argtypes = [c_u64, c_i64]
        H.hsa_signal_load_relaxed.argtypes = [c_u64]
        H.hsa_signal_load_relaxed.restype = c_i64
        H.hsa_amd_memory_async_copy_on_engine.argtypes = [vp, c_u64, vp, c_u64, ctypes.c_size_t, c_u32,
                                                          ctypes.POINTER(c_u64), c_u64, ctypes.c_int, ctypes.c_bool]
        h.hipMalloc.argtypes = [ctypes.POINTER(vp), ctypes.c_size_t]
        h.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(IpcMem), vp]
        h.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(vp), IpcMem, ctypes.c_uint]
        h.hipGetErrorName.restype = ctypes.c_char_p
        h.hipStreamWriteValue64.argtypes = [vp, vp, c_u64, ctypes.c_uint]
        h.hipStreamWaitValue64.argtypes = [vp, vp, c_u64, ctypes.c_uint, c_u64]
        h.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]

    def _sig(self, init, attr):
        s = c_u64()
        _chk(self.H.hsa_amd_signal_create(init, 0, None, attr, ctypes.byref(s)), f"signal create attr {attr}")
        return s.value

    def _ipc(self, s):
        x = IpcSig()
        _chk(self.H.hsa_amd_ipc_signal_create(s, ctypes.byref(x)), "ipc signal create")
        return bytes(x)

    def _attach(self, b):
        s = c_u64()
        _chk(self.H.hsa_amd_ipc_signal_attach(ctypes.byref(IpcSig.from_buffer_copy(b)), ctypes.byref(s)),
             "ipc signal attach")
        return s.value

    def _vptr(self, s):
        p = vp()
        _chk(self.H.hsa_amd_signal_value_pointer(s, ctypes.byref(p)), "signal value pointer")
        return p.value

    def _wait(self, stream, ptr, value, eq=False):
        _chk(self.h.hipStreamWaitValue64(stream, ptr, value, 1 if eq else 0, 0xFFFFFFFFFFFFFFFF),
             "hipStreamWaitValue64", self.h)

    def _write(self, stream, ptr, value):
        _chk(self.h.hipStreamWriteValue64(stream, ptr, value, 0), "hipStreamWriteValue64", self.h)

    def _acks(self):
        return min(self.H.hsa_signal_load_relaxed(s) for s in self.ack_of.values())

    def _dep(self, c):
        """A free dependency signal for call c (recycling those every peer has acked past)."""
        while not self.dep_free:
            low = self._acks()
            keep = []
            for u, s in self.dep_busy:
                if u <= low:
                    self.H.hsa_signal_store_relaxed(s, 1)
                    self.dep_free.append(s)
                else:
                    keep.append((u, s))
            self.dep_busy = keep
            if not self.dep_free:
                self.stalls += 1
                time.sleep(50e-6)
        s = self.dep_free.pop()
        self.dep_busy.append((c, s))
        if s not in self.depp:
            self.depp[s] = self._vptr(s)
        return s

    def fits(self, sizes):
        """whether calls of [(nbytes, kind), ...] reserved now, in order, would find landing room next to the calls in
        flight (the ring placement of _region on copies, nothing changed; every rank makes the same calls, so every
        rank gets the same answer). Callers with an alternative (glm_dcp_sp's gathers: RCCL) check this first:
        _region raises on a full pool after reserve has already counted the call."""
        live = [e for e in self.live if e[2] > self.waited]
        head, c = self.head, self.c
        for nbytes, kind in sizes:
            c += 1
            need = (len(self.peers) if kind == "rs" else self.W) * nbytes
            if need > self.pool_bytes:
                return False
            pending = [(x, y) for x, y, u in live if u > self.acked]
            a, wraps = head, 0
            while True:
                if a + need > self.pool_bytes:
                    a, wraps = 0, wraps + 1
                    if wraps > 1:
                        return False
                clash = [y for x, y in pending if x < a + need and a < y]
                if not clash:
                    break
                a = max(clash)
            b = a + need
            live = [(x, y, u) for x, y, u in live if not (x < b and a < y)] + [(a, b, c)]
            head = b
        return True

    def _region(self, nbytes, c, npieces=None):
        """Ring-allocate npieces (default P) * nbytes (same offset on every rank: every rank makes the same calls);
        returns (offset, last call that used those bytes). Skips the regions of calls not done() yet (split phases:
        waiting for their acks from the same stream would deadlock); raises if the pool can't hold the calls in
        flight."""
        need = (npieces or len(self.peers)) * nbytes
        if need > self.pool_bytes:
            raise RuntimeError(f"call needs {need} landing bytes, pool {self.pool_bytes}")
        if self.live and self.live[0][2] <= self.waited:
            # regions whose last call every peer has acked past a wait already enqueued: their threshold would be a
            # no-op (ackwait / start skip thr <= waited), so they need no tracking (keeps this O(calls in flight))
            self.live = [e for e in self.live if e[2] > self.waited]
        pending = [(x, y) for x, y, u in self.live if u > self.acked]
        a, wraps = self.head, 0
        while True:
            if a + need > self.pool_bytes:
                a, wraps = 0, wraps + 1
                if wraps > 1:
                    raise RuntimeError(f"landing pool {self.pool_bytes} B too small for {need} B next to the calls in "
                                       f"flight ({len(pending)})")
            clash = [y for x, y in pending if x < a + need and a < y]
            if not clash:
                break
            a = max(clash)
        b = a + need
        prev = max([u for x, y, u in self.live if x < b and a < y], default=0)
        self.live = [(x, y, u) for x, y, u in self.live if not (x < b and a < y)] + [(a, b, c)]
        self.head = b
        return a, prev

    # ------------------------------------------------------------------ one call
    def _call(self, srcs, nbytes, stream, consume, final=True, fsum=None):
        """srcs: {peer: (address of my piece for that peer)}; consume(pieces) enqueues the consumer on the stream,
        pieces = {sender: uint8 view of its landed piece}. final: end with the wait for the peers' acks (the
        outgoing copies done, the sources free)."""
        self.c += 1
        c = self.c
        st = stream.cuda_stream
        off, prev = self._region(nbytes, c)
        j = c % self.K
        thr = max(prev, self.slot_call[j])
        self.slot_call[j] = c
        dep = self._dep(c)
        for e in self.peers:
            dst = self.remote[e] + off + [x for x in range(self.W) if x != e].index(self.r) * nbytes
            d = (c_u64 * 1)(dep)
            _chk(self.H.hsa_amd_memory_async_copy_on_engine(dst, self.agent[e], srcs[e], self.agent[self.r], nbytes,
                                                             1, d, self.out_slot[e][j], 1 << self.engine[e], False),
                 f"copy {self.r} -> {e}")
        pieces = {s: self.pool[off + i * nbytes: off + (i + 1) * nbytes] for i, s in enumerate(self.peers)}
        if self.mode == "kernel":
            rec = self.rec.data_ptr()
            with torch.cuda.stream(stream):
                self.nrel += 1
                self.k["release" if self.wb else self.krel](8 if self.wb else 1, st, rec,
                                                                  (self.t_dep_addr + 64 * self.dep_row[dep], self.cnt),
                                  (thr, 8 * self.nrel))
                if fsum is not None:            # (own rows, out): receive + sum in one resident kernel
                    own, out = fsum
                    G, wv = self.fused, self.fwaves
                    slot = (self.nfs % self.stamp_calls) if self.stamp_calls else 0
                    self.nfs += 1
                    self.k_rs(G, st, self.fsrec.data_ptr() + slot * G * wv * 64,
                              (self.t_inc_addr + 64 * j, own, self.pool.data_ptr() + off, out),
                              (nbytes // 16, nbytes, G * wv * 64))
                else:
                    self.k[self.krecv](1, st, rec, (self.t_inc_addr + 64 * j,))
                    consume(pieces)
                self.k[self.kfin](1, st, rec, (self.t_inc_addr + 64 * j, self.t_ack.data_ptr()), (c, 1 if final else 0))
            assert not self.inflight, "blocking calls can't mix with split-phase calls in flight"
            self.acked = c
            return
        if thr:
            for e in self.peers:
                self._wait(st, self.ackp[e], thr)
        self._write(st, self.depp[dep], 0)
        for s in self.peers:
            self._wait(st, self.incp[s][j], 0, eq=True)
        with torch.cuda.stream(stream):
            consume(pieces)
        for s in self.peers:
            self._write(st, self.incp[s][j], 1)
        self._write(st, self.myackp, c)
        if final:
            for e in self.peers:
                self._wait(st, self.ackp[e], c)

    # ------------------------------------------------------------------ split phases (one stream, glm_sp.py)
    # A call in four steps, each enqueued on the caller's stream where it belongs in the compute order (kernel mode):
    #   h = reserve(nbytes, "rs" | "ag")   host: call number, landing region (same offset on every rank), slot
    #   [ag: protect(h, st); the caller writes its own piece into h.mine]
    #   start(h, srcs, st)                 host enqueues the copies (gated); a release kernel after the producer
    #   wait(h, st)                        receive kernel: the pieces have landed (h.region; kernel-ordered readers
    #                                      need no cache maintenance)
    #   done(h, st)                        finish kernel: incoming reset, ack = c (the region may be reused)
    # "rs": the region holds the P peers' pieces (sender order = peers); "ag": W pieces in rank order, piece r is
    # this rank's own (the caller fills it; it is also the copies' source), so the region is the gathered tensor.
    # done() may come out of call order: the published ack is the highest c with every call <= c done, and
    # regions / slots of calls above it count as in flight (no wait ever needs an ack this stream hasn't
    # published yet: else a same-stream deadlock). Sources must outlive their copies: they are complete once the
    # peers' acks pass the call (ackwait(), at a point this rank's own ack has passed it).
    class Handle:
        __slots__ = ("c", "off", "j", "thr", "nbytes", "kind", "region", "mine", "started")

    def reserve(self, nbytes, kind):
        assert self.mode == "kernel" and kind in ("rs", "ag") and nbytes % 16 == 0
        h = SdmaComm.Handle()
        self.c += 1
        h.c, h.nbytes, h.kind, h.started = self.c, nbytes, kind, False
        self.inflight.add(h.c)
        n = len(self.peers) if kind == "rs" else self.W
        h.off, prev = self._region(nbytes, h.c, n)
        h.j = h.c % self.K
        if self.slot_call[h.j] > self.acked:
            raise RuntimeError(f"slot ring ({self.K}) too small for the calls in flight")
        h.thr = max(prev, self.slot_call[h.j])
        self.slot_call[h.j] = h.c
        h.region = self.pool[h.off:h.off + n * nbytes]
        h.mine = self.pool[h.off + self.r * nbytes:h.off + (self.r + 1) * nbytes] if kind == "ag" else None
        return h

    def ackwait(self, thr, stream):
        """Stream-ordered wait until every peer's ack >= thr (no-op if an earlier wait on this stream covered it)."""
        if thr <= self.waited:
            return
        assert thr <= self.acked, (thr, self.acked)
        self.waited = thr
        self.nrel += 1
        self.k[self.krel](1, stream.cuda_stream, self.rec.data_ptr(),
                          (self.t_dep_addr + 64 * self.scratch_row, self.cnt), (thr, 8 * self.nrel))

    def protect(self, h, stream):
        """Before the caller writes h.mine: the region's previous users are done on every rank."""
        self.ackwait(h.thr, stream)

    def start(self, h, srcs, stream, push=None):
        """srcs: {peer: address of the bytes for that peer} ("rs"); ignored for "ag" (the source is h.mine).
        push (default self.kseam): the CUs store the pieces (one _push_kernel launch, in stream order after the
        producer) instead of the engines; rs sources then at one stride (srcs[e] = base + e x nbytes)."""
        assert not h.started
        h.started = True
        if getattr(self, "kseam", False) if push is None else push:
            return self._push(h, srcs, stream)
        dep = self._dep(h.c)
        if self._rs_idx is None:
            self._rs_idx = {e: [x for x in range(self.W) if x != e].index(self.r) for e in self.peers}
        d = self._deparr.get(dep)
        if d is None:
            d = self._deparr[dep] = (c_u64 * 1)(dep)
        mine = h.mine.data_ptr() if h.kind != "rs" else 0
        for e in self.peers:
            if h.kind == "rs":
                dst = self.remote[e] + h.off + self._rs_idx[e] * h.nbytes
                src = srcs[e]
            else:
                dst = self.remote[e] + h.off + self.r * h.nbytes
                src = mine
            _chk(self.H.hsa_amd_memory_async_copy_on_engine(dst, self.agent[e], src, self.agent[self.r], h.nbytes,
                                                             1, d, self.out_slot[e][h.j], 1 << self.engine[e], False),
                 f"copy {self.r} -> {e}")
        thr = 0 if h.thr <= self.waited else h.thr
        if thr:
            self.waited = thr
        self.nrel += 1
        self.k[self.krel](1, stream.cuda_stream, self.rec.data_ptr(),
                          (self.t_dep_addr + 64 * self.dep_row[dep], self.cnt), (thr, 8 * self.nrel))

    def _push(self, h, srcs, stream):
        n = h.nbytes // 16
        G = -(-n // (256 * PUSH_K))
        if G > PUSH_GMAX:
            raise RuntimeError(f"push of {h.nbytes} B needs {G} workgroups (max {PUSH_GMAX})")
        if h.kind == "rs":
            e0 = self.peers[0]
            src = srcs[e0] - e0 * h.nbytes
            assert all(srcs[e] == src + e * h.nbytes for e in self.peers), "push rs: sources not at one stride"
            off = h.off
        else:
            src = h.mine.data_ptr()
            off = h.off + self.r * h.nbytes
        thr = 0 if h.thr <= self.waited else h.thr
        if thr:
            self.waited = thr
        self.ptgt = (self.ptgt + G) & 0xFFFFFFFF
        self.npush += 1
        self.k_push[h.kind](G, stream.cuda_stream, self.prec.data_ptr(),
                            (self.t_rem.data_ptr(), self.t_sig_addr + 64 * h.j, src, self.t_ack.data_ptr()),
                            (n, off, self.ptgt, thr))

    def wait(self, h, stream):
        self.k[self.krecv](1, stream.cuda_stream, self.rec.data_ptr(), (self.t_inc_addr + 64 * h.j,))

    def done(self, h, stream):
        self.inflight.remove(h.c)
        while self.acked + 1 <= self.c and self.acked + 1 not in self.inflight:
            self.acked += 1
        self.k[self.kfin](1, stream.cuda_stream, self.rec.data_ptr(), (self.t_inc_addr + 64 * h.j, self.t_ack.data_ptr()),
                         (self.acked, 0))

    def fits_rows(self, t, op):
        """Whether `op` ("ag" of t as this rank's piece, "rs" / "ar" / "a2a" of t as the whole input) runs here: rows
        divisible by the rank count, contiguous-able, and its pieces fit the landing pool (else the caller keeps
        RCCL; shapes are equal on every rank, so is the decision)."""
        piece = t.numel() * t.element_size() if op == "ag" else t.numel() * t.element_size() // self.W
        if op != "ag" and t.shape[0] % self.W:   # rs / ar / a2a: rows split over the ranks
            return False
        if op in ("rs", "ar") and t.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        return len(self.peers) * piece <= self.pool_bytes and piece % 4 == 0

    # ------------------------------------------------------------------ collectives
    def all_gather(self, out, x, stream, final=True):
        m = x.shape[0]
        assert out.shape[0] == self.W * m and out.dtype == x.dtype and x.is_contiguous() and out.is_contiguous()
        nb = x.numel() * x.element_size()
        shape = x.shape

        def consume(pieces):
            mine = out[self.r * m:(self.r + 1) * m]
            if mine.data_ptr() != x.data_ptr():
                mine.copy_(x)
            if self.mode == "kernel" and nb % 4 == 0:
                n4 = nb // 4
                land = pieces[self.peers[0]].view(torch.int32)
                _copyN[(triton.cdiv(n4, 4096), len(self.peers))](out.view(-1).view(torch.int32), land, n4, R=self.r,
                                                                 BLOCK=4096)
                return
            for s, p in pieces.items():
                out[s * m:(s + 1) * m].copy_(p.view(x.dtype).view(shape))
        self._call({e: x.data_ptr() for e in self.peers}, nb, stream, consume, final)

    def all_to_all(self, out, x, stream, final=True):
        """out [W * m, ...] <- row block `rank` of every rank's x [W * m, ...] (block j of out from rank j)."""
        m = x.shape[0] // self.W
        assert x.shape[0] == self.W * m and out.shape == x.shape and x.is_contiguous() and out.is_contiguous()
        rows = [x[k * m:(k + 1) * m] for k in range(self.W)]
        nb = rows[0].numel() * x.element_size()
        shape = rows[0].shape

        def consume(pieces):
            out[self.r * m:(self.r + 1) * m].copy_(rows[self.r])
            if self.mode == "kernel" and nb % 4 == 0:
                n4 = nb // 4
                land = pieces[self.peers[0]].view(torch.int32)
                _copyN[(triton.cdiv(n4, 4096), len(self.peers))](out.view(-1).view(torch.int32), land, n4, R=self.r,
                                                                 BLOCK=4096)
                return
            for s, p in pieces.items():
                out[s * m:(s + 1) * m].copy_(p.view(x.dtype).view(shape))
        self._call({e: rows[e].data_ptr() for e in self.peers}, nb, stream, consume, final)

    def reduce_scatter(self, out, x, stream, final=True):
        m = x.shape[0] // self.W
        assert x.shape[0] == self.W * m and out.shape[0] == m and x.is_contiguous() and out.is_contiguous()
        rows = [x[k * m:(k + 1) * m] for k in range(self.W)]
        nb = rows[0].numel() * x.element_size()
        shape = rows[0].shape

        def consume(pieces):
            blocks = [rows[k] if k == self.r else pieces[k].view(x.dtype).view(shape) for k in range(self.W)]
            if self.mode == "kernel":                # one kernel: the fp32 sum in rank order
                n = rows[0].numel()
                land = pieces[self.peers[0]].view(x.dtype)
                _sumN[(triton.cdiv(n, 4096),)](out.view(-1), rows[self.r].reshape(-1), land, n, R=self.r, W=self.W,
                                               BLOCK=4096)
                return
            acc = blocks[0].float()
            for b in blocks[1:]:
                acc.add_(b)
            out.copy_(acc)
        fsum = None
        if self.mode == "kernel" and self.fused and x.dtype == torch.bfloat16 and nb % 16 == 0:
            fsum = (rows[self.r].data_ptr(), out.data_ptr())
        self._call({e: rows[e].data_ptr() for e in self.peers}, nb, stream, consume, final, fsum)

    def fused_stamps(self):
        """Per recorded recvsum call (ring order, oldest first; syncs): µs from the first workgroup's start to the
        last poll done, and to the last workgroup's end; the spread of the workgroups' starts (dispatch delay)."""
        G, wv = self.fused, self.fwaves
        n = min(self.nfs, self.stamp_calls)
        r = self.fsrec.view(-1, G * wv, 16)[:n].cpu().numpy().astype("int64")
        rt0 = r[:, :, 4] | (r[:, :, 5] << 32)
        rt1 = r[:, :, 6] | (r[:, :, 7] << 32)
        user = r[:, :, 15] & 0x3FFFFFFF
        start = rt0.min(1)
        poll = ((user - (start[:, None] & 0x3FFFFFFF)) % (1 << 30)).max(1)
        end = rt1.max(1) - start
        spread = rt0.max(1) - start
        timeouts = int(((r[:, :, 15] >> 30) & 1).sum())
        order = list(range(self.nfs % self.stamp_calls, n)) + list(range(0, self.nfs % self.stamp_calls)) \
            if self.nfs > self.stamp_calls else list(range(n))
        return [(poll[i] / 100, end[i] / 100, spread[i] / 100) for i in order], timeouts

    def all_reduce(self, x, out, stream):
        m = x.shape[0] // self.W
        with torch.cuda.stream(stream):
            q = torch.empty((m,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        self.reduce_scatter(q, x, stream, final=False)   # x stays the caller's until the all-gather's end
        self.all_gather(out, q, stream)          # q: the stream's own pool, used only on it (and freed after it)
