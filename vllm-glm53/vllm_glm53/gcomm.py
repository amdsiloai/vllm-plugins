"""Graph-safe push collectives between the TP ranks for the DP step's seams under CUDA graphs (glm_sp).

SdmaComm's calls carry host-side state (call numbers, landing offsets, slots, ack thresholds) in their kernel
arguments, so a captured call can't replay. Here every argument is fixed per (kind, shape): each collective kind owns
one landing buffer per rank (IPC-shared), the sequence number lives in device memory, and each call is ONE kernel:

    g = GComm(rank, cpu_group, world, {kind: landing bytes, ...})     # collective, outside capture
    land = g.ag(kind, x)        # x [q, C] (this rank's rows) -> land [W, q, C]: every rank's rows in rank order
    land = g.rs(kind, p)        # p [W q, C] (rank e's rows at e q ..) -> land [W - 1, q, C]: the peers' pieces of
                                # this rank's rows, peer order (the seam sums them with its own rows in rank order)

A call's kernel (workgroups of 4 waves; thread t of workgroup g moves 16-byte units g 256 K + 256 k + t, k < K):
stores the pieces into the peers' landings (`sc0 sc1`, ag: its own piece into its own landing too), vmcnt(0), one
add per workgroup to a done counter; the workgroup completing it reads seq, sets its flag (seq + 1) in every
peer's flag row of the kind, polls its own row until every peer's flag is seq + 1, resets the counter and stores
seq + 1. The kernel ends when every piece has landed; readers in later kernels need no cache maintenance (as the
copy engines' landings, sdma_comm.py).

Buffer reuse: a kind's landing is reused by its next call only; between the two, every rank takes part in another
collective as a sender after it finished reading the landing (stream order: the reader's consumer runs before its
next push), so no rank can overwrite a landing a peer still reads, and a flag can be at most one call ahead.
Every rank must make the same calls in the same order (graph replays included); main stream only. Polls give up
after ~minutes (bit 30 of the record's s99), as SdmaComm's protocol kernels do.
"""


import torch

from .sdma_comm import _Launch, _poll

K = 4                      # 16-byte units per thread
GMAX = 2048                # workgroups per launch (the record buffer)


def _kernel(P, R, kind, K=K):
    """buf0 = [P peer landing bases (this kind), .., the counters at entry 7: [done, seq] u32, uncached], buf1 = [P
    pointers to this rank's flag in each peer's row of the kind], buf2 = src, buf3 = [own flag row, own landing];
    p0 = 16-byte units per piece, p2 = workgroups."""
    from .asm.harness import Kernel
    assert 1 <= P <= 7 and kind in ("ag", "rs")
    D = [f"{20 + 2 * i}:{21 + 2 * i}" for i in range(P)]
    FL = [f"{36 + 2 * i}:{37 + 2 * i}" for i in range(P)]
    SRC = [f"{50 + 2 * i}:{51 + 2 * i}" for i in range(P)]          # rs: source per peer (after the loads)
    CNT, OWNF, OWNL = "34:35", "64:65", "66:67"
    peer = [i + (i >= R) for i in range(P)]
    rsidx = [R - (R > e) for e in peer]
    body = """
  s_load_dwordx16 s[20:35], s[72:73], 0x0
  s_load_dwordx16 s[36:51], s[74:75], 0x0
  s_load_dwordx4 s[64:67], s[78:79], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s10, s80, 4"""                                         # s10 = piece bytes
    for i in range(P):
        lo, hi = D[i].split(":")
        sh = R if kind == "ag" else rsidx[i]
        body += f"""
  s_mul_i32 s12, s10, {sh}
  s_add_u32 s{lo}, s{lo}, s12
  s_addc_u32 s{hi}, s{hi}, 0"""
        if kind == "rs":
            slo, shi = SRC[i].split(":")
            body += f"""
  s_mul_i32 s12, s10, {peer[i]}
  s_add_u32 s{slo}, s76, s12
  s_addc_u32 s{shi}, s77, 0"""
    if kind == "ag":                                                # own piece into own landing
        lo, hi = OWNL.split(":")
        body += f"""
  s_mul_i32 s12, s10, {R}
  s_add_u32 s{lo}, s{lo}, s12
  s_addc_u32 s{hi}, s{hi}, 0"""
    nld = 1 if kind == "ag" else P
    nst = P + 1 if kind == "ag" else P
    LD = lambda k, i: 8 + 4 * (k * nld + i)                         # noqa: E731
    IDX = 8 + 4 * K * nld
    OFF = IDX + 1
    body += f"""
  s_mul_i32 s12, s2, {256 * K}
  v_add_u32 v{IDX}, s12, v0"""
    for k in range(K):
        body += f"""
  v_add_u32 v{OFF + k}, {256 * k}, v{IDX}
  v_cmp_gt_u32_e64 s[{14 + 2 * (k % 2)}:{15 + 2 * (k % 2)}], s80, v{OFF + k}
  v_lshlrev_b32 v{OFF + k}, 4, v{OFF + k}
  s_nop 4
  s_mov_b64 exec, s[{14 + 2 * (k % 2)}:{15 + 2 * (k % 2)}]
  s_mov_b64 s[{4 + 2 * k}:{5 + 2 * k}], exec"""
        for i in range(nld):
            src = "s[76:77]" if kind == "ag" else f"s[{SRC[i]}]"
            body += f"""
  global_load_dwordx4 v[{LD(k, i)}:{LD(k, i) + 3}], v{OFF + k}, {src}"""
        body += """
  s_mov_b64 exec, -1"""
    for k in range(K):
        body += f"""
  s_waitcnt vmcnt({min(63, nld * (K - 1 - k) + nst * k)})
  s_mov_b64 exec, s[{4 + 2 * k}:{5 + 2 * k}]"""
        for i in range(P):
            r = LD(k, 0 if kind == "ag" else i)
            body += f"""
  global_store_dwordx4 v{OFF + k}, v[{r}:{r + 3}], s[{D[i]}] sc0 sc1"""
        if kind == "ag":
            r = LD(k, 0)
            body += f"""
  global_store_dwordx4 v{OFF + k}, v[{r}:{r + 3}], s[{OWNL}]"""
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
  global_load_dword v3, v1, s[{CNT}] offset:4 sc0 sc1
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s11, v3
  s_add_u32 s11, s11, 1
  v_mov_b32 v2, s11"""
    for i in range(P):
        body += f"""
  global_store_dword v1, v2, s[{FL[i]}] sc0 sc1"""
    body += """
  s_waitcnt vmcnt(0)"""
    for i in range(P):                                              # own flag row entry of peer slot i's rank
        body += f"""
  s_add_u32 s12, s{OWNF.split(':')[0]}, {4 * peer[i]}
  s_addc_u32 s13, s{OWNF.split(':')[1]}, 0""" + _poll(f"f{i}", "12:13", "ge", "s11")
    body += """
  v_mov_b32 v2, 0
  global_store_dword v1, v2, s[34:35] sc0 sc1
  v_mov_b32 v2, s11
  global_store_dword v1, v2, s[34:35] offset:4 sc0 sc1
  s_waitcnt vmcnt(0)
.Lend:"""
    return Kernel(f"gcomm{P}_{kind}_r{R}_k{K}", body=body, waves_per_wg=4, vgprs=OFF + K + 1)


class GComm:
    def __init__(self, rank, cpu_group, world, kinds):
        """kinds: {name: (op "ag" | "rs", landing bytes)}; collective over cpu_group (every rank, same kinds)"""
        from .asm.harness import hip
        from .kernels.allreduce.arn import ipc_alloc

        self.r, self.W = rank, world
        self.peers = [e for e in range(world) if e != rank]
        P = len(self.peers)
        names = sorted(kinds)
        self.kinds = {n: kinds[n] for n in names}
        sizes = {f"land_{n}": max(16, kinds[n][1]) for n in names}
        sizes["flags"] = 64 * len(names)                            # per kind a row of W u32 (64 B apart)
        sizes["cnt"] = 64
        every = ipc_alloc(sizes, rank, cpu_group, world, uncached=("flags", "cnt"))
        dv = torch.device("cuda", torch.cuda.current_device())
        pad = [0] * (7 - P)
        self.land, self.t = {}, {}
        for ki, n in enumerate(names):
            self.land[n] = every[f"land_{n}"][rank]
            t0 = [every[f"land_{n}"][e] for e in self.peers] + pad + [every["cnt"][rank]]
            t1 = [every["flags"][e] + 64 * ki + 4 * rank for e in self.peers] + [0] + pad
            t3 = [every["flags"][rank] + 64 * ki, every[f"land_{n}"][rank]]
            self.t[n] = torch.tensor([t0, t1, t3 + [0] * 6], dtype=torch.int64, device=dv)
        self.k = {op: _Launch(hip(), _kernel(P, rank, op)) for op in ("ag", "rs")}
        self.rec = torch.zeros(GMAX * 4 * 16, dtype=torch.int32, device=dv)
        self.calls = 0
        torch.cuda.synchronize()

    def _call(self, n, op, src, piece):
        kop, nbytes = self.kinds[n]
        assert kop == op and piece % 16 == 0 and (piece * (self.W if op == "ag" else self.W - 1)) <= nbytes, \
            (n, op, piece, nbytes)
        units = piece // 16
        G = -(-units // (256 * K))
        assert G <= GMAX, (n, piece)
        t = self.t[n]
        self.calls += 1
        self.k[op](G, torch.cuda.current_stream().cuda_stream, self.rec.data_ptr(),
                   (t[0].data_ptr(), t[1].data_ptr(), src, t[2].data_ptr()), (units, 0, G, 0))

    def landing(self, n, shape, dtype):
        """the kind's landing as a tensor view (fixed address: graph-safe)"""
        numel = 1
        for s in shape:
            numel *= s
        return _view(self.land[n], shape, dtype, numel)

    def ag(self, n, x):
        assert x.is_contiguous()
        q = x.shape[0]
        self._call(n, "ag", x.data_ptr(), x.numel() * x.element_size())
        return self.landing(n, (self.W, q) + tuple(x.shape[1:]), x.dtype)

    def rs(self, n, p):
        assert p.is_contiguous() and p.shape[0] % self.W == 0
        q = p.shape[0] // self.W
        piece = q * p[0].numel() * p.element_size()
        self._call(n, "rs", p.data_ptr(), piece)
        return self.landing(n, (self.W - 1, q) + tuple(p.shape[1:]), p.dtype)


_views = {}


def _view(addr, shape, dtype, numel):
    """a torch tensor over raw device memory (cached per (addr, shape, dtype): the same object every call)"""
    key = (addr, tuple(shape), dtype)
    v = _views.get(key)
    if v is None:
        class _A:
            __cuda_array_interface__ = dict(shape=(numel * torch.empty(0, dtype=dtype).element_size(),),
                                            typestr="|u1", data=(addr, False), version=3)
        v = torch.as_tensor(_A(), device="cuda").view(dtype).view(shape)
        _views[key] = v
    return v
