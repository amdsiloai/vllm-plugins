"""The decode indexer's top-2048 per row of the logits workspace, Triton. A drop-in for vLLM's
`rocm_aiter_ops.indexer_top_k_decode(logits, 1, seq_lens, topk_indices, 2048)`: topk_indices[r] = the positions
(request-local, < seq_lens[r]) of row r's 2048 largest logits in any order, -1 past the row's count.

Exact: values compared as orderable u32 keys (larger value, larger key); ties at the cut taken in position order.
Three launches (+ one memset), static grids (FULL-graph safe):
1. hist: grid (R, P) over BLOCK-wide chunks: per row the 2048-bin histogram of the keys' top 11 bits (sign,
   exponent, 2 mantissa bits); only nonzero bins go to the global histogram (logits occupy few exponent bins).
2. compact: grid (R, P): every program finds the row's threshold bin B (the 2048th largest key's) from the histogram,
   appends its chunk's keys >= bin B and their positions to the row's candidate list (one atomic per program).
   Measured decode rows hold 4.5k-11.6k candidates; CAP = 16384.
3. final: one program per row: the exact 2048th key among the candidates by three digit levels (11 / 11 / 10 bits),
   then the selection written in candidate order.
Rows with more than CAP candidates set the overflow flag (`status[0]`; not handled yet: the caller must check it).
"""

import torch
import triton
import triton.language as tl

K_TOP = 2048
CAP = 16384
BLOCK = 8192
NB = 2048


@triton.jit
def _keys(v):
    b = v.to(tl.uint32, bitcast=True)
    return tl.where((b >> 31) == 1, ~b, b | 0x80000000)


@triton.jit
def _hist_kernel(lg, lstride, ends, hist, BLOCK: tl.constexpr, NB: tl.constexpr):
    r = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    e = tl.load(ends + r)
    if start >= e:
        return
    offs = start + tl.arange(0, BLOCK)
    m = offs < e
    key = _keys(tl.load(lg + r.to(tl.int64) * lstride + offs, mask=m, other=0.0))
    b = tl.where(m, (key >> 21).to(tl.int32), 0)
    h = tl.histogram(b, NB)
    nm = tl.sum((~m).to(tl.int32))
    i = tl.arange(0, NB)
    h = tl.where(i == 0, h - nm, h)
    tl.atomic_add(hist + r * NB + i, h, mask=h > 0, sem="relaxed")


@triton.jit
def _thresh_bin(hist, r, K: tl.constexpr, NB: tl.constexpr):
    """the bin of the row's K-th largest key (-1: the row has fewer than K keys)"""
    i = tl.arange(0, NB)
    hr = tl.load(hist + r * NB + (NB - 1 - i))
    cum = tl.cumsum(hr, 0)
    return NB - 1 - tl.sum((cum < K).to(tl.int32))


@triton.jit
def _compact_kernel(lg, lstride, ends, hist, cnt, ckey, cpos, status, BLOCK: tl.constexpr, NB: tl.constexpr,
                    K: tl.constexpr, CAP: tl.constexpr):
    r = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    e = tl.load(ends + r)
    if start >= e:
        return
    bt = _thresh_bin(hist, r, K, NB)
    offs = start + tl.arange(0, BLOCK)
    m = offs < e
    key = _keys(tl.load(lg + r.to(tl.int64) * lstride + offs, mask=m, other=0.0))
    sel = m & ((key >> 21).to(tl.int32) >= bt)
    ns = tl.sum(sel.to(tl.int32))
    if ns > 0:
        base = tl.atomic_add(cnt + r, ns, sem="relaxed")
        slot = base + tl.cumsum(sel.to(tl.int32), 0) - 1
        ok = sel & (slot < CAP)
        tl.store(ckey + r * CAP + slot, key.to(tl.int32, bitcast=True), mask=ok)
        tl.store(cpos + r * CAP + slot, offs, mask=ok)
        if base + ns > CAP:
            tl.atomic_max(status, 1)


@triton.jit
def _digit_cut(d, live, need, NBD: tl.constexpr):
    """among the live elements' digits d, the digit holding the need-th largest and the live count above it"""
    h = tl.histogram(tl.where(live, d, 0), NBD)
    nd = tl.sum((~live).to(tl.int32))
    i = tl.arange(0, NBD)
    h = tl.where(i == 0, h - nd, h)
    hr = tl.flip(h, 0)
    cum = tl.cumsum(hr, 0)
    k = tl.sum((cum < need).to(tl.int32))          # bins strictly above the cut (from the top)
    above = tl.sum(tl.where(tl.arange(0, NBD) < k, hr, 0))
    return NBD - 1 - k, above


@triton.jit
def _final_kernel(ckey, cpos, cnt, out, ostride, K: tl.constexpr, CAP: tl.constexpr):
    r = tl.program_id(0)
    c = tl.minimum(tl.load(cnt + r), CAP)
    i = tl.arange(0, CAP)
    valid = i < c
    key = tl.load(ckey + r * CAP + i, mask=valid, other=0).to(tl.uint32, bitcast=True)
    pos = tl.load(cpos + r * CAP + i, mask=valid, other=-1)
    if c <= K:
        sel = valid
    else:
        d1, a1 = _digit_cut((key >> 21).to(tl.int32), valid, K, 2048)
        live = valid & ((key >> 21).to(tl.int32) == d1)
        d2, a2 = _digit_cut(((key >> 10) & 2047).to(tl.int32), live, K - a1, 2048)
        live = live & (((key >> 10) & 2047).to(tl.int32) == d2)
        d3, a3 = _digit_cut((key & 1023).to(tl.int32), live, K - a1 - a2, 1024)
        t = (d1.to(tl.uint32) << 21) | (d2.to(tl.uint32) << 10) | d3.to(tl.uint32)
        gt = valid & (key > t)
        eq = valid & (key == t)
        take = K - tl.sum(gt.to(tl.int32))
        sel = gt | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= take))
    slot = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(out + r * ostride + slot, pos, mask=sel & (slot < K))
    n = tl.sum(sel.to(tl.int32))
    j = tl.arange(0, K)
    tl.store(out + r * ostride + j, tl.full([K], -1, tl.int32), mask=j >= n)


@triton.jit
def _final_bisect_kernel(ckey, cpos, cnt, out, ostride, K: tl.constexpr, CAP: tl.constexpr):
    """final, v2: the K-th largest candidate key by bisection on the key bits (32 counting steps, no histograms:
    Triton's tl.histogram costs ~O(elements x bins) here), ties at the cut in candidate order"""
    r = tl.program_id(0)
    c = tl.minimum(tl.load(cnt + r), CAP)
    i = tl.arange(0, CAP)
    valid = i < c
    key = tl.load(ckey + r * CAP + i, mask=valid, other=0).to(tl.uint32, bitcast=True)
    pos = tl.load(cpos + r * CAP + i, mask=valid, other=-1)
    if c <= K:
        sel = valid
    else:
        # largest t with count(key >= t) >= K, built bit by bit from the top
        t = tl.zeros([], dtype=tl.uint32)
        for b in tl.static_range(31, -1, -1):
            cand = t | (1 << b)
            n = tl.sum((valid & (key >= cand)).to(tl.int32))
            t = tl.where(n >= K, cand, t)
        gt = valid & (key > t)
        eq = valid & (key == t)
        take = K - tl.sum(gt.to(tl.int32))
        sel = gt | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= take))
    slot = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(out + r * ostride + slot, pos, mask=sel & (slot < K))
    n = tl.sum(sel.to(tl.int32))
    j = tl.arange(0, K)
    tl.store(out + r * ostride + j, tl.full([K], -1, tl.int32), mask=j >= n)


FINAL = "bisect"


class Scratch:
    """per-call buffers, allocated once per row count (graph-safe: same addresses every replay)"""

    def __init__(self, rows, device):
        self.state = torch.zeros(rows * NB + rows + 1, dtype=torch.int32, device=device)
        self.hist = self.state[: rows * NB]
        self.cnt = self.state[rows * NB: rows * NB + rows]
        self.status = self.state[rows * NB + rows:]
        self.ckey = torch.empty(rows * CAP, dtype=torch.int32, device=device)
        self.cpos = torch.empty(rows * CAP, dtype=torch.int32, device=device)


_scr = {}


def stages(logits, seq_lens, topk_indices, scratch):
    """the four launches as closures (per-stage timing)"""
    R, W = logits.shape
    ends = seq_lens.reshape(-1).int()
    P = triton.cdiv(W, BLOCK)
    return {
        "zero": lambda: scratch.state[: R * NB + R].zero_(),
        "hist": lambda: _hist_kernel[(R, P)](logits, logits.stride(0), ends, scratch.hist, BLOCK=BLOCK, NB=NB,
                                             num_warps=8),
        "compact": lambda: _compact_kernel[(R, P)](logits, logits.stride(0), ends, scratch.hist, scratch.cnt,
                                                   scratch.ckey, scratch.cpos, scratch.status, BLOCK=BLOCK, NB=NB,
                                                   K=K_TOP, CAP=CAP, num_warps=8),
        "final": lambda: (_final_bisect_kernel if FINAL == "bisect" else _final_kernel)[(R,)](
            scratch.ckey, scratch.cpos, scratch.cnt, topk_indices, topk_indices.stride(0), K=K_TOP, CAP=CAP,
            num_warps=16),
    }


def topk_decode(logits, seq_lens, topk_indices, k=K_TOP, scratch=None):
    """logits [R, W] fp32 (W = max_model_len), seq_lens [R] int32 (row r's valid columns), topk_indices [R, >= k]
    int32 out. The status flag (scratch.status) is left set if any row overflowed CAP."""
    assert k == K_TOP
    R, W = logits.shape
    if scratch is None:
        scratch = _scr.get((R, logits.device))
        if scratch is None:
            scratch = _scr[(R, logits.device)] = Scratch(R, logits.device)
    scratch.state[: R * NB + R].zero_()
    ends = seq_lens.reshape(-1).int()
    P = triton.cdiv(W, BLOCK)
    _hist_kernel[(R, P)](logits, logits.stride(0), ends, scratch.hist, BLOCK=BLOCK, NB=NB, num_warps=8)
    _compact_kernel[(R, P)](logits, logits.stride(0), ends, scratch.hist, scratch.cnt, scratch.ckey, scratch.cpos,
                            scratch.status, BLOCK=BLOCK, NB=NB, K=K_TOP, CAP=CAP, num_warps=8)
    (_final_bisect_kernel if FINAL == "bisect" else _final_kernel)[(R,)](
        scratch.ckey, scratch.cpos, scratch.cnt, topk_indices, topk_indices.stride(0), K=K_TOP, CAP=CAP, num_warps=16)
    return topk_indices


# ---------------------------------------------------------------------------------------------------------------
# v2: the histogram comes from dlog v3 (NHC copies per row, XCD-pure); threshold (Triton, sums the copies, finds the
# bin, zeroes the copies and the counts for the next call) -> compaction (Triton: candidate values + positions, the
# clamped count by atomic max) -> asm/idx_topk.py's exact radix top-k (blk_out, K = 2048: one CTA of 16 waves per
# row, <= 16384 elements in VGPRs) on the candidates -> remap (candidate index -> position).

import os as _os
import sys as _sys



@triton.jit
def _thresh_kernel(hist, thr, cnt, clen, above, hist2, K: tl.constexpr, NB: tl.constexpr, NHC: tl.constexpr,
                   CAP: tl.constexpr, REFINE: tl.constexpr):
    """thr[r] = the bin of row r's K-th largest key (-1: < K keys); REFINE (dcmp.py "Refinement"): a row whose
    threshold bin + the bins above hold > CAP keys is flagged (thr + OVF), its eq-class counter preset to K and
    above[r] = its keys in the bins above; hist2[r] zeroed for the flagged rows' histograms"""
    r = tl.program_id(0)
    i = tl.arange(0, NB)
    h = tl.zeros([NB], dtype=tl.int32)
    # the copies are re-zeroed for the next call after the reductions (the loads have landed) behind a barrier: a
    # zero store right after the load of the same address lost the load's value now and then (thr -1 on a row with
    # one full bin, ~1 call in 30 at 64 rows); a store of a zero computed from the loaded value was
    # race-free but slower (14 vs 11 µs)
    for c in tl.static_range(NHC):
        h += tl.load(hist + (r * NHC + c) * NB + (NB - 1 - i))    # reversed: bin NB - 1 first
    cum = tl.cumsum(h, 0)
    x = tl.sum((cum < K).to(tl.int32))                         # the crossing's index (NB: none)
    b = NB - 1 - x
    tl.debug_barrier()
    for c in tl.static_range(NHC):
        tl.store(hist + (r * NHC + c) * NB + i, tl.zeros([NB], dtype=tl.int32))
    if REFINE:
        tot = tl.sum(tl.where(i == x, cum, 0))
        hx = tl.sum(tl.where(i == x, h, 0))
        ovf = (x < NB) & (tot > CAP)
        tl.store(thr + r, b + ovf.to(tl.int32) * OVF)
        tl.store(cnt + r, ovf.to(tl.int32) * K)
        tl.store(above + r, tot - hx)
        tl.store(hist2 + r * NB + i, tl.zeros([NB], dtype=tl.int32))
    else:
        tl.store(thr + r, b)
        tl.store(cnt + r, 0)
    tl.store(clen + r, 0)


@triton.jit
def _thresh2_kernel(thr, hist2, above, thr2, cval, K: tl.constexpr, NB: tl.constexpr, CAP: tl.constexpr):
    """flagged rows: the 22-bit threshold thr2 = B1 << 11 | B2 (B2: the sub-bin of the K-th largest key, counting
    above[r] first), the list's gap [keys above thr2, K) set to -inf (dtk never picks them: >= K finite keys follow);
    other rows: thr2 = -1"""
    r = tl.program_id(0)
    t = tl.load(thr + r)
    if t < OVF:
        tl.store(thr2 + r, -1)
    else:
        i = tl.arange(0, NB)
        h = tl.load(hist2 + r * NB + (NB - 1 - i))
        cum = tl.cumsum(h, 0) + tl.load(above + r)
        x = tl.sum((cum < K).to(tl.int32))
        tl.store(thr2 + r, (t - OVF) * NB + NB - 1 - x)
        ngt = tl.sum(tl.where(i == x, cum - h, 0))
        j = tl.arange(0, K)
        tl.store(cval + r * CAP + j, tl.full([K], float("-inf"), tl.float32), mask=j >= ngt)


@triton.jit
def _compact2_kernel(lg, lstride, ends, thr, cnt, clen, cval, cpos, status, BLOCK: tl.constexpr, CAP: tl.constexpr):
    r = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    e = tl.load(ends + r)
    if start >= e:
        return
    bt = tl.load(thr + r)
    offs = start + tl.arange(0, BLOCK)
    m = offs < e
    v = tl.load(lg + r.to(tl.int64) * lstride + offs, mask=m, other=0.0)
    sel = m & ((_keys(v) >> 21).to(tl.int32) >= bt)
    ns = tl.sum(sel.to(tl.int32))
    if ns > 0:
        base = tl.atomic_add(cnt + r, ns, sem="relaxed")
        slot = base + tl.cumsum(sel.to(tl.int32), 0) - 1
        ok = sel & (slot < CAP)
        tl.store(cval + r * CAP + slot, v, mask=ok)
        tl.store(cpos + r * CAP + slot, offs, mask=ok)
        tl.atomic_max(clen + r, tl.minimum(base + ns, CAP), sem="relaxed")
        if base + ns > CAP:
            tl.atomic_max(status, 1)


@triton.jit
def _compact3_kernel(lg, lstride, ends, thr, cnt, clen, cval, cpos, status, PC: tl.constexpr, BLOCK: tl.constexpr,
                     CAP: tl.constexpr):
    """compaction, v3: PC programs per row looping over its BLOCK-wide chunks (v2's grid was max_model_len / BLOCK
    programs per row, most exiting at once: 128 per row at 1M)"""
    r = tl.program_id(0)
    e = tl.load(ends + r)
    bt = tl.load(thr + r)
    nch = tl.cdiv(e, BLOCK)
    for ch in range(tl.program_id(1), nch, PC):
        offs = ch * BLOCK + tl.arange(0, BLOCK)
        m = offs < e
        v = tl.load(lg + r.to(tl.int64) * lstride + offs, mask=m, other=0.0)
        sel = m & ((_keys(v) >> 21).to(tl.int32) >= bt)
        ns = tl.sum(sel.to(tl.int32))
        if ns > 0:
            base = tl.atomic_add(cnt + r, ns, sem="relaxed")
            slot = base + tl.cumsum(sel.to(tl.int32), 0) - 1
            ok = sel & (slot < CAP)
            tl.store(cval + r * CAP + slot, v, mask=ok)
            tl.store(cpos + r * CAP + slot, offs, mask=ok)
            tl.atomic_max(clen + r, tl.minimum(base + ns, CAP), sem="relaxed")
            if base + ns > CAP:
                tl.atomic_max(status, 1)


PC = 64
CBLOCK = 4096
OVF = tl.constexpr(4096)        # dcmp.OVF: a flagged row's thr offset
_TW = int(_os.environ.get("DTOPK_TW", "8"))     # warps of the threshold kernels
_ASM_THR = _os.environ.get("DTOPK_THR", "asm") == "asm"    # the threshold by dcmp.threshold (asm), not Triton


@triton.jit
def _remap_kernel(sel, cpos, out, ostride, K: tl.constexpr, CAP: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, K)
    s = tl.load(sel + r * K + j)
    p = tl.load(cpos + r * CAP + tl.maximum(s, 0))
    tl.store(out + r * ostride + j, tl.where(s >= 0, p, -1))


_sel_k = {}


def _dtk():
    if "dtk" not in _sel_k:
        from . import dtk

        dtk.kernel()
        _sel_k["dtk"] = dtk
    return _sel_k["dtk"]


def _dcmp():
    if "dcmp" not in _sel_k:
        from . import dcmp

        dcmp.kernel()
        _sel_k["dcmp"] = dcmp
    return _sel_k["dcmp"]


def _select_kernel():
    if "k" not in _sel_k:
        from ...asm import idx_topk
        from ...asm.kmod import Kernel

        d = idx_topk.source(16, CAP // (4 * 1024), k=K_TOP, blk_out=True)
        _sel_k["k"] = (Kernel(d["name"], d["src"], d["ka"]), d)
    return _sel_k["k"]


class Select:
    """the v2 top-2048 for R rows: buffers allocated once (graph-safe); hist = dlog v3's [R, NHC, 2048] copies
    (zero before the first call; the threshold kernel re-zeroes them)"""

    def __init__(self, rows, device, nhc=16):
        self.R, self.nhc = rows, nhc
        i32 = dict(dtype=torch.int32, device=device)
        self.hist = torch.zeros(rows * nhc * NB, **i32)
        self.thr = torch.zeros(rows, **i32)
        self.cnt = torch.zeros(rows, **i32)
        self.clen = torch.zeros(rows, **i32)
        self.status = torch.zeros(1, **i32)
        self.above = torch.zeros(rows, **i32)
        self.thr2 = torch.zeros(rows, **i32)
        self.hist2 = torch.zeros(rows * NB, **i32)
        self.cval = torch.zeros(rows * CAP, dtype=torch.float32, device=device)
        self.cpos = torch.zeros(rows * CAP, **i32)
        self.sel = torch.empty(rows * K_TOP, **i32)
        self.valid = torch.ones(rows + 4, dtype=torch.uint8, device=device)
        self.req = torch.zeros(rows, **i32)
        self.dummy = torch.zeros(16, **i32)

    def stages(self, logits, seq_lens, topk_indices):
        R, W = logits.shape
        ends = seq_lens.reshape(-1).int()
        P = triton.cdiv(W, BLOCK)
        k, d = _select_kernel()
        asm = _os.environ.get("DTOPK_COMPACT", "asm") == "asm" and W % 4096 == 0
        refine = asm and _dcmp().REFINE and not _dcmp().THR        # (the Triton compactions don't refine)
        st = {
            "thresh": (lambda: _dcmp().threshold(self.hist, self.thr, self.cnt, self.clen, self.above, self.hist2,
                                                 R, CAP, refine))
            if _ASM_THR and self.nhc == 16 else
            (lambda: _thresh_kernel[(R,)](self.hist, self.thr, self.cnt, self.clen, self.above, self.hist2,
                                          K=K_TOP, NB=NB, NHC=self.nhc, CAP=CAP, REFINE=refine, num_warps=_TW)),
            "compact": (lambda: _dcmp().compact(logits, ends, self.thr, self.cnt, self.clen, self.cval, self.cpos,
                                                self.status, CAP, hist2=self.hist2))
            if asm else    # dcmp reads whole
            # 4096-value blocks of a row: inside the row only if the width is a multiple
            (lambda: _compact3_kernel[(R, PC)](logits, logits.stride(0), ends, self.thr, self.cnt,
                                                          self.clen, self.cval, self.cpos, self.status, PC=PC,
                                                          BLOCK=CBLOCK, CAP=CAP, num_warps=4))
            if _os.environ.get("DTOPK_COMPACT", "2") == "3" else
            (lambda: _compact2_kernel[(R, P)](logits, logits.stride(0), ends, self.thr, self.cnt, self.clen,
                                              self.cval, self.cpos, self.status, BLOCK=BLOCK, CAP=CAP, num_warps=8)),
        }
        if refine:                       # flagged rows: the 22-bit threshold, then their two-class compaction
            st["thresh2"] = lambda: _thresh2_kernel[(R,)](self.thr, self.hist2, self.above, self.thr2, self.cval,
                                                          K=K_TOP, NB=NB, CAP=CAP, num_warps=_TW)
            st["refine"] = lambda: _dcmp().compact(logits, ends, self.thr2, self.cnt, self.clen, self.cval,
                                                   self.cpos, self.status, CAP, mode="ref")
        if asm and _dcmp().THR:   # threshold there
            del st["thresh"]
            st["compact"] = lambda: _dcmp().compact(logits, ends, self.thr, self.cnt, self.clen, self.cval, self.cpos,
                                                    self.status, CAP, hist=self.hist)
            st["select"] = lambda: _dtk().select(self.cval, self.cnt, self.cpos, topk_indices, R, hist=self.hist)
        elif _os.environ.get("DTOPK_SEL", "dtk") == "dtk":     # the select with the remap and clamp folded in
            st["select"] = lambda: _dtk().select(self.cval, self.cnt, self.cpos, topk_indices, R)
        else:
            st["select"] = lambda: k(R, d["block"], logits=self.cval, lens=self.clen, valid=self.valid, req=self.req,
                                     bt=self.dummy, out_local=self.sel, tk=self.dummy, tk_lens=self.dummy,
                                     lstride=CAP * 4, bt_stride=R, local_stride=K_TOP * 4, bs_log2=0)
            st["remap"] = lambda: _remap_kernel[(R,)](self.sel, self.cpos, topk_indices, topk_indices.stride(0),
                                                      K=K_TOP, CAP=CAP, num_warps=8)
        return st

    def __call__(self, logits, seq_lens, topk_indices):
        for f in self.stages(logits, seq_lens, topk_indices).values():
            f()
        return topk_indices
