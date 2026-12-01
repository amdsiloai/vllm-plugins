"""DCP decode top-k merge: from this rank's local top-2048 (positions into its local logits) to this
rank's share of the global top-2048 as physical KV slots, in place of vLLM's `_merge_dcp_topk_global` (int64
candidates, RCCL all-gather, torch topk) + `triton_filter_and_convert_dcp_index` + compaction:

    sc = pack(logits, ti)                 # [R, 2048] fp32: the local candidates' scores (-inf for -1)
    g = dcomm.sg(sc)                      # [R, W 2048], every rank the same (push all-gather)
    sel = top-2048 of g                   # aiter's radix top-k (positions in [0, W 2048))
    idx, cnt = convert(sel, g, ti, ...)   # the selected positions this rank owns -> slots, compacted to the front

Every global top-2048 key is in its owner's local top-2048, so g holds it; every rank selects from the same g, so
the shares add up to the global top-2048 (exact up to ties at the 2048th score).
"""

import torch

from vllm.triton_utils import tl, triton

K = 2048
GSEL = __import__("os").environ.get("GLM_DCP_GSEL", "1") == "1"   # the fused global select + convert (dlsel.py)


@triton.jit
def _pack(logits, ls0, ti, ts0, out, K: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, K)
    i = tl.load(ti + r * ts0 + c)
    v = tl.load(logits + r * ls0 + tl.maximum(i, 0).to(tl.int64), mask=i >= 0, other=float("-inf"))
    tl.store(out + r * K + c, v)


@triton.jit
def _convert(sel, ss0, g, gs0, ti, ts0, bt, bts0, req, out, counts, me, stride_rows, BS: tl.constexpr,
             K: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, K)
    p = tl.load(sel + r * ss0 + c)
    own = (p >= 0) & (p // K == me)
    pc = tl.where(own, p, 0).to(tl.int64)
    sc = tl.load(g + r * gs0 + pc, mask=own, other=float("-inf"))
    own &= sc > float("-inf")
    lp = tl.load(ti + r * ts0 + pc % K, mask=own, other=0).to(tl.int64)
    rq = tl.load(req + r).to(tl.int64)
    page = tl.load(bt + rq * bts0 + lp // BS, mask=own, other=0).to(tl.int64)
    slot = (page * stride_rows + lp % BS).to(tl.int32)
    keep = own.to(tl.int32)
    n = tl.sum(keep, 0)
    dst = tl.cumsum(keep, 0) - keep
    tl.store(out + r * K + dst, slot, mask=own)
    tl.store(out + r * K + c, -1, mask=c >= n)
    tl.store(counts + r, n)


def pack(logits, ti):
    R = ti.shape[0]
    out = torch.empty((R, K), dtype=torch.float32, device=ti.device)
    if R:
        _pack[(R,)](logits, logits.stride(0), ti, ti.stride(0), out, K=K)
    return out


def convert(sel, g, ti, block_table, req, me, stride_rows, block_size):
    R = sel.shape[0]
    out = torch.empty((R, K), dtype=torch.int32, device=sel.device)
    cnt = torch.empty((R,), dtype=torch.int32, device=sel.device)
    if R:
        _convert[(R,)](sel, sel.stride(0), g, g.stride(0), ti, ti.stride(0), block_table, block_table.stride(0), req,
                       out, cnt, me, stride_rows, BS=block_size, K=K)
    return out, cnt


def merge(dc, logits, ti, block_table, req, me, stride_rows, block_size, stamp=None, sc=None):
    """-> (idx [R, 2048] this rank's slots compacted to the front, -1 after; counts [R]). stamp(k): the diagnostic
    in-graph stamps (glm_stamp) between the stages; sc: the candidates' scores when the select gave them (no pack)."""
    from vllm._aiter_ops import rocm_aiter_ops

    from ... import glm_stamp as gs

    R = ti.shape[0]
    if sc is None:                       # (dlsel.select gives them with ti)
        sc = pack(logits, ti)
    if stamp:
        stamp(gs.IX_PACK)
    g = dc.sg(sc)
    if stamp:
        stamp(gs.IX_SG)
    if GSEL and block_table.dtype == torch.int32 and req.dtype == torch.int32:
        # the fused global top-2048 + convert (kernels/indexer/dlsel.py: one launch)
        from ..indexer import dlsel

        out = dlsel.global_select(g, ti, block_table, req, me, stride_rows, block_size, R)
        if stamp:
            stamp(gs.IX_SEL)
            stamp(gs.IX_CONV)
        return out
    sel = torch.empty((R, K), dtype=torch.int32, device=ti.device)
    lens = torch.full((R,), g.shape[1], dtype=torch.int32, device=ti.device)
    rocm_aiter_ops.indexer_top_k_decode(g, 1, lens, sel, K)
    if stamp:
        stamp(gs.IX_SEL)
    out = convert(sel, g, ti, block_table, req, me, stride_rows, block_size)
    if stamp:
        stamp(gs.IX_CONV)
    return out
