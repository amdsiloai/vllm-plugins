"""The prefill stack's data-parallel attention (glm_sp._layer_dp) under DCP.

Under DCP a rank holds 1/W of every request's tokens (position p on rank p % W at local position p // W; vLLM's slot
mapping is -1 for the others, so the stack's fused_norm_rope already writes only the owned tokens). The DP path reads
whole contexts in two places (the prefill indexer's K gather, the sparse MLA's slot conversion); here they read a
per-layer buffer instead:

    lat = [ gathered context: every rank's local latent rows of the prefill requests' earlier chunks [0, cs_r),
            W x LT rows, rank-major (one all-gather a layer)
          | scratch: this step's rows in step-row order, written by a second fused_norm_rope (every rank has every
            row's kv_c / k_pe after seam B), Npad rows ]
    position p of request r -> p < cs_r: (p % W) LT + off_r + p // W;  else W LT + qsl_r + (p - cs_r)

the same for the indexer K on index layers (gathered context K + a scratch indexer cache, then one contiguous
global-order K for P2 with global ks / ke). Decode rows of a mixed step (rank 0's first rows of sub-batch 0, keys on
every rank): rank 0 broadcasts their index q / weights and 64-head mqa q, every rank runs the local decode indexer +
vLLM's merge and the 64-head partial MLA over its keys with the LSE, the partials are all-gathered and rank 0 merges
them. The context gathers run on the copy engines a layer ahead (gather_start; GLM_DCP_SP_SDMA=0, or a step
split into context groups: RCCL); the decode rows' broadcasts and partials go over RCCL.

In-flight prefix hits: vLLM caches a block's hash when the block is *scheduled*, so a request scheduled
in the same step can hit blocks another request computes in that step (17 at once on one cold shared prefix: the
first one's last prefix chunk and the others' tails in one step). Positions of such a context [0, cs_r) hold KV only
in this step's rows; the gathered context (read from the paged cache before the step's writes, a layer ahead on
SDMA) is stale there. plan() points them at the writer's scratch row (_redirect: block-table keys of the step's rows
vs the context's, on the device, no sync); the sparse MLA reads its rows through the same map (gidx). The writer's
rows must be in the reader's sub-batch or an earlier one: glm_sp.run picks the split (inflight_split).
"""

import os

_plans = {}
_st = {"logged": False}
_SYNC = [int(os.environ.get("GLM_DCP_SP_SYNC", "0") or 0)]       # debug: sync + log after each stage, first n


def sync(what):
    if _SYNC[0] > 0:
        import torch

        _SYNC[0] -= 1
        torch.cuda.synchronize()
        _log().info("glm dcp sp: ok after %s", what)


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def active(attn):
    return getattr(getattr(attn, "impl", None), "dcp_world_size", 1) > 1


CTX_BUDGET = int(os.environ.get("GLM_DCP_CTX_BUDGET", "1200000"))   # gathered context tokens per group (below)
# GLM_DCP_NATIVE: a prefill request whose new rows are few against its cached context (prefix caching: a short tail
# on a long prefix, tail x RATIO < context) is attended the DCP way instead of gathered: every rank scores and attends
# ITS shard of the context for every such row, the partials are LSE-merged at the row's owner (native_rows). Traffic ~0.5 MB a row a layer at W 8 instead of ~620 B a context token; no gather buffers.
NATIVE = os.environ.get("GLM_DCP_NATIVE", "0") == "1"
RATIO = float(os.environ.get("GLM_DCP_NATIVE_RATIO", "730"))
NCHUNK = int(os.environ.get("GLM_DCP_NATIVE_CHUNK", "256"))          # native rows per indexer / MLA / combine call
A2A = os.environ.get("GLM_DCP_NATIVE_A2A", "1") == "1"   # the partials to their owners only (all-to-all; else all-gather)
STATS = os.environ.get("GLM_DCP_STATS", "")     # a dir: per step (rank 0) the prefill requests, paths, duplication


def stats(path, md, W, rank, cs, qlen, mode, gathered, bs, ndr):
    """GLM_DCP_STATS: one JSONL line per step and plan (rank 0 only; syncs): the prefill requests [tail, cached
    context, "n" native / "g" gathered], the gathered context tokens (sum over the groups of W x LT), the duplicated
    share of them (local blocks gathered more than once in the step: requests sharing a cached prefix), the
    previous step's peak allocated VRAM (then reset)"""
    import json
    import time

    import torch

    if not STATS or rank != 0:
        return
    if "f" not in _st:
        os.makedirs(STATS, exist_ok=True)
        _st["f"] = open(f"{STATS}/dcp-{os.getpid()}.jsonl", "a", buffering=1)
    tot = uniq = 0
    seen = set()
    for i, (c, m) in enumerate(zip(cs, mode)):
        if m != "g" or c <= 0:
            continue
        nb = -(-(-(-c // W)) // bs)                      # this rank's blocks of the cached context
        ids = md.block_table[ndr + i, :nb].tolist()
        tot += nb
        new = [b for b in ids if b not in seen]
        uniq += len(new)
        seen.update(new)
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _st["f"].write(json.dumps(dict(t=round(time.monotonic(), 3), path=path, reqs=[[q, c, m] for q, c, m in
                                    zip(qlen, cs, mode)], gathered=gathered, dup=(tot - uniq) * bs * W,
                                   peak_prev=peak, alloc=torch.cuda.memory_allocated())) + "\n")


def h2d(x, dtype, dev):
    """a small host list to the device without a sync (torch.tensor(x, device=...) and .to(dev) block: a pinned staging
    copy, non-blocking; the caching host allocator keeps it until the copy ran)"""
    import torch

    return torch.tensor(x, dtype=dtype, pin_memory=True).to(dev, non_blocking=True)


def host_lens(md, a, b):
    """(seq_lens[a:b], query_start_loc[a:b + 1]) as lists from the host copies glm_dcp attaches at metadata build (exact
    for prefill rows; no GPU sync), else from the device tensors (a sync each)"""
    s, q = getattr(md, "_glm_seq_cpu", None), getattr(md, "_glm_qsl_cpu", None)
    if s is not None and q is not None:
        return s[a:b].tolist(), q[a:b + 1].tolist()
    if not _st.get("hostwarn"):
        _st["hostwarn"] = True
        _log().warning("glm dcp sp: no host copies of the metadata's lengths: GPU syncs in the plans")
    return md.seq_lens[a:b].tolist(), md.query_start_loc[a:b + 1].tolist()


def _inflight_any(fc):
    """whether glm_sp.run saw an in-flight hit this step (or couldn't tell): the redirect is needed"""
    from . import glm_sp

    return glm_sp._inflight[0] is not fc or glm_sp._inflight[1]


def _writers(md, positions, Bv):
    """(sorted keys, their step rows) of the step's rows: key = block id * Bv + position % Bv (Bv: tokens a block over
    the DCP ranks), the identity of a KV slot across the requests sharing a block"""
    import torch

    n0 = md.num_actual_tokens
    pos = positions[:n0].long()
    key = md.block_table[md.req_id_per_token[:n0].long(), pos // Bv].long() * Bv + pos % Bv
    skey, order = torch.sort(key)
    return skey, order


def _redirect(gidx, md, r0, seq, cs, cuL, wk, scratch0, Bv, dev):
    """In-flight prefix hits: gidx entries of context positions (p < cs) whose slot one of the step's rows writes -> that row's
    scratch row (scratch0 + step row). Requests r0 .. r0 + len(seq) - 1, gidx laid out per request at cuL."""
    import torch

    skey, wrow = wk
    T = cuL[-1]
    L = h2d(seq, torch.long, dev)
    k = torch.repeat_interleave(torch.arange(len(seq), device=dev), L, output_size=T)
    p = torch.arange(T, device=dev) - h2d(cuL[:-1], torch.long, dev)[k]
    key = md.block_table[r0 + k, p // Bv].long() * Bv + p % Bv
    j = torch.searchsorted(skey, key).clamp_(max=skey.numel() - 1)
    hit = (skey[j] == key) & (p < h2d(cs, torch.long, dev)[k])
    torch.where(hit, scratch0 + wrow[j], gidx, out=gidx)


def plan(md, positions, N, stride_rows, dev):
    """per step (shared by the layers with this metadata). The prefill requests' contexts are gathered per layer
    into buffers of ~840 B a context token (latent + indexer K + its contiguous copy): with prefix caching one step
    can hold many short tails each over a long cached prefix (21 x 1M: OOM). So the requests are
    split, in step order, into groups of at most CTX_BUDGET context tokens (a longer request alone), each gathered
    and attended in turn (att2_dcp: every rank walks the same groups, the collectives stay matched). pl["groups"]:
    per group a view of pl with the group's gather layout (LT, cnt, off, src, gidx, T, seq; ndr / nr its requests,
    rlo / rhi its step rows); one group: pl itself (the single-pass path, SDMA prefetch included)."""
    import torch

    from vllm.distributed import get_dcp_group

    from vllm.forward_context import get_forward_context

    fc = get_forward_context()               # (the object, held: an id() of a freed one can come back)
    if _plans.get("_step") is not fc:        # a new step: plans of every metadata object (KV-cache group) anew
        assert not _pref, f"SDMA gathers started but never finished: {list(_pref)}"
        _plans.clear()
        _plans["_step"] = fc
    pl = _plans.get(id(md))
    if pl is not None and pl["md"] is md and pl["N"] == N:
        return pl
    g = get_dcp_group()
    W, rank = g.world_size, g.rank_in_group
    ndr, nr, nd = md.num_decodes, md.num_reqs, md.num_decode_tokens
    seq, qsl = host_lens(md, ndr, nr)
    qlen = [qsl[i + 1] - qsl[i] for i in range(len(seq))]
    cs = [L - q for L, q in zip(seq, qlen)]
    parts, run, nat = [], 0, []              # [i0, i1) request ranges (gathered), native step-row ranges
    for i, c in enumerate(cs):
        if NATIVE and c > 0 and qlen[i] * RATIO < c:
            nat.append((qsl[i], qsl[i + 1]))
            run = CTX_BUDGET + 1             # (a native request ends the current group: groups stay contiguous)
            continue
        if not parts or run + c > CTX_BUDGET and parts[-1][1] > parts[-1][0]:
            parts.append([i, i])
            run = 0
        parts[-1][1] = i + 1
        run += c
    bs = md.block_size
    # the step's prefill rows by (block, offset) key, when some request's context may reach rows another one writes
    wk = _writers(md, positions, W * bs) if _inflight_any(fc) and max(cs, default=0) > 0 else None
    Npad = (N + 63) // 64 * 64
    roff = torch.zeros(N, dtype=torch.long, device=dev)
    rcs = torch.zeros(N, dtype=torch.long, device=dev)
    rq0 = torch.zeros(N, dtype=torch.long, device=dev)
    rks = torch.zeros(N, dtype=torch.int32, device=dev)
    lay = []
    for i0, i1 in parts:
        gcs = cs[i0:i1]
        lloc = [(c + W - 1) // W for c in gcs]
        cnt = [max(0, (c - rank + W - 1) // W) for c in gcs]
        off = [0]
        for x in lloc:
            off.append(off[-1] + x)
        LT = off[-1]
        src = torch.zeros(LT, dtype=torch.long, device=dev)
        for k, r in enumerate(range(ndr + i0, ndr + i1)):
            if cnt[k]:
                j = torch.arange(cnt[k], device=dev)
                src[off[k]:off[k] + cnt[k]] = md.block_table[r, j // bs].long() * stride_rows + j % bs
        cuL = [0]
        for L in seq[i0:i1]:
            cuL.append(cuL[-1] + L)
        gidx = torch.empty(cuL[-1], dtype=torch.long, device=dev)
        for k, L in enumerate(seq[i0:i1]):
            p = torch.arange(L, device=dev)
            gidx[cuL[k]:cuL[k] + L] = torch.where(p < gcs[k], (p % W) * LT + off[k] + p // W,
                                                  W * LT + qsl[i0 + k] + p - gcs[k])
        if wk is not None and max(gcs) > 0:
            _redirect(gidx, md, ndr + i0, seq[i0:i1], gcs, cuL, wk, W * LT, W * bs, dev)
        # per step row (prefill rows; decode / pad rows unused): offsets into its group's buffers
        for k in range(i1 - i0):
            a, b = qsl[i0 + k], qsl[i0 + k + 1]
            roff[a:b], rcs[a:b], rq0[a:b], rks[a:b] = off[k], gcs[k], qsl[i0 + k], cuL[k]
        lay.append(dict(LT=LT, cnt=cnt, off=off, src=src, gidx=gidx, T=cuL[-1], seq=seq[i0:i1], ndr=ndr + i0,
                        nr=ndr + i1, rlo=qsl[i0], rhi=qsl[i1]))
    n0 = md.num_actual_tokens
    rke = rks.clone()
    rke[:n0] = rks[:n0] + positions[:n0].to(torch.int32) + 1
    if STATS:
        natset = {a for a, _ in nat}
        stats("sp", md, W, rank, cs, qlen, ["n" if qsl[i] in natset else "g" for i in range(len(seq))],
              W * sum(x["LT"] for x in lay), bs, ndr)
    first = lay[0] if lay else dict(LT=0, cnt=[], off=[0], src=torch.zeros(0, dtype=torch.long, device=dev),
                                    gidx=torch.zeros(0, dtype=torch.long, device=dev), T=0, seq=[], ndr=ndr, nr=ndr,
                                    rlo=0, rhi=0)
    pl = dict(md=md, N=N, W=W, rank=rank, Npad=Npad, roff=roff, rcs=rcs,
              rq0=rq0, ks=rks, ke=rke, nd=nd, g=g, nat=nat, **first)
    pl["groups"] = [pl] if len(lay) == 1 else [dict(pl, **x) for x in lay]
    _plans[id(md)] = pl
    if not _st["logged"]:
        _st["logged"] = True
        _log().info("glm dcp sp: first DP step under DCP: %d decode rows, %d requests in prefill (contexts before the "
                    "chunk %s), %d gathered rows per rank", nd, len(seq), cs[:4], pl["LT"])
    if nat and not _st.get("native"):
        _st["native"] = True
        _log().info("glm dcp sp: first step with native rows: %d of %d prefill requests (%d rows; tails %s over "
                    "contexts %s), %d gathered groups", len(nat), len(seq), sum(b - a for a, b in nat),
                    [b - a for a, b in nat[:4]], [c for c, q in zip(cs, qlen) if c > 0 and q * RATIO < c][:4], len(lay))
    if len(lay) > 1 and not _st.get("grouped"):
        _st["grouped"] = True
        _log().info("glm dcp sp: first step over the context budget (%d tokens): %d prefill requests, %d context "
                    "tokens, %d groups", CTX_BUDGET, len(seq), sum(cs), len(lay))
    return pl


def kidx(pl):
    """the step's local indexer-K gather (vLLM's cp_gather_indexer_k_quant_cache_triton over the prefill requests'
    local rows): (tot, cu, t2s, dst), built once per plan. Per layer they cost two blocking H2D copies and a D2H sync
    (repeat_interleave), each draining the queue: ~1.1 s of idle GPU over a 200k prompt at TP8."""
    import torch

    k = pl.get("kidx")
    if k is None:
        cnt, dev = pl["cnt"], pl["src"].device
        tot = sum(cnt)
        cu = t2s = dst = None
        if tot:
            c = h2d(cnt, torch.int32, dev)
            cu = torch.zeros(len(cnt) + 1, dtype=torch.int32, device=dev)
            cu[1:] = torch.cumsum(c, 0)
            t2s = torch.repeat_interleave(torch.arange(len(cnt), dtype=torch.int32, device=dev), c, output_size=tot)
            dst = torch.cat([torch.arange(n, device=dev) + o for n, o in zip(cnt, pl["off"][:-1]) if n])
        Npad = pl["Npad"]
        sbt = torch.arange(Npad // 64, dtype=torch.int32, device=dev)[None]
        scu = h2d([0, Npad], torch.int32, dev)
        st2s = torch.zeros(Npad, dtype=torch.int32, device=dev)
        k = pl["kidx"] = (tot, cu, t2s, dst, sbt, scu, st2s)
    return k


SDMA = os.environ.get("GLM_DCP_SP_SDMA", "1") == "1"
_pref = {}                  # id(attn) -> gather handles started a layer ahead (this step)


def gather_start(attn, pl, idx, sd, st):
    """this layer's context gathers on the copy engines (glm_sp's SdmaComm, "ag": the region is the gathered tensor,
    rank-major): the latent rows, and on index layers the K rows packed [LT, 128 + 4]. None when nothing to gather."""
    import torch

    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    LT = pl["LT"]
    if not LT or sd is None or len(pl["groups"]) != 1:     # (over the context budget: per group, RCCL)
        return None
    md = pl["md"]
    kv = attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view else attn.kv_cache
    kv_rows, _ = flat_kv_row_view(kv, md.block_size)
    D = kv_rows.shape[-1]
    if pl["W"] * LT * (D + 144) * 2 > sd.pool_bytes * 3 // 4:
        return None             # two layers in flight wouldn't fit the landing pool next to the seams: RCCL
    if not sd.fits([(LT * D, "ag")] + ([(LT * 144, "ag")] if idx is not None else [])):
        return None             # not next to the calls in flight now (~1M tokens beside 8 seams)
    g = sd.reserve(LT * D, "ag")
    sd.protect(g, st)
    torch.index_select(kv_rows.view(torch.uint8), 0, pl["src"], out=g.mine.view(LT, D))
    sd.start(g, None, st, push=False)
    gk = None
    if idx is not None:
        dev = pl["src"].device
        tot, cu, t2s, dst = kidx(pl)[:4]
        gk = sd.reserve(LT * 144, "ag")                 # 128 B of K + 4 B of scale, padded to 16 B
        sd.protect(gk, st)
        mine = gk.mine.view(LT, 144)
        if tot:
            kf = torch.empty((tot, 128), dtype=torch.float8_e4m3fn, device=dev)
            sf = torch.empty((tot, 4), dtype=torch.uint8, device=dev)
            ops.cp_gather_indexer_k_quant_cache_triton(idx.k_cache.kv_cache, kf, sf,
                                                       md.block_table[pl["ndr"]:pl["nr"]], cu, t2s)
            mine[dst, :128] = kf.view(torch.uint8)
            mine[dst, 128:132] = sf
        sd.start(gk, None, st, push=False)
    return (g, gk)


def gather_take(attn, pl, idx, sd, st):
    """the handles started for this layer a layer ahead, else started now"""
    h = _pref.pop(id(attn), None)
    if h is not None and h[0] is pl:
        return h[1]
    return gather_start(attn, pl, idx, sd, st)


def gather_prefetch(attn, pl, idx, sd, st):
    _pref[id(attn)] = (pl, gather_start(attn, pl, idx, sd, st))


def gather_finish(h, b, pl, sd, st):
    """wait for the landed pieces and copy them into the layer's buffers"""
    if h is None:
        return
    W, LT = pl["W"], pl["LT"]
    g, gk = h
    sd.wait(g, st)
    b["lat"][:W * LT].copy_(g.region.view(W * LT, -1))
    sd.done(g, st)
    if gk is not None:
        sd.wait(gk, st)
        r = gk.region.view(W * LT, 144)
        b["kg"][:W * LT].copy_(r[:, :128])
        b["sg"][:W * LT].copy_(r[:, 128:132])
        sd.done(gk, st)
    sync("sdma gathers")


def layer_buffers(attn, pl, idx, gather=True, scratch=None):
    """this layer's latent buffer (context gathered + scratch) and, on index layers, the context K gathered + a
    scratch indexer cache. scratch: the buffers of a scratch-only call (a group of a multi-group step, plan()):
    their scratch rows copied in, their scratch indexer cache shared"""
    import torch
    import torch.distributed as dist

    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    md = pl["md"]
    W, LT, Npad = pl["W"], pl["LT"], pl["Npad"]
    dev = pl["src"].device
    kv = attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view else attn.kv_cache
    kv_rows, _ = flat_kv_row_view(kv, md.block_size)
    D = kv_rows.shape[-1]
    lat = torch.empty((W * LT + Npad, D), dtype=torch.uint8, device=dev)
    if LT and gather:
        dist.all_gather_into_tensor(lat[:W * LT], kv_rows.view(torch.uint8)[pl["src"]].contiguous(),
                                    group=pl["g"].device_group)
    b = {"lat": lat, "scratch": lat[W * LT:].view(Npad // 64, 64, D).view(kv.dtype)}
    if scratch is not None:
        lat[W * LT:].copy_(scratch["lat"][-Npad:])
    if idx is not None:
        kc = idx.k_cache.kv_cache
        kg = torch.empty((W * LT + Npad, 128), dtype=torch.uint8, device=dev)
        sg = torch.empty((W * LT + Npad, 4), dtype=torch.uint8, device=dev)
        b["kg"], b["sg"] = kg, sg
        b["iscratch"] = (scratch["iscratch"] if scratch is not None else
                         torch.zeros((Npad // 64,) + tuple(kc.shape[1:]), dtype=kc.dtype, device=dev))
        if not gather:
            sync("layer buffers")
            return b
        k_loc = torch.zeros((LT, 128), dtype=torch.uint8, device=dev)
        s_loc = torch.zeros((LT, 4), dtype=torch.uint8, device=dev)
        tot, cu, t2s, dst = kidx(pl)[:4]
        if tot:
            kf = torch.empty((tot, 128), dtype=torch.float8_e4m3fn, device=dev)
            sf = torch.empty((tot, 4), dtype=torch.uint8, device=dev)
            ops.cp_gather_indexer_k_quant_cache_triton(kc, kf, sf, md.block_table[pl["ndr"]:pl["nr"]], cu, t2s)
            k_loc[dst] = kf.view(torch.uint8)
            s_loc[dst] = sf
        if LT:
            dist.all_gather_into_tensor(kg[:W * LT], k_loc, group=pl["g"].device_group)
            dist.all_gather_into_tensor(sg[:W * LT], s_loc, group=pl["g"].device_group)
    sync("layer buffers")
    return b


def write_scratch(attn, idx, b, positions, lo, hi, q_c, kv_c, k_pe, ik, ikx):
    """every row of [lo, hi) into the scratch caches (the same kernel and format as the real cache write)"""
    import torch

    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope

    slots = torch.arange(lo, hi, dtype=torch.int64, device=kv_c.device)
    dummy = torch.empty((hi - lo, attn.topk_indices_buffer.shape[1]), dtype=attn.topk_indices_buffer.dtype,
                        device=kv_c.device)
    qo = torch.empty_like(q_c)
    fused_norm_rope(
        positions[lo:hi], q_c, attn.q_a_layernorm.weight, attn.q_a_layernorm.variance_epsilon, kv_c,
        attn.kv_a_layernorm.weight, attn.kv_a_layernorm.variance_epsilon, k_pe, attn.rotary_emb.cos_sin_cache,
        ik, ikx[0], ikx[1], ikx[2], ikx[3], dummy, slot_mapping=slots,
        indexer_k_cache=b.get("iscratch"), indexer_cache_shuffled=ikx[5], mla_kv_cache=b["scratch"],
        mla_kv_cache_dtype=attn.kv_cache_dtype, mla_k_scale=attn._k_scale, skip_scale=attn._k_scale_float == 1.0,
        has_indexer=idx is not None, index_rope_interleave=attn._index_rope_interleave, q_c_out=qo)
    sync(f"scratch {lo}-{hi}")


def prefill_indexer(attn, pl, b, q8, w, lo, hi, out, pieces, plog):
    """top-2048 of prefill rows [lo, hi) (step rows) over the global-order K: P2 (plog v6) with global ks / ke"""
    import torch

    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if hi <= lo:
        return
    idx = attn.indexer
    Npad = pl["Npad"]
    kc = torch.empty((Npad, 128), dtype=torch.float8_e4m3fn, device=q8.device)
    sc = torch.empty((Npad, 4), dtype=torch.uint8, device=q8.device)
    bt, cu, t2s = kidx(pl)[4:]
    ops.cp_gather_indexer_k_quant_cache_triton(b["iscratch"], kc, sc, bt, cu, t2s)
    W, LT = pl["W"], pl["LT"]
    b["kg"][W * LT:] = kc.view(torch.uint8)
    b["sg"][W * LT:] = sc
    T = pl["T"]
    # (P2 reads up to 256 keys past a row's end: the stack gives it that slack in vLLM's workspace)
    K = torch.empty((T + 256, 128), dtype=torch.uint8, device=q8.device)
    S = torch.empty((T + 256, 4), dtype=torch.uint8, device=q8.device)
    K[T:].zero_()
    S[T:].zero_()
    torch.index_select(b["kg"], 0, pl["gidx"], out=K[:T])
    torch.index_select(b["sg"], 0, pl["gidx"], out=S[:T])
    K, S = K.view(torch.float8_e4m3fn), S.view(torch.float32)
    out.fill_(-1)
    sync("indexer K")
    ks = pl["ks"][lo:hi]
    plog.topk_split(q8, K, S, w, ks, pl["ke"][lo:hi], out, pieces)
    # P2 returns columns of K (the stack only runs it on one request at offset 0); the MLA wants request positions
    out.copy_(torch.where(out >= 0, out - ks[:, None], out))
    sync(f"indexer P2 {lo}-{hi}")
    del idx


_K = {}


def _ids_kernel():
    """ids / mask of the prefill rows' top-k in one launch (was ~10 torch elementwise kernels a layer on [n, 2048]
    int64)"""
    if "ids" not in _K:
        from vllm.triton_utils import tl, triton

        @triton.jit
        def ids(tk, ts0, ks, gidx, out, msk, K: tl.constexpr):
            # the latent buffer row of each top-k position: the plan's gidx (gathered context, scratch, and the
            # in-flight redirects) at the row's request offset ks
            r = tl.program_id(0)
            c = tl.arange(0, K)
            p = tl.load(tk + r * ts0 + c)
            k0 = tl.load(ks + r)
            v = p >= 0
            g = tl.load(gidx + k0 + p, mask=v, other=0)
            tl.store(out + r * K + c, tl.where(v, g, 0).to(tl.int32))
            tl.store(msk + r * K + c, v.to(tl.uint8))

        _K["ids"] = ids
    return _K["ids"]


def prefill_mla(attn, pl, b, mq, lo, hi, topk_rows, umla, pv, out=None):
    """the sparse MLA of prefill rows [lo, hi) (all heads) over the layer's latent buffer"""
    import torch

    from vllm.platforms import current_platform

    n = hi - lo
    topk = topk_rows.shape[1]
    ids = torch.empty((n, topk), dtype=torch.int32, device=mq.device)
    msk = torch.empty((n, topk), dtype=torch.uint8, device=mq.device)
    _ids_kernel()[(n,)](topk_rows, topk_rows.stride(0), pl["ks"][lo:hi], pl["gidx"], ids, msk, K=topk)
    cnt = pl.get("cnt_full")
    if cnt is None or cnt.shape[0] < n:
        cnt = pl["cnt_full"] = torch.full((max(n, pl["N"]),), topk, dtype=torch.int32, device=ids.device)
    u = dict(ids=ids, mask=msk, cnt=cnt[:n], R=1, bn=64, N=n)
    lat = b["lat"].view(current_platform.fp8_dtype())
    o = umla.umla_fp8(mq, lat, u, attn.impl.scale, attn._q_scale, attn._k_scale, out=out, pv=pv)
    sync(f"mla {lo}-{hi}")
    return o


def decode_rows(attn, pl, R, iq8, iw, mq, heads, qc=None, positions=None):
    """a mixed step's decode rows (rank 0's first nd rows): every rank calls this at the same point; returns the
    merged [nd, heads, 512] attention output on rank 0 (None elsewhere). Rank 0 broadcasts the rows' q_c + scaled
    index weights (4.2 KB a row, one call); the other ranks rebuild the 64-head mqa q and the index q from their
    replicated weights (glm_dp). Index layers: our merge (kernels/dcp/dmerge.py) straight to this rank's slots, cached for
    the shared layers (vLLM's merge inside the MTP draft or without dcomm)."""
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v32.common.kernels import fused_q
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    from . import glm_dcp

    g = pl["g"]
    md, nd = pl["md"], pl["nd"]
    dev = pl["src"].device
    owner = R == 0
    idx = attn.indexer if (attn.indexer is not None and not attn.skip_topk) else None
    if qc is None or positions is None or not hasattr(attn, "_glm_dp"):
        return _decode_rows_bcast(attn, pl, R, iq8, iw, mq, heads)
    ql = attn.q_lora_rank
    # rank 0 sends q_c (the others rebuild the 64-head mqa q) and its index q (fp8) + folded weights as they are
    # (fused_q folds the index q's quant scales into the weights: rebuilding them from folded weights would fold twice)
    ni = idx.n_head * idx.head_dim if idx is not None else 0
    nw = idx.n_head * 4 if idx is not None else 0
    pk = torch.empty((nd, ql * 2 + ni + nw), dtype=torch.uint8, device=dev)
    if owner:
        pk[:, :ql * 2] = qc[:nd].contiguous().view(torch.uint8)
        if idx is not None:
            pk[:, ql * 2:ql * 2 + ni] = iq8[:nd].contiguous().view(torch.uint8).view(nd, ni)
            pk[:, ql * 2 + ni:] = iw[:nd].contiguous().view(torch.uint8).view(nd, nw)
    g.broadcast(pk, src=0)
    if idx is not None:
        iqd = pk[:, ql * 2:ql * 2 + ni].contiguous().view(torch.float8_e4m3fn).view(nd, idx.n_head, idx.head_dim)
        iwd = pk[:, ql * 2 + ni:].contiguous().view(torch.float32).view(nd, idx.n_head)
    if owner:
        mqd = mq[:nd]
    else:
        d = attn._glm_dp
        qcd = pk[:, :ql * 2].contiguous().view(torch.bfloat16)
        qf = d.q_b(qcd)[0].view(nd, d.heads, attn.qk_head_dim)
        q_nope, q_pe = qf.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
        ql_nope = torch.bmm(q_nope.transpose(0, 1), d.W_UK_T).transpose(0, 1)
        _, _, mqd = fused_q(
            positions[:nd], q_pe, attn.rotary_emb.cos_sin_cache, None, None, ql_nope, attn._q_scale, None, 0.0, 0.0,
            has_indexer=False, index_rope_interleave=attn._index_rope_interleave, quantize_mqa=True)
    kv = attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view else attn.kv_cache
    kv_rows, stride_rows = flat_kv_row_view(kv, md.block_size)
    res = None
    if idx is not None:
        if not glm_dcp._st.get("draft"):
            res = _own_merge_rows(attn, md, nd, iqd, iwd, stride_rows)
        if res is None:
            glm_dcp._decode_indexer(attn, get_forward_context(), nd, iqd, iwd, attn.topk_indices_buffer)
            glm_dcp._slots.pop("v", None)
    # (our merge returns the slots and leaves the top-k buffer alone: on an index layer _local_slots would convert the
    # buffer's stale rows: 4.5 % on long-context gsm8k)
    indptr, packed = res if res is not None else glm_dcp._local_slots(attn, md, nd, stride_rows)
    part = torch.empty((nd, heads, attn.kv_lora_rank), dtype=torch.bfloat16, device=dev)
    lse = rocm_aiter_ops.triton_sparse_mla_fwd(
        mqd.contiguous(), kv_rows.reshape(-1, 1, 1, 576), part, attn.impl.scale, indptr, packed,
        kv_lora_rank=attn.kv_lora_rank, qk_rope_head_dim=attn.qk_rope_head_dim, q_scale=attn._q_scale,
        kv_scale=attn._k_scale, has_invalid=False, return_lse=True, dot_precision="bf16")
    return _gather_merge(g, owner, part, lse)


def _own_merge_rows(attn, md, nd, iqd, iwd, stride_rows):
    """our decode-row indexer: local logits + local top-2048 (vLLM's calls: our GLM_DEC_IDX kernels when on), dmerge
    to this rank's slots; cached for the shared layers (glm_dcp._slots). None without dcomm."""
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import get_forward_context
    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    from . import glm_dcp

    dc = glm_dcp._dcomm(attn, nd)
    imd = get_forward_context().attn_metadata.get(attn.indexer.k_cache.prefix)
    if dc is None or imd is None or imd.decode is None or imd.decode.requires_padding:
        return None
    if "dmerge" not in glm_dcp._dc:
        from .kernels.dcp import dmerge

        glm_dcp._dc["dmerge"] = dmerge
    dmerge = glm_dcp._dc["dmerge"]
    op = attn.indexer_op
    dm = imd.decode
    W, I = op.dcp_world_size, op._parallel_config.cp_kv_cache_interleave_size
    mml = cdiv(op.max_model_len, W * I) * I
    qp = iqd.contiguous().reshape(dm.decode_lens.shape[0], -1, *iqd.shape[1:])
    if qp.shape[0] * qp.shape[1] != nd:
        return None
    with _rows(True):                                    # (requires_padding excluded above: 4 rows a request)
        logits = ops.rocm_fp8_paged_mqa_logits(qp, op.k_cache.kv_cache.unsqueeze(-2), iwd.contiguous(), dm.seq_lens,
                                               dm.block_table, dm.schedule_metadata, max_model_len=mml,
                                               compress_ratio=1, cache_layout=op.cache_layout)
    ti = torch.empty((nd, dmerge.K), dtype=torch.int32, device=iqd.device)
    rocm_aiter_ops.indexer_top_k_decode(logits, 1, dm.seq_lens.reshape(-1), ti, dmerge.K)
    idx, cnt = dmerge.merge(dc, logits, ti, md.block_table, md.req_id_per_token, op.dcp_rank, stride_rows,
                            md.block_size)
    res = _compact_dcp_indices(idx, cnt)
    key = (attn.topk_indices_buffer.data_ptr(), md.block_table.data_ptr(), nd, stride_rows)
    glm_dcp._slots["v"] = (key, res, True)               # (our merge: the only source of these slots)
    return res


def _gather_merge(g, owner, part, lse):
    parts = g.all_gather(part.unsqueeze(0).contiguous(), dim=0)          # [W, nd, heads, 512]
    lses = g.all_gather(lse.unsqueeze(0).contiguous(), dim=0)            # [W, nd, heads]
    if not owner:
        return None
    import torch

    m = lses.max(0).values.clamp_min(-1e30)
    wts = torch.exp(lses - m)
    acc = (wts.unsqueeze(-1) * parts.float()).sum(0)
    return (acc / wts.sum(0).unsqueeze(-1)).to(torch.bfloat16)


def _decode_rows_bcast(attn, pl, R, iq8, iw, mq, heads):
    """a mixed step's decode rows (rank 0's first nd rows): every rank calls this at the same point; returns the
    merged [nd, heads, 512] attention output on rank 0 (None elsewhere)"""
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import get_forward_context
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    from . import glm_dcp

    g = pl["g"]
    md, nd = pl["md"], pl["nd"]
    dev = pl["src"].device
    owner = R == 0
    idx = attn.indexer if (attn.indexer is not None and not attn.skip_topk) else None
    if idx is not None:
        iqd = iq8[:nd].contiguous() if owner else torch.empty((nd, idx.n_head, idx.head_dim),
                                                               dtype=torch.float8_e4m3fn, device=dev)
        iwd = iw[:nd].contiguous() if owner else torch.empty((nd, idx.n_head), dtype=torch.float32, device=dev)
        g.broadcast(iqd.view(torch.uint8), src=0)
        g.broadcast(iwd, src=0)
        glm_dcp._decode_indexer(attn, get_forward_context(), nd, iqd, iwd, attn.topk_indices_buffer)
    mqd = mq[:nd].contiguous() if owner else torch.empty((nd, heads, 576), dtype=torch.float8_e4m3fn, device=dev)
    g.broadcast(mqd.view(torch.uint8), src=0)
    kv = attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view else attn.kv_cache
    kv_rows, stride_rows = flat_kv_row_view(kv, md.block_size)
    indptr, packed = glm_dcp._local_slots(attn, md, nd, stride_rows)
    part = torch.empty((nd, heads, attn.kv_lora_rank), dtype=torch.bfloat16, device=dev)
    lse = rocm_aiter_ops.triton_sparse_mla_fwd(
        mqd, kv_rows.reshape(-1, 1, 1, 576), part, attn.impl.scale, indptr, packed, kv_lora_rank=attn.kv_lora_rank,
        qk_rope_head_dim=attn.qk_rope_head_dim, q_scale=attn._q_scale, kv_scale=attn._k_scale, has_invalid=False,
        return_lse=True, dot_precision="bf16")
    parts = g.all_gather(part.unsqueeze(0).contiguous(), dim=0)          # [W, nd, heads, 512]
    lses = g.all_gather(lse.unsqueeze(0).contiguous(), dim=0)            # [W, nd, heads]
    if not owner:
        return None
    m = lses.max(0).values.clamp_min(-1e30)
    wts = torch.exp(lses - m)
    acc = (wts.unsqueeze(-1) * parts.float()).sum(0)
    return (acc / wts.sum(0).unsqueeze(-1)).to(torch.bfloat16)


def native_rows(attn, pl, lo, hi, q, R, a, positions, n_real):
    """GLM_DCP_NATIVE: this sub-batch's native prefill rows (plan(): short tails over long cached contexts), the DCP
    way: every rank calls this at the same point. The rows' owners (the DP split: row x of [lo, hi) is rank
    (x - lo) // q's) share q_c, the index q and weights (one all-gather); every rank rebuilds the 64-head MLA q from
    its DP weight copies (glm_dp), scores its K shard (vLLM's paged logits over each row's causal local length, local
    top-2048, the exact global merge: request positions into the top-k buffer, which the shared layers reuse),
    attends its selected keys (Triton sparse MLA, LSE out), and the partials go to the owners (all-to-all, LSE merge).
    Returns (the owner's native rows as indices into its rows [olo, ohi), their [m, heads, 512] output) or None."""
    import torch
    import torch.distributed as dist

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v32.common.kernels import fused_q
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view, triton_filter_and_convert_dcp_index

    rng = [(max(x, lo), min(y, hi, n_real)) for x, y in pl["nat"]]
    rng = [(x, y) for x, y in rng if y > x]
    if not rng:
        return None
    olo, ohi, qc, _, iq8, iw = a
    md, g, W, rank = pl["md"], pl["g"], pl["W"], pl["rank"]
    dev = qc.device
    nat = torch.cat([torch.arange(x, y, device=dev) for x, y in rng])
    rows = [r for x, y in rng for r in range(x, y)]
    cnt = [0] * W
    for r in rows:
        cnt[(r - lo) // q] += 1
    cmax, M = max(cnt), len(rows)
    idx = attn.indexer if (attn.indexer is not None and not attn.skip_topk) else None
    d = attn._glm_dp
    ql = attn.q_lora_rank
    ni = idx.n_head * idx.head_dim if idx is not None else 0
    nw = idx.n_head * 4 if idx is not None else 0
    # this rank's native rows (indices into its rows [olo, ohi)), packed and all-gathered
    mine = h2d([r - olo for r in rows if (r - lo) // q == R], torch.long, dev)
    pk = torch.zeros((cmax, ql * 2 + ni + nw), dtype=torch.uint8, device=dev)
    if mine.numel():
        pk[:mine.numel(), :ql * 2] = qc[mine].contiguous().view(torch.uint8)
        if idx is not None:
            pk[:mine.numel(), ql * 2:ql * 2 + ni] = iq8[mine].contiguous().view(torch.uint8).view(-1, ni)
            pk[:mine.numel(), ql * 2 + ni:] = iw[mine].contiguous().view(torch.uint8).view(-1, nw)
    allp = g.all_gather(pk.unsqueeze(0), dim=0)                          # [W, cmax, rec]
    rec = torch.cat([allp[w, :cnt[w]] for w in range(W) if cnt[w]])      # [M, rec]: step order (owners ascend)
    qcm = rec[:, :ql * 2].contiguous().view(torch.bfloat16)
    qf = d.q_b(qcm)[0].view(M, d.heads, attn.qk_head_dim)
    q_nope, q_pe = qf.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    ql_nope = torch.bmm(q_nope.transpose(0, 1), d.W_UK_T).transpose(0, 1)
    _, _, mq = fused_q(
        positions[nat], q_pe, attn.rotary_emb.cos_sin_cache, None, None, ql_nope, attn._q_scale, None, 0.0, 0.0,
        has_indexer=False, index_rope_interleave=attn._index_rope_interleave, quantize_mqa=True)
    kv = attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view else attn.kv_cache
    kv_rows, stride_rows = flat_kv_row_view(kv, md.block_size)
    I = md.cp_kv_cache_interleave_size
    req = md.req_id_per_token[nat].to(torch.int32)
    buf = attn.topk_indices_buffer
    topk = md.topk_tokens
    if idx is not None:
        iqm = rec[:, ql * 2:ql * 2 + ni].contiguous().view(torch.float8_e4m3fn).view(M, 1, idx.n_head, idx.head_dim)
        iwm = rec[:, ql * 2 + ni:].contiguous().view(torch.float32).view(M, idx.n_head)
        native_topk(attn, md, nat, req, iqm, iwm, positions[nat], W, rank)
    sel = triton_filter_and_convert_dcp_index(
        req, md.block_table, buf[nat, :topk].contiguous(), W, rank, I, BLOCK_SIZE=md.block_size,
        BLOCK_STRIDE_ROWS=stride_rows, NUM_TOPK_TOKENS=topk, compact_valid_to_front=False)
    out_own = torch.empty((max(1, mine.numel()), d.heads, attn.kv_lora_rank), dtype=torch.bfloat16, device=dev)
    own_pos = [i for i, r in enumerate(rows) if (r - lo) // q == R]       # positions of mine within rows
    for c0 in range(0, M, NCHUNK):
        c1 = min(M, c0 + NCHUNK)
        indptr, packed = _compact_dcp_indices(sel[c0:c1])
        part = torch.empty((c1 - c0, d.heads, attn.kv_lora_rank), dtype=torch.bfloat16, device=dev)
        lse = rocm_aiter_ops.triton_sparse_mla_fwd(
            mq[c0:c1].contiguous(), kv_rows.reshape(-1, 1, 1, 576), part, attn.impl.scale, indptr, packed,
            kv_lora_rank=attn.kv_lora_rank, qk_rope_head_dim=attn.qk_rope_head_dim, q_scale=attn._q_scale,
            kv_scale=attn._k_scale, has_invalid=False, return_lse=True, dot_precision="bf16")
        js = [j for j, i in enumerate(own_pos) if c0 <= i < c1]
        if A2A:                                  # each owner receives only its rows' partials (rows ascend by owner)
            seg = [0] * W
            for r in rows[c0:c1]:
                seg[(r - lo) // q] += 1
            parts = torch.empty((W * len(js), d.heads, attn.kv_lora_rank), dtype=part.dtype, device=dev)
            lses = torch.empty((W * len(js), d.heads), dtype=lse.dtype, device=dev)
            dist.all_to_all_single(parts, part, [len(js)] * W, seg, group=g.device_group)
            dist.all_to_all_single(lses, lse.contiguous(), [len(js)] * W, seg, group=g.device_group)
            parts, ls = parts.view(W, len(js), d.heads, attn.kv_lora_rank), lses.view(W, len(js), d.heads)
        else:
            parts = g.all_gather(part.unsqueeze(0), dim=0)               # [W, m, heads, 512]
            lses = g.all_gather(lse.unsqueeze(0).contiguous(), dim=0)   # [W, m, heads]
            if js:
                sl = h2d([own_pos[j] - c0 for j in js], torch.long, dev)
                parts, ls = parts[:, sl], lses[:, sl]
        if js:
            m = ls.max(0).values.clamp_min(-1e30)
            wts = torch.exp(ls - m)
            acc = (wts.unsqueeze(-1) * parts.float()).sum(0)
            out_own[js[0]:js[-1] + 1] = (acc / wts.sum(0).unsqueeze(-1)).to(torch.bfloat16)
    sync(f"native rows {lo}-{hi}: {M}")
    if not mine.numel():
        return None
    return mine, out_own[:mine.numel()]


def _rows(grouped):
    """glm_dec.rows when GLM_DEC_IDX's hooks are in (else a no-op)"""
    import contextlib

    try:
        from . import glm_dec
    except ImportError:
        return contextlib.nullcontext()
    return glm_dec.rows(grouped)


def native_topk(attn, md, nat, req, iq, iw, pos, W, rank):
    """native rows' top-2048 (request positions) into the top-k buffer rows nat: vLLM's paged logits over each
    row's causal local length of this rank's K shard, the local top-2048, the exact global merge; chunks of NCHUNK
    rows (every rank the same chunks: the merge is a collective). iq [M, 1, heads, dim] fp8, iw [M, heads] fp32"""
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_topk_global
    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    op = attn.indexer_op
    I = md.cp_kv_cache_interleave_size
    topk = md.topk_tokens
    buf = attn.topk_indices_buffer
    p1 = pos.long() + 1                                   # positions <= p owned here: ((q // I) % W == rank)
    cyc = I * W
    nl = ((p1 // cyc) * I + (p1 % cyc - rank * I).clamp(0, I)).to(torch.int32)
    bt = md.block_table[req.long()]
    mml = cdiv(op.max_model_len, W * I) * I
    M = nat.numel()
    for c0 in range(0, M, NCHUNK):
        c1 = min(M, c0 + NCHUNK)
        with _rows(False):                               # (prefill rows: never 4 a request)
            logits = ops.rocm_fp8_paged_mqa_logits(iq[c0:c1], op.k_cache.kv_cache.unsqueeze(-2), iw[c0:c1],
                                                   nl[c0:c1], bt[c0:c1], None, max_model_len=mml, compress_ratio=1,
                                                   cache_layout=op.cache_layout)
        ti = torch.empty((c1 - c0, topk), dtype=torch.int32, device=iq.device)
        rocm_aiter_ops.indexer_top_k_decode(logits, 1, nl[c0:c1], ti, topk)
        _merge_dcp_topk_global(logits, ti, topk, rank, W, I)
        buf[nat[c0:c1], :topk] = ti
