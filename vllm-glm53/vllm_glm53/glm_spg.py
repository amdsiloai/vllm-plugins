"""GLM_SP_GRAPH=<rows>: one-sub-batch DP steps under DCP (glm_sp.run, the target model) up to this many rows run
their layers as an eager attention core + one CUDA graph per layer segment.

The step is padded to a row bucket (pad rows: slot -1, zero attention output, dropped). Per layer i:

    core i (eager)   the DCP context gather (copy engines, a layer ahead), the scratch caches, the prefill indexer,
                     the sparse MLA, a mixed step's decode rows -> the attention output o_l (a static buffer)
    segment i        W_UV, o_proj, seam A + all-gather, the MoE, reduce-scatter + seam B, layer i + 1's qkv_a / wk,
                     the [kv | k_pe | index k] all-gather, layer i + 1's front (fused_norm_rope: the paged-cache writes
                     by the step's slot mapping; q_b, W_UK, wq_b, fused_q); the last one: the final norm + gather

The segments' collectives are gcomm's (graph-safe: fixed landings, device sequence numbers), the static inputs
(positions, slot mappings, the residual's own rows, o_l) live outside the graph pool and are refreshed each step.
A bucket's first GLM_SP_GRAPH_WARM steps run the segments eagerly (kernel builds, plans, configs); then each
segment is captured at its first use (every rank at the same point: they all run the same step) and replayed.
Layer 0's front stays eager (its rows come from the replicated embedding).
"""

import os

MAX = int(os.environ.get("GLM_SP_GRAPH", "0") or 0)
_BUCKETS = [b for b in (256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096) if b <= MAX]
_WARM = int(os.environ.get("GLM_SP_GRAPH_WARM", "1"))
# GLM_SP_GRAPH_MIN_FREE=<GiB>: a bucket whose first capture would start below this much free device memory stays eager
# (a bucket's graphs cost ~0.15 GiB of HIP graph objects, the shared pool ~0.4 GiB once; graphs made after vLLM's
# KV sizing come out of its headroom). Per rank: eager and replayed segments make the same gcomm calls.
_MIN_FREE = float(os.environ.get("GLM_SP_GRAPH_MIN_FREE", "4"))
# (debug) GLM_SP_GRAPH_CHECK=n: the first n eager gcomm calls also run RCCL on the same input; mismatches logged (syncs)
_CHECK = [int(os.environ.get("GLM_SP_GRAPH_CHECK", "0") or 0)]
_st = {"gc": None, "pool": None, "stream": None, "b": {}, "n": 0, "replays": 0, "off": None}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def bucket(n0, one):
    """the row bucket of a step of n0 rows (None: no graph path)"""
    if _st["off"] is not None:
        return None
    return next((b for b in _BUCKETS if b >= n0 and b <= one), None)


def _gcomm(H, cols):
    if _st["gc"] is None:
        from vllm.distributed import get_tp_group

        from .gcomm import GComm

        g = get_tp_group()
        B = _BUCKETS[-1]
        _st["gc"] = GComm(g.rank_in_group, g.cpu_group, g.world_size,
                          {"a": ("ag", B * H * 2), "r": ("rs", B * H * 2), "b": ("ag", B * cols * 2)})
    return _st["gc"]


def _state(B, layers, R, W, H, dt, dev, pos_dtype):
    S = _st["b"].get(B)
    if S is None:
        import torch

        a0 = layers[0].self_attn
        q = B // W
        S = dict(B=B, q=q, steps=0, graphs={}, F={}, slotidx={}, slot=[],
                 pos=torch.zeros(B, dtype=pos_dtype, device=dev),
                 res=torch.empty((q, H), dtype=dt, device=dev),
                 ol=torch.empty((q, a0._glm_dp.heads, a0.kv_lora_rank), dtype=dt, device=dev),
                 qin=torch.empty((B, a0.q_lora_rank), dtype=dt, device=dev),
                 qcn=torch.empty((B, a0.q_lora_rank), dtype=dt, device=dev),
                 out=torch.empty((B, H), dtype=dt, device=dev))
        _st["b"][B] = S
    return S


def _slots(S, layers, n0):
    """the step's slot mappings into the bucket's static copies (pad rows -1): per layer the index of its copy, the
    same every step (a layer's KV-cache group is fixed)"""
    import torch

    from .glm_sp import _attn_ctx

    seen = {}
    for li, layer in enumerate(layers):
        ctx = _attn_ctx(layer.self_attn, n0)
        sl = ctx[1] if ctx is not None else None
        if sl is None:
            k = -1
        else:
            k = seen.get(id(sl))
            if k is None:
                k = seen[id(sl)] = len(seen)
                if k == len(S["slot"]):
                    S["slot"].append(torch.empty(S["B"], dtype=sl.dtype, device=sl.device))
                st = S["slot"][k]
                st[n0:].fill_(-1)
                st[:n0].copy_(sl[:n0])
        old = S["slotidx"].setdefault(li, k)
        if old != k:
            raise RuntimeError(f"layer {li}: slot mapping copy {k}, was {old}")


def _front(layer, S, kv_c, k_pe, ik, qc_own, iw_own, R):
    """layer's row-local front over the step's rows (glm_sp._layer_dp's att): the cache writes for every row, the
    q side for this rank's rows"""
    import torch
    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q

    from .glm_sp import _copy, _indexer

    attn = layer.self_attn
    idx = _indexer(attn)
    d = attn._glm_dp
    N, q = S["B"], S["q"]
    ql = attn.q_lora_rank
    dt, dev = kv_c.dtype, kv_c.device
    olo, ohi = R * q, (R + 1) * q
    qin, qcn = S["qin"], S["qcn"]
    _copy(qin[olo:ohi], qc_own)
    if idx is not None:
        kn = idx.k_norm
        ikx = (kn.weight, kn.bias, kn.eps, attn.indexer_rope_emb.cos_sin_cache, idx.k_cache.kv_cache,
               idx.k_cache.uses_shuffled_layout)
    else:
        ikx = (None, None, 1e-6, None, None, False)
    k = S["slotidx"][S["li_front"]]
    pos = S["pos"]
    fused_norm_rope(
        pos, qin, attn.q_a_layernorm.weight, attn.q_a_layernorm.variance_epsilon, kv_c,
        attn.kv_a_layernorm.weight, attn.kv_a_layernorm.variance_epsilon, k_pe, attn.rotary_emb.cos_sin_cache,
        ik, ikx[0], ikx[1], ikx[2], ikx[3], attn.topk_indices_buffer[:N],
        slot_mapping=None if k < 0 else S["slot"][k], indexer_k_cache=ikx[4], indexer_cache_shuffled=ikx[5],
        mla_kv_cache=attn.kv_cache, mla_kv_cache_dtype=attn.kv_cache_dtype, mla_k_scale=attn._k_scale,
        skip_scale=attn._k_scale_float == 1.0, has_indexer=idx is not None,
        index_rope_interleave=attn._index_rope_interleave, q_c_out=qcn)
    qc = qcn[olo:ohi]
    qf = d.q_b(qc)[0].view(q, d.heads, attn.qk_head_dim)
    q_nope, q_pe = qf.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    ql_nope = torch.bmm(q_nope.transpose(0, 1), d.W_UK_T).transpose(0, 1)
    index_q = idx.wq_b(qc)[0].view(-1, idx.n_head, idx.head_dim) if idx is not None else None
    iq8, iw, mq = fused_q(
        pos[olo:ohi], q_pe, attn.rotary_emb.cos_sin_cache, index_q,
        attn.indexer_rope_emb.cos_sin_cache if index_q is not None else None, ql_nope, attn._q_scale, iw_own,
        idx.softmax_scale if idx is not None else 0.0, idx.n_head ** -0.5 if idx is not None else 0.0,
        has_indexer=index_q is not None, index_rope_interleave=attn._index_rope_interleave, quantize_mqa=True)
    if idx is not None:
        iq8, iw = _keep(S, "iq8", iq8), _keep(S, "iw", iw)
    # (no indexer: fused_q's placeholders, never read)
    return dict(qin=qin, kv_c=kv_c, k_pe=k_pe, ik=ik, ikx=ikx, qc=qc, mq=_keep(S, "mq", mq), iq8=iq8, iw=iw)


def _keep(S, name, t):
    """t copied into the bucket's static buffer `name` (allocated by a warm-up step, outside any capture): a segment
    graph's outputs never pin memory of the shared graph pool"""
    if t is None:
        return None
    b = S.get(name)
    if b is None or b.shape != t.shape or b.dtype != t.dtype:
        import torch

        assert not torch.cuda.is_current_stream_capturing(), f"glm sp graph: {name} {tuple(t.shape)} unseen in warm-up"
        b = S[name] = torch.empty_like(t)
    b.copy_(t)
    return b


def _core(layers, li, S, F, n0, R, sd, st):
    """layer li's attention core (eager; glm_sp._layer_dp's DCP head + att2_dcp for one sub-batch) -> S["ol"]"""
    import torch
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    from . import glm_dcp_sp as mod
    from .glm_sp import _DP_MLA, _IDX_PIECES, _attn_ctx, _indexer, _plog_v, _umla_mods

    attn = layers[li].self_attn
    idx = _indexer(attn)
    d = attn._glm_dp
    md, _ = _attn_ctx(attn, n0)
    N, q = S["B"], S["q"]
    pos = S["pos"]
    dev = pos.device
    _, srows = flat_kv_row_view(attn.kv_cache, md.block_size)
    dpl = mod.plan(md, pos, N, srows, dev)
    gh = None
    if mod.SDMA and sd is not None:
        gh = mod.gather_take(attn, dpl, idx, sd, st)
        nx = layers[li + 1].self_attn if li + 1 < len(layers) else None
        nctx = _attn_ctx(nx, n0) if nx is not None else None
        if nctx is not None and hasattr(nx, "_glm_dp") and nx.impl.dcp_world_size > 1:
            _, nrows = flat_kv_row_view(nx.kv_cache, nctx[0].block_size)
            mod.gather_prefetch(nx, mod.plan(nctx[0], pos, N, nrows, dev), _indexer(nx), sd, st)
    multi = len(dpl["groups"]) > 1
    bufs = mod.layer_buffers(attn, dict(dpl, LT=0) if multi else dpl, idx, gather=gh is None and not multi)
    mod.gather_finish(gh, bufs, dpl, sd, st)
    mod.write_scratch(attn, idx, bufs, pos, 0, N, F["qin"], F["kv_c"], F["k_pe"], F["ik"], F["ikx"])
    olo, ohi = R * q, (R + 1) * q
    qc, mq, iq8, iw = F["qc"], F["mq"], F["iq8"], F["iw"]
    ehi = max(olo, min(ohi, n0))
    nd = dpl["nd"]
    a0 = max(olo, nd)
    o_dec = mod.decode_rows(attn, dpl, R, iq8, iw, mq, d.heads, qc=qc, positions=pos) if nd > 0 else None
    op = attn.indexer_op
    buf = attn.topk_indices_buffer
    topk = md.topk_tokens
    o_l = S["ol"]
    if ehi < ohi:
        o_l[ehi - olo:].zero_()
    groups = dpl["groups"]
    a = (olo, ohi, qc, None, iq8, iw)
    o_nat = mod.native_rows(attn, dpl, 0, N, q, R, a, pos, n0) if dpl["nat"] else None
    for gp in groups:
        gb, r0, r1 = bufs, a0, ehi
        if dpl["nat"] or len(groups) > 1:
            r0, r1 = max(a0, gp["rlo"]), min(ehi, gp["rhi"])
        if len(groups) > 1:
            gb = mod.layer_buffers(attn, gp, idx, gather=True, scratch=bufs)
        if idx is not None and r1 > r0:
            mod.prefill_indexer(attn, gp, gb, iq8[r0 - olo:r1 - olo], iw[r0 - olo:r1 - olo], r0, r1,
                                buf[r0:r1, :op.topk_tokens], _IDX_PIECES, _plog_v(6))
        if r1 > r0:
            mod.prefill_mla(attn, gp, gb, mq[r0 - olo:r1 - olo], r0, r1, buf[r0:r1, :topk], _umla_mods()[1],
                            _DP_MLA, out=o_l[r0 - olo:r1 - olo])
        del gb
    if o_nat is not None:
        o_l[o_nat[0]] = o_nat[1].to(o_l.dtype)
    if o_dec is not None:
        o_l[:nd] = o_dec


def _ag(gc, kind, x):
    land = gc.ag(kind, x)
    if _CHECK[0] > 0:
        import torch
        import torch.distributed as dist
        from vllm.distributed import get_tp_group

        _CHECK[0] -= 1
        ref = torch.empty_like(land)
        dist.all_gather_into_tensor(ref, x.contiguous(), group=get_tp_group().device_group)
        bad = (land != ref).flatten(1).any(1).nonzero().flatten().tolist()
        if bad:
            _log().warning("glm sp graph check: ag %s %s: pieces of ranks %s differ", kind, tuple(x.shape), bad)
    return land


def _rs(gc, kind, p):
    land = gc.rs(kind, p)
    if _CHECK[0] > 0:
        import torch
        import torch.distributed as dist
        from vllm.distributed import get_tp_group

        _CHECK[0] -= 1
        g = get_tp_group()
        W, R = g.world_size, g.rank_in_group
        q = p.shape[0] // W
        allp = torch.empty((W,) + tuple(p.shape), dtype=p.dtype, device=p.device)
        dist.all_gather_into_tensor(allp, p.contiguous(), group=g.device_group)
        bad = [e for e in range(W) if e != R and not torch.equal(land[e - (e > R)], allp[e, R * q:(R + 1) * q])]
        if bad:
            _log().warning("glm sp graph check: rs %s %s: pieces from ranks %s differ", kind, tuple(p.shape), bad)
    return land


def _segment(model, layers, li, S, R, W):
    """layer li's tail + layer li + 1's head (see the module docstring); returns layer li + 1's front (None after
    the last layer: the output in S["out"])"""
    import torch

    from .glm_sp import _copy, _indexer, _seam

    gc = _st["gc"]
    layer = layers[li]
    attn = layer.self_attn
    d = attn._glm_dp
    ln = layer.post_attention_layernorm
    N, q = S["B"], S["q"]
    o_l, res = S["ol"], S["res"]
    H = res.shape[1]
    dt, dev = res.dtype, res.device
    out_v = torch.empty((q, d.heads * attn.v_head_dim), dtype=dt, device=dev)
    torch.bmm(o_l.transpose(0, 1), d.W_UV, out=out_v.view(q, d.heads, attn.v_head_dim).transpose(0, 1))
    o = d.o(out_v)[0].contiguous()
    xa = torch.empty((q, H), dtype=dt, device=dev)
    _seam(o, o, res, ln.weight, ln.variance_epsilon, xa, 0, 1)
    la = _ag(gc, "a", xa).view(N, H)
    m = layer.mlp(la).contiguous()
    pl = _rs(gc, "r", m)
    own = m[R * q:(R + 1) * q]
    if li == len(layers) - 1:
        xo = torch.empty((q, H), dtype=dt, device=dev)
        _seam(own, pl, res, model.norm.weight, model.norm.variance_epsilon, xo, R, W)
        S["out"].copy_(_ag(gc, "a", xo).view(N, H))
        return None
    nxt = layers[li + 1]
    nl = nxt.input_layernorm
    xn = torch.empty((q, H), dtype=dt, device=dev)
    _seam(own, pl, res, nl.weight, nl.variance_epsilon, xn, R, W)
    na = nxt.self_attn
    nidx = _indexer(na)
    ql, kl, rl = na.q_lora_rank, na.kv_lora_rank, na.qk_rope_head_dim
    qk = na.fused_qkv_a_proj(xn)[0]
    kwo = nidx.wk_weights_proj(xn)[0] if nidx is not None else None
    cols = kl + rl + (nidx.head_dim if nidx is not None else 0)
    pk = torch.empty((q, cols), dtype=dt, device=dev)
    _copy(pk[:, :kl + rl], qk[:, ql:ql + kl + rl])
    if kwo is not None:
        _copy(pk[:, kl + rl:], kwo[:, :nidx.head_dim])
    lb = _ag(gc, "b", pk).view(N, cols)
    S["li_front"] = li + 1
    return _front(nxt, S, lb[:, :kl], lb[:, kl:kl + rl], lb[:, kl + rl:] if nidx is not None else None,
                  qk[:, :ql], kwo[:, nidx.head_dim:] if kwo is not None else None, R)


def _seg_run(model, layers, li, S, R, W):
    """segment li: eager while the bucket warms up, else its graph (captured at the first use)"""
    import torch

    from . import glm_sp

    if S["steps"] < _WARM or S.get("eager"):
        return _segment(model, layers, li, S, R, W)
    ent = S["graphs"].get(li)
    if ent is None:
        if not S["graphs"]:                          # the bucket's first capture: memory before
            torch.cuda.synchronize()
            S["mem0"] = (torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved())
            if S["mem0"][0] < _MIN_FREE * 2**30:
                S["eager"] = True
                _log().warning("glm sp graph: bucket %d stays eager: %.2f GiB free < GLM_SP_GRAPH_MIN_FREE %.1f",
                               S["B"], S["mem0"][0] / 2**30, _MIN_FREE)
                return _segment(model, layers, li, S, R, W)
        if _st["pool"] is None:
            _st["pool"] = torch.cuda.graph_pool_handle()
            _st["stream"] = torch.cuda.Stream(S["res"].device)
        gr = torch.cuda.CUDAGraph()
        cs = _st["stream"]
        cs.wait_stream(torch.cuda.current_stream())
        mid, glm_sp._mid[0] = glm_sp._mid[0], None
        try:
            with torch.cuda.stream(cs):
                # capture_begin / capture_end, not torch.cuda.graph(): its __enter__ syncs, gc's and empty_cache()s
                # (glm_decmoe's graphs: blocks the copy engines may still read went back to the driver)
                gr.capture_begin(pool=_st["pool"], capture_error_mode="thread_local")
                try:
                    F = _segment(model, layers, li, S, R, W)
                finally:
                    gr.capture_end()
        finally:
            glm_sp._mid[0] = mid
        torch.cuda.current_stream().wait_stream(cs)
        ent = S["graphs"][li] = (gr, F)
        _st["n"] += 1
        if len(S["graphs"]) == len(layers):         # the bucket's last capture: its device memory
            torch.cuda.synchronize()
            f1, r1 = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved()
            f0, r0 = S["mem0"]
            _log().info("glm sp graph: bucket %d captured (%d graphs, %d in all): device free %.2f -> %.2f GiB "
                        "(-%.2f), torch reserved %.2f -> %.2f GiB (+%.2f)", S["B"], len(layers), _st["n"], f0 / 2**30,
                        f1 / 2**30, (f0 - f1) / 2**30, r0 / 2**30, r1 / 2**30, (r1 - r0) / 2**30)
        if _st["n"] & (_st["n"] - 1) == 0:
            _log().info("glm sp graph: %d segment graphs captured (latest: bucket %d, layer %d); device memory "
                        "reserved %.2f GiB", _st["n"], S["B"], li, torch.cuda.memory_reserved() / 2**30)
    gr, F = ent
    if li + 1 < len(layers):
        S["li_front"] = li + 1
    gr.replay()
    _st["replays"] += 1
    return F


def run(model, layers, h, positions, n0, R, W, sd, st):
    """the step (h: the padded embedding [B, H], positions padded): the output [B, H] (a static buffer: the caller
    takes its first n0 rows before the next step)"""
    import torch

    from .glm_sp import _indexer

    B, H = h.shape
    dt, dev = h.dtype, h.device
    # graphs write the caches they saw at capture: any rebinding (vLLM's start-up) drops them all
    key = tuple(layers[i].self_attn.kv_cache.data_ptr() for i in (0, -1))
    if _st.get("key") != key:
        if _st["b"]:
            _log().info("glm sp graph: KV caches moved, %d buckets' graphs dropped", len(_st["b"]))
        _st["b"].clear()
        _st["key"] = key
    S = _state(B, layers, R, W, H, dt, dev, positions.dtype)
    q = S["q"]
    a0 = layers[0].self_attn
    i0 = _indexer(a0)
    _gcomm(H, a0.kv_lora_rank + a0.qk_rope_head_dim + (i0.head_dim if i0 is not None else 128))
    S["pos"].copy_(positions)
    _slots(S, layers, n0)
    S["res"].copy_(h[R * q:(R + 1) * q])
    # layer 0's front, eager: input norm + projections on every row (the embedding is replicated)
    x = layers[0].input_layernorm(h)
    qkv = a0.fused_qkv_a_proj(x)[0]
    kw = i0.wk_weights_proj(x)[0] if i0 is not None else None
    ql, kl = a0.q_lora_rank, a0.kv_lora_rank
    S["li_front"] = 0
    F = _front(layers[0], S, qkv[:, ql:ql + kl], qkv[:, ql + kl:], kw[:, :i0.head_dim] if i0 is not None else None,
               qkv[R * q:(R + 1) * q, :ql], kw[R * q:(R + 1) * q, i0.head_dim:] if i0 is not None else None, R)
    for li in range(len(layers)):
        _core(layers, li, S, F, n0, R, sd, st)
        F = _seg_run(model, layers, li, S, R, W)
    S["steps"] += 1
    return S["out"]
