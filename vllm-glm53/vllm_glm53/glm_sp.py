"""GLM-5.3 prefill on ONE stream with SDMA collectives and sequence-parallel seams.

Every collective is a copy-engine transfer kicked off on the compute stream right after its producer and waited for
right before its consumer; the stream itself only computes. The all-reduces become seams on this rank's 1/W of the
rows of each sub-batch (no compute-unit kernel between two transfers, no comm stream):

    layer i, sub-batch s (rows [lo, hi), q = (hi - lo) / W, rank r owns rows lo + r q .. lo + (r + 1) q):
      attention (whole batch: its metadata is the step's)  ->  o_proj(s)  ->  reduce-scatter starts
      seam A: wait -> sum (rank order, fp32) + residual + post_attention_layernorm on the own rows (one kernel),
              written straight into this rank's piece of an in-place all-gather  ->  all-gather starts
      wait -> MLP / MoE reads the gathered rows from the landing region  ->  reduce-scatter starts
      seam B: wait -> sum + residual + next layer's input_layernorm -> fused_qkv_a_proj (+ indexer wk_weights_proj)
              on the own rows  ->  all-gather of [qkv | kw] (2624 + 160 columns instead of 6144) starts
      next layer: wait -> unpack into whole-step qkv / kw  ->  attention
    the residual stream lives in the own rows only; the last seam applies the final norm and gathers the output.

Layer 0 runs its input norm and projections on all rows (its input is the replicated embedding). Transfers
(sdma_comm.py split phases: reserve / start / wait / done): o_proj and MLP partials are the reduce-scatters' sources
and are held until the peers' acks pass them (ackwait at points where the peers are known to be past them).

GLM_SP_HALF=1 (default): the attention core (the indexer's scoring + top-k, the sparse MLA) per sub-batch too, the
layer reordered so each transfer has independent work beside it (_layer_half); GLM_SP_HALF_CHECK=n: the first n
eligible layers compare the per-sub-batch core with the whole-batch one (logged) instead.
GLM_SP_HALF_CHECK_MIXED=1: those checks only on steps with decode rows. GLM_SP_MIXED=1 (default): steps with decode
rows (first in the step) run the per-sub-batch core too, their indexer rows by vLLM's decode indexer (_decodes_ok);
=0: such steps take the whole-batch core.
GLM_SP_UMLA=fp8 | split | bf16 (default off; split = P as two e4m3 parts): the per-part sparse MLA as the union-gather
kernel (kernels/mla/gumla.py): each 4-row group's keys gathered once.
GLM_SP_MID2=stage2 (default; stage1, or empty = off): in _layer_half, seam A1 runs inside MLP(0) and seam B(0) inside
MLP(1), right before the MoE's stage 2 (stage 1), so the gathers they start have the rest of that MoE as cover.

Steps whose rows don't split over 2 x TP are padded (GLM_SP_PAD=1, default; copies of the last row, slot -1, no
attention, dropped at the end) when every layer takes the DP path, else they run the GLM_PIPE path. GLM_SP_SPLIT=f:
the first sub-batch's share of the rows (default 0.5, rounded to a multiple of W; no padding then).
"""

import os

_C = {}


def _kernels():
    if not _C:
        import triton
        import triton.language as tl

        @triton.jit
        def seam(own, land, res, w, out, s_own, s_res, s_out, piece, H, eps, R: tl.constexpr, W: tl.constexpr,
                 BLOCK: tl.constexpr):
            """One row: x = bf16(fp32 sum in rank order of own row and the W - 1 landed rows); s = x + residual
            (fp32); residual <- bf16(s); out <- bf16(s * rsqrt(mean(s^2) + eps) * w)."""
            row = tl.program_id(0).to(tl.int64)
            offs = tl.arange(0, BLOCK)
            m = offs < H
            acc = tl.zeros([BLOCK], tl.float32)
            for k in tl.static_range(W):
                if k == R:
                    acc += tl.load(own + row * s_own + offs, mask=m, other=0.0).to(tl.float32)
                else:
                    acc += tl.load(land + (k - (k > R)) * piece + row * H + offs, mask=m, other=0.0).to(tl.float32)
            x = acc.to(tl.bfloat16).to(tl.float32)
            s = x + tl.load(res + row * s_res + offs, mask=m, other=0.0).to(tl.float32)
            tl.store(res + row * s_res + offs, s.to(tl.bfloat16), mask=m)
            var = tl.sum(s * s, axis=0) / H
            y = s * tl.rsqrt(var + eps) * tl.load(w + offs, mask=m, other=0.0).to(tl.float32)
            tl.store(out + row * s_out + offs, y.to(tl.bfloat16), mask=m)

        @triton.jit
        def copy_cols(dst, s_dst, src, s_src, ncols, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = offs < ncols
            tl.store(dst + row * s_dst + offs, tl.load(src + row * s_src + offs, mask=m), mask=m)

        _C["seam"], _C["copy"], _C["triton"] = seam, copy_cols, triton
    return _C


def _seam(own, land, res, w, eps, out, R, W):
    """own [q, H] (this rank's rows of the partial), land: the reduce-scatter's region (W - 1 pieces of q x H), res
    [q, H] (updated in place), out [q, H] <- the normed rows."""
    k = _kernels()
    q, H = own.shape
    assert own.stride(1) == 1 and res.stride(1) == 1 and out.stride(1) == 1 and res.shape == own.shape
    k["seam"][(q,)](own, land, res, w, out, own.stride(0), res.stride(0), out.stride(0), q * H, H, eps, R=R, W=W,
                    BLOCK=k["triton"].next_power_of_2(H), num_warps=8)


def _copy(dst, src):
    """dst[i, :n] <- src[i, :n] for 2-D row-strided views (unit column stride)."""
    k = _kernels()
    n, c = src.shape
    assert dst.shape == src.shape and dst.stride(1) == 1 and src.stride(1) == 1
    k["copy"][(n, k["triton"].cdiv(c, 1024))](dst, dst.stride(0), src, src.stride(0), c, BLOCK=1024)


def _indexer(attn):
    return attn.indexer if (attn.indexer is not None and not attn.skip_topk) else None


_SPLIT_ATTN = os.environ.get("GLM_SP_SPLIT_ATTN", "1") == "1"
_MID = os.environ.get("GLM_SP_MID_MOE", "0") == "1"   # measured worse
_pre_moe = [None]            # a callback run right before the next aiter fused_moe call (then cleared)


def _install_moe_hook():
    """rocm_aiter_ops.fused_moe runs a pending _pre_moe callback first: the first sub-batch's seam B runs inside the
    second's MoE, after its router and before the experts, so its gather leaves before the second's reduce-scatter."""
    from vllm._aiter_ops import rocm_aiter_ops

    orig = rocm_aiter_ops.fused_moe
    if getattr(orig, "_glm_sp", False):
        return

    def fused_moe(*a, **k):
        cb = _pre_moe[0]
        if cb is not None:
            _pre_moe[0] = None
            cb()
        return orig(*a, **k)

    fused_moe._glm_sp = True
    rocm_aiter_ops.fused_moe = staticmethod(fused_moe)


_MID2 = os.environ.get("GLM_SP_MID2", "stage2")   # "stage1" / "stage2": the hook's point in aiter's MoE; "" = off
_mid = [None]                # a callback run inside the next aiter 2-stage MoE, right before _MID2 (then cleared)


class _MidHook(list):
    """aiter.fused_moe.kernel_bench_callable (None in serving): fused_moe_2stages appends ("stage1", call) and
    ("stage2", call) right before running each stage; this list stores nothing and runs a pending _mid callback at
    the configured stage instead (the seam that starts the gather the next MoE waits for)."""

    def append(self, item):
        if item[0] == _MID2 and _mid[0] is not None:
            cb, _mid[0] = _mid[0], None
            if not self:
                super().append(True)
                print(f"[glm sp] mid-MoE hook fired before {_MID2}", flush=True)
            cb()


def _install_mid_hook():
    import inspect

    import aiter.fused_moe as fm

    if isinstance(fm.kernel_bench_callable, _MidHook):
        return
    src = inspect.getsource(fm.fused_moe_2stages)
    assert fm.kernel_bench_callable is None and f'kernel_bench_callable.append(("{_MID2}"' in src, \
        "aiter.fused_moe: the stage hook point (kernel_bench_callable) changed"
    fm.kernel_bench_callable = _MidHook()


def _mlp_mid(layer, x, cb):
    """layer.mlp(x) with cb run inside the MoE before stage _MID2 (after the MLP when no 2-stage MoE ran it)."""
    _mid[0] = cb
    try:
        out = layer.mlp(x)
    finally:
        cb, _mid[0] = _mid[0], None
    if cb is not None:
        cb()
    return out


def _attn_ctx(attn, n_rows):
    """(metadata, MLA slot mapping) when the attention can run as row-local fronts per sub-batch + the whole-batch
    core (the sparse decode-kernel path with an fp8 KV cache, every row real); else None (the plain
    _fused_attention on whole-step buffers)."""
    from vllm.forward_context import get_forward_context

    if not _SPLIT_ATTN or attn.use_pcp or not attn._fp8_kv:
        return None
    fc = get_forward_context()
    md = fc.attn_metadata
    if isinstance(md, dict):
        md = md.get(attn.layer_name)
    elif isinstance(md, list):
        md = md[0].get(attn.layer_name)
    sm = fc.slot_mapping
    if md is None or not isinstance(sm, dict) or attn._use_sparse_mha(md) or md.num_actual_tokens != n_rows:
        return None
    return md, sm.get(attn.layer_name)


def _attn_front(attn, ctx, positions, lo, hi, q_c, kv_c, k_pe, index_k, index_w, whole):
    """The row-local part of _fused_attention for rows [lo, hi) (q / kv norms, RoPE, the KV and indexer-K cache
    writes, q_b, the indexer's q, fused_q), its outputs into whole-step buffers (whole: dict, filled on first use)."""
    import torch
    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q

    md, slot = ctx
    idx = _indexer(attn)
    N = whole["N"]
    if "qc" not in whole:
        whole["qc"] = torch.empty((N, q_c.shape[1]), dtype=q_c.dtype, device=q_c.device)
    if idx is not None:
        kn = idx.k_norm
        ik = (kn.weight, kn.bias, kn.eps, attn.indexer_rope_emb.cos_sin_cache, idx.k_cache.kv_cache,
              idx.k_cache.uses_shuffled_layout)
    else:
        ik = (None, None, 1e-6, None, None, False)
    qc = fused_norm_rope(
        positions[lo:hi], q_c, attn.q_a_layernorm.weight, attn.q_a_layernorm.variance_epsilon, kv_c,
        attn.kv_a_layernorm.weight, attn.kv_a_layernorm.variance_epsilon, k_pe, attn.rotary_emb.cos_sin_cache,
        index_k, ik[0], ik[1], ik[2], ik[3], attn.topk_indices_buffer[lo:hi],
        slot_mapping=None if slot is None else slot[lo:hi], indexer_k_cache=ik[4], indexer_cache_shuffled=ik[5],
        mla_kv_cache=attn.kv_cache, mla_kv_cache_dtype=attn.kv_cache_dtype, mla_k_scale=attn._k_scale,
        skip_scale=attn._k_scale_float == 1.0, has_indexer=idx is not None,
        index_rope_interleave=attn._index_rope_interleave, q_c_out=whole["qc"][lo:hi])
    ql_nope, q_pe = attn._compute_ql_nope(qc)
    index_q = idx.wq_b(qc)[0].view(-1, idx.n_head, idx.head_dim) if idx is not None else None
    iq8, iw, mq = fused_q(
        positions[lo:hi], q_pe, attn.rotary_emb.cos_sin_cache, index_q,
        attn.indexer_rope_emb.cos_sin_cache if index_q is not None else None, ql_nope, attn._q_scale, index_w,
        idx.softmax_scale if idx is not None else 0.0, idx.n_head ** -0.5 if idx is not None else 0.0,
        has_indexer=index_q is not None, index_rope_interleave=attn._index_rope_interleave, quantize_mqa=True)
    for key, t in (("mq", mq), ("iq", iq8), ("iw", iw)):
        if t is None or (key != "mq" and idx is None):
            continue
        if key not in whole:
            whole[key] = torch.empty((N,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
        whole[key][lo:hi].copy_(t)


def _attn_core(attn, ctx, whole):
    """The whole-batch part: the indexer's scoring + top-k, the sparse MLA; returns attn_out [N, heads * L]."""
    from vllm.platforms import current_platform

    md, _ = ctx
    if _indexer(attn) is not None:
        attn._run_indexer(whole["qc"], whole["iq"], None, whole["iw"])
    kv_cache = attn.kv_cache
    if attn._fp8_kv_needs_view:
        kv_cache = kv_cache.view(current_platform.fp8_dtype())
    attn_out, _ = attn.impl.forward_mqa(whole["mq"][:md.num_actual_tokens], kv_cache, md, attn)
    return attn_out


_SPLIT = float(os.environ.get("GLM_SP_SPLIT", "0.5"))   # the first sub-batch's share of the rows


_HALF = os.environ.get("GLM_SP_HALF", "1") == "1"            # the attention core per sub-batch
_PLOG = os.environ.get("GLM_SP_PLOG", "1") == "1"            # the indexer logits by kernels/indexer/plog.py (v2)


_PTOPK = os.environ.get("GLM_SP_PTOPK", "1") == "1"         # the streaming top-2048 (plog v5)
_PTOPK_MINK = int(os.environ.get("GLM_SP_PTOPK_MINK", "32768"))   # below: v2 logits + vLLM's top-k (faster there)
_IDX_SPLIT = os.environ.get("GLM_SP_IDX_SPLIT", "0") == "1"   # each rank scores its own rows, top-k all-gathered
_IDX_PIECES = int(os.environ.get("GLM_SP_IDX_PIECES", "4"))     # P2 v6 key pieces per 32-row block
_plogs = {}


def _plog_v(v):
    """kernels/indexer/plog.py with PLOG_V=v (the version is fixed at import: one module copy per version)"""
    if v not in _plogs:
        import importlib.util
        import sys

        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "indexer")
        spec = importlib.util.spec_from_file_location(f"{__package__}.kernels.indexer._plog_v{v}",
                                                      os.path.join(d, "plog.py"))
        mod = importlib.util.module_from_spec(spec)
        old = os.environ.get("PLOG_V")
        os.environ["PLOG_V"] = str(v)
        try:
            spec.loader.exec_module(mod)
        finally:
            if old is None:
                os.environ.pop("PLOG_V", None)
            else:
                os.environ["PLOG_V"] = old
        _plogs[v] = mod
    return _plogs[v]


def _logits_fn():
    """aiter's rocm_fp8_mqa_logits, or (GLM_SP_PLOG=1) our P1 kernel (same results to 6e-8; it reads K / scales up to
    one 256-key tile past the call's keys: the workspace slices here always have that room, checked per call)."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if not _PLOG:
        return ops.rocm_fp8_mqa_logits
    return _plog_v(2).fp8_mqa_logits
_SCHED_CACHE = os.environ.get("GLM_SP_SCHED_CACHE", "1") == "1"   # reuse the per-part MLA schedules across steps
_SCHED_CHECK = [int(os.environ.get("GLM_SP_SCHED_CHECK", "0") or 0)]
_MLA_SPLIT = float(os.environ.get("GLM_SP_MLA_SPLIT", "0.4"))      # shared layers: MLA(1)'s first part (0 = off)
_HALF_CHECK = [int(os.environ.get("GLM_SP_HALF_CHECK", "0") or 0)]   # layers to check against the whole-batch core
_CHECK_MIXED = os.environ.get("GLM_SP_HALF_CHECK_MIXED", "0") == "1"   # ... only on steps with decode rows
_mla_steps = {}             # id(MLA metadata) -> per-step state (its per-sub-batch index buffers and MLA schedules)
_MIXED = os.environ.get("GLM_SP_MIXED", "1") == "1"
_DCP_SP = os.environ.get("GLM_DCP_SP", "0") == "1"   # the DP path under DCP (glm_dcp_sp.py)
#                                                     steps with decode rows too (their indexer: vLLM's decode path)
_step_ok = [False]          # this step's decode rows (if any) fit the per-sub-batch core (run(): _decodes_ok)
_no_half = [False]          # set by a caller: this run's attention cores whole-batch (diagnostics: GLM_SP_MTP_DP=0)
paths = set()               # this step's layer paths (dp / half / whole / fused: glm_pipe's GLM_STATS)
_FAST = os.environ.get("GLM_FAST", "1") == "1"       # host-overhead cuts (glm_fast.py)
_PAD = os.environ.get("GLM_SP_PAD", "1") == "1"       # pad steps whose rows don't split over 2 x TP (DP path only)
_ONE = int(os.environ.get("GLM_SP_ONE", "8192") or 0)    # steps up to this many rows in one sub-batch (DP path only)
# GLM_SP_KSEAM=<rows>: one-sub-batch steps up to this many rows move their seams by CU push kernels (SdmaComm push
# mode: one launch a call) instead of the copy engines; nothing overlaps a seam there, so the engines' CU-free
# transfer buys nothing and their host cost per call is ~4x. The context gathers stay on the engines (a layer ahead).
_KSEAM = int(os.environ.get("GLM_SP_KSEAM", "0") or 0)
_nreal = [0]                # this step's real rows (the rest: padding)


def _step_decodes():
    """The most decode rows of any attention metadata of this step."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    return max((getattr(m, "num_decode_tokens", 0) or 0) for m in md.values()) if isinstance(md, dict) and md else 0


def _decodes_ok(cap):
    """Whether this step's decode rows allow the per-sub-batch core: none, or (GLM_SP_MIXED) at most cap of them
    (rank 0's rows of sub-batch 0: the indexer's decode branch takes them in one call) and no padded decode rows
    (short prefills counted as decodes). The sparse MLA treats every row alike (per-token kv indptr)."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    if not isinstance(md, dict):
        return False
    for m in {id(m): m for m in md.values()}.values():
        nd = getattr(m, "num_decode_tokens", None)
        if nd is None:
            return False
        if nd and (not _MIXED or nd > cap or getattr(getattr(m, "decode", None), "requires_padding", False)):
            return False
    return True


def _half_ok(attn, ctx):
    """Whether this layer's attention core can run per sub-batch: decode rows only as _decodes_ok allows (decided
    once per step, so every layer takes the same path), the persistent aiter sparse MLA, no DCP / sinks."""
    from vllm.forward_context import get_forward_context

    if not _HALF or ctx is None or not _step_ok[0] or _no_half[0]:
        return False
    md, _ = ctx
    impl = attn.impl
    dcp_ok = impl.dcp_world_size > 1 and _DCP_SP and _DP          # glm_dcp_sp: the DP path only
    if ((impl.dcp_world_size != 1 and not dcp_ok) or impl.sinks is not None or impl.use_aiter_sparse_mla
            or impl.kv_cache_dtype == "fp8_ds_mla"):
        return False
    idx = _indexer(attn)
    if idx is not None:
        op = attn.indexer_op
        imd = get_forward_context().attn_metadata
        imd = imd.get(op.k_cache.prefix) if isinstance(imd, dict) else None
        if (imd is None or imd.prefill is None or getattr(op, "candidate_blocks", None) is not None
                or (getattr(op, "dcp_world_size", 1) != 1 and not dcp_ok) or getattr(op, "use_pcp", False)
                or getattr(op, "compress_ratio", 1) != 1):
            return False
    return True


def _indexer_decode(op, whole, out):
    """The top-k of a mixed step's decode rows (rows [0, D), D = out.shape[0]) by vLLM's indexer, its decode branch
    only (the prefill part hidden in a metadata copy; the K cache already written), into out [D, topk].
    A stand-in until the plugin has its own decode indexer."""
    import copy

    import torch
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    fmd = get_forward_context().attn_metadata
    key = op.k_cache.prefix
    orig = fmd[key]
    m = copy.copy(orig)
    m.num_prefills, m.num_prefill_tokens, m.prefill = 0, 0, None
    tb = op.topk_indices_buffer
    buf = torch.empty((out.shape[0], tb.shape[1]), dtype=tb.dtype, device=tb.device)
    fmd[key] = m
    try:
        ops.rocm_aiter_sparse_attn_indexer(
            buf, key, op.k_cache.kv_cache, whole["iq"], None, whole["iw"], op.quant_block_size, op.scale_fmt,
            op.topk_tokens, op.head_dim, op.max_model_len, op.max_total_seq_len, buf, skip_k_cache_insert=True,
            compress_ratio=op.compress_ratio, cache_layout=op.cache_layout)
    finally:
        fmd[key] = orig
    _copy(out, buf[:, :op.topk_tokens])


def _indexer_half(attn, whole, lo, hi, dst=None):
    """The indexer's prefill path (rocm_aiter_sparse_attn_indexer) for query rows [lo, hi): its chunks clipped to
    the rows; the first chunk of a sub-batch other than the first re-gathers the K workspace (the keys of rows >= lo
    were written by this sub-batch's front, after the previous sub-batch's gather). dst: the top-k rows' destination
    ([hi - lo, topk] int32; default the shared buffer's rows); set for a rank's own rows (GLM_SP_IDX_SPLIT): P2 then
    splits the key range (few rows: plog v6). A mixed step's decode rows come first and lie in one call's rows
    (_decodes_ok): vLLM's decode indexer takes them (_indexer_decode)."""
    import torch
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops
    from vllm.v1.worker.workspace import current_workspace_manager

    op = attn.indexer_op
    imd = get_forward_context().attn_metadata[op.k_cache.prefix]
    buf = op.topk_indices_buffer
    topk = op.topk_tokens
    out = buf[lo:hi, :topk] if dst is None else dst
    nd = imd.num_decode_tokens
    if lo < nd:
        assert lo == 0 and nd <= hi, (lo, hi, nd)
        _indexer_decode(op, whole, out[:nd])
        out, lo = out[nd:], nd
        if lo == hi:
            return
    out.fill_(-1)
    k_fp8_full, k_scale_full = current_workspace_manager().get_simultaneous(
        ((op.max_total_seq_len, op.head_dim), ops.FP8_DTYPE), ((op.max_total_seq_len, 4), torch.uint8))
    layout = op.cache_layout
    if layout is None and ops._indexer_k_is_c4a_block_flat(op.compress_ratio):
        layout = "NORMAL"
    q8, w = whole["iq"], whole["iw"]
    chs = [ch for ch in imd.prefill.chunks if max(ch.token_start, lo) < min(ch.token_end, hi)]
    if (_PTOPK and chs and imd.num_prefills == 1 and max(ch.total_seq_lens for ch in chs) >= _PTOPK_MINK
            and max(ch.total_seq_lens for ch in chs) + 256 <= op.max_total_seq_len):
        # one request: every chunk shares the K workspace; one P2 launch over the sub-batch's rows (top-2048 straight
        # into the buffer rows, no logits)
        ch = chs[0]
        n = max(c.total_seq_lens for c in chs)
        big = max(chs, key=lambda c: c.total_seq_lens)
        ops.cp_gather_indexer_k_quant_cache_triton(op.k_cache.kv_cache, k_fp8_full[:n], k_scale_full[:n],
                                                    big.block_table, big.cu_seq_lens, token_to_seq=big.token_to_seq,
                                                    cache_layout=layout)
        ks = torch.cat([c.cu_seqlen_ks[max(c.token_start, lo) - c.token_start:min(c.token_end, hi) - c.token_start]
                        for c in chs])
        ke = torch.cat([c.cu_seqlen_ke[max(c.token_start, lo) - c.token_start:min(c.token_end, hi) - c.token_start]
                        for c in chs])
        r0 = max(chs[0].token_start, lo)
        assert r0 == lo and r0 + ks.shape[0] == hi, (lo, hi, r0, ks.shape)
        if dst is None:
            _plog_v(5).topk(q8[lo:hi], k_fp8_full[:n], k_scale_full[:n].view(torch.float32), w[lo:hi], ks, ke, out)
        else:
            _plog_v(6).topk_split(q8[lo:hi], k_fp8_full[:n], k_scale_full[:n].view(torch.float32), w[lo:hi], ks,
                                  ke, out, _IDX_PIECES)
        return
    first = True
    for ch in imd.prefill.chunks:
        r0, r1 = max(ch.token_start, lo), min(ch.token_end, hi)
        if r0 >= r1:
            continue
        n = ch.total_seq_lens
        k_fp8, k_scale = k_fp8_full[:n], k_scale_full[:n]
        if not ch.skip_kv_gather or (first and lo > 0):
            ops.cp_gather_indexer_k_quant_cache_triton(op.k_cache.kv_cache, k_fp8, k_scale, ch.block_table,
                                                        ch.cu_seq_lens, token_to_seq=ch.token_to_seq,
                                                        cache_layout=layout)
        first = False
        ks = ch.cu_seqlen_ks[r0 - ch.token_start:r1 - ch.token_start]
        ke = ch.cu_seqlen_ke[r0 - ch.token_start:r1 - ch.token_start]
        if _PLOG and n + 256 <= op.max_total_seq_len:
            logits = _logits_fn()(q8[r0:r1], k_fp8, k_scale.view(torch.float32), w[r0:r1], ks, ke)
        else:
            logits = ops.rocm_fp8_mqa_logits(q8[r0:r1], (k_fp8, k_scale.view(torch.float32)), w[r0:r1], ks, ke)
        ti = out[r0 - lo:r1 - lo]
        if rocm_aiter_ops.is_indexer_top_k_supported(is_prefill=True, compress_ratio=op.compress_ratio,
                                                     num_rows=logits.shape[0], max_valid_seq_len=ch.max_seqlen_k,
                                                     topk_tokens=topk):
            ops._launch_aiter_top_k_per_row_prefill(logits, ks, ke, ti, topk)
        else:
            torch.ops._C.top_k_per_row_prefill(logits, ks, ke, ti, logits.shape[0], logits.stride(0),
                                               logits.stride(1), topk)
        del logits


_mla_sched = {}             # (rows, heads, split): a persistent MLA schedule reused across steps (every row 2048 keys)
_UMLA = os.environ.get("GLM_SP_UMLA", "")     # the union-gather sparse MLA (kernels/mla/gumla.py): fp8 / split /
#                                               bf16 P.V, "" off
_um = []
_halves = []                 # this step's sub-batch bounds (run())
_ustore = {}                 # (lo, hi) -> (validity key, union): this step's unions (cleared per step)
_UDEBUG = [int(os.environ.get("GLM_SP_UMLA_DEBUG", "0") or 0)]   # log the first n union decisions
_ulog = []


def _umla_mods():
    """(kernels/mla/umla.py, kernels/mla/gumla.py), imported once."""
    if not _um:
        import importlib
        import sys

        _um.extend([importlib.import_module(f"{__package__}.kernels.mla.umla"),
                    importlib.import_module(f"{__package__}.kernels.mla.gumla")])
    return _um


def _mla_rows(attn, ctx, whole, lo, hi):
    """The sparse MLA for rows [lo, hi): its own zero-based kv indptr / index buffer and persistent schedule (built
    once per metadata object and step; reused across steps when every row holds topk keys: one request whose chunk
    starts at offset >= topk - 1, the schedule then depends on the row count only), the top-k rows converted to
    global KV slots when stock would remap them (every indexer layer; the first layer of each index epoch otherwise)."""
    import copy

    import torch
    from aiter import dtypes, get_mla_metadata_info_v1, get_mla_metadata_v1
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as be

    md, _ = ctx
    impl = attn.impl
    n = hi - lo
    st = _mla_steps.get(id(md))
    if st is None or st["md"] is not md:
        st = _mla_steps[id(md)] = {"md": md, "h": {}}
    kv, stride_rows = be.flat_kv_row_view(attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view
                                          else attn.kv_cache, md.block_size)
    h = st["h"].get((lo, hi))
    if h is None:
        dev = md.paged_kv_indptr.device
        heads = be.AiterMLAHelper.get_actual_mla_num_heads(impl.num_heads)
        indptr = (md.paged_kv_indptr[lo:hi + 1] - md.paged_kv_indptr[lo]).contiguous()
        eff = min(int(getattr(md, "max_seq_len", md.topk_tokens) or md.topk_tokens), md.topk_tokens)
        import triton
        split = min(triton.next_power_of_2(max(1, eff // 128)), current_platform.num_compute_units())
        qo = md.qo_indptr[:n + 1]
        last = md.paged_kv_last_page_len[:n]
        msl = getattr(md, "max_seq_len", None)
        full = (_SCHED_CACHE and getattr(md, "num_reqs", 0) == 1 and msl is not None
                and int(msl) - md.num_actual_tokens >= md.topk_tokens - 1)
        key = (n, heads, split)
        wk = _mla_sched.get(key) if full else None
        if wk is not None and _SCHED_CHECK[0] > 0:      # debug: the cached schedule equals a fresh build
            _SCHED_CHECK[0] -= 1
            info = get_mla_metadata_info_v1(n, 1, heads, dtypes.fp8, dtypes.fp8, is_sparse=True, fast_mode=True)
            w2 = [torch.empty(sz, dtype=dt, device=dev) for sz, dt in info]
            get_mla_metadata_v1(qo, indptr, last, heads, 1, True, w2[0], w2[2], w2[1], w2[3], w2[4], w2[5],
                                page_size=1, kv_granularity=16, max_seqlen_qo=1, uni_seqlen_qo=1, fast_mode=True,
                                max_split_per_batch=split, dtype_q=dtypes.fp8, dtype_kv=dtypes.fp8)
            print(f"[glm sp] sched check rows {n}: equal {[bool(torch.equal(x, y)) for x, y in zip(wk, w2)]}",
                  flush=True)
        if wk is None:
            info = get_mla_metadata_info_v1(n, 1, heads, dtypes.fp8, dtypes.fp8, is_sparse=True, fast_mode=True)
            wk = [torch.empty(sz, dtype=dt, device=dev) for sz, dt in info]
            get_mla_metadata_v1(qo, indptr, last, heads, 1, True, wk[0], wk[2], wk[1], wk[3], wk[4], wk[5],
                                page_size=1, kv_granularity=16, max_seqlen_qo=1, uni_seqlen_qo=1, fast_mode=True,
                                max_split_per_batch=split, dtype_q=dtypes.fp8, dtype_kv=dtypes.fp8)
            if full:
                _mla_sched[key] = wk
        h = copy.copy(md)
        h.qo_indptr, h.paged_kv_indptr, h.paged_kv_last_page_len = qo, indptr, last
        h.paged_kv_indices = torch.empty(n * md.topk_tokens, dtype=torch.int32, device=dev)
        h.work_meta_data, h.work_indptr, h.work_info_set = wk[0], wk[1], wk[2]
        h.reduce_indptr, h.reduce_final_map, h.reduce_partial_map = wk[3], wk[4], wk[5]
        h.num_actual_tokens = n
        st["h"][(lo, hi)] = h
    key = (id(impl.topk_indices_buffer), impl.index_epoch)
    um = _umla_mods() if (_UMLA and n % 4 == 0 and impl.num_heads * 4 == 64 and md.topk_tokens == 2048) else None
    ukey = (key, id(md.block_table), stride_rows, kv.shape[0])
    if um is not None and not impl.owns_indexer and (lo, hi) not in _halves:
        # a part of a sub-batch (the shared layers' MLA split): a slice of the sub-batch's union of this epoch
        for L, H in _halves:
            if L <= lo and hi <= H and (lo - L) % 4 == 0 and _ustore.get((L, H), (None,))[0] == ukey:
                if not _ulog:
                    _ulog.append(1)
                    print("[glm sp] union MLA: split parts use the sub-batch's union", flush=True)
                u = dict(_ustore[(L, H)][1])
                g0, g1 = (lo - L) // 4, (hi - L) // 4
                u["ids"], u["mask"], u["cnt"] = u["ids"][g0:g1], u["mask"][g0:g1], u["cnt"][g0:g1]
                kvc = kv.view(current_platform.fp8_dtype())
                return um[1].umla_fp8(whole["mq"][lo:hi], kvc, u, impl.scale, attn._q_scale, attn._k_scale,
                                      pv=_UMLA)
    conv = impl.owns_indexer or st.get(("conv", lo, hi)) != key
    if conv:
        ti = be.fit_kpool_indices_to_aiter(impl.topk_indices_buffer[lo:hi], md.topk_tokens)
        be.triton_convert_req_index_to_global_index(md.req_id_per_token[lo:hi], md.block_table, ti, h.paged_kv_indptr,
                                                    h.paged_kv_indices, BLOCK_SIZE=md.block_size,
                                                    BLOCK_STRIDE_ROWS=stride_rows, NUM_TOPK_TOKENS=md.topk_tokens)
        st[("conv", lo, hi)] = key
    q = whole["mq"][lo:hi]
    kvc = kv.view(current_platform.fp8_dtype())
    if um is not None and impl.num_heads == q.shape[1]:
        # the union of each 4-row group's keys: rebuilt with every conversion, else shared by the layers of
        # the index epoch
        ent = _ustore.get((lo, hi))
        if _UDEBUG[0] > 0:
            _UDEBUG[0] -= 1
            print(f"[glm sp] umla debug {attn.layer_name} rows {lo}-{hi}: owner {impl.owns_indexer} md {id(md) % 99991} "
                  f"bt {id(md.block_table) % 99991} epoch {impl.index_epoch} buf {id(impl.topk_indices_buffer) % 99991} "
                  f"conv {conv} stored {None if ent is None else ent[0][0]} rebuild "
                  f"{conv or ent is None or ent[0] != ukey}", flush=True)
        if conv or ent is None or ent[0] != ukey:
            ent = _ustore[(lo, hi)] = (ukey, um[0].build_union_triton(h.paged_kv_indptr, h.paged_kv_indices, 4,
                                                                      max_id=kv.shape[0]))
        return um[1].umla_fp8(q, kvc, ent[1], impl.scale, attn._q_scale, attn._k_scale, pv=_UMLA)
    qp = be.AiterMLAHelper.get_mla_padded_q(impl.num_heads, q)
    out, _ = impl._forward_mla(attn, qp, kvc.unsqueeze(1), h)
    return out


def _mla_half(attn, ctx, whole, bounds, s):
    return _mla_rows(attn, ctx, whole, *bounds[s])


def _core_half(attn, ctx, whole, bounds, s):
    """attn_out rows of sub-batch s (the indexer's top-k for its rows, then its sparse MLA)."""
    if _indexer(attn) is not None:
        _indexer_half(attn, whole, *bounds[s])
    return _mla_half(attn, ctx, whole, bounds, s)


def eligible(n_rows, world):
    # GLM_SP_SPLIT != 0.5 (uneven halves, untested) also admits N % W == 0; GLM_SP_PAD: any
    # N >= 2W may run padded (run() returns None when it can't)
    if _SPLIT == 0.5:
        return n_rows % (2 * world) == 0 or (_PAD and _DP and n_rows >= 2 * world)
    return n_rows % world == 0 and n_rows >= 2 * world


def _check_half(attn, ctx, whole, bounds, ref, li, log):
    """GLM_SP_HALF_CHECK: the per-sub-batch core against the whole-batch one on the same step (the core is
    idempotent: the fronts wrote the caches): top-k sets and attn_out; returns the per-sub-batch result."""
    import torch

    buf = attn.indexer_op.topk_indices_buffer if _indexer(attn) is not None else None
    tref = buf[:ref.shape[0]].clone() if buf is not None else None
    outs = [_core_half(attn, ctx, whole, bounds, s) for s in range(len(bounds))]
    out = torch.cat(outs, 0)
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    msg = f"half check L{li}: attn_out rel {rel:.2e}"
    if buf is not None:
        a, b = buf[:ref.shape[0]].sort(1).values, tref.sort(1).values
        dif = (a != b).any(1)
        msg += f", top-k rows differing as sets {int(dif.sum())} / {ref.shape[0]}"
        nd = _step_decodes()
        if nd:
            msg += f" (decode rows {int(dif[:nd].sum())} / {nd})"
    print(f"[glm sp] {msg}", flush=True)
    log(msg)
    return out


def _layer_half(layer, li, layers, model, ctx, positions, bounds, qs, pend_b, last_b, carry, qkv, kw, output, dims,
                cq, ck, sd, st, res, rs_start, release_upto, R, W, H, dt, dev):
    """One layer with the attention core per sub-batch: front(0), seam B(1), core(0) + o_proj(0)
    -> RS A0, front(1), indexer(1), seam A0 -> AG A0, MLA(1) + o_proj(1) -> RS A1, MLP(0) -> RS B0, seam A1 -> AG A1,
    MLP(1) -> RS B1, seam B(0) -> AG B0; seam B(1) is carried into the next layer. Returns the loop state."""
    import torch

    attn = layer.self_attn
    idx = _indexer(attn)
    whole = {"N": positions.shape[0]}
    rs_a, ag_a = [None, None], [None, None]

    def front(s):
        lo, hi = bounds[s]
        if pend_b is not None:
            g = pend_b[s]
            sd.wait(g, st)
            reg = g.region.view(dt).view(hi - lo, cq + ck)
            rq, rk = reg[:, :cq], (reg[:, cq:] if idx is not None else None)
        else:
            rq, rk = qkv[lo:hi], (kw[lo:hi] if idx is not None else None)
        q_c, kv_c, k_pe = rq.split(dims, dim=-1)
        _attn_front(attn, ctx, positions, lo, hi, q_c, kv_c, k_pe, rk[:, :idx.head_dim] if idx is not None else None,
                    rk[:, idx.head_dim:] if idx is not None else None, whole)
        if pend_b is not None:
            sd.done(pend_b[s], st)

    def tail(s, o):
        lo, hi = bounds[s]
        attn._compute_uv_out(o, output[lo:hi], hi - lo)
        p = attn.o_proj(output[lo:hi])[0].contiguous()
        rs_a[s] = (rs_start(p, qs[s]), p)

    ln = layer.post_attention_layernorm

    def seam_a(s):
        hh, p = rs_a[s]
        q = qs[s]
        sd.wait(hh, st)
        g = sd.reserve(q * H * 2, "ag")
        sd.protect(g, st)
        _seam(p[R * q:(R + 1) * q], hh.region.view(dt), res[s], ln.weight, ln.variance_epsilon,
              g.mine.view(dt).view(q, H), R, W)
        sd.done(hh, st)
        sd.start(g, None, st)
        ag_a[s] = g

    def mla1_split():
        """MLA(1) in two row parts with seam A0 between them, so AG A0 runs under the second part instead of starting
        after the whole MLA(1) (the links would sit idle during it)"""
        lo, hi = bounds[1]
        mid = min(hi - 16, max(lo + 16, lo + int(round((hi - lo) * _MLA_SPLIT / 16)) * 16))
        o1a = _mla_rows(attn, ctx, whole, lo, mid)
        seam_a(0)
        attn._compute_uv_out(o1a, output[lo:mid], mid - lo)
        del o1a
        o1b = _mla_rows(attn, ctx, whole, mid, hi)
        attn._compute_uv_out(o1b, output[mid:hi], hi - mid)
        del o1b
        p = attn.o_proj(output[lo:hi])[0].contiguous()
        rs_a[1] = (rs_start(p, qs[1]), p)

    def idx_own(s):
        """the indexer on this rank's rows of sub-batch s, straight into its piece of the top-k all-gather"""
        lo, hi = bounds[s]
        q = qs[s]
        topk = attn.indexer_op.topk_tokens
        g = sd.reserve(q * topk * 4, "ag")
        sd.protect(g, st)
        _indexer_half(attn, whole, lo + R * q, lo + (R + 1) * q, dst=g.mine.view(torch.int32).view(q, topk))
        sd.start(g, None, st)
        return g

    def idx_land(s, g):
        """the gathered top-k rows of sub-batch s -> the shared buffer (the MLA and the epoch's shared layers read)"""
        lo, hi = bounds[s]
        op = attn.indexer_op
        sd.wait(g, st)
        _copy(op.topk_indices_buffer[lo:hi, :op.topk_tokens], g.region.view(torch.int32).view(hi - lo, op.topk_tokens))
        sd.done(g, st)

    front(0)
    if carry is not None:                    # the previous layer's seam B of sub-batch 1
        pend_b[1] = carry()
    if idx is not None and _IDX_SPLIT:
        # each rank scores its own rows (the indexer is replicated under TP); the top-k rows all-gathered
        t0 = idx_own(0)
        front(1)
        if pend_b is not None:
            release_upto(last_b)
        t1 = idx_own(1)
        idx_land(0, t0)
        tail(0, _mla_half(attn, ctx, whole, bounds, 0))
        idx_land(1, t1)
        mla1_split()
    else:
        tail(0, _core_half(attn, ctx, whole, bounds, 0))
        front(1)
        if pend_b is not None:
            release_upto(last_b)                 # the peers are past the previous layer's seam B: its sources are free
        if idx is not None:
            _indexer_half(attn, whole, *bounds[1])
            seam_a(0)
            tail(1, _mla_half(attn, ctx, whole, bounds, 1))
        elif _MLA_SPLIT > 0:
            mla1_split()
        else:                                    # no indexer: MLA(1) is the only cover for RS A0
            o1 = _mla_half(attn, ctx, whole, bounds, 1)
            seam_a(0)
            tail(1, o1)
            del o1
    del whole
    nxt = layers[li + 1] if li + 1 < len(layers) else None
    rs_b = []

    def seam_b(s):
        hh, m = rs_b[s]
        q = qs[s]
        sd.wait(hh, st)
        own = m[R * q:(R + 1) * q]
        if nxt is None:
            g = sd.reserve(q * H * 2, "ag")
            sd.protect(g, st)
            _seam(own, hh.region.view(dt), res[s], model.norm.weight, model.norm.variance_epsilon,
                  g.mine.view(dt).view(q, H), R, W)
            sd.done(hh, st)
            sd.start(g, None, st)
            return g
        nl = nxt.input_layernorm
        xn = torch.empty((q, H), dtype=dt, device=dev)
        _seam(own, hh.region.view(dt), res[s], nl.weight, nl.variance_epsilon, xn, R, W)
        sd.done(hh, st)
        na = nxt.self_attn
        nidx = _indexer(na)
        qk = na.fused_qkv_a_proj(xn)[0]
        kwo = nidx.wk_weights_proj(xn)[0] if nidx is not None else None
        cq_, ck_ = qk.shape[1], (kwo.shape[1] if kwo is not None else 0)
        g = sd.reserve(q * (cq_ + ck_) * 2, "ag")
        sd.protect(g, st)
        mine = g.mine.view(dt).view(q, cq_ + ck_)
        _copy(mine[:, :cq_], qk)
        if kwo is not None:
            _copy(mine[:, cq_:], kwo)
        sd.start(g, None, st)
        return g

    # each peer pair has one copy engine: a transfer queues behind the ones started before it on the same engine,
    # so the gather the stream waits for next starts before the reduce-scatter needed only later
    m = []
    if _MID2:
        # seam A1 inside MLP(0) and seam B(0) inside MLP(1), before the MoE's stage 2: the gathers they start (AG A1,
        # AG B0) run under the rest of that MoE instead of right before their consumer
        pend_b = [None, None]
        for s, (lo, hi) in enumerate(bounds):
            g = ag_a[s]
            sd.wait(g, st)
            cb = (lambda: seam_a(1)) if s == 0 else (lambda: pend_b.__setitem__(0, seam_b(0)))
            m.append(_mlp_mid(layer, g.region.view(dt).view(hi - lo, H), cb).contiguous())
            sd.done(g, st)
            rs_b.append((rs_start(m[s], qs[s]), m[s]))
    else:
        for s, (lo, hi) in enumerate(bounds):
            g = ag_a[s]
            sd.wait(g, st)
            m.append(layer.mlp(g.region.view(dt).view(hi - lo, H)).contiguous())
            sd.done(g, st)
            if s == 0:
                seam_a(1)                    # its reduce-scatter was covered by MLP(0); AG A1 starts before RS B0
            rs_b.append((rs_start(m[s], qs[s]), m[s]) if s == 0 else None)
        pend_b = [seam_b(0), None]           # AG B0 starts before RS B1
        rs_b[1] = (rs_start(m[1], qs[1]), m[1])
    del m
    release_upto(rs_a[1][0].c)               # the peers are past this layer's seam A: the o_proj partials are free
    return pend_b, rs_b[-1][0].c, (lambda: seam_b(1)), None, None


_DP = os.environ.get("GLM_SP_DP", "0") == "1"            # data-parallel attention for prefill (glm_dp.py)
_DP_LATE = os.environ.get("GLM_SP_DP_LATE", "0") == "1"   # the carried seam B(1) after sub-batch 0's core
_DP_MLA = os.environ.get("GLM_SP_DP_MLA", "split")       # its sparse MLA: the union kernel per row, fp8 / split / bf16
_DP_CHECK = [os.environ.get("GLM_SP_DP_CHECK", "0") == "1"]
_dp_checked = set()         # attention modules checked (GLM_SP_DP_CHECK: once each, the MTP layer's too)
_ones = {}
_DP_TRACE = [int(os.environ.get("GLM_SP_DP_TRACE", "0") or 0)]     # debug: sync + print per stage, first n layers


def _tr(li, R, what):
    if _DP_TRACE[0] > 0:
        import torch

        torch.cuda.synchronize()
        print(f"[glm dp trace] rank {R} L{li}: {what}", flush=True)


def _mla_dp(attn, ctx, mq, lo, hi):
    """The sparse MLA for rows [lo, hi) with all heads (mq [n, heads, 576] fp8): the rows' top-k converted to global
    KV slots (every indexer layer; the first layer of an index epoch otherwise), then the union-gather kernel with
    groups of one row (R = 1: the row's own keys, no union build; all heads share each key gather)."""
    import torch
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as be

    md, _ = ctx
    impl = attn.impl
    n = hi - lo
    topk = md.topk_tokens
    st = _mla_steps.get(id(md))
    if st is None or st["md"] is not md:
        st = _mla_steps[id(md)] = {"md": md, "h": {}}
    kv, stride_rows = be.flat_kv_row_view(attn.kv_cache.view(current_platform.fp8_dtype()) if attn._fp8_kv_needs_view
                                          else attn.kv_cache, md.block_size)
    h = st["h"].get(("dp", lo, hi))
    if h is None:
        dev = md.paged_kv_indptr.device
        indptr = md.paged_kv_indptr[lo:hi + 1] - md.paged_kv_indptr[lo]
        # the conversion writes row i at indptr[i]: a dense indptr (topk slots per row) keeps row i at i * topk for
        # the kernel's [n, topk] view, the true counts go to the kernel
        h = st["h"][("dp", lo, hi)] = {
            "indptr": torch.arange(n + 1, dtype=md.paged_kv_indptr.dtype, device=dev) * topk,
            "idx": torch.empty(n * topk, dtype=torch.int32, device=dev),
            "cnt": (indptr[1:] - indptr[:-1]).int().contiguous()}
    key = (id(impl.topk_indices_buffer), impl.index_epoch)
    if impl.owns_indexer or st.get(("dpconv", lo, hi)) != key:
        ti = be.fit_kpool_indices_to_aiter(impl.topk_indices_buffer[lo:hi], topk)
        be.triton_convert_req_index_to_global_index(md.req_id_per_token[lo:hi], md.block_table, ti, h["indptr"],
                                                    h["idx"], BLOCK_SIZE=md.block_size,
                                                    BLOCK_STRIDE_ROWS=stride_rows, NUM_TOPK_TOKENS=topk)
        st[("dpconv", lo, hi)] = key
    ones = _ones.get(mq.device)
    if ones is None or ones.shape[0] < n or ones.shape[1] != topk:
        # one buffer a device, grown (doubling) to the most rows seen, sliced (one tensor per distinct row count would
        # grow without bound over a serving run); superseded buffers stay alive (a captured graph may hold one): < 2x
        # the final size in all, at most 16384 x 2048 B
        if ones is not None:
            _ones.setdefault("old", []).append(ones)
        ones = _ones[mq.device] = torch.ones((max(n, 2 * ones.shape[0] if ones is not None else 0), topk),
                                             dtype=torch.uint8, device=mq.device)
    u = dict(ids=h["idx"].view(n, topk), mask=ones[:n], cnt=h["cnt"], R=1, bn=64, N=n)
    return _umla_mods()[1].umla_fp8(mq, kv.view(current_platform.fp8_dtype()), u, impl.scale, attn._q_scale,
                                    attn._k_scale, pv=_DP_MLA)


def _dp_check(attn, qc_own, out_v, o, R, log):
    """GLM_SP_DP_CHECK: the replicated projections vs the TP ones on the same rows (once): q_b's slice of this rank's
    heads, and o_proj = the all-reduce of the TP partials (this rank's heads' slice of out_v)."""
    import torch
    from vllm.distributed import get_tp_group

    d = attn._glm_dp
    hl = attn.num_local_heads
    qf = d.q_b(qc_own)[0].view(qc_own.shape[0], d.heads, -1)[:, R * hl:(R + 1) * hl]
    qt = attn.q_b_proj(qc_own)[0].view(qc_own.shape[0], hl, -1)
    v3 = out_v.view(out_v.shape[0], d.heads, -1)
    vh = v3[:, R * hl:(R + 1) * hl].reshape(out_v.shape[0], -1).contiguous()
    ot = attn.o_proj(vh)[0]                      # this rank's TP partial: its heads only
    vm = torch.zeros_like(v3)
    vm[:, R * hl:(R + 1) * hl] = v3[:, R * hl:(R + 1) * hl]
    of = d.o(vm.reshape(out_v.shape[0], -1))[0]  # the full o_proj with the other heads zeroed: the same partial
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
    uk = torch.equal(d.W_UK_T[R * hl:(R + 1) * hl], attn.W_UK_T)
    uv = torch.equal(d.W_UV[R * hl:(R + 1) * hl], attn.W_UV)
    msg = (f"dp check {getattr(attn, 'layer_name', '?')}: q_b slice rel {rel(qf, qt):.2e}, o_proj (own heads only) vs "
           f"the TP shard rel {rel(of, ot):.2e}, W_UK_T / W_UV slices equal {uk} / {uv}, heads {d.heads} = "
           f"{hl} x {d.heads // max(hl, 1)}, W_UK_T {tuple(d.W_UK_T.shape)} {d.W_UK_T.dtype}")
    print(f"[glm sp] {msg}", flush=True)
    log(msg)


def _layer_dp(layer, li, layers, model, ctx, positions, bounds, qs, pend, last_b, carry, qkv, kw, sd, st, res,
              rs_start, release_upto, R, W, H, dt, dev, log):
    """One layer with data-parallel attention: per sub-batch every rank writes all rows' caches (one fused_norm_rope
    over the gathered [kv_c | k_pe | index_k]), then the whole attention block for its own rows (q_b over all heads,
    the indexer, the sparse MLA, W_UV, the full o_proj) and a local seam A (add + norm, no reduce-scatter) into the
    MoE input's all-gather; the MLP / MoE as _layer_half. pend[s] = (gather, q_c rows, index weights rows) of the
    previous seam B (None on layer 0: qkv / kw cover every row). Returns the loop state."""
    import torch
    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q

    attn = layer.self_attn
    idx = _indexer(attn)
    d = attn._glm_dp
    md, slot = ctx
    N = positions.shape[0]
    dcp = None
    if _DCP_SP and attn.impl.dcp_world_size > 1:
        from . import glm_dcp_sp
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        _, srows = flat_kv_row_view(attn.kv_cache, md.block_size)
        dpl = glm_dcp_sp.plan(md, positions, N, srows, dev)
        gh = None
        if glm_dcp_sp.SDMA and sd is not None:         # context gathers on SDMA, one layer ahead
            gh = glm_dcp_sp.gather_take(attn, dpl, idx, sd, st)
            nx = layers[li + 1].self_attn if li + 1 < len(layers) else None
            nctx = _attn_ctx(nx, _nreal[0]) if nx is not None else None
            if nctx is not None and hasattr(nx, "_glm_dp") and nx.impl.dcp_world_size > 1:
                _, nrows = flat_kv_row_view(nx.kv_cache, nctx[0].block_size)
                # the next layer's own plan (its KV-cache group's metadata: block table)
                glm_dcp_sp.gather_prefetch(nx, glm_dcp_sp.plan(nctx[0], positions, N, nrows, dev), _indexer(nx),
                                           sd, st)
        multi = len(dpl["groups"]) > 1           # over the context budget: here only the scratch, att2_dcp per group
        dcp = [glm_dcp_sp, dpl, glm_dcp_sp.layer_buffers(attn, dict(dpl, LT=0) if multi else dpl, idx,
                                                          gather=gh is None and not multi), None]
        # finished here, at the start of its layer (it was started a layer ahead): later, the stack's ackwaits on
        # this layer's seam calls would pass an unfinished call (SdmaComm acks in call order)
        glm_dcp_sp.gather_finish(gh, dcp[2], dpl, sd, st)
    dims = [attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim]
    ql, kl, rl = dims
    whole = {"N": N}
    ag_a = [None, None]
    ln = layer.post_attention_layernorm

    def att(s):
        lo, hi = bounds[s]
        q = qs[s]
        n = hi - lo
        olo, ohi = lo + R * q, lo + (R + 1) * q
        if pend is None:
            kv_c, k_pe = qkv[lo:hi, ql:ql + kl], qkv[lo:hi, ql + kl:]
            ik = kw[lo:hi, :idx.head_dim] if idx is not None else None
            qc_own, iw_own = qkv[olo:ohi, :ql], (kw[olo:ohi, idx.head_dim:] if idx is not None else None)
            g = None
        else:
            g, qc_own, iw_own = pend[s]
            sd.wait(g, st)
            reg = g.region.view(dt).view(n, -1)
            kv_c, k_pe = reg[:, :kl], reg[:, kl:kl + rl]
            ik = reg[:, kl + rl:] if idx is not None else None
        qin = torch.empty((n, ql), dtype=dt, device=dev)
        _copy(qin[R * q:(R + 1) * q], qc_own)
        qcn = torch.empty((n, ql), dtype=dt, device=dev)
        if idx is not None:
            kn = idx.k_norm
            ikx = (kn.weight, kn.bias, kn.eps, attn.indexer_rope_emb.cos_sin_cache, idx.k_cache.kv_cache,
                   idx.k_cache.uses_shuffled_layout)
        else:
            ikx = (None, None, 1e-6, None, None, False)
        fused_norm_rope(
            positions[lo:hi], qin, attn.q_a_layernorm.weight, attn.q_a_layernorm.variance_epsilon, kv_c,
            attn.kv_a_layernorm.weight, attn.kv_a_layernorm.variance_epsilon, k_pe, attn.rotary_emb.cos_sin_cache,
            ik, ikx[0], ikx[1], ikx[2], ikx[3], attn.topk_indices_buffer[lo:hi],
            slot_mapping=None if slot is None else slot[lo:hi], indexer_k_cache=ikx[4], indexer_cache_shuffled=ikx[5],
            mla_kv_cache=attn.kv_cache, mla_kv_cache_dtype=attn.kv_cache_dtype, mla_k_scale=attn._k_scale,
            skip_scale=attn._k_scale_float == 1.0, has_indexer=idx is not None,
            index_rope_interleave=attn._index_rope_interleave, q_c_out=qcn)
        if dcp is not None:                      # every row into the scratch caches (its kv rows are still landed)
            dcp[0].write_scratch(attn, idx, dcp[2], positions, lo, hi, qin, kv_c, k_pe, ik, ikx)
        if g is not None:
            sd.done(g, st)
        qc = qcn[R * q:(R + 1) * q]
        qf = d.q_b(qc)[0].view(q, d.heads, attn.qk_head_dim)
        q_nope, q_pe = qf.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
        ql_nope = torch.bmm(q_nope.transpose(0, 1), d.W_UK_T).transpose(0, 1)
        index_q = idx.wq_b(qc)[0].view(-1, idx.n_head, idx.head_dim) if idx is not None else None
        iq8, iw, mq = fused_q(
            positions[olo:ohi], q_pe, attn.rotary_emb.cos_sin_cache, index_q,
            attn.indexer_rope_emb.cos_sin_cache if index_q is not None else None, ql_nope, attn._q_scale, iw_own,
            idx.softmax_scale if idx is not None else 0.0, idx.n_head ** -0.5 if idx is not None else 0.0,
            has_indexer=index_q is not None, index_rope_interleave=attn._index_rope_interleave, quantize_mqa=True)
        return olo, ohi, qc, mq, iq8, iw

    def att2_dcp(s, a):
        """DCP (glm_dcp_sp): prefill rows over the layer's gathered context + scratch; a mixed step's decode rows
        (rank 0's first rows of sub-batch 0) by every rank together"""
        olo, ohi, qc, mq, iq8, iw = a
        q = qs[s]
        ehi = max(olo, min(ohi, _nreal[0]))
        mod, dpl, bufs, gh = dcp
        if s == 0 and gh is not None:
            mod.gather_finish(gh, bufs, dpl, sd, st)
            dcp[3] = None
        nd = dpl["nd"]
        a0 = max(olo, nd) if s == 0 else olo
        o_dec = mod.decode_rows(attn, dpl, R, iq8, iw, mq, d.heads, qc=qc, positions=positions) \
            if (s == 0 and nd > 0) else None
        op = attn.indexer_op
        buf = attn.topk_indices_buffer
        topk = md.topk_tokens
        o_l = torch.empty((q, d.heads, attn.kv_lora_rank), dtype=dt, device=dev)
        if ehi < ohi:
            o_l[ehi - olo:].zero_()                # pad rows: zero attention output
        groups = dpl["groups"]
        lo_s, hi_s = bounds[s]
        o_nat = mod.native_rows(attn, dpl, lo_s, hi_s, q, R, a, positions, _nreal[0]) if dpl["nat"] else None
        for gp in groups:
            gb, r0, r1 = bufs, a0, ehi
            if dpl["nat"] or len(groups) > 1:      # only the group's rows (native rows: native_rows)
                r0, r1 = max(a0, gp["rlo"]), min(ehi, gp["rhi"])
            if len(groups) > 1:                    # the group's context gathered now (every rank: the groups that
                if gp["rhi"] <= lo_s or gp["rlo"] >= hi_s:      # touch the sub-batch's rows, in order)
                    continue
                gb = mod.layer_buffers(attn, gp, idx, gather=True, scratch=bufs)
            if idx is not None and r1 > r0:
                mod.prefill_indexer(attn, gp, gb, iq8[r0 - olo:r1 - olo], iw[r0 - olo:r1 - olo], r0, r1,
                                    buf[r0:r1, :op.topk_tokens], _IDX_PIECES, _plog_v(6))
            if r1 > r0:
                mod.prefill_mla(attn, gp, gb, mq[r0 - olo:r1 - olo], r0, r1, buf[r0:r1, :topk], _umla_mods()[1],
                                _DP_MLA, out=o_l[r0 - olo:r1 - olo])
            del gb
        if o_nat is not None:
            o_l[o_nat[0]] = o_nat[1].to(dt)
        if o_dec is not None:
            o_l[:nd] = o_dec
        return o_l

    def att2(s, a):
        olo, ohi, qc, mq, iq8, iw = a
        q = qs[s]
        ehi = max(olo, min(ohi, _nreal[0]))      # the real rows (padding: none past _nreal, run())
        if dcp is not None:
            o_l = att2_dcp(s, a)
        elif idx is not None and ehi > olo:
            for key, t in (("iq", iq8), ("iw", iw)):
                if key not in whole:
                    whole[key] = torch.empty((N,) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)
                whole[key][olo:ohi].copy_(t)
            op = attn.indexer_op
            _indexer_half(attn, whole, olo, ehi, dst=op.topk_indices_buffer[olo:ehi, :op.topk_tokens])
            _tr(li, R, f"  indexer {s}")
        if dcp is not None:
            pass
        elif ehi == ohi:
            o_l = _mla_dp(attn, ctx, mq, olo, ohi)                             # [q, heads, L]
        else:                                    # pad rows: zero attention output
            o_l = torch.zeros((q, d.heads, attn.kv_lora_rank), dtype=dt, device=dev)
            if ehi > olo:
                o_l[:ehi - olo] = _mla_dp(attn, ctx, mq[:ehi - olo], olo, ehi)
        _tr(li, R, f"  mla {s}")
        out_v = torch.empty((q, d.heads * attn.v_head_dim), dtype=dt, device=dev)
        torch.bmm(o_l.transpose(0, 1), d.W_UV, out=out_v.view(q, d.heads, attn.v_head_dim).transpose(0, 1))
        o = d.o(out_v)[0].contiguous()
        _tr(li, R, f"  uv + o_proj {s}")
        if _DP_CHECK[0] and R is not None and id(attn) not in _dp_checked:
            _dp_checked.add(id(attn))
            _dp_check(attn, qc, out_v, o, R, log)
        g = sd.reserve(q * H * 2, "ag")                                       # seam A, local: add + norm
        sd.protect(g, st)
        _seam(o, o, res[s], ln.weight, ln.variance_epsilon, g.mine.view(dt).view(q, H), 0, 1)
        sd.start(g, None, st)
        ag_a[s] = g

    _tr(li, R, "start")
    a0 = att(0)
    _tr(li, R, "att front 0")
    if carry is not None and not _DP_LATE:   # the previous layer's seam B of sub-batch 1
        pend[1] = carry()
        _tr(li, R, "carry seam B1")
    one = len(bounds) == 1                   # GLM_SP_ONE: one sub-batch (small steps)
    if one and pend is not None:
        release_upto(last_b)                 # the peers are past the previous layer's seam B: its sources are free
    att2(0, a0)
    _tr(li, R, "att core 0 + seam A0")
    if carry is not None and _DP_LATE:       # after sub-batch 0's core: its reduce-scatter had that as cover
        pend[1] = carry()
        _tr(li, R, "carry seam B1 (late)")
    if not one:
        a1 = att(1)
        _tr(li, R, "att front 1")
        if pend is not None:
            release_upto(last_b)
        att2(1, a1)
        _tr(li, R, "att core 1 + seam A1")
        del a1
    del whole, a0
    nxt = layers[li + 1] if li + 1 < len(layers) else None
    rs_b = []

    def seam_b(s):
        hh, m = rs_b[s]
        q = qs[s]
        sd.wait(hh, st)
        own = m[R * q:(R + 1) * q]
        if nxt is None:
            g = sd.reserve(q * H * 2, "ag")
            sd.protect(g, st)
            _seam(own, hh.region.view(dt), res[s], model.norm.weight, model.norm.variance_epsilon,
                  g.mine.view(dt).view(q, H), R, W)
            sd.done(hh, st)
            sd.start(g, None, st)
            return g
        nl = nxt.input_layernorm
        xn = torch.empty((q, H), dtype=dt, device=dev)
        _seam(own, hh.region.view(dt), res[s], nl.weight, nl.variance_epsilon, xn, R, W)
        sd.done(hh, st)
        na = nxt.self_attn
        nidx = _indexer(na)
        qk = na.fused_qkv_a_proj(xn)[0]
        kwo = nidx.wk_weights_proj(xn)[0] if nidx is not None else None
        cols = kl + rl + (nidx.head_dim if nidx is not None else 0)
        g = sd.reserve(q * cols * 2, "ag")
        sd.protect(g, st)
        mine = g.mine.view(dt).view(q, cols)
        _copy(mine[:, :kl + rl], qk[:, ql:ql + kl + rl])
        if kwo is not None:
            _copy(mine[:, kl + rl:], kwo[:, :nidx.head_dim])
        sd.start(g, None, st)
        return g, qk[:, :ql], (kwo[:, nidx.head_dim:] if kwo is not None else None)

    m = []
    pend_n = [None, None]
    for s, (lo, hi) in enumerate(bounds):
        g = ag_a[s]
        sd.wait(g, st)
        cb = (lambda: None) if s == 0 else (lambda: pend_n.__setitem__(0, seam_b(0)))
        m.append((_mlp_mid(layer, g.region.view(dt).view(hi - lo, H), cb) if _MID2 else
                  layer.mlp(g.region.view(dt).view(hi - lo, H))).contiguous())
        sd.done(g, st)
        rs_b.append((rs_start(m[s], qs[s]), m[s]))
        _tr(li, R, f"mlp {s}")
    if pend_n[0] is None:
        pend_n[0] = seam_b(0)
    _tr(li, R, "end")
    if li >= 2:
        _DP_TRACE[0] -= 1
    del m
    return pend_n, rs_b[-1][0].c, (None if len(bounds) == 1 else (lambda: seam_b(1))), None, None


_st_inflight = {}
# GLM_SP_INFLIGHT=0: no in-flight check (its D2H sync; for A/Bs only: in-flight prefix hits come back, the DCP
# redirect stays)
_INFLIGHT = os.environ.get("GLM_SP_INFLIGHT", "1") == "1"
_inflight = [None, False]    # (this step's forward context, any in-flight hit): glm_dcp_sp.plan skips its redirect if none


def _inflight_need(model, positions, n0):
    """In-flight prefix hits (glm_dcp_sp's header): vLLM caches a block's hash when the block is scheduled, so a
    request can hit blocks another request writes in the same step. Per request the last step row its context needs
    from another request's rows (-1: none): block level, every request a reader (a short tail can count as a decode),
    every row a writer. On the device (a lookup over the pool's block ids per KV-cache group), then ONE D2H (a sync at
    the step's start, before any of its work is queued: the previous step's tail only). None: no host lengths."""
    import torch
    from vllm.forward_context import get_forward_context

    fc = get_forward_context()
    mds = {}
    for layer in model.layers[model.start_layer:model.end_layer]:
        ctx = _attn_ctx(layer.self_attn, n0)
        if ctx is not None and id(ctx[0]) not in mds:
            mds[id(ctx[0])] = (ctx[0], layer.self_attn)
    need = None
    for md, attn in mds.values():
        sc, qc = getattr(md, "_glm_seq_cpu", None), getattr(md, "_glm_qsl_cpu", None)
        if sc is None or qc is None:
            return None
        nr = md.num_reqs
        seq, qsl = sc[:nr].tolist(), qc[:nr + 1].tolist()
        cs = [L - (qsl[i + 1] - qsl[i]) for i, L in enumerate(seq)]
        if nr < 2 or max(cs) <= 0:
            return [-1] * nr
        nd = _need_dev(md, cs, positions, n0, md.block_size * getattr(attn.impl, "dcp_world_size", 1),
                       attn.kv_cache.shape[0])
        need = nd if need is None else torch.maximum(need, nd)
    if need is None:
        return None
    h = torch.empty(need.shape, dtype=need.dtype, pin_memory=True)
    h.copy_(need, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    ev.synchronize()
    return h.tolist()


def _need_dev(md, cs, positions, n0, Bv, nbp):
    """_inflight_need for one KV-cache group, on the device: blocks the step's rows write (owner request, last row)
    looked up for every request's context blocks [0, ceil(cs / Bv))"""
    import torch

    dev = positions.device
    nr = len(cs)
    if max(cs, default=0) <= 0:
        return torch.full((nr,), -1, dtype=torch.long, device=dev)
    rid = md.req_id_per_token[:n0].long()
    wb = md.block_table[rid, positions[:n0].long() // Bv].long()
    owner = torch.full((nbp,), -1, dtype=torch.long, device=dev).scatter_reduce_(0, wb, rid, "amax")
    last = torch.full((nbp,), -1, dtype=torch.long, device=dev).scatter_reduce_(
        0, wb, torch.arange(n0, device=dev), "amax")
    nblk = [(c + Bv - 1) // Bv if c > 0 else 0 for c in cs]
    bt = md.block_table[:nr, :max(nblk)].long().clamp(min=0)
    from .glm_dcp_sp import h2d

    m = torch.arange(bt.shape[1], device=dev)[None] < h2d(nblk, torch.long, dev)[:, None]
    o = owner[bt]
    hit = m & (o >= 0) & (o != torch.arange(nr, device=dev)[:, None])
    return torch.where(hit, last[bt], -1).amax(1)


def _attn_qsl(model, n0):
    for layer in model.layers[model.start_layer:model.end_layer]:
        ctx = _attn_ctx(layer.self_attn, n0)
        if ctx is not None:
            return ctx[0]._glm_qsl_cpu.tolist()


def _inflight_split(need, qsl, N, W, bounds):
    """sub-batch 0's attention core runs before sub-batch 1's cache writes: no request with rows in sub-batch 0 may
    need a row of sub-batch 1 (need: _inflight_need). Returns (bounds, moved): the split closest to the given one
    without such a request, else one sub-batch (the caller checks that it can run)."""
    def bad(a):
        return any(qsl[r] < a <= need[r] for r in range(len(need)))

    a0 = bounds[0][1]
    if not bad(a0):
        return bounds, False
    cands = set()
    for r in range(len(need)):
        if need[r] >= 0:
            cands |= {qsl[r] // W * W, (need[r] + W) // W * W}
    ok = sorted((abs(c - a0), c) for c in cands if W <= c <= N - W and not bad(c))
    if ok:
        a = ok[0][1]
        return [(0, a), (a, N)], True
    return [(0, N)], True


def _pad_ok(model, n0, n, chk_step, need_pad=True):
    """Whether a step of n0 rows can run on the DP path in every layer, padded to n rows: (GLM_SP_PAD when padding)
    every layer DP-eligible (it alone keeps pad rows out of the attention: no metadata for them; GLM_SP_ONE needs it
    too), no check this step, the top-k buffers hold n rows."""
    if not ((_PAD or not need_pad) and _DP and _HALF and not (_HALF_CHECK[0] > 0 and chk_step)):
        return False
    for layer in model.layers[model.start_layer:model.end_layer]:
        attn = layer.self_attn
        if (not hasattr(attn, "_glm_dp") or attn.topk_indices_buffer.shape[0] < n
                or not _half_ok(attn, _attn_ctx(attn, n0))):
            return False
    return True


def run(model, input_ids, positions, inputs_embeds, sd, log, dp_only=False):
    """One step; None when it can't run here (padding needed but not possible, or dp_only and some layer would leave
    the DP path: the caller takes another path).
    Rows that don't split over 2 x TP are padded (GLM_SP_PAD) with copies of the last row: their slots -1 (no cache
    writes), no attention (zero output), dropped from the result."""
    import torch
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    W, R = tp.world_size, tp.rank_in_group
    st = torch.cuda.current_stream()
    l0 = model.layers[model.start_layer]
    dcp = getattr(getattr(l0.self_attn, "impl", None), "dcp_world_size", 1) > 1
    if dcp:
        dp_only = True          # DCP: the DP path in every layer or not at all (vLLM's forward: glm_dcp._mixed)
    n0 = (inputs_embeds if inputs_embeds is not None else input_ids).shape[0]
    from . import glm_spg
    # GLM_SP_GRAPH: a one-sub-batch DCP step of the target model, padded to a row bucket, with graph segments (DCP
    # only: its attention core is glm_dcp_sp's; without DCP a small step takes the plain DP path)
    gb = (glm_spg.bucket(n0, _ONE) if (glm_spg.MAX and dcp and dp_only and model.end_layer - model.start_layer > 1)
          else None)
    pad = (gb - n0) if gb else ((-n0) % (2 * W) if _SPLIT == 0.5 else 0)
    N = n0 + pad
    a = min(max(W, int(round(N * _SPLIT / W)) * W), N - W)
    bounds = [(0, a), (a, N)]
    if 0 < N <= _ONE:
        bounds = [(0, N)]
    moved = False
    from vllm.forward_context import get_forward_context

    # the in-flight needs on the host (a sync) only pick the split of a two-sub-batch step; one sub-batch: the
    # plan's redirect on the device covers the hits (_inflight[1] True: "couldn't tell")
    need = _inflight_need(model, positions, n0) if _INFLIGHT and len(bounds) == 2 else None
    _inflight[:] = [get_forward_context(), need is None or max(need, default=-1) >= 0]
    if len(bounds) == 2 and need is not None and _inflight[1]:
        qsl = _attn_qsl(model, n0)
        bounds, moved = _inflight_split(need, qsl, N, W, bounds)
    qs = [(hi - lo) // W for lo, hi in bounds]
    _step_ok[0] = _decodes_ok(qs[0])
    chk_step = not _CHECK_MIXED or _step_decodes() > 0
    if pad and not _pad_ok(model, n0, N, chk_step):
        return None
    if dp_only and not pad and not _pad_ok(model, n0, N, chk_step, need_pad=False):
        return None
    if len(bounds) == 1 and not _pad_ok(model, n0, N, chk_step, need_pad=False):
        if moved and not _st_inflight.get("warned"):
            _st_inflight["warned"] = True
            log("glm sp: in-flight prefix hit across the sub-batches and one sub-batch not possible here: split kept "
                "(in-flight prefix hits)")
        bounds = [(0, a), (a, N)]                 # one sub-batch only on the DP path
        qs = [(hi - lo) // W for lo, hi in bounds]
        _step_ok[0] = _decodes_ok(qs[0])

    _nreal[0] = n0
    _halves[:] = bounds
    if _FAST:
        from . import glm_fast

        glm_fast.install(model)
    paths.clear()
    if len(bounds) == 1:
        paths.add("one")
    if moved:
        paths.add("inflight")
    h = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
    if pad:
        h = torch.cat([h, h[-1:].expand(pad, -1)])
        positions = torch.cat([positions, positions[-1:].expand(pad)])
        paths.add("pad")
    H = h.shape[1]
    dt, dev = h.dtype, h.device
    assert dt == torch.bfloat16
    slots = {}                   # id(slot mapping) -> padded with -1 (pad rows write no cache)
    peers = sd.peers
    layers = list(model.layers[model.start_layer:model.end_layer])
    held = []                    # (call, source tensor): until the peers' acks pass the call

    def release_upto(c):
        sd.ackwait(c, st)
        held[:] = [(u, t) for u, t in held if u > c]

    def rs_start(p, q):
        hh = sd.reserve(q * H * 2, "rs")
        sd.start(hh, {e: p[e * q:(e + 1) * q].data_ptr() for e in peers}, st)
        held.append((hh.c, p))
        return hh

    _mla_steps.clear()
    _ustore.clear()
    sd.kseam = len(bounds) == 1 and N <= _KSEAM and hasattr(sd, "k_push")
    if gb and len(bounds) == 1:
        paths.add("graph")
        return glm_spg.run(model, layers, h, positions, n0, R, W, sd, st)[:n0].clone()
    if _MID:
        _install_moe_hook()
    if _MID2 and _HALF:
        _install_mid_hook()
    # the own rows of the residual stream, per sub-batch
    res = [h[lo + R * q:lo + (R + 1) * q].clone() for (lo, hi), q in zip(bounds, qs)]
    # layer 0: input norm + projections on every row (the embedding is replicated)
    a0 = layers[0].self_attn
    i0 = _indexer(a0)
    x = layers[0].input_layernorm(h)
    qkv = a0.fused_qkv_a_proj(x)[0]
    kw = i0.wk_weights_proj(x)[0] if i0 is not None else None
    del x
    pend_b, last_b, carry = None, 0, None
    for li, layer in enumerate(layers):
        attn = layer.self_attn
        idx = _indexer(attn)
        ctx = _attn_ctx(attn, n0)
        if pad and ctx is not None and ctx[1] is not None:
            sl = ctx[1]
            if id(sl) not in slots:
                slots[id(sl)] = torch.cat([sl[:n0], sl.new_full((pad,), -1)])
            ctx = (ctx[0], slots[id(sl)])
        cq = attn.q_lora_rank + attn.kv_lora_rank + attn.qk_rope_head_dim
        ck = (idx.head_dim + idx.n_head) if idx is not None else 0
        dims = [attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim]
        output = torch.empty((N, attn.num_local_heads * attn.v_head_dim), dtype=dt, device=dev)
        chk = _HALF_CHECK[0] > 0 and chk_step
        if _DP and not chk and _half_ok(attn, ctx) and hasattr(attn, "_glm_dp") and \
                (pend_b is None or isinstance(pend_b[0], tuple)):
            pend_b, last_b, carry, qkv, kw = _layer_dp(
                layer, li, layers, model, ctx, positions, bounds, qs, pend_b, last_b, carry, qkv, kw, sd, st, res,
                rs_start, release_upto, R, W, H, dt, dev, log)
            paths.add("dp")
            continue
        if not chk and _half_ok(attn, ctx):
            paths.add("half")
            pend_b, last_b, carry, qkv, kw = _layer_half(
                layer, li, layers, model, ctx, positions, bounds, qs, pend_b, last_b, carry, qkv, kw, output,
                dims, cq, ck, sd, st, res, rs_start, release_upto, R, W, H, dt, dev)
            continue
        if ctx is not None:
            # row-local fronts per sub-batch as their rows arrive (the first runs while the second's gather is in
            # flight), straight from the landing regions; then the whole-batch core
            whole = {"N": N}
            for s, (lo, hi) in enumerate(bounds):
                if pend_b is not None:
                    if s == 1 and carry is not None:     # the second sub-batch's seam B, after the first's front
                        pend_b[1], carry = carry(), None
                    g = pend_b[s]
                    sd.wait(g, st)
                    reg = g.region.view(dt).view(hi - lo, cq + ck)
                    rq, rk = reg[:, :cq], (reg[:, cq:] if idx is not None else None)
                else:
                    rq, rk = qkv[lo:hi], (kw[lo:hi] if idx is not None else None)
                q_c, kv_c, k_pe = rq.split(dims, dim=-1)
                _attn_front(attn, ctx, positions, lo, hi, q_c, kv_c, k_pe,
                            rk[:, :idx.head_dim] if idx is not None else None,
                            rk[:, idx.head_dim:] if idx is not None else None, whole)
                if pend_b is not None:
                    sd.done(pend_b[s], st)
            if pend_b is not None:
                release_upto(last_b)         # the peers are past the previous layer's seam B: its sources are free
            qkv = kw = None
            paths.add("whole")
            attn_out = _attn_core(attn, ctx, whole)
            if chk and _half_ok(attn, ctx):
                _HALF_CHECK[0] -= 1
                attn_out = _check_half(attn, ctx, whole, bounds, attn_out, li, log)
            del whole
        else:
            if pend_b is not None:
                if carry is not None:
                    pend_b[1], carry = carry(), None
                # the gathered [qkv | kw] rows of both sub-batches -> whole-step buffers
                qkv = torch.empty((N, cq), dtype=dt, device=dev)
                kw = torch.empty((N, ck), dtype=dt, device=dev) if idx is not None else None
                for s, (lo, hi) in enumerate(bounds):
                    g = pend_b[s]
                    sd.wait(g, st)
                    reg = g.region.view(dt).view(hi - lo, cq + ck)
                    _copy(qkv[lo:hi], reg[:, :cq])
                    if idx is not None:
                        _copy(kw[lo:hi], reg[:, cq:])
                    sd.done(g, st)
                release_upto(last_b)
            q_c, kv_c, k_pe = qkv.split(dims, dim=-1)
            index_k = kw[:, :idx.head_dim] if idx is not None else None
            index_w = kw[:, idx.head_dim:] if idx is not None else None
            paths.add("fused")
            attn._fused_attention(positions, q_c, kv_c, k_pe, index_k, index_w, output)
            del qkv, kw, q_c, kv_c, k_pe, index_k, index_w
            attn_out = None
        # (W_UV per sub-batch when split) + o_proj per sub-batch, each reduce-scatter started right away
        rs_a = []
        for s, (lo, hi) in enumerate(bounds):
            if attn_out is not None:
                attn._compute_uv_out(attn_out[lo:hi], output[lo:hi], hi - lo)
            p = attn.o_proj(output[lo:hi])[0].contiguous()
            rs_a.append((rs_start(p, qs[s]), p))
        del output, attn_out
        # seam A: sum + residual + post-attention norm on the own rows, into the all-gather's own piece
        ln = layer.post_attention_layernorm
        ag_a = []
        for s in range(2):
            hh, p = rs_a[s]
            q = qs[s]
            sd.wait(hh, st)
            g = sd.reserve(q * H * 2, "ag")
            sd.protect(g, st)
            _seam(p[R * q:(R + 1) * q], hh.region.view(dt), res[s], ln.weight, ln.variance_epsilon,
                  g.mine.view(dt).view(q, H), R, W)
            sd.done(hh, st)
            sd.start(g, None, st)
            ag_a.append(g)
        # seam B of sub-batch s: sum + residual + the next layer's input norm and projections on the own rows (or
        # the final norm), then the gather of [qkv | kw] (or of the output) starts
        nxt = layers[li + 1] if li + 1 < len(layers) else None
        rs_b = []

        def seam_b(s, rs_b=rs_b, nxt=nxt):
            hh, m = rs_b[s]
            q = qs[s]
            sd.wait(hh, st)
            own = m[R * q:(R + 1) * q]
            if nxt is None:
                g = sd.reserve(q * H * 2, "ag")
                sd.protect(g, st)
                _seam(own, hh.region.view(dt), res[s], model.norm.weight, model.norm.variance_epsilon,
                      g.mine.view(dt).view(q, H), R, W)
                sd.done(hh, st)
                sd.start(g, None, st)
                return g
            ln = nxt.input_layernorm
            xn = torch.empty((q, H), dtype=dt, device=dev)
            _seam(own, hh.region.view(dt), res[s], ln.weight, ln.variance_epsilon, xn, R, W)
            sd.done(hh, st)
            na = nxt.self_attn
            nidx = _indexer(na)
            qk = na.fused_qkv_a_proj(xn)[0]
            kwo = nidx.wk_weights_proj(xn)[0] if nidx is not None else None
            cq_, ck_ = qk.shape[1], (kwo.shape[1] if kwo is not None else 0)
            g = sd.reserve(q * (cq_ + ck_) * 2, "ag")
            sd.protect(g, st)
            mine = g.mine.view(dt).view(q, cq_ + ck_)
            _copy(mine[:, :cq_], qk)
            if kwo is not None:
                _copy(mine[:, cq_:], kwo)
            sd.start(g, None, st)
            return g

        # the MLP / MoE of each sub-batch on its gathered rows, its reduce-scatter started right away; the first
        # sub-batch's seam B runs inside the second's MoE (before its experts: _pre_moe) or right after its MLP
        pend_b = [None, None]
        for s, (lo, hi) in enumerate(bounds):
            g = ag_a[s]
            sd.wait(g, st)
            if s == 1 and _MID:
                _pre_moe[0] = lambda: pend_b.__setitem__(0, seam_b(0))
            m = layer.mlp(g.region.view(dt).view(hi - lo, H)).contiguous()
            if _pre_moe[0] is not None:          # a dense MLP: no MoE call ran it
                cb, _pre_moe[0] = _pre_moe[0], None
                cb()
            sd.done(g, st)
            rs_b.append((rs_start(m, qs[s]), m))
        if pend_b[0] is None:
            pend_b[0] = seam_b(0)
        release_upto(rs_a[-1][0].c)          # the peers are past this layer's seam A: the o_proj partials are free
        carry = (lambda f=seam_b: f(1))      # the second sub-batch's seam B: in the next layer's head
        last_b = rs_b[-1][0].c
    # the final norm's rows of every rank
    if carry is not None:
        pend_b[1], carry = carry(), None
    out = torch.empty_like(h)
    for s, (lo, hi) in enumerate(bounds):
        g = pend_b[s]
        sd.wait(g, st)
        _copy(out[lo:hi], g.region.view(dt).view(hi - lo, H))
        sd.done(g, st)
    release_upto(last_b)
    sd.kseam = False
    return out[:n0] if pad else out
