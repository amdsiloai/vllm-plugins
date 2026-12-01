"""GLM_DCP=1: decode context parallelism for the ROCm deepseek_v32 attention.

vLLM's ROCm GLM forward (`deepseek_v32/amd/rocm.py` `_fused_attention`) has no DCP: it drops the attention LSE and
never combines, and the ROCm sparse backend refuses DCP unless the KV is `fp8_ds_mla`. This module replaces
`_fused_attention` when the layer's impl runs at DCP > 1 (else the original runs, unchanged):

    fused_norm_rope (writes only this rank's tokens: vLLM's DCP slot mapping is -1 for the others), q_b + W_UK,
    fused_q, the indexer (vLLM's ROCm op already runs DCP: logits over the local K shard, local top-2048, exact
    merge -> global token ids in topk_indices_buffer), then
    q [rows, 16 heads, 576] fp8 -> dcp_manager.query_gather -> [rows, 64, 576]
    global top-k -> this rank's physical slots (vLLM's triton_filter_and_convert_dcp_index + compaction)
    aiter Triton sparse MLA over the local keys, all 64 heads, with the LSE
    dcp_manager.combine (a2a: partials of the other ranks' heads out, LSE-weighted merge of this rank's 16)
    -> W_UV, o_proj as before.

Every row (decode and prefill) takes this path: prefill needs `sparse_mla_force_mqa`, the dense-MHA prefill would
need the whole context. A step with prefill rows runs them over a context-KV gather (_mixed: 16 heads, no query
gather / combine). Plain fp8 KV only (the recipe's). The prefill stack (GLM_PIPE, which bypasses `_fused_attention`)
needs GLM_SP_DP=1 GLM_DCP_SP=1 under DCP (glm_dcp_sp.py; install() refuses it otherwise); the GLM_DEC_* hooks work
unchanged except GLM_DEC_MLA, which this path doesn't call.

Also: ROCMAiterMLASparseImpl.__init__ runs with dcp_world_size seen as 1, so its "fp8_ds_mla only" check passes
(nothing else in __init__ depends on it; the impl's own DCP branch in forward_mqa is never reached from here).
"""

import os
import sys

_st = {"calls": 0, "logged": False}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def _install_impl_init():
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as be

    cls = be.ROCMAiterMLASparseImpl
    orig = cls.__init__
    if getattr(orig, "_glm_dcp", False):
        return

    def __init__(self, *args, **kwargs):
        ws = self.dcp_world_size          # set in __new__ (AttentionImplBase)
        kv = kwargs.get("kv_cache_dtype", args[6] if len(args) > 6 else None)
        if ws > 1 and kv in ("fp8", "fp8_e4m3"):
            self.dcp_world_size = 1
            try:
                orig(self, *args, **kwargs)
            finally:
                self.dcp_world_size = ws
        else:
            orig(self, *args, **kwargs)

    __init__._glm_dcp = True
    cls.__init__ = __init__


def _fused_attention_dcp(self, positions, q_c, kv_c, k_pe, index_k, index_weights, output):
    import torch

    from . import glm_stamp as gs

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view, triton_filter_and_convert_dcp_index

    fc = get_forward_context()
    raw = fc.attn_metadata
    if isinstance(raw, dict):
        md = raw.get(self.layer_name)
    elif isinstance(raw, list):
        md = raw[0].get(self.layer_name)
    else:
        md = raw
    slot_mapping = fc.slot_mapping
    mla_slot = slot_mapping.get(self.layer_name)
    has_indexer = self.indexer is not None and not self.skip_topk
    if has_indexer:
        kn = self.indexer.k_norm
        ik = (kn.weight, kn.bias, kn.eps, self.indexer_rope_emb.cos_sin_cache, self.indexer.k_cache.kv_cache,
              self.indexer.k_cache.uses_shuffled_layout, self.indexer.softmax_scale, self.indexer.n_head ** -0.5)
    else:
        ik = (None, None, 1e-6, None, None, False, 0.0, 0.0)
    if md is None:
        mla_kv_cache = mla_k_scale = mla_slot = None
        idx_cache = None
    else:
        mla_kv_cache, mla_k_scale, idx_cache = self.kv_cache, self._k_scale, ik[4]
    n0 = q_c.shape[0]
    if (_NRQ and md is not None and md.num_prefills == 0 and _NRQ_MIN <= n0 <= _MAXR
            and getattr(self, "_glm_dp", None) is not None and _nr().supported(q_c, kv_c, mla_kv_cache,
                                                                                self.kv_cache_dtype, mla_slot)):
        # q_c's quant for q_b folded into the q norm (glm_nr.py): q_b and the indexer's wq_b take the fp8 rows
        q_c, q8, qs = _nr().fused_norm_rope_q8(
            positions, q_c, self.q_a_layernorm.weight, self.q_a_layernorm.variance_epsilon, kv_c,
            self.kv_a_layernorm.weight, self.kv_a_layernorm.variance_epsilon, k_pe, self.rotary_emb.cos_sin_cache,
            index_k, ik[0], ik[1], ik[2], ik[3], self.topk_indices_buffer, mla_slot, idx_cache, ik[5], mla_kv_cache,
            mla_k_scale, has_indexer, self._index_rope_interleave, self._k_scale_float == 1.0)
        from . import glm_declin

        glm_declin.set_prequant(q_c, n0, q8, qs)
    else:
        q_c = fused_norm_rope(
            positions, q_c, self.q_a_layernorm.weight, self.q_a_layernorm.variance_epsilon, kv_c,
            self.kv_a_layernorm.weight, self.kv_a_layernorm.variance_epsilon, k_pe, self.rotary_emb.cos_sin_cache,
            index_k, ik[0], ik[1], ik[2], ik[3], self.topk_indices_buffer, slot_mapping=mla_slot,
            indexer_k_cache=idx_cache, indexer_cache_shuffled=ik[5], mla_kv_cache=mla_kv_cache,
            mla_kv_cache_dtype=self.kv_cache_dtype, mla_k_scale=mla_k_scale, skip_scale=self._k_scale_float == 1.0,
            has_indexer=has_indexer, index_rope_interleave=self._index_rope_interleave, kv_c_out=None, k_pe_out=None,
            index_k_out=None)
    if gs.ON:
        gs.point(self, gs.NORM_ROPE)
    rep = _qrep_ok(self, md, q_c.shape[0])
    ukq = rep and _ukq_ok(self, q_c.shape[0])
    if ukq:
        # W_UK over all heads writes the fp8 attention query itself (fused_q's MQA part folded in)
        mqa_q = _mqa_all(self, q_c, positions)
        if gs.ON:
            gs.point(self, gs.QL_NOPE)
    elif rep:
        ql_nope, q_pe = _ql_nope_all(self, q_c)                 # all heads: no query gather
        if gs.ON:
            gs.point(self, gs.QL_NOPE)
    else:
        ql_nope, q_pe = self._compute_ql_nope(q_c)
    if has_indexer:
        index_q = self.indexer.wq_b(q_c)[0].view(-1, self.indexer.n_head, self.indexer.head_dim)
    else:
        index_q = None
    fq = None if ukq else _fqp_ok(self, md, rep, q_c.shape[0])
    if ukq:
        if index_q is not None:                                   # fused_q's indexer part alone
            from .kernels.dcp import fqp

            index_q_fp8, index_weights_out = fqp.fqi(positions, index_q, self.indexer_rope_emb.cos_sin_cache,
                                                     index_weights, ik[6], ik[7])
        else:
            index_q_fp8 = index_weights_out = None
    elif fq:
        # fused_q with the query all-gather's send folded in; dsm (poll) takes q from the landing
        n = md.num_actual_tokens
        index_q_fp8, index_weights_out, fq = fq.fqp(
            positions[:n], q_pe[:n], self.rotary_emb.cos_sin_cache, ql_nope[:n], self._q_scale,
            index_q[:n] if index_q is not None else None, self.indexer_rope_emb.cos_sin_cache,
            index_weights[:n] if index_q is not None else None,
            ik[6], ik[7])
        mqa_q = None
    else:
        index_q_fp8, index_weights_out, mqa_q = fused_q(
            positions, q_pe, self.rotary_emb.cos_sin_cache, index_q,
            self.indexer_rope_emb.cos_sin_cache if index_q is not None else None, ql_nope, self._q_scale,
            index_weights, ik[6], ik[7], has_indexer=index_q is not None,
            index_rope_interleave=self._index_rope_interleave, quantize_mqa=True)
    if gs.ON:
        gs.point(self, gs.IDX0)
    if md is not None and md.num_prefills > 0 and _MIXED:
        _mixed(self, fc, md, positions, index_q_fp8, index_weights_out, mqa_q, output)
        return
    own_slots = None
    if index_q is not None and md is not None and _OWN_MERGE:
        own_slots = _decode_indexer_own(self, fc, md, index_q_fp8, index_weights_out)
        if gs.ON:
            gs.point(self, gs.IDX1)
    if index_q is not None and own_slots is None:
        self._run_indexer(q_c, index_q_fp8, None, index_weights_out)
    if md is None:
        output.zero_()
        return
    if self._use_sparse_mha(md):
        raise RuntimeError("glm dcp: a dense-MHA prefill step under DCP (needs sparse_mla_force_mqa)")
    n = md.num_actual_tokens
    impl = self.impl
    q = None if fq else mqa_q[:n] if rep else _qgather(self, mqa_q[:n])  # [n, H W, 576] fp8
    if gs.ON:
        gs.point(self, gs.QG)
    kv = self.kv_cache.view(current_platform.fp8_dtype()) if self._fp8_kv_needs_view else self.kv_cache
    kv_rows, stride_rows = flat_kv_row_view(kv, md.block_size)
    if own_slots is not None:
        indptr, packed = own_slots
    else:
        indptr, packed = _local_slots(self, md, n, stride_rows)
    part = torch.empty((n, impl.dcp_world_size * self.num_local_heads, self.kv_lora_rank), dtype=output.dtype,
                       device=output.device)
    if fq:
        lse = _dsm().forward(None, kv_rows, self._q_scale, self._k_scale, impl.scale, indptr, packed, part, poll=fq)
    elif _dsm_ok(self, md, q, n):
        # our 64-head sparse MLA (2.1e-3 vs fp64; 0 and -inf for a row without local keys)
        lse = _dsm().forward(q, kv_rows, self._q_scale, self._k_scale, impl.scale, indptr, packed, part)
    else:
        lse = rocm_aiter_ops.triton_sparse_mla_fwd(
            q, kv_rows.reshape(-1, 1, 1, q.shape[-1]), part, impl.scale, indptr, packed,
            kv_lora_rank=self.kv_lora_rank, qk_rope_head_dim=self.qk_rope_head_dim, q_scale=self._q_scale,
            kv_scale=self._k_scale, has_invalid=False, return_lse=True,
            dot_precision="bf16")                 # bf16 dots: 2.2e-3 vs fp64, the fp8 default 1.7e-2
    if gs.ON:
        gs.point(self, gs.MLA_END)
    dc = _dcomm(self, n) if (_UVFIRST and _dp_rows(self, md, n)) else None
    if dc is not None and dc.kc256 is not None:
        # W_UV first: linear, so W_UV of the LSE-merged partials = the merge of each rank's partials
        # through W_UV; the combine then moves 256-wide vectors (half the bytes) straight into o_proj's input
        pv = torch.empty((n, q.shape[1], self.v_head_dim), dtype=part.dtype, device=part.device)
        d = self._glm_dp
        if _BMH and getattr(d, "kv_b_w", None) is not None and n <= 256 and _dbmh().supported(n, d.heads):
            _dbmh().uv(part, d.kv_b_w, d.kv_b_s, pv)        # from the FP8 rows, LDS-shared rows
        else:                                               # (above 256 rows hipBLASLt: 13-16 vs dbmh's 22-23 µs)
            torch.bmm(part.transpose(0, 1), d.W_UV, out=pv.transpose(0, 1))
        if gs.ON:
            gs.point(self, gs.UV1)
        ov = output[:n].view(n, self.num_local_heads, self.v_head_dim)
        if _CBQ:
            # the combine also quantizes o_proj's input (vLLM's rule): o_proj skips its quant launch
            _, xq, xs = dc.cb(pv, lse.contiguous(), out=ov, q8=True)
            if xq is not None:
                from . import glm_declin

                glm_declin.set_prequant(output, n, xq, xs)
        else:
            dc.cb(pv, lse.contiguous(), out=ov)
        if gs.ON:
            gs.point(self, gs.CB_END)
        attn_out = pv
    else:
        attn_out = _combine(self, part, lse)
        if gs.ON:
            gs.point(self, gs.CB_END)
        self._compute_uv_out(attn_out, output, n)
    if not _st["logged"]:
        _st["logged"] = True
        _log().info("glm dcp: first DCP attention call: rows %d, q %s, lse %s, combined %s, rank %d/%d, I %d",
                    n, tuple(q.shape), tuple(lse.shape), tuple(attn_out.shape), impl.dcp_rank, impl.dcp_world_size,
                    md.cp_kv_cache_interleave_size)


_QREP = os.environ.get("GLM_DCP_QREP", "1") == "1"
_QREP_MIN = int(os.environ.get("GLM_DCP_QREP_MIN", "1"))     # (1 vs 33: c1-c8 -0.2..-1.1 ms)
_UVFIRST = os.environ.get("GLM_DCP_UVFIRST", "1") == "1"     # W_UV before the combine (same rows as QREP)
_CBQ = os.environ.get("GLM_DCP_CBQ", "1") == "1"             # the combine quantizes o_proj's input
_MAXR = 512                                                   # pure-decode rows of the features here (dcomm's MAXR)
_NRQ = os.environ.get("GLM_DCP_NRQ", "1") == "1"              # q_c's quant folded into the norm-rope (glm_nr.py)
_NRQ_MIN = 33                                                  # (below, q_b quantizes inside its GEMV / split-K)


def _nr():
    from . import glm_nr

    return glm_nr


def _qrep_ok(self, md, n):
    """GLM_DCP_QREP: a pure decode step of >= GLM_DCP_QREP_MIN rows builds q for all heads from the DP weight copies
    (STACK=1: glm_dp, q_b and W_UK over every head, dbmh) instead of the query gather: ~+29 MB of q_b reads (~5 µs)
    against the gather (~6 µs a call at 4-16 rows, 13.5 at 64)"""
    return _QREP and _dp_rows(self, md, n)


def _dp_rows(self, md, n):
    """a pure decode step of GLM_DCP_QREP_MIN .. _MAXR rows with the DP weight copies (STACK=1)"""
    return (getattr(self, "_glm_dp", None) is not None and md is not None and md.num_prefills == 0
            and _QREP_MIN <= n <= _MAXR)


def _ql_nope_all(self, q_c):
    """q_b + W_UK over all heads (torch.bmm: dbmm.uk doesn't scale to 64 heads): (ql_nope [n, heads, L],
    q_pe [n, heads, R])"""
    import torch

    d = self._glm_dp
    q = d.q_b(q_c)[0].view(-1, d.heads, self.qk_head_dim)
    if (_BMH and _dbmh().supported(q.shape[0], d.heads) and d.W_UK_T.permute(2, 0, 1).stride(2) == 1
            and self.qk_nope_head_dim == 192):
        ql = _dbmh().uk(q, d.W_UK_T).transpose(0, 1)
    else:
        ql = torch.bmm(q[..., :self.qk_nope_head_dim].transpose(0, 1), d.W_UK_T).transpose(0, 1)
    return ql, q[..., self.qk_nope_head_dim:]


_BMH = os.environ.get("GLM_DCP_BMH", "1") == "1"
_UKQ = os.environ.get("GLM_DCP_UKQ", "1") == "1"            # fused_q folded into dbmh_uk (+ fqi)


def _ukq_ok(self, rows):
    """GLM_DCP_UKQ: the QREP rows' fp8 attention query by dbmh.ukq (+ fqp.fqi for an index layer's query) instead of
    W_UK + vLLM's fused_q: dbmh for these rows, the recipe's RoPE (bf16 caches of 64, interleaved indexer pairs), a
    per-tensor f32 q scale, fp8 queries"""
    import torch

    d = getattr(self, "_glm_dp", None)
    return (_UKQ and _BMH and d is not None and _dbmh().supported(rows, d.heads) and self.qk_nope_head_dim == 192
            and d.W_UK_T.permute(2, 0, 1).stride(2) == 1 and self.qk_rope_head_dim == 64
            and self.rotary_emb.cos_sin_cache.dtype == torch.bfloat16 and self.rotary_emb.cos_sin_cache.shape[1] == 64
            and (self.indexer is None or (self._index_rope_interleave
                                          and self.indexer_rope_emb.cos_sin_cache.dtype == torch.bfloat16))
            and torch.is_tensor(self._q_scale) and self._q_scale.dtype == torch.float32 and self._q_scale.numel() == 1)


def _mqa_all(self, q_c, positions):
    """q_b + W_UK over all heads straight into the fp8 attention query [rows, heads, 576] (dbmh.ukq)"""
    import torch

    d = self._glm_dp
    q = d.q_b(q_c)[0].view(-1, d.heads, self.qk_head_dim)
    out = torch.empty((q.shape[0], d.heads, 576), dtype=torch.float8_e4m3fn, device=q.device)
    # above 256 rows the GEMM-shaped dbg (same bits; dbmh's token loop is latency-bound there)
    k = _dbg() if q.shape[0] > 256 and _dbg().supported(q.shape[0], d.heads) else _dbmh()
    return k.ukq(q, d.W_UK_T, out, positions, self.rotary_emb.cos_sin_cache, self._q_scale)


def _dbmh():
    from .kernels.linear import dbmh

    return dbmh


def _dbg():
    from .kernels.linear import dbg

    return dbg


_DSM = os.environ.get("GLM_DCP_DSM", "1") == "1"
_DSM_MIN = int(os.environ.get("GLM_DCP_DSM_MIN", "8"))
_dsm_st = {}


def _dsm():
    from .kernels.mla import dsm

    return dsm


def _dsm_ok(self, md, q, n):
    """GLM_DCP_DSM: a pure decode step of GLM_DCP_DSM_MIN .. _MAXR rows over 64 heads of fp8 q and
    cache, per-tensor f32 scales. Its kernels are built on the first eager call (none inside a capture)."""
    import torch

    if not _DSM:
        return False
    if "ok" not in _dsm_st:
        if torch.cuda.is_current_stream_capturing():
            return False
        ok = (q.shape[1:] == (64, 576) and q.element_size() == 1 and q.stride(1) == 576 and q.stride(2) == 1
              and all(torch.is_tensor(x) and x.dtype == torch.float32 and x.numel() == 1
                      for x in (self._q_scale, self._k_scale)))
        if ok:
            for hs in (1, 2, 4):
                _dsm().kernel(hs)
                if _FQP:                                       # the poll variants + fqp (none built in a capture)
                    _dsm().kernel(hs, (self.impl.dcp_world_size, self.num_local_heads))
            if _FQP:
                from .kernels.dcp import fqp

                fqp.kernel(self.impl.dcp_world_size, self.num_local_heads)
        _dsm_st["ok"] = ok
        _log().info("glm dcp: own decode sparse MLA (dsm) %s for %d..%d rows", "on" if ok else "OFF", _DSM_MIN,
                    _MAXR)
    return _dsm_st["ok"] and md is not None and not md.num_prefills and _DSM_MIN <= n <= _MAXR


_FQP = os.environ.get("GLM_DCP_FQP", "0") == "1"           # off by default: only below GLM_DCP_QREP_MIN


def _fqp_ok(self, md, rep, rows):
    """GLM_DCP_FQP: the DComm for fqp + dsm in poll mode, or None. A pure decode step on dcomm's v2 rows that dsm
    takes (GLM_DCP_DSM_MIN .. GLM_DCOMM_V2_MAX), not QREP, dsm's first-call check passed, the recipe's RoPE (bf16
    caches, interleaved indexer pairs), no padded rows (vLLM's indexer may read q_fp8 at the padded size). Every rank
    decides alike (md, n, build state): the fqp push and dsm's poll must pair on all ranks."""
    import torch

    if not _FQP or rep or md is None or md.num_prefills or not _dsm_st.get("ok"):
        return None
    n = md.num_actual_tokens
    from .kernels.dcp import dcomm

    if not (_DSM_MIN <= n <= dcomm.V2_MAX) or n != rows or dcomm.VER != 2 or not self._index_rope_interleave:
        return None
    if self.impl.dcp_world_size * self.num_local_heads != 64 or self.rotary_emb.cos_sin_cache.dtype != torch.bfloat16:
        return None
    return _dcomm(self, n)


_MIXED = os.environ.get("GLM_DCP_MIXED", "1") == "1"
_COMM = os.environ.get("GLM_DCP_COMM", "1") == "1"
_dc = {}


def _dcomm(attn, rows):
    """our push collectives (kernels/dcp/dcomm.py: qg + cb), built on the first eager call (IPC buffers: collective over the
    DCP group's CPU group, so every rank's first call must be the same eager step: vLLM's dummy / profile run);
    None (vLLM's dcp_manager) when off, during capture before it exists or above its row limit. W = the DCP size
    (4 at TP4, 8 at TP8), H = this rank's query heads (vLLM's query_gather: W H heads)"""
    import torch

    if not _COMM or rows > _MAXR:
        return None
    dc = _dc.get("dc")
    if dc is None and not torch.cuda.is_current_stream_capturing():
        g = None
        try:
            from vllm.distributed import get_dcp_group

            g = get_dcp_group()
            if os.environ.get("GLM_TEST_SETUP_FAIL") == f"dcp:{g.rank_in_group}":   # test: one rank fails
                raise RuntimeError("GLM_TEST_SETUP_FAIL")
            heads = attn.num_local_heads
            from .kernels.dcp import dcomm

            dc = _dc["dc"] = dcomm.DComm(g.rank_in_group, g.cpu_group, g.world_size, heads)
            _log().info("glm dcp: own collectives on (dcomm: qg + cb, rank %d of %d, %d heads a rank)",
                        g.rank_in_group, g.world_size, heads)
        except Exception as e:
            # fatal: DComm is collective (IPC handles over the DCP CPU group); a per-rank fallback would leave the
            # ranks on different collectives, and a silent one on every rank would hide a kernel that no longer
            # assembles
            from .glm_ar import fatal

            fatal(f"glm dcp: own collectives' setup failed on DCP rank {g.rank_in_group if g else "?"} ({type(e).__name__}: {e}); "
                  "GLM_DCP_COMM=0 runs vLLM's")
    return dc


_slots = {}
_SLOT_CACHE = os.environ.get("GLM_DCP_SLOT_CACHE", "1") == "1"


def _local_slots(self, md, n, stride_rows):
    """this rank's physical slots of rows [0, n)'s global top-k (CSR). Only index layers change the top-k buffer, so the
    conversion runs there and the shared layers after them reuse it (keyed by the buffer, the block table and n; the
    same slots serve every layer: one block table, one row stride)"""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices
    from vllm.v1.attention.backends.mla.sparse_utils import triton_filter_and_convert_dcp_index

    buf = self.topk_indices_buffer
    key = (buf.data_ptr(), md.block_table.data_ptr(), n, stride_rows)
    owner = self.indexer is not None and not self.skip_topk
    hit = _slots.get("v")
    if not owner and hit is not None and hit[2]:
        # this step's index layer ran our own merge (_decode_indexer_own): the slots exist only here, the top-k buffer
        # was not written, so they serve the shared layers whatever GLM_DCP_SLOT_CACHE says, and a miss
        # must not fall through to converting the stale buffer
        if hit[0] != key:
            raise RuntimeError(f"glm dcp: a shared layer ({self.layer_name}) missed the own-merge slots (key {key} vs "
                               f"{hit[0]}): the top-k buffer is stale")
        return hit[1]
    # (not inside the MTP draft: its steps 1+ skip the indexer and reorder the buffer's rows, compact_topk_indices)
    if _SLOT_CACHE and not owner and not _st.get("draft") and hit is not None and hit[0] == key:
        return hit[1]
    impl = self.impl
    idx = triton_filter_and_convert_dcp_index(
        md.req_id_per_token[:n], md.block_table, buf[:n], impl.dcp_world_size, impl.dcp_rank,
        md.cp_kv_cache_interleave_size, BLOCK_SIZE=md.block_size, BLOCK_STRIDE_ROWS=stride_rows,
        NUM_TOPK_TOKENS=md.topk_tokens, compact_valid_to_front=False)
    res = _compact_dcp_indices(idx)
    _slots["v"] = (key, res, False)                      # (key, slots, from our own merge)
    return res


_OWN_MERGE = os.environ.get("GLM_DCP_MERGE", "1") == "1"
_LSEL = os.environ.get("GLM_DCP_LSEL", "1") == "1"          # the fused local top-2048 (kernels/indexer/dlsel.py)
_MERGE_CHECK = int(os.environ.get("GLM_DCP_MERGE_CHECK", "0"))


def _decode_indexer_own(self, fc, md, q_fp8, weights):
    """a pure-decode step's index layer: vLLM's decode-indexer calls (local logits + local top-2048: our GLM_DEC_IDX
    kernels when on) and our merge (kernels/dcp/dmerge.py: the local scores all-gathered by dcomm, aiter's top-k over
    them, the owned winners straight to compacted slots), cached for the shared layers. None (vLLM's op) when not a
    uniform decode step or without dcomm."""
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    n = md.num_actual_tokens
    if _st.get("draft"):          # the MTP draft's steps 1+ reuse the buffer (reordered): keep it written by vLLM's
        return None
    imd = fc.attn_metadata.get(self.indexer.k_cache.prefix) if isinstance(fc.attn_metadata, dict) else None
    if imd is None or md.num_prefills or imd.num_prefills or imd.decode is None or imd.decode.requires_padding:
        return None
    dc = _dcomm(self, n)
    if dc is None:
        return None
    if "dmerge" not in _dc:
        from .kernels.dcp import dmerge

        _dc["dmerge"] = dmerge
    dmerge = _dc["dmerge"]
    op = self.indexer_op
    dm = imd.decode
    W, I = op.dcp_world_size, op._parallel_config.cp_kv_cache_interleave_size
    mml = cdiv(op.max_model_len, W * I) * I
    qp = q_fp8[:n].reshape(dm.decode_lens.shape[0], -1, *q_fp8.shape[1:])
    B, nn = qp.shape[:2]
    if B * nn != n:
        return None
    from . import glm_dcp_sp

    with glm_dcp_sp._rows(True):                         # (requires_padding excluded above)
        logits = ops.rocm_fp8_paged_mqa_logits(qp, op.k_cache.kv_cache.unsqueeze(-2), weights[:n], dm.seq_lens,
                                               dm.block_table, dm.schedule_metadata, max_model_len=mml,
                                               compress_ratio=1, cache_layout=op.cache_layout)
    from . import glm_stamp as gs

    if gs.ON:
        gs.point(self, gs.IX_LOG)
    from . import glm_dec

    last = glm_dec._st.get("last") if _LSEL else None
    sc = None
    if last is not None and logits.data_ptr() == last[0] and tuple(logits.shape) == last[1]:
        # our logits kernel filled its histogram: the fused local select (kernels/indexer/dlsel.py: threshold +
        # compaction + select in one launch, the scores out for the all-gather: no pack)
        glm_dec._st["last"] = None
        from .kernels.indexer import dlsel

        lens = dm.seq_lens.reshape(-1)
        ti, sc = dlsel.select(logits, lens if lens.dtype == torch.int32 else lens.int(), last[2].hist, n)
    else:
        ti = torch.empty((n, dmerge.K), dtype=torch.int32, device=q_fp8.device)
        rocm_aiter_ops.indexer_top_k_decode(logits, 1, dm.seq_lens.reshape(-1), ti, dmerge.K)
    if gs.ON:
        gs.point(self, gs.IX_TOPK)
    kv = self.kv_cache.view(torch.float8_e4m3fn) if self._fp8_kv_needs_view else self.kv_cache
    _, stride_rows = flat_kv_row_view(kv, md.block_size)
    idx, cnt = dmerge.merge(dc, logits, ti, md.block_table, md.req_id_per_token, op.dcp_rank, stride_rows,
                            md.block_size, stamp=(lambda k: gs.point(self, k)) if gs.ON else None, sc=sc)
    res = _compact_dcp_indices(idx, cnt)
    if _MERGE_CHECK and not torch.cuda.is_current_stream_capturing() and _st.get("mchk", 0) < _MERGE_CHECK:
        _st["mchk"] = _st.get("mchk", 0) + 1
        from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_topk_global

        ref = ti.clone()
        _merge_dcp_topk_global(logits, ref, dmerge.K, op.dcp_rank, W, I)
        self.topk_indices_buffer[:n, :dmerge.K] = ref
        _slots.pop("v", None)
        ip2, pk2 = _local_slots(self, md, n, stride_rows)
        a, b = res[0].tolist(), ip2.tolist()
        bad = sum(set(res[1][a[r]:a[r + 1]].tolist()) != set(pk2[b[r]:b[r + 1]].tolist()) for r in range(n))
        _log().info("glm dcp: merge check %d (layer %s): %d/%d rows differ from vLLM's merge, keys ours %d / vLLM %d",
                    _st["mchk"], self.layer_name, bad, n, a[-1], b[-1])
    key = (self.topk_indices_buffer.data_ptr(), md.block_table.data_ptr(), n, stride_rows)
    _slots["v"] = (key, res, True)
    return res


def _qgather(self, q):
    dc = _dcomm(self, q.shape[0])
    return dc.qg(q.contiguous()) if dc is not None else self.dcp_manager.query_gather(q)


def _combine(self, part, lse):
    dc = _dcomm(self, part.shape[0])
    return dc.cb(part, lse.contiguous()) if dc is not None else self.dcp_manager.combine(part, lse)
_plans = {}


def _plan(fc, md, positions, device, stride_rows):
    """Per step (shared by the layers): the prefill requests' context gather. Rank `rank` holds global position p of
    a request iff p % W == rank (I = 1), at local position p // W. Each rank gathers its local rows of the prefill
    requests' contexts [0, L_r) into Lloc_r = ceil(L_r / W) rows per request (padded), all ranks all-gather that
    ([W, LT] rows), and global position p of request r is gathered row (p % W) LT + off_r + p // W. As in
    glm_dcp_sp.plan, the requests come in groups of at most CTX_BUDGET tokens (prefix caching: many cached prefixes
    in one step), each gathered and attended in turn: pl["groups"] (one group: [pl])."""
    import torch

    from vllm.distributed import get_dcp_group

    from .glm_dcp_sp import CTX_BUDGET, NATIVE, RATIO

    if _plans.get("_step") is not fc:        # a new step: every metadata object's plan anew (the layers alternate
        _plans.clear()                       # between KV-cache groups: keyed by md, else rebuilt ~38x a step,
        _plans["_step"] = fc                 # each with host syncs); the context itself, held: an id() of a freed
        #                                      one can come back
    key = id(md)
    pl = _plans.get(key)
    if pl is not None and pl["md"] is md:
        return pl
    g = get_dcp_group()
    W, rank = g.world_size, g.rank_in_group
    nd, nr = md.num_decodes, md.num_reqs
    n = md.num_actual_tokens
    from . import glm_dcp_sp

    seq_all, qsl_all = glm_dcp_sp.host_lens(md, nd, nr)
    parts, run, nat = [], 0, []              # gathered request ranges; native step rows (glm_dcp_sp.plan's rule)
    for i, L in enumerate(seq_all):
        qn = qsl_all[i + 1] - qsl_all[i]
        if NATIVE and L > qn and qn * RATIO < L - qn:
            nat.append((qsl_all[i], qsl_all[i + 1]))
            run = CTX_BUDGET + 1
            continue
        if not parts or run + L > CTX_BUDGET and parts[-1][1] > parts[-1][0]:
            parts.append([i, i])
            run = 0
        parts[-1][1] = i + 1
        run += L
    bs = md.block_size
    q0 = md.num_decode_tokens
    groups = []
    for i0, i1 in parts:
        seq = seq_all[i0:i1]
        qsl = qsl_all[i0:i1 + 1]
        lloc = [(L + W - 1) // W for L in seq]
        cnt = [max(0, (L - rank + W - 1) // W) for L in seq]
        off = [0]
        for x in lloc:
            off.append(off[-1] + x)
        LT = off[-1]
        # local rows -> this rank's physical slots (padding: slot 0)
        src = torch.zeros(LT, dtype=torch.long, device=device)
        for i, r in enumerate(range(nd + i0, nd + i1)):
            if cnt[i]:
                j = torch.arange(cnt[i], device=device)
                src[off[i]:off[i] + cnt[i]] = md.block_table[r, j // bs].long() * stride_rows + j % bs
        # global order per request (for the indexer's contiguous K), and its offsets
        cuL = [0]
        for L in seq:
            cuL.append(cuL[-1] + L)
        gidx = torch.empty(cuL[-1], dtype=torch.long, device=device)
        for i, L in enumerate(seq):
            p = torch.arange(L, device=device)
            gidx[cuL[i]:cuL[i] + L] = (p % W) * LT + off[i] + p // W
        # per prefill row of the group: its request's offsets
        a0, b0 = qsl[0], qsl[-1]
        rows = b0 - a0
        roff = torch.empty(rows, dtype=torch.long, device=device)
        rks = torch.empty(rows, dtype=torch.int32, device=device)
        for i in range(len(seq)):
            a, b = qsl[i] - a0, qsl[i + 1] - a0
            roff[a:b] = off[i]
            rks[a:b] = cuL[i]
        pos = positions[a0:b0].to(torch.int32)
        groups.append(dict(md=md, W=W, rank=rank, LT=LT, src=src, gidx=gidx, roff=roff, ks=rks, ke=rks + pos + 1,
                           q0=a0, n=b0, rows=rows, T=cuL[-1], seq=seq, r0=nd + i0, r1=nd + i1))
    from . import glm_dcp_sp

    if glm_dcp_sp.STATS:
        natset = {a for a, _ in nat}
        ql = [qsl_all[i + 1] - qsl_all[i] for i in range(len(seq_all))]
        glm_dcp_sp.stats("mtp" if _st.get("draft") else "mixed", md, W, rank, [L - q for L, q in zip(seq_all, ql)],
                         ql, ["n" if qsl_all[i] in natset else "g" for i in range(len(seq_all))],
                         W * sum(g["LT"] for g in groups), bs, nd)
    pl = dict(groups[0] if groups else dict(md=md, W=W, rank=rank, LT=0), q0=q0, n=n, groups=groups, nat=nat)
    _plans[key] = pl
    if len(groups) > 1 and not _st.get("grouped"):
        _st["grouped"] = True
        _log().info("glm dcp: first mixed step over the context budget (%d tokens): %d prefill requests, %d context "
                    "tokens, %d groups", CTX_BUDGET, len(seq_all), sum(seq_all), len(groups))
    if not _st.get("mixed_logged"):
        _st["mixed_logged"] = True
        _log().info("glm dcp: first mixed step: %d decode rows, %d prefill rows over %d requests (contexts %s), "
                    "%d gathered rows per rank, %d groups", q0, n - q0, len(seq_all), seq_all[:4], pl["LT"],
                    len(groups))
    return pl


def _gather_rows(local, W):
    """[LT, ...] on every rank -> [W LT, ...] in rank order"""
    from vllm.distributed import get_dcp_group

    return get_dcp_group().all_gather(local.contiguous(), dim=0)


def _prefill_indexer(self, pl, md, q_fp8, weights, out_topk):
    """the prefill rows' top-2048 (request-local global positions) over the gathered indexer K"""
    import torch

    import vllm.envs as envs
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    kc = self.indexer.k_cache.kv_cache
    W, LT = pl["W"], pl["LT"]
    dev = q_fp8.device
    # this rank's local K rows of the prefill requests (vLLM's gather: block table + cumulative lengths)
    nd, nr = pl["r0"], pl["r1"]
    cnt = [max(0, (L - pl["rank"] + W - 1) // W) for L in pl["seq"]]
    cu = torch.zeros(len(cnt) + 1, dtype=torch.int32, device=dev)
    from . import glm_dcp_sp

    cu[1:] = torch.cumsum(glm_dcp_sp.h2d(cnt, torch.int32, dev), 0)
    tot = sum(cnt)
    k_loc = torch.zeros((LT, 128), dtype=torch.uint8, device=dev)            # fp8 bytes (no fp8 indexing in torch)
    s_loc = torch.zeros((LT, 4), dtype=torch.uint8, device=dev)
    if tot:
        kf = torch.empty((tot, 128), dtype=torch.float8_e4m3fn, device=dev)
        sf = torch.empty((tot, 4), dtype=torch.uint8, device=dev)
        t2s = torch.repeat_interleave(torch.arange(len(cnt), dtype=torch.int32, device=dev),
                                      glm_dcp_sp.h2d(cnt, torch.long, dev), output_size=tot)
        ops.cp_gather_indexer_k_quant_cache_triton(kc, kf, sf, md.block_table[nd:nr], cu, t2s)
        dst = torch.cat([torch.arange(c, device=dev) + o for c, o in zip(cnt, _offs(pl)) if c])
        k_loc[dst] = kf.view(torch.uint8)
        s_loc[dst] = sf
    kg = _gather_rows(k_loc, W)[pl["gidx"]].view(torch.float8_e4m3fn)
    sg = _gather_rows(s_loc, W)[pl["gidx"]]
    rows, T = pl["rows"], pl["T"]
    q = q_fp8[pl["q0"]:pl["n"]]
    w = weights[pl["q0"]:pl["n"]]
    step = max(1, min(rows, envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 2**20 // max(1, 4 * T)))
    topk = self.indexer.topk_tokens
    for a in range(0, rows, step):
        b = min(rows, a + step)
        ks, ke = pl["ks"][a:b], pl["ke"][a:b]
        logits = ops.rocm_fp8_mqa_logits(q[a:b], (kg, sg.view(torch.float32)), w[a:b], ks, ke)
        dst = out_topk[a:b, :topk]
        if rocm_aiter_ops.is_indexer_top_k_supported(is_prefill=True, compress_ratio=1, num_rows=b - a,
                                                     max_valid_seq_len=max(pl["seq"]), topk_tokens=topk):
            ops._launch_aiter_top_k_per_row_prefill(logits, ks, ke, dst, topk)
        else:
            torch.ops._C.top_k_per_row_prefill(logits, ks, ke, dst, b - a, logits.stride(0), logits.stride(1), topk)


def _offs(pl):
    o = [0]
    W = pl["W"]
    for L in pl["seq"]:
        o.append(o[-1] + (L + W - 1) // W)
    return o[:-1]


def _decode_indexer(self, fc, nd, q_fp8, weights, out_topk):
    """the decode rows of a mixed step: vLLM's ROCm op's decode branch (local logits, local top-2048, the exact merge)
    on rows [0, nd) only (our GLM_DEC_IDX kernels take it through the same module functions)"""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_topk_global
    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops
    from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton

    op = self.indexer_op
    imd = fc.attn_metadata[self.indexer.k_cache.prefix]
    dm = imd.decode
    W, I = op.dcp_world_size, op._parallel_config.cp_kv_cache_interleave_size
    mml = cdiv(op.max_model_len, W * I) * I
    kv = op.k_cache.kv_cache.unsqueeze(-2)
    if dm.requires_padding:
        qp = pack_seq_triton(q_fp8[:nd], dm.decode_lens)
    else:
        qp = q_fp8[:nd].reshape(dm.decode_lens.shape[0], -1, *q_fp8.shape[1:])
    B, nn = qp.shape[:2]
    from . import glm_dcp_sp

    with glm_dcp_sp._rows(not dm.requires_padding):     # (vLLM's metadata: padded rows only then)
        logits = ops.rocm_fp8_paged_mqa_logits(qp, kv, weights[:B * nn], dm.seq_lens, dm.block_table,
                                               dm.schedule_metadata, max_model_len=mml, compress_ratio=1,
                                               cache_layout=op.cache_layout)
    topk = op.topk_tokens
    ti = out_topk[:B * nn, :topk] if not dm.requires_padding else out_topk.new_empty((B * nn, topk))
    rocm_aiter_ops.indexer_top_k_decode(logits, 1, dm.seq_lens.reshape(-1), ti, topk)
    _merge_dcp_topk_global(logits, ti, topk, op.dcp_rank, W, I)
    if dm.requires_padding:
        out_topk[:nd, :topk] = unpack_seq_triton(ti.reshape(B, nn, topk), dm.decode_lens)


def _mixed(self, fc, md, positions, index_q_fp8, index_weights_out, mqa_q, output):
    """a step with prefill rows: decode rows [0, nd) the DCP way, prefill rows [nd, n) over the gathered context
    (16 heads, no query gather / combine)"""
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view, triton_filter_and_convert_dcp_index

    n, nd = md.num_actual_tokens, md.num_decode_tokens
    kv = self.kv_cache.view(current_platform.fp8_dtype()) if self._fp8_kv_needs_view else self.kv_cache
    kv_rows, stride_rows = flat_kv_row_view(kv, md.block_size)
    kv_rows = kv_rows.reshape(-1, kv_rows.shape[-1])
    pl = _plan(fc, md, positions, mqa_q.device, stride_rows)
    buf = self.topk_indices_buffer
    if self.indexer is not None and not self.skip_topk:
        buf[:n] = -1
        if nd:
            _decode_indexer(self, fc, nd, index_q_fp8, index_weights_out, buf)
        for gp in pl["groups"]:
            _prefill_indexer(self, gp, md, index_q_fp8, index_weights_out, buf[gp["q0"]:gp["n"]])
        if pl["nat"]:
            from . import glm_dcp_sp

            ni = _nat_rows(pl, mqa_q.device)
            glm_dcp_sp.native_topk(self, md, ni, md.req_id_per_token[ni].to(torch.int32),
                                   index_q_fp8[ni].unsqueeze(1), index_weights_out[ni], positions[ni], pl["W"],
                                   pl["rank"])
    impl = self.impl
    attn = torch.empty((n, self.num_local_heads, self.kv_lora_rank), dtype=output.dtype, device=output.device)
    if nd:
        q = _qgather(self, mqa_q[:nd])
        indptr, packed = _local_slots(self, md, nd, stride_rows)
        part = torch.empty((nd, q.shape[1], self.kv_lora_rank), dtype=output.dtype, device=q.device)
        lse = rocm_aiter_ops.triton_sparse_mla_fwd(
            q, kv_rows.view(-1, 1, 1, q.shape[-1]), part, impl.scale, indptr, packed,
            kv_lora_rank=self.kv_lora_rank, qk_rope_head_dim=self.qk_rope_head_dim, q_scale=self._q_scale,
            kv_scale=self._k_scale, has_invalid=False, return_lse=True, dot_precision="bf16")
        attn[:nd] = _combine(self, part, lse)
    # prefill rows: this layer's latent of the requests' contexts, gathered (per group); positions -> gathered rows
    for gp in pl["groups"]:
        lat = _gather_rows(kv_rows.view(torch.uint8)[gp["src"]], gp["W"]).view(kv_rows.dtype)
        W, LT, a, b = gp["W"], gp["LT"], gp["q0"], gp["n"]
        p = buf[a:b, :md.topk_tokens].long()
        flat = torch.where(p >= 0, (p % W) * LT + gp["roff"][:, None] + p // W, -1).to(torch.int32)
        indptr = torch.arange(b - a + 1, dtype=torch.int32, device=flat.device) * md.topk_tokens
        rocm_aiter_ops.triton_sparse_mla_fwd(
            mqa_q[a:b], lat.view(-1, 1, 1, lat.shape[-1]), attn[a:b], impl.scale, indptr, flat.reshape(-1),
            kv_lora_rank=self.kv_lora_rank, qk_rope_head_dim=self.qk_rope_head_dim, q_scale=self._q_scale,
            kv_scale=self._k_scale, has_invalid=True, dot_precision="bf16")
        del lat, p, flat
    if pl["nat"]:                     # native rows (glm_dcp_sp.NATIVE) as decode rows: all heads' q, local keys, combine
        ni = _nat_rows(pl, mqa_q.device)
        req = md.req_id_per_token[ni].to(torch.int32)
        sel = triton_filter_and_convert_dcp_index(
            req, md.block_table, buf[ni, :md.topk_tokens].contiguous(), pl["W"], pl["rank"],
            md.cp_kv_cache_interleave_size, BLOCK_SIZE=md.block_size, BLOCK_STRIDE_ROWS=stride_rows,
            NUM_TOPK_TOKENS=md.topk_tokens, compact_valid_to_front=False)
        from .glm_dcp_sp import NCHUNK

        for c0 in range(0, ni.numel(), NCHUNK):
            c1 = min(ni.numel(), c0 + NCHUNK)
            q = _qgather(self, mqa_q[ni[c0:c1]])
            indptr, packed = _compact_dcp_indices(sel[c0:c1])
            part = torch.empty((c1 - c0, q.shape[1], self.kv_lora_rank), dtype=output.dtype, device=q.device)
            lse = rocm_aiter_ops.triton_sparse_mla_fwd(
                q, kv_rows.view(-1, 1, 1, q.shape[-1]), part, impl.scale, indptr, packed,
                kv_lora_rank=self.kv_lora_rank, qk_rope_head_dim=self.qk_rope_head_dim, q_scale=self._q_scale,
                kv_scale=self._k_scale, has_invalid=False, return_lse=True, dot_precision="bf16")
            attn[ni[c0:c1]] = _combine(self, part, lse)
    self._compute_uv_out(attn, output, n)


def _nat_rows(pl, dev):
    import torch

    if "ni" not in pl:
        pl["ni"] = torch.cat([torch.arange(a, b, device=dev) for a, b in pl["nat"]])
    return pl["ni"]


def _install_host_meta():
    """the sparse MLA metadata gets host copies of the batch's query_start_loc and seq_lens (seq_lens_cpu_upper_bound:
    exact for prefill rows, which is what the plans read) at build time, so the per-step plans never read the device
    tensors back (each such read would be a GPU sync mid-forward)"""
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as be

    cls = be.ROCMAiterMLASparseMetadataBuilder
    orig = cls.build
    if getattr(orig, "_glm_host", False):
        return

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        md = orig(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        try:
            md._glm_qsl_cpu = common_attn_metadata.query_start_loc_cpu
            md._glm_seq_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        except AttributeError:
            pass
        return md

    build._glm_host = True
    cls.build = build


def install():
    from vllm.models.deepseek_v32.amd import rocm

    # GLM_DEC_LIN / BMM / MOE act on the same 16-head shards as without DCP; GLM_DEC_IDX's kernels take the
    # indexer op's local lengths (dlog.check_rows); GLM_DEC_MLA's hook is never reached on this path
    if os.environ.get("GLM_PIPE", "0") not in ("0", "") and not (os.environ.get("GLM_DCP_SP", "0") == "1"
                                                               and os.environ.get("GLM_SP_DP", "0") == "1"):
        raise RuntimeError("GLM_DCP: the prefill stack (GLM_PIPE) under DCP needs GLM_SP_DP=1 GLM_DCP_SP=1 "
                           "(glm_dcp_sp.py)")
    _install_impl_init()
    _install_host_meta()
    from vllm.models.deepseek_v32.amd import mtp

    fwd = mtp.DeepseekV32MTP.forward
    if not getattr(fwd, "_glm_dcp", False):
        def forward(self, *args, **kwargs):
            _st["draft"] = _st.get("draft", 0) + 1
            _slots.clear()
            try:
                return fwd(self, *args, **kwargs)
            finally:
                _st["draft"] -= 1
                _slots.clear()

        forward._glm_dcp = True
        mtp.DeepseekV32MTP.forward = forward
    cls = rocm.DeepseekV32MLAAttention
    orig = cls._fused_attention
    if getattr(orig, "_glm_dcp", False):
        return
    inner = getattr(orig, "__wrapped__", None)

    def _fused_attention(self, positions, q_c, kv_c, k_pe, index_k, index_weights, output):
        if self.impl.dcp_world_size > 1:
            return _fused_attention_dcp(self, positions, q_c, kv_c, k_pe, index_k, index_weights, output)
        return (inner or orig)(self, positions, q_c, kv_c, k_pe, index_k, index_weights, output)

    # keep vLLM's eager-break wrapper around the whole call (it decorates the original)
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    wrapped = eager_break_during_capture(_fused_attention) if inner is not None else _fused_attention
    wrapped._glm_dcp = True
    cls._fused_attention = wrapped
