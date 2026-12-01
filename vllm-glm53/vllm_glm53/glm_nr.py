"""vLLM's `fused_norm_rope` (deepseek_v32 common kernels) for the DCP decode attention, with q_c's 1 x 128 FP8 group
quant folded into the q RMS-norm program: q_b's input then needs no quant launch of its own (the wide q_b over all
heads and the indexer's wq_b take the quantized rows; glm_declin.set_prequant). Only the configuration this path
runs: a plain fp8 MLA cache (per-tensor scale), the indexer K cache through vLLM's own writer, no PCP outputs; any
other call goes to vLLM's function. The helpers (RMS norm, cos / sin, the indexer cache write) are vLLM's.

Quant rule as vLLM's dynamic per-group quant: scale = max(amax, 1e-10) / 448 per 128 values, q = x / scale saturated.
"""

_k = {}


def _kernel():
    if "k" in _k:
        return _k["k"]
    import triton
    import triton.language as tl
    from vllm.models.deepseek_v32.common import kernels as vk

    _rms_norm, _get_cos_sin, _fp8_quant_and_cache_write = vk._rms_norm, vk._get_cos_sin, vk._fp8_quant_and_cache_write

    @triton.jit
    def _norm_rope_q8(
        pos_ptr,
        q_c_ptr, q_c_stride, q_w_ptr, q_eps, q_out_ptr, q_out_stride, q8_ptr, q8_stride, qs_ptr, qs_stride,
        Q_DIM: tl.constexpr, Q_GROUPS: tl.constexpr,
        kv_ptr, kv_stride, kv_w_ptr, kv_eps, KV_DIM: tl.constexpr,
        kpe_ptr, kpe_stride, kpe_cs_ptr, kpe_cs_stride, KPE_HALF: tl.constexpr,
        ik_ptr, ik_stride, ik_w_ptr, ik_b_ptr, ik_eps, IK_DIM: tl.constexpr, IK_BLOCK: tl.constexpr,
        ik_cs_ptr, ik_cs_stride, IK_HALF: tl.constexpr,
        slot_ptr,
        idx_cache_ptr, idx_cache_scale_ptr, idx_cache_block_size, idx_cache_stride,
        IDX_SHUFFLE: tl.constexpr, IDX_BLOCK_TILE: tl.constexpr, IDX_HEAD_TILE: tl.constexpr, IDX_MX: tl.constexpr,
        mla_cache_ptr, mla_block_stride, mla_entry_stride, MLA_BLOCK: tl.constexpr, SKIP_MLA_SCALE: tl.constexpr,
        mla_scale_ptr,
        topk_ptr, topk_stride, TOPK: tl.constexpr, TOPK_BLOCK: tl.constexpr,
        HAS_INDEXER: tl.constexpr, INDEX_ROPE_INTERLEAVE: tl.constexpr, FP8_MAX: tl.constexpr,
        USE_FNUZ: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1)
        fp8 = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
        if pid == 3:
            if not HAS_INDEXER:
                return
            for i in range(0, TOPK, TOPK_BLOCK):
                off = i + tl.arange(0, TOPK_BLOCK)
                tl.store(topk_ptr + tok * topk_stride + off, -1, mask=off < TOPK)
            return
        if pid == 2:
            # q RMS norm (every row, as vLLM's), its bf16 rows and the 1 x 128 quantized rows + scales
            qb = tl.arange(0, Q_DIM)
            q = tl.load(q_c_ptr + tok * q_c_stride + qb)
            q = _rms_norm(q, tl.load(q_w_ptr + qb), q_eps, Q_DIM)
            qbf = q.to(q_out_ptr.dtype.element_ty)
            tl.store(q_out_ptr + tok * q_out_stride + qb, qbf)
            g = tl.reshape(qbf.to(tl.float32), (Q_GROUPS, 128))
            sc = tl.maximum(tl.max(tl.abs(g), axis=1), 1e-10) / FP8_MAX
            v = tl.clamp(g * (1.0 / sc)[:, None], -FP8_MAX, FP8_MAX).to(fp8)
            tl.store(q8_ptr + tok * q8_stride + qb, tl.reshape(v, (Q_DIM,)))
            tl.store(qs_ptr + tok * qs_stride + tl.arange(0, Q_GROUPS), sc)
            return
        if tl.load(slot_ptr + tok) < 0:
            # padding, or (DCP) a token whose KV slot another rank owns
            return
        if pid == 1:
            # KV RMS norm + RoPE (interleaved) -> the fp8 MLA cache
            kb = tl.arange(0, KV_DIM)
            kv = _rms_norm(tl.load(kv_ptr + tok * kv_stride + kb), tl.load(kv_w_ptr + kb), kv_eps, KV_DIM)
            pos = tl.load(pos_ptr + tok)
            cos, sin = _get_cos_sin(kpe_cs_ptr, kpe_cs_stride, pos, KPE_HALF)
            d = tl.arange(0, KPE_HALF)
            x1 = tl.load(kpe_ptr + tok * kpe_stride + d * 2).to(tl.float32)
            x2 = tl.load(kpe_ptr + tok * kpe_stride + d * 2 + 1).to(tl.float32)
            r1 = x1 * cos - x2 * sin
            r2 = x2 * cos + x1 * sin
            slot = tl.load(slot_ptr + tok)
            dst = mla_cache_ptr + (slot // MLA_BLOCK) * mla_block_stride + (slot % MLA_BLOCK) * mla_entry_stride
            scale = 1.0
            if not SKIP_MLA_SCALE:
                scale = tl.load(mla_scale_ptr)
                tl.store(dst + kb, (kv.to(tl.float32) / scale).to(fp8))
            else:
                tl.store(dst + kb, kv.to(tl.float32).to(fp8))
            tl.store(dst + KV_DIM + d * 2, (r1 / scale).to(fp8))
            tl.store(dst + KV_DIM + d * 2 + 1, (r2 / scale).to(fp8))
        elif pid == 0:
            if not HAS_INDEXER:
                return
            # index K LayerNorm + RoPE + fp8 quant -> the indexer K cache (vLLM's writer)
            ib = tl.arange(0, IK_BLOCK)
            im = ib < IK_DIM
            x = tl.load(ik_ptr + tok * ik_stride + ib, mask=im, other=0.0).to(tl.float32)
            w = tl.load(ik_w_ptr + ib, mask=im).to(tl.float32)
            b = tl.load(ik_b_ptr + ib, mask=im).to(tl.float32)
            mean = tl.sum(x, axis=0) / IK_DIM
            diff = tl.where(im, x - mean, 0.0)
            rstd = tl.rsqrt(tl.sum(diff * diff, axis=0) / IK_DIM + ik_eps)
            normed = (x - mean) * rstd * w + b
            pos = tl.load(pos_ptr + tok)
            in_rope = ib < 2 * IK_HALF
            if INDEX_ROPE_INTERLEAVE:
                ci = ib // 2
                po = tl.where(in_rope, ib ^ 1, ib)
                sign = tl.where(ib % 2 == 0, -1.0, 1.0)
            else:
                ci = ib % IK_HALF
                po = tl.where(in_rope, ib ^ IK_HALF, ib)
                sign = tl.where(ib < IK_HALF, -1.0, 1.0)
            cf = tl.load(ik_cs_ptr + pos * ik_cs_stride + ci, mask=in_rope, other=1.0).to(tl.float32)
            sf = tl.load(ik_cs_ptr + pos * ik_cs_stride + IK_HALF + ci, mask=in_rope, other=0.0).to(tl.float32)
            xp = tl.load(ik_ptr + tok * ik_stride + po, mask=im, other=0.0).to(tl.float32)
            wp = tl.load(ik_w_ptr + po, mask=im).to(tl.float32)
            bp = tl.load(ik_b_ptr + po, mask=im).to(tl.float32)
            normp = (xp - mean) * rstd * wp + bp
            res = tl.where(in_rope, normed * cf + sign * normp * sf, normed)
            if idx_cache_ptr is not None:
                _fp8_quant_and_cache_write(res, im, tl.load(slot_ptr + tok), idx_cache_ptr, idx_cache_scale_ptr,
                                           idx_cache_block_size, idx_cache_stride, ib, IK_DIM, IDX_SHUFFLE,
                                           IDX_BLOCK_TILE, IDX_HEAD_TILE, IDX_MX, FP8_MAX, USE_FNUZ)

    _k["k"] = _norm_rope_q8
    return _norm_rope_q8


def supported(q_c, kv_c, mla_kv_cache, mla_kv_cache_dtype, slot_mapping):
    """the configuration this copy covers"""
    import torch

    return (mla_kv_cache is not None and slot_mapping is not None and mla_kv_cache_dtype in ("fp8", "fp8_e4m3")
            and q_c.dtype == torch.bfloat16 and q_c.shape[-1] % 128 == 0 and q_c.shape[-1] & (q_c.shape[-1] - 1) == 0
            and kv_c.shape[-1] & (kv_c.shape[-1] - 1) == 0 and q_c.stride(1) == 1)


def fused_norm_rope_q8(positions, q_c, q_rms_norm_w, q_rms_eps, kv_c, kv_rms_norm_w, kv_rms_eps, k_pe,
                       k_rope_cos_sin_cache, index_k, index_k_layer_norm_w, index_k_layer_norm_bias,
                       index_k_layer_norm_eps, index_k_rope_cos_sin_cache, topk_indices_buffer, slot_mapping,
                       indexer_k_cache, indexer_cache_shuffled, mla_kv_cache, mla_k_scale, has_indexer,
                       index_rope_interleave, skip_scale):
    """as vLLM's fused_norm_rope for this configuration (callers check supported()) -> (q_c_out bf16, q8 fp8 [T, Q],
    qs fp32 [T, Q / 128])"""
    import torch
    from vllm.models.deepseek_v32.common import kernels as vk
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    T, Q = q_c.shape
    dev = q_c.device
    q_out = torch.empty((T, Q), dtype=q_c.dtype, device=dev)
    q8 = torch.empty((T, Q), dtype=vk._FP8_DTYPE, device=dev)
    qs = torch.empty((T, Q // 128), dtype=torch.float32, device=dev)
    if not has_indexer:
        indexer_k_cache = None
        index_k = vk._dummy((1, 1), q_c.dtype, dev)
        index_k_layer_norm_w = vk._dummy((1,), torch.float32, dev)
        index_k_layer_norm_bias = vk._dummy((1,), torch.float32, dev)
        index_k_rope_cos_sin_cache = k_rope_cos_sin_cache
    if indexer_k_cache is not None:
        mx = mqa_logits_use_mx_scales()
        idx_scale = indexer_k_cache.view(torch.uint8).view(torch.int32 if mx else torch.float32)
        idx_bs, idx_stride = indexer_k_cache.shape[1], indexer_k_cache.stride(0)
        if indexer_k_cache.dtype == torch.uint8:
            indexer_k_cache = indexer_k_cache.view(vk._FP8_DTYPE)
        head_tile = vk._INDEXER_CACHE_HEAD_TILE_BYTES // indexer_k_cache.element_size()
    else:
        mx, idx_scale, idx_bs, idx_stride, head_tile = False, None, 1, 0, vk._INDEXER_CACHE_HEAD_TILE_BYTES
        indexer_cache_shuffled = False
    mla = mla_kv_cache.view(vk._FP8_DTYPE) if mla_kv_cache.dtype == torch.uint8 else mla_kv_cache
    if mla_k_scale is None:
        mla_k_scale = torch.ones(1, dtype=torch.float32, device=dev)
    ik_dim = index_k.shape[-1]
    _kernel()[(T, 4)](
        positions,
        q_c, q_c.stride(0), q_rms_norm_w, q_rms_eps, q_out, q_out.stride(0), q8, q8.stride(0), qs, qs.stride(0),
        Q, Q // 128,
        kv_c, kv_c.stride(0), kv_rms_norm_w, kv_rms_eps, kv_c.shape[-1],
        k_pe, k_pe.stride(0), k_rope_cos_sin_cache, k_rope_cos_sin_cache.stride(0), k_rope_cos_sin_cache.shape[-1] // 2,
        index_k, index_k.stride(0), index_k_layer_norm_w, index_k_layer_norm_bias, index_k_layer_norm_eps, ik_dim,
        triton_next_pow2(ik_dim), index_k_rope_cos_sin_cache, index_k_rope_cos_sin_cache.stride(0),
        index_k_rope_cos_sin_cache.shape[-1] // 2,
        slot_mapping,
        indexer_k_cache, idx_scale, idx_bs, idx_stride, indexer_cache_shuffled, vk._INDEXER_CACHE_BLOCK_TILE,
        head_tile, mx,
        mla, mla.stride(0), mla.stride(1), mla.shape[1], skip_scale, mla_k_scale,
        topk_indices_buffer, topk_indices_buffer.stride(0), topk_indices_buffer.shape[-1], 1024,
        has_indexer, index_rope_interleave, vk._FP8_MAX, vk._USE_FNUZ)
    return q_out, q8, qs


def triton_next_pow2(n):
    return 1 << (int(n) - 1).bit_length()
