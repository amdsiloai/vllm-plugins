"""GLM53F_MLAPOST=1: an MLA layer's decode attention + W_UV as one launch (mlamono/post.py built without o_proj): at a
pure decode step of 1..128 rows (GLM53F_MLAPOST_MAX) the sparse backend's `forward_mqa` only does the KV slot remap
(unless GLM53F_MLAMONO's indexer launch did it) and returns a placeholder; the layer's `_v_up_proj` then runs the launch
(split flash-decoding over the 2048 selected keys, combine, W_UV) straight into its output (v, [M, 8192] bf16). vLLM's
o_proj follows as before.

Eligible: bf16 latent KV cache (512, no rope part), 32 or 16 heads a rank (TP2 / TP4), top-2048, no DCP / sinks, W_UV a
bf16 [heads, 512, 256] (no fp8 / fp4 bmm, no LoRA). Graph safety as GLM53F_KDAMONO: a width is built at its first eager call,
a capture of an unseen width keeps vLLM's path; the placeholder flag is host state at capture time.

GLM53F_MLAPOST_CHECK=n: the first n eligible eager calls also run vLLM's attention + W_UV on the same inputs and log
the relative error of v.
"""

import os
import time

BACK = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
ATT = "vllm.model_executor.layers.attention.mla_attention"
_R = {"runner": None, "check": 0, "max": 128, "n": {}, "said": set()}


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        b = importlib.import_module(BACK)
        a = importlib.import_module(ATT)
        f = b.ROCMAiterMLASparseImpl.forward_mqa
        while hasattr(f, "__wrapped_mlm__"):
            f = f.__wrapped_mlm__
        params = tuple(p for p in inspect.signature(f).parameters if p != "self")
        if params != ("q", "kv_c_and_k_pe_cache", "attn_metadata", "layer"):
            log.error("glm53flash: MLAPOST: forward_mqa takes %s", params)
            return False
        src = inspect.getsource(a.MLAAttention.forward_impl)
        for s_ in ("attn_out, lse = self.impl.forward_mqa(", "self._v_up_proj(attn_out, out=mqa_output_slice)"):
            if s_ not in src:
                log.error("glm53flash: MLAPOST: MLAAttention.forward_impl changed (%r)", s_)
                return False
        from . import launch  # noqa: F401
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MLAPOST internals: %s", e)
        return False


def _count(key, log) -> None:
    n = _R["n"][key] = _R["n"].get(key, 0) + 1
    if n & (n - 1) == 0 and (n >= 64 or key.startswith("fallback")):
        log.info("glm53flash MLAPOST: calls %s", dict(sorted(_R["n"].items())))


def _no(layer, why, log):
    if why not in _R["said"]:
        _R["said"].add(why)
        log.warning("glm53flash MLAPOST: %s: vLLM's path (%s)", getattr(layer, "layer_name", "?"), why)
    return False


def _weights(impl, layer, log):
    st = getattr(layer, "_glm53f_post_w", None)
    if st is not None:
        return st
    import torch

    from .launch import PostWeights

    layer._glm53f_post_w = False
    w = getattr(layer, "W_UV", None)
    if not isinstance(w, torch.Tensor) or tuple(w.shape) not in ((32, 512, 256), (16, 512, 256)) or w.dtype != torch.bfloat16:
        return _no(layer, f"W_UV {getattr(w, 'shape', None)} {getattr(w, 'dtype', None)}", log)
    for flag in ("is_aiter_triton_fp4_bmm_enabled", "is_aiter_triton_fp8_bmm_enabled", "is_amx_bmm_enabled"):
        if getattr(layer, flag, False):
            return _no(layer, flag, log)
    if hasattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora") or getattr(layer, "W_UV_dcp", None) is not None:
        return _no(layer, "LoRA / DCP", log)
    if impl.dcp_world_size > 1 or getattr(impl, "sinks", None) is not None or impl.kv_lora_rank != 512 \
            or impl.qk_rope_head_dim != 0 or impl.kv_cache_dtype not in ("auto", "bfloat16"):
        return _no(layer, "DCP / sinks / rope / KV dtype", log)
    layer._glm53f_post_w = PostWeights.make(w.detach())
    log.info("glm53flash MLAPOST %s: attention + W_UV as one launch for 1..%d decode rows",
             getattr(layer, "layer_name", "?"), _R["max"])
    return layer._glm53f_post_w


def _runner(dev, heads=32):
    r = _R["runner"]
    if r is None:
        from .launch import PostMono

        r = _R["runner"] = PostMono(dev, oproj=False, heads=heads)
    assert r.heads == heads, (r.heads, heads)
    return r


def _remap(impl, md, n, rows_stride):
    """forward_mqa's KV slot remap, as vLLM runs it (skipped when the indexer launch wrote it)."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        fit_kpool_indices_to_aiter,
        triton_convert_req_index_to_global_index,
    )

    if impl.__dict__.pop("_glm53f_remapped", False):
        md.remapped_buf = impl.topk_indices_buffer
        md.remapped_epoch = impl.index_epoch
        return
    if impl.owns_indexer or md.remapped_epoch != impl.index_epoch or md.remapped_buf is not impl.topk_indices_buffer:
        topk = fit_kpool_indices_to_aiter(impl.topk_indices_buffer[:n], md.topk_tokens)
        triton_convert_req_index_to_global_index(md.req_id_per_token[:n], md.block_table, topk, md.paged_kv_indptr,
                                                 md.paged_kv_indices, BLOCK_SIZE=md.block_size,
                                                 BLOCK_STRIDE_ROWS=rows_stride, NUM_TOPK_TOKENS=md.topk_tokens)
        md.remapped_buf = impl.topk_indices_buffer
        md.remapped_epoch = impl.index_epoch


def install(log) -> None:
    import importlib

    import torch

    b = importlib.import_module(BACK)
    a = importlib.import_module(ATT)
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    _R["check"] = int(os.environ.get("GLM53F_MLAPOST_CHECK", "0"))
    _R["max"] = int(os.environ.get("GLM53F_MLAPOST_MAX", "128"))
    B = b.ROCMAiterMLASparseImpl
    orig_mqa = B.forward_mqa
    A = a.MLAAttention
    orig_vup = A._v_up_proj

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        ql = q[0] if isinstance(q, tuple) else q
        if isinstance(q, tuple) and q[1].shape[-1] != 0:
            return orig_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        n = ql.shape[0]
        md = attn_metadata
        if not (1 <= n <= _R["max"]) or ql.dim() != 3 or ql.shape[1] not in (16, 32) or ql.shape[2] != 512 \
                or ql.dtype != torch.bfloat16 or ql.stride(2) != 1 or ql.stride(1) % 8 or ql.stride(0) % 8 \
                or kv_c_and_k_pe_cache.dim() != 3 or kv_c_and_k_pe_cache.dtype != torch.bfloat16 \
                or getattr(md, "num_prefills", 1) != 0 or getattr(md, "topk_tokens", 0) != 2048 \
                or getattr(md, "num_decode_tokens", -1) != n or md.paged_kv_indices.dtype != torch.int32:
            _count("fallback_call", log)
            return orig_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        w = _weights(self, layer, log)
        if w is False:
            return orig_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        r = _runner(ql.device, ql.shape[1])
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and n not in r._kernels:
            _count(f"fallback_capture_{n}", log)
            return orig_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        rows, rs = flat_kv_row_view(kv_c_and_k_pe_cache, md.block_size)
        if _R["check"] > 0 and not capturing:
            _R["check"] -= 1
            self.__dict__.pop("_glm53f_remapped", None)  # the stock call below remaps on its own
            ref, _ = orig_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
            layer._glm53f_post_ref = ref
        else:
            _remap(self, md, n, rs)
        if not capturing and n not in r._kernels:
            t0 = time.perf_counter()
            r.scratch(n)
            r.kernel(n)
            torch.cuda.synchronize()
            log.info("glm53flash MLAPOST: width %d built in %.1f s", n, time.perf_counter() - t0)
        layer._glm53f_post = (ql, rows, md.paged_kv_indices, md.paged_kv_indptr[: n + 1], w, self.scale)
        _count("capture" if capturing else "eager", log)
        return torch.empty(n, ql.shape[1], 512, dtype=torch.bfloat16, device=ql.device), None

    forward_mqa.__wrapped_mlm__ = orig_mqa
    forward_mqa._glm53f = getattr(orig_mqa, "_glm53f", False)
    forward_mqa._glm53f_mlm = getattr(orig_mqa, "_glm53f_mlm", False)

    def _v_up_proj(self, x, out):
        st = self.__dict__.pop("_glm53f_post", None)
        if st is None:
            return orig_vup(self, x, out)
        ql, rows, kvind, indptr, w, scale = st
        o2 = out.view(out.shape[0], -1)
        ref = self.__dict__.pop("_glm53f_post_ref", None)
        if ref is not None:  # the check: vLLM's v on vLLM's attention output, then ours into `out`
            v_ref = torch.empty_like(o2)
            orig_vup(self, ref, v_ref)
            _runner(ql.device, ql.shape[1])(ql, rows, kvind, indptr, w, scale, o2)
            err = ((o2.float() - v_ref.float()).abs().max() / v_ref.float().abs().max().clamp_min(1e-30)).item()
            log.info("glm53flash MLAPOST check %s M=%d: v rel error vs vLLM %.2e, NaN %d",
                     getattr(self, "layer_name", "?"), o2.shape[0], err, int(torch.isnan(o2).sum()))
            return
        _runner(ql.device, ql.shape[1])(ql, rows, kvind, indptr, w, scale, o2)

    _v_up_proj._glm53f_mlp = True
    B.forward_mqa = forward_mqa
    A._v_up_proj = _v_up_proj
    log.info("glm53flash: MLA decode attention + W_UV as one launch for 1..%d rows (GLM53F_MLAPOST; check %d calls)",
             _R["max"], _R["check"])
