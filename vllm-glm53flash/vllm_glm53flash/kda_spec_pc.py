"""GLM53F_KDA_SPEC with prefix caching: vLLM's block-boundary state copies done with kda_spec.py's draft replay.

With prefix caching vLLM keeps the KDA states in "align" mode (V2 runner, `vllm.v1.worker.mamba_utils`
MambaSpecDecodeGPUContext): a request's running state sits in the slot of its current block, its verify slots are
the next blocks' slots, and two copies move states between blocks:
- before a step (`run_fused_precopy`): when the running block changes, slot `src_col + num_accepted - 1` -> the new
  block (then num_accepted = 1);
- after a step (`run_fused_postprocess_align`): when the accepted tokens cross a block boundary, the slot of the
  token at the boundary (`src + bias`) -> the completed block (the prefix-cache entry), or into the running slot.
vLLM's kernel stores the state after every verify token, so those slots hold states. kda_spec.py stores only the
state after token 0 (slot 0) and the drafts' inputs, which it replays at the next step; under prefix caching the
inputs go into the page padding after the state (kda_spec.raw_off). Here:
- precopy: vLLM's copy (conv states right; the state it copies from a draft slot is stale), then `_fix` writes the
  destination's state as slot 0's state with drafts 1 .. bias replayed;
- postprocess: `_fix` first does every temporal copy with the replay (it reads num_accepted before vLLM resets it),
  then vLLM's kernel with its temporal copies skipped (conv states, the num_accepted reset).
The replay is kda_spec.py's arithmetic, then the state is rounded to the cache dtype (vLLM's kernel stores each
token's state in it too). Both run every step and exit per request unless a boundary is crossed (no host sync).

PC["on"]: the server has prefix caching (recorded at the KDA layers' construction); PC["ok"]: the wrappers are
installed. kda_spec.raw_off sends verify steps to vLLM's kernel when "on" but not "ok".
"""

import inspect

import torch
import triton
import triton.language as tl

MOD_U = "vllm.v1.worker.mamba_utils"
MOD_K = "vllm.models.glm5next.common.kda"
PC = {"on": False, "ok": False, "cfg": None}
LAYERS = []      # the KDA layers (their conv / state caches: kda_spec.raw_off)
_T = {}          # the KDA state table, built with vLLM's (first real forward)
stats = {"tables": 0}


@triton.jit(do_not_specialize=["num_reqs"])
def _fix(idx_map, a0, a1, a2, num_reqs, t_base, t_stride, t_group, t_alog, t_gbias, bt_ptrs, bt_stride, R0, LB,
         MODE: tl.constexpr, HAS_MAP: tl.constexpr, B: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
         BV: tl.constexpr, BF16: tl.constexpr):
    """grid (num_reqs, layers x K / BV). MODE 0 (after vLLM's precopy): a0 = new running column, a1 = previous
    column, a2 = num_accepted - 1. MODE 1 (before vLLM's postprocess): a0 = num_accepted, a1 = running column,
    a2 = computed tokens after the step."""
    b = tl.program_id(0)
    if b >= num_reqs:
        return
    req = b
    if HAS_MAP:
        req = tl.load(idx_map + b).to(tl.int32)
        if req < 0:
            return
    if MODE == 0:
        dst = tl.load(a0 + req).to(tl.int64)
        src = tl.load(a1 + req).to(tl.int64)
        bias = tl.load(a2 + req).to(tl.int64)
        if src < 0 or src == dst or bias <= 0:
            return
    else:
        nacc = tl.load(a0 + req).to(tl.int64)
        src = tl.load(a1 + req).to(tl.int64)
        newc = tl.load(a2 + req).to(tl.int64)
        running = newc - nacc + 1
        aligned = (newc // B) * B
        if aligned < running:
            return
        bias = aligned - running
        dst = aligned // B - 1
        if src == dst and bias == 0:
            return
    layer = tl.program_id(1) // (K // BV)
    i_v = tl.program_id(1) % (K // BV)
    stride = tl.load(t_stride + layer)                       # state elements per slot (page)
    grp = tl.load(t_group + layer)
    row = tl.load(bt_ptrs + grp).to(tl.pointer_type(tl.int32)) + req.to(tl.int64) * bt_stride
    s_blk = tl.load(row + src).to(tl.int64)
    d_blk = tl.load(row + dst).to(tl.int64)
    if BF16:
        h = tl.load(t_base + layer).to(tl.pointer_type(tl.bfloat16))
        a_slot = stride
    else:
        h = tl.load(t_base + layer).to(tl.pointer_type(tl.float32))
        a_slot = 2 * stride
    ha = tl.load(t_base + layer).to(tl.pointer_type(tl.bfloat16)) + R0
    alog = tl.load(t_alog + layer).to(tl.pointer_type(tl.float32))
    gbias = tl.load(t_gbias + layer).to(tl.pointer_type(tl.float32))
    r = tl.arange(0, K)
    rv0 = i_v * BV + tl.arange(0, BV)
    o_kgb = K + i_v * (2 * K + 1)
    for i_h in range(0, H):
        A = tl.exp(tl.load(alog + i_h))
        gb = tl.load(gbias + i_h * K + r)
        p_rows = i_h * K * K + rv0[:, None] * K + r[None, :]
        b_h = tl.load(h + s_blk * stride + p_rows).to(tl.float32)
        o_a = i_h * (K + (K // BV) * (2 * K + 1))
        for j in range(1, bias + 1):                         # drafts 1 .. bias, as kda_spec.py's replay
            pa = ha + tl.load(row + src + j).to(tl.int64) * a_slot + o_a
            b_v = tl.load(pa + rv0).to(tl.float32)
            b_k = tl.load(pa + o_kgb + r).to(tl.float32)
            b_g = tl.load(pa + o_kgb + K + r).to(tl.float32)
            b_b = tl.load(pa + o_kgb + 2 * K).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_g = LB / (1.0 + tl.exp(-(A * (b_g + gb))))
            b_h *= tl.exp(b_g[None, :])
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= tl.sigmoid(b_b)
            b_h += b_v[:, None] * b_k[None, :]
        tl.store(h + d_blk * stride + p_rows, b_h.to(h.dtype.element_ty))


def _build(ctx, kv_cache_config, forward_context, copy_funcs, log):
    """The KDA state tensors in vLLM's own walk (_populate_metadata): per temporal state its base, slot stride, mamba
    group and the layer's gate parameters (fp32 copies kept here)."""
    mu = __import__(MOD_U, fromlist=["x"])
    A = __import__(MOD_K, fromlist=["x"]).Glm5NextLinearAttention
    from . import kda_spec

    rows, keep, why = [], [], None
    for g_local, gid in enumerate(ctx.mamba_group_ids):
        group = kv_cache_config.kv_cache_groups[gid]
        for name in group.layer_names:
            layer = forward_context[name]
            funcs = mu._get_mamba_gpu_state_copy_funcs(mu._get_mamba_spec_for_layer(group, name), layer, copy_funcs)
            for i, f in enumerate(funcs):
                if f is mu.get_conv_copy_spec:
                    continue
                st = layer.kv_cache[i]
                if not isinstance(layer, A) or getattr(layer, "kda_lower_bound", None) is None:
                    why = f"{name}: not a GLM KDA layer with a bounded gate"
                    continue
                r0 = kda_spec.raw_off(st, st.shape[1], 64 if kda_spec.VER == 3 else kda_spec.BV)
                a = layer.A_log.detach().float().reshape(-1).contiguous()
                gb = layer.dt_bias.detach().float().reshape(-1).contiguous()
                keep += [a, gb]
                rows.append((st.data_ptr(), st.stride(0), g_local, a.data_ptr(), gb.data_ptr(), st.shape[1], r0,
                             st.dtype, float(layer.kda_lower_bound)))
    if why is None and not rows:
        why = "no KDA states"
    if why is None and len({x[5:] for x in rows}) != 1:
        why = f"KDA states differ in heads / offset / dtype / lower bound: {sorted({x[5:] for x in rows})}"
    if why is None and rows[0][6] is None:
        why = "no room for the draft inputs"
    if why is not None:
        log.error("glm53flash: KDA spec with prefix caching: %s; block-boundary copies NOT fixed (accuracy!)", why)
        return
    dev = ctx.block_table_ptrs.device
    i64 = lambda col: torch.tensor([x[col] for x in rows], dtype=torch.int64, device=dev)  # noqa: E731
    _T.update(n=len(rows), base=i64(0), stride=i64(1), group=i64(2).to(torch.int32), alog=i64(3), gbias=i64(4),
              H=rows[0][5], r0=rows[0][6], bf16=rows[0][7] == torch.bfloat16, lb=rows[0][8], keep=keep)
    stats["tables"] += 1
    log.info("glm53flash: KDA spec with prefix caching: %d KDA states, %d heads, draft inputs at +%d bf16, block %d",
             len(rows), rows[0][5], rows[0][6], ctx.block_size)


def conv_of(state):
    """the conv state cache of the KDA layer whose state cache is `state` (None if not found)"""
    for layer in LAYERS:
        kv = getattr(layer, "kv_cache", None)
        if kv and isinstance(kv[0], (list, tuple)):
            kv = kv[0]
        if kv and len(kv) > 1 and kv[1].data_ptr() == state.data_ptr():
            return kv[0]
    return None


def _launch(ctx, mode, num_reqs, a0, a1, a2, idx_mapping):
    _fix[(num_reqs, _T["n"] * 2)](
        idx_mapping if idx_mapping is not None else a0, a0, a1, a2, num_reqs, _T["base"], _T["stride"], _T["group"],
        _T["alog"], _T["gbias"], ctx.block_table_ptrs, ctx.block_table_stride_req, _T["r0"], _T["lb"], MODE=mode,
        HAS_MAP=idx_mapping is not None, B=ctx.block_size, H=_T["H"], K=128, BV=64, BF16=_T["bf16"], num_warps=4)


_POST_SRC = ("accepted_snapshot.copy_(num_accepted_tokens_gpu)", "PRECOMPUTED_NEW_COMPUTED=True",
             "SKIP_TEMPORAL_STATE_COPY=self.replayssm is not None")


def check_internals(log) -> bool:
    try:
        mu = __import__(MOD_U, fromlist=["x"])
        C = mu.MambaSpecDecodeGPUContext
        ok = all(s in inspect.getsource(C.run_fused_postprocess_align) for s in _POST_SRC)
        ok = ok and tuple(inspect.signature(C.run_fused_precopy).parameters) == (
            "self", "num_reqs", "state_idx_gpu", "src_col_gpu", "token_bias_gpu", "idx_mapping")
        ok = ok and tuple(inspect.signature(C._populate_metadata).parameters) == (
            "self", "kv_cache_config", "forward_context", "mamba_state_copy_funcs", "block_tables",
            "aligned_index_block_tables")
        ok = ok and "SKIP_TEMPORAL_STATE_COPY" in inspect.signature(mu.postprocess_mamba_fused_kernel.fn).parameters
        if not ok:
            log.error("glm53flash: vLLM's mamba align-mode copies changed")
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: mamba align-mode internals: %s", e)
        return False


def install(log) -> None:
    A = __import__(MOD_K, fromlist=["x"]).Glm5NextLinearAttention
    if getattr(A.__init__, "_glm53f", False):
        return
    a_init = A.__init__

    def __init__(self, config, vllm_config, *args, **kwargs):
        a_init(self, config, vllm_config, *args, **kwargs)
        PC["on"] = bool(vllm_config.cache_config.enable_prefix_caching)
        PC["cfg"] = vllm_config
        LAYERS.append(self)

    __init__._glm53f = True
    A.__init__ = __init__
    if not check_internals(log):
        return                                   # PC["ok"] stays False: verify steps on vLLM's kernel with caching
    mu = __import__(MOD_U, fromlist=["x"])
    C = mu.MambaSpecDecodeGPUContext
    populate, precopy, post = C._populate_metadata, C.run_fused_precopy, C.run_fused_postprocess_align

    def _populate_metadata(self, kv_cache_config, forward_context, mamba_state_copy_funcs, block_tables,
                           aligned_index_block_tables):
        populate(self, kv_cache_config, forward_context, mamba_state_copy_funcs, block_tables,
                 aligned_index_block_tables)
        if self.replayssm is None:
            _build(self, kv_cache_config, forward_context, mamba_state_copy_funcs, log)

    def run_fused_precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping):
        precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping)
        if num_reqs and self.is_initialized and _T.get("n"):
            _launch(self, 0, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping)

    def run_fused_postprocess_align(self, num_reqs, num_accepted_tokens_gpu, state_idx_gpu,
                                    new_num_computed_tokens_gpu, idx_mapping):
        if num_reqs == 0 or not self.is_initialized or not _T.get("n") or self.replayssm is not None:
            return post(self, num_reqs, num_accepted_tokens_gpu, state_idx_gpu, new_num_computed_tokens_gpu,
                        idx_mapping)
        _launch(self, 1, num_reqs, num_accepted_tokens_gpu, state_idx_gpu, new_num_computed_tokens_gpu, idx_mapping)
        # vLLM's body (checked in check_internals) with the temporal copies skipped: done above
        accepted_snapshot = self.num_accepted_tokens_snapshot
        accepted_snapshot.copy_(num_accepted_tokens_gpu)
        mu.postprocess_mamba_fused_kernel[(num_reqs, self.num_states, mu._TEMPORAL_TILES)](
            accepted_snapshot, state_idx_gpu, None, new_num_computed_tokens_gpu, None, self.block_table_ptrs,
            self.block_table_stride_req, self.state_base_addrs, self.state_block_strides, self.state_elem_sizes,
            self.state_inner_sizes, self.state_conv_widths, self.state_group_indices, self.state_dim_row_count,
            self.state_dim_row_stride, num_accepted_tokens_gpu, idx_mapping, num_reqs, block_size=self.block_size,
            COPY_BLOCK_SIZE=1024, CONV_STATE_DIM_FIRST=mu.is_conv_state_dim_first(), HAS_IDX_MAPPING=True,
            PRECOMPUTED_NEW_COMPUTED=True, SKIP_TEMPORAL_STATE_COPY=True, TEMPORAL_TILES=mu._TEMPORAL_TILES)

    for f, name in ((_populate_metadata, "_populate_metadata"), (run_fused_precopy, "run_fused_precopy"),
                    (run_fused_postprocess_align, "run_fused_postprocess_align")):
        f._glm53f = True
        setattr(C, name, f)
    PC["ok"] = True
    log.info("glm53flash: KDA spec: vLLM's align-mode state copies with the draft replay (used with prefix caching)")
