"""GLM53F_KDA_FUSE=1 (with GLM53F_KDA=1): the KDA prefill's short conv fused into the chunk prologue (outputs and
conv cache bitwise against vLLM's fused path).

GLM's `_forward` runs `causal_conv1d_fn` over the non-spec rows (the plugin's conv with GLM53F_CONV), splits q|k|v
and calls `chunk_kda_with_fused_gate` (the plugin's KDA hook). This patch rewrites `_forward`'s source at two exact
places: when the fused path applies (prefill rows, no conv bias, no prefix-cache checkpoint, the default chunk
backend) it skips the conv and splits the raw projection; just before the chunk call it arms `ARMED` with the conv
weight, cache, prefill slots and flags, which the KDA hook takes to run kernels/kprol.py's prologue with the conv
inside, then vLLM's `fused_kda_chunk`. A mixed step's decode rows are untouched (GLM53F_KDA_DEC convolves them).
"""

import os
MOD = "vllm.models.glm5next.common.kda"
ARMED = []
_W32 = {}

# (old, new) per edit; an edit lists its variants, one per vLLM version, the first that matches is used
_EDITS = [
    [("    if attn_metadata_narrowed.num_prefills > 0:\n        assert qkv_ns is not None\n"
      "        qkv_ns = causal_conv1d_fn(",
      "    _g53c = _glm53f_conv_ok(self, attn_metadata_narrowed, conv_bias, qkv_ns)\n"
      "    if _g53c:\n"
      "        q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)\n"
      "    elif attn_metadata_narrowed.num_prefills > 0:\n        assert qkv_ns is not None\n"
      "        qkv_ns = causal_conv1d_fn("),
     # vLLM 0.35: the conv moved into self._prefill_conv; FlashInfer's fused decode rows (CUDA) keep GLM's conv
     ("    if attn_metadata_narrowed.num_prefills > 0:\n        assert qkv_ns is not None\n"
      "        assert conv_cache_indices is not None\n        q_ns, k_ns, v_ns = self._prefill_conv(",
      "    _g53c = not num_fused_decodes and _glm53f_conv_ok(self, attn_metadata_narrowed, conv_bias, qkv_ns)\n"
      "    if _g53c:\n"
      "        q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)\n"
      "    elif attn_metadata_narrowed.num_prefills > 0:\n        assert qkv_ns is not None\n"
      "        assert conv_cache_indices is not None\n        q_ns, k_ns, v_ns = self._prefill_conv(")],
    [("checkpoint = attn_metadata_narrowed.checkpoint",
      "checkpoint = attn_metadata_narrowed.checkpoint\n"
      "{ind}_glm53f_arm(_g53c, conv_weights, conv_state, prefill_state_indices, prefill_has_initial_state)")],
]


def _conv_ok(layer, md, conv_bias, qkv):
    # the prologue reads the conv cache channel-dense (vLLM's default SD layout); a DS cache stays on GLM's conv
    return (md.num_prefills > 0 and conv_bias is None and qkv is not None and md.checkpoint is None
            and getattr(layer, "kda_prefill_backend", "triton") == "triton"
            and not getattr(layer, "_conv_state_dim_first", False))


def _arm(on, conv_weights, conv_state, state_idx, has_init):
    ARMED.clear()
    if on:
        k = (conv_weights.data_ptr(), tuple(conv_weights.shape))
        w = _W32.get(k)
        if w is None:                                 # [3 LP, 4] bf16 -> [3, 4, LP] fp32, once per layer
            lp = conv_weights.shape[0] // 3
            w = _W32[k] = conv_weights.float().view(3, lp, 4).permute(0, 2, 1).contiguous()
        ARMED.append((w, conv_state, state_idx, has_init, conv_weights))   # bf16 weights: GLM53F_KDA_CHECK


def take():
    if not ARMED:
        return None
    a = ARMED.pop()
    return a


def _patched_source(log):
    import importlib
    import inspect
    import textwrap

    m = importlib.import_module(MOD)
    f = m.Glm5NextLinearAttention._forward
    src = getattr(f, "_glm53f_src", None) or textwrap.dedent(inspect.getsource(f))   # another rewrite first
    for variants in _EDITS:
        hit = [(o, n) for o, n in variants if src.count(o) == 1]
        if not hit:
            log.error("glm53flash: KDA conv fusion: no single match for %r in GLM's _forward",
                      [o[:60] for o, _ in variants])
            return None
        old, new = hit[0]
        if "{ind}" in new:
            i = src.index(old)
            line0 = src.rfind("\n", 0, i) + 1
            new = new.format(ind=src[line0:i])
        src = src.replace(old, new, 1)
    return src


def check_internals(log) -> bool:
    try:
        ok = _patched_source(log) is not None
        if ok:
            import shutil
            if not shutil.which("hipcc"):
                import glob
                ok = bool(glob.glob("/opt/rocm*/bin/hipcc"))
                if not ok:
                    log.error("glm53flash: KDA conv fusion needs hipcc to build its prologue")
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KDA conv fusion internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    if getattr(A._forward, "_glm53f_fuse", False):
        return
    src = _patched_source(log)
    g = m.__dict__
    g["_glm53f_conv_ok"], g["_glm53f_arm"] = _conv_ok, _arm
    loc = {}
    exec(compile(src, f"<glm53flash kda_fuse: {MOD}._forward>", "exec"), g, loc)
    fn = loc["_forward"]
    fn._glm53f_src = src
    fn._glm53f_fuse = True
    fn._glm53f = getattr(A._forward, "_glm53f", False)
    A._forward = fn
    log.info("glm53flash: KDA prefill conv fused into the chunk prologue")
