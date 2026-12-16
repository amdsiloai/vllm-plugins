"""GLM53F_SPEC_SLICE=1: in a spec-decode mixed step, split the KDA layer's tokens by slicing instead of gathering when
the spec rows come first (no `index_select` gathers of q|k|v / g / beta and no `index_copy_` merges in the 34 KDA
layers).

GLM's `_forward` gathers the spec and non-spec tokens with `index_select` and merges the two outputs back with
`index_copy_`. When the step's spec requests are its first requests (vLLM orders decodes first), the spec tokens
are rows [0, s) and the non-spec ones [s, e): this patch then takes views (`[:s]`, `[s:e]`), lets the spec
recurrence write straight into the layer output (`spec_out`), and merges the non-spec output with one plain copy.
The order is read from the metadata's `spec_sequence_masks_cpu` (host, no sync). Other steps run GLM's code as is.

The patch rewrites `_forward`'s source at a few exact lines (checked: any mismatch installs nothing). The views
alias the projection: the spec conv update writes its output into rows [0, s) in place, which only the spec path
reads (GLM's comment: the downstream kernels read without mutating, and the pure-spec step aliases the same way).
"""

import os

MOD = "vllm.models.glm5next.common.kda"
stats = {"slice": 0, "gather": 0}

# (exact line content, replacement lines with the same leading indent)
_LINE_EDITS = [
    ("use_spec = spec_sequence_masks is not None and num_spec_decodes > 0",
     ["use_spec = spec_sequence_masks is not None and num_spec_decodes > 0",
      "_g53 = _glm53f_split(attn_metadata_narrowed) if use_spec else None"]),
    ("qkv_spec = qkv_proj_states.index_select(0, spec_token_indx)",
     ["qkv_spec = qkv_proj_states[:_g53[0]] if _g53 else qkv_proj_states.index_select(0, spec_token_indx)"]),
    ("g1_spec = g1.index_select(1, spec_token_indx)",
     ["g1_spec = g1[:, :_g53[0]] if _g53 else g1.index_select(1, spec_token_indx)"]),
    ("beta_spec = beta.index_select(1, spec_token_indx)",
     ["beta_spec = beta[:, :_g53[0]] if _g53 else beta.index_select(1, spec_token_indx)"]),
    ("qkv_ns = qkv_proj_states.index_select(0, non_spec_token_indx)",
     ["qkv_ns = qkv_proj_states[_g53[0]:_g53[1]] if _g53 else qkv_proj_states.index_select(0, non_spec_token_indx)"]),
    ("g1_ns = g1.index_select(1, non_spec_token_indx)",
     ["g1_ns = g1[:, _g53[0]:_g53[1]] if _g53 else g1.index_select(1, non_spec_token_indx)"]),
    ("beta_ns = beta.index_select(1, non_spec_token_indx)",
     ["beta_ns = beta[:, _g53[0]:_g53[1]] if _g53 else beta.index_select(1, non_spec_token_indx)"]),
    ("core_attn_out.index_copy_(1, spec_token_indx, core_attn_out_spec)",
     ["if not _g53:",
      "    core_attn_out.index_copy_(1, spec_token_indx, core_attn_out_spec)",
      "elif core_attn_out_spec.data_ptr() != core_attn_out.data_ptr():",
      "    core_attn_out[:, :_g53[0]].copy_(core_attn_out_spec)"]),
    ("core_attn_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)",
     ["if not _g53:",
      "    core_attn_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)",
      "else:",
      "    core_attn_out[:, _g53[0]:_g53[1]].copy_(core_attn_out_non_spec)"]),
]
_SPEC_OUT = ("        else None\n    )\n", "        else None\n    )\n    if spec_out is None and _g53:\n"
             "        spec_out = core_attn_out[0, :_g53[0]].unsqueeze(0)\n")
_SPEC_OUT_CTX = "    spec_out = (\n        core_attn_out[0, :num_actual_tokens].unsqueeze(0)\n" \
                "        if non_spec_token_indx is None or non_spec_token_indx.numel() == 0\n        else None\n    )\n"


def _split(md):
    """(s, e) when the step's spec requests are its first requests, else None (host data only)"""
    mask = md.spec_sequence_masks_cpu
    ns = md.non_spec_token_indx
    if mask is None or ns is None or ns.numel() == 0:
        stats["gather"] += 1
        return None
    k = int(mask.sum())
    if k == 0 or not bool(mask[:k].all()):
        stats["gather"] += 1
        return None
    s = int(md.num_spec_decode_tokens)
    e = s + ns.numel()
    if e > md.num_actual_tokens:
        stats["gather"] += 1
        return None
    stats["slice"] += 1
    n = stats["slice"] + stats["gather"]
    if n & (n - 1) == 0 and n >= 64:
        from vllm.logger import init_logger
        init_logger("vllm.glm53flash").info("glm53flash spec slice: steps x layers sliced %d, gathered %d", stats["slice"],
                                   stats["gather"])
    return (s, e)


def _patched_source(log):
    import importlib
    import inspect
    import textwrap

    m = importlib.import_module(MOD)
    f = m.Glm5NextLinearAttention._forward
    src = getattr(f, "_glm53f_src", None) or textwrap.dedent(inspect.getsource(f))   # another rewrite first
    lines = src.split("\n")
    for old, new in _LINE_EDITS:
        hits = [i for i, l in enumerate(lines) if l.strip() == old]
        if len(hits) != 1:
            log.error("glm53flash: spec slice: %d matches for %r in GLM's _forward", len(hits), old)
            return None
        i = hits[0]
        ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        lines[i:i + 1] = [ind + n for n in new]
    src = "\n".join(lines)
    if src.count(_SPEC_OUT_CTX) != 1:
        log.error("glm53flash: spec slice: GLM's spec_out block changed")
        return None
    src = src.replace(_SPEC_OUT_CTX, _SPEC_OUT_CTX.replace(*_SPEC_OUT), 1)
    if not src.lstrip().startswith("@eager_break_during_capture\ndef _forward("):
        log.error("glm53flash: spec slice: GLM's _forward header changed")
        return None
    return src


def check_internals(log) -> bool:
    try:
        return _patched_source(log) is not None
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: spec slice internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    if getattr(A._forward, "_glm53f", False):
        return
    src = _patched_source(log)
    g = m.__dict__
    g["_glm53f_split"] = _split
    loc = {}
    exec(compile(src, f"<glm53flash spec_slice: {MOD}._forward>", "exec"), g, loc)
    fn = loc["_forward"]
    fn._glm53f_src = src
    fn._glm53f = True
    A._forward = fn
    log.info("glm53flash: spec mixed steps split by slices when spec rows come first")
