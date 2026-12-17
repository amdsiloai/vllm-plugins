"""GLM53F_KDA_OUT=1 (with GLM53F_KDA=1): the KDA chunked prefill writes straight into the layer's output buffer.

GLM's `_forward` leaves `ns_out` None on the Triton chunk backend ("the chunked prefill kernel cannot [write into the
layer output]") and copies the chunk output into `core_attn_out` afterwards: [T, 64, 128] bf16 per KDA layer (34
layers). The plugin's chunk path (kda.py: Kimi's kernels) takes an `out` tensor, so
this rewrites `_forward` to set `ns_out` to the output slice in a non-spec step when the rows match, and arms `OUT`
with it; the KDA hook takes it as `out` (and copies into it if it ever falls back to GLM's kernel). With `ns_out` set,
GLM skips its merge copy.
"""

MOD = "vllm.models.glm5next.common.kda"
OUT = []

_ANCHOR = "core_attn_out_non_spec, last_recurrent_state = (\n"
_NEXT = "chunk_kda_with_fused_gate("
_INSERT = ("if not use_spec and _glm53f_out_arm(core_attn_out, num_fused_decodes, num_actual_tokens, q_p):\n"
           "{ind}    ns_out = core_attn_out[:, num_fused_decodes:num_actual_tokens]\n{ind}")


def _out_arm(core_attn_out, nfd, nact, q_p):
    OUT.clear()
    dst = core_attn_out[:, nfd:nact]
    ok = (core_attn_out.dim() == 4 and q_p.dim() == 4 and dst.shape[1] == q_p.shape[1]
          and dst.shape[2:] == q_p.shape[2:] and dst.dtype == q_p.dtype and dst.is_contiguous())
    if ok:
        OUT.append(dst)
    return ok


def take():
    return OUT.pop() if OUT else None


def _patched_source(log):
    import importlib
    import inspect
    import textwrap

    m = importlib.import_module(MOD)
    f = m.Glm5NextLinearAttention._forward
    src = getattr(f, "_glm53f_src", None) or textwrap.dedent(inspect.getsource(f))   # another rewrite first
    hits = [i for i in range(len(src)) if src.startswith(_ANCHOR, i)]
    ok = [i for i in hits if src[i + len(_ANCHOR):].lstrip().startswith(_NEXT)]
    if len(ok) != 1 or "ns_out = None" not in src or "if ns_out is None:" not in src:
        log.error("glm53flash: KDA out: GLM's chunk call / merge copy changed (%d matches)", len(ok))
        return None
    i = ok[0]
    line0 = src.rfind("\n", 0, i) + 1
    ind = src[line0:i]
    return src[:i] + _INSERT.format(ind=ind) + src[i:]


def check_internals(log) -> bool:
    try:
        return _patched_source(log) is not None
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KDA out internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    if getattr(A._forward, "_glm53f_out", False):
        return
    src = _patched_source(log)
    g = m.__dict__
    g["_glm53f_out_arm"] = _out_arm
    loc = {}
    exec(compile(src, f"<glm53flash kda_out: {MOD}._forward>", "exec"), g, loc)
    fn = loc["_forward"]
    for k in ("_glm53f", "_glm53f_fuse"):
        if hasattr(A._forward, k):
            setattr(fn, k, getattr(A._forward, k))
    fn._glm53f_src = src
    fn._glm53f_out = True
    A._forward = fn
    log.info("glm53flash: KDA chunked prefill writes into the layer output (no merge copy)")
