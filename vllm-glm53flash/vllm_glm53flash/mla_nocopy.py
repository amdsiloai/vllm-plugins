"""GLM53F_MLA_NOCOPY=1: no copy of the absorbed MLA query in the ROCm sparse MLA backend.

GLM's MLA has no RoPE part in the attention query (qk_rope_head_dim 0). vLLM's absorb already writes the query
token-major and contiguous for that case ("a NoPE model then needs no concat at all"), but
`ROCMAiterMLASparseImpl.forward_mqa` still copies it into its `q_concat_buffer` (`q.copy_(ql_nope)`): [T, 64, 512] bf16,
1 GB read + 1 GB written per MLA layer of a 16k-row step. This rewrites that branch to use
the query itself when it is contiguous (the same bytes: results bitwise unchanged).
"""

MOD = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
OLD = "if q_pe.shape[-1] == 0:\n{ind}    q.copy_(ql_nope)"
NEW = ("if q_pe.shape[-1] == 0 and ql_nope.is_contiguous():\n{ind}    q = ql_nope\n"
       "{ind}elif q_pe.shape[-1] == 0:\n{ind}    q.copy_(ql_nope)")


def _patched_source(log):
    import importlib
    import inspect
    import re
    import textwrap

    m = importlib.import_module(MOD)
    src = textwrap.dedent(inspect.getsource(m.ROCMAiterMLASparseImpl.forward_mqa))
    hits = re.findall(r"\n( *)if q_pe\.shape\[-1\] == 0:\n\1    q\.copy_\(ql_nope\)\n", src)
    if len(hits) != 1 or "super()" in src or not src.startswith("def forward_mqa("):
        log.error("glm53flash: MLA no-copy: GLM's sparse MLA forward_mqa changed (%d matches)", len(hits))
        return None
    ind = hits[0]
    return src.replace(OLD.format(ind=ind), NEW.format(ind=ind), 1)


def check_internals(log) -> bool:
    try:
        return _patched_source(log) is not None
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MLA no-copy internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    C = m.ROCMAiterMLASparseImpl
    if getattr(C.forward_mqa, "_glm53f", False):
        return
    src = _patched_source(log)
    loc = {}
    exec(compile(src, f"<glm53flash mla_nocopy: {MOD}.forward_mqa>", "exec"), m.__dict__, loc)
    fn = loc["forward_mqa"]
    fn._glm53f = True
    C.forward_mqa = fn
    log.info("glm53flash: MLA query used in place (no copy into q_concat_buffer)")
