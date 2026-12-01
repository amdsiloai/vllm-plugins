"""vllm-glm53: GLM-5.3 (amd/GLM-5.3-Quark-MXFP4-AttnFP8) kernels and runners for vLLM on MI355X (gfx950). Install and
run configs: ../README.md.

register() is the `vllm.general_plugins` entry point (every vLLM process runs it before the model is built):
1. the production stack's GLM_* defaults (STACK below: the one definition; explicit env wins;
   GLM_STACK=0 sets none, GLM_PLUGIN=0 disables everything: stock vLLM);
2. the toolchain check (our gfx950 kernels are assembled at first use with ROCm's clang + ld.lld) and the kernel
   cache (GLM_KERNEL_CACHE, default ~/.cache/vllm_glm53/kernels/<version>: not the package dir);
3. dsload (faster weight loading; DSLOAD=0 disables);
4. the model hooks (glm_vllm.register: the vLLM internals check, then the feature hooks; a feature whose
   internals changed is not installed, an error is logged).
"""

import os

__version__ = "0.0.0"          # setup.py writes the real one into _version.py at install
try:
    from ._version import __version__  # noqa: F401
except ImportError:
    pass

_registered = []        # once per process: the wheel and a checkout on PYTHONPATH both carry the entry point

# the production stack: prefill pipeline + data-parallel
# attention (GLM_PIPE / GLM_PIPE_SP / GLM_SP_DP), DCP attention (GLM_DCP / GLM_DCP_SP: inert unless
# --decode-context-parallel-size > 1; GLM_SP_GRAPH: its small steps' layer segments as CUDA graphs), our decode indexer / linears / W_UK-W_UV / MoE, our decode all-reduce + norm
# (TP8, <= 64 rows), tuned FP8 GEMM configs,
# static HIP queues. TP8 production adds GLM_DEC_MOE_MAX=16 GLM_MOE_GRAPH=1 (README).
STACK = {
    "GLM_PIPE": "2",
    "GLM_PIPE_SP": "1",
    "GLM_SP_DP": "1",
    "GLM_DCP": "1",
    "GLM_DCP_SP": "1",
    "GLM_SP_GRAPH": "2048",
    "GLM_DEC_IDX": "1",
    "GLM_DEC_LIN": "1",
    "GLM_DEC_BMM": "1",
    "GLM_DEC_MOE": "1",
    "GLM_AR8": "1",
    "GLM_GEMM_TUNED": "1",
    "DEBUG_HIP_DYNAMIC_QUEUES": "0",
}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm53")


def _kernels() -> bool:
    """The assembler toolchain (asm/harness.py finds clang + ld.lld at import); False (plugin off) when missing."""
    try:
        from .asm import harness
    except FileNotFoundError as e:
        _log().error("glm53: ROCm LLVM tool %s not found (PATH, /opt/rocm*/llvm/bin or the rocm-sdk-devel wheel): "
                     "plugin NOT installed, the server runs stock vLLM", e)
        return False
    os.makedirs(harness.BUILD_DIR, exist_ok=True)
    return True


def register():
    if os.environ.get("GLM_PLUGIN", "1") == "0" or _registered:
        return
    _registered.append(os.getpid())
    if os.environ.get("GLM_STACK", "1") == "1":
        for k, v in STACK.items():
            os.environ.setdefault(k, v)
    if os.environ.get("DSLOAD", "1") != "0":
        from . import dsload

        dsload.register()
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or not _kernels():
        return
    from . import glm_vllm

    glm_vllm.register()
    _log().info("glm53: vllm-glm53 %s from %s (GLM_STACK=%s)", __version__, os.path.dirname(__file__),
                os.environ.get("GLM_STACK", "1"))
