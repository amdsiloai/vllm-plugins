"""GLM53F_SHX=1: the shared expert runs inside aiter's fused MoE as a 289th, always-on expert (top-9), instead of a
separate MLP (vLLM's Triton MXFP4 linears + their activation quant). Needs VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1.

vLLM already implements the fusion (weights of `mlp.shared_experts.*` loaded into expert slot 288, the shared slot
appended to the router's top-k); GLM-5.3-Flash enables it only at TP4 / TP8 (`_fused_shared_experts_tuned` in
vllm/models/glm5next/common/model.py: "AITER has tuned configs ... only on gfx950 at TP4 and TP8"). This hook lets it
run at any TP when gfx950 and no DP / PCP / EP, EP flag allowed at TP1 where it is a no-op (the parts of that
policy that are about correctness). GLM53F_SHX_EP=1 also allows it under EP at TP > 1 (vLLM's EP path: the shared
expert in local slot 144 of every rank, tokens round-robin over the ranks by row, a masked sentinel column; aiter's
key 145 experts x top-10). aiter needs
table rows for (model_dim 4096, inter 2048, 289 experts, top-9): configs/ in this package (GLM53F_FMOE_TUNED).
"""

import os

MOD = "vllm.models.glm5next.common.model"


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        m = importlib.import_module(MOD)
        f = m._fused_shared_experts_tuned
        src = inspect.getsource(m.Glm5NextMoE.__init__)
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash shx: %s", e)
        return False
    params = tuple(inspect.signature(f).parameters)
    if params != ("parallel_config",) or "_fused_shared_experts_tuned(parallel_config)" not in src:
        log.error("glm53flash shx: GLM's fused shared-expert gate changed (%s)", params)
        return False
    return True


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    orig = m._fused_shared_experts_tuned
    if getattr(orig, "_glm53f", False):
        return

    def gate(parallel_config):
        from vllm.platforms.rocm import on_gfx950

        # --enable-expert-parallel on one GPU (TP1, no DP / PCP) is a no-op: vLLM's FusedMoE then runs without EP
        # (FusedMoEParallelConfig: use_ep needs dp * pcp * tp > 1), so the shared slot needs no EP sentinel
        ok = (on_gfx950() and parallel_config.data_parallel_size == 1
              and parallel_config.prefill_context_parallel_size == 1
              and (not parallel_config.enable_expert_parallel or parallel_config.tensor_parallel_size == 1
                   or os.environ.get("GLM53F_SHX_EP", "0") == "1"))
        if not ok:
            return orig(parallel_config)
        return True

    gate._glm53f = True
    m._fused_shared_experts_tuned = gate
    if os.environ.get("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0") != "1":
        log.warning("glm53flash: GLM53F_SHX=1 without VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1: no effect")
    else:
        log.info("glm53flash: shared expert fused into the routed MoE (289 experts, top-9) at any TP")
