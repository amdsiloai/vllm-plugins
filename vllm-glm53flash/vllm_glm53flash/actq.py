"""GLM53F_ACTQ=1: the MXFP4 MLPs' activation and the down projection's activation quant in one kernel
(kernels/actq.py).

GLM's MoE layers run a shared expert `Glm5NextMLP` with MXFP4 (Quark OCP MX) weights: gate_up GEMM -> SwiGLU with
clamp (torch-compiled Triton: [M, 4096] -> [M, 2048] bf16) -> down projection, whose aiter path first quantizes its
input (`dynamic_mxfp4_quant`). This rewrites `Glm5NextMLP.forward` for MXFP4 MLPs on aiter's Triton fp4 GEMM path
(no ASM GEMM, no fused Hadamard, no bias, TP1 or no reduce): the activation + quant by our kernel, then the same
GEMM with the quantized input (`x_scales`). Same math; GLM53F_ACTQ_CHECK=n compares the first n eager calls with
vLLM's path (payload / scales bitwise, output rel err). GLM53F_ACTQ_DENSE=1 (off by default): other MLPs' (the fp8
dense layers') activation alone by our Triton kernel from GLM53F_ACTQ_DENSE_MIN (1024) rows.
"""

import os

MOD = "vllm.models.glm5next.common.model"
_check = [0]


def check_internals(log) -> bool:
    try:
        import importlib
        import inspect

        m = importlib.import_module(MOD)
        src = inspect.getsource(m.Glm5NextMLP.forward)
        want = ("gate_up, _ = self.gate_up_proj(x)", "x = self.act_fn(gate_up)", "x, _ = self.down_proj(x)")
        if not all(w in src for w in want) or src.count("\n") > 8:
            log.error("glm53flash: ACTQ: Glm5NextMLP.forward changed")
            return False
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.kernels.linear.mxfp4.aiter import AiterMxfp4LinearKernel  # noqa: F401

        if "x_scales" not in inspect.signature(rocm_aiter_ops.mxfp4_gemm_dynamic_quant).parameters:
            log.error("glm53flash: ACTQ: rocm_aiter_ops.mxfp4_gemm_dynamic_quant takes no x_scales")
            return False
        from vllm.model_executor.layers.activation import SiluAndMulWithClamp

        if "gate * torch.sigmoid(self.alpha * gate) * (up + self.beta)" not in inspect.getsource(
                SiluAndMulWithClamp.forward_native):
            log.error("glm53flash: ACTQ: SiluAndMulWithClamp changed")
            return False
        from .kernels import actq  # noqa: F401

        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: ACTQ internals: %s", e)
        return False


def _plan(mlp):
    """(limit, kernel) when this MLP can take the fused path, else False (cached on the module)."""
    p = getattr(mlp, "_glm53f_actq", None)
    if p is not None:
        return p
    from vllm.model_executor.kernels.linear.mxfp4.aiter import AiterMxfp4LinearKernel
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    p = False
    dp, act = mlp.down_proj, mlp.act_fn
    k = getattr(getattr(dp, "scheme", None), "ocp_mx_linear", None)
    if (isinstance(k, AiterMxfp4LinearKernel) and not k.use_asm_gemm and not k.is_hadamard_fused
            and getattr(dp, "bias", None) is None and (getattr(dp, "tp_size", 1) == 1 or not dp.reduce_results)
            and isinstance(act, SiluAndMulWithClamp) and act.alpha == 1.0 and act.beta == 0.0
            and dp.weight.shape[1] * 2 % 256 == 0):
        p = (act.swiglu_limit, k)
    mlp._glm53f_actq = p
    return p


def install(log) -> None:
    import importlib

    import torch

    m = importlib.import_module(MOD)
    C = m.Glm5NextMLP
    if getattr(C.forward, "_glm53f", False):
        return
    orig = C.forward
    _check[0] = int(os.environ.get("GLM53F_ACTQ_CHECK", "0"))
    from vllm._aiter_ops import rocm_aiter_ops

    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    from .kernels import actq

    dense = os.environ.get("GLM53F_ACTQ_DENSE", "0") == "1"
    act_min = int(os.environ.get("GLM53F_ACTQ_DENSE_MIN", "1024"))

    def forward(self, x):
        p = _plan(self)
        if not p:
            act = self.act_fn
            if (dense and isinstance(act, SiluAndMulWithClamp) and act.alpha == 1.0 and act.beta == 0.0
                    and x.dim() == 2 and x.shape[0] >= act_min):
                gate_up, _ = self.gate_up_proj(x)
                if gate_up.stride(1) == 1 and gate_up.dtype == torch.bfloat16 and gate_up.shape[1] % 512 == 0:
                    y, _ = self.down_proj(actq.act_bf16(gate_up, act.swiglu_limit))
                    return y
                y, _ = self.down_proj(act(gate_up))
                return y
            return orig(self, x)
        limit, k = p
        gate_up, _ = self.gate_up_proj(x)
        if gate_up.dim() != 2 or gate_up.stride(1) != 1 or gate_up.dtype != torch.bfloat16:
            y, _ = self.down_proj(self.act_fn(gate_up))
            return y
        xq, xs = actq.act_mxfp4(gate_up, limit)
        dp = self.down_proj
        y = rocm_aiter_ops.mxfp4_gemm_dynamic_quant(xq, dp.weight, dp.weight_scale, False, k.out_dtype,
                                                    x_scales=xs)
        if _check[0] > 0 and not torch.cuda.is_current_stream_capturing():
            _check[0] -= 1
            from aiter.ops.triton.quant import dynamic_mxfp4_quant

            a = self.act_fn(gate_up)
            q0, s0 = dynamic_mxfp4_quant(a)
            ref, _ = dp(a)
            d = (y.float() - ref.float())
            log.info("glm53flash ACTQ check %s M %d: payload eq %.6f scales eq %.6f, out rel %.3e equal %.4f",
                     getattr(dp, "prefix", "?"), gate_up.shape[0], (q0 == xq).float().mean().item(),
                     (s0 == xs).float().mean().item(),
                     (d.norm() / ref.float().norm().clamp_min(1e-30)).item(), (y == ref).float().mean().item())
        return y

    forward._glm53f = True
    C.forward = forward
    log.info("glm53flash: MXFP4 MLP activation + fp4 quant fused (GLM53F_ACTQ; other MLPs' activation by our kernel "
             "from %d rows: %s)", act_min, dense)
