"""GLM53F_IDXGATE=1: the sparse indexer's FP32 head gate by one bf16 GEMM with fp32 output.

`Glm5NextIndexerWkWeightsLinear.forward` recomputes the 32-head gate in FP32 as `torch.mm(x.float(), W_fp32)`, with
W_fp32 the loaded bf16 weight rows upcast. That is a bf16 -> fp32 copy of x ([M, 4096]: 134 MB written + read at 16k
rows) and an fp32 GEMM. bf16 x bf16 products are exact in fp32, so a bf16 GEMM with fp32 accumulation and fp32
output (`torch.mm(x, W_bf16.t(), out_dtype=torch.float32)`) computes the same sums in a different order: rel ~7e-7
against vLLM's gate. The `k` half is unchanged (vLLM's bf16 GEMM).
"""

MOD = "vllm.models.glm5next.common.attention"


def check_internals(log) -> bool:
    try:
        import importlib
        import inspect

        import torch

        m = importlib.import_module(MOD)
        C = m.Glm5NextIndexerWkWeightsLinear
        src = inspect.getsource(C.forward)
        if ("kw, _ = super().forward(input_)" not in src
                or "return kw[:, :head_dim], torch.mm(input_.float(), self._gate_weight_fp32)" not in src):
            log.error("glm53flash: IDXGATE: Glm5NextIndexerWkWeightsLinear.forward changed")
            return False
        if "gate = self.weight.data[head_dim:, :].t().contiguous().float()" not in inspect.getsource(
                C.process_weights_after_loading):
            log.error("glm53flash: IDXGATE: the FP32 gate weight is no longer the upcast bf16 weight rows")
            return False
        if "dtype" not in torch.ops.aten.mm.overloads():
            log.error("glm53flash: IDXGATE: this torch has no mm(..., out_dtype)")
            return False
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: IDXGATE internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    import torch
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    m = importlib.import_module(MOD)
    C = m.Glm5NextIndexerWkWeightsLinear
    if getattr(C.forward, "_glm53f", False):
        return
    orig = C.forward
    parent = MergedColumnParallelLinear.forward

    def forward(self, input_):
        w = getattr(self, "weight", None)
        if (w is None or w.dtype != torch.bfloat16 or input_.dtype != torch.bfloat16 or input_.dim() != 2
                or getattr(self, "bias", None) is not None):
            return orig(self, input_)
        head_dim = self.output_sizes[0]
        kw, _ = parent(self, input_)
        return kw[:, :head_dim], torch.mm(input_, w.data[head_dim:, :].t(), out_dtype=torch.float32)

    forward._glm53f = True
    C.forward = forward
    log.info("glm53flash: indexer FP32 head gate by a bf16 GEMM with fp32 output (GLM53F_IDXGATE)")
