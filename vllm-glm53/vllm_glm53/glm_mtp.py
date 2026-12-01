"""GLM_MTP_ARGMAX=1: greedy MTP draft tokens by a vocab-parallel argmax.

vLLM's speculator takes greedy draft tokens from `model.get_top_tokens()` when the speculative config has
`"use_local_argmax_reduction": true`: each TP rank takes the argmax over its own vocab shard and only (value, id)
pairs cross the ranks (`LogitsProcessor.get_top_tokens`), instead of all-gathering every draft row's full logits
(154,880 a row) once per draft pass. The ROCm `DeepseekV32MTP` doesn't implement get_top_tokens (the CUDA one does);
this adds the same two methods. Same tokens up to argmax ties across shards (the draft only; the target verifies).

Inert unless the speculative config asks for it; refuses to replace a get_top_tokens vLLM already has. Not in the
production stack: measured at TP8, decode steps were 0.1-0.2 ms slower at 1-16 requests and equal at 64 (a draft
pass's full logits are small at these sizes, ~310 KB a request; the reduction adds launches of its own).
"""


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def install():
    from vllm.models.deepseek_v32.amd import mtp

    if hasattr(mtp.DeepseekV32MTP, "get_top_tokens"):
        _log().info("glm mtp_argmax: vLLM's DeepseekV32MTP has get_top_tokens already: left as is")
        return

    def predictor_get_top_tokens(self, hidden_states, spec_step_idx: int = 0):
        # as compute_logits: hidden_states are post-final-norm, the shared head only
        layer = self.layers[str(self.mtp_start_layer_idx + spec_step_idx % self.num_mtp_layers)]
        return self.logits_processor.get_top_tokens(layer.shared_head.head, hidden_states)

    def get_top_tokens(self, hidden_states, spec_step_idx: int = 0):
        return self.model.get_top_tokens(hidden_states, spec_step_idx)

    mtp.DeepseekV32MultiTokenPredictor.get_top_tokens = predictor_get_top_tokens
    mtp.DeepseekV32MTP.get_top_tokens = get_top_tokens
