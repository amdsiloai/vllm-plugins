"""GLM53F_KDA_DEC=1: in a mixed (prefill + decode) step without spec decode, run the KDA layer's leading decode rows
through the recurrent decode kernel instead of the chunked prefill path. On ROCm GLM's `_flashinfer_decode_rows` runs
none (FlashInfer is CUDA-only), so a mixed step's decode rows go through the chunk path as 1-token sequences: a chunk
walk, 64 prologue workgroups and a state gather / scatter per decode row.

GLM's forward already handles a hook that takes the decode rows (`num_fused_decodes`): the conv skips their slots,
the chunk path gets the builder's prefill-only `cu_seqlens` / state indices, the merge leaves their output rows
alone. This hook fills that role on ROCm with GLM's own plain-decode calls: `causal_conv1d_update` on the rows
(conv state updated in place) and `fused_recurrent_kda` (state pool in place, gate and beta in kernel), writing the
un-normed output rows (`_norm_in_forward` is False off FlashInfer, so the norm runs later for every row, as now).
Pure decode steps, spec-decode steps and steps with prefix-cache checkpoints keep GLM's path.
"""

import os

MOD = "vllm.models.glm5next.common.kda"
stats = {"ours": 0, "glm": 0}


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        m = importlib.import_module(MOD)
        A = m.Glm5NextLinearAttention
        got = tuple(inspect.signature(A._flashinfer_decode_rows).parameters)
        want = ("self", "metadata", "qkv", "g1", "beta", "g2", "out", "conv_state", "state")
        src = inspect.getsource(m)
        ok = (got == want
              and "num_fused_decodes = self._flashinfer_decode_rows(" in src
              and "conv_cache_indices[:num_fused_decodes] = NULL_BLOCK_ID" in src
              and "prefill_query_start_loc = attn_metadata_narrowed.prefill_query_start_loc" in src
              and "live_out = core_attn_out[:, num_fused_decodes:num_actual_tokens]" in src
              and "def _norm_in_forward" in src)
        if not ok:
            log.error("glm53flash: GLM's _flashinfer_decode_rows takes %s (expected %s) or its use changed", got, want)
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KDA decode-row hook internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    A = m.Glm5NextLinearAttention
    orig = A._flashinfer_decode_rows
    if getattr(orig, "_glm53f", False):
        return

    def _flashinfer_decode_rows(self, metadata, qkv, g1, beta, g2, out, conv_state, state):
        if self.kda_decode_backend == "flashinfer" or self._norm_in_forward:
            return orig(self, metadata, qkv, g1, beta, g2, out, conv_state, state)
        nd = metadata.num_decodes
        if (self.num_spec or metadata.spec_sequence_masks is not None or nd == 0 or metadata.num_prefills == 0
                or metadata.checkpoint is not None or metadata.prefill_query_start_loc is None):
            _count("glm", log)
            return 0
        n = metadata.num_decode_tokens
        idx = metadata.non_spec_state_indices_tensor[:nd]
        w = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(-1))
        x = m.causal_conv1d_update(qkv[:n], conv_state, w, self.conv1d.bias, activation="silu",
                                   conv_state_indices=idx)
        q, k, v = x.split(self.local_projection_size, dim=-1)

        def r(t):
            return t.reshape(1, -1, self.local_num_heads, self.head_dim)

        m.fused_recurrent_kda(q=r(q), k=r(k), v=r(v), g=g1[:, :n], beta=beta[:, :n], initial_state=state,
                              use_qk_l2norm_in_kernel=True, cu_seqlens=metadata.non_spec_query_start_loc[:nd + 1],
                              ssm_state_indices=idx, out=out[:, :n], sigmoid_beta=True, a_log=self.A_log,
                              g_bias=self.dt_bias, compute_gate=True, lower_bound=self.kda_lower_bound)
        _count("ours", log)
        return n

    _flashinfer_decode_rows._glm53f = True
    A._flashinfer_decode_rows = _flashinfer_decode_rows
    log.info("glm53flash: KDA decode rows of mixed steps by the recurrent decode kernel")


def _count(k, log):
    stats[k] += 1
    n = stats["ours"] + stats["glm"]
    if n & (n - 1) == 0 and n >= 16:
        log.info("glm53flash KDA mixed-step decode rows: calls ours %d, GLM's %d", stats["ours"], stats["glm"])
