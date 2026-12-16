"""GLM53F_ARGMAX=1: greedy tokens by a vocab-parallel argmax, no [rows, vocab] logits all-gather (MTP at TP > 1).

At TP2 every lm_head call all-gathers [rows, 77,440] bf16 logits per rank before an argmax. Greedy tokens only need
each rank's (max, first index) and one tiny exchange:
- `LogitsProcessor.get_top_tokens` (vLLM's `use_local_argmax_reduction` path: `torch.max` + an fp32 [rows, 2]
  all-gather that misses aiter's custom all-gather (rows of 8 bytes) and goes to NCCL) by two Triton kernels (per-row
  partial maxima over 4,096-wide vocab blocks, then the row's (value, global index)) into a [rows, 4] fp32 pair (16-byte
  rows: aiter's all-gather), and one kernel picking the winner. NaN counts as -inf, ties go to the first index (rank 0
  first), as vLLM's `greedy_argmax`: the tokens are those of the full-logits argmax.
- the drafter: `sample_draft` of a greedy draft (no draft logits cache, no watermarker, no acceptance estimator) takes
  the vocab-parallel path whether or not `use_local_argmax_reduction` is set (draft tokens unchanged).
- the target (GLM53F_ARGMAX_TARGET, default 1): `ModelRunner.sample` of a verify step whose requests are all greedy
  with nothing that needs logits (no logprobs, no logits processing / penalties / bias / bad words, no grammar, no
  masked tokens, no NaN count, no sampling mask, standard rejection method, no batch sharding, no watermark) computes
  the target tokens by the same path and verifies on them: a request keeps its drafts up to the first one that
  differs from the target token there, then the target token (the bonus token if all match), which is what vLLM's
  rejection sampler does for temperature 0. Anything else goes to vLLM's sampler.

GLM53F_ARGMAX_CHECK=n: the first n verify steps the target path takes also run vLLM's sampler on the same step (its
output is returned) and log both paths' num_sampled / tokens and running totals of accepted drafts.
"""

import os

import torch
import triton
import triton.language as tl

stats = {"top": 0, "draft": 0, "target": 0, "target_vllm": 0}
BLOCK = 4096


@triton.jit
def _amax_part(X, sx, PV, PI, N, S, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + row.to(tl.int64) * sx + col, mask=col < N, other=float("-inf")).to(tl.float32)
    v = tl.where(v != v, float("-inf"), v)
    tl.store(PV + row * S + part, tl.max(v, axis=0))
    tl.store(PI + row * S + part, part * BLOCK + tl.argmax(v, axis=0))


@triton.jit
def _amax_pair(PV, PI, OUT, S, start, SB: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, SB)
    v = tl.load(PV + row * S + c, mask=c < S, other=float("-inf"))
    p = tl.argmax(v, axis=0)
    idx = tl.load(PI + row * S + p)
    tl.store(OUT + row * 4, tl.max(v, axis=0))
    tl.store(OUT + row * 4 + 1, (idx + start).to(tl.float32))
    tl.store(OUT + row * 4 + 2, 0.0)
    tl.store(OUT + row * 4 + 3, 0.0)


@triton.jit
def _amax_global(G, OUT, TP: tl.constexpr):
    row = tl.program_id(0)
    bv = tl.load(G + row * 4 * TP)
    bt = tl.load(G + row * 4 * TP + 1)
    for r in tl.static_range(1, TP):
        v = tl.load(G + row * 4 * TP + 4 * r)
        t = tl.load(G + row * 4 * TP + 4 * r + 1)
        up = v > bv
        bt = tl.where(up, t, bt)
        bv = tl.where(up, v, bv)
    tl.store(OUT + row, bt.to(tl.int64))


@triton.jit
def _greedy_verify(TOP, DRAFT, CU, SAMPLED, ss, NS, K1: tl.constexpr):
    """Per request: keep drafts while they equal the target token at their row; sampled = the target tokens of the
    first num_sampled rows (accepted drafts equal them; then the correction or bonus token)."""
    r = tl.program_id(0)
    start = tl.load(CU + r)
    n = tl.load(CU + r + 1) - start
    acc = 0
    going = 1
    for i in tl.static_range(K1 - 1):
        ok = i < n - 1
        d = tl.load(DRAFT + start + i + 1, mask=ok, other=-1)
        t = tl.load(TOP + start + i, mask=ok, other=-2)
        hit = (going != 0) & ok & (d >= 0) & (d == t)
        acc = tl.where(hit, acc + 1, acc)
        going = tl.where(hit, 1, 0)
    j = tl.arange(0, K1)
    t = tl.load(TOP + start + j, mask=j < n, other=0)
    tl.store(SAMPLED + r * ss + j, t, mask=j < n)
    tl.store(NS + r, (acc + 1).to(tl.int32))


def top_tokens_local(logits: torch.Tensor, n_valid: int, vocab_start: int) -> torch.Tensor:
    """[rows, 4] fp32 (max value, global index of its first occurrence, 0, 0) over logits[:, :n_valid]."""
    rows = logits.shape[0]
    S = triton.cdiv(n_valid, BLOCK)
    pv = torch.empty(rows, S, dtype=torch.float32, device=logits.device)
    pi = torch.empty(rows, S, dtype=torch.int32, device=logits.device)
    out = torch.empty(rows, 4, dtype=torch.float32, device=logits.device)
    _amax_part[(rows, S)](logits, logits.stride(0), pv, pi, n_valid, S, BLOCK=BLOCK, num_warps=4)
    _amax_pair[(rows,)](pv, pi, out, S, vocab_start, SB=triton.next_power_of_2(S), num_warps=1)
    return out


def pick_global(gathered: torch.Tensor, tp: int) -> torch.Tensor:
    rows = gathered.shape[0]
    out = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    _amax_global[(rows,)](gathered, out, TP=tp, num_warps=1)
    return out


def _fast_ok(lp, lm_head, hidden_states, embedding_bias) -> bool:
    return (embedding_bias is None and lp.soft_cap is None and lp.scale == 1.0 and hidden_states.dim() == 2
            and hidden_states.shape[0] > 0)


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        lpm = importlib.import_module("vllm.model_executor.layers.logits_processor")
        src = inspect.getsource(lpm.LogitsProcessor.get_top_tokens)
        for s in ("self._apply_head(lm_head, hidden_states, embedding_bias)", "self._mask_outside_vocab(logits, lm_head)",
                  "lm_head.shard_indices.org_vocab_start_index", "tensor_model_parallel_all_gather"):
            if s not in src:
                log.error("glm53flash: ARGMAX: LogitsProcessor.get_top_tokens changed (%r)", s)
                return False
        spm = importlib.import_module("vllm.v1.worker.gpu.spec_decode.speculator")
        src = inspect.getsource(spm.DraftModelSpeculator.sample_draft)
        if "if draft_logits is None and self.use_local_argmax_reduction:" not in src or \
                "sampled = greedy_argmax(logits)" not in src:
            log.error("glm53flash: ARGMAX: DraftModelSpeculator.sample_draft changed")
            return False
        rsm = importlib.import_module("vllm.v1.worker.gpu.spec_decode.rejection_sampler")
        for n in ("gather_draft_sampled", "get_num_sampled_and_rejected", "SamplerOutput"):
            if not hasattr(rsm, n):
                log.error("glm53flash: ARGMAX: rejection_sampler has no %s", n)
                return False
        mrm = importlib.import_module("vllm.v1.worker.gpu.model_runner")
        src = inspect.getsource(mrm.GPUModelRunner.sample)
        for s in ("logits = self.model_state.compute_sample_logits(sample_hidden_states)",
                  "sample_hidden_states = hidden_states[input_batch.logits_indices]",
                  "self.speculator.draft_logits"):
            if s not in src:
                log.error("glm53flash: ARGMAX: GPUModelRunner.sample changed (%r)", s)
                return False
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: ARGMAX internals: %s", e)
        return False


def _count(key, log):
    n = stats[key] = stats[key] + 1
    if n & (n - 1) == 0 and n >= 64:
        log.info("glm53flash ARGMAX: calls %s", stats)


def install(log) -> None:
    import importlib

    import numpy as np

    lpm = importlib.import_module("vllm.model_executor.layers.logits_processor")
    LP = lpm.LogitsProcessor
    orig_top = LP.get_top_tokens

    def get_top_tokens(self, lm_head, hidden_states, embedding_bias=None):
        if not _fast_ok(self, lm_head, hidden_states, embedding_bias):
            return orig_top(self, lm_head, hidden_states, embedding_bias)
        from vllm.distributed import tensor_model_parallel_all_gather

        out = vp_top_tokens(self, lm_head, hidden_states)
        return orig_top(self, lm_head, hidden_states, embedding_bias) if out is None else out

    def vp_top_tokens(lp, lm_head, hidden_states, masked=None):
        """The greedy tokens of lm_head(hidden_states) (masked token ids at -inf first), or None if unsupported."""
        from vllm.distributed import tensor_model_parallel_all_gather

        logits = lp._apply_head(lm_head, hidden_states, None)
        si = lm_head.shard_indices
        start = si.org_vocab_start_index
        n_valid = min(logits.shape[-1] - si.num_org_vocab_padding, lp.org_vocab_size - start)
        if logits.dim() != 2 or logits.stride(-1) != 1 or n_valid <= 0:
            return None
        if masked is not None:
            loc = _local_masked(masked, start, n_valid)
            if loc.numel():
                logits.index_fill_(-1, loc, float("-inf"))
        pair = top_tokens_local(logits, n_valid, start)
        tp = lm_head.tp_size
        _count("top", log)
        if tp == 1:
            return pair[:, 1].to(torch.int64)
        return pick_global(tensor_model_parallel_all_gather(pair, dim=-1).contiguous(), tp)

    masked_cache = {}

    def _local_masked(masked, start, n_valid):
        key = (masked.data_ptr(), start, n_valid)
        loc = masked_cache.get(key)
        if loc is None:
            sel = (masked >= start) & (masked < start + n_valid)
            loc = masked_cache[key] = (masked[sel] - start).contiguous()
        return loc

    LP.get_top_tokens = get_top_tokens

    spm = importlib.import_module("vllm.v1.worker.gpu.spec_decode.speculator")
    S = spm.DraftModelSpeculator
    orig_sd = S.sample_draft

    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                     draft_logits, spec_step_idx=0, num_steps=1):
        if draft_logits is None and getattr(self, "draft_watermarker", None) is None \
                and getattr(self, "acceptance_estimator", None) is None and hasattr(self.model, "get_top_tokens"):
            _count("draft", log)
            return self.get_draft_top_tokens(hidden_states, spec_step_idx)
        return orig_sd(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                       draft_logits, spec_step_idx, num_steps)

    S.sample_draft = sample_draft

    if os.environ.get("GLM53F_ARGMAX_TARGET", "1") != "1":
        log.info("glm53flash: greedy drafts by a vocab-parallel argmax (GLM53F_ARGMAX; target off)")
        return
    rsm = importlib.import_module("vllm.v1.worker.gpu.spec_decode.rejection_sampler")
    mrm = importlib.import_module("vllm.v1.worker.gpu.model_runner")
    R = mrm.GPUModelRunner
    orig_sample = R.sample
    why_said = set()
    chk = {"n": int(os.environ.get("GLM53F_ARGMAX_CHECK", "0")), "steps": 0, "ns_bad": 0, "tok_bad": 0,
           "acc_ours": 0, "acc_ref": 0}

    def _target_model(runner):
        ms = getattr(runner, "model_state", None)
        for m in (getattr(ms, "model", None), getattr(runner, "model", None)):
            for c in (m, getattr(m, "language_model", None), getattr(m, "model", None)):
                if c is not None and hasattr(c, "logits_processor") and hasattr(c, "lm_head") \
                        and getattr(c, "specialized_decode", None) is None \
                        and c.logits_processor.soft_cap is None and c.logits_processor.scale == 1.0:
                    return c
        return None

    def _why(runner, input_batch, grammar_output):
        if runner.batch_sharder is not None:
            return "batch sharding"
        if grammar_output is not None:
            return "grammar"
        rs, sp = runner.rejection_sampler, runner.speculator
        if rs is None or sp is None or input_batch.num_reqs == 0 or input_batch.num_draft_tokens == 0:
            return "not a verify step"
        if rs.use_block_verification or rs.fly_window_size or rs.synthetic_conditional_rates is not None \
                or rs.enable_adaptive_verification or rs.watermark_key is not None:
            return "rejection method"
        if getattr(sp, "draft_logits", None) is not None:
            return "draft logits"
        smp = rs.sampler
        idx = input_batch.idx_mapping_np
        if smp.compute_nans or getattr(smp, "return_sampling_mask", False) \
                or getattr(smp, "trace_replay_state", None) is not None:
            return "nan count / sampling mask / trace replay"
        if np.any(smp.needs_logits_processing[idx]) or not np.all(smp.sampling_states.temperature.np[idx] == 0.0):
            return "non-greedy or logits processing"
        if smp.get_logprobs_dims(idx) is not None:
            return "logprobs"
        if _target_model(runner) is None:
            return "model"
        return ""

    def sample(self, hidden_states, input_batch, grammar_output):
        why = _why(self, input_batch, grammar_output)
        if why:
            if why not in why_said and why != "not a verify step":
                why_said.add(why)
                log.info("glm53flash ARGMAX: a verify step through vLLM's sampler (%s)", why)
            if why != "not a verify step":
                _count("target_vllm", log)
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        m = _target_model(self)
        top = vp_top_tokens(m.logits_processor, m.lm_head, hidden_states[input_batch.logits_indices],
                            self.masked_token_ids)
        if top is None:
            _count("target_vllm", log)
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        smp = self.rejection_sampler.sampler
        draft_sampled, _ = rsm.gather_draft_sampled(
            input_batch.input_ids, input_batch.positions, input_batch.logits_indices,
            input_batch.expanded_idx_mapping, input_batch.expanded_local_pos, smp.req_states.prefill_len.gpu)
        nreq = input_batch.num_reqs
        k1 = self.rejection_sampler.num_speculative_steps + 1
        sampled = torch.empty(nreq, k1, dtype=torch.int64, device=top.device)
        num_sampled = torch.empty(nreq, dtype=torch.int32, device=top.device)
        _greedy_verify[(nreq,)](top, draft_sampled, input_batch.cu_num_logits, sampled, sampled.stride(0),
                                num_sampled, K1=triton.next_power_of_2(k1), num_warps=1)
        num_sampled, num_rejected = rsm.get_num_sampled_and_rejected(
            num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            smp.req_states.prefill_len.gpu)
        _count("target", log)
        out = rsm.SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
                                num_sampled=num_sampled, num_rejected=num_rejected)
        if chk["n"] > 0:  # GLM53F_ARGMAX_CHECK: vLLM's sampler on the same step; its output is the one returned
            chk["n"] -= 1
            ref = orig_sample(self, hidden_states, input_batch, grammar_output)
            _compare(out, ref[0], top, draft_sampled, input_batch, nreq)
            return ref
        return out, out.num_sampled, out.num_rejected

    def _compare(out, ref, top, draft_sampled, input_batch, nreq):
        ns, rs = out.num_sampled[:nreq].tolist(), ref.num_sampled[:nreq].tolist()
        a, b = out.sampled_token_ids[:nreq].tolist(), ref.sampled_token_ids[:nreq].tolist()
        tok_bad = sum(int(a[r][:ns[r]] != b[r][:rs[r]]) for r in range(nreq))
        chk["steps"] += 1
        chk["ns_bad"] += sum(int(x != y) for x, y in zip(ns, rs))
        chk["tok_bad"] += tok_bad
        chk["acc_ours"] += sum(ns) - nreq
        chk["acc_ref"] += sum(rs) - nreq
        msg = (f"glm53flash ARGMAX check step {chk['steps']}: {nreq} requests, num_sampled ours {ns[:8]} vLLM {rs[:8]}; "
               f"rows with other tokens {tok_bad}; totals: accepted ours {chk['acc_ours']} vLLM {chk['acc_ref']}, "
               f"num_sampled differing {chk['ns_bad']}, token rows differing {chk['tok_bad']}")
        if tok_bad or ns != rs:
            cu = input_batch.cu_num_logits[:3].tolist()
            msg += (f"; request 0: logits rows {cu[0]}..{cu[1]}, target top {top[cu[0]:cu[1]].tolist()}, inputs "
                    f"{draft_sampled[cu[0]:cu[1]].tolist()}, ours {a[0]}, vLLM {b[0]}")
        log.info(msg)

    R.sample = sample
    log.info("glm53flash: greedy drafts and all-greedy verify steps by a vocab-parallel argmax (GLM53F_ARGMAX)")
