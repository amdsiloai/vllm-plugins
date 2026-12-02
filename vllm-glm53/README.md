# vllm-glm53: GLM-5.3 (MXFP4) on MI355X, as a vLLM plugin

A vLLM general plugin with our own gfx950 kernels and runners for
[`amd/GLM-5.3-Quark-MXFP4-AttnFP8`](https://huggingface.co/amd/GLM-5.3-Quark-MXFP4-AttnFP8) (vLLM's
`deepseek_v32` ROCm path, `glm_moe_dsa`):

- **Prefill:** a sub-batch pipeline with the collectives on the SDMA engines, data-parallel attention, our own
  indexer and union-gather sparse MLA, plus tuned FP8 GEMMs.
- **Decode:** our own indexer (paged logits + exact top-2048), FP8 GEMVs, MLA absorption matmuls and decode MoE.
- **DCP:** decode context parallelism (`--decode-context-parallel-size`) with our own push collectives and prefix
  caching under DCP.

A testing build: install it from a checkout of this repository.

## Requirements

- AMD Instinct MI355X (gfx950); 4 or 8 GPUs.
- A ROCm vLLM container. Tested on vLLM 0.34.0rc1.dev1108 and 0.34.1rc1.dev254, torch 2.13.0+rocm10.0.0, amd-aiter 0.1.29.post1,
  flydsl 0.5.0 (Python 3.14).
- ROCm's LLVM `clang` and `ld.lld`, found on `PATH`, in `/opt/rocm*/llvm/bin` or in the `rocm-sdk-devel` wheel. Our
  kernels are assembled on first use and cached in `~/.cache/vllm_glm53/kernels/<version>` (`GLM_KERNEL_CACHE`
  overrides). Without the toolchain the plugin logs an error and the server runs stock vLLM.

The plugin checks at start-up that the vLLM internals it hooks still have the expected signatures. A feature whose
internals changed is not installed (an error is logged), so a newer vLLM degrades to stock paths rather than running
wrong.

## Install

In the repository's root directory:

```bash
pip install --no-deps --no-build-isolation .      # or: pip install --no-deps --no-build-isolation -e .
```

`--no-deps`: vLLM, torch, triton and aiter come with the container (nothing is pinned); `--no-build-isolation`: the
container's setuptools builds it (no download). The version is `0.1.0+g<git sha>` of the checkout (`0.1.0`
without git).

Installed means enabled: every `vllm serve` / `vllm.LLM` in that environment loads it (`vllm.general_plugins` entry
point `glm53`). Check the server log for:

```
glm: plugin registered (pid ...): internals as expected; hooks: gemm_configs, report, pipe, dp_weights, dcp, dec_idx, dec_lin, dec_bmm, dec_moe, ar8; kernels: none
glm53: vllm-glm53 <version> (GLM_STACK=1)
```

`GLM_PLUGIN=0` disables the plugin for one run (stock vLLM). `pip uninstall vllm-glm53` removes it.

## Run configs

Both configs below are the ones we test with, run verbatim. They use the model's MXFP4 recipe:
- MTP with 3 speculative tokens, the 1M context length, chunked prefill at 16k tokens (other odd MTP depths, e.g. 5,
  work too; our decode kernels cover pure decode steps of up to 512 rows, c128 at MTP 3 or c85 at MTP 5: larger ones
  run on vLLM's kernels). On agentic traffic (multi-turn coding traces, InferenceX AgentX with its fixed acceptance
  lengths) MTP 5 was ~1 % ahead at 32 concurrent sessions and MTP 3 ~4 % ahead at 64;
- quick-reduce INT4 all-reduces (`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE` for bf16 all-reduces, at some speed);
- prefix caching on (agentic traffic). It also works off (`--no-enable-prefix-caching`);
- GLM's reasoning and tool-call parsers (`--reasoning-parser glm47 --tool-call-parser glm47
  --enable-auto-tool-choice`): chat replies carry the thinking in `reasoning` and tool calls as `tool_calls`.
  Without the reasoning parser the thinking and its `</think>` end up in the reply's `content`. Plain completions
  are unaffected either way;
- `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900`: the server keeps idle HTTP connections 900 s instead of 5. Agentic clients idle
  longer than 5 s between turns, and a client reusing a pooled connection just as the server closes it loses that
  request (`ServerDisconnectedError` / connection reset / broken pipe on the client, nothing in the server log).

### TP8, DCP8 (8 GPUs, ~27 x 1M tokens of KV)

<!-- example: tp8-dcp8 -->
```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 VLLM_ROCM_USE_AITER_MHA=0 \
  VLLM_ROCM_USE_AITER_FP4BMM=0 VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
  VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 AITER_USE_FLYDSL_MOE_SORTING=1 \
  SAFETENSORS_FAST_GPU=1 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900
# TP8 only: our decode MoE up to 16 rows (vLLM's above), MoE CUDA graphs for eager mixed / prefill steps
export GLM_DEC_MOE_MAX=16 GLM_MOE_GRAPH=1
vllm serve amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --tensor-parallel-size 8 --decode-context-parallel-size 8 --cp-kv-cache-interleave-size 1 \
  --attention-config.sparse_mla_force_mqa true \
  --trust-remote-code --kv-cache-dtype fp8 --gpu-memory-utilization 0.9 --max-model-len 1048576 \
  --max-num-batched-tokens 16384 --max-num-seqs 256 --block-size 64 \
  --compilation-config '{"pass_config": {"fuse_rope_kvcache_cat_mla": true}, "use_inductor_graph_partition": true}' \
  --hf-overrides '{"use_index_cache": true, "index_topk_freq": 4, "index_share_for_mtp_iteration": false}' \
  --async-scheduling --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --enable-prefix-caching --reasoning-parser glm47 --tool-call-parser glm47 --enable-auto-tool-choice
```

### TP4, DCP4 (4 GPUs, ~10 x 1M tokens of KV)

<!-- example: tp4-dcp4 -->
```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 VLLM_ROCM_USE_AITER_MHA=0 \
  VLLM_ROCM_USE_AITER_FP4BMM=0 VLLM_ROCM_AITER_MOE_DISPATCH_POLICY=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
  VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 AITER_USE_FLYDSL_MOE_SORTING=1 \
  SAFETENSORS_FAST_GPU=1 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900
vllm serve amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --tensor-parallel-size 4 --decode-context-parallel-size 4 --cp-kv-cache-interleave-size 1 \
  --attention-config.sparse_mla_force_mqa true \
  --trust-remote-code --kv-cache-dtype fp8 --gpu-memory-utilization 0.9 --max-model-len 1048576 \
  --max-num-batched-tokens 16384 --max-num-seqs 256 --block-size 64 \
  --compilation-config '{"pass_config": {"fuse_rope_kvcache_cat_mla": true}, "use_inductor_graph_partition": true}' \
  --hf-overrides '{"use_index_cache": true, "index_topk_freq": 4, "index_share_for_mtp_iteration": false}' \
  --async-scheduling --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --enable-prefix-caching --reasoning-parser glm47 --tool-call-parser glm47 --enable-auto-tool-choice
```

Without DCP, drop `--decode-context-parallel-size`, `--cp-kv-cache-interleave-size` and
`--attention-config.sparse_mla_force_mqa`. The DCP features stay inert, and our low-concurrency decode path runs
(KV per GPU is then the whole latent: TP8 ~3 x 1M, TP4 ~2 x 1M).

Container notes:
- If the container sets `ROCPROFILER_QUEUE_INTERPOSITION=0`, `unset` it before serving. With it set, torch's
  profiler hooks add ~0.5 µs to every eager launch; only speed is affected.
- The plugin sets `DEBUG_HIP_DYNAMIC_QUEUES=0` (static HIP queues) unless you set it. With dynamic queues, the
  communication and compute streams can share a hardware queue at random, a 30-46 % slower server.

## Results with these configs

2026-11-23 (2026-11-28 where marked): fresh servers from the installed package on MI355X with a fresh kernel cache,
the container above. Several values in a cell are separate runs (successive builds).
- **TTFT:** a lone 200k-token prompt.
- **gsm8k:** 8-shot, all 1319 questions, 64 concurrent requests. One run's standard error is ~±0.009.
- **Needle:** 2 haystacks x 200k tokens x 32 needles.
- **Decode:** steady-state step time with 200k-token contexts; MTP accepts ~3.9 tokens a step.

| config | KV cache (tokens) | 200k TTFT | gsm8k | needle | decode 200k c16 / c32 step |
|---|---|---|---|---|---|
| TP8 DCP8 | 28.98M (28.75M on vLLM 0.34.1rc1.dev254) | 4.36 / 4.35 / 4.35 s; 2026-11-28 4.28 s | 0.880 / 0.889 / 0.895; 2026-11-28 0.889 | 64 / 64 (all runs) | 22.6 / 26.9 ms; 22.6 / 26.8 ms; with the 2026-11-23 decode kernels 21.7 / 26.3 ms; 2026-11-28 build (0.34.1rc1.dev254) 17.9 / 22.0 ms |
| TP4 DCP4 | 10.46M | 5.86 / 5.87 s | 0.896 / 0.891 | 64 / 64 (both runs) | |
| TP8 without DCP | 3.68M | 4.23 s | 0.902 | 64 / 64 | |

For reference, stock vLLM with the same recipe takes ~10.9 s for a 200k TTFT at TP4 and 9.40 s at TP8 (without DCP: stock can't run DCP here); stock TP8 decode at 200k c1 / c16 is 13.3 / 26.9 ms a step vs 9.5 / 17.6 ms with TP8 DCP8; a lone 1M-token prompt
takes 116.0 s stock vs 30.0 s with TP8 DCP8 and 123.4 s stock vs 40.0 s with TP4 DCP4 (2026-11-28). Every server started in ~1.5 min (weights in ~18 s), with 0 tracebacks.

## Knobs

`GLM_STACK=1` (default) sets the production defaults below unless they are already set; `GLM_STACK=0` sets none,
so only the features you enable run.

| env | default | what |
|---|---|---|
| `GLM_PLUGIN` | 1 | 0: the plugin does nothing (stock vLLM) |
| `GLM_PIPE`, `GLM_PIPE_SP`, `GLM_SP_DP` | 2, 1, 1 | prefill: 2 sub-batches, SDMA collectives, data-parallel attention (attention weights replicated: +~12 GiB per GPU at TP4) |
| `GLM_DCP`, `GLM_DCP_SP` | 1, 1 | DCP attention and its prefill path (active only with `--decode-context-parallel-size` > 1) |
| `GLM_SP_GRAPH`, `GLM_SP_GRAPH_MIN_FREE` | 2048, 4 | DCP steps of 256 up to that many rows (prefill tails on cached prefixes, mixed steps): padded to a row bucket, each layer's segment between two attention cores replayed as a CUDA graph (all buckets ~1.5-1.7 GiB a GPU); a bucket stays eager if its first capture would start below that much free device memory (GiB); 0: off |
| `GLM_DEC_IDX` | 1 | decode indexer: paged logits + exact top-2048 (odd MTP depths: each request's K read once per 4 of its rows) |
| `GLM_DEC_LIN`, `GLM_DEC_BMM` | 1, 1 | decode FP8 linears by our GEMVs (<= `GLM_DEC_LIN_MAX` = 64 rows), MLA absorption W_UK / W_UV (<= `GLM_DEC_BMM_MAX` = 128 rows) |
| `GLM_DEC_MOE`, `GLM_DEC_MOE_MAX` | 1, 32 | decode MoE (router + top-8 + experts) up to that many rows; TP8 config: 16 |
| `GLM_DEC_MOE_FUSED`, `DMOE_NT` | 1, 1 | the decode MoE at <= 16 rows as one persistent launch (256-CU devices); expert weights streamed by non-temporal loads |
| `GLM_DEC_MOE_AUX` | 1 | 17-128 rows (c8-c32 with MTP 3): our router + top-8 + sort in one launch in front of aiter's a4w4 expert stages |
| `GLM_DCP_DSM` | 1 | 8-512 rows (c2-c128 with MTP 3) under DCP: our 64-head decode sparse MLA (asm) instead of aiter's Triton `triton_sparse_mla_fwd`; `GLM_DCP_DSM_MIN` (8) its lower row bound |
| `GLM_DEC_LIN_DPG` / `GLM_DEC_LIN_DPG8` | 1 / 1 | the decode FP8 projections without split-K (`kernels/linear/dpg.py`): 33-64 rows from bf16 (the quant inside; `GLM_DEC_LIN_DPG_MIN` 33), 65-256 rows on vLLM's quantized rows in place of CK where ours wins (qkv_a always, the rest up to 128 rows) |
| `GLM_DCP_CBQ` | 1 | 17-256 rows under DCP (dcomm v1 rows, above `GLM_DCOMM_V2_MAX` 16): the combine also writes o_proj's input as fp8 + scales (vLLM's quant rule), o_proj skips its quant launch |
| `GLM_AR8_QIN` | 1 | 33-128 rows: the input norm (our all-reduce + norm) also writes qkv_a's input as fp8 + scales, qkv_a skips its quant |
| `GLM_AR8_FOLD` | 1 | o_proj (<= 16 rows, pure decode) + the post-attention all-reduce + norm in one launch (`kernels/allreduce/dgar.py`, bitwise; c2 / c4 -0.04 / -0.07 ms) |
| `GLM_AR8`, `GLM_AR8_MAX` | 1, 128 | decode all-reduce + residual + RMSNorm by our kernel at TP8 up to that many rows (the sentinel two-shot above `GLM_ARN8_TS3_MIN`=32; vLLM's above and at other TP sizes) |
| `GLM_DCOMM_VER` | 2 | DCP collectives' protocol for <= 16 rows (`GLM_DCOMM_V2_MAX`): 2 = the payload as the ready mark, 1 = data + flags (always above) |
| `GLM_DCP_UKQ` | 1 | DCP decode: W_UK over all heads writes the fp8 attention query itself (vLLM's fused_q folded in; index layers' query by `fqi`) |
| `GLM_DCP_QREP`, `GLM_DCP_UVFIRST`, `GLM_DCP_QREP_MIN` | 1, 1, 1 | DCP decode with the DP weight copies: q for all 64 heads on every rank (no query all-gather) and W_UV before the combine (256-wide partials), from `GLM_DCP_QREP_MIN` rows to 512 |
| `GLM_DCP_SG16` | 1 | DCP decode indexer at 33+ rows: each rank's local top-2048 scores cross the links as fp16 (every rank rounds its own row alike, so all ranks select from identical scores); 0: fp32 |
| `GLM_DCP_CB8` | 1 | DCP decode combine (the q8 path, 17+ rows): the attention partials cross the links in fp8 with per-slice scales (c64 -0.34 ms; gsm8k c64 within noise); 0: bf16 |
| `GLM_DCP_LSEL`, `GLM_DCP_GSEL` | 1, 1 | DCP decode indexer: the local top-2048 and the global select + slot conversion as single asm launches |
| `GLM_DCP_BMH` | 1 | DCP decode at 1-512 rows: W_UK over all 64 heads by our kernels (above 256 rows the GEMM-shaped `kernels/linear/dbg.py`), W_UV up to 256 rows (from kv_b's FP8 rows: +1 GiB a GPU; hipBLASLt above) |
| `GLM_DEC_LIN_DBM` | 1 | the wide decode projection (DCP's q_b over all 64 heads) at 65-512 rows by `kernels/linear/dbm.py` (all rows a CTA: each weight row read once) |
| `GLM_DCP_NRQ` | 1 | DCP decode at 33-512 rows: the q norm also writes q_b's input as fp8 + scales (`glm_nr.py`: vLLM's fused norm-rope for this config, + the quant); q_b and the indexer's wq_b skip their quant |
| `GLM_AR8_QIN_BIG` | 1 | above `GLM_AR8_MAX` rows: vLLM's all-reduce, then aiter's fused add + RMSNorm + FP8 group quant for qkv_a's input (one launch instead of norm + quant) |
| `GLM_MOE_GRAPH` | 0 | CUDA graphs of vLLM's MoE for eager steps of 17-4096 rows (host time of mixed steps); TP8 config: 1 |
| `GLM_GEMM_TUNED` | 1 | our tuned aiter FP8 blockscale GEMM configs, merged with aiter's into `~/.cache/glm_vllm/` (an explicit `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE` wins) |
| `DSLOAD` | 1 | faster weight loading (pinned staging, fewer torch threads during load) |
| `GLM_KERNEL_CACHE` | `~/.cache/vllm_glm53/kernels/<version>` | assembled kernel cache |

Diagnostics: `GLM_STATS=<s>` (the default of 60 logs the steps per path), `GLM_SYNC_CENSUS=1|2` (GPU syncs by call
site). The full list is in the module docstrings of `vllm_glm53/glm_*.py`.

## License

MIT (`LICENSE`). `vllm_glm53/kernels/mla/gumla.py` is derived from AITER (MIT); `NOTICE` has its license.
