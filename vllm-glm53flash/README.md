# vllm-glm53flash: GLM-5.3-Flash (MXFP4) on MI355X, as a vLLM plugin

A vLLM general plugin with our own gfx950 kernels for
[`amd/GLM-5.3-Flash-Quark-MXFP4`](https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4) (vLLM's `glm5next` model):

- **Prefill:** the KDA (linear attention) chunked prefill with its short convolution fused into the chunk prologue,
  our sparse MLA prefill kernel, the KDA input projection and output norm by our GEMM / norm kernels, a one-pass mHC
  (hyper-connection) kernel, tuned MoE and FP8 GEMM tables.
- **Decode:** one-launch kernels for the decode MoE, the KDA decode layer and the sparse indexer + MLA decode
  attention (TP 2 / 4), the MTP verify step's KDA recurrence, a vocab-parallel greedy argmax for the drafts.
- **TP 2 / 4:** sequence-parallel prefill (reduce-scatter / all-gather in place of the all-reduces).

A testing build: install it from a checkout of this repository.

## Requirements

- AMD Instinct MI355X (gfx950); 1, 2 or 4 GPUs.
- A ROCm vLLM container. Tested on `vllm/vllm-openai-rocm:v0.35.0`.
- ROCm's `hipcc`, `clang` and `ld.lld` (in the ROCm vLLM containers). Our kernels are built on first use and cached
  in `~/.cache/vllm_glm53flash/kernels` (`GLM53F_KERNEL_CACHE` overrides).

The plugin checks at start-up that the vLLM internals it hooks still have the expected shape. A feature whose
internals changed is not installed (an error is logged), so a newer vLLM degrades to stock paths rather than running
wrong.

## Install

Inside a ROCm vLLM container (Requirements; tested on `vllm/vllm-openai-rocm:v0.35.0`), in the repository's
`vllm-glm53flash` directory:

```bash
pip install --no-deps --no-build-isolation .
```

`--no-deps`: vLLM, torch, triton and aiter come with the container (nothing is pinned); `--no-build-isolation`: the
container's setuptools builds it (no download).

Installed means enabled: every `vllm serve` / `vllm.LLM` in that environment loads it (`vllm.general_plugins` entry
point `glm53flash`). For any other model the plugin stays inactive. Check the server log for:

```
glm53flash: validated stack tp2-mtp (TP 2, DP 1, mtp depth 3): 40 GLM53F defaults set
glm53flash: vllm-glm53flash <version> registered (pid ...)
```

`GLM53F_PLUGIN=0` disables the plugin for one run (stock vLLM). `pip uninstall vllm-glm53flash` removes it.

## Run configs

The configs below are validated as written, and also with prefix caching off (replace `--enable-prefix-caching` with
`--no-enable-prefix-caching`) and without MTP (drop the `--speculative-config` line). They use the model's MXFP4
checkpoint with bf16 KV cache, 256k context and 16k-token prefill chunks. **Text input only:** the model also takes
images and video, but the configs turn that off (`--limit-mm-per-prompt '{"image": 0, "video": 0}'`), and image /
video input is not validated with the plugin.

The `export` lines are vLLM / aiter settings of the validated configs: AITER kernels, the fused shared expert, and
at TP 2 the INT8 quick all-reduce (at TP 4 it stays exact: `NONE`).
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` is optional: it skips vLLM's CUDA-graph memory estimate at start-up,
so the server starts faster and gets a little more KV cache, without that margin against running out of memory.

Container note: if the container sets `ROCPROFILER_QUEUE_INTERPOSITION=0`, `unset` it before serving. With it set,
torch's profiler hooks add ~0.5 µs to every eager launch; only speed is affected.

### TP1 (1 GPU)

<!-- example: tp1-mtp -->
```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 SAFETENSORS_FAST_GPU=1 \
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
vllm serve amd/GLM-5.3-Flash-Quark-MXFP4 --tensor-parallel-size 1 \
  --kv-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --max-model-len 258048 --max-num-seqs 256 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --enable-chunked-prefill --enable-prefix-caching \
  --reasoning-parser glm45 --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

### TP2 (2 GPUs)

<!-- example: tp2-mtp -->
```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 SAFETENSORS_FAST_GPU=1 \
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT8
vllm serve amd/GLM-5.3-Flash-Quark-MXFP4 --tensor-parallel-size 2 \
  --kv-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --max-model-len 258048 --max-num-seqs 256 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --enable-chunked-prefill --enable-prefix-caching \
  --reasoning-parser glm45 --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

### TP4 (4 GPUs)

<!-- example: tp4-mtp -->
```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 SAFETENSORS_FAST_GPU=1 \
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
vllm serve amd/GLM-5.3-Flash-Quark-MXFP4 --tensor-parallel-size 4 \
  --kv-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --max-model-len 258048 --max-num-seqs 256 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --enable-chunked-prefill --enable-prefix-caching \
  --reasoning-parser glm45 --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

## Validated configs and tunables

The plugin picks its defaults (a "stack" of `GLM53F_*` features) from the server's TP size and whether MTP is on:
validated are TP 1, 2 and 4, each with and without MTP. Everything else is a tunable and doesn't change the stack:
MTP depth (validated with 3; another depth runs the same stack and logs a note), `--max-num-seqs`,
`--max-num-batched-tokens`, `--max-model-len` (validated to 256k), prefix caching, memory utilization.

For any other (unvalidated) config (other TP sizes, data parallelism, other speculative methods) the plugin then
runs only the features you enable explicitly and logs a warning.

## Knobs

| env | default | what |
|---|---|---|
| `GLM53F_PLUGIN` | 1 | 0: the plugin does nothing (stock vLLM) |
| `GLM53F_STACK` | 1 | 0: no stack defaults; only the `GLM53F_*` features you set run |
| `GLM53F_<feature>` | the stack's | an explicit value always wins over the stack (e.g. `GLM53F_MLA_OWN=0`) |
| `GLM53F_KERNEL_CACHE` | `~/.cache/vllm_glm53flash/kernels` | built kernel cache |

## Results with these configs

Fresh servers from the installed package (fresh kernel cache) on `vllm/vllm-openai-rocm:v0.35.0`, the run configs above verbatim (`-nopc`: prefix caching off, `ns`: without MTP); stock = the same command with `GLM53F_PLUGIN=0`.
- **gsm8k:** 8-shot, all 1319 questions, 128 concurrent requests; mean of 5 runs (stock: 3).
- **Logprobs:** teacher-forced long documents (32k / 64k / 128k tokens), the worst of 8 windows' mean log-probability difference to an fp32 reference (nats / token); the median of 3 runs (lower is better).
- **RULER:** NIAH single / multikey / multivalue at 64k and 128k, 40 samples each: the lowest score.
- **Needles:** 2 haystacks x 64k / 128k x 16 needles. **Chaos:** 10 min of random traffic with aborts and needle canaries (with prefix caching: a second run on cached haystacks).

Each cell: plugin / stock vLLM (the same image and command, plugin off).

| config | gsm8k | logprobs: worst window vs fp32 (median of runs) | RULER (lowest) | needles | chaos | MTP acceptance |
|---|---|---|---|---|---|---|
| tp1-mtp-pc | 0.9058 / 0.9075 | 0.0129 / 0.0152 | 0.9938 / 0.9938 | 1.0000 / 1.0000 | pass | 3.3840 / 3.3890 |
| tp1-mtp-nopc | 0.9052 / 0.9121 | 0.0106 / 0.0099 | 0.9938 / 0.9875 | 1.0000 / 1.0000 | pass | 3.3830 / 3.3840 |
| tp1-ns-pc | 0.9084 / 0.9143 | 0.0142 / 0.0147 | 1.0000 / 0.9812 | 1.0000 / 1.0000 | pass | - |
| tp1-ns-nopc | 0.9055 / 0.9095 | 0.0133 / 0.0114 | 1.0000 / 0.9875 | 1.0000 / 1.0000 | pass | - |
| tp2-mtp-pc | 0.9137 / 0.9136 | 0.0179 / 0.0129 | 0.9875 / 0.9938 | 1.0000 / 1.0000 | pass | 3.3820 / 3.3910 |
| tp2-mtp-nopc | 0.9075 / 0.9164 | 0.0164 / 0.0214 | 0.9938 / 0.9875 | 1.0000 / 1.0000 | pass | 3.3850 / 3.3860 |
| tp2-ns-pc | 0.9096 / 0.9103 | 0.0136 / 0.0112 | 0.9938 / 0.9938 | 1.0000 / 1.0000 | pass | - |
| tp2-ns-nopc | 0.9116 / 0.9065 | 0.0193 / 0.0198 | 0.9812 / 0.9875 | 1.0000 / 1.0000 | pass | - |
| tp4-mtp-pc | 0.9066 / 0.8969 | 0.0124 / 0.0119 | 1.0000 / 0.9875 | 1.0000 / 1.0000 | pass | 3.3840 / 3.3580 |
| tp4-mtp-nopc | 0.9155 / 0.9108 | 0.0089 / 0.0082 | 0.9812 / 0.9875 | 1.0000 / 1.0000 | pass | 3.3870 / 3.3880 |
| tp4-ns-pc | 0.9084 / 0.9055 | 0.0132 / 0.0106 | 0.9750 / 0.9938 | 1.0000 / 1.0000 | pass | - |
| tp4-ns-nopc | 0.9081 / 0.9042 | 0.0114 / 0.0113 | 0.9812 / 0.9938 | 1.0000 / 1.0000 | pass | - |

Robustness (tp1-mtp-pc, tp2-mtp-pc, tp4-mtp-pc): greedy gsm8k across concurrencies 1-65, edge requests, stalled and killed processes, 2 h soak with accuracy before / after, KV pressure with preemption: all passed.

## License

MIT (see `LICENSE`); third-party code: `NOTICE`.
