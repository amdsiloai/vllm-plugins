"""GLM-5.3-Flash one-launch decode MoE (gfx950, FlyDSL): xq -> router -> route ->
ug -> down -> TP all-reduce in one persistent launch a layer and rank.

Adapted from vLLM's DeepSeek-V4.1 mono decode layer
(`vllm/models/deepseek_v41/amd/mono`), itself adapted from ROCm/ATOM's V4.1 mono
decode (MIT). The generic framework (`common`: execution model, tagged mailbox,
wave ops, MX helpers, peer memory) is imported from the vLLM package as is; the
stages that carry DeepSeek constants or logic are copied here and adapted:
`dims`, `router`, `moe_shape`, `moe`, and the host side `launch`.
"""
