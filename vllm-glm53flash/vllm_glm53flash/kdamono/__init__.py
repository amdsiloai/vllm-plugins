"""GLM-5.3-Flash one-launch KDA decode layer (gfx950, FlyDSL): in_proj + f_b ->
conv, gate, l2norm, delta rule (states in place) -> g_b + gated RMSNorm ->
o_proj, one persistent launch a layer and rank (`launch.KdaMono`). Built on
vLLM's DeepSeek-V4.1 mono decode framework (`common`, imported), adapted from
ROCm/ATOM's V4.1 mono decode (MIT)."""
