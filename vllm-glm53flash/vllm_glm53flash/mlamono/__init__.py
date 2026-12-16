"""GLM-5.3-Flash MLA decode chain in few launches (gfx950, FlyDSL). The sparse
indexer (wq_b / wk / gates -> kpool update -> fp8 logits -> top-512 -> KV slot
indices) as one persistent launch (`idx.py`, `launch.IdxMono`); the decode
attention + W_UV as another (`post.py`)."""
