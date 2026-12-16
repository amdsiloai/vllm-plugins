# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# stages/dims.py), itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM)
# at 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/dims.py
"""GLM-5.3-Flash's MoE widths and a TP rank's share of them (the MoE sharded by
TP: every expert's intermediate split over the ranks, EP off)."""

from dataclasses import dataclass

from vllm.models.deepseek_v41.amd.mono.common.plan import Shard, padded

HIDDEN = 4096  # model dim
MOE_INTER = 2048  # a routed (and the shared) expert's intermediate width
ROUTED = 288  # routed experts: the gate's rows
TOPK_ROUTED = 8
SHARED_ID = ROUTED  # the shared expert, fused as expert 288 (GLM53F_SHX)
EXPERTS = ROUTED + 1  # w13 / w2 experts
TOPK = TOPK_ROUTED + 1  # picks a token: 8 routed + the shared one
SCALE = 2.5  # routed_scaling_factor (on the routed weights; the shared weighs 1)
LIMIT = 10.0  # swiglu_limit
ROWS = 16  # GEMV rows a task
UG_PART = 32  # intermediate columns of an ug task part: one MX group
GROUPS = HIDDEN // 32  # MX groups of a token's row
X4_WORDS = HIDDEN // 8  # MXFP4 words of a token's row


@dataclass(frozen=True, slots=True)
class Dims:
    tp: int

    def __post_init__(self):
        Shard(self.tp).split(MOE_INTER, "expert intermediate")
        assert self.inter % 128 == 0, self.inter

    @property
    def inter(self) -> int:
        """An expert's intermediate width on this rank (no padding)."""
        return MOE_INTER // self.tp

    @property
    def inter_real(self) -> int:
        return self.inter

    @property
    def mid_words(self) -> int:
        """MXFP4 words of a pick's intermediate row."""
        return self.inter // 8

    @property
    def mid_codes(self) -> int:
        return self.inter // 32

    @property
    def down_scale_cols(self) -> int:
        """w2_s's e8m0 columns: inter / 32, padded to a multiple of 8
        (aiter `e8m0_shuffle`)."""
        return padded(self.inter // 32, 8)
