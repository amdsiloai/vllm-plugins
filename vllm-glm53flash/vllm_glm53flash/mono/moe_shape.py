# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# stages/moe_shape.py), itself adapted from ROCm/ATOM
# (https://github.com/ROCm/ATOM) at 97359d6, MIT License, Copyright (C) 2026,
# Advanced Micro Devices, Inc.: atom/models/deepseek_v41/mono/kernels/moe_shape.py
"""The MoE launch's build key and route shape: what it is built for (`MoeBuild`),
and the task counts, placements and LDS route table that follow from its
routing (`RouteShape`), with the table's readers.

GLM-5.3-Flash: 288 routed experts, top-8 of sigmoid + bias, plus the shared
expert fused as expert 288 and pick 8 of every token (weight 1.0): the route
table is over 289 experts and 9 picks a token. 289 is not a multiple of 64, so
the table's per-wave chunks of 64 experts are 5 with the last one masked."""

from dataclasses import dataclass

import flydsl.expr as fx

from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, WAVES
from vllm.models.deepseek_v41.amd.mono.stages import moe_plan as mplan
from vllm.models.deepseek_v41.amd.mono.stages.gemv import TILE, token_tiles

from .dims import EXPERTS, HIDDEN, ROUTED, ROWS, TOPK, TOPK_ROUTED, UG_PART, Dims
from .router import PARTS as ROUTER_PARTS

ROUTER0 = 8  # the router's first task: past the xq tasks (a token each)
MASK_WORDS = 2  # an expert's token bitmap in the route table: tokens <= 64
MAX_TOKENS = 32 * MASK_WORDS
# the route stage's experts a lane: 288 = 4.5 x 64, the fifth slot masked
ROUTE_SLOTS = -(-ROUTED // 64)
DROWS = 256  # hidden rows a down item: 8 waves x 2 tiles of 16
D_ITEMS = HIDDEN // DROWS  # down items a slot


@dataclass(frozen=True, slots=True)
class MoeBuild:
    tokens: int
    tp: int = 2
    # FP4 groups (32 intermediate columns) an ug task (``RouteShape.ug_groups``)
    ug_groups: int = 2
    # the route stage also writes logits, ids and weights to the debug buffer
    debug: bool = False
    # every CTA stamps the 100 MHz clock at the end of each stage (``TL_STAGES``)
    timeline: bool = False
    # up to this many rows every CTA computes the routing itself from the
    # logits (no route stage, one hand-off less on the path to the experts)
    lroute: int = 0
    # the classic design (`moe_classic`), else the work queue (`moe`)
    classic: bool = False
    # the FFN seam in front (`seam.py`): input the o_proj partial + mHC state
    seam: bool = False
    # the next layer's attention seam behind (`seam.py` tail), in place of the reduce
    aseam: bool = False
    # the TP exchanges as plain words + a flag a task (`xpush.py`), else tagged pairs
    fpush: bool = False


@dataclass(frozen=True, slots=True)
class RouteShape:
    """A build's routing: `experts` (289, the fused shared one last), `topk`
    (9) a token of `tokens`, the task counts and placements that follow, and
    the route table `load_route` lays out in LDS: every token's (ids, weights),
    |U|, the experts of U, each (t, k)'s slot in U, each expert's slot, the picks
    in slot order and each slot's first position in it (past one token tile
    also each slot's first pick tile and each pick tile's slot)."""

    tokens: int
    tp: int
    ug_groups: int = 2
    local_route: bool = False
    seam: bool = False
    aseam: bool = False
    experts: int = EXPERTS
    topk: int = TOPK
    routed: int = ROUTED

    @property
    def dims(self) -> Dims:
        return Dims(self.tp)

    @property
    def ug_parts(self) -> int:
        """An expert's ug tasks (`moe_plan.ug_parts`)."""
        return mplan.ug_parts(self.dims.inter // UG_PART, self.ug_groups)

    @property
    def ug_k_slices(self) -> int:
        """The K slices of an ug task's waves: a wave a (group, 16-column half,
        slice)."""
        return WAVES // (2 * self.ug_groups)

    @property
    def picks(self) -> int:
        return self.tokens * self.topk

    @property
    def max_u(self) -> int:
        return min(self.picks, self.experts)

    @property
    def router_groups(self) -> tuple[int, int]:
        """`stage_router`'s token groups and their tokens: a group a token
        tile, as many as one round of CTAs holds."""
        per_group = self.routed // ROWS * ROUTER_PARTS
        groups = max(1, min(len(token_tiles(self.tokens)), BLOCKS // per_group))
        tokens = -(-self.tokens // groups)
        assert (groups - 1) * tokens < self.tokens
        return groups, tokens

    @property
    def router_tasks(self) -> int:
        # (token group, 16-row tile, K part): ``stage_router``
        return self.router_groups[0] * self.routed // ROWS * ROUTER_PARTS

    @property
    def router0(self) -> int:
        """Past the xq tasks (a token each from CTA 0)."""
        return max(ROUTER0, self.tokens)

    @property
    def route0(self) -> int:
        return self.router0 + self.router_tasks

    @property
    def item0(self) -> int:
        """The work queue's first round placement: past the route CTAs."""
        return self.route0 + max(8, self.tokens)

    @property
    def shared_tiles(self) -> int:
        """The shared expert's pick tiles (every token picks it)."""
        return len(token_tiles(self.tokens))

    @property
    def slot_units(self) -> bool:
        """An ug item covers every pick of its slot (`ug_groups` 1: the
        pipelined queue; past one token tile the x rows straight from scratch),
        else a pick tile of it."""
        return self.ug_groups == 1

    @property
    def ns_ug(self) -> int:
        """The queue's shared ug items: (shared unit, part), first."""
        return (1 if self.slot_units else self.shared_tiles) * self.ug_parts

    @property
    def ns(self) -> int:
        """The queue's routing-free items: shared ug, then shared down."""
        return self.ns_ug + D_ITEMS

    @property
    def tile_mode(self) -> bool:
        """One token tile: down by 16-row tiles, one a CTA over every slot, its
        w2 tiles prefetched into LDS (`moe.down_tile`); the queue holds ug items
        only. Past one tile: slot-major down items in the queue + a combine."""
        return False  # off: the prefetch's LDS-DMA waits serialize the ug

    @property
    def nfree(self) -> int:
        """The queue's items that need no route table."""
        return self.ns_ug if self.tile_mode else self.ns

    @property
    def max_routed(self) -> int:
        return min(TOPK_ROUTED * self.tokens, self.routed)

    @property
    def max_routed_units(self) -> int:
        """Routed ug units at most: slots, or past one token tile pick tiles."""
        if not self.multi or self.slot_units:
            return self.max_routed
        p = TOPK_ROUTED * self.tokens
        return min(p, self.max_routed + p // TILE)

    @property
    def cap(self) -> int:
        """The queue's items at most."""
        if self.tile_mode:
            return self.ns_ug + self.max_routed_units * self.ug_parts
        return self.ns + self.max_routed_units * self.ug_parts + self.max_routed * D_ITEMS

    @property
    def multi(self) -> bool:
        """More than one token tile: an ug task is a (tile of a slot's picks,
        part) (`stage_ug_tile`)."""
        return self.tokens > TILE

    @property
    def slot_tiles(self) -> int:
        """A slot's pick tiles at most (a token picks an expert once)."""
        return len(token_tiles(self.tokens))

    @property
    def max_tiles(self) -> int:
        """The pick tiles of U at most: a slot's partial tile each, then the
        whole tiles, and never more than a tile a pick."""
        return min(self.picks, self.max_u + self.picks // TILE)

    @property
    def tab_words(self) -> int:
        return self.tile_slot0 + self.max_tiles if self.multi else self.queue0 + 1

    @property
    def expert_slot0(self) -> int:
        """The route table's per-expert slots (a slot where the expert is in U)."""
        return 3 * self.picks + 1 + self.max_u

    @property
    def order0(self) -> int:
        """The picks (t topk + k) in slot order, a slot's ascending."""
        return self.expert_slot0 + self.experts

    @property
    def first0(self) -> int:
        """Each slot's first position in the pick order, then the pick count."""
        return self.order0 + self.picks

    @property
    def mask0(self) -> int:
        """Each expert's tokens that picked it, a bit a token (`MASK_WORDS`)."""
        return self.first0 + self.max_u + 1

    @property
    def queue0(self) -> int:
        """The ug task this CTA took from the queue (`take_ug_task`)."""
        return self.mask0 + MASK_WORDS * self.experts

    @property
    def tile_first0(self) -> int:
        """Past one token tile: each slot's first pick tile, then their count."""
        return self.queue0 + 1

    @property
    def tile_slot0(self) -> int:
        """Past one token tile: each pick tile's slot of U."""
        return self.tile_first0 + self.max_u + 1

    @property
    def tile_picks(self) -> int:
        """An ug task's picks at most: past one token tile a task takes one pick
        tile of TILE picks."""
        return min(self.tokens, TILE)

    def route_w(self, tab, s, t, k):
        return fx.ptr_load(tab + (t * 2 * self.topk + self.topk + k)).bitcast(
            fx.Float32
        )

    def pick_w(self, tab, p):
        """The route weight of pick `p` (t topk + k)."""
        return fx.ptr_load(tab + (p + (p // self.topk + 1) * self.topk)).bitcast(
            fx.Float32
        )

    def n_union(self, tab, s):
        return fx.ptr_load(tab + 2 * s * self.topk)

    def union_expert(self, tab, s, u):
        return fx.ptr_load(tab + (2 * s * self.topk + 1 + u))

    def slot_first(self, tab, u):
        return fx.ptr_load(tab + (self.first0 + u))

    def pick_at(self, tab, i):
        return fx.ptr_load(tab + (self.order0 + i))

    def tile_first(self, tab, u):
        return fx.ptr_load(tab + (self.tile_first0 + u))

    def tile_slot(self, tab, i):
        return fx.ptr_load(tab + (self.tile_slot0 + i))


def route_shape(key: MoeBuild) -> RouteShape:
    assert 1 <= key.tokens <= MAX_TOKENS, key.tokens
    return RouteShape(key.tokens, key.tp, key.ug_groups, key.tokens <= key.lroute, key.seam,
                      key.aseam)
