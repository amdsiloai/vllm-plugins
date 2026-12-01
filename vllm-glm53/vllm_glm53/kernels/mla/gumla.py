# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Union-gather sparse MLA for prefill, trimmed from aiter's Gluon fp8 sparse MLA
(aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla_fp8, MIT): its tile pipeline, layouts and MFMAs
unchanged; a program serves a group of R consecutive query rows as one query of R x 16 "heads" (the rows' q are
adjacent: q.view(N / R, R * 16, 576)), its key list is the group's union (kernels/mla/umla.py build_union) and each
score is masked to the keys its row selected (a per-key R-bit mask, loaded a tile ahead). Kept: flat key ids, fp8 q,
one loop, no splits / sinks / LSE / epilogue.
"""

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core as _gl_core
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla import (
    _epilogue_store,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.common_utils import strip_annotate

LOG2E: gl.constexpr = gl.constexpr(1.4426950408889634)
LN2: gl.constexpr = gl.constexpr(0.6931471805599453)
E4M3_MAX: gl.constexpr = gl.constexpr(448.0)
_LOG2_E4M3_MAX = math.log2(448.0)
BN: gl.constexpr = gl.constexpr(64)  # keys per tile
D: gl.constexpr = gl.constexpr(512)  # latent width = V width
INV_ROPE_DIM: gl.constexpr = gl.constexpr(64)  # dims the output's inverse RoPE turns

# Triton 3.8 spells shared_memory_descriptor.reinterpret as _reinterpret and has
# no gl.amd.hint.sched_barrier (sched_barrier falls back to an asm fence); both
# settled at compile time.
_HAS_REINTERPRET = gl.constexpr(
    hasattr(_gl_core.shared_memory_descriptor, "reinterpret")
)
_HAS_SCHED_BARRIER = gl.constexpr(
    hasattr(gl.amd, "hint") and hasattr(gl.amd.hint, "sched_barrier")
)


@gluon.jit
def sched_barrier():
    if _HAS_SCHED_BARRIER:
        gl.amd.hint.sched_barrier()
    else:
        # Triton 3.8 has no sched_barrier. An empty asm fence keeps memory ops in
        # place but not MFMAs, so the K read-ahead only partly holds there.
        fence_l: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        gl.inline_asm_elementwise(
            "; fence", "=v,v", [gl.full([64], 0, gl.int32, fence_l)], dtype=gl.int32,
            is_pure=False, pack=1,
        )  # fmt: skip


# The loop's f32 math as unpacked VOP3 ops. Left to itself LLVM pairs them into
# v_pk_*, which cannot issue while an MFMA is in flight; these can, and two waves
# can dual-issue them.
@gluon.jit
def fma(a, b, c):
    return gl.inline_asm_elementwise(
        "v_fma_f32 $0, $1, $2, $3", "=v,v,v,v", [a, b, c], dtype=gl.float32,
        is_pure=True, pack=1,
    )  # fmt: skip


@gluon.jit
def mul(a, b):
    return gl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32, is_pure=True,
        pack=1,
    )  # fmt: skip


@gluon.jit
def add(a, b):
    return gl.inline_asm_elementwise(
        "v_add_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32, is_pure=True,
        pack=1,
    )  # fmt: skip


# For operands a v_exp_f32 may have just written: LLVM pads the trans forwarding
# hazard for its own instructions but not for inline asm, which reads stale lanes.
@gluon.jit
def add_after_trans(a, b):
    return gl.inline_asm_elementwise(
        "s_nop 0\n\tv_add_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32,
        is_pure=True, pack=1,
    )  # fmt: skip


@gluon.jit
def fma_after_trans(a, b, c):
    return gl.inline_asm_elementwise(
        "s_nop 0\n\tv_fma_f32 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
        dtype=gl.float32, is_pure=True, pack=1,
    )  # fmt: skip


@gluon.jit
def relayout(smem, layout: gl.constexpr):
    """The same LDS bytes under another shared layout."""
    if _HAS_REINTERPRET:
        r = smem.reinterpret(smem.dtype, smem.shape, layout)
    else:
        r = smem._reinterpret(smem.dtype, smem.shape, layout)
    return r


@aggregate
@strip_annotate
class Config:
    """Compile-time shape and layouts. Shared layouts end in _SH, distributed
    ones in _L."""

    BLOCK_H: gl.constexpr  # heads per program
    NUM_WARPS: gl.constexpr
    ROPE_TAIL: gl.constexpr  # RoPE bytes after the 512 latent bytes
    LAZY_LOG2: gl.constexpr
    ADDR64: gl.constexpr  # cache past 2 GB
    BLOCK_M: gl.constexpr  # MFMA rows, max(BLOCK_H, 16)
    QK_KEY_WAVES: gl.constexpr  # waves sharing a tile's keys in QK
    WHOLE_ROWS: gl.constexpr  # QK_KEY_WAVES == 1
    P_SCALE_LOG2: gl.constexpr
    INV_P_SCALE: gl.constexpr
    QK_MFMA: gl.constexpr
    ROPE_MFMA: gl.constexpr
    PV_MFMA: gl.constexpr
    PV_SCALED: gl.constexpr  # 32x32x64 scaled PV, else 16x16x32
    PV_K_WIDTH: gl.constexpr
    GATHER_L: gl.constexpr
    GATHER_ROPE_L: gl.constexpr
    K_SH: gl.constexpr  # ring tile as written and read as K
    V_SH: gl.constexpr  # ring tile read as V^T
    ROPE_SH: gl.constexpr
    P_SH: gl.constexpr  # P as the softmax writes it
    P_PV_SH: gl.constexpr  # P as PV reads it
    ROW_L: gl.constexpr  # one value per head
    KEY_L: gl.constexpr  # one value per gathered key
    WIDE_L: gl.constexpr  # [BLOCK_M, 512], 16 B per lane

    @gluon.constexpr_function
    def __init__(self, BLOCK_H, NUM_WARPS, ROPE_TAIL, LAZY_LOG2, ADDR64):
        BLOCK_M = max(BLOCK_H, 16)
        head_waves = min(NUM_WARPS, BLOCK_M // 16)
        key_waves = NUM_WARPS // head_waves
        qk = gl.amd.AMDMFMALayout(4, [16, 16, 128], True, [head_waves, key_waves])
        # LDS image of a [64, 512] tile: a 16 B run of dims, then 1 KB blocks with a
        # pad after each. The bit orders keep the 32-lane passes of the K reads
        # (ds_read_b128) and V^T reads (ds_read_b64_tr_b8) on distinct banks.
        if BLOCK_M >= 32:
            # 32x32x64 scaled PV; key3 is block bit 3, moved 256 B by the 32 B pad
            pv = gl.amd.AMDMFMALayout(
                4, [32, 32, 64], True, [1, NUM_WARPS],
                tiles_per_warp=[1, 512 // 32 // NUM_WARPS],
            )  # fmt: skip
            pv_k_width = 16
            pad = 32
            kv = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [0, 32],
                  [0, 64], [0, 128], [0, 256], [16, 0], [8, 0], [32, 0]]  # fmt: skip
            vv = kv
            pp = None
        else:
            # 16x16x32 PV, whose V^T pass varies key3: read V and P with key bits 3
            # and 4 swapped (the same permutation on both, so PV is unchanged)
            pv = gl.amd.AMDMFMALayout(
                4, [16, 16, 32], True, [1, NUM_WARPS],
                tiles_per_warp=[1, 512 // 16 // NUM_WARPS],
            )  # fmt: skip
            pv_k_width = 8
            pad = 16
            kv = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [0, 32],
                  [0, 64], [16, 0], [0, 128], [0, 256], [32, 0], [8, 0]]  # fmt: skip
            vv = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [0, 32],
                  [0, 64], [8, 0], [0, 128], [0, 256], [32, 0], [16, 0]]  # fmt: skip
            pp = [[0, 1], [0, 2], [0, 4], [0, 16], [0, 8], [0, 32]]
            pp = pp + [[1 << i, 0] for i in range(BLOCK_M.bit_length() - 1)]
        k_sh = gl.PaddedSharedLayout([[1024, pad]], kv, [], [64, 512])
        p_sh = gl.PaddedSharedLayout.with_identity_for(
            [[64, 16]], [BLOCK_M, 64], [1, 0]
        )
        # A lane per 16 B of a 1 KB block. Dims come before keys on registers, since
        # register order is issue order and an early key bit makes the next gather
        # wait on all of them.
        warp_bits = NUM_WARPS.bit_length() - 1
        block = sorted(kv[10:], key=lambda b: b[0] != 0)
        reg_blocks = len(block) - warp_bits
        gather = gl.DistributedLinearLayout(
            reg_bases=kv[:4] + block[:reg_blocks],
            lane_bases=kv[4:10],
            warp_bases=block[reg_blocks:],
            block_bases=[],
            shape=[64, 512],
        )
        rope_sh = k_sh
        gather_rope = gather
        if ROPE_TAIL > 0:
            assert ROPE_TAIL == 64 and key_waves > 1, "the RoPE tile needs key waves"
            rb = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0], [0, 16],
                  [0, 32], [16, 0], [32, 0]]  # fmt: skip
            rope_sh = gl.PaddedSharedLayout([[1024, 16]], rb, [], [64, ROPE_TAIL])
            # the tail has two block bits, so waves 4-7 copy the same bytes again
            nr = min(warp_bits, 2)
            gather_rope = gl.DistributedLinearLayout(
                reg_bases=rb[:4] + rb[10:][: 2 - nr],
                lane_bases=rb[4:10],
                warp_bases=rb[10:][2 - nr :] + [[0, 0]] * (warp_bits - nr),
                block_bases=[],
                shape=[64, ROPE_TAIL],
            )

        self.BLOCK_H = gl.constexpr(BLOCK_H)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        self.ROPE_TAIL = gl.constexpr(ROPE_TAIL)
        self.LAZY_LOG2 = gl.constexpr(LAZY_LOG2)
        self.ADDR64 = gl.constexpr(ADDR64)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.QK_KEY_WAVES = gl.constexpr(key_waves)
        self.WHOLE_ROWS = gl.constexpr(key_waves == 1)
        self.P_SCALE_LOG2 = gl.constexpr(_LOG2_E4M3_MAX - LAZY_LOG2)
        self.INV_P_SCALE = gl.constexpr(2.0 ** (LAZY_LOG2 - _LOG2_E4M3_MAX))
        self.QK_MFMA = gl.constexpr(qk)
        self.ROPE_MFMA = gl.constexpr(
            gl.amd.AMDMFMALayout(4, [16, 16, 32], True, [head_waves, key_waves])
        )
        self.PV_MFMA = gl.constexpr(pv)
        self.PV_SCALED = gl.constexpr(BLOCK_M >= 32)
        self.PV_K_WIDTH = gl.constexpr(pv_k_width)
        self.GATHER_L = gl.constexpr(gather)
        self.GATHER_ROPE_L = gl.constexpr(gather_rope)
        self.K_SH = gl.constexpr(k_sh)
        self.V_SH = gl.constexpr(
            gl.PaddedSharedLayout([[1024, pad]], vv, [], [64, 512])
        )
        self.ROPE_SH = gl.constexpr(rope_sh)
        self.P_SH = gl.constexpr(p_sh)
        if pp is None:
            self.P_PV_SH = gl.constexpr(p_sh)
        else:
            self.P_PV_SH = gl.constexpr(
                gl.PaddedSharedLayout([[64, 16]], pp, [], [BLOCK_M, 64])
            )
        self.ROW_L = gl.constexpr(gl.SliceLayout(1, qk))
        self.KEY_L = gl.constexpr(gl.SliceLayout(1, gather))
        self.WIDE_L = gl.constexpr(
            gl.BlockedLayout([1, 8], [1, 64], [NUM_WARPS, 1], [1, 0])
        )




@gluon.jit
def load_row_ids(ix, k, n, KL: gl.constexpr):
    """Start loading the row ids of keys k .. k + 64, clamped to n - 1 (flat ids)."""
    kg = gl.arange(0, BN, layout=KL)
    return (gl.amd.cdna4.buffer_load(ix[0], gl.minimum(k + kg, n - 1)),)


@gluon.jit
def resolve_row_ids(ix, r, KL: gl.constexpr):
    return r[0]


@gluon.jit
def load_bits(cfg, msk_ptr, k, n):
    """The row-membership bits of keys k .. k + 64 (0 past n), one per score column."""
    kc = k + gl.arange(0, BN, layout=gl.SliceLayout(0, cfg.QK_MFMA))
    return gl.amd.cdna4.buffer_load(msk_ptr, gl.minimum(kc, n - 1), mask=kc < n).to(gl.int32)


@gluon.jit
def copy_rows(
    dst, kv_ptr, rid, cols, PITCH: gl.constexpr, OFF: gl.constexpr, ADDR64: gl.constexpr
):
    """Bytes OFF + cols of rows rid (row pitch PITCH) into dst, no commit."""
    if ADDR64:
        # a 64-bit row base: buffer offsets are i32
        rp = kv_ptr + rid.to(gl.int64) * PITCH + OFF
        gl.amd.cdna4.async_copy.global_load_to_shared(dst, rp[:, None] + cols[None, :])
    else:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dst, kv_ptr, (rid * PITCH + OFF)[:, None] + cols[None, :]
        )


@gluon.jit
def gather_tile(cfg, kv_dst, rope_dst, kv_ptr, ix, r, cols):
    """One tile into a ring slot (latent and RoPE tail), as one commit group."""
    rid = resolve_row_ids(ix, r, cfg.KEY_L)
    PITCH: gl.constexpr = D + cfg.ROPE_TAIL
    copy_rows(kv_dst, kv_ptr, rid, cols[0], PITCH, 0, cfg.ADDR64)
    if cfg.ROPE_TAIL > 0:
        rid_r = gl.convert_layout(rid, gl.SliceLayout(1, cfg.GATHER_ROPE_L))
        copy_rows(rope_dst, kv_ptr, rid_r, cols[1], PITCH, D, cfg.ADDR64)
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def mask_tail(S, k0, end):
    """-inf on the keys k0 + column of S past end (the row's last tile only)."""
    kcol = gl.arange(0, S.shape[1], layout=gl.SliceLayout(0, S.type.layout))
    if k0 + S.shape[1] > end:
        S = gl.where((k0 + kcol < end)[None, :], S, float("-inf"))
    return S


@gluon.jit
def qk_tile(cfg, kvt, q_dot):
    """Scores of the whole tile: 16x16x128 scaled MFMAs, unit scales."""
    k_op: gl.constexpr = gl.DotOperandLayout(1, cfg.QK_MFMA, 16)
    k = kvt.permute([1, 0]).load(k_op)
    acc = gl.zeros([q_dot.shape[0], BN], gl.float32, cfg.QK_MFMA)
    return gl.amd.cdna4.mfma_scaled(
        q_dot, None, "e4m3", k.to(gl.float8e4nv, bitcast=True), None, "e4m3", acc
    )


@gluon.jit
def k_chunk(cfg, kvt, i: gl.constexpr, NK: gl.constexpr):
    """K chunk i of the tile, as the QK MFMA's B operand: keys (i // 4) * NK ..
    + NK, dims (i % 4) * 128 .. + 128."""
    k_op: gl.constexpr = gl.DotOperandLayout(1, cfg.QK_MFMA, 16)
    kc = kvt.slice((i // 4) * NK, NK, dim=0).slice((i % 4) * 128, 128, dim=1)
    return kc.permute([1, 0]).load(k_op).to(gl.float8e4nv, bitcast=True)


@gluon.jit
def qk_halves(cfg, kvt, qc):
    """Scores of the tile's two 32-key halves, one accumulator each, q in 128-dim
    chunks qc. Each K chunk is read before the previous chunk's MFMAs; the fences
    hold that order, since left alone LLVM moves every read down to its MFMA and
    waits lgkmcnt(0) there."""
    HB: gl.constexpr = BN // 2
    S0 = gl.zeros([qc[0].shape[0], HB], gl.float32, cfg.QK_MFMA)
    S1 = S0
    k = k_chunk(cfg, kvt, 0, HB)
    for i in gl.static_range(8):
        kn = k
        if i + 1 < 8:
            kn = k_chunk(cfg, kvt, i + 1, HB)
        sched_barrier()
        if i < 4:
            S0 = gl.amd.cdna4.mfma_scaled(qc[i], None, "e4m3", k, None, "e4m3", S0)
        else:
            S1 = gl.amd.cdna4.mfma_scaled(qc[i - 4], None, "e4m3", k, None, "e4m3", S1)
        sched_barrier()
        k = kn
    return S0, S1


@gluon.jit
def tile_scores(cfg, kvt, ropet, q, k0, end):
    """(S0, S1, row max): the two 32-key halves with WHOLE_ROWS, else the whole
    tile in S0 (S1 = S0)."""
    if cfg.WHOLE_ROWS:
        # K read-ahead only here: with key waves the fences and chunked q cost more
        HB: gl.constexpr = BN // 2
        S0, S1 = qk_halves(cfg, kvt, q[0])
        S0 = mask_tail(S0, k0, end)
        S1 = mask_tail(S1, k0 + HB, end)
        mx = gl.maximum(gl.max(S0, axis=1), gl.max(S1, axis=1))
    else:
        S0 = qk_tile(cfg, kvt, q[0])
        if cfg.ROPE_TAIL > 0:
            kr_op: gl.constexpr = gl.DotOperandLayout(1, cfg.ROPE_MFMA, 8)
            kr = ropet.permute([1, 0]).load(kr_op).to(gl.float8e4nv, bitcast=True)
            # Its own accumulator, added after: chaining onto S0 makes this MFMA
            # read another shape's MFMA result, a hazard Triton 3.8's LLVM pads
            # with no wait states (nondeterministic scores).
            sr = gl.amd.cdna4.mfma(
                q[1], kr, gl.zeros(S0.shape, gl.float32, cfg.ROPE_MFMA)
            )
            S0 = S0 + gl.convert_layout(sr, cfg.QK_MFMA)
        S0 = mask_tail(S0, k0, end)
        S1 = S0
        mx = gl.max(S0, axis=1)
    return S0, S1, mx


@gluon.jit
def softmax_to_lds(cfg, S0, S1, mx, c, m_i, l_i, p_smem, alpha_smem):
    """Writes P (e4m3) and the rescale alpha to LDS, returns (m, l). l is
    [BLOCK_M], or with key waves a [BLOCK_M, 64] sum reduced at the end."""
    # c > 0, so the max of the scaled scores is the scaled max
    m_cand = gl.maximum(m_i, mx * c)
    m_new = gl.where(m_cand > m_i + cfg.LAZY_LOG2, m_cand, m_i)
    # A row with no key so far keeps m = -inf: subtract 0, rescale by 1.
    live = m_new > float("-inf")
    alpha = gl.where(live, gl.exp2(m_i - m_new), 1.0)
    m_sub = gl.where(live, m_new - cfg.P_SCALE_LOG2, 0.0)
    c2 = gl.broadcast(c[:, None], S0)[0]
    nm = gl.broadcast(-m_sub[:, None], S0)[0]
    p0 = gl.exp2(fma(S0, c2, nm))
    if cfg.WHOLE_ROWS:
        HB: gl.constexpr = BN // 2
        p1 = gl.exp2(fma(S1, c2, nm))
        l_i = fma(l_i, alpha, gl.reduce(add_after_trans(p0, p1), 1, add))
        p_smem.slice(0, HB, dim=1).store(
            p0.to(gl.float8e4nv).to(gl.uint8, bitcast=True)
        )
        p_smem.slice(HB, HB, dim=1).store(
            p1.to(gl.float8e4nv).to(gl.uint8, bitcast=True)
        )
    else:
        # deferred row sum: no cross-wave reduction per tile
        l_i = fma_after_trans(l_i, gl.broadcast(alpha[:, None], S0)[0], p0)
        p_smem.store(p0.to(gl.float8e4nv).to(gl.uint8, bitcast=True))
    alpha_smem.store(alpha)
    return m_new, l_i


@gluon.jit
def tile_pv(cfg, kvt, p_smem, alpha_smem, acc):
    """acc * alpha + P V, once a barrier has published P."""
    # a uniform branch: on most tiles no row max moved
    alpha = alpha_smem.load(gl.SliceLayout(1, cfg.PV_MFMA))
    if gl.min(alpha, axis=0) < 1.0:
        acc = mul(acc, gl.broadcast(alpha[:, None], acc)[0])
    p_op: gl.constexpr = gl.DotOperandLayout(0, cfg.PV_MFMA, cfg.PV_K_WIDTH)
    v_op: gl.constexpr = gl.DotOperandLayout(1, cfg.PV_MFMA, cfg.PV_K_WIDTH)
    v = relayout(kvt, cfg.V_SH).load(v_op).to(gl.float8e4nv, bitcast=True)
    p = relayout(p_smem, cfg.P_PV_SH).load(p_op).to(gl.float8e4nv, bitcast=True)
    if cfg.PV_SCALED:
        acc = gl.amd.cdna4.mfma_scaled(p, None, "e4m3", v, None, "e4m3", acc)
    else:
        acc = gl.amd.cdna4.mfma(p, v, acc)
    return acc




@gluon.jit
def mask_members(S, bits, HPR: gl.constexpr):
    """-inf where the score's row (head // HPR within the group) did not select the key."""
    hrow = gl.arange(0, S.shape[0], layout=gl.SliceLayout(1, S.type.layout))
    mem = ((bits[None, :] >> (hrow[:, None] // HPR)) & 1) != 0
    return gl.where(mem, S, float("-inf"))


@gluon.jit
def tile_scores_u(cfg, kvt, ropet, q, k0, end, bits, HPR: gl.constexpr):
    """tile_scores of the key-wave path (ROPE_TAIL needs key waves) + the membership mask."""
    S0 = qk_tile(cfg, kvt, q[0])
    kr_op: gl.constexpr = gl.DotOperandLayout(1, cfg.ROPE_MFMA, 8)
    kr = ropet.permute([1, 0]).load(kr_op).to(gl.float8e4nv, bitcast=True)
    sr = gl.amd.cdna4.mfma(q[1], kr, gl.zeros(S0.shape, gl.float32, cfg.ROPE_MFMA))
    S0 = S0 + gl.convert_layout(sr, cfg.QK_MFMA)
    S0 = mask_tail(S0, k0, end)
    S0 = mask_members(S0, bits, HPR)
    return S0, S0, gl.max(S0, axis=1)


@gluon.jit
def softmax_to_lds_bf16(cfg, S0, mx, c, m_i, l_i, p_smem, alpha_smem):
    """softmax_to_lds (key-wave path) with P stored as bf16."""
    m_cand = gl.maximum(m_i, mx * c)
    m_new = gl.where(m_cand > m_i + cfg.LAZY_LOG2, m_cand, m_i)
    live = m_new > float("-inf")
    alpha = gl.where(live, gl.exp2(m_i - m_new), 1.0)
    m_sub = gl.where(live, m_new - cfg.P_SCALE_LOG2, 0.0)
    c2 = gl.broadcast(c[:, None], S0)[0]
    nm = gl.broadcast(-m_sub[:, None], S0)[0]
    p0 = gl.exp2(fma(S0, c2, nm))
    l_i = fma_after_trans(l_i, gl.broadcast(alpha[:, None], S0)[0], p0)
    p_smem.store(p0.to(gl.bfloat16))
    alpha_smem.store(alpha)
    return m_new, l_i


@gluon.jit
def tile_pv_bf16(cfg, kvt, p_smem, alpha_smem, acc, PVL: gl.constexpr):
    """acc * alpha + P V with bf16 P and the fp8 V tile widened to bf16 (32x32x16 bf16 MFMAs)."""
    alpha = alpha_smem.load(gl.SliceLayout(1, PVL))
    if gl.min(alpha, axis=0) < 1.0:
        acc = mul(acc, gl.broadcast(alpha[:, None], acc)[0])
    p_op: gl.constexpr = gl.DotOperandLayout(0, PVL, 8)
    v_op: gl.constexpr = gl.DotOperandLayout(1, PVL, 8)
    v = relayout(kvt, cfg.V_SH).load(v_op).to(gl.float8e4nv, bitcast=True).to(gl.bfloat16)
    p = p_smem.load(p_op)
    return gl.amd.cdna4.mfma(p, v, acc)


@gluon.jit
def softmax_to_lds_split(cfg, S0, mx, c, m_i, l_i, p_smem, p2_smem, alpha_smem):
    """softmax_to_lds (key-wave path) with P as two e4m3 parts: hi = e4m3(P), lo = e4m3(P - hi)."""
    m_cand = gl.maximum(m_i, mx * c)
    m_new = gl.where(m_cand > m_i + cfg.LAZY_LOG2, m_cand, m_i)
    live = m_new > float("-inf")
    alpha = gl.where(live, gl.exp2(m_i - m_new), 1.0)
    m_sub = gl.where(live, m_new - cfg.P_SCALE_LOG2, 0.0)
    c2 = gl.broadcast(c[:, None], S0)[0]
    nm = gl.broadcast(-m_sub[:, None], S0)[0]
    p0 = gl.exp2(fma(S0, c2, nm))
    l_i = fma_after_trans(l_i, gl.broadcast(alpha[:, None], S0)[0], p0)
    hi = p0.to(gl.float8e4nv)
    lo = (p0 - hi.to(gl.float32)).to(gl.float8e4nv)
    p_smem.store(hi.to(gl.uint8, bitcast=True))
    p2_smem.store(lo.to(gl.uint8, bitcast=True))
    alpha_smem.store(alpha)
    return m_new, l_i


@gluon.jit
def tile_pv_split(cfg, kvt, p_smem, p2_smem, alpha_smem, acc):
    """acc * alpha + P_hi V + P_lo V: one V operand, two e4m3 MFMAs."""
    alpha = alpha_smem.load(gl.SliceLayout(1, cfg.PV_MFMA))
    if gl.min(alpha, axis=0) < 1.0:
        acc = mul(acc, gl.broadcast(alpha[:, None], acc)[0])
    p_op: gl.constexpr = gl.DotOperandLayout(0, cfg.PV_MFMA, cfg.PV_K_WIDTH)
    v_op: gl.constexpr = gl.DotOperandLayout(1, cfg.PV_MFMA, cfg.PV_K_WIDTH)
    v = relayout(kvt, cfg.V_SH).load(v_op).to(gl.float8e4nv, bitcast=True)
    ph = relayout(p_smem, cfg.P_PV_SH).load(p_op).to(gl.float8e4nv, bitcast=True)
    pl = relayout(p2_smem, cfg.P_PV_SH).load(p_op).to(gl.float8e4nv, bitcast=True)
    acc = gl.amd.cdna4.mfma_scaled(ph, None, "e4m3", v, None, "e4m3", acc)
    return gl.amd.cdna4.mfma_scaled(pl, None, "e4m3", v, None, "e4m3", acc)


@gluon.jit
def attend_tile_u(cfg, kvt, ropet, p_smem, p2_smem, alpha_smem, q, c, acc, m_i, l_i, k0, end, bits,
                  HPR: gl.constexpr, PV: gl.constexpr, PVL: gl.constexpr):
    S0, S1, mx = tile_scores_u(cfg, kvt, ropet, q, k0, end, bits, HPR)
    if PV == 1:
        m_i, l_i = softmax_to_lds_bf16(cfg, S0, mx, c, m_i, l_i, p_smem, alpha_smem)
        gl.barrier()
        acc = tile_pv_bf16(cfg, kvt, p_smem, alpha_smem, acc, PVL)
    elif PV == 2:
        m_i, l_i = softmax_to_lds_split(cfg, S0, mx, c, m_i, l_i, p_smem, p2_smem, alpha_smem)
        gl.barrier()
        acc = tile_pv_split(cfg, kvt, p_smem, p2_smem, alpha_smem, acc)
    else:
        m_i, l_i = softmax_to_lds(cfg, S0, S1, mx, c, m_i, l_i, p_smem, alpha_smem)
        gl.barrier()
        acc = tile_pv(cfg, kvt, p_smem, alpha_smem, acc)
    return acc, m_i, l_i


@gluon.jit
def load_q(cfg, q_ptr, q_stride, C0: gl.constexpr, NC: gl.constexpr, layout: gl.constexpr):
    hq = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, layout))
    cq = gl.arange(0, NC, layout=gl.SliceLayout(0, layout))
    return gl.amd.cdna4.buffer_load(q_ptr + C0, hq[:, None] * q_stride + cq[None, :])


@gluon.jit
def union_loop(cfg, q_ptr, q_stride, kv_ptr, ix, msk_ptr, n, c, HPR: gl.constexpr, PV: gl.constexpr):
    """The group's n union keys in 64-key tiles, two ring slots (aiter's Program.loop, flat ids, + the bits)."""
    BLOCK_M: gl.constexpr = cfg.BLOCK_M
    ROPE_TAIL: gl.constexpr = cfg.ROPE_TAIL
    kv0 = gl.allocate_shared_memory(gl.uint8, [BN, D], cfg.K_SH)
    kv1 = gl.allocate_shared_memory(gl.uint8, [BN, D], cfg.K_SH)
    cg = gl.arange(0, D, layout=gl.SliceLayout(0, cfg.GATHER_L))
    rope0 = gl.allocate_shared_memory(gl.uint8, [BN, ROPE_TAIL], cfg.ROPE_SH)
    rope1 = gl.allocate_shared_memory(gl.uint8, [BN, ROPE_TAIL], cfg.ROPE_SH)
    cr = gl.arange(0, ROPE_TAIL, layout=gl.SliceLayout(0, cfg.GATHER_ROPE_L))
    cols = (cg, cr)
    PVL: gl.constexpr = gl.amd.AMDMFMALayout(4, [32, 32, 16], True, [1, cfg.NUM_WARPS],
                                             tiles_per_warp=[1, 512 // 32 // cfg.NUM_WARPS])
    if PV == 1:
        p_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BN],
                                           gl.PaddedSharedLayout.with_identity_for([[64, 8]], [BLOCK_M, BN], [1, 0]))
        acc = gl.zeros([BLOCK_M, D], gl.float32, PVL)
    else:
        p_smem = gl.allocate_shared_memory(gl.uint8, [BLOCK_M, BN], cfg.P_SH)
        acc = gl.zeros([BLOCK_M, D], gl.float32, cfg.PV_MFMA)
    if PV == 2:
        p2_smem = gl.allocate_shared_memory(gl.uint8, [BLOCK_M, BN], cfg.P_SH)
    else:
        p2_smem = p_smem
    alpha_smem = gl.allocate_shared_memory(gl.float32, [BLOCK_M], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, cfg.ROW_L)
    l_i = gl.zeros([BLOCK_M, BN], gl.float32, cfg.QK_MFMA)

    q_op: gl.constexpr = gl.DotOperandLayout(0, cfg.QK_MFMA, 16)
    q_dot = load_q(cfg, q_ptr, q_stride, 0, D, q_op).to(gl.float8e4nv, bitcast=True)
    qr_op: gl.constexpr = gl.DotOperandLayout(0, cfg.ROPE_MFMA, 8)
    qr_dot = load_q(cfg, q_ptr, q_stride, D, ROPE_TAIL, qr_op).to(gl.float8e4nv, bitcast=True)
    q = (q_dot, qr_dot)

    r = load_row_ids(ix, 0, n, cfg.KEY_L)
    gather_tile(cfg, kv0, rope0, kv_ptr, ix, r, cols)
    r = load_row_ids(ix, BN, n, cfg.KEY_L)
    ba = load_bits(cfg, msk_ptr, 0, n)
    for it in range(gl.cdiv(gl.cdiv(n, BN), 2)):
        t = it * 2
        gl.amd.cdna4.async_copy.wait_group(0)
        gather_tile(cfg, kv1, rope1, kv_ptr, ix, r, cols)
        r = load_row_ids(ix, (t + 2) * BN, n, cfg.KEY_L)
        bb = load_bits(cfg, msk_ptr, (t + 1) * BN, n)
        acc, m_i, l_i = attend_tile_u(cfg, kv0, rope0, p_smem, p2_smem, alpha_smem, q, c, acc, m_i, l_i, t * BN,
                                      n, ba, HPR, PV, PVL)
        gl.amd.cdna4.async_copy.wait_group(0)
        gather_tile(cfg, kv0, rope0, kv_ptr, ix, r, cols)
        r = load_row_ids(ix, (t + 3) * BN, n, cfg.KEY_L)
        ba = load_bits(cfg, msk_ptr, (t + 2) * BN, n)
        acc, m_i, l_i = attend_tile_u(cfg, kv1, rope1, p_smem, p2_smem, alpha_smem, q, c, acc, m_i, l_i,
                                      (t + 1) * BN, n, bb, HPR, PV, PVL)
    gl.amd.cdna4.async_copy.wait_group(0)
    return acc, m_i, l_i


@gluon.jit
def _umla_fp8(q_ptr, kv_ptr, out_ptr, uid_ptr, msk_ptr, cnt_ptr, umax, n_groups, sm_scale_log2, qs_ptr, ks_ptr,
              q_stride0: gl.constexpr, q_stride1: gl.constexpr, out_stride0: gl.constexpr,
              out_stride1: gl.constexpr, BLOCK_H: gl.constexpr, HPR: gl.constexpr, LAZY_LOG2: gl.constexpr,
              ADDR64: gl.constexpr, PV: gl.constexpr):
    """One program per group: q rows q_ptr + g * q_stride0 (BLOCK_H = R x heads), keys uid[g, :cnt[g]]."""
    cfg = Config(BLOCK_H, gl.num_warps(), 64, LAZY_LOG2, ADDR64)
    g = gl.program_id(0)
    n = gl.load(cnt_ptr + g)
    q_scale = gl.load(qs_ptr)
    k_scale = gl.load(ks_ptr)
    base = g.to(gl.int64) * umax
    c = gl.zeros([cfg.BLOCK_M], gl.float32, cfg.ROW_L) + q_scale * k_scale * sm_scale_log2
    acc, m_i, l_i = union_loop(cfg, q_ptr + g.to(gl.int64) * q_stride0, q_stride1, kv_ptr, (uid_ptr + base,),
                               msk_ptr + base, n, c, HPR, PV)
    l_i = gl.sum(l_i, axis=1)
    r = gl.where(l_i > 0.0, k_scale / l_i, 0.0)
    x = acc * gl.convert_layout(r, gl.SliceLayout(1, acc.type.layout))[:, None]
    o = gl.convert_layout(x.to(gl.bfloat16), cfg.WIDE_L)
    ho = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.WIDE_L))
    co = gl.arange(0, D, layout=gl.SliceLayout(0, cfg.WIDE_L))
    gl.amd.cdna4.buffer_store(o, out_ptr + g.to(gl.int64) * out_stride0, ho[:, None] * out_stride1 + co[None, :])


def umla_fp8(q, kv, u, sm_scale, q_scale, kv_scale, out=None, warps=8, lazy_log2=0, pv="fp8"):
    """q [N, H, 576] fp8 (N a multiple of R), kv [S, 576] fp8 (or [S, 1, 576] / [S, 1, 1, 576]) with contiguous
    rows, u = build_union / build_union_triton, q_scale / kv_scale fp32 tensors (one element); -> out [N, H, 512]
    bf16."""
    import torch

    N, H, Dq = q.shape
    R = u["R"]
    assert Dq == 576 and N % R == 0 and u["bn"] == 64
    G = N // R
    qv = q.view(torch.uint8).view(G, R * H, Dq)
    kv2 = kv.view(kv.shape[0], -1).view(torch.uint8)
    assert kv2.stride(0) == Dq and kv2.stride(1) == 1
    if out is None:
        out = torch.empty((N, H, 512), dtype=torch.bfloat16, device=q.device)
    ov = out.view(G, R * H, 512)
    umax = u["ids"].shape[1]
    _umla_fp8[(G,)](qv, kv2, ov, u["ids"], u["mask"], u["cnt"], umax, G, float(sm_scale) * 1.4426950408889634,
                    q_scale, kv_scale, qv.stride(0), qv.stride(1), ov.stride(0), ov.stride(1),
                    BLOCK_H=R * H, HPR=H, LAZY_LOG2=lazy_log2, ADDR64=kv2.numel() >= 2 ** 31,
                    PV={"fp8": 0, "bf16": 1, "split": 2}[pv],
                    num_warps=warps,
                    waves_per_eu=2, llvm_fn_attrs="amdgpu-agpr-alloc=0", enable_fp_fusion=True)
    return out
