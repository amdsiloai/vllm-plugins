# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launch's two TP exchanges (the MoE's partials, FFN; the seam's o_proj
partials, ATTN): tagged pairs, or (`MoeBuild.fpush`) plain words + a flag a task.

Tagged pairs (the default): every bf16 pair travels with the launch's tag, so
the bytes on the link double, but a consumer's poll returns the data (one
one-way trip).

Flagged (`fpush`): the producer task's words, plain (system scope), laid out
contiguously a task ([src][task][token][words]); then `s_waitcnt vmcnt(0)`, a
barrier and the task's flag (a tagged pair) to every rank. The consumer polls
the flags of the tasks it reads, then loads the words (system scope). Half the
bytes; the store drain and the second load are the price (payload + flag; peers
write uncached memory).

FFN tasks: 256 of 16 hidden rows (the combine's), 8 words a token. ATTN tasks:
128 of 32 columns (the seam's push / slice), 16 words a token. The flags sit
past both regions in each parity half (`FLAG_PAIRS`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.mx import udiv, umod
from vllm.models.deepseek_v41.amd.mono.common.ops import CM_SYS, bf16_pair, bf2_f32, rsrc, sum_partials, traced
from vllm.models.deepseek_v41.amd.mono.common.plan import THREADS
from vllm.models.deepseek_v41.amd.mono.common.sync import preg

from .dims import HIDDEN

FFN_ROWS = 16
FFN_TASKS = HIDDEN // FFN_ROWS  # 256
ATTN_COLS = 32
ATTN_TASKS = HIDDEN // ATTN_COLS  # 128
TP_MAX = 8  # flag slots per kind: one per source rank
FLAG_PAIRS = 2 * TP_MAX * 256  # [kind][src][task] (16 KB a parity half: room for TP8)


def flag_bytes(tp: int) -> int:
    assert tp <= TP_MAX
    return FLAG_PAIRS * 8


def _pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def ffn_word(src, t, s, col):
    return ((src * FFN_TASKS + udiv(col, FFN_ROWS)) * s + t) * (FFN_ROWS // 2) + udiv(umod(col, FFN_ROWS), 2)


def attn_word(src, t, s, col):
    return ((src * ATTN_TASKS + udiv(col, ATTN_COLS)) * s + t) * (ATTN_COLS // 2) + udiv(umod(col, ATTN_COLS), 2)


def _flag_index(kind, src, task):
    return (kind * TP_MAX + src) * 256 + task


def _region(c, kind, base):
    return preg(base, 0 if kind == "ffn" else c["attn_off"], kind)


def _flags(c, base):
    return preg(base, c["flag_off"], "flag")


# ---------------------------------------------------------------- FFN (the MoE's partials)
def ffn_put(c, t, col, v0, v1):
    """This rank's partial of token t, rows col, col + 1 (f32, rounded to bf16)
    to every rank."""
    s = c["S"]
    for p in range_constexpr(c["d"].tp):
        dst = _region(c, "ffn", c["peer_addr"](p))
        if const_expr(c["fpush"]):
            bo.buffer_store(bf16_pair(v0, v1).bitcast(fx.Int32), rsrc(dst.value),
                            ffn_word(c["rank"], t, s, col), cache_modifier=CM_SYS)
        else:
            c["put_bf"](dst, 2 * _pair(c["rank"], t, s, col), [v0, v1])


@traced
def task_done(c, kind, task):
    """Flagged: every thread of the CTA past its stores of `task`: drained, then
    the task's flag to every rank. (Tagged pairs: nothing.)"""
    if const_expr(c["fpush"]):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if c["tid"] == 0:
            for p in range_constexpr(c["d"].tp):
                c["put"](_flags(c, c["peer_addr"](p)), _flag_index(0 if kind == "ffn" else 1, c["rank"], task), 1)


def partial_sum(c, kind, t, col):
    """The TP partials of token t, columns col, col + 1 of exchange `kind`,
    summed in f32 in rank order 0 .. tp - 1 -> (lo, hi)."""
    s, tp = c["S"], c["d"].tp
    own = _region(c, kind, c["sym"])
    if const_expr(not c["fpush"]):
        return sum_partials(c["poll"], own, lambda src: _pair(src, t, s, col), tp)
    k = 0 if kind == "ffn" else 1
    task = udiv(col, FFN_ROWS if kind == "ffn" else ATTN_COLS)
    c["poll"]([(_flags(c, c["sym"]), _flag_index(k, src, task), 1) for src in range(tp)])
    word = ffn_word if kind == "ffn" else attn_word
    ws = [fx.Int32(bo.buffer_load(rsrc(own.value), word(src, t, s, col), vec_width=1, dtype=T.i32,
                                  cache_modifier=CM_SYS)) for src in range(tp)]
    acc0, acc1 = bf2_f32(ws[0])
    for src in range_constexpr(1, tp):
        lo, hi = bf2_f32(ws[src])
        acc0 = acc0 + lo
        acc1 = acc1 + hi
    return acc0, acc1


def partial_sums(c, kind, ts, col):
    """`partial_sum` of tokens `ts` (traced, in range) at one column pair: one
    poll for them all (tagged pairs), or the flags once and every load at once
    (flagged)."""
    s, tp = c["S"], c["d"].tp
    own = _region(c, kind, c["sym"])
    if const_expr(not c["fpush"]):
        ws = c["poll"]([(own, _pair(src, t, s, col), 1) for t in ts for src in range(tp)])
        ws = [w[0] for w in ws]
    else:
        k = 0 if kind == "ffn" else 1
        task = udiv(col, FFN_ROWS if kind == "ffn" else ATTN_COLS)
        c["poll"]([(_flags(c, c["sym"]), _flag_index(k, src, task), 1) for src in range(tp)])
        word = ffn_word if kind == "ffn" else attn_word
        ws = [fx.Int32(bo.buffer_load(rsrc(own.value), word(src, t, s, col), vec_width=1, dtype=T.i32,
                                      cache_modifier=CM_SYS)) for t in ts for src in range(tp)]
    out = []
    for i in range_constexpr(len(ts)):
        acc0, acc1 = bf2_f32(ws[i * tp])
        for src in range_constexpr(1, tp):
            lo, hi = bf2_f32(ws[i * tp + src])
            acc0 = acc0 + lo
            acc1 = acc1 + hi
        out.append((acc0, acc1))
    return out


# ---------------------------------------------------------------- ATTN (the seam's o_proj partials)
@traced
def attn_push(c, task, part):
    """This rank's o_proj partial (bf16 [S, 4096] at `part`), columns 32 task ..,
    to every rank's ATTN region."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    c0 = task * ATTN_COLS
    if const_expr(c["fpush"]):
        # 4 words (8 columns) a thread, one 16-byte store a rank
        for pas in range_constexpr(0, s * 4, THREADS):
            idx = pas + tid
            if idx < s * 4:
                t = udiv(idx, 4)
                q = umod(idx, 4)
                w = bo.buffer_load(rsrc(part), (t * HIDDEN + c0) // 2 + 4 * q, vec_width=4, dtype=T.i32)
                for p in range_constexpr(tp):
                    dst = _region(c, "attn", c["peer_addr"](p))
                    bo.buffer_store(w, rsrc(dst.value), attn_word(c["rank"], t, s, c0) + 4 * q,
                                    cache_modifier=CM_SYS)
        task_done(c, "attn", task)
    else:
        for pas in range_constexpr(0, s * ATTN_COLS // 2, THREADS):
            idx = pas + tid
            if idx < s * ATTN_COLS // 2:
                t = udiv(idx, ATTN_COLS // 2)
                col = c0 + 2 * umod(idx, ATTN_COLS // 2)
                w = bo.buffer_load(rsrc(part), (t * HIDDEN + col) // 2, vec_width=1, dtype=T.i32)
                for p in range_constexpr(tp):
                    c["put_words"](_region(c, "attn", c["peer_addr"](p)), _pair(c["rank"], t, s, col), [w])
