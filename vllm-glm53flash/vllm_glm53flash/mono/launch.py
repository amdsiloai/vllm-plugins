# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# layer.py, runner.py, attention/back.py: the FFN launch, its epoch and runner),
# itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT
# License, Copyright (C) 2026, Advanced Micro Devices, Inc.
"""The MoE launch (`build_moe`) and its host side (`GlmMonoMoe`): one persistent
launch a layer and rank from the normed bf16 rows [M, 4096] (replicated on
every rank) to the TP-reduced bf16 MoE output [M, 4096] (on every rank).

Tags: every hand-off carries 2 e + 2 (e: the launch's epoch, a device word that
CTA 0 moves on once every CTA has marked the launch); peer regions alternate by
e's parity. No clearing between steps, no host hook, every argument a fixed
device pointer: graph-safe. Every rank runs the same launches, so the epochs
agree across ranks."""


import os
from dataclasses import dataclass
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    memrealtime,
    peer_bases,
    rsrc,
    traced,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, key_tuple
from vllm.models.deepseek_v41.amd.mono.common.sync import Mailbox, _spin, sreg

from . import moe, moe_classic, seam, xpush
from .dims import EXPERTS, HIDDEN, MOE_INTER, ROUTED, Dims
from .moe_shape import MAX_TOKENS, MoeBuild, route_shape
from .sources import SOURCES

_STREAM = fx.Stream(None)
EPOCH_MARKS = 4  # word offset of the per-CTA marks in the epoch buffer
# the epoch buffer, in words: the epoch, -, -, -, a mark a CTA, then on lines of
# their own the ug queue's counters (a word a tag slot)
EPOCH_COUNTERS = -(-(EPOCH_MARKS + BLOCKS) // 64) * 64
EPOCH_WORDS = EPOCH_COUNTERS + moe.TAGS
assert moe_classic.TAGS == moe.TAGS
# widths that run the work-queue design (`moe`), the rest the classic one
# (`moe_classic`)
QUEUE_TOKENS = range(3, 25)
# a CTA's timeline record (words x 2): room for either design's stages
TL_COLS = max(len(moe.TL_STAGES), len(moe_classic.TL_STAGES))


def kmod(key: MoeBuild):
    """The kernel module of build `key`."""
    return moe_classic if key.classic else moe


def kernel_symbol(stem, **params):
    """Kernel symbol that profilers demangle to `aiter::<stem>_<params>`."""
    name = f"{stem}_{kernel_signature(**params)}"
    return f"_ZN5aiter{len(name)}{name}E"


def peer_half_bytes(tp: int) -> int:
    """One parity's peer region: the MoE partials (FFN) at MAX_TOKENS rows,
    then the seam's attention partials (ATTN, as large), then the flagged
    exchanges' flags (`xpush.py`)."""
    return 2 * moe.peer_bytes(MAX_TOKENS, tp) + xpush.flag_bytes(tp)


def attn_offset(tp: int) -> int:
    return moe.peer_bytes(MAX_TOKENS, tp)


def scratch_bytes(key: MoeBuild) -> int:
    return max(o + n for o, n in kmod(key).scratch_layout(key).values())


def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


@traced
def epoch_begin(bid, tid, epoch, ep):
    """This CTA has read the launch's epoch: its own mark word := ep + 1."""
    if tid == 0:
        bo.buffer_store(ep + 1, rsrc(epoch), EPOCH_MARKS + bid, cache_modifier=CM_DEV)


@traced
def epoch_end(bid, tid, epoch, ep, ugq):
    """CTA 0, once every CTA marked this epoch: the ug queue's counter slot 128
    launches ahead reset, then the epoch moved on."""
    if bid == 0:
        if tid < BLOCKS:
            r = rsrc(epoch)

            def load_mark():
                return fx.Int32(
                    bo.buffer_load(
                        r, EPOCH_MARKS + tid, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                    )
                )

            _ = _spin(load_mark, lambda v: v != ep + 1)
        gpu.barrier()
        if tid == 0:
            slot = (ep + 128) & 255
            bo.buffer_store(fx.Int32(0), rsrc(ugq), slot, cache_modifier=CM_DEV)
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)


def build_moe(key: MoeBuild):
    """The MoE launch of width `key.tokens` at TP `key.tp`."""
    s, tp = key.tokens, key.tp
    rs = route_shape(key)
    km = kmod(key)
    Smem = km.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    layout = km.scratch_layout(key)

    @fx.union
    class Lds:
        moe: Smem  # type: ignore[valid-type]

    name = kernel_symbol(
        "glm53f_mono_moe", s=s, tp=tp, g=key.ug_groups, dbg=key.debug, tl=key.timeline,
        c=key.classic, sm=key.seam, at=key.aseam, fp=key.fpush,
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kmoe(
        x: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        out: Int64,
        dbg: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        norm_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        res_mid: Int64,
        post_mid: Int64,
        comb_mid: Int64,
        hc_fn2: Int64,
        hc_scale2: Int64,
        hc_base2: Int64,
        norm_w2: Int64,
        res_out2: Int64,
        post_out2: Int64,
        comb_out2: Int64,
        x_out2: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds)
        ep = _epoch(epoch)
        par = fx.Int64(ep & 1) * fx.Int64(half)
        bases = [b + par for b in peer_bases(peers, tp)]
        bid, tid = fx.block_idx.x, fx.thread_idx.x

        def mark(k):
            # thread 0 stores the 100 MHz clock at this CTA's record, point k
            if const_expr(key.timeline):  # noqa: SIM102 (a build-time and a run-time test)
                if tid == 0:
                    t = memrealtime()
                    w = fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32)
                    bo.buffer_store(w, rsrc(tl), (bid * TL_COLS + k) * 2)

        mark(0)
        epoch_begin(bid, tid, epoch, ep)
        mb = Mailbox((ep << 1) + 2)
        args = km.moe_args(x, gate_w, bias, w13, w13_s, w2, w2_s, out, dbg)
        c = km.moe_context(
            key, rs, lds.moe.peek(), mb, bases, layout, scratch, args, rank, sym + par
        )
        c["tag"] = ep & 255
        ugq = epoch + fx.Int64(4 * EPOCH_COUNTERS)
        c["ugq"] = sreg(ugq, 0, "ugq")
        c["mark"] = mark
        c["fpush"] = key.fpush
        c["attn_off"] = attn_offset(tp)
        c["flag_off"] = 2 * moe.peer_bytes(MAX_TOKENS, tp)
        if const_expr(key.seam):
            args.update(zip(seam.SEAM_ARGS, (part, res_in, post_in, comb_in, hc_fn, hc_scale,
                                             hc_base, norm_w, res_out, post_out, comb_out)))
            seam.setup(c)
        if const_expr(key.aseam):
            args.update(zip(seam.TAIL_ARGS, (res_mid, post_mid, comb_mid, hc_fn2, hc_scale2, hc_base2,
                                             norm_w2, res_out2, post_out2, comb_out2, x_out2)))
            if const_expr(not key.seam):
                seam.lds_setup(c)
        km.run_moe(c, key, bid)
        epoch_end(bid, tid, epoch, ep, ugq)

    @flyc.jit
    def launch(
        x: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        out: Int64,
        dbg: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        norm_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        res_mid: Int64,
        post_mid: Int64,
        comb_mid: Int64,
        hc_fn2: Int64,
        hc_scale2: Int64,
        hc_base2: Int64,
        norm_w2: Int64,
        res_out2: Int64,
        post_out2: Int64,
        comb_out2: Int64,
        x_out2: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kmoe(
            x, gate_w, bias, w13, w13_s, w2, w2_s, out, dbg, scratch, sym, peers, rank, epoch,
            tl, part, res_in, post_in, comb_in, hc_fn, hc_scale, hc_base, norm_w, res_out,
            post_out, comb_out, res_mid, post_mid, comb_mid, hc_fn2, hc_scale2, hc_base2, norm_w2,
            res_out2, post_out2, comb_out2, x_out2,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- host side
def _ensure_writable_flydsl_cache() -> None:
    """Aiter points FlyDSL at its bundled, read-only cache; new kernels need a
    writable one."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


@dataclass(slots=True)
class MoeWeights:
    """One MoE layer's tensors on this rank, in aiter's a4w4 layout (the MoE
    sharded by TP; the shared expert fused as expert 288)."""

    gate_w: torch.Tensor  # [288, 4096] bf16
    bias: torch.Tensor  # [288] f32 (e_score_correction_bias)
    w13: torch.Tensor  # [289, 2 I, 2048] fp4x2: gate rows [0, I), up [I, 2I); (16, 16) shuffle
    w13_s: torch.Tensor  # [289 * 2 I, 128] e8m0, e8m0_shuffle
    w2: torch.Tensor  # [289, 4096, I / 2] fp4x2, (16, 16) shuffle
    w2_s: torch.Tensor  # [289 * 4096, I / 32] e8m0, e8m0_shuffle

    def check(self, d: Dims) -> None:
        inter = d.inter
        want = {
            "gate_w": ((ROUTED, HIDDEN), 2),
            "bias": ((ROUTED,), 4),
            "w13": ((EXPERTS, 2 * inter, HIDDEN // 2), 1),
            "w13_s": ((EXPERTS * 2 * inter, HIDDEN // 32), 1),
            "w2": ((EXPERTS, HIDDEN, inter // 2), 1),
            "w2_s": ((EXPERTS * HIDDEN, d.down_scale_cols), 1),
        }
        for name, (shape, size) in want.items():
            t = getattr(self, name)
            assert (
                tuple(t.shape) == shape and t.element_size() == size and t.is_contiguous()
            ), f"MoE {name}: {tuple(t.shape)} {t.dtype}, want {shape} ({size} B)"
        assert self.gate_w.dtype == torch.bfloat16 and self.bias.dtype == torch.float32


@dataclass
class SeamIO:
    """A seam launch's decoder-layer tensors (`seam.py`): the mHC state in
    (residual [M, 4, 4096] bf16, post [M, 4(, 1)] f32, comb [M, 4, 4] f32), this
    seam's weights (hc_ffn_fn [24, 16384] f32, scale [3], base [24] f32, the
    post-attention norm weight [4096] bf16) and the outputs (new residual, post,
    comb; shapes as the inputs')."""

    res_in: torch.Tensor
    post_in: torch.Tensor
    comb_in: torch.Tensor
    hc_fn: torch.Tensor
    hc_scale: torch.Tensor
    hc_base: torch.Tensor
    norm_w: torch.Tensor
    res_out: torch.Tensor
    post_out: torch.Tensor
    comb_out: torch.Tensor

    def check(self, m: int) -> None:
        f32, bf = torch.float32, torch.bfloat16
        want = {
            "res_in": ((m, 4, HIDDEN), bf), "res_out": ((m, 4, HIDDEN), bf),
            "post_in": ((m * 4,), f32), "post_out": ((m * 4,), f32),
            "comb_in": ((m * 16,), f32), "comb_out": ((m * 16,), f32),
            "hc_fn": ((24, 4 * HIDDEN), f32), "hc_scale": ((3,), f32), "hc_base": ((24,), f32),
            "norm_w": ((HIDDEN,), bf),
        }
        for name, (shape, dt) in want.items():
            t = getattr(self, name)
            got = tuple(t.shape) if name.startswith(("res", "hc", "norm")) else (t.numel(),)
            assert got == shape and t.dtype == dt and t.is_contiguous(), \
                f"seam {name}: {tuple(t.shape)} {t.dtype}, want {shape} {dt}"

    def pointers(self) -> tuple:
        """(part placeholder, then `seam.SEAM_ARGS[1:]` in order)."""
        return (0, self.res_in.data_ptr(), self.post_in.data_ptr(), self.comb_in.data_ptr(),
                self.hc_fn.data_ptr(), self.hc_scale.data_ptr(), self.hc_base.data_ptr(),
                self.norm_w.data_ptr(), self.res_out.data_ptr(), self.post_out.data_ptr(),
                self.comb_out.data_ptr())


@dataclass
class TailIO:
    """A tail launch's tensors (`seam.py` tail: the next decoder layer's
    attention seam behind the MoE): its mHC state in (the FFN seam's outputs, or
    the stock seam's: residual [M, 4, 4096] bf16, post [M, 4(, 1)], comb [M, 4,
    4] f32), the next layer's hc_attn_fn / scale / base and input_layernorm
    weight, and the outputs (residual, post, comb, the normed row [M, 4096] bf16:
    the next attention's input)."""

    res_mid: torch.Tensor
    post_mid: torch.Tensor
    comb_mid: torch.Tensor
    hc_fn: torch.Tensor
    hc_scale: torch.Tensor
    hc_base: torch.Tensor
    norm_w: torch.Tensor
    res_out: torch.Tensor
    post_out: torch.Tensor
    comb_out: torch.Tensor
    x_out: torch.Tensor

    def check(self, m: int) -> None:
        SeamIO(self.res_mid, self.post_mid, self.comb_mid, self.hc_fn, self.hc_scale, self.hc_base,
               self.norm_w, self.res_out, self.post_out, self.comb_out).check(m)
        assert tuple(self.x_out.shape) == (m, HIDDEN) and self.x_out.dtype == torch.bfloat16 \
            and self.x_out.is_contiguous(), f"tail x_out {tuple(self.x_out.shape)} {self.x_out.dtype}"

    def pointers(self) -> tuple:
        """`seam.TAIL_ARGS` in order."""
        return tuple(getattr(self, n).data_ptr() for n in (
            "res_mid", "post_mid", "comb_mid", "hc_fn", "hc_scale", "hc_base", "norm_w", "res_out",
            "post_out", "comb_out", "x_out"))


class GlmMonoMoe:
    """The MoE launch's runner on one TP rank (`group`: its TP group's CPU / gloo
    group for the peer handle exchange, None at TP1)."""

    def __init__(self, tp: int, rank: int, group, device, ug_groups: int = 2,
                 debug: bool = False, timeline: bool = False,
                 design: str = "auto", tl_per_width: bool = False,
                 fpush_min: int = MAX_TOKENS + 1):  # fmt: skip
        _ensure_writable_flydsl_cache()
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import PeerBuffer

        assert MOE_INTER % tp == 0
        self.tp, self.rank, self.ug_groups, self.debug = tp, rank, ug_groups, debug
        self.timeline = timeline
        assert design in ("auto", "queue", "classic"), design
        self.design = design
        # widths from which the TP exchanges are flagged (`xpush.py`), else tagged pairs
        self.fpush_min = fpush_min
        self.tl = torch.zeros(BLOCKS, TL_COLS, dtype=torch.int64, device=device)
        # timeline per width (a server's graphs: each width's last launch kept), made with the width's scratch
        self.tl_per_width = tl_per_width
        self.tls: dict[int, torch.Tensor] = {}
        self.d = Dims(tp)
        dev = self.device = torch.device(device)
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros(moe.dbg_words(MAX_TOKENS), dtype=torch.float32, device=dev)
        self._scratch: dict[int, torch.Tensor] = {}
        self._kernels: dict[int, object] = {}
        self.peer = PeerBuffer(2 * peer_half_bytes(tp), group, rank, tp, dev)
        self.peer.bytes.zero_()

    def key(self, tokens: int, seam: bool = False, aseam: bool = False) -> MoeBuild:
        classic = self.design == "classic" or (
            self.design == "auto" and tokens not in QUEUE_TOKENS
        )
        return MoeBuild(tokens, self.tp, self.ug_groups_at(tokens, classic), self.debug, self.timeline,
                        classic=classic, seam=seam, aseam=aseam,
                        fpush=tokens >= self.fpush_min)  # fmt: skip

    def ug_groups_at(self, tokens: int, classic: bool) -> int:
        """1 FP4 group an ug task at TP >= 4 (<= 16 groups an expert) while the picks' groups fit ~one round of
        CTAs (<= 288: the classic design at TP4 1-2 rows, TP8 1-4): twice the CTAs streaming w13. TP2 stays at 2.
        Else the runner's (2). GLM53F_MONO_UG1=0: always the runner's."""
        groups = MOE_INTER // self.tp // 32
        if os.environ.get("GLM53F_MONO_UG1", "1") != "0" and classic and groups <= 16 and tokens * 9 * groups <= 288:
            return 1
        return self.ug_groups

    @staticmethod
    def slot(tokens: int, seam: bool = False, aseam: bool = False):
        """The kernel / scratch dict key of a build (plain widths: the width)."""
        if not (seam or aseam):
            return tokens
        return (tokens,) + (("seam",) if seam else ()) + (("tail",) if aseam else ())

    def stages(self, tokens: int) -> tuple[str, ...]:
        """The timeline's stage names at width `tokens` (`self.tl` columns)."""
        return kmod(self.key(tokens)).TL_STAGES

    def kernel(self, tokens: int, seam: bool = False, aseam: bool = False):
        k = self.slot(tokens, seam, aseam)
        if k not in self._kernels:
            self._kernels[k] = build_moe(self.key(tokens, seam, aseam))
        return self._kernels[k]

    def ready(self, tokens: int, seam: bool = False, aseam: bool = False) -> bool:
        """Whether that build's kernel and scratch exist (a capture may use it)."""
        k = self.slot(tokens, seam, aseam)
        return k in self._kernels and k in self._scratch

    def scratch(self, tokens: int, seam: bool = False, aseam: bool = False) -> torch.Tensor:
        """Width `tokens`'s scratch (a layout of its own), allocated eagerly."""
        k = self.slot(tokens, seam, aseam)
        buf = self._scratch.get(k)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"mono MoE: width {tokens} first reached in a capture")
            buf = torch.zeros(scratch_bytes(self.key(tokens, seam, aseam)), dtype=torch.uint8,
                              device=self.device)  # fmt: skip
            self._scratch[k] = buf
            if self.tl_per_width:
                self.tls[tokens] = torch.zeros_like(self.tl)
        return buf

    def debug_view(self, tokens: int):
        """-> (logits [M, 288], ids [M, 9], weights [M, 9]) of the last launch
        (a debug runner)."""
        n = tokens * ROUTED
        k = moe.TOPK_ROUTED + 1
        logits = self.dbg[:n].view(tokens, ROUTED)
        ids = self.dbg[n : n + tokens * k].view(torch.int32).view(tokens, k)
        w = self.dbg[n + tokens * k : n + 2 * tokens * k].view(tokens, k)
        return logits, ids, w

    def __call__(self, x, w: MoeWeights, out=None, sio=None, tio=None):
        """`x`: the normed rows (bf16 [M, 4096]); with `sio` (a `SeamIO`) the
        seam build: `x` is this rank's unreduced o_proj partial, and the launch
        also writes the new residual / post / comb into `sio`'s outputs; with
        `tio` (a `TailIO`) also the next layer's attention seam into its
        outputs."""
        from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

        M = x.shape[0]
        assert 1 <= M <= MAX_TOKENS and x.shape[1] == HIDDEN and x.dtype == torch.bfloat16
        assert x.is_contiguous()
        if out is None:
            out = torch.empty_like(x)
        sp = sio.pointers() if sio is not None else (0,) * len(seam.SEAM_ARGS)
        if sio is not None:
            sp = (x.data_ptr(),) + sp[1:]
        seam_, tail_ = sio is not None, tio is not None
        tp_ = tio.pointers() if tail_ else (0,) * len(seam.TAIL_ARGS)
        _run_compiled(
            self.kernel(M, seam_, tail_),
            x.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            out.data_ptr(),
            self.dbg.data_ptr(),
            self.scratch(M, seam_, tail_).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            self.tls.get(M, self.tl).data_ptr(),
            *sp,
            *tp_,
            torch.cuda.current_stream(),
        )
        return out

    def close(self) -> None:
        self.peer.close()
