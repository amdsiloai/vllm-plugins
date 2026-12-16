# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# layer.py, runner.py: a launch's build, epoch and runner) and its GLM-5.3-Flash
# MoE port (vllm_glm53flash/mono/launch.py), itself adapted from ROCm/ATOM
# (https://github.com/ROCm/ATOM) at 97359d6, MIT License, Copyright (C) 2026,
# Advanced Micro Devices, Inc.
"""The KDA decode launch (`build_kda`) and its host side (`KdaMono`): one
persistent launch a layer and rank, x [M, 4096] bf16 -> this rank's unreduced
o_proj partial [M, 4096] bf16, the conv / recurrent states updated in place at
the rows' slots (slot <= 0: a padded row, states untouched, output 0)."""

import os
from dataclasses import dataclass
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from vllm.models.deepseek_v41.amd.mono.common.ops import fresh, memrealtime, rsrc
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, key_tuple
from vllm.models.deepseek_v41.amd.mono.common.sync import Mailbox, sreg

from . import kernel as K
from .shape import (
    CONV,
    HEAD,
    HIDDEN,
    MAX_TOKENS,
    KdaBuild,
    dbg_layout,
    dbg_words,
    scratch_bytes,
    scratch_layout,
)
from .sources import SOURCES

_STREAM = fx.Stream(None)


def kernel_symbol(stem, **params):
    """Kernel symbol that profilers demangle to `aiter::<stem>_<params>`."""
    name = f"{stem}_{kernel_signature(**params)}"
    return f"_ZN5aiter{len(name)}{name}E"


def build_kda(key: KdaBuild):
    """The KDA launch of width `key.tokens` with `key.heads` local heads."""
    offs, words = K.lds_layout(key)
    lay = scratch_layout(key)
    dlay = dbg_layout(key)

    @fx.struct
    class Smem:
        w: fx.Array[fx.Float32, words, 16]

    @fx.union
    class Lds:
        kda: Smem  # type: ignore[valid-type]

    name = kernel_symbol(
        "glm53f_kda_mono", s=key.tokens, h=key.heads, dbg=key.debug, tl=key.timeline,
        sp=key.split,
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kkda(
        x: Int64,
        w_in: Int64,
        w_fb: Int64,
        w_gb: Int64,
        w_o: Int64,
        conv_w: Int64,
        a_log: Int64,
        dt_bias: Int64,
        norm_w: Int64,
        conv_state: Int64,
        rec_state: Int64,
        slots: Int64,
        out: Int64,
        scratch: Int64,
        epoch: Int64,
        dbg: Int64,
        tl: Int64,
        conv_slot: Int32,
        conv_row: Int32,
        rec_slot: Int32,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds)
        smem = lds.kda.peek()
        base = smem.w.ptr
        ep = K._epoch(epoch)
        bid = fx.block_idx.x
        tid = fresh(fx.thread_idx.x)

        def mark(k, who=0):
            if const_expr(key.timeline):  # noqa: SIM102
                if tid == who:
                    t = memrealtime()
                    wv = fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32)
                    bo.buffer_store(wv, rsrc(tl), (bid * K.TL_COLS + k) * 2)

        mark(0)
        K.epoch_begin(bid, tid, epoch, ep)
        mb = Mailbox(ep + 1)
        a = {
            "x": x, "w_in": w_in, "w_fb": w_fb, "w_gb": w_gb, "w_o": w_o, "conv_w": conv_w,
            "a_log": a_log, "dt_bias": dt_bias, "norm_w": norm_w, "conv_state": conv_state,
            "rec_state": rec_state, "slots": slots, "out": out, "scratch": scratch,
            "epoch": epoch, "dbg": dbg, "tl": tl, "conv_slot": conv_slot,
            "conv_row": conv_row, "rec_slot": rec_slot,
        }  # fmt: skip
        lane = tid % 64
        c = {
            "key": key,
            "a": a,
            "tid": tid,
            "lane": lane,
            "wave": tid // 64,
            "bid": bid,
            "h": K.head_of(key, bid),
            "j": K.member_of(key, bid),
            "put": mb.put,
            "put_bf": mb.put_bf,
            "poll": mb.poll,
            "mark": mark,
            "lds": base,
            "offs": offs,
            "dbg_lay": dlay,
            "toks": [fx.min(t * 16 + lane % 16, key.tokens - 1) for t in range(key.tt)],
            "tag": ep + 1,
            "isb": (tid < key.bthreads) if key.bthreads < THREADS else True,
            "iso": (tid // 64 >= key.owaves[0]) if key.split else True,
            "r_x": K.rsrc_m(x),
            "r_win": K.rsrc_m(w_in),
            "r_wfb": K.rsrc_m(w_fb),
            "r_wgb": K.rsrc_m(w_gb),
            "r_wo": K.rsrc_m(w_o),
            "r_cw": K.rsrc_m(conv_w),
            "r_dtb": K.rsrc_m(dt_bias),
            "r_alog": K.rsrc_m(a_log),
            "r_nw": K.rsrc_m(norm_w),
            "r_out": K.rsrc_m(out),
            "r_dbg": K.rsrc_m(dbg),
            "r_y": K.rsrc_m(scratch + fx.Int64(lay["y"][0])),
        }  # fmt: skip
        plain = ("slots", "red", "gq", "cv", "pre", "redo", "bflags")  # the other regions: c[name + "_l"]
        for nm, off in offs.items():
            c[nm if nm in plain else nm + "_l"] = base + off
        mname = {"xp": "xp", "fa": "fa", "ga": "ga", "beta": "beta", "gq": "gq_m", "ss": "ss",
                 "yf": "yf"}  # fmt: skip
        for nm, (off, _) in lay.items():
            if nm in mname:
                c[mname[nm]] = sreg(scratch, off, nm)
        K.run(c)
        K.epoch_end(bid, tid, epoch, ep, key.ctas)

    @flyc.jit
    def launch(
        x: Int64,
        w_in: Int64,
        w_fb: Int64,
        w_gb: Int64,
        w_o: Int64,
        conv_w: Int64,
        a_log: Int64,
        dt_bias: Int64,
        norm_w: Int64,
        conv_state: Int64,
        rec_state: Int64,
        slots: Int64,
        out: Int64,
        scratch: Int64,
        epoch: Int64,
        dbg: Int64,
        tl: Int64,
        conv_slot: Int32,
        conv_row: Int32,
        rec_slot: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kkda(
            x, w_in, w_fb, w_gb, w_o, conv_w, a_log, dt_bias, norm_w, conv_state, rec_state,
            slots, out, scratch, epoch, dbg, tl, conv_slot, conv_row, rec_slot,
        ).launch(grid=(key.ctas,), block=(THREADS,), stream=stream)  # fmt: skip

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
class KdaWeights:
    """One KDA layer's tensors on this rank (as vLLM's module holds them)."""

    w_in: torch.Tensor  # in_proj_qkvbfg_a [3P + H + 256, 4096] bf16
    w_fb: torch.Tensor  # f_b_proj [P, 128] bf16
    w_gb: torch.Tensor  # g_b_proj [P, 128] bf16
    w_o: torch.Tensor  # o_proj [4096, P] bf16
    conv_w: torch.Tensor  # conv1d [3P, 4] f32 (vLLM's [3P, 1, 4] viewed)
    a_log: torch.Tensor  # [H] f32
    dt_bias: torch.Tensor  # [P] f32
    norm_w: torch.Tensor  # o_norm [128] bf16

    def check(self, heads: int) -> None:
        p = heads * HEAD
        want = {
            "w_in": ((3 * p + heads + 2 * HEAD, HIDDEN), torch.bfloat16),
            "w_fb": ((p, HEAD), torch.bfloat16),
            "w_gb": ((p, HEAD), torch.bfloat16),
            "w_o": ((HIDDEN, p), torch.bfloat16),
            "conv_w": ((3 * p, CONV), torch.float32),
            "a_log": ((heads,), torch.float32),
            "dt_bias": ((p,), torch.float32),
            "norm_w": ((HEAD,), torch.bfloat16),
        }
        for name, (shape, dt) in want.items():
            t = getattr(self, name)
            assert tuple(t.shape) == shape and t.dtype == dt and t.is_contiguous(), (
                f"KDA {name}: {tuple(t.shape)} {t.dtype}, want {shape} {dt} contiguous"
            )


class KdaMono:
    """The KDA launch's runner on one rank: `heads` local heads (64 / TP)."""

    def __init__(self, heads: int, device, debug: bool = False, timeline: bool = False, **knobs):
        _ensure_writable_flydsl_cache()
        self.heads, self.debug, self.timeline, self.knobs = heads, debug, timeline, knobs
        dev = self.device = torch.device(device)
        self.epoch = torch.zeros(K.EPOCH_WORDS, dtype=torch.int32, device=dev)
        self.tl = torch.zeros(BLOCKS, K.TL_COLS, dtype=torch.int64, device=dev)
        self._scratch: dict[int, torch.Tensor] = {}
        self._dbg: dict[int, torch.Tensor] = {}
        self._kernels: dict[int, object] = {}

    def key(self, tokens: int) -> KdaBuild:
        return KdaBuild(tokens, self.heads, debug=self.debug, timeline=self.timeline, **self.knobs)

    def kernel(self, tokens: int):
        if tokens not in self._kernels:
            self._kernels[tokens] = build_kda(self.key(tokens))
        return self._kernels[tokens]

    def scratch(self, tokens: int) -> torch.Tensor:
        buf = self._scratch.get(tokens)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"KDA mono: width {tokens} first reached in a capture")
            buf = torch.zeros(scratch_bytes(self.key(tokens)), dtype=torch.uint8, device=self.device)
            self._scratch[tokens] = buf
        return buf

    def dbg(self, tokens: int) -> torch.Tensor:
        buf = self._dbg.get(tokens)
        if buf is None:
            n = dbg_words(self.key(tokens)) if self.debug else 1
            buf = torch.zeros(n, dtype=torch.float32, device=self.device)
            self._dbg[tokens] = buf
        return buf

    def dbg_view(self, tokens: int) -> dict[str, torch.Tensor]:
        d = self.dbg(tokens)
        out = {}
        for name, (off, shape) in dbg_layout(self.key(tokens)).items():
            n = 1
            for s in shape:
                n *= s
            out[name] = d[off : off + n].view(shape)
        return out

    def __call__(self, x, w: KdaWeights, conv_state, rec_state, slots, out=None):
        """x [M, 4096] bf16; conv_state [slots, 3, 3P] bf16 (vLLM's SD layout,
        channel stride 1, any slot / row strides); rec_state [slots, H, 128, 128]
        bf16 (inner dims contiguous); slots [M] int32."""
        from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

        M = x.shape[0]
        p = self.heads * HEAD
        assert 1 <= M <= MAX_TOKENS and x.shape[1] == HIDDEN and x.dtype == torch.bfloat16
        assert x.is_contiguous() and slots.dtype == torch.int32 and slots.numel() == M
        assert conv_state.dtype == torch.bfloat16 and conv_state.shape[1:] == (CONV - 1, 3 * p)
        assert conv_state.stride(2) == 1
        assert rec_state.dtype == torch.bfloat16 and rec_state.shape[1:] == (self.heads, HEAD, HEAD)
        assert rec_state.stride()[1:] == (HEAD * HEAD, HEAD, 1)
        if out is None:
            out = torch.empty_like(x)
        _run_compiled(
            self.kernel(M),
            x.data_ptr(),
            w.w_in.data_ptr(),
            w.w_fb.data_ptr(),
            w.w_gb.data_ptr(),
            w.w_o.data_ptr(),
            w.conv_w.data_ptr(),
            w.a_log.data_ptr(),
            w.dt_bias.data_ptr(),
            w.norm_w.data_ptr(),
            conv_state.data_ptr(),
            rec_state.data_ptr(),
            slots.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.epoch.data_ptr(),
            self.dbg(M).data_ptr(),
            self.tl.data_ptr(),
            conv_state.stride(0),
            conv_state.stride(1),
            rec_state.stride(0),
            torch.cuda.current_stream(),
        )
        return out
