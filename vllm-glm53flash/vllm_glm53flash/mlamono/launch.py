# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's DeepSeek-V4.1 mono decode (models/deepseek_v41/amd/mono/
# layer.py, runner.py: a launch's build, epoch and runner) and this plugin's
# kdamono/launch.py, itself adapted from ROCm/ATOM (https://github.com/ROCm/ATOM)
# at 97359d6, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.
"""The indexer launch (`build_idx`) and its host side (`IdxMono`)."""

import os
from dataclasses import dataclass
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
from flydsl.expr.typing import Int32, Int64

from vllm.models.deepseek_v41.amd.mono.common.ops import fresh
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, THREADS, key_tuple
from vllm.models.deepseek_v41.amd.mono.common.sync import Mailbox, sreg

from . import idx as K
from .shape import HIDDEN, ID, IH, IQ, MAX_TOKENS, QLORA, XS, IdxBuild, dbg_layout, dbg_words, scratch_bytes, \
    scratch_layout
from .sources import SOURCES

_STREAM = fx.Stream(None)


def kernel_symbol(stem, **params):
    name = f"{stem}_{kernel_signature(**params)}"
    return f"_ZN5aiter{len(name)}{name}E"


def build_idx(key: IdxBuild):
    lay = scratch_layout(key)
    dlay = dbg_layout(key)

    @fx.struct
    class Smem:
        w: fx.Array[fx.Float32, K.W_WORDS, 16]
        h: fx.Array[fx.Int32, K.H_WORDS, 16]

    @fx.union
    class Lds:
        idx: Smem  # type: ignore[valid-type]

    name = kernel_symbol("glm53f_mla_idx", s=key.tokens, p=key.page, r=key.ring, dbg=key.debug, tl=key.timeline,
                         tk=key.tk)
    keyed = key_tuple(key, SOURCES)
    n64, n32 = len(K.ARGS64), len(K.ARGS32)

    def body(args):
        lds = fx.SharedAllocator().allocate(Lds)
        smem = lds.idx.peek()
        a = dict(zip(K.ARGS64, args[:n64]))
        a32 = dict(zip(K.ARGS32, args[n64:]))
        ep = K._epoch(a["epoch"])
        bid = fx.block_idx.x
        tid = fresh(fx.thread_idx.x)
        K.epoch_begin(bid, tid, a["epoch"], ep)
        mb = Mailbox(ep + 1)
        scratch = a["scratch"]
        c = {
            "key": key, "a": a, "a32": a32, "tid": tid, "lane": tid % 64, "wave": tid // 64, "bid": bid,
            "put": mb.put, "poll": mb.poll, "lw": smem.w.ptr, "lh": smem.h.ptr, "dbg_lay": dlay,
            "iq": sreg(scratch, lay["iq"][0], "iq"), "xs": sreg(scratch, lay["xs"][0], "xs"),
            "lgp": sreg(scratch, lay["lgp"][0], "lgp"),
        }  # fmt: skip
        for nm in ("qc", "x", "wqb", "wxs", "knw", "knb", "ape", "pos", "kslot", "tslot", "dseq", "dbt", "topk",
                   "req", "mbt", "indptr", "kvind", "dbg"):
            c["r_" + nm] = K.rsrc_m(a[nm])
        K.run(c)
        K.epoch_end(bid, tid, a["epoch"], ep)
        K.mark(c, K.TL_COLS - 1)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kidx(
        qc: Int64,
        x: Int64,
        wqb: Int64,
        wxs: Int64,
        knw: Int64,
        knb: Int64,
        ape: Int64,
        kc: Int64,
        tail: Int64,
        pos: Int64,
        kslot: Int64,
        tslot: Int64,
        dseq: Int64,
        dbt: Int64,
        topk: Int64,
        req: Int64,
        mbt: Int64,
        indptr: Int64,
        kvind: Int64,
        scratch: Int64,
        epoch: Int64,
        dbg: Int64,
        tl: Int64,
        qc_s: Int32,
        dbt_s: Int32,
        topk_s: Int32,
        topk_w: Int32,
        mbt_s: Int32,
        mbt_cols: Int32,
        kv_bs: Int32,
        kv_rows: Int32,
        tail_s0: Int32,
        tail_s1: Int32,
    ):
        _ = keyed
        body([qc, x, wqb, wxs, knw, knb, ape, kc, tail, pos, kslot, tslot, dseq, dbt, topk, req, mbt, indptr, kvind, scratch, epoch, dbg, tl, qc_s, dbt_s, topk_s, topk_w, mbt_s, mbt_cols, kv_bs, kv_rows, tail_s0, tail_s1])

    @flyc.jit
    def launch(
        qc: Int64,
        x: Int64,
        wqb: Int64,
        wxs: Int64,
        knw: Int64,
        knb: Int64,
        ape: Int64,
        kc: Int64,
        tail: Int64,
        pos: Int64,
        kslot: Int64,
        tslot: Int64,
        dseq: Int64,
        dbt: Int64,
        topk: Int64,
        req: Int64,
        mbt: Int64,
        indptr: Int64,
        kvind: Int64,
        scratch: Int64,
        epoch: Int64,
        dbg: Int64,
        tl: Int64,
        qc_s: Int32,
        dbt_s: Int32,
        topk_s: Int32,
        topk_w: Int32,
        mbt_s: Int32,
        mbt_cols: Int32,
        kv_bs: Int32,
        kv_rows: Int32,
        tail_s0: Int32,
        tail_s1: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kidx(qc, x, wqb, wxs, knw, knb, ape, kc, tail, pos, kslot, tslot, dseq, dbt, topk, req, mbt, indptr, kvind, scratch, epoch, dbg, tl, qc_s, dbt_s, topk_s, topk_w, mbt_s, mbt_cols, kv_bs, kv_rows, tail_s0, tail_s1).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    assert tuple(K.ARGS64) == ('qc', 'x', 'wqb', 'wxs', 'knw', 'knb', 'ape', 'kc', 'tail', 'pos', 'kslot', 'tslot', 'dseq', 'dbt', 'topk', 'req', 'mbt', 'indptr', 'kvind', 'scratch', 'epoch', 'dbg', 'tl') and tuple(K.ARGS32) == ('qc_s', 'dbt_s', 'topk_s', 'topk_w', 'mbt_s', 'mbt_cols', 'kv_bs', 'kv_rows', 'tail_s0', 'tail_s1')
    return launch


def _ensure_writable_flydsl_cache() -> None:
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


@dataclass(slots=True)
class IdxWeights:
    """One indexer's tensors (replicated on every rank)."""

    wqb: torch.Tensor  # wq_b [4096, 1536] bf16
    wxs: torch.Tensor  # [wk 128 | weights_proj 32 | kpool gate 128] x 4096 bf16 (concatenated once)
    knw: torch.Tensor  # k_norm weight [128] f32
    knb: torch.Tensor  # k_norm bias [128] f32
    ape: torch.Tensor  # kpool ape [4, 128] f32

    @staticmethod
    def make(wq_b, wk_weights_proj, kpool_gate, k_norm_w, k_norm_b, ape):
        assert wq_b.shape == (IQ, QLORA) and wq_b.dtype == torch.bfloat16
        assert wk_weights_proj.shape == (ID + IH, HIDDEN) and wk_weights_proj.dtype == torch.bfloat16
        assert kpool_gate.shape == (ID, HIDDEN) and kpool_gate.dtype == torch.bfloat16
        wxs = torch.cat([wk_weights_proj, kpool_gate], 0).contiguous()
        assert wxs.shape[0] == XS
        return IdxWeights(wq_b.contiguous(), wxs, k_norm_w.float().contiguous(), k_norm_b.float().contiguous(),
                          ape.float().contiguous())


@dataclass(slots=True)
class IdxStep:
    """A decode step's tensors (vLLM's metadata, any of them graph-persistent)."""

    positions: torch.Tensor  # [M] int64
    kslot: torch.Tensor  # indexer slot_mapping [M] int64 (pool-granular)
    tslot: torch.Tensor  # tail slot_mapping [M] int64
    dseq: torch.Tensor  # decode seq_lens (pools) [M] int32
    dbt: torch.Tensor  # decode block table (pages) [M, *] int32
    topk: torch.Tensor  # topk_indices_buffer [*, W] int32
    req: torch.Tensor  # req_id_per_token [M] int32
    mbt: torch.Tensor  # MLA block table [R, *] int32
    indptr: torch.Tensor  # paged_kv_indptr [M + 1] int32
    kvind: torch.Tensor  # paged_kv_indices (out) int32
    kv_bs: int  # MLA block size (tokens)
    kv_rows: int  # BLOCK_STRIDE_ROWS


class IdxMono:
    """The indexer launch's runner (one per process: every MLA layer, fixed scratch per width, a device epoch)."""

    def __init__(self, device, page=32, ring=4, max_pool=64512, debug=False, timeline=False, tk=0):
        _ensure_writable_flydsl_cache()
        self.page, self.ring, self.max_pool, self.debug, self.timeline = page, ring, max_pool, debug, timeline
        self.tk = tk
        dev = self.device = torch.device(device)
        self.epoch = torch.zeros(K.EPOCH_WORDS, dtype=torch.int32, device=dev)
        self._scratch, self._dbg, self._kernels = {}, {}, {}
        self.tl = torch.zeros(BLOCKS, K.TL_COLS, dtype=torch.int64, device=dev)

    def key(self, m) -> IdxBuild:
        return IdxBuild(m, page=self.page, ring=self.ring, max_pool=self.max_pool, debug=self.debug,
                        timeline=self.timeline, tk=self.tk)

    def kernel(self, m):
        if m not in self._kernels:
            self._kernels[m] = build_idx(self.key(m))
        return self._kernels[m]

    def scratch(self, m):
        buf = self._scratch.get(m)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"mlamono idx: width {m} first reached in a capture")
            buf = self._scratch[m] = torch.zeros(scratch_bytes(self.key(m)), dtype=torch.uint8, device=self.device)
        return buf

    def dbg(self, m):
        buf = self._dbg.get(m)
        if buf is None:
            n = dbg_words(self.key(m)) if self.debug else 1
            buf = self._dbg[m] = torch.zeros(n, dtype=torch.float32, device=self.device)
        return buf

    def dbg_view(self, m):
        d = self.dbg(m)
        out = {}
        for name, (off, shape) in dbg_layout(self.key(m)).items():
            out[name] = d[off: off + shape[0] * shape[1]].view(shape)
        return out

    def lg_view(self, m):
        off, n = scratch_layout(self.key(m))["lgp"]
        return self.scratch(m)[off: off + n].view(torch.float32).view(m, self.max_pool, 2)[..., 0]

    def __call__(self, qc, x, w: IdxWeights, kcache, tail, st: IdxStep):
        from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

        m = x.shape[0]
        assert 1 <= m <= MAX_TOKENS and x.shape == (m, HIDDEN) and qc.shape == (m, QLORA)
        assert x.is_contiguous() and qc.stride(1) == 1 and qc.stride(0) % 8 == 0 and x.dtype == qc.dtype == torch.bfloat16
        assert kcache.dtype == torch.uint8 and kcache.shape[1:] == (self.page, ID + 4)
        assert kcache.stride(0) == self.page * (ID + 4)
        assert tail.dtype == torch.bfloat16 and tail.dim() == 4 and tail.shape[1:] == (2, self.ring, ID)
        assert tail.stride()[1:] == (self.ring * ID, ID, 1) or tail.stride(2) == ID
        for t in (st.positions, st.kslot, st.tslot):
            assert t.dtype == torch.int64 and t.is_contiguous()
        assert st.mbt.shape[1] <= K.MBT_MAX and st.topk.shape[1] <= K.TOPK_W_MAX, (st.mbt.shape, st.topk.shape)
        for t in (st.dseq, st.req, st.indptr, st.dbt, st.topk, st.mbt, st.kvind):
            assert t.dtype == torch.int32 and t.stride(-1) == 1, (t.dtype, t.stride())
        _run_compiled(
            self.kernel(m),
            qc.data_ptr(), x.data_ptr(), w.wqb.data_ptr(), w.wxs.data_ptr(), w.knw.data_ptr(), w.knb.data_ptr(),
            w.ape.data_ptr(), kcache.data_ptr(), tail.data_ptr(), st.positions.data_ptr(), st.kslot.data_ptr(),
            st.tslot.data_ptr(), st.dseq.data_ptr(), st.dbt.data_ptr(), st.topk.data_ptr(), st.req.data_ptr(),
            st.mbt.data_ptr(), st.indptr.data_ptr(), st.kvind.data_ptr(), self.scratch(m).data_ptr(),
            self.epoch.data_ptr(), self.dbg(m).data_ptr(), self.tl.data_ptr(),
            qc.stride(0) // 2, st.dbt.stride(0), st.topk.stride(0), st.topk.shape[1], st.mbt.stride(0), st.mbt.shape[1], st.kv_bs,
            st.kv_rows, tail.stride(0), tail.stride(1),
            torch.cuda.current_stream(),
        )  # fmt: skip


# ---------------------------------------------------------------- POST
def build_post(key):
    from . import post as P
    from .shape import post_scratch_layout

    lay = post_scratch_layout(key)

    @fx.struct
    class Smem:
        w: fx.Array[fx.Float32, P.W_WORDS, 16]

    @fx.union
    class Lds:
        post: Smem  # type: ignore[valid-type]

    name = kernel_symbol("glm53f_mla_post", s=key.tokens, ck=key.ck, op=key.opre, dbg=key.debug, tl=key.timeline,
                         tk=key.tk, o=key.oproj)
    keyed = key_tuple(key, SOURCES)
    n64 = len(P.ARGS64)

    def body(args):
        lds = fx.SharedAllocator().allocate(Lds)
        smem = lds.post.peek()
        a = dict(zip(P.ARGS64, args[:n64]))
        a32 = dict(zip(P.ARGS32, args[n64:]))
        ep = K._epoch(a["epoch"])
        bid = fx.block_idx.x
        tid = fresh(fx.thread_idx.x)
        K.epoch_begin(bid, tid, a["epoch"], ep)
        mb = Mailbox(ep + 1)
        scratch = a["scratch"]
        c = {"key": key, "a": a, "a32": a32, "tid": tid, "lane": tid % 64, "wave": tid // 64, "bid": bid,
             "put": mb.put, "poll": mb.poll, "mb": mb, "lw": smem.w.ptr, "spins": []}
        for nm in ("part", "pstat", "o", "v"):
            c[nm] = sreg(scratch, lay[nm][0], nm)
        for nm in ("q", "kvind", "indptr", "wuvt", "wo", "out"):
            c["r_" + nm] = K.rsrc_m(a[nm])
        P.run(c)
        K.epoch_end(bid, tid, a["epoch"], ep)
        P.mark(c, P.TL_COLS - 1)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kpost(q: Int64, kv: Int64, kvind: Int64, indptr: Int64, wuvt: Int64, wo: Int64, out: Int64, scratch: Int64,
              epoch: Int64, dbg: Int64, tl: Int64, q_s: Int32, scale2: Int32, out_s: Int32, q_hs: Int32):
        _ = keyed
        body([q, kv, kvind, indptr, wuvt, wo, out, scratch, epoch, dbg, tl, q_s, scale2, out_s, q_hs])

    @flyc.jit
    def launch(q: Int64, kv: Int64, kvind: Int64, indptr: Int64, wuvt: Int64, wo: Int64, out: Int64, scratch: Int64,
               epoch: Int64, dbg: Int64, tl: Int64, q_s: Int32, scale2: Int32, out_s: Int32, q_hs: Int32,
               stream: fx.Stream = _STREAM):
        _ = keyed
        kpost(q, kv, kvind, indptr, wuvt, wo, out, scratch, epoch, dbg, tl, q_s, scale2, out_s, q_hs).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream)

    assert tuple(P.ARGS64) == ("q", "kv", "kvind", "indptr", "wuvt", "wo", "out", "scratch", "epoch", "dbg", "tl")
    assert tuple(P.ARGS32) == ("q_s", "scale2", "out_s", "q_hs")
    return launch


@dataclass(slots=True)
class PostWeights:
    """One MLA layer's POST tensors (this rank's heads)."""

    wuvt: torch.Tensor  # W_UV^T [heads, 256, 512] bf16 (a contiguous copy: rows of the MFMA A operand)
    wo: torch.Tensor  # o_proj weight [4096, heads x 256] bf16

    @staticmethod
    def make(w_uv, o_proj_w=None):
        """o_proj_w None: a launch built without o_proj (v out)."""
        from .shape import DL, DV, NO

        h = w_uv.shape[0]
        assert h in (16, 32) and w_uv.shape == (h, DL, DV) and w_uv.dtype == torch.bfloat16, (w_uv.shape, w_uv.dtype)
        if o_proj_w is None:
            o_proj_w = torch.empty(0, dtype=torch.bfloat16, device=w_uv.device)
        else:
            assert o_proj_w.shape == (NO, h * DV) and o_proj_w.dtype == torch.bfloat16 and o_proj_w.is_contiguous()
        return PostWeights(w_uv.transpose(1, 2).contiguous(), o_proj_w)


class PostMono:
    """The POST launch's runner (one per process: every MLA layer, fixed scratch per width, a device epoch)."""

    def __init__(self, device, debug=False, timeline=False, tk=0, ck=None, opre=8, oproj=True, heads=32):
        _ensure_writable_flydsl_cache()
        self.heads = heads
        self.debug, self.timeline, self.tk, self.ck, self.opre = debug, timeline, tk, ck, opre
        self.oproj = oproj
        dev = self.device = torch.device(device)
        self.epoch = torch.zeros(K.EPOCH_WORDS, dtype=torch.int32, device=dev)
        self._scratch, self._kernels = {}, {}
        self.tl = torch.zeros(BLOCKS, 8, dtype=torch.int64, device=dev)
        self.dbg = torch.zeros(1, dtype=torch.float32, device=dev)

    def key(self, m):
        from .shape import PostBuild

        return PostBuild(m, opre=self.opre, debug=self.debug, timeline=self.timeline, tk=self.tk, oproj=self.oproj,
                         heads=self.heads)

    def kernel(self, m):
        if m not in self._kernels:
            self._kernels[m] = build_post(self.key(m))
        return self._kernels[m]

    def scratch(self, m):
        from .shape import post_scratch_bytes

        buf = self._scratch.get(m)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"mlamono post: width {m} first reached in a capture")
            buf = self._scratch[m] = torch.zeros(post_scratch_bytes(self.key(m)), dtype=torch.uint8,
                                                 device=self.device)
        return buf

    def __call__(self, q, kv_rows, kvind, indptr, w: PostWeights, scale, out):
        """q [M, heads, 512] bf16 (absorbed), kv_rows: the flat KV row view [rows, 512] bf16 (`flat_kv_row_view`),
        kvind / indptr: paged_kv_indices / paged_kv_indptr (<= 2048 a row), out [M, 4096] bf16."""
        import math
        import struct

        from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

        from .shape import DL, DV, NO, POST_MAX

        m = q.shape[0]
        assert 1 <= m <= POST_MAX and q.shape[1:] == (self.heads, DL) and q.dtype == torch.bfloat16
        assert q.stride(2) == 1 and q.stride(1) % 8 == 0 and q.stride(0) % 8 == 0
        assert kv_rows.dtype == torch.bfloat16 and kv_rows.shape[-1] == DL and kv_rows.stride(-2) == DL
        assert kvind.dtype == torch.int32 and indptr.dtype == torch.int32 and indptr.numel() >= m + 1
        assert out.shape == (m, NO if self.oproj else self.heads * DV) and out.dtype == torch.bfloat16 and out.stride(1) == 1 \
            and out.stride(0) % 2 == 0
        s2 = struct.unpack("<i", struct.pack("<f", float(scale) * math.log2(math.e)))[0]
        _run_compiled(
            self.kernel(m),
            q.data_ptr(), kv_rows.data_ptr(), kvind.data_ptr(), indptr.data_ptr(), w.wuvt.data_ptr(),
            w.wo.data_ptr(), out.data_ptr(), self.scratch(m).data_ptr(), self.epoch.data_ptr(), self.dbg.data_ptr(),
            self.tl.data_ptr(), q.stride(0), s2, out.stride(0), q.stride(1),
            torch.cuda.current_stream(),
        )  # fmt: skip
