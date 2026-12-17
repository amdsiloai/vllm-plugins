"""GLM53F_SP=1 (TP > 1): prefill-size steps on ONE stream, the layer's two all-reduces replaced by copy-engine (SDMA)
transfers and sequence-parallel seams (transfers by sdma/comm.py).

A step of N rows (N >= GLM53F_SP_MIN, not under graph capture, no PP, no aux hidden states) runs in two sub-batches
s = rows [lo, hi), q = (hi - lo) / W rows per rank; rank r owns rows lo + r q .. lo + (r + 1) q of each. The mHC
residual streams (residual, post, comb) live on the own rows only. Each stock all-reduce becomes

    reduce-scatter of the partial (copy engines) -> seam: the rank-order fp32 sum of the pieces on the own rows, then
    the stock mHC op of that point (post + pre + RMSNorm) on those rows -> all-gather of its output (copy engines)

so per layer (with the attention core on the whole batch, its metadata the step's):

    wait AG x_0, x_1 -> attention -> o_proj(0) [RS a_0] -> o_proj(1)            (o_proj split by rows in the call)
    seam A(0) [AG y_0]; [RS a_1]; MoE(0) on y_0's rows; seam A(1) [AG y_1]; [RS m_0]
    MoE(1) on y_1's rows; seam B(0) [AG x_0 of the next layer]; [RS m_1]; seam B(1) at the next layer's head

Every transfer starts right after its producer and is waited right before its consumer; a sub-batch's gather is
issued before a reduce-scatter needed later (one copy engine per peer pair, transfers in issue order). While this
forward runs the stock layers return partials: tensor_model_parallel_all_reduce is the identity in vLLM's linear
layers (o_proj, the dense MLP's down_proj) and MoE runner. The last layer's seam B is hc_post + contract + the final
norm, then the output rows are gathered. Rows that don't split over 2 W are padded with copies of the last row for
the transfers and the row-local ops; the attention sees the N real rows only (its partial is 0 on pad rows).

Numerics: for TP2 the two-term seam sum equals the stock all-reduce bitwise (bf16 of the fp32 sum either way); the
row-local ops are the stock ones on fewer rows (kernels chosen by row count may differ: MoE tiles at 8k vs 16k rows).
GLM53F_XTM's tile-major hand-off is bypassed on this path (the norm's output goes to the gather, not the projection).

Env: GLM53F_SP_MIN (8192 rows), GLM53F_SP_SPLIT (0.5: sub-batch 0's share of the rows), GLM53F_SP_POOL_MIB (1024:
the landing pool per rank, made at the first SP step, a collective over the TP CPU group), GLM53F_SP_STATS=S (60:
rank 0 logs the steps per path every S seconds; 0 = off), GLM53F_SP_MID=1 (default): seam A(1) runs inside MoE(0)
and seam B(0) inside MoE(1), right before the MoE's stage 2 (aiter's fused_moe_2stages offers its stage-2 call to
`aiter.fused_moe.kernel_bench_callable`, None in serving; a list whose append runs the pending seam), so the gather
they start has stage 2 as cover; a dense MLP runs it right after.
GLM53F_SP_FRONT=1 (default; needs GLM53F_INPROJ + GLM53F_XTM): a KDA layer's input is gathered tile-major (the mHC norm
writes this rank's piece straight into the gather, as XTM does at TP1) and its projection runs per sub-batch from the
landing region, sub-batch 0's while sub-batch 1's seam B and gather are in flight; no whole-step copy. Sub-batches
that aren't whole 1024-row groups land row-major (our v5 GEMM copies them tile-major; below its range the layer's
own GEMM).
GLM53F_SP_EMB=1 (default): the embedding rows of this rank's own rows looked up in a full copy of the vocab-parallel
table (gathered once at the first SP step, +(W-1)/W of the table per GPU: ~0.63 GB at TP2), instead of the stock
lookup's all-reduce of [N, 4096]; checked bitwise against the stock lookup on a sample of ids first (else off).
GLM53F_SP_HALF=1 (default, with the front): a KDA layer's attention runs per sub-batch on its own metadata (the GDN
builder also builds each sub-batch's from the split common metadata; the request holding the split row continues in
sub-batch 1 from sub-batch 0's state and conv cache, as chunked prefill does across steps), in the order front(0)
[seam B(1) -> AG x_1] core(0) tail(0) [RS a_0] front(1) [seam A(0) -> AG y_0] core(1) tail(1) [RS a_1]; steps with
spec-decode rows or prefix-cache checkpoints keep the whole-batch attention.
GLM53F_SP_MHALF=1 (off by default; the sub-batches' metadata is built before the whole step's, GLM53F_SP_MSUB_PRE=0 for
the other order (debug)); with the KDA half path: in a step where the KDA layers run per sub-batch, an MLA layer's
attention does too (sparse MLA, indexer and kpool-tail builders also build each sub-batch's metadata, each on its own
copy of the builder's small buffers): MLA(0) [after its indexer: seam B(1) -> AG x_1] [RS a_0] MLA(1) [after its
indexer: seam A(0) -> AG y_0] [RS a_1], instead of waiting for both sub-batches' inputs. Only steps whose sub-batches
both take the sparse (MQA) prefill route: with the dense / masked MHA routes (prompts within the top-k, e.g. gsm8k) the
per-sub-batch calls hit a GPU memory fault (cause unknown).
GLM53F_SP_FP4=1 (off by default; needs the shared expert fused into the MoE, GLM53F_SHX(_EP)): a MoE layer's input is
gathered as MXFP4 + e8m0 scales + the routed top-k (2240 instead of 8192 bytes a row): the seam runs the router and
aiter's own 1x32 MX quant (per_1x32_mx_quant_hip, the kernel aiter's fused MoE runs on its input at these row counts:
bitwise) on the own rows; the MoE call then gets a placeholder bf16 input, the gate is skipped, the router returns the
gathered routed top-k (+ vLLM's fused shared-expert columns for these rows) and aiter's fused MoE the gathered MXFP4
input with its scales (aiter then only sorts the scales).
GLM53F_SP_Q8=1: the reduce-scatters' pieces go as int8 in groups of 128 with an fp32 scale a group (absmax / 127,
round half away from zero; 1.03 bytes a value instead of 2): quantized from the partial before the send, dequantized in
the seam's rank-order fp32 sum (the INT8 quick all-reduce's precision class).
GLM53F_SP_CHECK=n (debug, syncs): the first n layers run through checks: each seam's sum vs the stock all-reduce of
the whole partial (tp.all_reduce, expected bitwise at TP2) and each MoE / MLP by sub-batch vs one call on all rows.
"""

import os
import time

MOD = "vllm.models.glm5next.common.model"
_MIN = int(os.environ.get("GLM53F_SP_MIN", "8192"))
_SPLIT = float(os.environ.get("GLM53F_SP_SPLIT", "0.5"))
_POOL = int(os.environ.get("GLM53F_SP_POOL_MIB", "1024"))
_STATS = float(os.environ.get("GLM53F_SP_STATS", "60") or 0)
_MID = os.environ.get("GLM53F_SP_MID", "1") == "1"
_CHECK = [int(os.environ.get("GLM53F_SP_CHECK", "0") or 0)]
_FRONT = os.environ.get("GLM53F_SP_FRONT", "1") == "1"
_EMB = os.environ.get("GLM53F_SP_EMB", "1") == "1"
_HALF = os.environ.get("GLM53F_SP_HALF", "1") == "1"
_MHALF = os.environ.get("GLM53F_SP_MHALF", "0") == "1"
_MSUB_PRE = os.environ.get("GLM53F_SP_MSUB_PRE", "1") == "1"     # debug: 0 = the whole step's metadata built first
_FP4 = os.environ.get("GLM53F_SP_FP4", "0") == "1"
_Q8 = os.environ.get("GLM53F_SP_Q8", "0") == "1"
_QG = 128                      # values a scale (GLM53F_SP_Q8)

_S = {"noar": False, "split": None, "front": None, "after": None, "comm": {}, "ok": None, "t": 0.0}
stats = {"sp": 0, "sp_rows": 0, "stock": 0, "pad": 0, "mid": 0, "front": 0, "tm": 0, "rm": 0, "half": 0, "mhalf": 0,
         "fp4": 0}
_pre2 = [None]                   # the seam to run right before the next MoE stage 2


class _MidHook(list):
    def append(self, item):
        if item[0] == "stage2" and _pre2[0] is not None:
            cb, _pre2[0] = _pre2[0], None
            stats["mid"] += 1
            cb()


_FP4_ROW = 4096 // 2 + 4096 // 32 + 8 * 4 * 2     # xq, e8m0 scales, top-8 ids (int32), weights (fp32): 2240 B


def _fp4_dtype():
    return _torch().float4_e2m1fn_x2


def _e8m0_dtype():
    return _torch().float8_e8m0fnu


def _fp4_ok(layer):
    """A MoE layer whose MoE call takes the gathered MXFP4 input: no separate shared expert (fused into the MoE),
    a gate held by the runner, top-8 (the row layout)."""
    if not getattr(layer, "_mlp_is_moe", False):
        return False
    run = layer.mlp.experts
    return (getattr(run, "_glm53f_fp4", False) and run.shared_experts is None and run.gate is not None
            and getattr(run.router, "top_k", 8) == 8)


def _fp4_patch(run):
    """The runner's gate (skipped) and router (the gathered top-k) for a MoE call fed by moe_in()."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import inject_shared_expert_weights

    gate, router = run.gate, run.router
    g_orig, r_orig = gate.forward, router.select_experts
    nshared = getattr(router, "num_fused_shared_experts", 0) or 0

    def gate_fwd(x, *a, **k):
        sub = _S.get("moe_sub")
        if sub is None or x.data_ptr() != sub[0]:
            return g_orig(x, *a, **k)
        return torch_empty((x.shape[0], gate.weight.shape[0]), gate.weight.dtype, x.device), None

    def select(hidden_states, router_logits, *a, **k):
        sub = _S.get("moe_sub")
        if sub is None or hidden_states.data_ptr() != sub[0]:
            return r_orig(hidden_states, router_logits, *a, **k)
        w, ids = sub[3], sub[4]
        if nshared:
            w, ids = inject_shared_expert_weights(w, ids, w.shape[1], nshared)
        return w, ids

    gate.forward = gate_fwd
    router.select_experts = select
    run._glm53f_fp4 = True


def torch_empty(shape, dtype, device):
    return _torch().empty(shape, dtype=dtype, device=device)


def _install_fp4(log):
    from vllm._aiter_ops import rocm_aiter_ops as ops

    orig = ops.fused_moe
    if getattr(orig, "_glm53f_sp", False):
        return

    def fused_moe(hidden_states, *a, **k):
        sub = _S.get("moe_sub")
        if sub is None or hidden_states.data_ptr() != sub[0]:
            return orig(hidden_states, *a, **k)
        _S["moe_sub"] = None
        k["a1_scale"] = sub[2]
        if k.get("output_dtype") is None:
            k["output_dtype"] = hidden_states.dtype
        return orig(sub[1], *a, **k)

    fused_moe._glm53f_sp = True
    ops.fused_moe = staticmethod(fused_moe)


def _dense_mid(mlp):
    """A dense layer's MLP (instance forward): the pending seam between gate_up and down (as stage 2 for a MoE)."""
    orig = mlp.forward

    def forward(x):
        if _pre2[0] is None:
            return orig(x)
        gate_up, _ = mlp.gate_up_proj(x)
        x = mlp.act_fn(gate_up)
        cb, _pre2[0] = _pre2[0], None
        stats["mid"] += 1
        cb()
        x, _ = mlp.down_proj(x)
        return x

    mlp.forward = forward


def _install_mid():
    import aiter.fused_moe as fm

    if not isinstance(fm.kernel_bench_callable, _MidHook):
        if fm.kernel_bench_callable is not None:
            raise RuntimeError("glm53flash: SP: aiter.fused_moe.kernel_bench_callable is in use")
        fm.kernel_bench_callable = _MidHook()
_K = {}


def _kernels():
    if not _K:
        import triton
        import triton.language as tl

        @triton.jit
        def copy32(dst, src, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            tl.store(dst + offs, tl.load(src + offs, mask=m), mask=m)

        @triton.jit
        def q8(src, dv, ds, ngroups, G: tl.constexpr, QG: tl.constexpr):
            """G groups of QG bf16 values a program -> int8 (dv) + an fp32 scale a group (ds): absmax / 127."""
            g = tl.program_id(0).to(tl.int64) * G + tl.arange(0, G)
            gm = g < ngroups
            offs = g[:, None] * QG + tl.arange(0, QG)[None, :]
            x = tl.load(src + offs, mask=gm[:, None], other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(x), axis=1)
            sc = amax / 127.0
            inv = tl.where(sc > 0, 1.0 / sc, 0.0)
            y = x * inv[:, None]
            y = tl.where(y >= 0, y + 0.5, y - 0.5).to(tl.int32)
            y = tl.minimum(tl.maximum(y, -127), 127)
            tl.store(dv + offs, y.to(tl.int8), mask=gm[:, None])
            tl.store(ds + g, sc, mask=gm)

        @triton.jit
        def sumq8(o, own, lv, ls, n, sv, ss, R: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
                  QG: tl.constexpr):
            """o = the fp32 sum, in rank order, of W row blocks of n values: block R is `own` (bf16), block k != R
            sender k's int8 piece (values at lv + i sv, scales at ls + i ss, i = k's index among R's peers)."""
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            acc = tl.zeros([BLOCK], tl.float32)
            for k in tl.static_range(W):
                if k == R:
                    acc += tl.load(own + offs, mask=m).to(tl.float32)
                else:
                    i = k - (k > R)
                    v = tl.load(lv + i * sv + offs, mask=m).to(tl.float32)
                    acc += v * tl.load(ls + i * ss + offs // QG, mask=m)
            tl.store(o + offs, acc.to(o.dtype.element_ty), mask=m)

        _K["copy"], _K["triton"], _K["q8"], _K["sumq8"] = copy32, triton, q8, sumq8
    return _K


def _copy(dst, src):
    """dst <- src, both contiguous, same bytes: a Triton copy."""
    assert dst.is_contiguous() and src.is_contiguous() and dst.numel() * dst.element_size() == \
        src.numel() * src.element_size()
    k = _kernels()
    n = dst.numel() * dst.element_size() // 4
    k["copy"][(k["triton"].cdiv(n, 8192),)](dst.view(-1).view(_torch().int32), src.view(-1).view(_torch().int32), n,
                                            BLOCK=8192)


def _torch():
    import torch

    return torch


def _log():
    from . import _log as log

    return log()


def _comm(tp, dev, log):
    """This rank's SdmaComm (made at the first SP step, every TP rank together; None if any rank can't)."""
    if dev.index not in _S["comm"]:
        import torch.distributed as dist

        err = ""
        try:
            from .sdma.comm import SdmaComm  # noqa: F401
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        errs = [None] * tp.world_size
        dist.all_gather_object(errs, err, group=tp.cpu_group)
        comm = None
        if any(errs):
            log.error("glm53flash: SP off (stock all-reduces stay): %s", [e for e in errs if e][0])
        else:
            from .sdma.comm import SdmaComm

            comm = SdmaComm(tp.cpu_group, dev, pool_bytes=_POOL << 20)
            log.info("glm53flash: SP on: copy engines %s, landing pool %d MiB per rank, sub-batch split %.2f, from "
                     "%d rows", comm.engine, _POOL, _SPLIT, _MIN)
        _S["comm"][dev.index] = comm
    return _S["comm"][dev.index]


def _eligible(model, n, intermediate_tensors, kw):
    torch = _torch()
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size

    if n < _MIN or intermediate_tensors is not None or kw or torch.cuda.is_current_stream_capturing():
        return False
    if get_pp_group().world_size > 1 or get_tensor_model_parallel_world_size() < 2 or model.aux_hidden_state_layers:
        return False
    if _S["ok"] is None:
        layers = list(model.layers[model.start_layer:model.end_layer])
        _S["ok"] = (model.start_layer == 0 and len(layers) > 1
                    and all(getattr(m, "mhc", False) and not getattr(m, "is_mtp_layer", False)
                            and not getattr(m, "use_mega_mhc", False) for m in layers))
        _log().info("glm53flash: SP model eligible: %s (%d layers)", _S["ok"], len(layers))
    return _S["ok"]


def _hc(layer, which):
    """The stock mHC ops of the decoder layer, bypassing GLM53F_XTM's tile-major hand-off (its originals)."""
    from . import _tm

    o = _tm.get("orig")
    if o is not None:
        return {"fpp": o[1], "pre": o[2]}[which].__get__(layer)
    return {"fpp": layer.hc_fused_post_pre, "pre": layer.hc_pre}[which]


def _embed_table(model, tp, log):
    """The full embedding table on this rank (None: off). Every rank decides alike (the check's outcome is
    all-gathered)."""
    if "emb" in _S:
        return _S["emb"]
    torch = _torch()
    import torch.distributed as dist

    full, ok, why = None, False, ""
    try:
        emb = model.embed_tokens
        w = emb.weight
        full = tp.all_gather(w.data.contiguous(), dim=0)
        V = getattr(emb, "org_vocab_size", None) or getattr(emb, "num_embeddings", w.shape[0] * tp.world_size)
        g = torch.Generator(device="cpu").manual_seed(0)
        ids = torch.cat([torch.randint(0, V, (4093,), generator=g), torch.tensor([0, V - 1, V // 2])]).to(w.device)
        _S["noar"] = False
        ref = model.embed_input_ids(ids)
        ok = bool(torch.equal(torch.nn.functional.embedding(ids, full), ref))
        why = "" if ok else "lookup in the gathered table differs from the stock lookup"
    except Exception as e:  # noqa: BLE001
        why = f"{type(e).__name__}: {e}"
    oks = [None] * tp.world_size
    dist.all_gather_object(oks, ok, group=tp.cpu_group)
    if all(oks):
        _S["emb"] = full
        log.info("glm53flash: SP: full embedding table per rank (%s, %.2f GB), own rows looked up locally",
                 tuple(full.shape), full.numel() * full.element_size() / 1e9)
    else:
        _S["emb"] = None
        log.warning("glm53flash: SP: embedding stays vocab-parallel (%s)", why or "another rank's check failed")
    return _S["emb"]


def _split(N, W):
    """(padded rows, sub-batch 0's rows) of an SP step of N rows (also the metadata hook's split)."""
    Np = N + (-N) % (2 * W)
    return Np, min(max(W, int(round(Np * _SPLIT / W)) * W), Np - W)


def _split_common(m, a):
    """CommonAttentionMetadata of rows [0, a) and [a, N): the request holding row a is cut in two (its second part
    continues from the first's state, as chunked prefill does across steps). None if the split doesn't apply."""
    torch = _torch()
    qc = m.query_start_loc_cpu
    R, N = m.num_reqs, int(qc[-1])
    if not 0 < a < N:
        return None
    ql = (qc[1:] - qc[:-1])[:R]
    nd = int((ql == 1).to(torch.int32).cumprod(0).sum())          # leading decode rows (vLLM orders them first)
    if int(qc[nd]) >= a:
        return None                                                 # sub-batch 0 would be decode-only
    k = int(torch.searchsorted(qc, torch.tensor(a, dtype=qc.dtype), right=True)) - 1   # qc[k] <= a < qc[k+1]
    cut = int(qc[k + 1]) - a if int(qc[k]) < a else 0
    r0 = k + 1 if int(qc[k]) < a else k
    dev = m.query_start_loc.device

    def part(rows, tok, qcpu, seq, ub):
        kw = dict(query_start_loc=qcpu.to(dev, non_blocking=True), query_start_loc_cpu=qcpu,
                  seq_lens=seq, num_reqs=rows.stop - rows.start, num_actual_tokens=tok.stop - tok.start,
                  max_query_len=int((qcpu[1:] - qcpu[:-1]).max()), block_table_tensor=m.block_table_tensor[rows],
                  slot_mapping=m.slot_mapping[tok], _num_computed_tokens_cache=None,
                  _token_to_req_indices_cache=None)
        if m.positions is not None:
            kw["positions"] = m.positions[tok]
        if ub is not None:
            kw["seq_lens_cpu_upper_bound"] = ub
        for f in ("is_prefilling", "req_idx", "rswa_prefix_lens"):
            v = getattr(m, f, None)
            if v is not None and getattr(v, "ndim", 0) > 0 and v.shape[0] >= R:
                kw[f] = v[rows]
        return m.replace(**kw)

    ub = m.seq_lens_cpu_upper_bound
    q0 = qc[:r0 + 1].clone()
    q0[-1] = a
    s0 = m.seq_lens[:r0].clone()
    u0 = None if ub is None else ub[:r0].clone()
    if cut:
        s0[-1] -= cut
        if u0 is not None:
            u0[-1] -= cut
    q1 = qc[k:R + 1] - a
    q1[0] = 0
    m0 = part(slice(0, r0), slice(0, a), q0, s0, u0)
    m1 = part(slice(k, R), slice(a, N), q1, m.seq_lens[k:R], None if ub is None else ub[k:R])
    return m0, m1, slice(0, r0), slice(k, R)


def _install_sub_md(log):
    """GDN / KDA metadata builder: for an SP-size step without spec rows, also the metadata of each sub-batch
    (md._glm53f_sub = (a, md0, md1)), built by the builder itself on the split common metadata."""
    import importlib

    B = importlib.import_module("vllm.v1.attention.backends.gdn_attn").GDNAttentionMetadataBuilder
    orig = B.build
    if getattr(orig, "_glm53f_sp", False):
        return

    def build(self, common_prefix_len, common_attn_metadata, num_accepted_tokens=None,
              num_decode_draft_tokens_cpu=None, fast_build=False):
        md = orig(self, common_prefix_len, common_attn_metadata, num_accepted_tokens, num_decode_draft_tokens_cpu,
                  fast_build)
        try:
            m = common_attn_metadata
            if "W" not in _S:
                from vllm.distributed import get_tensor_model_parallel_world_size

                _S["W"] = get_tensor_model_parallel_world_size()
            W = _S["W"]
            if W > 1 and m.num_actual_tokens >= _MIN:
                why = ("spec" if md.num_spec_decodes else "noprefill" if not md.num_prefills else
                       "checkpoint" if md.checkpoint is not None else "")
                if not why:
                    a = _split(m.num_actual_tokens, W)[1]
                    sp = _split_common(m, a)
                    why = "split" if sp is None else ""
                if not why:
                    md0 = orig(self, 0, sp[0], None, None, fast_build)
                    md1 = orig(self, 0, sp[1], None, None, fast_build)
                    if md0.num_prefills > 0 and md1.num_prefills > 0 and md1.num_decodes == 0:
                        md._glm53f_sub = (a, md0, md1, sp[2], sp[3])
                    else:
                        why = "parts"
                k = "sub_" + (why or "ok")
                stats[k] = stats.get(k, 0) + 1
        except Exception as e:  # noqa: BLE001
            if not _S.get("sub_err"):
                _S["sub_err"] = True
                log.error("glm53flash: SP: sub-batch metadata failed (whole-batch attention stays): %s: %s",
                          type(e).__name__, e)
        return md

    build._glm53f_sp = True
    B.build = build
    orig_upd = B.update_block_table

    def update_block_table(self, metadata, blk_table, slot_mapping):
        """Other KV-cache groups reuse the first group's metadata with their own state indices: so do the
        sub-batches' (rows of the batch's block table)."""
        from dataclasses import replace

        md = orig_upd(self, metadata, blk_table, slot_mapping)
        sub = getattr(metadata, "_glm53f_sub", None)
        if sub is not None:
            blk = (self.mamba_aligned_state_indices if self.vllm_config.cache_config.enable_prefix_caching
                   else blk_table)
            parts = []
            for m_s, rows in ((sub[1], sub[3]), (sub[2], sub[4])):
                ns = blk[rows][:, 0]
                parts.append(replace(m_s, non_spec_state_indices_tensor=ns, prefill_state_indices=ns[m_s.num_decodes:]))
            md._glm53f_sub = (sub[0], parts[0], parts[1], sub[3], sub[4])
        return md

    update_block_table._glm53f_sp = True
    B.update_block_table = update_block_table


_MLA_BUILDERS = (("vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse", "ROCMAiterMLASparseMetadataBuilder"),
                 ("vllm.v1.attention.backends.mla.indexer", "DeepseekV32IndexerMetadataBuilder"),
                 ("vllm.v1.attention.backends.mla.indexer", "KpoolTailMetadataBuilder"))
_SHADOW_MAX = 64 << 20      # builder tensors up to this size get a copy per sub-batch; larger ones are workspaces


def _shadow_build(self, orig, s, m, a, k):
    """orig(self, 0, m) on sub-batch s's own copy of the builder's state (its small tensors, the _prev* extents):
    the builders write their metadata into persistent buffers, which the whole step's metadata holds too."""
    torch = _torch()
    sh = self.__dict__.setdefault("_glm53f_shadow", [None, None])
    if sh[s] is None:
        d, big = {}, []
        for n, v in self.__dict__.items():
            if isinstance(v, torch.Tensor):
                if v.numel() * v.element_size() <= _SHADOW_MAX:
                    d[n] = v.clone()
                else:
                    big.append(n)
            elif n.startswith("_prev"):
                d[n] = v
        sh[s] = d
        if s == 0:
            _log().info("glm53flash: SP: %s sub-batch metadata on own copies of %d buffers (shared: %s)",
                        type(self).__name__, sum(isinstance(v, torch.Tensor) for v in d.values()), big)
    saved = {n: self.__dict__[n] for n in sh[s]}
    self.__dict__.update(sh[s])
    try:
        return orig(self, 0, m, *a, **k)
    finally:
        sh[s] = {n: self.__dict__[n] for n in saved}
        self.__dict__.update(saved)


def _install_sub_md_mla(log):
    """MLA-layer metadata builders (sparse MLA, indexer, kpool tail): for an SP-size step, also each sub-batch's
    metadata (md._glm53f_sub = (a, md0, md1)); used in steps whose KDA layers run per sub-batch."""
    import importlib

    for mod, name in _MLA_BUILDERS:
        try:
            B = getattr(importlib.import_module(mod), name)
        except (ImportError, AttributeError) as e:
            log.warning("glm53flash: SP: no %s.%s (%s): MLA layers keep the whole-batch attention", mod, name, e)
            continue
        orig = B.__dict__.get("build")
        if orig is None or getattr(orig, "_glm53f_sp", False):
            continue

        def build(self, common_prefix_len, common_attn_metadata, *a, _orig=orig, **k):
            # the sub-batches' metadata first, the whole step's last: state the shadow copies miss (buffers held
            # below the builder's own attributes) then holds the whole step's values, which steps that keep the
            # whole-batch attention (other prefill routes) read
            sub = None
            try:
                m = common_attn_metadata
                if "W" not in _S:
                    from vllm.distributed import get_tensor_model_parallel_world_size

                    _S["W"] = get_tensor_model_parallel_world_size()
                if _S["W"] > 1 and m.num_actual_tokens >= _MIN:
                    sa = _split(m.num_actual_tokens, _S["W"])[1]
                    sp = _split_common(m, sa)
                    if sp is not None:
                        if not _MSUB_PRE:
                            md = _orig(self, common_prefix_len, m, *a, **k)
                        sub = (sa, _shadow_build(self, _orig, 0, sp[0], a, k),
                               _shadow_build(self, _orig, 1, sp[1], a, k), sp[2], sp[3])
                        if not _MSUB_PRE:
                            md._glm53f_sub = sub
                            return md
            except Exception as e:  # noqa: BLE001
                sub = None
                if not _S.get("msub_err"):
                    _S["msub_err"] = True
                    log.error("glm53flash: SP: MLA sub-batch metadata failed (whole-batch attention stays): %s: %s",
                              type(e).__name__, e)
            md = _orig(self, common_prefix_len, common_attn_metadata, *a, **k)
            if sub is not None:
                md._glm53f_sub = sub
            return md

        build._glm53f_sp = True
        B.build = build


def _route(md):
    """A sparse MLA metadata's prefill route name (None: no prefill part or not sparse MLA metadata)."""
    r = getattr(getattr(md, "prefill", None), "route", None)
    return getattr(r, "name", None)


def _mla_keys(md, layer):
    """The forward-context metadata keys of a layer (its MLA attention, indexer cache, tail cache)."""
    ks = getattr(layer, "_glm53f_mkeys", None)
    if ks is None:
        import re

        pat = re.compile(rf"(^|\.)layers\.{layer.layer_idx}\.")
        ks = layer._glm53f_mkeys = [k for k in md if pat.search(k)]
        if not _S.get("mkeys_logged"):
            _S["mkeys_logged"] = True
            _log().info("glm53flash: SP: layer %d's metadata keys: %s", layer.layer_idx, ks)
    return ks if all(k in md for k in ks) else []


def _after_hook(mod):
    """Instance forward of a module inside the attention (the MLA layer's indexer): runs the step's pending callback
    (_S["after"]) right after it."""
    orig = mod.forward

    def forward(*a, **k):
        r = orig(*a, **k)
        cb = _S.get("after")
        if cb is not None:
            _S["after"] = None
            cb()
        return r

    forward._glm53f_sp = True
    mod.forward = forward


def run(model, input_ids, positions, inputs_embeds, sd):
    torch = _torch()
    from vllm.distributed import get_tp_group
    import importlib

    M = importlib.import_module(MOD)
    from .sdma.comm import _sumN

    tp = get_tp_group()
    W, R = tp.world_size, tp.rank_in_group
    st = torch.cuda.current_stream()
    table = _embed_table(model, tp, _log()) if (_EMB and inputs_embeds is None) else None
    N = (inputs_embeds if inputs_embeds is not None else input_ids).shape[0]
    Np, a = _split(N, W)
    pad = Np - N
    bounds = [(0, a), (a, Np)]
    qs = [(hi - lo) // W for lo, hi in bounds]
    if pad:
        stats["pad"] += 1
    if table is not None:
        ids = input_ids if not pad else torch.cat([input_ids, input_ids[-1:].expand(pad)])
        own = torch.cat([ids[lo + R * q:lo + (R + 1) * q] for (lo, hi), q in zip(bounds, qs)])
        e = torch.nn.functional.embedding(own, table)
        h_own = [e[:qs[0]], e[qs[0]:]]
        H = table.shape[1]
    else:
        h = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
        if pad:
            h = torch.cat([h, h[-1:].expand(pad, -1)])
        h_own = [h[lo + R * q:lo + (R + 1) * q] for (lo, hi), q in zip(bounds, qs)]
        H = h.shape[1]
    dt, dev = h_own[0].dtype, h_own[0].device
    assert dt == torch.bfloat16
    layers = list(model.layers[model.start_layer:model.end_layer])
    peers = sd.peers
    held = []                        # (call, source tensor): kept until the peers' acks pass the call

    def release_upto(c):
        sd.ackwait(c, st)
        held[:] = [(u, t) for u, t in held if u > c]

    QB = (lambda q: q * H + q * H // _QG * 4)          # an int8 piece: values, then the scales (GLM53F_SP_Q8)

    def rs_start(p, q):
        if _Q8:
            k = _kernels()
            stage = torch.empty((len(peers), QB(q)), dtype=torch.uint8, device=dev)
            for i, e in enumerate(peers):
                ng = q * H // _QG
                k["q8"][(k["triton"].cdiv(ng, 32),)](p[e * q:(e + 1) * q].reshape(-1), stage[i, :q * H].view(torch.int8),
                                                     stage[i, q * H:].view(torch.float32), ng, G=32, QG=_QG)
            hh = sd.reserve(QB(q), "rs")
            sd.start(hh, {e: stage[i].data_ptr() for i, e in enumerate(peers)}, st)
            held.append((hh.c, (p, stage)))
            return hh
        hh = sd.reserve(q * H * 2, "rs")
        sd.start(hh, {e: p[e * q:(e + 1) * q].data_ptr() for e in peers}, st)
        held.append((hh.c, p))
        return hh

    def ag_start(x, q, g=None):
        if g is None:
            g = sd.reserve(q * H * 2, "ag")
            sd.protect(g, st)
        if x is not None:
            _copy(g.mine.view(dt).view(q, H), x.contiguous())
        sd.start(g, None, st)
        return g

    def tm_ok(layer, s):
        """KDA layer whose projection runs our v5 GEMM on sub-batch s: its input is gathered tile-major."""
        lo, hi = bounds[s]
        r = _inproj_runner(layer)
        return (r is not None and _tm_on() and inproj().route(hi - lo) == "v5" and (hi - lo) % inproj().MP_V5 == 0
                and qs[s] % 16 == 0)

    def seam_sum(hh, p, q, what=""):
        """bf16 of the rank-order fp32 sum of this rank's own rows of the partial p and the landed pieces."""
        sd.wait(hh, st)
        out = torch.empty((q, H), dtype=dt, device=dev)
        n = q * H
        if _Q8:
            k = _kernels()
            reg = hh.region
            k["sumq8"][(k["triton"].cdiv(n, 4096),)](out.view(-1), p[R * q:(R + 1) * q].reshape(-1),
                                                     reg.view(torch.int8), reg[n:].view(torch.float32), n, QB(q),
                                                     QB(q) // 4, R=R, W=W, BLOCK=4096, QG=_QG)
        else:
            _sumN[(_kernels()["triton"].cdiv(n, 4096),)](out.view(-1), p[R * q:(R + 1) * q].reshape(-1),
                                                         hh.region.view(dt), n, R=R, W=W, BLOCK=4096)
        sd.done(hh, st)
        if chk[0]:
            ref = tp.all_reduce(p.clone())[R * q:(R + 1) * q]
            d = (out.float() - ref.float()).abs()
            chk.append(f"{what} sum vs all-reduce: max |d| {d.max().item():.3g}, equal {(out == ref).float().mean().item():.4f}")
        return out

    def attn_pre(layer, s, x, first):
        """The attention-side mHC op on sub-batch s's own rows (x: the summed layer output, or the embedding rows
        for layer 0), its output's gather started (tile-major for a KDA layer's v5 projection: tm[li][s])."""
        from . import _tm

        ln = layer.input_layernorm
        g = None
        if tm_ok(layer, s):
            g = sd.reserve(qs[s] * H * 2, "ag")
            sd.protect(g, st)
            _tm["sp_out"], _tm["sp_done"] = g.mine.view(dt).view(qs[s], H), False
        if first:
            if layer.layer_idx == 0:
                x = M.hc_expand(x, layer.n)
            res = x
            post, comb, y = _hc(layer, "pre")(x, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                                              norm_weight=ln.weight.data, norm_eps=ln.variance_epsilon)
        else:
            res, post, comb, y = _hc(layer, "fpp")(x, *state[s], layer.hc_attn_fn, layer.hc_attn_scale,
                                                   layer.hc_attn_base, norm_weight=ln.weight.data,
                                                   norm_eps=ln.variance_epsilon, fn_split=layer.hc_attn_fn_split)
        state[s] = [res, post, comb]
        done = g is not None and _tm.pop("sp_done", False)
        _tm["sp_out"] = None
        tm.setdefault(layer.layer_idx, [False, False])[s] = done
        if g is not None:
            stats["tm" if done else "rm"] += 1
        return ag_start(None if done else y, qs[s], g)

    def ffn_pre(layer, s, x):
        ln = layer.post_attention_layernorm
        res, post, comb, y = _hc(layer, "fpp")(x, *state[s], layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
                                               norm_weight=ln.weight.data, norm_eps=ln.variance_epsilon,
                                               fn_split=layer.hc_ffn_fn_split)
        state[s] = [res, post, comb]
        if _FP4 and _fp4_ok(layer):
            return fp4_start(layer, y, qs[s])
        return ag_start(y, qs[s])

    fp4h = {}                        # id -> (gather handle, top-k) of the MXFP4 MoE-input gathers (slotted handles)

    def fp4_of(g):
        e = fp4h.get(id(g))
        return e[1] if e is not None and e[0] is g else None

    def fp4_start(layer, y, q):
        """Router + MXFP4 quant on the own rows, packed per rank piece as [xq | xs | ids | w] blocks."""
        from aiter.ops.quant import per_1x32_mx_quant_hip

        run = layer.mlp.experts
        K = 8
        g = sd.reserve(q * _FP4_ROW, "ag")
        sd.protect(g, st)
        mine = g.mine.view(torch.uint8)
        logits, _ = run.gate(y)
        w, ids = run.router.select_experts(hidden_states=y, router_logits=logits,
                                           topk_indices_dtype=run._quant_method.topk_indices_dtype)
        xq, xs = per_1x32_mx_quant_hip(y, scale=None, quant_dtype=_fp4_dtype(), shuffle=False)
        o = 0
        for t, nb in ((xq.view(torch.uint8), q * H // 2), (xs.view(torch.uint8), q * H // 32),
                      (ids[:, :K].to(torch.int32).contiguous().view(torch.uint8), q * K * 4),
                      (w[:, :K].to(torch.float32).contiguous().view(torch.uint8), q * K * 4)):
            _copy(mine[o:o + nb], t.contiguous().view(-1))
            o += nb
        fp4h[id(g)] = (g, K)
        stats["fp4"] += 1
        return ag_start(None, q, g)

    def moe_in(g, n, q):
        """The gathered MoE input of a sub-batch: a bf16 tensor, or (placeholder, contiguous fp4 parts)."""
        K = fp4_of(g)
        if K is None:
            return g.region.view(dt).view(n, H)
        reg = g.region.view(torch.uint8)
        xq = torch.empty((n, H // 2), dtype=torch.uint8, device=dev)
        xs = torch.empty((n, H // 32), dtype=torch.uint8, device=dev)
        ids = torch.empty((n, K), dtype=torch.int32, device=dev)
        w = torch.empty((n, K), dtype=torch.float32, device=dev)
        for r in range(W):
            base = r * q * _FP4_ROW
            o = base
            for t, nb in ((xq, q * H // 2), (xs, q * H // 32), (ids, q * K * 4), (w, q * K * 4)):
                _copy(t[r * q:(r + 1) * q].view(torch.uint8).view(-1), reg[o:o + nb])
                o += nb
        dummy = torch.empty((n, H), dtype=dt, device=dev)
        _S["moe_sub"] = (dummy.data_ptr(), xq.view(_fp4_dtype()), xs.view(_e8m0_dtype()), w, ids)
        return dummy

    def final(layer, s, x):
        y = layer.hc_post(x, *state[s])
        y = model.norm(M.hc_contract(y, layer.n))
        state[s] = None
        return ag_start(y, qs[s])

    state = [None, None]
    chk = [False]
    tm = {}                          # layer index -> [sub-batch gathered tile-major]
    pend = [attn_pre(layers[0], s, h_own[s], True) for s in range(2)]
    carry, last_b, any_half = None, 0, False
    from vllm.forward_context import get_forward_context

    fc = get_forward_context()
    if _MID:
        _install_mid()
    _S["noar"] = True
    try:
        for li, layer in enumerate(layers):
            nxt = layers[li + 1] if li + 1 < len(layers) else None
            chk[:] = [_CHECK[0] > 0]
            if chk[0]:
                _CHECK[0] -= 1
            # KDA: the projection runs per sub-batch from its landing region (our v5 GEMM, tile-major where tm_ok, else
            # row-major; below its range the layer's own GEMM)
            front = _inproj_runner(layer) is not None
            sub = getattr(fc.attn_metadata.get(layer.self_attn.prefix) if isinstance(fc.attn_metadata, dict)
                          else None, "_glm53f_sub", None) if (front and _HALF) else None
            half = sub is not None and sub[0] == a
            if front and _HALF and not half:
                k = "nohalf_" + ("none" if sub is None else "a")
                stats[k] = stats.get(k, 0) + 1
            mhalf = None
            if not front and any_half and _MHALF and isinstance(fc.attn_metadata, dict):
                keys = _mla_keys(fc.attn_metadata, layer)
                msub = [getattr(fc.attn_metadata[k], "_glm53f_sub", None) for k in keys]
                why = ("" if keys and all(x is not None and x[0] == a for x in msub) else "nomhalf")
                if not why and any(_route(x[1 + s]) not in (None, "SPARSE_MQA") for x in msub for s in (0, 1)):
                    why = "nomhalf_route"        # MHA prefill routes per sub-batch: a GPU memory fault (gsm8k)
                if why:
                    stats[why] = stats.get(why, 0) + 1
                else:
                    mhalf = (keys, msub)
            parts, rs_a, ag_y = [None, None], [None, None], [None, None]
            if half:
                any_half = True
                # KDA, the attention per sub-batch (its own metadata): front(0) [seam B(1) -> AG x_1] core(0)
                # tail(0) [RS a_0] front(1) [seam A(0) -> AG y_0] core(1) tail(1) [RS a_1]
                stats["half"] += 1
                hold = [carry]
                carry = None
                key = layer.self_attn.prefix
                md_full = fc.attn_metadata[key]

                def after(s, hold=hold, layer=layer, parts=parts, rs_a=rs_a, ag_y=ag_y):
                    if s == 0 and hold[0] is not None:
                        pend[1], hold[0] = hold[0](), None
                    if s == 1:
                        ag_y[0] = ffn_pre(layer, 0, seam_sum(rs_a[0], parts[0], qs[0], "A0"))
                for s, (lo, hi) in enumerate(bounds):
                    nr = min(hi, N) - lo
                    _S["front"] = ([(0, hi - lo)], nr,
                                   lambda _s, s=s, lo=lo, hi=hi: (sd.wait(pend[s], st),
                                                                   (pend[s].region.view(dt).view(hi - lo, H),
                                                                    tm[layer.layer_idx][s]))[1],
                                   lambda _s, s=s: sd.done(pend[s], st), lambda _s, s=s: after(s))
                    fc.attn_metadata[key] = sub[1 + s]
                    try:
                        o = layer.self_attn(hidden_states=torch.empty((nr, H), dtype=dt, device=dev),
                                            positions=positions[lo:lo + nr])
                    finally:
                        fc.attn_metadata[key] = md_full
                    if _S["front"] is not None:
                        _S["front"] = None
                        raise RuntimeError(f"glm53flash: SP: layer {li}'s attention never called its in_proj")
                    if nr < hi - lo:
                        o = torch.cat([o, o.new_zeros((hi - lo - nr, H))])
                    parts[s] = o.contiguous()
                    if s == 0:
                        rs_a[0] = rs_start(parts[0], qs[0])
                    elif last_b:
                        release_upto(last_b)
                rs_a[1] = rs_start(parts[1], qs[1])
            elif mhalf is not None:
                # MLA, the attention per sub-batch (its own metadata, every MLA / indexer / tail key of the layer):
                # MLA(0) [after its indexer: seam B(1) -> AG x_1] [RS a_0] MLA(1) [after its indexer: seam A(0) ->
                # AG y_0] [RS a_1]
                stats["mhalf"] += 1
                hold = [carry]
                carry = None
                keys, msub = mhalf
                md_full = {k: fc.attn_metadata[k] for k in keys}
                # the KV-cache writes take their slots from the forward context, not the metadata
                sm = fc.slot_mapping if isinstance(fc.slot_mapping, dict) else {}
                sm_full = {k: sm[k] for k in keys if k in sm}
                xc = torch.empty((Np, H), dtype=dt, device=dev) if chk[0] else None

                def after(s, hold=hold, layer=layer, parts=parts, rs_a=rs_a, ag_y=ag_y):
                    if s == 0 and hold[0] is not None:
                        pend[1], hold[0] = hold[0](), None
                    if s == 1:
                        ag_y[0] = ffn_pre(layer, 0, seam_sum(rs_a[0], parts[0], qs[0], "A0"))
                for s, (lo, hi) in enumerate(bounds):
                    nr = min(hi, N) - lo
                    sd.wait(pend[s], st)
                    x = pend[s].region.view(dt).view(hi - lo, H)
                    if xc is not None:
                        _copy(xc[lo:hi], x)
                    _S["after"] = (lambda s=s: after(s))
                    for k, m_s in zip(keys, msub):
                        fc.attn_metadata[k] = m_s[1 + s]
                    for k, v in sm_full.items():
                        sm[k] = v[lo:lo + nr]
                    try:
                        o = layer.self_attn(hidden_states=x[:nr], positions=positions[lo:lo + nr])
                    finally:
                        fc.attn_metadata.update(md_full)
                        sm.update(sm_full)
                    if _S["after"] is not None:
                        cb, _S["after"] = _S["after"], None
                        stats["mhalf_late"] = stats.get("mhalf_late", 0) + 1
                        cb()
                    sd.done(pend[s], st)
                    if nr < hi - lo:
                        o = torch.cat([o, o.new_zeros((hi - lo - nr, H))])
                    parts[s] = o.contiguous()
                    if s == 0:
                        rs_a[0] = rs_start(parts[0], qs[0])
                    elif last_b:
                        release_upto(last_b)
                rs_a[1] = rs_start(parts[1], qs[1])
                if xc is not None:
                    of = layer.self_attn(hidden_states=xc[:N], positions=positions)
                    oc = torch.cat(parts)[:N]
                    d = oc.float() - of.float()
                    chk.append(f"MLA by sub-batch vs all rows: rel {(d.norm() / of.float().norm()).item():.3g}, "
                               f"equal {(oc == of).float().mean().item():.4f}")
            elif front:
                stats["front"] += 1
                # KDA: the projection per sub-batch straight from its landing region (tile-major where the norm
                # wrote it so), sub-batch 0's while sub-batch 1's chain (seam B(1), its gather) is in flight
                hold = [carry]

                def region(s, hold=hold):
                    if s == 1 and hold[0] is not None:
                        pend[1], hold[0] = hold[0](), None
                    sd.wait(pend[s], st)
                    lo, hi = bounds[s]
                    return pend[s].region.view(dt).view(hi - lo, H), tm[layer.layer_idx][s]
                _S["front"] = (bounds, N, region, lambda s: sd.done(pend[s], st))
                carry = None
                xin = torch.empty((N, H), dtype=dt, device=dev)       # read for its shape only
            else:
                # the attention input of both sub-batches, gathered, in one whole-step buffer
                xf = torch.empty((Np, H), dtype=dt, device=dev)
                for s, (lo, hi) in enumerate(bounds):
                    if s == 1 and carry is not None:
                        pend[1], carry = carry(), None
                    sd.wait(pend[s], st)
                    _copy(xf[lo:hi], pend[s].region.view(dt).view(hi - lo, H))
                    sd.done(pend[s], st)
                xin = xf[:N]
                if last_b:
                    release_upto(last_b)     # the peers are past the previous layer's seam B: its sources are free
            if not half and mhalf is None:
                # attention; o_proj split by rows (_oproj), sub-batch 0's reduce-scatter started inside, before
                # o_proj(1)
                def on_part(s, p, parts=parts, rs_a=rs_a):
                    parts[s] = p
                    if s == 0:
                        rs_a[0] = rs_start(p, qs[0])
                _S["split"] = (bounds, N, on_part)
                layer.self_attn(hidden_states=xin, positions=positions)
                if _S["split"] is not None or parts[1] is None or _S["front"] is not None:
                    _S["split"] = _S["front"] = None
                    raise RuntimeError(f"glm53flash: SP: layer {li}'s attention never called its split o_proj / "
                                       "in_proj")
                del xin
                if front and last_b:
                    release_upto(last_b)
                # seam A(0), then sub-batch 1's reduce-scatter (after the gather MoE(0) waits for)
                ag_y[0] = ffn_pre(layer, 0, seam_sum(rs_a[0], parts[0], qs[0], "A0"))
                rs_a[1] = rs_start(parts[1], qs[1])
            rs_m, ms = [None, None], [None, None]
            pend = [None, None]

            def seam_b(s, nxt=nxt, layer=layer, rs_m=rs_m, ms=ms):
                x = seam_sum(rs_m[s], ms[s], qs[s], f"B{s}")
                return final(layer, s, x) if nxt is None else attn_pre(nxt, s, x, False)

            def seam_a1(layer=layer, ag_y=ag_y, rs_a=rs_a, parts=parts):
                ag_y[1] = ffn_pre(layer, 1, seam_sum(rs_a[1], parts[1], qs[1], "A1"))
            for s, (lo, hi) in enumerate(bounds):
                g = ag_y[s]
                sd.wait(g, st)
                # the other sub-batch's seam inside this MoE, before its stage 2 (else right after the MLP)
                cb = seam_a1 if s == 0 else (lambda f=seam_b: pend.__setitem__(0, f(0)))
                if _MID:
                    _pre2[0] = cb
                m = layer.mlp(moe_in(g, hi - lo, qs[s]))
                if _S.get("moe_sub") is not None:
                    _S["moe_sub"] = None
                    raise RuntimeError(f"glm53flash: SP: layer {li}'s MoE never consumed its MXFP4 input")
                if _pre2[0] is not None or not _MID:
                    _pre2[0] = None
                    cb()
                m = (m[0] if isinstance(m, tuple) else m).contiguous()
                sd.done(g, st)
                ms[s] = m
                rs_m[s] = rs_start(m, qs[s])
            if chk[0] and fp4_of(ag_y[0]) is None:
                yf = torch.cat([ag_y[s].region.view(dt).view(hi - lo, H) for s, (lo, hi) in enumerate(bounds)])
                mr = layer.mlp(yf)
                mr = mr[0] if isinstance(mr, tuple) else mr
                mc = torch.cat(ms)
                d = (mc.float() - mr.float())
                chk.append(f"mlp by sub-batch vs all rows: rel {(d.norm() / mr.float().norm()).item():.3g}, equal "
                           f"{(mc == mr).float().mean().item():.4f}")
            release_upto(rs_a[1].c)      # the peers are past this layer's seam A: the o_proj partials are free
            carry = (lambda f=seam_b: f(1))
            last_b = rs_m[1].c
            if chk[0] and len(chk) > 1:
                _log().info("glm53flash SP check rank %d layer %d (%d rows): %s", R, li, N, "; ".join(chk[1:]))
    finally:
        _S["noar"] = False
        _S["split"] = _S["front"] = _S["after"] = None
        _pre2[0] = None
    pend[1], carry = carry(), None
    out = torch.empty((Np, H), dtype=dt, device=dev)
    for s, (lo, hi) in enumerate(bounds):
        sd.wait(pend[s], st)
        _copy(out[lo:hi], pend[s].region.view(dt).view(hi - lo, H))
        sd.done(pend[s], st)
    release_upto(last_b)
    stats["sp"] += 1
    stats["sp_rows"] += N
    return out[:N] if pad else out


def inproj():
    from . import inproj as m

    return m


def _tm_on():
    """GLM53F_XTM's norm hook is installed (it writes the tile-major gather pieces)."""
    from . import _tm

    return _tm.get("orig") is not None


def _inproj_runner(layer):
    lin = getattr(layer.self_attn, "in_proj_qkvbfg_a", None)
    if lin is None or not getattr(lin, "_glm53f_sp", False):
        return None
    from . import _runner

    r = _runner(lin)                 # False: vLLM's GEMM serves it
    return r if r and "v5" in r.paths else None


def _inproj(lin):
    """Wraps a KDA layer's input projection (instance forward): inside an SP step's attention call with a front
    set, the rows of each sub-batch from its landing region (tile-major or row-major) into one output."""
    orig = lin.forward

    def forward(input_, *a, **k):
        fr = _S["front"]
        if fr is None:
            return orig(input_, *a, **k)
        _S["front"] = None
        torch = _torch()
        from . import _runner

        bounds, n, region, done = fr[:4]
        after = fr[4] if len(fr) > 4 else None
        r = _runner(lin)
        y = torch.empty((bounds[-1][1], r.N), dtype=torch.bfloat16, device=input_.device)
        for s, (lo, hi) in enumerate(bounds):
            x, tmaj = region(s)
            if tmaj or inproj().route(hi - lo) == "v5":
                r(x, "v5", xt=x if tmaj else None, out=y[lo:hi])
            else:                                   # below our GEMM's range: the layer's own GEMM
                o = orig(x, *a, **k)
                y[lo:hi].copy_(o[0] if isinstance(o, tuple) else o)
            done(s)
            if after is not None:
                after(s)
        y = y[:n]
        return (y, None) if getattr(lin, "return_bias", True) else y

    lin.forward = forward
    lin._glm53f_sp = True


def _oproj(lin):
    """Wraps one attention o_proj (instance forward): inside an SP step's attention call, the rows of each sub-batch
    separately (pad rows of the last sub-batch zero), each handed to the step's callback as it's done."""
    orig = lin.forward

    def forward(input_, *a, **k):
        sp = _S["split"]
        if sp is None:
            return orig(input_, *a, **k)
        _S["split"] = None
        torch = _torch()
        bounds, n, cb = sp
        out0 = None
        for s, (lo, hi) in enumerate(bounds):
            y = orig(input_[lo:min(hi, n)], *a, **k)
            y = y[0] if isinstance(y, tuple) else y
            if hi > n:
                y = torch.cat([y, y.new_zeros((hi - n, y.shape[1]))])
            y = y.contiguous()
            cb(s, y)
            out0 = y if out0 is None else out0
        return (out0, None) if getattr(lin, "return_bias", True) else out0

    forward._glm53f_sp = True
    lin.forward = forward


def _noar(mod, log):
    m = __import__(mod, fromlist=["tensor_model_parallel_all_reduce"])
    orig = m.tensor_model_parallel_all_reduce
    if getattr(orig, "_glm53f_sp", False):
        return

    def ar(x, *a, **k):
        return x if _S["noar"] else orig(x, *a, **k)

    ar._glm53f_sp = True
    m.tensor_model_parallel_all_reduce = ar


NOAR = ("vllm.model_executor.layers.linear", "vllm.model_executor.layers.fused_moe.runner.moe_runner")


def check_internals(log) -> bool:
    try:
        import importlib
        import inspect

        M = importlib.import_module(MOD)
        D = M.Glm5NextDecoderLayer
        def source(f):            # other hooks may have rewritten it (exec'd source kept on the function)
            return getattr(f, "_glm53f_src", None) or inspect.getsource(f)
        src = source(D.forward)
        need = ("self.hc_pre(", "self.hc_fused_post_pre(", "x = self.self_attn(", "x = self.mlp(", "self.hc_post(",
                "hc_contract(x, self.n)", "hc_expand(x, self.n)")
        miss = [s for s in need if s not in src]
        if miss:
            log.error("glm53flash: SP: GLM's decoder layer changed (%s)", miss)
            return False
        for mod in NOAR:
            if not hasattr(importlib.import_module(mod), "tensor_model_parallel_all_reduce"):
                log.error("glm53flash: SP: %s has no tensor_model_parallel_all_reduce", mod)
                return False
        for cls, name in ((importlib.import_module("vllm.models.glm5next.common.kda").Glm5NextLinearAttention,
                           "forward"),):
            if "return self.o_proj(" not in source(getattr(cls, name)):
                log.error("glm53flash: SP: KDA forward no longer ends in o_proj")
                return False
        from .sdma import comm  # noqa: F401
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: SP internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    M = importlib.import_module(MOD)
    Mdl = M.Glm5NextModel
    if getattr(Mdl.forward, "_glm53f_sp", False):
        return
    for mod in NOAR:
        _noar(mod, log)
    if _HALF and _FRONT:
        _install_sub_md(log)
        if _MHALF:
            _install_sub_md_mla(log)
    if _FP4:
        _install_fp4(log)
    orig = Mdl.forward

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kw):
        n = (inputs_embeds if inputs_embeds is not None else input_ids).shape[0]
        if _eligible(self, n, intermediate_tensors, kw):
            from vllm.distributed import get_tp_group

            dev = (inputs_embeds if inputs_embeds is not None else input_ids).device
            sd = _comm(get_tp_group(), dev, _log())
            if sd is not None:
                if not getattr(self, "_glm53f_sp_oproj", False):
                    for layer in self.layers[self.start_layer:self.end_layer]:
                        _oproj(layer.self_attn.o_proj)
                        if _MID and not getattr(layer, "_mlp_is_moe", True):
                            _dense_mid(layer.mlp)
                        if (_FP4 and getattr(layer, "_mlp_is_moe", False) and layer.mlp.experts.shared_experts is None
                                and layer.mlp.experts.gate is not None):
                            _fp4_patch(layer.mlp.experts)
                        ix = getattr(layer.self_attn, "indexer", None)
                        if ix is not None and _HALF and _FRONT and _MHALF:
                            _after_hook(ix)
                        lin = getattr(layer.self_attn, "in_proj_qkvbfg_a", None)
                        if lin is not None and _FRONT:
                            from . import _runner

                            if _runner(lin):
                                _inproj(lin)
                    self._glm53f_sp_oproj = True
                out = run(self, input_ids, positions, inputs_embeds, sd)
                _tick()
                return out
        if not _torch().cuda.is_current_stream_capturing():
            stats["stock"] += 1
        return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kw)

    forward._glm53f_sp = True
    Mdl.forward = forward
    log.info("glm53flash: SP forward installed (steps >= %d rows at TP > 1: one stream, SDMA seams)", _MIN)


def _tick():
    if not _STATS:
        return
    from vllm.distributed import get_tensor_model_parallel_rank

    t = time.time()
    if get_tensor_model_parallel_rank() == 0 and t - _S["t"] >= _STATS:
        _S["t"] = t
        _log().info("glm53flash SP stats: %s", stats)


def _exit_stats():
    if stats["sp"]:
        _log().info("glm53flash SP stats at exit: %s", stats)


import atexit  # noqa: E402

atexit.register(_exit_stats)
