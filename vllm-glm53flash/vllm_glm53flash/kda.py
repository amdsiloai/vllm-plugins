"""GLM53F_KDA=1: GLM-5.3-Flash's KDA chunked prefill by the ROCm kernels vLLM ships for Kimi-K3's KDA. GLM's layer runs
its vendored Triton chunk path (`chunk_kda_with_fused_gate`, ~10 kernels); Kimi-K3's
`chunk_kda_prefill(backend="fused")` runs two HIP kernels (`fused_kda_prologue` + `fused_kda_chunk`) for the same KDA
(head dim 128, chunk 64, bounded gate, q / k L2 norm in kernel), with the same error against an fp64 recurrence for
the output and the final state, the same state layout. GLM53F_KDA_BACKEND picks "fused" (default) or "gluon" (aiter's
kernel).

The hook replaces the name `chunk_kda_with_fused_gate` in GLM's KDA module. GLM passes beta already sigmoided, Kimi
sigmoids in its kernel from a raw beta in the activations' dtype: the wrapper passes logit(beta) rounded to bf16,
which gives back GLM's raw bf16 beta (fp32 logit(sigmoid(x)) errs far below a bf16 step; saturated values map to
+-inf and back). The gather / scatter of the states around the call stay GLM's; a bf16 state cache
(`--mamba-ssm-cache-dtype bfloat16`) is gathered in bf16 and passed up as fp32, the kernel's input. Calls with a prefix-cache checkpoint or
anything else the fused path doesn't take go to GLM's function.

GLM53F_KCHUNK=1 (with GLM53F_KDA_FUSE): the chunk walk after the fused prologue by kernels/kchunk.py (vLLM's kernel
source built in the plugin, next-chunk loads earlier, group count from the longest sequence) instead of vLLM's
`fused_kda_chunk`.

GLM53F_KDA_CHECK=n checks the first n eager calls (not under graph capture): against GLM's function, and on the
GLM53F_KDA_FUSE path (conv inside the prologue) against the stock path recomputed on copies of the inputs, initial
states and touched conv-cache rows (vLLM's conv, then Kimi's prologue + chunk and GLM's chunk; and Kimi's prologue with
the conv inside, the op our prologue was built from): output, final states and conv-cache rows (`_check_fused`; the live
caches are never written by the check). Expected levels: vs Kimi's conv-in-prologue rel ~1e-4 out with p10 (0 with p2 /
exact silu), conv cache equal; vs vLLM's conv + Kimi or GLM ~5e-3 (vLLM's conv rounds each product to bf16, ours is fp32
FMA), conv cache equal.
"""

import os

MOD = "vllm.models.glm5next.common.kda"
BACKEND = os.environ.get("GLM53F_KDA_BACKEND", "fused")
stats = {"ours": 0, "glm": 0, "fused": 0}


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        m = importlib.import_module(MOD)
        got = tuple(inspect.signature(m.chunk_kda_with_fused_gate).parameters)
        want = ("q", "k", "v", "raw_g", "beta", "A_log", "g_bias", "scale", "initial_state", "output_final_state",
                "use_qk_l2norm_in_kernel", "cu_seqlens", "safe_gate", "lower_bound", "checkpoint_state",
                "checkpoint_offsets", "kwargs")
        src = inspect.getsource(m)
        ok = (got == want and "beta=_cast_sigmoid(beta_ns.squeeze(0)).unsqueeze(0)" in src
              and "chunk_kda_with_fused_gate(" in src)
        if not ok:
            log.error("glm53flash: GLM's chunk_kda_with_fused_gate takes %s (expected %s) or its call changed", got,
                      want)
        from vllm.models.kimi_k3.amd.ops.kda_chunk import is_fused_kda_chunk_supported
        from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill  # noqa: F401

        if BACKEND == "fused" and not is_fused_kda_chunk_supported():
            log.error("glm53flash: the fused KDA chunk kernel isn't available here")
            ok = False
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: KDA hook internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    import torch
    from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill

    m = importlib.import_module(MOD)
    orig = m.chunk_kda_with_fused_gate
    if getattr(orig, "_glm53f", False):
        return
    check = [int(os.environ.get("GLM53F_KDA_CHECK", "0"))]
    _fuse = _out = None
    if os.environ.get("GLM53F_KDA_FUSE", "0") == "1":
        from . import kda_fuse as _fuse
    if os.environ.get("GLM53F_KDA_OUT", "0") == "1":
        from . import kda_out as _out
    _kc = None
    if _fuse is not None and os.environ.get("GLM53F_KCHUNK", "0") == "1":   # the chunk walk built in the plugin
        from .kernels import kchunk as _kc

    def chunk_kda_with_fused_gate(q, k, v, raw_g, beta, A_log, g_bias, scale=None, initial_state=None,
                                  output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None,
                                  safe_gate=False, lower_bound=-5.0, checkpoint_state=None, checkpoint_offsets=None,
                                  **kwargs):
        dst = _out.take() if _out is not None else None     # GLM53F_KDA_OUT: the layer output slice to write
        if not (safe_gate and use_qk_l2norm_in_kernel and cu_seqlens is not None and g_bias is not None
                and lower_bound is not None and checkpoint_state is None and checkpoint_offsets is None
                and not kwargs and q.dtype == torch.bfloat16 and q.shape[-1] == 128 and v.shape[-1] == 128
                and beta.dtype == torch.float32):
            if _fuse is not None and _fuse.ARMED:   # the conv was skipped for this call: never run GLM's path on raw q|k|v
                raise RuntimeError("glm53flash: KDA conv fusion armed but the fused path's preconditions failed")
            _count("glm", log)
            o, final = orig(q, k, v, raw_g, beta, A_log, g_bias, scale, initial_state, output_final_state,
                            use_qk_l2norm_in_kernel, cu_seqlens, safe_gate, lower_bound, checkpoint_state,
                            checkpoint_offsets, **kwargs)
            if dst is not None:
                dst.copy_(o)
                o = dst
            return o, final
        out = dst if dst is not None else torch.empty_like(v, memory_format=torch.contiguous_format)
        armed = _fuse.take() if _fuse is not None else None
        if armed is not None:                         # GLM53F_KDA_FUSE: raw q|k|v bands, conv in the prologue
            from vllm.models.kimi_k3.amd.ops.kda_chunk import fused_kda_chunk
            from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

            from .kernels.kprol import prologue_fused
            w32, conv_state, sidx, shi, conv_w = armed
            checking = check[0] > 0 and not torch.cuda.is_current_stream_capturing()
            if checking and torch.unique(sidx).numel() != sidx.numel():
                # sequences sharing conv-cache slots (vLLM's dummy / profiling batches): their in-place rolls race
                # in any implementation, so the compact reference can't match; such calls aren't counted
                stats["check_skipped_shared_slots"] = stats.get("check_skipped_shared_slots", 0) + 1
                checking = False
            snap = _snapshot(q, k, v, raw_g, initial_state, conv_state, sidx) if checking else None
            sc = q.shape[-1] ** -0.5 if scale is None else scale
            ci = prepare_chunk_indices(cu_seqlens, 64).to(torch.int32)
            ws = prologue_fused(q, k, v, raw_g, torch.logit(beta).to(q.dtype), A_log.reshape(-1).float(),
                                g_bias.reshape(-1).float(), sc, lower_bound, cu_seqlens.to(torch.int32), ci, w32,
                                conv_state, sidx.to(torch.int32).contiguous(), shi.contiguous())  # strided: conv.py
            if _kc is not None:                       # GLM53F_KCHUNK (kernels/kchunk.py)
                o, final = _kc.chunk(ws["qg"], ws["w"], ws["u"], ws["kg_t"], ws["aqk"], ws["decay"], out, sc,
                                     cu_seqlens.to(torch.int32), cu_seqlens,
                                     None if initial_state is None else initial_state.float(), output_final_state)
            else:
                o, final = fused_kda_chunk(ws["qg"], ws["w"], ws["u"], ws["kg_t"], ws["aqk"], ws["decay"], out, sc,
                                           cu_seqlens.to(torch.int32),
                                           None if initial_state is None else initial_state.float(),
                                           output_final_state)
            _count("fused", log)
            if checking:
                check[0] -= 1
                _check_fused(log, orig, snap, o, final, conv_state, conv_w, sidx, shi, beta, A_log, g_bias, scale,
                             output_final_state, use_qk_l2norm_in_kernel, cu_seqlens, safe_gate, lower_bound)
            if dst is not None and o.data_ptr() != dst.data_ptr():
                dst.copy_(o)
                o = dst
            return o, final
        checking = check[0] > 0 and not torch.cuda.is_current_stream_capturing()
        if checking:
            h_in = None if initial_state is None else initial_state.clone()
            q_in, k_in, v_in, g_in = q.clone(), k.clone(), v.clone(), raw_g.clone()
        o, final = chunk_kda_prefill(q=q, k=k, v=v, raw_g=raw_g, raw_beta=torch.logit(beta).to(q.dtype), A_log=A_log,
                                     g_bias=g_bias, scale=scale,
                                     initial_state=None if initial_state is None else initial_state.float(),
                                     output_final_state=output_final_state, lower_bound=lower_bound,
                                     use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens, backend=BACKEND,
                                     out=out)
        _count("ours", log)
        if checking:
            check[0] -= 1
            o_r, f_r = orig(q_in, k_in, v_in, g_in, beta, A_log, g_bias, scale, h_in, output_final_state,
                            use_qk_l2norm_in_kernel, cu_seqlens, safe_gate, lower_bound)

            def rel(a, b):
                return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()

            log.info("glm53flash KDA check T %d seqs %d: out rel vs GLM's %.3e, state rel %s, nan %d", q.shape[1],
                     cu_seqlens.numel() - 1, rel(o, o_r),
                     "-" if final is None or f_r is None else f"{rel(final, f_r):.3e}", int(torch.isnan(o).sum()))
        if dst is not None and o.data_ptr() != dst.data_ptr():
            dst.copy_(o)
            o = dst
        return o, final

    chunk_kda_with_fused_gate._glm53f = True
    m.chunk_kda_with_fused_gate = chunk_kda_with_fused_gate
    log.info("glm53flash: KDA chunked prefill by Kimi-K3's ROCm path (backend %s)", BACKEND)


def _count(k, log):
    stats[k] += 1
    n = stats["ours"] + stats["glm"] + stats["fused"]
    if n & (n - 1) == 0 and n >= 16:
        log.info("glm53flash KDA prefill: calls ours %d (conv fused %d), GLM's %d", stats["ours"], stats["fused"],
                 stats["glm"])


def _snapshot(q, k, v, raw_g, initial_state, conv_state, sidx):
    """GLM53F_KDA_CHECK on the GLM53F_KDA_FUSE path, before the fused call: copies of the raw q|k|v bands, the gate,
    the initial states and the conv-cache rows the call touches (the fused prologue rolls those in place).

    The compact cache copy keeps row 0 as a dummy: vLLM's conv kernels skip a sequence whose cache index is the null
    block (0), leaving its output rows unwritten and its state untouched, so sequence i lives in row i + 1. (Row i =
    sequence i made the reference skip sequence 0: one wrong sequence in every check, rel ~1/sqrt(seqs).) Same
    channel-dense layout as the live cache (Kimi's conv-in-prologue reference needs it)."""
    import torch

    T = q.shape[1]
    rows = conv_state.transpose(1, 2)[sidx.long()]       # [seqs, 3, 3 LP]
    return dict(qkv=torch.cat([t.reshape(T, -1) for t in (q, k, v)], dim=1), g=raw_g.clone(), shape=tuple(q.shape),
                h0=None if initial_state is None else initial_state.clone(),
                conv=torch.cat([torch.zeros_like(rows[:1]), rows]).transpose(1, 2))   # [1 + seqs, 3 LP, 3]


def _check_fused(log, orig, snap, o, final, conv_state, conv_w, sidx, shi, beta, A_log, g_bias, scale,
                 output_final_state, use_qk_l2norm_in_kernel, cu_seqlens, safe_gate, lower_bound):
    """The stock path on the snapshot: vLLM's causal_conv1d_fn (as GLM calls it, on the compact copy of the cache
    rows), then Kimi's prologue + chunk (backend fused) and GLM's Triton chunk (the model's own path); and Kimi's
    prologue with the conv inside (vLLM's fused_kda_prologue with conv_weight, same fp32-FMA conv as ours: the tight
    reference; its fp32 weight converted here from the bf16 one, so a stale kda_fuse._W32 shows) + chunk. Compared
    with the fused path's output, final states and live conv-cache rows. Only copies are written. Shapes from the
    tensors (H = 64 / TP)."""
    import torch
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.models.kimi_k3.amd.ops.kda_chunk import fused_kda_chunk, fused_kda_prologue
    from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    from .kernels.kprol import VARIANT

    _, T, H, D = snap["shape"]
    cu32 = cu_seqlens.to(torch.int32)
    n = cu32.numel() - 1
    cs = snap["conv"]
    cs_p = cs.clone()                                      # same strides: Kimi's conv-in-prologue rolls this one
    cidx = torch.arange(1, n + 1, dtype=torch.int32, device=cs.device)   # row 0: the null block, see _snapshot
    x = causal_conv1d_fn(snap["qkv"].transpose(0, 1), conv_w, None, conv_states=cs, query_start_loc=cu32,
                         cache_indices=cidx, has_initial_state=shi, activation="silu").transpose(0, 1)
    qc, kc, vc = (t.reshape(1, T, H, -1) for t in x.split(H * D, dim=-1))
    h0 = snap["h0"]
    o_k, f_k = chunk_kda_prefill(q=qc, k=kc, v=vc, raw_g=snap["g"].clone(), raw_beta=torch.logit(beta).to(qc.dtype),
                                 A_log=A_log, g_bias=g_bias, scale=scale,
                                 initial_state=None if h0 is None else h0.float().clone(),
                                 output_final_state=output_final_state, lower_bound=lower_bound,
                                 use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens, backend="fused")
    sc = D ** -0.5 if scale is None else scale
    w32 = conv_w.float().view(3, H * D, 4).permute(0, 2, 1).contiguous()   # from the bf16 weight, not kda_fuse's cache
    qr, kr, vr = (snap["qkv"][:, i * H * D:(i + 1) * H * D].view(1, T, H, D) for i in range(3))
    ws = fused_kda_prologue(qr, kr, vr, snap["g"], torch.logit(beta).to(qr.dtype), A_log.reshape(-1).float(),
                            g_bias.reshape(-1).float(), sc, lower_bound,
                            cu32, conv_weight=w32, conv_state=cs_p, conv_state_indices=cidx,
                            conv_has_initial_state=shi, chunk_indices=prepare_chunk_indices(cu32, 64))
    o_p, f_p = fused_kda_chunk(ws["qg"], ws["w"], ws["u"], ws["kg_t"], ws["aqk"], ws["decay"], torch.empty_like(o),
                               sc, cu32, None if h0 is None else h0.float().clone(), output_final_state)
    o_g, f_g = orig(qc, kc, vc, snap["g"], beta, A_log, g_bias, scale, None if h0 is None else h0.clone(),
                    output_final_state, use_qk_l2norm_in_kernel, cu_seqlens, safe_gate, lower_bound)
    live = conv_state[sidx.long()]

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()

    def srel(f, r):
        return "-" if f is None or r is None else f"{rel(f, r):.3e}"

    log.info("glm53flash KDA check (conv fused, KPROL %s) T %d H %d seqs %d: out rel vs Kimi conv-in-prologue %.3e, "
             "vs vLLM conv + Kimi chunk %.3e, vs GLM's %.3e; state rel %s, %s, %s; conv cache rel %.3e (equal %.4f), "
             "vs Kimi conv-in-prologue equal %.4f; nan %d", VARIANT, T, H, n, rel(o, o_p), rel(o, o_k), rel(o, o_g),
             srel(final, f_p), srel(final, f_k), srel(final, f_g), rel(live, cs[1:]),
             (live == cs[1:]).float().mean().item(), (live == cs_p[1:]).float().mean().item(),
             int(torch.isnan(o).sum()))
