"""GLM53F_CONV=1: the KDA layer's causal short conv (q|k|v, width 4, SiLU) at prefill by our Triton kernel instead of
vLLM's `causal_conv1d_fn`. vLLM's kernel gives each program 8 tokens x 256 channels of one sequence; ours takes 64
tokens x 128-256 channels of the flattened token axis (sequences mixed in a tile: each token finds its sequence in
query_start_loc), so the 3-token halo is a smaller share of the reads and far fewer programs launch. The conv state
update (the last 3 inputs of each sequence, shifted in after the old state when a sequence is shorter) runs as a second,
tiny kernel after the conv, so no program reads a state another one already overwrote.

Same contract as `causal_conv1d_fn` for what GLM's layer passes: x [dim, tokens] channel-last (a transposed view),
weight [dim, 4], optional bias, conv_states [..., dim, >= 3] (any strides), query_start_loc, cache_indices (any stride),
has_initial_state; sequences whose cache index is the null block (0) or negative are skipped (output rows left
unwritten, state untouched), as vLLM's kernel skips the null block. Returns a new [dim, tokens] channel-last tensor.
"""

import os

import torch
import triton
import triton.language as tl

MOD = "vllm.models.glm5next.common.kda"
stats = {"ours": 0, "vllm": 0}
BT = int(os.environ.get("GLM53F_CONV_BT", "16"))
BC = int(os.environ.get("GLM53F_CONV_BC", "256"))
NW = int(os.environ.get("GLM53F_CONV_NW", "4"))
NB = int(os.environ.get("GLM53F_CONV_NB", "8"))
NULL_BLOCK_ID = 0


@triton.jit
def _conv_fwd(x, sx_t, w, sw_c, sw_k, bias, st, ss_s, ss_c, ss_k, cidx, hinit, qsl, out, so_t, C, NSEQ,
              HAS_BIAS: tl.constexpr, HAS_INIT: tl.constexpr, NSEQ_P2: tl.constexpr, BT: tl.constexpr,
              BC: tl.constexpr, NB: tl.constexpr, EDGE: tl.constexpr):
    """One program: BT tokens x NB blocks of BC channels. EDGE=False takes the tiles inside one sequence from its
    4th token on (no state, no token masks), EDGE=True the others (sequence starts, the state, null blocks, the
    tail): two launches keep the interior's registers low."""
    t0 = tl.program_id(0) * BT
    t = t0 + tl.arange(0, BT)
    T = tl.load(qsl + NSEQ)
    s_i = tl.arange(0, NSEQ_P2)
    starts = tl.load(qsl + s_i, mask=s_i < NSEQ, other=2147483647)
    s_a = tl.sum((starts <= t0).to(tl.int32)) - 1
    s_b = tl.sum((starts <= t0 + BT - 1).to(tl.int32)) - 1
    interior = (s_a == s_b) & (t0 - 3 >= tl.load(qsl + s_a)) & (t0 + BT <= T) & (tl.load(cidx + s_a) > 0)
    if not EDGE and interior:
        for b in range(NB):
            c = (tl.program_id(1) * NB + b) * BC + tl.arange(0, BC)
            cm = c < C
            if HAS_BIAS:
                acc = tl.zeros((BT, BC), tl.float32) + tl.load(bias + c, mask=cm, other=0.0).to(tl.float32)[None, :]
            else:
                acc = tl.zeros((BT, BC), tl.float32)
            for j in tl.static_range(4):               # weight tap j multiplies input t - (3 - j)
                xv = tl.load(x + (t - (3 - j))[:, None] * sx_t + c[None, :], mask=cm[None, :], other=0.0)
                wv = tl.load(w + c * sw_c + j * sw_k, mask=cm, other=0.0).to(tl.float32)
                acc = tl.math.fma(xv.to(tl.float32), wv[None, :], acc)
            acc = tl.math.fdiv(acc, 1.0 + tl.math.exp2(acc * -1.4426950408889634))
            tl.store(out + t[:, None] * so_t + c[None, :], acc.to(out.dtype.element_ty), mask=cm[None, :])
    elif EDGE and not interior:
        seq = tl.maximum(tl.sum((starts[None, :] <= t[:, None]).to(tl.int32), axis=1) - 1, 0)     # [BT]
        start = tl.load(qsl + seq)
        ci = tl.load(cidx + seq).to(tl.int64)
        ok = (t < T) & (ci > 0)
        if HAS_INIT:
            hi = tl.load(hinit + seq).to(tl.int1) & ok
        else:
            hi = ok & False
        for b in range(NB):
            c = (tl.program_id(1) * NB + b) * BC + tl.arange(0, BC)
            cm = c < C
            if HAS_BIAS:
                acc = tl.zeros((BT, BC), tl.float32) + tl.load(bias + c, mask=cm, other=0.0).to(tl.float32)[None, :]
            else:
                acc = tl.zeros((BT, BC), tl.float32)
            for j in tl.static_range(4):
                p = t - (3 - j)
                ins = p >= start
                xv = tl.load(x + p[:, None] * sx_t + c[None, :], mask=(ok & ins)[:, None] & cm[None, :], other=0.0)
                k = 3 - (start - p)                    # state slot of an input before the sequence (2 = latest)
                sv = tl.load(st + ci[:, None] * ss_s + c[None, :] * ss_c + k[:, None] * ss_k,
                             mask=(hi & (p < start))[:, None] & cm[None, :], other=0.0)
                wv = tl.load(w + c * sw_c + j * sw_k, mask=cm, other=0.0).to(tl.float32)
                acc = tl.math.fma(tl.where(ins[:, None], xv, sv).to(tl.float32), wv[None, :], acc)
            acc = tl.math.fdiv(acc, 1.0 + tl.math.exp2(acc * -1.4426950408889634))
            tl.store(out + t[:, None] * so_t + c[None, :], acc.to(out.dtype.element_ty),
                     mask=ok[:, None] & cm[None, :])


@triton.jit
def _conv_state(x, sx_t, st, ss_s, ss_c, ss_k, cidx, hinit, qsl, C, HAS_INIT: tl.constexpr, BC: tl.constexpr):
    s = tl.program_id(0)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cm = c < C
    ci = tl.load(cidx + s).to(tl.int64)
    if ci > 0:
        start = tl.load(qsl + s)
        n = tl.load(qsl + s + 1) - start
        if HAS_INIT:
            h = tl.load(hinit + s).to(tl.int1)
        else:
            h = False
        base = st + ci * ss_s + c * ss_c
        # new slot k (0..2) holds input n - 3 + k of the sequence, or old slot k + n when that index is negative
        v0 = tl.load(x + (start + n - 3).to(tl.int64) * sx_t + c, mask=cm & (n >= 3), other=0.0)
        v1 = tl.load(x + (start + n - 2).to(tl.int64) * sx_t + c, mask=cm & (n >= 2), other=0.0)
        v2 = tl.load(x + (start + n - 1).to(tl.int64) * sx_t + c, mask=cm & (n >= 1), other=0.0)
        o0 = tl.load(base + (0 + n) * ss_k, mask=cm & h & (n < 3), other=0.0)
        o1 = tl.load(base + (1 + n) * ss_k, mask=cm & h & (n < 2), other=0.0)
        o2 = tl.load(base + (2 + n) * ss_k, mask=cm & h & (n < 1), other=0.0)
        tl.debug_barrier()
        tl.store(base, tl.where(n >= 3, v0, o0), mask=cm)
        tl.store(base + ss_k, tl.where(n >= 2, v1, o1), mask=cm)
        tl.store(base + 2 * ss_k, tl.where(n >= 1, v2, o2), mask=cm)


def supported(x, weight, conv_states, activation, cache_indices, query_start_loc) -> bool:
    return (x.dim() == 2 and x.stride(0) == 1 and weight.dim() == 2 and weight.shape[1] == 4
            and conv_states is not None and conv_states.dtype == x.dtype and x.dtype == torch.bfloat16
            and conv_states.shape[-1] >= 3 and activation in ("silu", "swish", True) and cache_indices is not None
            and query_start_loc is not None and query_start_loc.numel() - 1 == cache_indices.numel())


def conv(x, weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state, bt=None, bc=None, nw=None,
         nb=None):
    bt, bc, nw, nb = bt or BT, bc or BC, nw or NW, nb or NB
    C, ntok = x.shape
    nseq = query_start_loc.numel() - 1
    out = torch.empty(ntok, C, dtype=x.dtype, device=x.device).t()
    if ntok == 0 or nseq == 0:
        return out
    # the kernels index per-sequence tensors densely; with prefix caching and MTP vLLM's cache_indices is column 0 of
    # its [requests, 1 + draft blocks] state table (stride 4): a second sequence then read and wrote another line
    # (prefill logprobs were corrupted after earlier traffic)
    cache_indices, query_start_loc = cache_indices.contiguous(), query_start_loc.contiguous()
    if has_initial_state is not None:
        has_initial_state = has_initial_state.contiguous()
    hi = has_initial_state if has_initial_state is not None else cache_indices
    for edge in (False, True):
        _conv_fwd[(triton.cdiv(ntok, bt), triton.cdiv(C, bc * nb))](
            x, x.stride(1), weight, weight.stride(0), weight.stride(1), bias if bias is not None else weight,
            conv_states, conv_states.stride(0), conv_states.stride(1), conv_states.stride(2), cache_indices, hi,
            query_start_loc, out, out.stride(1), C, nseq, HAS_BIAS=bias is not None,
            HAS_INIT=has_initial_state is not None, NSEQ_P2=max(16, triton.next_power_of_2(nseq)), BT=bt, BC=bc,
            NB=nb, EDGE=edge, num_warps=nw)
    _conv_state[(nseq, triton.cdiv(C, 1024))](
        x, x.stride(1), conv_states, conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
        cache_indices, hi, query_start_loc, C, HAS_INIT=has_initial_state is not None, BC=1024, num_warps=4)
    return out


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        m = importlib.import_module(MOD)
        got = tuple(inspect.signature(m.causal_conv1d_fn).parameters)
        want = ("x", "weight", "bias", "conv_states", "query_start_loc", "cache_indices", "has_initial_state",
                "activation", "pad_slot_id", "null_block_id", "metadata", "validate_data")
        src = inspect.getsource(m)
        # GLM's prefill conv call: in _forward (vLLM 2026-11 nightlies) or in _prefill_conv (vLLM 0.35)
        ok = got == want and ("qkv_ns = causal_conv1d_fn(" in src or "qkv = causal_conv1d_fn(" in src)
        if not ok:
            log.error("glm53flash: causal_conv1d_fn takes %s (expected %s) or GLM's call changed", got, want)
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID as nb

        if nb != NULL_BLOCK_ID:
            log.error("glm53flash: NULL_BLOCK_ID is %s (the conv kernel skips cache index 0)", nb)
            ok = False
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: conv hook internals: %s", e)
        return False


def install(log) -> None:
    import importlib

    m = importlib.import_module(MOD)
    orig = m.causal_conv1d_fn
    if getattr(orig, "_glm53f", False):
        return
    check = [int(os.environ.get("GLM53F_CONV_CHECK", "0"))]
    debug = [int(os.environ.get("GLM53F_CONV_DEBUG", "0"))]

    def causal_conv1d_fn(x, weight, bias, conv_states, query_start_loc, cache_indices=None, has_initial_state=None,
                         activation="silu", pad_slot_id=-1, null_block_id=NULL_BLOCK_ID, metadata=None,
                         validate_data=False):
        if not (null_block_id == NULL_BLOCK_ID and supported(x, weight, conv_states, activation, cache_indices,
                                                             query_start_loc)):
            _count("vllm", log)
            return orig(x, weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state, activation,
                        pad_slot_id, null_block_id, metadata, validate_data)
        if debug[0] > 0:
            debug[0] -= 1
            log.info("glm53flash conv debug: x %s %s, w %s %s, bias %s, st %s %s, qsl %s %s last %d, ci %s %s "
                     "min %d max %d, hi %s", tuple(x.shape), x.stride(), tuple(weight.shape), weight.stride(),
                     None if bias is None else tuple(bias.shape), tuple(conv_states.shape), conv_states.stride(),
                     tuple(query_start_loc.shape), query_start_loc.dtype, int(query_start_loc[-1]),
                     tuple(cache_indices.shape), cache_indices.dtype, int(cache_indices.min()),
                     int(cache_indices.max()), None if has_initial_state is None else has_initial_state.dtype)
        checking = check[0] > 0 and not torch.cuda.is_current_stream_capturing()
        if checking:
            # only the referenced slots, renumbered from 1 (0 stays the null block): cloning the whole state view
            # (a strided window into the cache pool) crashed the server at warmup
            used = cache_indices.long().clamp_min(0)
            st_ref = torch.zeros(used.numel() + 1, *conv_states.shape[1:], dtype=conv_states.dtype,
                                 device=conv_states.device)
            st_ref[1:] = conv_states[used]
            ci_ref = torch.where(cache_indices > 0, torch.arange(1, used.numel() + 1, device=used.device,
                                                                 dtype=cache_indices.dtype), 0)
        o = conv(x, weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state)
        _count("ours", log)
        if checking:
            check[0] -= 1
            o_r = orig(x, weight, bias, st_ref, query_start_loc, ci_ref, has_initial_state, activation,
                       pad_slot_id, null_block_id, None, validate_data)
            rows = torch.zeros(x.shape[1], dtype=torch.bool, device=x.device)
            q = query_start_loc.tolist()
            for s, ci in enumerate(cache_indices.tolist()):
                if ci > 0:
                    rows[q[s]:q[s + 1]] = True
            d = (o.t()[rows].float() - o_r.t()[rows].float()).abs().max().item() if rows.any() else 0.0
            live = cache_indices > 0
            ds = ((conv_states[used[live]].float() - st_ref[1:][live].float()).abs().max().item()
                  if live.any() else 0.0)
            a, b = o.t()[rows], o_r.t()[rows]
            log.info("glm53flash conv check T %d seqs %d rows %d: out max abs diff %.3e (%d of %d differ, max |out| "
                     "%.3e vs vLLM's %.3e), state max abs diff %.3e", x.shape[1], query_start_loc.numel() - 1,
                     int(rows.sum()), d, int((a != b).sum()), a.numel(), a.abs().max().item() if a.numel() else 0.0,
                     b.abs().max().item() if b.numel() else 0.0, ds)
            if ds > 0:                                  # which line, which columns, against which inputs
                for j, (s_, ci) in enumerate(zip(range(len(q) - 1), cache_indices.tolist())):
                    if ci <= 0:
                        continue
                    mine, ref = conv_states[ci].float(), st_ref[1 + j].float()
                    tail = x[:, max(q[s_ + 1] - 3, q[s_]):q[s_ + 1]].float()
                    log.info("glm53flash conv check: seq %d [%d, %d) line %d init %s: |mine - ref| per column %s; "
                             "mine cols 0-2 == this seq's last inputs %s; dup lines %s", s_, q[s_], q[s_ + 1], ci,
                             None if has_initial_state is None else bool(has_initial_state[s_]),
                             [round((mine[:, k] - ref[:, k]).abs().max().item(), 3) for k in range(mine.shape[1])],
                             bool(tail.shape[1] == 3 and torch.equal(mine[:, :3], tail)),
                             cache_indices.tolist().count(ci) > 1)
        return o

    causal_conv1d_fn._glm53f = True
    m.causal_conv1d_fn = causal_conv1d_fn
    log.info("glm53flash: KDA short conv at prefill by our Triton kernel (BT %d, BC %d)", BT, BC)


def _count(k, log):
    stats[k] += 1
    n = stats["ours"] + stats["vllm"]
    if n & (n - 1) == 0 and n >= 16:
        log.info("glm53flash conv: calls ours %d, vLLM's %d", stats["ours"], stats["vllm"])
