"""GLM-5.3 prefill: the row-local part of each layer in S row sub-batches, every all-reduce on a comm stream.
GLM's layer is simple (two plain all-reduces, each fused with the next RMSNorm in stock vLLM), and its attention
metadata (aiter's persistent sparse
MLA schedule, the indexer's prefill chunks) is built for the whole step, so the attention runs on the whole batch
and only the row-local ops are split:

    layer i:  [per sub-batch s: wait AR(mlp partial of layer i-1, s) -> input RMSNorm (+ residual) -> fused_qkv_a_proj
               (+ indexer wk_weights_proj)]  -> join -> _fused_attention (norm / rope / caches, q, indexer, sparse MLA)
              -> [per s: o_proj -> AR on the comm stream]
              -> [per s: wait AR -> post-attention RMSNorm -> MLP / MoE -> AR on the comm stream]

so an all-reduce of sub-batch s overlaps the next sub-batch's o_proj / MLP / input projections. The comm stream is a
high-priority HIP stream created before vLLM's NCCL communicators, and HIP's dynamic queues are off
(DEBUG_HIP_DYNAMIC_QUEUES=0, set at register): otherwise the two streams can share one hardware queue and
serialize.

Steps run the usual way when: rows < GLM_PIPE_MIN, a CUDA graph is being captured, PP > 1, TP == 1, PCP / DCP, aux
hidden states, or any layer isn't the expected DeepseekV32DecoderLayer.

GLM_PIPE_COMM=0: every all-reduce on the main stream (a control: no overlap).
GLM_SDMA=1: the all-reduces on the copy engines instead of RCCL (sdma_comm.py: SdmaComm, one per TP rank process,
its own per-peer engine queues; created at the first pipelined step, on / off agreed by every rank;
GLM_SDMA_POOL_MIB (2048): its landing pool per rank); a call whose rows don't split over the ranks stays on RCCL.
GLM_PIPE_SP=1: one compute stream, SDMA transfers and sequence-parallel seams (glm_sp.py); steps
whose rows don't split evenly over 2 x TP run the GLM_PIPE path (RCCL unless GLM_SDMA=1).
GLM_SDMA_FUSED=G: the reduce-scatter's receive + sum as one resident kernel of G workgroups (GLM_SDMA_FWAVES waves
each, default 4), launched with the call so the compute beside it can't starve the sum;
GLM_SDMA_STAMPS=1: every 8th pipelined step, sync and log that step's recvsum timings (diagnostic runs only).

Env: GLM_PIPE=S (sub-batches; 1 = this path unsplit, a control), GLM_PIPE_MIN (rows, default 8192),
GLM_PIPE_SPLIT=f (S = 2: the first sub-batch's share of the rows, default 0.5),
GLM_STEP_TIMES=<jsonl>: rank 0 appends each eager step's model-forward GPU time (CUDA events, no sync) with its
rows, decode rows, prefills, max context and path.
GLM_HOST_SAMPLE=<rows>:<skip>:<steps>:<out>: sample rank 0's Python stacks every 1 ms of CPU time (SIGPROF) during
<steps> steps of >= <rows> rows after skipping <skip> such steps, collapsed stacks to <out> (cProfile inflates
Python-heavy code).
GLM_HOST_PROFILE=<rows>:<steps>:<prefix>: cProfile rank 0's next <steps> steps of >= <rows> rows, <prefix>-<n>-<k>.pstats.
GLM_STATS=S (default 60; 0 = off): rank 0 logs, every S seconds, the steps and rows per path (stock / pipe / the SP
layer paths) and kind (prefill-only, mixed with decode rows, decode-only; FULL-graph replays never reach Python).
GLM_PIPE_VALIDATE=1 (also run vLLM's forward on the same step first and log the relative difference of the outputs;
unusable: vLLM's forward against itself shows the same difference), =2 (that self-check).
"""

import os

_S = int(os.environ.get("GLM_PIPE", "0") or 0)
_MIN = int(os.environ.get("GLM_PIPE_MIN", "8192"))
# GLM_PIPE_MIN_DP=n (SP): steps of n .. GLM_PIPE_MIN rows run our forward only when every layer takes the DP path
# (else vLLM's forward): below GLM_PIPE_MIN the DP path with GLM_SP_ONE beats vLLM's, the other paths don't
_MIN_DP = int(os.environ.get("GLM_PIPE_MIN_DP", "256") or 0)
# GLM_PIPE_SPLIT=f (S = 2): the first sub-batch takes a fraction f of the rows (rounded to 256): a small first part's
# attention all-reduce hides under the large part's o_proj; default 0.5
_SPLIT = float(os.environ.get("GLM_PIPE_SPLIT", "0.5"))
_VALIDATE = os.environ.get("GLM_PIPE_VALIDATE", "0") in ("1", "2")
_SELFCHECK = os.environ.get("GLM_PIPE_VALIDATE", "0") == "2"     # vLLM's forward vs itself (the method's noise)
_SDMA = os.environ.get("GLM_SDMA", "0") == "1"
_ON_COMM = os.environ.get("GLM_PIPE_COMM", "1") == "1"     # 0: every all-reduce on the main stream (a control)
_SDMA_POOL = int(os.environ.get("GLM_SDMA_POOL_MIB", "2048"))
_SP = os.environ.get("GLM_PIPE_SP", "0") == "1"
_SDMA_FUSED = int(os.environ.get("GLM_SDMA_FUSED", "0") or 0)
_SDMA_FWAVES = int(os.environ.get("GLM_SDMA_FWAVES", "4") or 4)
_SDMA_STAMPS = os.environ.get("GLM_SDMA_STAMPS", "0") == "1"
_nstep = [0]
_notes = set()
_comm = {}
_held = {}
_sdma_comm = {}
_STATS_S = float(os.environ.get("GLM_STATS", "60") or 0)
_stats = {}                # (path, kind) -> [steps, rows]
_stats_t = [None]
_last = [None]             # the last step's path (_count)
_TIMES = os.environ.get("GLM_STEP_TIMES", "")   # jsonl: rank 0's model-forward GPU time per eager step
_tq = []                   # (start event, end event, record) not yet written
_tf = [None]
_HSAMPLE = os.environ.get("GLM_HOST_SAMPLE", "")  # "<rows>[-<max>]:<skip>:<steps>:<out>": sample rank 0's host stacks (SIGPROF, 1 ms CPU)
_hs = {"steps": 0, "stacks": None}
_HPROF = os.environ.get("GLM_HOST_PROFILE", "")   # "<rows>:<steps>:<out prefix>": cProfile rank 0's next steps of >= rows
# GLM_SYNC_CENSUS=1 (diagnostic: no GPU sync belongs inside a step): rank 0's eager forwards (the target model and
# the MTP draft) run under torch.cuda.set_sync_debug_mode("warn"); every synchronizing op's Python call site is counted
# (the stack outside torch), the totals logged every GLM_SYNC_CENSUS_EVERY forwards (syncs per forward by site)
# =2: the V2 runner's whole execute_model (input prep, metadata builds, forward) and sample_tokens (sampler + MTP draft)
# instead, steps with prefill rows apart ("step-pf") from decode-only ones (the prep of every step
# with prefill rows waited for the previous step's GPU end)
_SYNCDBG = os.environ.get("GLM_SYNC_CENSUS", "0") in ("1", "2")
_SYNC_RUNNER = os.environ.get("GLM_SYNC_CENSUS", "0") == "2"
_SYNC_SAMPLE = os.environ.get("GLM_SYNC_CENSUS_SAMPLE", "")   # "<steps>:<out>" (=2 only): _wall_sample
_sync = {"sites": None, "n": 0}
_hprof = [0]
# GLM_ERRCHECK=S (robustness; 0 = off): every S seconds, at the start of a step (one sync), each rank reads
# the poll-timeout flags of our spin collectives (arn8, dgar, dcomm + dsm; only with GLM_POLLS=n: by default they wait
# forever): a poll that gave up leaves err[row] set and that row's output wrong, and nothing else reports it. Each rank
# logs its counts when they change (the first check too: proof it runs), rank 0 every 10 checks as well.
_ERRCHECK_S = float(os.environ.get("GLM_ERRCHECK", "0") or 0)
_errc = {"t": None, "n": 0, "last": None}
_stall_log = [1]           # next SdmaComm host-stall count to log (doubles: a few lines, not one per step)


def _log(msg):
    if msg not in _notes:
        _notes.add(msg)
        from vllm.logger import init_logger

        init_logger("vllm.glm").info("glm pipe: %s", msg)


def _step_kind(n):
    """prefill (no decode rows) / mixed / decode (no prefill rows) from the step's attention metadata."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    nd = max((getattr(m, "num_decode_tokens", 0) or 0) for m in md.values()) if isinstance(md, dict) and md else 0
    return "prefill" if nd == 0 else ("decode" if nd >= n else "mixed")


def _count(path, n):
    """GLM_STATS: one step of n rows on path; rank 0 logs the totals every GLM_STATS seconds."""
    import time

    from vllm.distributed import get_tensor_model_parallel_rank

    _last[0] = path
    if _STATS_S <= 0 or get_tensor_model_parallel_rank() != 0:
        return
    e = _stats.setdefault((path, _step_kind(n)), [0, 0])
    e[0] += 1
    e[1] += n
    now = time.monotonic()
    if _stats_t[0] is None:
        _stats_t[0] = now
    elif now - _stats_t[0] >= _STATS_S:
        _stats_t[0] = now
        from vllm.logger import init_logger

        init_logger("vllm.glm").info("glm stats (steps, rows): %s", " ".join(
            f"{p}/{k}={v[0]},{v[1]}" for (p, k), v in sorted(_stats.items())))


def _step_info():
    """(decode rows, prefills, max context, prefill context) from the step's attention metadata."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    ms = list({id(m): m for m in md.values()}.values()) if isinstance(md, dict) else []
    g = lambda k: max((int(getattr(m, k, 0) or 0) for m in ms), default=0)
    # the prefill requests' context: the indexer's prefill chunks (total_seq_lens: one request's seq len)
    pc = max((int(ch.total_seq_lens) for m in ms for ch in (getattr(getattr(m, "prefill", None), "chunks", None) or [])),
             default=0)
    return g("num_decode_tokens"), g("num_prefills"), g("max_seq_len"), pc


def _time_end(e0, n, host_ms):
    """GLM_STEP_TIMES: the step's end event + record queued; completed ones written (no sync). host_ms: the forward
    call's wall time on the host (close to the GPU time: the step is host-bound)."""
    import json

    import torch

    e1 = torch.cuda.Event(enable_timing=True)
    e1.record()
    nd, npf, ctx, pctx = _step_info()
    _tq.append((e0, e1, dict(n=n, nd=nd, np=npf, ctx=ctx, pctx=pctx, path=_last[0], host_ms=round(host_ms, 3))))
    if _tf[0] is None:
        _tf[0] = open(_TIMES, "a")
    while _tq and _tq[0][1].query():
        a, b, r = _tq.pop(0)
        r["ms"] = round(a.elapsed_time(b), 3)
        _tf[0].write(json.dumps(r) + "\n")
    _tf[0].flush()


def _hs_handler(sig, frame):
    """SIGPROF: one sample of the main thread's Python stack (function granularity)."""
    st = []
    f = frame
    while f is not None:
        c = f.f_code
        st.append(f"{c.co_name} ({c.co_filename}:{c.co_firstlineno})")
        f = f.f_back
    _hs["stacks"][";".join(reversed(st))] += 1


def _census(fn, kind):
    """GLM_SYNC_CENSUS: fn() with torch's sync debug mode on, counting the call sites of the synchronizing ops"""
    import collections
    import traceback
    import warnings

    import torch

    if _sync["sites"] is None:
        _sync["sites"] = collections.Counter()
    sites = _sync["sites"]
    old = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        if "synchroniz" not in str(message):
            return old(message, category, filename, lineno, file, line)
        st = [f for f in traceback.extract_stack()[:-1]
              if "/torch/" not in f.filename and "warnings" not in f.filename]
        sites[kind + ": " + " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
                                        for f in reversed(st[-4:]))] += 1

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = show
        torch.cuda.set_sync_debug_mode("warn")
        try:
            return fn()
        finally:
            torch.cuda.set_sync_debug_mode("default")
            _sync["n"] += 1
            every = int(os.environ.get("GLM_SYNC_CENSUS_EVERY", "200"))
            if _sync["n"] % every == 0:
                from vllm.logger import init_logger

                n = _sync["n"]
                lines = [f"{v / n:8.2f}  {k}" for k, v in sites.most_common(40)]
                init_logger("vllm.glm").info("glm sync census after %d eager forwards: syncs per forward by site "
                                             "(total %.1f)\n%s", n, sum(sites.values()) / n, "\n".join(lines))


def _install_runner_census():
    """GLM_SYNC_CENSUS=2: the census around the V2 runner's execute_model and sample_tokens on TP rank 0."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as R

    if getattr(R.execute_model, "_glm_census", False):
        return
    ex, sa = R.execute_model, R.sample_tokens

    def rank0():
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank() == 0

    def execute_model(self, scheduler_output, *args, **kwargs):
        if not rank0():
            return ex(self, scheduler_output, *args, **kwargs)
        n = len(scheduler_output.num_scheduled_tokens)
        kind = "step-pf" if scheduler_output.total_num_scheduled_tokens > 4 * n else "step-dec"
        _sync["kind"] = kind
        call = lambda: _census(lambda: ex(self, scheduler_output, *args, **kwargs), kind)
        if kind == "step-pf" and _SYNC_SAMPLE:
            return _wall_sample(call)
        return call()

    def sample_tokens(self, *args, **kwargs):
        if not rank0():
            return sa(self, *args, **kwargs)
        return _census(lambda: sa(self, *args, **kwargs), "sample-" + _sync.get("kind", "?")[5:])

    execute_model._glm_census = True
    R.execute_model, R.sample_tokens = execute_model, sample_tokens


def _errcheck():
    """GLM_ERRCHECK: this rank's poll-timeout counts per collective (syncs)"""
    import time

    from . import glm_ar, glm_dcp

    now = time.monotonic()
    if _errc["t"] is not None and now - _errc["t"] < _ERRCHECK_S:
        return
    _errc["t"] = now
    _errc["n"] += 1
    c = {}
    for k, o in (("arn8", glm_ar._st.get("a")), ("dgar", glm_ar._st.get("dg")), ("dcomm", glm_dcp._dc.get("dc"))):
        if o is not None:
            c[k] = o.errors()
    from vllm.distributed import get_tensor_model_parallel_rank

    r = get_tensor_model_parallel_rank()
    if c != _errc["last"] or (r == 0 and _errc["n"] % 10 == 0):
        from vllm.logger import init_logger

        bad = any(v if isinstance(v, int) else sum(v) for v in c.values())
        (init_logger("vllm.glm").warning if bad else init_logger("vllm.glm").info)(
            "glm errcheck rank %d check %d: poll timeouts %s", r, _errc["n"], c or "(no collectives built yet)")
        _errc["last"] = c
    from . import glm_declin

    sh = glm_declin.shadow_report()
    if sh and r == 0:
        from vllm.logger import init_logger

        init_logger("vllm.glm").info("glm dec_lin shadow check %d (rel diff ours vs vLLM's per row): %s", _errc["n"], sh)
    from . import glm_decmoe

    nanpad = os.environ.get("GLM_TEST_NAN_PAD")
    sh = glm_decmoe.shadow_report(int(nanpad.split(":")[1]) if nanpad else 16)
    if sh and r == 0:
        from vllm.logger import init_logger

        init_logger("vllm.glm").info("glm dec_moe shadow check %d (ours vs vLLM's): %s", _errc["n"], sh)


def _install_errcheck():
    """GLM_ERRCHECK: _errcheck at the start of the V2 runner's execute_model, every rank"""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as R

    ex = R.execute_model
    if getattr(ex, "_glm_errcheck", False):
        return

    def execute_model(self, *args, **kwargs):
        _errcheck()
        return ex(self, *args, **kwargs)

    execute_model._glm_errcheck = True
    R.execute_model = execute_model


def _wall_sample(fn):
    """GLM_SYNC_CENSUS_SAMPLE=<steps>:<out>: rank 0's stacks every 1 ms of wall time (SIGALRM) in the execute_model of
    the first <steps> steps with prefill rows, collapsed to <out>. A blocking C call (a sync) is sampled at its Python
    caller once it returns (one pending signal: undercounted, but the site shows)."""
    import collections
    import signal

    steps, out = _SYNC_SAMPLE.split(":", 1)
    if _hs.get("wall", 0) >= int(steps):
        return fn()
    if _hs["stacks"] is None:
        _hs["stacks"] = collections.Counter()
        signal.signal(signal.SIGALRM, _hs_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0, 0)
        _hs["wall"] = _hs.get("wall", 0) + 1
        if _hs["wall"] == int(steps):
            with open(out, "w") as f:
                for k, v in _hs["stacks"].items():
                    f.write(f"{k} {v}\n")
            _log(f"wall-clock samples of {steps} prefill-row steps written to {out}")


def _hs_step(fn, n):
    """GLM_HOST_SAMPLE: run one step under the sampler; after the last sampled step, write the collapsed stacks."""
    import collections
    import signal

    rows, skip, steps, out = _HSAMPLE.split(":", 3)
    lo, _, hi = rows.partition("-")                     # "<min>" or "<min>-<max>" rows
    if n < int(lo) or (hi and n > int(hi)) or _hs["steps"] >= int(steps):
        return fn()
    if _hs.get("skipped", 0) < int(skip):
        _hs["skipped"] = _hs.get("skipped", 0) + 1
        return fn()
    if _hs["stacks"] is None:
        _hs["stacks"] = collections.Counter()
        signal.signal(signal.SIGPROF, _hs_handler)
    signal.setitimer(signal.ITIMER_PROF, 0.001, 0.001)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0, 0)
        _hs["steps"] += 1
        if _hs["steps"] == int(steps):
            with open(out, "w") as f:
                for k, v in _hs["stacks"].items():
                    f.write(f"{k} {v}\n")
            _log(f"host samples of {steps} steps written to {out}")


def static_queues():
    """DEBUG_HIP_DYNAMIC_QUEUES=0 for this process and its children, unless set: ROCclr reads it at HIP init."""
    if os.environ.get("DEBUG_HIP_DYNAMIC_QUEUES") is None:
        os.environ["DEBUG_HIP_DYNAMIC_QUEUES"] = "0"


def comm_stream(dev):
    """High-priority HIP stream (a separate hardware-queue pool), created through HIP: torch's pooled streams are
    handed out round-robin and can be the very stream the rank computes on."""
    import ctypes

    import torch

    if dev.index not in _comm:
        lo, hi = torch.cuda.Stream.priority_range()
        hip = ctypes.CDLL("libamdhip64.so")
        h = ctypes.c_void_p()
        with torch.cuda.device(dev):
            err = hip.hipStreamCreateWithPriority(ctypes.byref(h), ctypes.c_uint(1), ctypes.c_int(hi))
        if err:
            raise RuntimeError(f"comm stream create: hip error {err}")
        st = torch.cuda.ExternalStream(h.value, device=dev)
        if st.cuda_stream == torch.cuda.current_stream(dev).cuda_stream:
            _log("WARNING: comm stream == the current stream (collectives would serialize)")
        _comm[dev.index] = st
    return _comm[dev.index]


def _install_comm_early():
    """Create the comm stream before vLLM's NCCL communicators (they bring high-priority streams of their own)."""
    import importlib

    import torch
    from vllm.distributed import parallel_state as ps

    orig = ps.init_distributed_environment
    if getattr(orig, "_glm", False):
        return

    def init_distributed_environment(*a, **k):
        if torch.cuda.is_available():
            comm_stream(torch.device("cuda", torch.cuda.current_device()))
        return orig(*a, **k)

    init_distributed_environment._glm = True
    import vllm.distributed as vd

    for mod in (ps, vd):
        mod.init_distributed_environment = init_distributed_environment
    gw = importlib.import_module("vllm.v1.worker.gpu_worker")
    if getattr(gw, "init_distributed_environment", None) is orig:
        gw.init_distributed_environment = init_distributed_environment


def _sdma(tp, dev):
    """This TP rank's SdmaComm, created at the first pipelined step (a collective over the TP CPU group); None when
    off. Every rank agrees, a rank on RCCL next to ranks on SDMA would hang them."""
    if not (_SDMA or _SP):
        return None
    if dev.index not in _sdma_comm:
        import sys

        import torch.distributed as dist

        comm, err = None, ""
        try:
            from .sdma_comm import SdmaComm  # noqa: F401
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        errs = [None] * tp.world_size
        dist.all_gather_object(errs, err, group=tp.cpu_group)
        if any(errs):
            _log(f"SDMA collectives off (RCCL stays): {[e for e in errs if e][0]}")
        else:
            from .glm_ar import fatal
            from .sdma_comm import SdmaComm

            try:
                if os.environ.get("GLM_TEST_SETUP_FAIL") == f"sdma:{tp.rank_in_group}":   # test: one rank fails
                    raise RuntimeError("GLM_TEST_SETUP_FAIL")
                comm = SdmaComm(tp.cpu_group, dev, pool_bytes=_SDMA_POOL << 20, fused=_SDMA_FUSED,
                                fused_waves=_SDMA_FWAVES, stamp_calls=1024 if _SDMA_FUSED and _SDMA_STAMPS else 0)
            except Exception as e:
                # fatal (as glm_ar's setups): SdmaComm is collective (IPC handles over the CPU group), a rank that
                # fell back alone would leave its peers inside the exchange or on SDMA
                fatal(f"glm pipe: SDMA collectives' setup failed on TP rank {tp.rank_in_group} "
                      f"({type(e).__name__}: {e}); GLM_PIPE_SP=0 GLM_SDMA=0 keep the prefill collectives on RCCL")
            _log(f"SDMA collectives on: engines {comm.engine}, pool {_SDMA_POOL} MiB per rank, fused recvsum "
                 f"{_SDMA_FUSED} x {_SDMA_FWAVES} waves")
        _sdma_comm[dev.index] = comm
    return _sdma_comm[dev.index]


def _eligible(model, n_rows, intermediate_tensors):
    import torch
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
    from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer

    lo = _MIN_DP if (_SP and 0 < _MIN_DP < _MIN) else _MIN
    if _S < 1 or n_rows < lo or intermediate_tensors is not None or torch.cuda.is_current_stream_capturing():
        return False
    if get_pp_group().world_size > 1 or get_tensor_model_parallel_world_size() < 2 or model.aux_hidden_state_layers:
        return False
    ok = getattr(model, "_glm_pipe_ok", None)
    if ok is None:
        layers = list(model.layers[model.start_layer:model.end_layer])
        ok = all(type(m) is DeepseekV32DecoderLayer and not m.zero_mlp_output
                 and not getattr(m.self_attn, "use_pcp", False)
                 and (getattr(getattr(m.self_attn, "impl", None), "dcp_world_size", 1) == 1
                      or os.environ.get("GLM_DCP_SP", "0") == "1") for m in layers)
        model._glm_pipe_ok = ok
        _log(f"model eligible: {ok} ({len(layers)} layers, S={_S}, min rows {_MIN})")
    return ok


_copy_kernel = None


def _put_rows(dst, src):
    """dst (rows of a whole-step buffer) <- src, both contiguous 2-D: a Triton copy (torch.cat / copy_ go through
    ROCclr's blit kernel, ~1.5 TB/s here)."""
    global _copy_kernel
    if _copy_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _copy(d, s, n, BLOCK: tl.constexpr):
            o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = o < n
            tl.store(d + o, tl.load(s + o, mask=m), mask=m)

        _copy_kernel = (_copy, triton)
    k, triton = _copy_kernel
    n = src.numel()
    k[(triton.cdiv(n, 8192),)](dst, src, n, BLOCK=8192)


def _run(model, input_ids, positions, inputs_embeds):
    import torch
    from vllm.distributed import get_tp_group

    h = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
    N, S = h.shape[0], _S
    if S == 2 and _SPLIT != 0.5:
        a = min(max(256, int(round(N * _SPLIT / 256)) * 256), N - 256)
        bounds = [(0, a), (a, N)]
    else:
        bounds = [(N * s // S, N * (s + 1) // S) for s in range(S)]
    dev = h.device
    main = torch.cuda.current_stream()
    comm = comm_stream(dev)
    tp = get_tp_group()
    nccl = tp.device_communicator.pynccl_comm
    sd = _sdma(tp, dev) if _SDMA else None
    nfs0 = sd.nfs if sd is not None else 0

    def reduce(p):
        """All-reduce of p on the comm stream (SDMA or RCCL) into an output from the main stream's pool; p is held
        until main waits for it (the caching allocator must not hand p's memory to main's next op while it's read)."""
        out = torch.empty_like(p)
        if not _ON_COMM:
            nccl.all_reduce(p, out_tensor=out, stream=main)
            done = torch.cuda.Event()
            done.record(main)
            return out, done
        e = torch.cuda.Event()
        e.record(main)
        comm.wait_event(e)
        if sd is not None and sd.fits_rows(p, "ar"):
            with torch.cuda.stream(comm):
                sd.all_reduce(p, out, comm)
        else:
            nccl.all_reduce(p, out_tensor=out, stream=comm)
        done = torch.cuda.Event()
        done.record(comm)
        _held[id(done)] = (done, p)
        return out, done

    def wait(pending):
        out, done = pending
        main.wait_event(done)
        _held.pop(id(done), None)
        return out

    res = None             # per sub-batch residual (aiter's fused add-norm returns a new one: kept per sub-batch)
    pend = None
    try:
        for layer in model.layers[model.start_layer:model.end_layer]:
            attn = layer.self_attn
            idx = attn.indexer if (attn.indexer is not None and not attn.skip_topk) else None
            # input RMSNorm + the first projections, per sub-batch as the previous layer's all-reduces land, written
            # into whole-step buffers
            if res is None:
                res = [h[lo:hi] for lo, hi in bounds]
                x = layer.input_layernorm(h)
                qkv = attn.fused_qkv_a_proj(x)[0]
                kw = idx.wk_weights_proj(x)[0] if idx is not None else None
                del x
            else:
                qkv = kw = None
                for s, (lo, hi) in enumerate(bounds):
                    xs, res[s] = layer.input_layernorm(wait(pend[s]), res[s])
                    q_s = attn.fused_qkv_a_proj(xs)[0]
                    if qkv is None:
                        qkv = torch.empty((N, q_s.shape[1]), dtype=q_s.dtype, device=dev)
                    _put_rows(qkv[lo:hi], q_s)
                    if idx is not None:
                        k_s = idx.wk_weights_proj(xs)[0]
                        if kw is None:
                            kw = torch.empty((N, k_s.shape[1]), dtype=k_s.dtype, device=dev)
                        _put_rows(kw[lo:hi], k_s)
                    del xs, q_s
            # the attention core on the whole batch (its metadata is the step's)
            q_c, kv_c, k_pe = qkv.split([attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1)
            index_k = kw[:, : idx.head_dim] if idx is not None else None
            index_w = kw[:, idx.head_dim:] if idx is not None else None
            output = torch.empty((N, attn.num_local_heads * attn.v_head_dim), dtype=h.dtype, device=dev)
            attn._fused_attention(positions, q_c, kv_c, k_pe, index_k, index_w, output)
            del qkv, kw, q_c, kv_c, k_pe, index_k, index_w
            # o_proj per sub-batch, its all-reduce on the comm stream
            ar = [reduce(attn.o_proj(output[lo:hi])[0]) for lo, hi in bounds]
            # FFN per sub-batch
            pend = []
            for s, (lo, hi) in enumerate(bounds):
                xs, res[s] = layer.post_attention_layernorm(wait(ar[s]), res[s])
                pend.append(reduce(layer.mlp(xs)))
            del output, ar
        out = torch.empty_like(h)
        for s, (lo, hi) in enumerate(bounds):
            o_s, _ = model.norm(wait(pend[s]), res[s])
            _put_rows(out[lo:hi], o_s)
    finally:
        for done, _ in _held.values():
            main.wait_event(done)
        _held.clear()
    _nstep[0] += 1
    if sd is not None and sd.fused and sd.stamp_calls and _nstep[0] % 8 == 0 and sd.nfs - nfs0 <= sd.stamp_calls:
        import statistics as stt
        calls, to = sd.fused_stamps()
        calls = calls[len(calls) - (sd.nfs - nfs0):]
        if calls:
            q = lambda i, f: sorted(c[i] for c in calls)[int(f * (len(calls) - 1))]      # noqa: E731
            print(f"[glm pipe] rank {sd.r} step {_nstep[0]} ({N} rows): {len(calls)} recvsum calls, µs median / p90: "
                  f"poll done {stt.median(c[0] for c in calls):.0f} / {q(0, .9):.0f}, end "
                  f"{stt.median(c[1] for c in calls):.0f} / {q(1, .9):.0f}, start spread "
                  f"{stt.median(c[2] for c in calls):.1f} / {q(2, .9):.1f}; poll timeouts {to}", flush=True)
    if sd is not None and sd.stalls >= _stall_log[0]:
        _log(f"SDMA host stalls (no free dependency signal): {sd.stalls} after {sd.c} calls")
        _stall_log[0] = 2 * sd.stalls
    return out


_MTP = os.environ.get("GLM_SP_MTP", "1") == "1"   # the MTP draft layer through glm_sp (GLM_PIPE_SP)
# 0 (default): the draft layer's steps with decode rows stay stock: on our DP path they cost ~1.5 points of draft
# acceptance (numerics, not a bug); prefill-only steps keep the TTFT gain
_MTP_MIXED = os.environ.get("GLM_SP_MTP_MIXED", "0") == "1"
_MTP_DP = os.environ.get("GLM_SP_MTP_DP", "1") == "1"   # 0 (diagnostic): the draft's mixed steps, whole-batch core


def _install_mtp():
    """The MTP draft layer (one DeepseekV32DecoderLayer between eh_proj and shared_head.norm) through glm_sp.run for
    steps it takes (the same thresholds as the target model): the layer runs as a one-layer model whose input is
    eh_proj's output and whose final norm is shared_head.norm (stock: all-reduce + residual + that norm)."""
    from types import SimpleNamespace

    import torch
    from vllm.models.deepseek_v32.amd import mtp
    from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer

    cls = mtp.DeepseekV32MultiTokenPredictorLayer
    orig = cls.forward
    if getattr(orig, "_glm_pipe", False):
        return

    def forward(self, input_ids, positions, previous_hidden_states, inputs_embeds=None, spec_step_index=0):
        n = positions.shape[0]
        lo = _MIN_DP if 0 < _MIN_DP < _MIN else _MIN
        blk = self.mtp_block
        mixed_ok = _MTP_MIXED
        if not mixed_ok:
            from . import glm_sp

            mixed_ok = glm_sp._step_decodes() == 0
        if (inputs_embeds is not None and n >= lo and mixed_ok and not torch.cuda.is_current_stream_capturing()
                and type(blk) is DeepseekV32DecoderLayer and not blk.zero_mlp_output
                and not getattr(blk.self_attn, "use_pcp", False)):
            from vllm.distributed import get_tp_group

            from . import glm_sp

            tp = get_tp_group()
            sd = _sdma(tp, inputs_embeds.device)
            if sd is not None and tp.world_size > 1 and glm_sp.eligible(n, tp.world_size):
                eh = mtp.fused_eh_norm(positions, inputs_embeds, previous_hidden_states, self.enorm.weight,
                                       self.hnorm.weight, self.enorm.variance_epsilon)
                h = self.eh_proj(eh)
                proxy = SimpleNamespace(layers=[blk], start_layer=0, end_layer=1, norm=self.shared_head.norm,
                                        modules=self.modules)
                glm_sp._no_half[0] = not _MTP_DP and glm_sp._step_decodes() > 0
                try:
                    out = glm_sp.run(proxy, None, positions, h, sd, _log, dp_only=n < _MIN and _MTP_DP)
                finally:
                    glm_sp._no_half[0] = False
                if out is not None:
                    _log(f"first MTP step through glm_sp: {n} rows")
                    _count("mtp:sp:" + "+".join(sorted(glm_sp.paths)), n)
                    return out, out
        if not torch.cuda.is_current_stream_capturing():
            _count("mtp:stock", n)
        return orig(self, input_ids, positions, previous_hidden_states, inputs_embeds, spec_step_index)

    forward._glm_pipe = True
    cls.forward = forward


def install():
    import torch
    from vllm.models.deepseek_v32.amd import model as m

    _install_comm_early()
    if _SP and _MTP and os.environ.get("GLM_SP_DP", "0") == "1":
        _install_mtp()
    if _ERRCHECK_S > 0:
        _install_errcheck()
    if _SYNC_RUNNER:
        _install_runner_census()
    elif _SYNCDBG:
        from vllm.models.deepseek_v32.amd import mtp

        mfwd = mtp.DeepseekV32MTP.forward
        if not getattr(mfwd, "_glm_census", False):
            def mtp_forward(self, *args, **kwargs):
                from vllm.distributed import get_tensor_model_parallel_rank

                if torch.cuda.is_current_stream_capturing() or get_tensor_model_parallel_rank() != 0:
                    return mfwd(self, *args, **kwargs)
                return _census(lambda: mfwd(self, *args, **kwargs), "mtp")

            mtp_forward._glm_census = True
            mtp.DeepseekV32MTP.forward = mtp_forward
    orig = m.DeepseekV32Model.forward
    if getattr(orig, "_glm_pipe", False):
        return

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if (not (_TIMES or _HPROF or _HSAMPLE or _SYNCDBG) or _SYNC_RUNNER
                or torch.cuda.is_current_stream_capturing()):
            return fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() != 0:
            return fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        if _SYNCDBG:
            return _census(lambda: fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds), "target")
        n = (inputs_embeds if inputs_embeds is not None else input_ids).shape[0]
        if _HSAMPLE:
            call = lambda: _hs_step(lambda: fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds), n)
            if not _TIMES:
                return call()
            import time

            e0 = torch.cuda.Event(enable_timing=True)
            e0.record()
            t0 = time.perf_counter()
            out = call()
            _time_end(e0, n, (time.perf_counter() - t0) * 1e3)
            return out
        if _HPROF:
            rows, steps, pre = _HPROF.split(":", 2)
            if n >= int(rows) and _hprof[0] < int(steps):
                import cProfile

                _hprof[0] += 1
                pr = cProfile.Profile()
                pr.enable()
                out = fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds)
                pr.disable()
                pr.dump_stats(f"{pre}-{n}-{_hprof[0]}.pstats")
                return out
            if not _TIMES:
                return fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        import time

        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        t0 = time.perf_counter()
        out = fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        _time_end(e0, (inputs_embeds if inputs_embeds is not None else input_ids).shape[0],
                  (time.perf_counter() - t0) * 1e3)
        return out

    def fwd(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        n = (inputs_embeds if inputs_embeds is not None else input_ids).shape[0]
        if not _eligible(self, n, intermediate_tensors):
            if not torch.cuda.is_current_stream_capturing():
                _count("stock", n)
            return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        if _VALIDATE:
            ref = orig(self, input_ids, positions, intermediate_tensors, inputs_embeds).clone()
            out = (orig(self, input_ids, positions, intermediate_tensors, inputs_embeds) if _SELFCHECK
                   else _run(self, input_ids, positions, inputs_embeds))
            d = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            _log(f"validate: {n} rows, rel {d:.2e}")
            print(f"[glm pipe] validate {n} rows: rel {d:.2e}", flush=True)
            return out
        if _SP:
            from vllm.distributed import get_tp_group

            from . import glm_sp

            tp = get_tp_group()
            dev = (inputs_embeds if inputs_embeds is not None else input_ids).device
            sd = _sdma(tp, dev)
            out = None
            dp_only = n < _MIN
            if sd is not None and glm_sp.eligible(n, tp.world_size):
                _log(f"first SP step: {n} rows (one stream, SDMA seams)")
                out = glm_sp.run(self, input_ids, positions, inputs_embeds, sd, _log, dp_only=dp_only)
            if out is not None:
                _count("sp:" + "+".join(sorted(glm_sp.paths)), n)
                return out
            if dp_only:                          # below GLM_PIPE_MIN only the all-DP path pays: vLLM's forward
                _count("stock", n)
                return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds)
            _log(f"SP: a step of {n} rows runs the GLM_PIPE path")
        _log(f"first pipelined step: {n} rows, S={_S}, DEBUG_HIP_DYNAMIC_QUEUES={os.environ.get('DEBUG_HIP_DYNAMIC_QUEUES')}")
        _count("pipe", n)
        return _run(self, input_ids, positions, inputs_embeds)

    forward._glm_pipe = True
    m.DeepseekV32Model.forward = forward
    _ = torch
