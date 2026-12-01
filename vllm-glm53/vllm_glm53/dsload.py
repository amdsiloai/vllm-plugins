"""Faster weight loading for vLLM (see ../README.md).

Two fixes, both scoped to DefaultModelLoader.load_weights (serving is untouched):

1. Torch CPU threads. vLLM only drops torch to 1 thread *after* loading ("Reducing Torch threads ... for
   serving"), so each TP rank loads with ~63-128 OpenMP threads. The ranks oversubscribe the CPUs and every
   small per-expert CPU op (TP-slice gather, int8->uint8 conversion) waits ~10 ms in a contended OpenMP
   barrier. Load with DSLOAD_THREADS (default 8) threads, then restore.
2. Pageable H2D. Each expert slice (~1.5 MB) was a synchronous pageable cudaMemcpy (~1 GB/s). During
   loading, Tensor.copy_(cpu -> gpu) goes through a ring of pinned slots: a CPU copy into the slot (same
   dtype conversion torch's blocking path does, on the CPU) and an async DMA on dst's current stream;
   a slot is reused only after its event completes. Bit-identical to the original copy.

Pending copies are drained before any process_weights_after_loading and at the end of load_weights,
and the stager is off while process_weights_after_loading runs.

Enabled by default (vllm_glm53.register calls register() below). DSLOAD=0 disables; DSLOAD_THREADS,
DSLOAD_SLOTS (16), DSLOAD_SLOT_MB (16), DSLOAD_MIN_KB (64) tune; DSLOAD_STAGE=0 keeps only the thread fix.
Every load_weights logs its stats.
"""

import os
import threading
import time

_orig_copy = None
_stager = None


def _env_int(name, default):
    return int(os.environ.get(name, default))


class _Stager:
    def __init__(self, nslots, slot_bytes, min_bytes):
        import torch

        self.slot_bytes, self.min_bytes = slot_bytes, min_bytes
        self.buf = torch.empty(nslots * slot_bytes, dtype=torch.uint8, pin_memory=True)
        self.events = [None] * nslots
        self.i = 0
        self.active = False
        self.owner = None
        self.n_staged = self.n_fallback = self.bytes_staged = 0

    def drain(self):
        for ev in self.events:
            if ev is not None:
                ev.synchronize()

    def try_copy(self, dst, src):
        import torch

        if not (self.active and threading.get_ident() == self.owner):
            return False
        if (
            dst.device.type != "cuda"
            or not isinstance(src, torch.Tensor)
            or src.device.type != "cpu"
            or type(dst) not in (torch.Tensor, torch.nn.Parameter)
            or type(src) not in (torch.Tensor, torch.nn.Parameter)
            or dst.layout != torch.strided
            or src.layout != torch.strided
            or dst.is_quantized
            or src.is_quantized
            or (torch.is_grad_enabled() and (dst.requires_grad or src.requires_grad))
        ):
            return False
        nbytes = dst.numel() * dst.element_size()
        if nbytes < self.min_bytes or nbytes > self.slot_bytes:
            self.n_fallback += nbytes >= self.min_bytes
            return False
        i = self.i
        self.i = (i + 1) % len(self.events)
        if self.events[i] is not None:
            self.events[i].synchronize()
        off = i * self.slot_bytes
        stage = self.buf[off : off + nbytes].view(dst.dtype).view(dst.shape)
        _orig_copy(stage, src)  # CPU gather + any dtype conversion (torch does it on the CPU for blocking H2D)
        _orig_copy(dst, stage, non_blocking=True)  # on dst device's current stream
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dst.device))
        self.events[i] = ev
        self.n_staged += 1
        self.bytes_staged += nbytes
        return True


def _patched_copy_(self, src, non_blocking=False):
    if _stager is not None and _stager.try_copy(self, src):
        return self
    return _orig_copy(self, src, non_blocking)


def _wrap_pwal(model):
    """Drain + pause the stager inside every module-level process_weights_after_loading during the load."""
    wrapped = []
    for m in model.modules():
        f = getattr(m, "process_weights_after_loading", None)
        if f is None or not callable(f) or "process_weights_after_loading" in m.__dict__:
            continue

        def w(*a, __f=f, **k):
            st = _stager
            was = st.active if st is not None else False
            if st is not None:
                st.drain()
                st.active = False
            try:
                return __f(*a, **k)
            finally:
                if st is not None:
                    st.active = was

        object.__setattr__(m, "process_weights_after_loading", w)
        wrapped.append(m)
    return wrapped


def _make_load_weights(orig):
    def load_weights(self, model, model_config, *a, **k):
        import torch

        from vllm.logger import init_logger

        log = init_logger("vllm.dsload")
        global _stager
        t0 = time.perf_counter()
        prev_threads = torch.get_num_threads()
        nthreads = _env_int("DSLOAD_THREADS", 8)
        if nthreads > 0:
            torch.set_num_threads(nthreads)
        stage = os.environ.get("DSLOAD_STAGE", "1") != "0" and torch.cuda.is_available()
        if stage and _stager is None:
            _stager = _Stager(
                _env_int("DSLOAD_SLOTS", 16), _env_int("DSLOAD_SLOT_MB", 16) << 20, _env_int("DSLOAD_MIN_KB", 64) << 10
            )
        st = _stager if stage else None
        wrapped = _wrap_pwal(model)
        if st is not None:
            st.owner, st.active = threading.get_ident(), True
            st.n_staged = st.n_fallback = st.bytes_staged = 0
            torch.Tensor.copy_ = _patched_copy_
        try:
            return orig(self, model, model_config, *a, **k)
        finally:
            if st is not None:
                st.drain()
                st.active = False
                torch.Tensor.copy_ = _orig_copy
            for m in wrapped:
                m.__dict__.pop("process_weights_after_loading", None)
            torch.set_num_threads(prev_threads)
            msg = "dsload: load_weights %.1f s with %d torch threads (restored %d)" % (
                time.perf_counter() - t0, nthreads, prev_threads)
            if st is not None:
                msg += ", %d copies (%.1f GiB) pinned-staged, %d large copies fell back" % (
                    st.n_staged, st.bytes_staged / 2**30, st.n_fallback)
            log.info(msg)

    load_weights._dsload = True
    return load_weights


def register():
    global _orig_copy
    if os.environ.get("DSLOAD", "1") == "0":
        return
    import torch

    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    if getattr(DefaultModelLoader.load_weights, "_dsload", False):
        return
    DefaultModelLoader.load_weights = _make_load_weights(DefaultModelLoader.load_weights)
    if _orig_copy is None:
        _orig_copy = torch.Tensor.copy_
