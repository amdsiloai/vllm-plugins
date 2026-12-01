"""GLM_DEC_MOE=1: the decode MoE by our kernels (kernels/moe/dmoe.py + kernels/moe/dprep.py): router GEMM,
sigmoid + bias top-8 + the shared expert, MXFP8 activations x vLLM's MXFP4 expert weights (in place), the rank's
partial sum, in place of `DeepseekV2MoE.forward` (vLLM's router GEMM, aiter's top-k, sort / quant and expert
GEMMs) for <= GLM_DEC_MOE_MAX rows (default 32). Three launches, graph-capturable (the expert count stays on the GPU).
GLM_DEC_MOE_FUSED=1 (default): <= 16 rows run as one persistent launch (kernels/moe/dmf.py: prep, gate / up and down
behind two grid barriers; bitwise the three launches' result), on devices with 256 CUs (every CTA resident).
GLM_DEC_MOE_AUX=1 (default): GLM_DEC_MOE_MAX < rows <= 128 (c8-c32 with MTP 3) keep aiter's a4w4 expert stages but
get our routing + sort in one launch (kernels/moe/dsp.py: router GEMM, top-8, aiter's aux sort layout, the output
zeroed) in place of vLLM's router GEMM, aiter's top-k and its two sort launches; under graph capture (decode), or
eager without GLM_MOE_GRAPH.
The kernels and each layer's setup are made at the first call outside a graph capture (the profile run).

Conditions (else vLLM's): TP layout (no EP, no EPLB, no sequence-parallel MoE), the shared expert fused as expert 256
(257 local experts, top 9), GLM's shapes (hidden 6144, intermediate slice 512 at TP4 or 256 at TP8, MXFP4 "sep"
layout), the result not reduced inside the layer (reduce_results False: the all-reduce + norm follows), a bf16
[M, 6144] input. The kernels are built at the first eligible call outside a graph capture.
"""

import os
import sys

_MAX = int(os.environ.get("GLM_DEC_MOE_MAX", "32"))
_FUSED = os.environ.get("GLM_DEC_MOE_FUSED", "1") == "1"
_fz = {"ok": None, "ws": {}}
_AUX = os.environ.get("GLM_DEC_MOE_AUX", "1") == "1"
_aux = {"ws": {}}
_st = {"ours": 0, "vllm": 0, "ready": False, "warned": set()}
_mod = {}
# GLM_MOE_GRAPH=1 (eager mixed / prefill steps are host-bound, vLLM's + aiter's MoE dispatch ~1.3 ms of Python a
# layer): eager calls of > GLM_DEC_MOE_MAX rows replay a CUDA graph of vLLM's whole forward (router +
# aiter's fused MoE) per (layer, row bucket): rows padded up to the bucket in one shared static input, the result copied
# into one shared static output inside the graph (so every graph's internals are transient: one shared pool, peak ~ one
# graph's), then out to a fresh tensor (the seams read it asynchronously; the next replay reuses the pool). Captured
# lazily at the first use (an eager warm-up first; the stack's mid-MoE hook held off: its callback then runs after the
# MoE, glm_sp._mlp_mid). Every rank sees the same rows here (the TP MoE), so all capture at the same point.
_GRAPH = os.environ.get("GLM_MOE_GRAPH", "0") == "1"
_GMAX = int(os.environ.get("GLM_MOE_GRAPH_MAX", "4096"))   # (large steps don't need them; the 16k graph was
#                                                            captured in the profile run: -3 % KV, and lost the mid-MoE
#                                                            seam overlap: 200k TTFT +5 %)
_BUCKETS = [b for b in (32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192, 10240,
                        12288, 16384) if b <= _GMAX]
_g = {"pool": None, "xs": {}, "out": {}, "fail": set(), "n": 0, "replays": 0}
# (debug): every GLM_MOE_GRAPH_CHECK-th replay also runs vLLM's eager forward on the same rows and logs
# the max |graph - eager| / max |eager| per bucket (a lazily captured graph going stale as the server ages); syncs
_GCHECK = int(os.environ.get("GLM_MOE_GRAPH_CHECK", "0"))
_gc = {"worst": {}, "n": 0}
# (debug): our <= 16-row MoE calls also run vLLM's on the same input; per layer and row the max
# |ours - vLLM's| / max |vLLM's| and both sides' non-finite counts into a device buffer (graph-safe), logged by
# GLM_ERRCHECK's tick; 2: vLLM's result returned (ours still runs); 3: the reference is ours again on the input with
# rows >= GLM_TEST_NAN_PAD's real count zeroed (the padding rows' influence on the real rows, nothing else)
_SHADOW = int(os.environ.get("GLM_DEC_MOE_SHADOW", "0"))
_SH_REAL = int(os.environ["GLM_TEST_NAN_PAD"].split(":")[1]) if os.environ.get("GLM_TEST_NAN_PAD") else 16
_sh = {"buf": None, "slot": {}}


def _shadow(self, x, y, ref):
    import torch

    cap = torch.cuda.is_current_stream_capturing()
    if _sh["buf"] is None and not cap:
        _sh["buf"] = torch.zeros((128, 3, 16), dtype=torch.float32, device=x.device)
    k = id(self)
    if k not in _sh["slot"] and not cap and len(_sh["slot"]) < 128:
        _sh["slot"][k] = len(_sh["slot"])
    if k not in _sh["slot"]:
        return
    M = x.shape[0]
    o, r = y.float(), ref.float()
    d = torch.nan_to_num((o - r).abs().amax(1) / r.abs().amax(1).clamp_min(1e-6), nan=-1.0)
    st = torch.stack((d, (~o.isfinite()).sum(1).float(), (~r.isfinite()).sum(1).float()))
    row = _sh["buf"][_sh["slot"][k], :, :M]
    torch.maximum(row, st, out=row)


def shadow_report(real=16):
    """GLM_DEC_MOE_SHADOW: since the last report (one sync, reset): per layer the max rel diff over rows < real, the
    non-finite counts of rows < real (ours / vLLM's) and the max rel diff over rows >= real"""
    if not _SHADOW or _sh["buf"] is None:
        return None
    b = _sh["buf"][:len(_sh["slot"])].clone().cpu()
    _sh["buf"].zero_()
    if not b.any():
        return None
    rel = b[:, 0, :real].amax(1)
    worst = sorted(range(len(rel)), key=lambda i: -float(rel[i]))[:6]
    return {"rel_real_max": f"{float(rel.max()):.3g}", "rel_real_median": f"{float(rel.median()):.3g}",
            "worst_slots": {i: f"{float(rel[i]):.3g}" for i in worst},
            "nf_real_ours": int(b[:, 1, :real].sum()), "nf_real_vllm": int(b[:, 2, :real].sum()),
            "rel_pad_max": f"{float(b[:, 0, real:].max()):.3g}" if real < 16 else "-"}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def _mods():
    if not _mod:
        from .kernels.moe import dmoe, dprep

        _mod["dmoe"], _mod["dprep"] = dmoe, dprep
    return _mod["dmoe"], _mod["dprep"]


def _count(ours, why=None):
    _st["ours" if ours else "vllm"] += 1
    if why and why not in _st["warned"]:
        _st["warned"].add(why)
        _log().info("glm dec_moe: vLLM's for %s", why)
    n = _st["ours"] + _st["vllm"]
    if n & (n - 1) == 0 and n >= 64:
        _log().info("glm dec_moe: calls ours %d, vLLM's %d", _st["ours"], _st["vllm"])


def _setup(layer):
    """per layer, once: our Moe over the layer's weights, or the reason it can't run"""
    import torch

    dm, _ = _mods()
    ex = layer.experts
    re = getattr(ex, "routed_experts", ex)
    w13 = getattr(re, "w13_weight", None)
    w2 = getattr(re, "w2_weight", None)
    s13 = getattr(re, "w13_weight_scale", None)
    s2 = getattr(re, "w2_weight_scale", None)
    if any(t is None for t in (w13, w2, s13, s2)):
        return "weights"
    if w2.dim() == 3 and w2.shape[2] * 2 in (256, 512) and w2.shape[2] * 2 != dm.I:
        if _st["ready"]:
            return "intermediate slice differs between layers"
        dm.set_inter(int(w2.shape[2]) * 2)                         # TP8: 256 (before any kernel / scratch)
    if (tuple(w13.shape) != (dm.E, 2 * dm.I, dm.H // 2) or tuple(w2.shape) != (dm.E, dm.H, dm.I // 2)
            or tuple(s13.shape) != (dm.E, 2 * dm.I, dm.H // 32) or tuple(s2.shape) != (dm.E, dm.H, dm.I // 32)):
        return "shapes"
    # (the layer's ep_size is the EP group's size, 4 with EP off too: ask the experts)
    if bool(getattr(re, "use_ep", False)) or getattr(re, "expert_map", None) is not None:
        return "ep"
    if getattr(layer, "enable_eplb", False) or layer.is_sequence_parallel:
        return "eplb / sequence parallel"
    if getattr(ex, "reduce_results", False) or getattr(re, "reduce_results", False):
        return "reduce_results"
    if not getattr(layer, "is_fused_shared_expert_enabled", False) or layer.shared_experts is not None:
        return "shared expert not fused"
    wg = layer.gate.weight
    bias = layer.gate.e_score_correction_bias
    if wg.dtype != torch.bfloat16 or tuple(wg.shape) != (256, dm.H) or bias is None:
        return "gate"
    bias32 = bias.detach().float().contiguous()
    m = dm.Moe(w13.view(torch.uint8), w2.view(torch.uint8), s13.view(torch.uint8), s2.view(torch.uint8),
               wg.device, wg.detach().contiguous(), bias32, float(layer.routed_scaling_factor))
    m.raw = (w13, w2, s13, s2)                                     # as vLLM hands them to aiter (the aux path)
    return m


def _fused_setup(dev):
    """GLM_DEC_MOE_FUSED: the persistent kernel needs every one of its 256 CTAs resident (grid barriers)"""
    import torch

    from .kernels.moe import dmf

    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    if ncu != dmf.NCTA:
        _fz["ok"] = False
        _log().warning("glm dec_moe: %d CUs (the fused kernel needs %d): three launches", ncu, dmf.NCTA)
        return
    dmf.kernel(True)
    _fz["ws"][str(dev)] = dmf.Work(dev)
    _fz["ok"] = True
    _log().info("glm dec_moe: %s for <= 16 rows", "fused (one launch)" if _FUSED else
                "three launches (GLM_DEC_MOE_FUSED=0; the fused kernel built for the AUX path's checks only)")


def _aux_forward(m, x):
    """our routing + sort, aiter's a4w4 stages (GLM_DEC_MOE_AUX)"""
    import torch

    from .kernels.moe import dsp

    key = str(x.device)
    if key not in _aux["ws"]:
        _aux["ws"][key] = dsp.Work(x.device)
    ws = _aux["ws"][key]
    out = torch.empty_like(x)
    dsp.route(x, m.wg, m.bias, m.scale, ws, out)
    w13, w2, s13, s2 = m.raw
    return dsp.experts(x, w13, w2, s13, s2, ws, out)


def _graph(self, x, orig):
    """the graph path (GLM_MOE_GRAPH) for x [M, H] bf16, eager: the [M, H] result, or None (vLLM's eager forward)"""
    import torch

    M, H = x.shape
    b = next((b for b in _BUCKETS if b >= M), None)
    if b is None or b in _g["fail"]:
        return None
    dev = x.device
    graphs = self.__dict__.setdefault("_glm_moe_graphs", {})
    ent = graphs.get(b)
    if ent is None:
        key = str(dev)
        if key not in _g["xs"]:
            _g["xs"][key] = torch.zeros((_BUCKETS[-1], H), dtype=x.dtype, device=dev)
            _g["out"][key] = torch.empty((_BUCKETS[-1], H), dtype=x.dtype, device=dev)
        xs, out = _g["xs"][key][:b], _g["out"][key][:b]
        mid = None
        try:
            from . import glm_sp

            mid, glm_sp._mid[0] = glm_sp._mid[0], None
        except ImportError:
            glm_sp = None
        try:
            orig(self, xs)                                   # warm-up (kernel builds, configs) outside the capture
            if _g["pool"] is None:
                _g["pool"] = torch.cuda.graph_pool_handle()
                _g["stream"] = torch.cuda.Stream(dev)
            gr = torch.cuda.CUDAGraph()
            # capture_begin / capture_end, not torch.cuda.graph(): its __enter__ syncs, gc's and empty_cache()s, which
            # returns blocks the SDMA seams may still be reading (copy engines, outside torch's stream tracking) to the
            # driver: a server died with hipErrorLaunchFailure after ~500 graphs captured mid-step. Thread-local error
            # mode: these graphs are captured mid-serving while vLLM's WorkerAsyncOutputCopy thread syncs on the
            # previous step's copy event; global mode would forbid that thread's sync
            cs = _g["stream"]
            cs.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cs):
                gr.capture_begin(pool=_g["pool"], capture_error_mode="thread_local")
                try:
                    out.copy_(orig(self, xs))
                finally:
                    gr.capture_end()
            torch.cuda.current_stream().wait_stream(cs)
        except Exception as e:  # noqa: BLE001 (stay on vLLM's eager forward for this bucket)
            _g["fail"].add(b)
            _log().warning("glm moe graph: capture failed at %d rows, eager for that bucket: %s: %s", b,
                           type(e).__name__, e)
            return None
        finally:
            if glm_sp is not None:
                glm_sp._mid[0] = mid
        ent = graphs[b] = (xs, gr, out)
        _g["n"] += 1
        if _g["n"] & (_g["n"] - 1) == 0:
            _log().info("glm moe graph: %d graphs captured (latest: %d rows for %d); device memory reserved %.2f GiB, "
                        "free %.2f GiB", _g["n"], b, M, torch.cuda.memory_reserved(dev) / 2**30,
                        torch.cuda.mem_get_info(dev)[0] / 2**30)
    xs, gr, out = ent
    xs[:M].copy_(x)
    gr.replay()
    _g["replays"] += 1
    if _GCHECK and _g["replays"] % _GCHECK == 0:
        y = out[:M].clone()
        ref = orig(self, x)
        rel = float((y.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30))
        bad = not torch.isfinite(y).all().item()
        _gc["n"] += 1
        w = _gc["worst"]
        if bad or rel > w.get(b, 0.0):
            w[b] = rel if not bad else float("inf")
        if bad or rel > 0.05 or _gc["n"] & (_gc["n"] - 1) == 0:
            _log().log(30 if bad or rel > 0.05 else 20, "glm moe graph check %d: %d rows (bucket %d, graph %d of %d) "
                       "rel %.3g%s; worst per bucket %s", _gc["n"], M, b, list(graphs).index(b), _g["n"], rel,
                       " NON-FINITE" if bad else "", {k: f"{v:.2g}" for k, v in sorted(w.items())})
        return y
    return out[:M].clone()


def install():
    import torch
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

    orig = DeepseekV2MoE.forward
    if getattr(orig, "_glm", False):
        return

    def forward(self, hidden_states, already_sequence_parallel=False):
        x = hidden_states
        if not torch.cuda.is_current_stream_capturing():
            # outside graph capture (the profile run, eager steps): build the kernels and this layer's setup once
            if "_glm_moe" not in self.__dict__:
                self.__dict__["_glm_moe"] = _setup(self)
            if not _st["ready"] and not isinstance(self.__dict__["_glm_moe"], str):
                dm, dp = _mods()
                for mt in (1, 2):
                    dm._kernel("ug2", mt)
                    dm._kernel("dn", mt)
                    dp.kernel(mt)
                if _FUSED or _AUX:
                    _fused_setup(x.device)
                if _AUX and _fz["ok"]:                             # aiter's stage kernels JIT outside any capture
                    from .kernels.moe import dsp

                    dsp.kernel()
                    m0 = self.__dict__["_glm_moe"]
                    for mw in (32, 64, 128):
                        _aux_forward(m0, torch.zeros(mw, x.shape[1], dtype=torch.bfloat16, device=x.device))
                    torch.cuda.synchronize(x.device)
                _st["ready"] = True
        m = self.__dict__.get("_glm_moe")
        M = x.shape[0] if x.dim() == 2 else -1
        if m is None:
            why = "a capture before the layer's setup"
        elif isinstance(m, str):
            why = m
        elif (_AUX and _fz["ok"] and x.dim() == 2 and _MAX < M <= 128 and x.dtype == torch.bfloat16
              and x.is_contiguous() and not already_sequence_parallel
              and (torch.cuda.is_current_stream_capturing() or not _GRAPH)):
            _count(True)
            return _aux_forward(m, x)
        elif x.dim() != 2 or M == 0 or M > _MAX:
            why = "rows"
        elif x.dtype != torch.bfloat16 or not x.is_contiguous():
            why = "input"
        else:
            why = None
        if why is not None:
            if (_GRAPH and why == "rows" and M > _MAX and not already_sequence_parallel and x.dim() == 2
                    and x.dtype == torch.bfloat16 and not torch.cuda.is_current_stream_capturing()):
                y = _graph(self, x.contiguous(), lambda s, h: orig(s, h, False))
                if y is not None:
                    _count(False, "rows (graph)")
                    return y
            _count(False, why)
            return orig(self, hidden_states, already_sequence_parallel)
        _count(True)
        def ours(xx):
            if _FUSED and _fz["ok"] and M <= 16:            # (_fz["ok"] is also set for GLM_DEC_MOE_AUX's checks:
                #                                             GLM_DEC_MOE_FUSED=0 alone had been a no-op)
                from .kernels.moe import dmf

                return dmf.forward(m, xx, _fz["ws"][str(xx.device)], torch.empty_like(xx))
            return m.forward(xx)

        y = ours(x)
        if _SHADOW and M <= 16:
            if _SHADOW == 3:
                y = y.clone()                            # (m.forward's result may live in a reused buffer)
                xz = x.clone()
                xz[_SH_REAL:] = 0
                ref = ours(xz)
            else:
                ref = orig(self, hidden_states, already_sequence_parallel)
            _shadow(self, x, y, ref)
            return ref if _SHADOW == 2 else y
        return y

    forward._glm = True
    DeepseekV2MoE.forward = forward
