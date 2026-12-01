"""GLM_AR8=1: the decode all-reduce + residual add + RMSNorm (`fused_allreduce_rms_norm` of the deepseek_v32 ROCm
model: every layer's two and the final norm) by our kernel (kernels/allreduce/arn8.py: one launch, two-shot over the
TP ranks, the norm fused, rank-order fp32 sums; above 32 rows the sentinel variant ts3) for 1 .. GLM_AR8_MAX rows
(default 128: c32 with MTP 3) at TP 8; every other call vLLM's.
Graph-timed at TP8 vs what vLLM runs: 4 rows 6.0 vs 9.5 µs (aiter's one-stage fused), 16 rows 7.2 vs 8.5, 64 rows
10.2 vs 11.9 (aiter's custom all-reduce + norm).

The two-shot adds the slice owner's residual: correct because the residual is the same on every TP rank (the previous
all-reduce's output; our prefill SP paths, where it is sharded, don't call this function). The IPC buffers are built at
the first eager call (vLLM's warm-up runs every rank through it together), never inside a graph capture.
"""

import os

_MAX = int(os.environ.get("GLM_AR8_MAX", "128"))   # (256 rows: ts3 ties aiter graph-timed, in situ c64 +0.8 ms)
_QIN = os.environ.get("GLM_AR8_QIN", "1") == "1"   # the input norm also quantizes qkv_a's input (ts3 rows)
_QIN_BIG = os.environ.get("GLM_AR8_QIN_BIG", "1") == "1"   # above GLM_AR8_MAX rows: vLLM's all-reduce, then aiter's
#                                                            add + RMSNorm + 1 x 128 FP8 quant in one launch (was
#                                                            add + norm, then a separate quant in qkv_a)
_FOLD = os.environ.get("GLM_AR8_FOLD", "1") == "1"  # o_proj (<= 16 rows) + this all-reduce + norm in one launch
#                                                     (kernels/allreduce/dgar.py): o_proj defers to the norm call
_fold = {}
_st = {"a": None, "failed": False, "logged": False}
# test: "<rows>:<real>": calls of exactly <rows> rows get NaN in rows >= <real> at the all-reduce input (o_proj's
# input when it is deferred to dgar), as stale padding rows can hold; captured into the graphs
_NANPAD = tuple(int(v) for v in os.environ["GLM_TEST_NAN_PAD"].split(":")) if os.environ.get("GLM_TEST_NAN_PAD") else None


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def fatal(msg):
    """a collective's setup failed on this rank: log it with the traceback and end the process. Raising is
    not enough: the peers may sit in the setup's IPC handle exchange (a CPU-group all_gather), and vLLM's executor
    waits for every worker's reply, so the server would hang at warm-up; a dead worker takes it down in ~10 s"""
    import sys

    _log().error("%s: ending this worker so that vLLM stops the server", msg, exc_info=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def _arn(x):
    if _st["a"] is not None or _st["failed"]:
        return _st["a"]
    import torch

    if torch.cuda.is_current_stream_capturing():
        return None
    from vllm.distributed import get_tp_group

    g = get_tp_group()
    if g.world_size != 8:
        _st["failed"] = True
        _log().info("glm ar8: TP %d (only 8 validated): vLLM's all-reduce + norm", g.world_size)
        return None
    try:
        if os.environ.get("GLM_TEST_SETUP_FAIL") == f"ar8:{g.rank_in_group}":       # test: one rank fails
            raise RuntimeError("GLM_TEST_SETUP_FAIL")
        from .kernels.allreduce import arn8

        _st["a"] = arn8.ARN8(g.rank_in_group, g.cpu_group, g.world_size)
        if _FOLD:
            from .kernels.allreduce import dgar

            _st["dg"] = dgar.DGAR(g.rank_in_group, g.cpu_group)
        _log().info("glm ar8: our all-reduce + RMSNorm for 1-%d rows (rank %d of %d)", _MAX, g.rank_in_group,
                    g.world_size)
    except Exception as e:
        # fatal: ARN8 / DGAR are collective (IPC handles over the CPU group), so a rank that fell back
        # alone would leave its peers on other buffers (or inside the exchange), and a silent fallback on every rank
        # hides a kernel build error
        fatal(f"glm ar8: collective setup failed on TP rank {g.rank_in_group} ({type(e).__name__}: {e}); "
              "GLM_AR8=0 (or GLM_AR8_FOLD=0 for DGAR) runs vLLM's all-reduce + norm")
    return _st["a"]


def fold_ok(M, N, K):
    """o_proj of M rows may defer to the post-attention all-reduce: dgar built (after the first eager call), a pure
    decode step (prefill paths may reduce elsewhere: the deferred GEMV would never run)"""
    if not (_FOLD and _st.get("dg") is not None and _st["dg"].supported(M, N, K)):
        return False
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    md = get_forward_context().attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    if isinstance(md, dict):
        md = next(iter(md.values()), None)
    return md is not None and getattr(md, "num_prefills", 1) == 0


def defer(x, w, ws):
    """o_proj's GEMV deferred: an output buffer the all-reduce + norm call recognizes (dgar computes it there)"""
    import torch

    if "v" in _fold:
        raise RuntimeError("glm ar8 fold: a deferred o_proj was never consumed by its all-reduce")
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    _fold["v"] = (out.data_ptr(), x, w, ws)
    _fold["n"] = _fold.get("n", 0) + 1
    if _fold["n"] & (_fold["n"] - 1) == 0 and _fold["n"] >= 1:
        _log().info("glm ar8 fold: o_proj deferred to dgar %d times (this call %d rows%s)", _fold["n"], x.shape[0],
                    ", in a graph capture" if torch.cuda.is_current_stream_capturing() else "")
    return out


def _qin_big(hidden_states, residual, norm):
    """vLLM's all-reduce, then add + RMSNorm + the quantized rows for qkv_a (aiter's fused_rms_fp8_group_quant: 1 x 128
    groups, amax floor 1e-10 as vLLM's quant); the bf16 normed rows too (the indexer's weights_proj reads them)"""
    from aiter.ops.triton.quant.fused_fp8_quant import fused_rms_fp8_group_quant
    from vllm.distributed import tensor_model_parallel_all_reduce

    from . import glm_declin

    reduced = tensor_model_parallel_all_reduce(hidden_states)
    (xq, xs), out, _, res = fused_rms_fp8_group_quant(reduced, norm.weight, norm.variance_epsilon, res1=residual,
                                                      output_unquantized_inp1=True)
    glm_declin.set_prequant(out, out.shape[0], xq, xs)
    return out, res


def install():
    import torch
    from vllm.models.deepseek_v32.amd import model as m

    orig = m.fused_allreduce_rms_norm
    if getattr(orig, "_glm_ar8", False):
        return

    def fused_allreduce_rms_norm(hidden_states, residual, norm):
        n = hidden_states.shape[0]
        p = _fold.pop("v", None)
        if p is not None:                                # o_proj deferred to here
            if (p[0] != hidden_states.data_ptr() or hidden_states.shape != (p[1].shape[0], p[2].shape[0])
                    or not residual.is_contiguous() or residual.dtype != torch.bfloat16):
                raise RuntimeError("glm ar8 fold: the all-reduce after a deferred o_proj got another tensor")
            if _NANPAD is not None and n == _NANPAD[0]:
                p[1][_NANPAD[1]:].fill_(float("nan"))
            return _st["dg"](p[1], p[2], p[3], residual, norm.weight, norm.variance_epsilon)
        if _NANPAD is not None and n == _NANPAD[0]:
            hidden_states[_NANPAD[1]:].fill_(float("nan"))
        if (1 <= n <= _MAX and hidden_states.dtype == torch.bfloat16 and hidden_states.shape[-1] == 6144
                and hidden_states.is_contiguous() and residual.is_contiguous()):
            a = _arn(hidden_states)
            if a is not None:
                if _QIN and getattr(norm, "_glm_qkv_in", False):
                    out, res, xq, xs = a(hidden_states, residual, norm.weight, norm.variance_epsilon, q8=True)
                    if xq is not None:
                        from . import glm_declin

                        glm_declin.set_prequant(out, n, xq, xs)
                    return out, res
                return a(hidden_states, residual, norm.weight, norm.variance_epsilon)
        if (_QIN_BIG and n > _MAX and residual is not None and getattr(norm, "_glm_qkv_in", False)
                and hidden_states.dtype == torch.bfloat16 and hidden_states.shape[-1] == 6144
                and residual.is_contiguous()):
            return _qin_big(hidden_states, residual, norm)
        return orig(hidden_states, residual, norm)

    fused_allreduce_rms_norm._glm_ar8 = True
    m.fused_allreduce_rms_norm = fused_allreduce_rms_norm
    # the decoder layers' input norms feed qkv_a (an FP8 block-scale projection): tag them for the quantized output
    cls = m.DeepseekV32DecoderLayer
    init = cls.__init__
    if not getattr(init, "_glm_qin", False):
        def __init__(self, *args, **kwargs):
            init(self, *args, **kwargs)
            ln = getattr(self, "input_layernorm", None)
            if ln is not None:
                ln._glm_qkv_in = True
            op = getattr(getattr(self, "self_attn", None), "o_proj", None)
            if op is not None:                            # its all-reduce + norm follows right after
                op._glm_ar_fold = True

        __init__._glm_qin = True
        cls.__init__ = __init__
