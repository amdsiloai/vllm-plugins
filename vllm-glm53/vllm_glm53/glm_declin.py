"""GLM_DEC_LIN=1: the decode FP8 linears by our GEMV (kernels/linear/dgemv.py): vLLM's
`AiterFp8BlockScaledMMKernel.apply_weights` (dynamic 1 x 128 activation quant + aiter's gemm_a8w8_blockscale) with
our kernels in place of the GEMM for small row counts (GLM_DEC_LIN_MAX, default 64): the GEMV up to 16 rows, the
split-K kernel (kernels/linear/dska.py) for 17-64 rows and for K 6144 (qkv_a), with vLLM's activation quant folded
into both (GLM_DEC_LIN_FUSED=1, default; aiter's formula: bitwise equal to vLLM's quant + GEMM where the GEMM sums in
the same order). Everything else (prefill, bias, shapes we don't handle, the B-preshuffle / Triton GEMM
configurations) stays on vLLM's path. Class-level, so FULL decode graphs capture it; glm_fast's
per-layer wrapper (installed at the first prefill step, after capture) sits on top for eager steps.
"""

import os
import sys

_MAX = int(os.environ.get("GLM_DEC_LIN_MAX", "64"))
_SK = os.environ.get("GLM_DEC_LIN_SK", "1") == "1"         # the split-K kernel (kernels/linear/dska.py) for
#                                                             17-64 rows and K 6144 (qkv_a) at any row count
_FUSED = os.environ.get("GLM_DEC_LIN_FUSED", "1") == "1"    # the activation quant inside the GEMV (one launch less)
_DPG = os.environ.get("GLM_DEC_LIN_DPG", "1") == "1"     # the no-split-K GEMM (kernels/linear/dpg.py)
_DPG8 = os.environ.get("GLM_DEC_LIN_DPG8", "1") == "1"   # 65-512 rows, pre-quantized x (dpg.gemm) instead of CK
_DPG8_MAX = 512                                          # (above dpg's rows: CK on the pre-quantized rows)
_REUSE = os.environ.get("GLM_DEC_LIN_REUSE", "1") == "1"   # quantized rows offered to the next projection
_WIDE = int(os.environ.get("GLM_DEC_LIN_WIDE", "8192"))     # from this N one quant launch + dpg8 beats the in-kernel quant
#                                                             (16384 x 2048 at 33-64 rows: 13-14.3 vs 17.2-17.4 µs)
_DPG_MIN = int(os.environ.get("GLM_DEC_LIN_DPG_MIN", "33"))  # its lowest row count (no gain at 4-32 rows)
_DBM = os.environ.get("GLM_DEC_LIN_DBM", "1") == "1"     # the wide pre-quantized shapes (QREP's q_b over 64 heads) at
#                                                          65-512 rows by kernels/linear/dbm.py (all rows a CTA)
_K6_SK = os.environ.get("GLM_DEC_LIN_K6_SK", "1") == "1"   # qkv_a (K 6144) by dska at <= 16 rows too (0: the GEMV)
# (debug): our <= 16-row calls also run vLLM's path; per shape and row the max |ours - vLLM's| / max |vLLM's|
# into a device buffer (graph-safe), with the non-finite counts of ours / vLLM's / x and x's finite amax, logged by
# GLM_ERRCHECK's tick; 2: vLLM's result returned (ours still runs)
_SHADOW = int(os.environ.get("GLM_DEC_LIN_SHADOW", "0"))
_sh = {"buf": None, "slot": {}}
_st = {"ours": 0, "vllm": 0}
_mod = {}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def _dgemv():
    if not _mod:
        from .kernels.linear import dgemv, dska

        _mod["dgemv"], _mod["dska"] = dgemv, dska
    return _mod["dgemv"]


def _dbm():
    if "dbm" not in _mod:
        from .kernels.linear import dbm

        _mod["dbm"] = dbm
    return _mod["dbm"]


def _dbm_ok(M, N, K):
    """dbm for this call: the wide shapes (>= 192 CTAs of 64 columns) above 64 rows, its kernels built"""
    if not _DBM or M <= 64 or N < 12288:
        return False
    d = _dbm()
    return d.supported(M, N, K) and d.ready(M, N, K)


def _dpg():
    if "dpg" not in _mod:
        from .kernels.linear import dpg

        _mod["dpg"] = dpg
    return _mod["dpg"]


_dpg_done = set()
_CBQ_CHECK = int(os.environ.get("GLM_DCP_CBQ_CHECK", "0"))   # eager calls checked against vLLM's quant
_CBQ_CHECK_K = tuple(int(v) for v in os.environ.get("GLM_DCP_CBQ_CHECK_K", "2048,6144").split(","))
_pre = {}                     # one-shot: the combine's quantized rows (glm_dcp) for the next projection


def set_prequant(x, n, q, s):
    """x [n, K] bf16 (o_proj's input as the combine wrote it) also exists as q fp8 [n, K] + s f32 [n, K / 128] (vLLM's
    quant rule): the next FP8 projection call takes them instead of quantizing x, if it is that call's input"""
    _pre["v"] = (x.data_ptr(), n, q, s)


def _dpg_prepare(self, layer):
    """dpg's kernels for this weight's shape at every row count, on its first eager call whatever the rows (the
    decode graphs of 33-256 rows are captured without an eager call of their size: built lazily there, the captured
    graphs fell back to dska / CK)"""
    import torch

    p = self._get_layer_params(layer)
    w = p.weight
    if w.dim() != 2 or w.dtype != torch.float8_e4m3fn:
        return
    key = tuple(w.shape)
    if key in _dpg_done:
        return
    _dpg_done.add(key)
    N, K = w.shape[0], w.shape[1]
    dp = _dpg()
    if not dp.supported(1, N, K):
        return
    if _DPG:
        dp.prepare(N, K)
    if _DPG8:
        dp.prepare(N, K, True)
    if _DBM and N >= 12288 and _dbm().supported(65, N, K):
        _dbm().prepare(N, K, (65, _DPG8_MAX))
    _log().info("glm dec_lin: dpg kernels for %d x %d built", N, K)


def _count(ours):
    _st["last"] = ours
    _st["ours" if ours else "vllm"] += 1
    n = _st["ours"] + _st["vllm"]
    if n & (n - 1) == 0 and n >= 64:
        _log().info("glm dec_lin: calls ours %d, vLLM's %d", _st["ours"], _st["vllm"])


def install():
    import torch
    from vllm.model_executor.kernels.linear.scaled_mm.aiter import AiterFp8BlockScaledMMKernel as K

    orig = K.apply_weights
    if getattr(orig, "_glm", False):
        return
    dg = _dgemv()

    def apply_weights(self, layer, x, bias=None, **kwargs):
        pre = _pre.pop("v", None)            # one-shot: every call consumes it (a stale entry must never outlive the
        #                                      call it was meant for: the allocator reuses its tensor's address)
        x2 = x.view(-1, x.shape[-1]) if x.is_contiguous() else None
        if (_DPG or _DPG8) and not torch.cuda.is_current_stream_capturing():
            _dpg_prepare(self, layer)
        if (x2 is None or bias is not None or kwargs or x2.shape[0] > (_DPG8_MAX if _DPG8 else _MAX) or self.use_triton
                or self.use_bpreshuffle
                or not self.apply_input_quant or self.config.out_dtype != torch.bfloat16):
            _count(False)
            return orig(self, layer, x, bias, **kwargs)
        p = self._get_layer_params(layer)
        w, ws = p.weight, p.block_scale
        M, Kd = x2.shape
        if (getattr(layer, "_glm_ar_fold", False) and pre is None and x2.dtype == torch.bfloat16
                and p.input_scale is None and p.input_scale_ub is None and ws.dtype == torch.float32
                and w.dtype == torch.float8_e4m3fn and w.stride(1) == 1 and ws.is_contiguous()):
            from . import glm_ar

            if glm_ar.fold_ok(M, w.shape[0], Kd):       # computed by dgar in the all-reduce call
                _count(True)
                _st["last"] = "fold"
                return glm_ar.defer(x2, w, ws).view(*x.shape[:-1], w.shape[0])
        if (p.input_scale is not None or p.input_scale_ub is not None or ws.dtype != torch.float32
                or w.dtype != torch.float8_e4m3fn or w.stride(1) != 1 or not ws.is_contiguous()):
            _count(False)
            return orig(self, layer, x, bias, **kwargs)
        N = w.shape[0]
        if (pre is not None and pre[0] == x2.data_ptr() and pre[1] == M and x2.stride(1) == 1
                and tuple(pre[2].shape) == (M, Kd) and tuple(pre[3].shape) == (M, Kd // 128)):
            q, s = pre[2], pre[3]
            if (_CBQ_CHECK and _st.get("cbq", 0) < _CBQ_CHECK and not torch.cuda.is_current_stream_capturing()
                    and Kd in _CBQ_CHECK_K):
                _st["cbq"] = _st.get("cbq", 0) + 1
                q2, s2 = self.quant_fp8(x2, None, None, use_triton=self.use_triton)
                _log().info("glm dec_lin: pre-quantized input %d x %d: fp8 equal %.4f, scales equal %.4f, "
                            "max scale rel diff %.2e", M, Kd, (q.view(torch.uint8) == q2.view(torch.uint8)).float().mean(),
                            (s == s2).float().mean(), ((s - s2).abs() / s2.abs().clamp_min(1e-30)).max())
                bad = (s != s2)
                _log().info("glm dec_lin: scale mismatch by block column %s, by row (first 16) %s; row 0 ours %s "
                            "vLLM's %s", [round(v, 2) for v in bad.float().mean(0).tolist()],
                            [round(v, 2) for v in bad.float().mean(1)[:16].tolist()],
                            [f"{v:.3g}" for v in s[0].tolist()], [f"{v:.3g}" for v in s2[0].tolist()])
            dp = _dpg()
            if _dbm_ok(M, N, Kd):
                out = _dbm().gemm(q, w, s, ws)
            elif (_DPG8 and dp.supported(M, N, Kd) and dp.preferred(M, N, Kd) and dp.ready(M, N, Kd, True)):
                out = dp.gemm(q, w, s, ws)
            else:
                out = self.apply_block_scaled_mm(A=q, B=w, As=s, Bs=ws)
            if _REUSE and N >= _WIDE:
                # the wide q_b's input (the norm-rope's quantized q_c, alive through the attention block): offered
                # again to the indexer's wq_b, as the wide branch below does
                _pre["v"] = pre
            _count(True)
            return out.view(*x.shape[:-1], N)
        dp = _dpg()
        wide = _DPG and M >= _DPG_MIN and N >= _WIDE
        if (M > _MAX or wide) and x2.stride(1) == 1:
            # 65-256 rows, and the wide shapes (QREP's q_b over 64 heads) from 33: vLLM's activation
            # quant, then our GEMM on the fp8 rows where preferred, else aiter's (CK) on them; the quantized rows are
            # offered to the next projection (q_b's q_c -> the indexer's wq_b)
            q, s = self.quant_fp8(x2, None, None, use_triton=self.use_triton)
            if s.dim() != 2 or s.stride(1) != 1 or tuple(s.shape) != (M, Kd // 128) or q.stride(1) != 1:
                _count(False)
                return orig(self, layer, x, bias, **kwargs)
            if _dbm_ok(M, N, Kd):
                out = _dbm().gemm(q, w, s, ws)
            elif _DPG8 and dp.supported(M, N, Kd) and dp.preferred(M, N, Kd) and dp.ready(M, N, Kd, True):
                out = dp.gemm(q, w, s, ws)
            else:
                out = self.apply_block_scaled_mm(A=q, B=w, As=s, Bs=ws)
            if _REUSE:
                _pre["v"] = (x2.data_ptr(), M, q, s)
            _count(True)
            return out.view(*x.shape[:-1], N)
        if _DPG and _FUSED and x2.dtype == torch.bfloat16 and x2.stride(1) == 1 and M >= _DPG_MIN:
            if dp.supported(M, N, Kd):
                if not torch.cuda.is_current_stream_capturing() and not dp.ready(M, N, Kd):
                    dp.prepare(N, Kd)                           # every row count's kernels, outside graph capture
                if dp.ready(M, N, Kd):
                    out = dp.gemm_q(x2, w, ws)
                    _count(True)
                    return out.view(*x.shape[:-1], N)
        if _SK and _FUSED and x2.dtype == torch.bfloat16 and x2.stride(1) == 1:
            dk = _mod["dska"]
            if not torch.cuda.is_current_stream_capturing() and dk.supported(1, N, Kd) and not dk.ready(M, N, Kd, x.device):
                dk.prepare(N, Kd, x.device)                     # kernels + buffers outside graph capture (the profile run)
            if (dk.supported(M, N, Kd) and dk.ready(M, N, Kd, x.device)
                    and (M > 16 or (Kd >= 6144 and _K6_SK) or not dg.supported_q(M, N, Kd))):
                out = dk.gemm_q(x2, w, ws)
                _count(True)
                return out.view(*x.shape[:-1], N)
        if M > 16 or not dg.supported(M, N, Kd):
            _count(False)
            return orig(self, layer, x, bias, **kwargs)
        if _FUSED and x2.dtype == torch.bfloat16 and dg.supported_q(M, w.shape[0], Kd):
            out = dg.gemm_q(x2, w, ws)
            _count(True)
            return out.view(*x.shape[:-1], w.shape[0])
        q, s = self.quant_fp8(x2, None, None, use_triton=self.use_triton)
        if s.dim() != 2 or s.stride(1) != 1 or tuple(s.shape) != (M, Kd // 128) or not q.is_contiguous():
            _count(False)
            return orig(self, layer, x, bias, **kwargs)
        out = dg.gemm(q, w, s, ws)
        _count(True)
        return out.view(*x.shape[:-1], w.shape[0])

    if _SHADOW:
        ours_fn = apply_weights

        def apply_weights(self, layer, x, bias=None, **kwargs):
            out = ours_fn(self, layer, x, bias, **kwargs)
            M = x.numel() // x.shape[-1]
            if _st.get("last") is not True or M > 16:
                return out
            key = (out.shape[-1], x.shape[-1])
            cap = torch.cuda.is_current_stream_capturing()
            if _sh["buf"] is None and not cap:
                _sh["buf"] = torch.zeros((32, 5, 16), dtype=torch.float32, device=x.device)
            if key not in _sh["slot"] and not cap and len(_sh["slot"]) < 32:
                _sh["slot"][key] = len(_sh["slot"])
            if key not in _sh["slot"]:
                return out
            ref = orig(self, layer, x, bias, **kwargs).view(M, -1).float()
            o, xf = out.view(M, -1).float(), x.reshape(M, -1).float()
            d = torch.nan_to_num((o - ref).abs().amax(1) / ref.abs().amax(1).clamp_min(1e-6), nan=-1.0)
            st = torch.stack((d, (~o.isfinite()).sum(1).float(), (~ref.isfinite()).sum(1).float(),
                              (~xf.isfinite()).sum(1).float(), torch.where(xf.isfinite(), xf.abs(), 0).amax(1)))
            row = _sh["buf"][_sh["slot"][key], :, :M]
            torch.maximum(row, st, out=row)
            return ref.to(out.dtype).view(out.shape) if _SHADOW == 2 else out

    apply_weights._glm = True
    K.apply_weights = apply_weights
    _log().info("glm dec_lin: hook installed (GEMV for <= %d rows)", _MAX)


def shadow_report():
    """GLM_DEC_LIN_SHADOW: the per-shape, per-row max relative differences since the last report (one sync), reset"""
    if not _SHADOW or _sh["buf"] is None:
        return None
    b = _sh["buf"].clone().cpu()
    _sh["buf"].zero_()
    nm = ("rel", "nf_ours", "nf_vllm", "nf_x", "amax_x")    # rel -1: NaN (non-finite on one side)
    return {f"{n}x{k}": {m: [f"{v:.2g}" for v in b[i, j].tolist()] for j, m in enumerate(nm)}
            for (n, k), i in _sh["slot"].items() if b[i].any()}


# ---------------------------------------------------------------------------------------------------------------
# GLM_DEC_BMM=1: the MLA absorption matmuls of decode (<= GLM_DEC_BMM_MAX rows, default 128: two token groups above
# 32) by kernels/linear/dbmm.py: W_UK on vLLM's bf16 W_UK_T (bitwise equal to its torch.bmm), W_UV from kv_b_proj's
# FP8 rows (exact dequant, bf16 activations: closer to the exact product than vLLM's bf16-rounded W_UV). Class-level
# wrappers of DeepseekV32MLAAttention's _compute_ql_nope / _compute_uv_out; vLLM's for the FP8 / FP4 bmm modes, more
# rows or unexpected weights.
_BMM_MAX = min(256, int(os.environ.get("GLM_DEC_BMM_MAX", "128")))
_bst = {"ours": 0, "vllm": 0}


def _dbmm():
    if "dbmm" not in _mod:
        from .kernels.linear import dbmm

        _mod["dbmm"] = dbmm
    return _mod["dbmm"]


def _bcount(ours):
    _bst["ours" if ours else "vllm"] += 1
    n = _bst["ours"] + _bst["vllm"]
    if n & (n - 1) == 0 and n >= 64:
        _log().info("glm dec_bmm: calls ours %d, vLLM's %d", _bst["ours"], _bst["vllm"])


def _uv_weights(attn):
    import torch

    kv = getattr(attn, "kv_b_proj", None)
    w = getattr(kv, "weight", None)
    ws = getattr(kv, "weight_scale", None)
    if ws is None:
        ws = getattr(kv, "weight_scale_inv", None)
    if (w is None or ws is None or w.dtype != torch.float8_e4m3fn or ws.dtype != torch.float32 or w.stride(1) != 1
            or tuple(w.shape) != (attn.num_local_heads * 448, 512) or ws.dim() != 2 or ws.shape[1] != 4
            or ws.stride(1) != 1):
        return None
    return w, ws


def install_bmm():
    from vllm.models.deepseek_v32.amd import rocm

    cls = rocm.DeepseekV32MLAAttention
    orig_ql, orig_uv = cls._compute_ql_nope, cls._compute_uv_out
    if getattr(orig_ql, "_glm", False):
        return
    db = _dbmm()

    def ok_mode(self):
        return (not self.is_aiter_triton_fp4_bmm_enabled and not self.is_aiter_triton_fp8_bmm_enabled
                and self.qk_nope_head_dim == 192 and self.qk_rope_head_dim == 64 and self.kv_lora_rank == 512
                and self.v_head_dim == 256)

    def _compute_ql_nope(self, q_c):
        w = getattr(self, "W_UK_T", None)
        if (q_c.shape[0] > _BMM_MAX or q_c.shape[0] == 0 or not ok_mode(self) or w is None
                or w.permute(2, 0, 1).stride(2) != 1):
            _bcount(False)
            return orig_ql(self, q_c)
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        ql = db.uk(q, w).transpose(0, 1)
        _bcount(True)
        return ql, q[..., self.qk_nope_head_dim:]

    def _compute_uv_out(self, attn_out, output, num_actual):
        wts = _uv_weights(self) if ok_mode(self) else None
        nh, L = self.num_local_heads, self.kv_lora_rank
        x = None
        if attn_out.dim() == 3 and attn_out.shape[1] >= nh and attn_out.shape[2] == L and attn_out.stride(2) == 1:
            x = attn_out[:num_actual, :nh]                      # (TP8: heads padded to 16, a strided view)
        elif attn_out.is_contiguous():
            x = attn_out.view(num_actual, nh, L)
        if num_actual > _BMM_MAX or num_actual == 0 or wts is None or x is None:
            if "uv" not in _bst and 0 < num_actual <= _BMM_MAX:
                _bst["uv"] = 1
                _log().info("glm dec_bmm: W_UV on vLLM's: rows %d, weights %s, attn_out %s %s", num_actual,
                            wts is not None, tuple(attn_out.shape), tuple(attn_out.stride()))
            _bcount(False)
            return orig_uv(self, attn_out, output, num_actual)
        out_view = output[:num_actual].view(num_actual, self.num_local_heads, self.v_head_dim)
        db.uv(x, wts[0], wts[1], out_view)
        _bcount(True)

    _compute_ql_nope._glm = True
    cls._compute_ql_nope = _compute_ql_nope
    cls._compute_uv_out = _compute_uv_out
    _log().info("glm dec_bmm: hooks installed (W_UK / W_UV for <= %d rows)", _BMM_MAX)
