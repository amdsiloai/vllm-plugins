"""SwiGLU (with clamp) + MXFP4 activation quant in one pass (Triton), for the MXFP4 shared-expert MLP (GLM53F_ACTQ).

vLLM runs the activation (`SiluAndMulWithClamp`, a torch-compiled Triton kernel: [M, 2I] bf16 -> [M, I] bf16) and
then the down projection's `dynamic_mxfp4_quant` ([M, I] bf16 -> fp4 + e8m0 scales). This reads gate_up once and
writes the fp4 payload and scales: the same math (fp32 activation rounded to bf16, then aiter's `_mxfp4_quant_op`)
and the same layouts (payload [M, I/2] row-major, scales [M, I/32] column-major as aiter allocates them).
"""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op


@triton.jit
def _actq(g_ptr, q_ptr, s_ptr, M, I, g_stride, q_stride, s_stride_n, limit, BM: tl.constexpr, BN: tl.constexpr,
          CLAMP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    m2 = (rows < M)[:, None]
    go = rows[:, None] * g_stride + cols[None, :]
    gate = tl.load(g_ptr + go, mask=m2, other=0.0).to(tl.float32)
    up = tl.load(g_ptr + go + I, mask=m2, other=0.0).to(tl.float32)
    if CLAMP:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    y = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    q, bs = _mxfp4_quant_op(y, BN, BM, 32)
    qc = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(q_ptr + rows[:, None] * q_stride + qc[None, :], q, mask=m2)
    sc = pid_n * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(s_ptr + rows[:, None] + sc[None, :].to(tl.int64) * s_stride_n, bs, mask=m2)


CFG = {"BM": 16, "BN": 128, "num_warps": 4}         # 1024-16384 rows
CFG_SMALL = {"BM": 8, "BN": 128, "num_warps": 8}    # <= 256 rows


def act_mxfp4(gate_up: torch.Tensor, limit: float | None, cfg=None):
    """gate_up [M, 2I] bf16 -> (x_fp4 [M, I/2] uint8, scales [M, I/32] uint8 column-major)."""
    M, N2 = gate_up.shape
    c = dict(CFG if M > 256 else CFG_SMALL, **(cfg or {}))
    I = N2 // 2
    assert gate_up.stride(1) == 1 and I % c["BN"] == 0
    q = torch.empty(M, I // 2, dtype=torch.uint8, device=gate_up.device)
    s = torch.empty(I // 32, M, dtype=torch.uint8, device=gate_up.device).T
    grid = (triton.cdiv(M, c["BM"]), I // c["BN"])
    _actq[grid](gate_up, q, s, M, I, gate_up.stride(0), q.stride(0), s.stride(1),
                float(limit) if limit is not None else 0.0, BM=c["BM"], BN=c["BN"], CLAMP=limit is not None,
                num_warps=c["num_warps"])
    return q, s


@triton.jit
def _act(g_ptr, y_ptr, M, I, g_stride, y_stride, limit, BM: tl.constexpr, BN: tl.constexpr, CLAMP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    m2 = (rows < M)[:, None]
    go = rows[:, None] * g_stride + cols[None, :]
    gate = tl.load(g_ptr + go, mask=m2, other=0.0).to(tl.float32)
    up = tl.load(g_ptr + go + I, mask=m2, other=0.0).to(tl.float32)
    if CLAMP:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    y = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
    tl.store(y_ptr + rows[:, None] * y_stride + cols[None, :], y, mask=m2)


CFG_ACT = {"BM": 16, "BN": 256, "num_warps": 4}


def act_bf16(gate_up: torch.Tensor, limit: float | None, cfg=None):
    """gate_up [M, 2I] bf16 -> SwiGLU(-with-clamp) [M, I] bf16 (fp32 math, one rounding)."""
    M, N2 = gate_up.shape
    c = dict(CFG_ACT, **(cfg or {}))
    I = N2 // 2
    assert gate_up.stride(1) == 1 and I % c["BN"] == 0
    y = torch.empty(M, I, dtype=torch.bfloat16, device=gate_up.device)
    grid = (triton.cdiv(M, c["BM"]), I // c["BN"])
    _act[grid](gate_up, y, M, I, gate_up.stride(0), y.stride(0), float(limit) if limit is not None else 0.0,
               BM=c["BM"], BN=c["BN"], CLAMP=limit is not None, num_warps=c["num_warps"])
    return y


@triton.jit
def _expand(x_ptr, y_ptr, M, x_stride, H: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = tl.program_id(1) * BH + tl.arange(0, BH)
    m2 = (rows < M)[:, None]
    v = tl.load(x_ptr + rows[:, None] * x_stride + cols[None, :], mask=m2)
    yo = rows[:, None] * (N * H) + cols[None, :]
    for i in tl.static_range(N):
        tl.store(y_ptr + yo + i * H, v, mask=m2)


def hc_expand(x: torch.Tensor, n: int, BM: int = 2, BH: int = 2048, num_warps: int = 8) -> torch.Tensor:
    """[M, H] -> [M, n, H] contiguous by replication (bitwise as vLLM's expand().contiguous())."""
    M, H = x.shape
    assert x.stride(1) == 1 and H % BH == 0
    y = torch.empty(M, n, H, dtype=x.dtype, device=x.device)
    _expand[(triton.cdiv(M, BM), H // BH)](x, y, M, x.stride(0), H=H, N=n, BM=BM, BH=BH, num_warps=num_warps)
    return y
