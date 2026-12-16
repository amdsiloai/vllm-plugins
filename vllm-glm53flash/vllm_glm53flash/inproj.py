"""GLM53F_INPROJ=1: the KDA input projection of GLM-5.3-Flash (`in_proj_qkvbfg_a`: q, k, v, b, f_a, g_a merged, bf16
[N 12576, K 4096] per TP2 rank) by our gfx950 kernels:

- prefill-size row counts: GEMM v5 (persistent 256 x 320 tiles; kernels/gemm_v5.py), rows padded to 1024;
- decode-size row counts: GEMM D2 (split-K over CU pairs; kernels/gemm_d2.py), rows padded to 128;
- anything else, or a shape we don't build for: vLLM's path.

Both kernels take x and w tile-major (16-row x 32-K tiles of 1 KB): w is re-laid once per layer at its first call
(a padded copy next to vLLM's weight, which the fallback keeps using), x is re-laid per call into one shared buffer
(rows past M are left as they are: an output row depends only on its own x row, and rows past M are not stored).
Output rows are written straight into y [M, N].

Which row counts go where: D2 for GLM53F_D2_MIN..GLM53F_D2_MAX rows (default 96..128; vLLM's skinny GEMM below 96),
v5 from GLM53F_V5_MIN rows (default off, as the x re-layout is a pass of its own; with GLM53F_XTM=1, where the mHC
norm in front writes x tile-major, 6000).
"""

import math
import os

D2_MIN = int(os.environ.get("GLM53F_D2_MIN", "96"))
D2_MAX = int(os.environ.get("GLM53F_D2_MAX", "128"))
XTM = os.environ.get("GLM53F_XTM", "0") == "1"
# v5 from 6000 rows when the mHC norm writes x tile-major, else off
V5_MIN = int(os.environ.get("GLM53F_V5_MIN", "6000" if XTM else str(1 << 30)))
MAX_ROWS = int(os.environ.get("GLM53F_MAX_ROWS", "8192"))
BM, BN, GM = 256, 320, 4
MP_V5 = BM * GM                                 # v5 needs whole groups of GM row tiles

_kern = {}                                      # (N, K) -> (v5 Kernel, v5 cfg, d2 Kernel, d2 cfg, ws, cnt)
_xbuf = {}                                      # (K, device) -> tile-major x buffer [MAX_ROWS rounded, K]


def _kernels(N, K):
    if (N, K) not in _kern:
        import torch

        from .asm import Kernel
        from .kernels import gemm_d2, gemm_v5

        c5 = gemm_v5.gemm_source(N, K, BM=BM, BN=BN, GM=GM)
        k5 = Kernel(c5["name"], c5["src"], gemm_v5.KA)
        try:                                    # D2's design needs a wave per w block: not every N fits
            c2 = gemm_d2.gemm_source(N, K, M=128)
            k2 = Kernel(c2["name"], c2["src"], gemm_d2.KA)
            ws = torch.full((c2["ws_bytes"] // 4,), 0x7fbadbad, dtype=torch.int32, device="cuda")
            cnt = torch.zeros(c2["cnt"], dtype=torch.int32, device="cuda")
        except AssertionError:
            c2 = k2 = ws = cnt = None
        _kern[(N, K)] = (k5, c5, k2, c2, ws, cnt)
    return _kern[(N, K)]


def supported(weight) -> bool:
    import torch

    N, K = weight.shape
    return (weight.dtype == torch.bfloat16 and weight.is_contiguous() and K % 256 == 0 and N % 32 == 0
            and weight.is_cuda)


def route(M: int) -> str | None:
    if D2_MIN <= M <= min(D2_MAX, 128):
        return "d2"
    if V5_MIN <= M <= MAX_ROWS:
        return "v5"
    return None


def _xt(x, rows):
    """x [M, K] bf16 row-major -> the shared tile-major buffer's first `rows` rows (rows >= M left as they are)."""
    M, K = x.shape
    xt_buffer(K, x.device, M, "v5")
    buf = _xbuf[(K, x.device)]
    t = buf.view(-1, K // 32, 4, 16, 8)         # [row block, K step, K group, row, 8]
    m16 = M // 16 * 16
    if m16:
        t[:m16 // 16].copy_(x[:m16].view(m16 // 16, 16, K // 32, 4, 8).permute(0, 2, 3, 1, 4))
    if M > m16:
        r = M - m16
        t[m16 // 16, :, :, :r].copy_(x[m16:].view(r, K // 32, 4, 8).permute(1, 2, 0, 3))
    return buf[:rows]


def xt_rows(M: int, path: str) -> int:
    return 128 if path == "d2" else -(-M // MP_V5) * MP_V5


def xt_buffer(K, device, M, path):
    """The shared tile-major x buffer, sized for `path` (GLM53F_XTM: the mHC norm writes into it)."""
    import torch

    key = (K, device)
    if key not in _xbuf:
        _xbuf[key] = torch.empty(-(-MAX_ROWS // MP_V5) * MP_V5, K, dtype=torch.bfloat16, device=device)
    return _xbuf[key][:xt_rows(M, path)]


def back(xt, M):
    """tile-major -> row-major [M, K] (checks)"""
    K = xt.shape[1]
    return xt.view(-1, K // 32, 4, 16, 8).permute(0, 3, 1, 2, 4).reshape(-1, K)[:M]


class InProj:
    def __init__(self, weight):
        import torch

        from .kernels._common import shuffle

        self.N, self.K = weight.shape
        Np = -(-self.N // BN) * BN
        wp = torch.zeros(Np, self.K, dtype=weight.dtype, device=weight.device)
        wp[:self.N] = weight
        self.wt = shuffle(wp, 32)
        del wp
        self.k = _kernels(self.N, self.K)
        self.ntn = Np // BN
        self.paths = {"v5"} | ({"d2"} if self.k[2] is not None else set())

    def __call__(self, x, path, xt=None, out=None):
        """y = x @ w.T for x [M, K]; `xt`: x already tile-major (rows padded to 128 for d2, to MP_V5 for v5;
        then x is only read for its shape); `out`: a contiguous [M, N] bf16 tensor to write y into."""
        import torch

        M = x.shape[0]
        y = torch.empty(M, self.N, dtype=torch.bfloat16, device=x.device) if out is None else out
        k5, c5, k2, c2, ws, cnt = self.k
        if path == "d2":
            xt = _xt(x, 128) if xt is None else xt
            k2(c2["CTAS"], 64 * c2["waves"], w=self.wt, x=xt, y=y, M=M, N=self.N, ws=ws, cnt=cnt, clk=0)
        else:
            Mp = -(-M // MP_V5) * MP_V5
            xt = _xt(x, Mp) if xt is None else xt
            tiles = Mp // BM * self.ntn
            k5(c5["CTAS"], 64 * c5["waves"], w=self.wt, x=xt, y=y, M=M, N=self.N, tiles=tiles,
               per=math.ceil(tiles / 8), clk=0)
        return y
