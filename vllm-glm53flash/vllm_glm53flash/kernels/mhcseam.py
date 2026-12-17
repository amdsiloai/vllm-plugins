"""The mHC seam in one launch (mhcseam.hip): built by hipcc at first use as a shared object (cached by source hash),
called by ctypes on torch's current stream.

`seam(x, residual, post, comb, fn, hc_scale, hc_base, norm_weight, eps...)` -> (residual_out, post_mix [n, 4, 1],
comb_mix [n, 4, 4], layer_input [n, H]): the outputs of vLLM's `mhc_fused_post_pre` for H = 4096, 4 streams.
Scratch (partials, the barrier pair) per device, made before graph capture (`prepare`).
"""

import ctypes
import glob
import hashlib
import os
import shutil
import subprocess

from ..asm import BUILD_DIR

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhcseam.hip")
MAX_ROWS = 256                                  # stage B: one token per workgroup
FLAGS = os.environ.get("GLM53F_MHCSEAM_FLAGS", "").split()   # debug -D flags
_S = {}


def _build():
    src = open(SRC).read()
    h = hashlib.sha1((src + " ".join(FLAGS)).encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    so = os.path.join(BUILD_DIR, f"mhcseam-{h}.so")
    if not os.path.exists(so):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{so}.{os.getpid()}"
        r = subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "-std=c++17", "-shared", "-fPIC", *FLAGS, "-o", tmp, SRC],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("mhcseam build failed:\n" + r.stderr[-3000:])
        os.replace(tmp, so)
    return so


def _lib():
    if "lib" not in _S:
        lib = ctypes.CDLL(_build())
        f = lib.mhcseam_launch
        f.restype = ctypes.c_int
        P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        f.argtypes = [P] * 14 + [I, F, F, F, F, F, I, P]
        _S["lib"] = lib
        _S["nc"] = lib.mhcseam_nc()
        _S["ps"] = lib.mhcseam_pstride()
    return _S["lib"]


def prepare(device):
    """Per-device scratch: partials [MAX_ROWS, NC, PSTRIDE] fp32 and the barrier counter pair (zeroed once; the
    kernel re-arms it)."""
    import torch

    key = str(device)
    if key not in _S:
        _lib()
        _S[key] = (torch.empty(MAX_ROWS * _S["nc"] * _S["ps"], dtype=torch.float32, device=device),
                   torch.zeros(64 + 16 * _S["nc"], dtype=torch.int32, device=device))
    return _S[key]


def supported(x, residual, fn, norm_weight) -> bool:
    import torch

    n = x.shape[0] if x.dim() == 2 else -1
    return (1 <= n <= MAX_ROWS and x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16
            and tuple(residual.shape) == (n, 4, 4096) and tuple(x.shape) == (n, 4096) and x.is_contiguous()
            and residual.is_contiguous() and fn.dtype == torch.float32 and tuple(fn.shape) == (24, 16384)
            and fn.is_contiguous() and norm_weight is not None and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous())


def seam(x, residual, post, comb, fn, hc_scale, hc_base, norm_weight, rms_eps, pre_eps, sk_eps, post_mult, norm_eps,
         sk_repeat):
    import torch

    n = x.shape[0]
    lib = _lib()
    part, bar = prepare(x.device)
    post = post.reshape(n, 4)
    comb = comb.reshape(n, 4, 4)
    if post.dtype != torch.float32 or not post.is_contiguous():
        post = post.float().contiguous()
    if comb.dtype != torch.float32 or not comb.is_contiguous():
        comb = comb.float().contiguous()
    res_out = torch.empty_like(residual)
    post_out = torch.empty(n, 4, 1, dtype=torch.float32, device=x.device)
    comb_out = torch.empty(n, 4, 4, dtype=torch.float32, device=x.device)
    out = torch.empty(n, 4096, dtype=torch.bfloat16, device=x.device)
    rc = lib.mhcseam_launch(x.data_ptr(), residual.data_ptr(), post.data_ptr(), comb.data_ptr(), fn.data_ptr(),
                            hc_scale.data_ptr(), hc_base.data_ptr(), norm_weight.data_ptr(), res_out.data_ptr(),
                            post_out.data_ptr(), comb_out.data_ptr(), out.data_ptr(), part.data_ptr(), bar.data_ptr(),
                            n, float(rms_eps), float(pre_eps), float(sk_eps), float(post_mult), float(norm_eps),
                            int(sk_repeat), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"mhcseam launch failed: {rc}")
    return res_out, post_out, comb_out, out
