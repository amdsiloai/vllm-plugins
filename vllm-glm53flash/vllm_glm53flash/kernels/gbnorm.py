"""GLM's KDA output gate projection (g_b_proj, [T, 128] -> [T, 64 x 128], bf16, no bias) fused into the output norm
(FusedRMSNormGated, sigmoid gate, head dim 128) by our HIP kernel (gbnorm.hip): x = rms_norm(x) * w * sigmoid(bf16(g_a @
W^T)) in place, the g tensor never written. Built with hipcc at first use (cached by source hash), launched by
hipModuleLaunchKernel."""

import ctypes
import glob
import hashlib
import os
import shutil
import struct
import subprocess

from ..asm import BUILD_DIR, _check, hip

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gbnorm.hip")
NS, WPE = 2, 4      # 16-token subtiles per iteration, waves per SIMD
FLAGS = [f"-DNS={NS}", f"-DWPE={WPE}", "-DALDS", "-DWPE_G=4", "-DXNT"]   # ALDS: g_a rows through LDS; XNT: x / y nontemporal
_S = {}


def _tool(hipcc, name):
    p = os.path.join(os.path.dirname(hipcc), "..", "lib", "llvm", "bin", name)
    return p if os.path.exists(p) else (shutil.which(name) or glob.glob(f"/opt/rocm*/llvm/bin/{name}")[0])


def _build():
    src = open(SRC).read()
    h = hashlib.sha1((src + " ".join(FLAGS)).encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    co = os.path.join(BUILD_DIR, f"gbnorm-{h}.co")
    if not os.path.exists(co):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{co}.{os.getpid()}"
        r = subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-std=c++17", *FLAGS,
                            "-o", tmp + ".bundle", SRC], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("gbnorm build failed:\n" + r.stderr[-2000:])
        r = subprocess.run([_tool(hipcc, "clang-offload-bundler"), "--type=o", "--unbundle",
                            f"--input={tmp}.bundle", f"--output={tmp}", "--targets=hipv4-amdgcn-amd-amdhsa--gfx950"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("gbnorm unbundle failed:\n" + r.stderr[-2000:])
        os.remove(tmp + ".bundle")
        os.replace(tmp, co)
    return open(co, "rb").read()


def _fn(wbf16):
    if "mod" not in _S:
        img = _build()
        _S["img"] = ctypes.create_string_buffer(img, len(img))
        mod = ctypes.c_void_p()
        _check(hip().hipModuleLoadData(ctypes.byref(mod), _S["img"]), "hipModuleLoadData")
        _S["mod"], _S["keep"] = mod, []
    key = wbf16 if isinstance(wbf16, str) else ("fb" if wbf16 else "ff")
    if key not in _S:
        fn = ctypes.c_void_p()
        name = {"fb": b"gbnorm_sigmoid_wbf16", "ff": b"gbnorm_sigmoid", "gemm": b"gb_gemm"}[key]
        _check(hip().hipModuleGetFunction(ctypes.byref(fn), _S["mod"], name), "hipModuleGetFunction")
        _S[key] = fn
    return _S[key]


def supported(x, ga, W, nw) -> bool:
    """x [..., T, H, 128] contiguous bf16; ga [T, 128] bf16 (row stride free, 16 B aligned); W [H x 128, 128] bf16
    contiguous; nw [128] bf16 / fp32"""
    import torch

    if not (x.dtype == torch.bfloat16 and ga.dtype == torch.bfloat16 and W.dtype == torch.bfloat16
            and x.is_contiguous() and x.dim() >= 2 and x.shape[-1] == 128 and ga.dim() == 2 and ga.shape[1] == 128
            and ga.stride(1) == 1 and W.dim() == 2 and W.shape[1] == 128 and W.shape[0] % 128 == 0
            and W.is_contiguous() and nw is not None and nw.dtype in (torch.bfloat16, torch.float32)
            and nw.is_contiguous() and nw.numel() == 128):
        return False
    H = W.shape[0] // 128
    T = ga.shape[0]
    return (x.shape[-2] == H and x.numel() == T * H * 128 and T > 0 and ga.data_ptr() % 16 == 0
            and (ga.stride(0) * 2) % 16 == 0 and W.data_ptr() % 16 == 0 and x.data_ptr() % 16 == 0
            and nw.data_ptr() % 16 == 0)


def tokens_per_block(T: int) -> int:
    """tokens per block (a multiple of 16 NS), tuned per row count (grid = heads x T / tpb)"""
    tile = 16 * NS
    env = os.environ.get("GLM53F_GBFUSE_TPB")
    if env:
        tpb = int(env)
    else:
        tpb = 32 if T <= 256 else 64 if T <= 2048 else 128 if T <= 4096 else 256
    return max(tile, tpb // tile * tile)


def gbnorm_sigmoid_(x, ga, W, nw, eps):
    """normalizes x in place with the gate g = ga @ W^T computed inside, returns x"""
    import torch

    T = ga.shape[0]
    H = W.shape[0] // 128
    tpb = tokens_per_block(T)
    nb = (T + tpb - 1) // tpb
    wbf16 = nw.dtype == torch.bfloat16
    buf = struct.pack("<QQQQiiqif", x.data_ptr(), ga.data_ptr(), W.data_ptr(), nw.data_ptr(), T, H, ga.stride(0),
                      tpb, float(eps))
    buf += b"\0" * (-len(buf) % 8)
    kb = ctypes.create_string_buffer(buf, len(buf))
    size = ctypes.c_size_t(len(buf))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(kb), 2, ctypes.addressof(size), 3)
    fn = _fn(wbf16)
    keep = _S["keep"]
    keep += [kb, size, extra]
    del keep[:-3000]
    _check(hip().hipModuleLaunchKernel(fn, H, nb, 1, 256, 1, 1, 0, torch.cuda.current_stream().cuda_stream, None,
                                       extra), "hipModuleLaunchKernel")
    return x


GEMM_MIN = int(os.environ.get("GLM53F_GBFUSE_FB_MIN", "64"))   # below: vLLM's GEMM


def gemm_supported(ga, W) -> bool:
    import torch

    return (ga.dtype == torch.bfloat16 and W.dtype == torch.bfloat16 and ga.dim() == 2 and ga.shape[1] == 128
            and ga.stride(1) == 1 and ga.shape[0] >= GEMM_MIN and W.dim() == 2 and W.shape[1] == 128
            and W.shape[0] % 128 == 0 and W.is_contiguous() and ga.data_ptr() % 16 == 0
            and (ga.stride(0) * 2) % 16 == 0 and W.data_ptr() % 16 == 0)


def gemm(ga, W):
    """out [T, H x 128] bf16 = ga @ W^T (GLM's f_b_proj: gbnorm.hip's projection-only entry, the GBFUSE tiling)"""
    import torch

    T = ga.shape[0]
    H = W.shape[0] // 128
    out = torch.empty(T, H * 128, dtype=torch.bfloat16, device=ga.device)
    tile = 16 * NS
    tpb = 32 if T <= 128 else 64 if T <= 512 else 128 if T <= 2048 else 256
    tpb = max(tile, tpb // tile * tile)
    nb = (T + tpb - 1) // tpb
    buf = struct.pack("<QQQQiiqif", out.data_ptr(), ga.data_ptr(), W.data_ptr(), 0, T, H, ga.stride(0), tpb, 0.0)
    buf += b"\0" * (-len(buf) % 8)
    kb = ctypes.create_string_buffer(buf, len(buf))
    size = ctypes.c_size_t(len(buf))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(kb), 2, ctypes.addressof(size), 3)
    fn = _fn("gemm")
    keep = _S["keep"]
    keep += [kb, size, extra]
    del keep[:-3000]
    _check(hip().hipModuleLaunchKernel(fn, H, nb, 1, 256, 1, 1, 0, torch.cuda.current_stream().cuda_stream, None,
                                       extra), "hipModuleLaunchKernel")
    return out
