"""GLM's KDA output norm (FusedRMSNormGated, sigmoid gate, head dim 128) by our HIP kernel (onorm.hip): y = rms_norm(x)
* w * sigmoid(g) in place on x, as vLLM's Triton `rms_norm_gated`. Built with hipcc at first use (cached by source
hash), launched by hipModuleLaunchKernel."""

import ctypes
import glob
import hashlib
import os
import shutil
import struct
import subprocess

from ..asm import BUILD_DIR, _check, hip

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onorm.hip")
_S = {}


def _tool(hipcc, name):
    p = os.path.join(os.path.dirname(hipcc), "..", "lib", "llvm", "bin", name)
    return p if os.path.exists(p) else (shutil.which(name) or glob.glob(f"/opt/rocm*/llvm/bin/{name}")[0])


def _build():
    src = open(SRC).read()
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    co = os.path.join(BUILD_DIR, f"onorm-{h}.co")
    if not os.path.exists(co):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{co}.{os.getpid()}"
        r = subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-std=c++17", "-o", tmp + ".bundle",
                            SRC], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("onorm build failed:\n" + r.stderr[-2000:])
        r = subprocess.run([_tool(hipcc, "clang-offload-bundler"), "--type=o", "--unbundle",
                            f"--input={tmp}.bundle", f"--output={tmp}", "--targets=hipv4-amdgcn-amd-amdhsa--gfx950"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("onorm unbundle failed:\n" + r.stderr[-2000:])
        os.remove(tmp + ".bundle")
        os.replace(tmp, co)
    return open(co, "rb").read()


def _fn(wbf16: bool):
    if "mod" not in _S:
        img = _build()
        _S["img"] = ctypes.create_string_buffer(img, len(img))
        mod = ctypes.c_void_p()
        _check(hip().hipModuleLoadData(ctypes.byref(mod), _S["img"]), "hipModuleLoadData")
        _S["mod"], _S["keep"] = mod, []
    key = "fb" if wbf16 else "ff"
    if key not in _S:
        fn = ctypes.c_void_p()
        name = b"onorm_sigmoid_wbf16" if wbf16 else b"onorm_sigmoid"
        _check(hip().hipModuleGetFunction(ctypes.byref(fn), _S["mod"], name), "hipModuleGetFunction")
        _S[key] = fn
    return _S[key]


def supported(x, g, weight) -> bool:
    import torch

    return (x.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and x.shape[-1] == 128 and x.is_contiguous()
            and g.dim() == 3 and g.shape[-1] == 128 and g.stride(2) == 1 and g.stride(1) == 128
            and weight is not None and weight.dtype in (torch.bfloat16, torch.float32) and weight.is_contiguous()
            and weight.numel() == 128 and x.numel() == g.shape[0] * g.shape[1] * 128 and x.numel() > 0)


def onorm_sigmoid_(x, g, weight, eps):
    """x [..., 128] contiguous bf16, g [T, H, 128] (row stride free), weight [128]: normalizes x in place, returns x."""
    import torch

    rows = x.numel() // 128
    H = g.shape[1]
    wbf16 = weight.dtype == torch.bfloat16
    buf = struct.pack("<QQQiiqf", x.data_ptr(), g.data_ptr(), weight.data_ptr(), rows, H, g.stride(0), float(eps))
    buf += b"\0" * (-len(buf) % 8)
    kb = ctypes.create_string_buffer(buf, len(buf))
    size = ctypes.c_size_t(len(buf))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(kb), 2, ctypes.addressof(size), 3)
    fn = _fn(wbf16)
    keep = _S["keep"]
    keep += [kb, size, extra]
    del keep[:-3000]
    _check(hip().hipModuleLaunchKernel(fn, (rows + 15) // 16, 1, 1, 256, 1, 1, 0,
                                       torch.cuda.current_stream().cuda_stream, None, extra), "hipModuleLaunchKernel")
    return x
