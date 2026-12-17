"""KDA MTP verify recurrence with in-thread row sums (kspec.hip):
same semantics and slot layout as kda_spec.py::_kda_spec with BV 64. Built with hipcc at first use (cached by source
hash), launched by hipModuleLaunchKernel with the Params struct as the kernarg buffer."""

import ctypes
import glob
import hashlib
import os
import shutil
import struct
import subprocess

from ..asm import BUILD_DIR, _check, hip

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kspec.hip")
R, KS = (int(x) for x in os.environ.get("GLM53F_KDA_SPEC3_CFG", "4/4").split("/"))
_S = {}


def _tool(hipcc, name):
    p = os.path.join(os.path.dirname(hipcc), "..", "lib", "llvm", "bin", name)
    return p if os.path.exists(p) else (shutil.which(name) or glob.glob(f"/opt/rocm*/llvm/bin/{name}")[0])


def build():
    src = open(SRC).read()
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    co = os.path.join(BUILD_DIR, f"kspec-{h}.co")
    if not os.path.exists(co):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{co}.{os.getpid()}"
        r = subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-std=c++17", "-o", tmp + ".bundle",
                            SRC], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("kspec build failed:\n" + r.stderr[-3000:])
        r = subprocess.run([_tool(hipcc, "clang-offload-bundler"), "--type=o", "--unbundle",
                            f"--input={tmp}.bundle", f"--output={tmp}", "--targets=hipv4-amdgcn-amd-amdhsa--gfx950"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("kspec unbundle failed:\n" + r.stderr[-2000:])
        os.remove(tmp + ".bundle")
        os.replace(tmp, co)
    return co


def _fn(name):
    if "mod" not in _S:
        img = open(build(), "rb").read()
        _S["img"] = ctypes.create_string_buffer(img, len(img))
        mod = ctypes.c_void_p()
        _check(hip().hipModuleLoadData(ctypes.byref(mod), _S["img"]), "hipModuleLoadData")
        _S["mod"], _S["keep"] = mod, []
    if name not in _S:
        fn = ctypes.c_void_p()
        _check(hip().hipModuleGetFunction(ctypes.byref(fn), _S["mod"], name.encode()), "hipModuleGetFunction " + name)
        _S[name] = fn
    return _S[name]


def _f32(t):
    """a_log / g_bias as fp32 (static parameters: converted once, cached by pointer)"""
    import torch

    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    key = ("f32", t.data_ptr(), t.dtype, t.numel())
    if key not in _S:
        _S[key] = t.float().contiguous()
    return _S[key]


def supported(state, idx, nacc, cu):
    import torch

    return (idx.dtype == torch.int32 and nacc.dtype == torch.int32 and cu.dtype == torch.int32
            and idx.shape[1] <= 8 and nacc.is_contiguous() and cu.is_contiguous())


def kda_spec3(q, k, v, g, beta, o, state, idx, nacc, cu, a_log, g_bias, scale, lb, strides, r=None, ks=None, r0=0):
    """strides: (s_slot, a_slot, s_idx, sq, sk, sv, sg, sb, so) as kda_spec passes them to _kda_spec; r0: the draft
    inputs' offset in a slot (bf16 elements, kda_spec.raw_off)"""
    import torch

    r, ks = r or R, ks or KS
    H = k.shape[2]
    N = cu.numel() - 1
    S = idx.shape[1]
    ms = 2 if S <= 2 else 4 if S <= 4 else 8
    st = "bf16" if state.dtype == torch.bfloat16 else "f32"
    if (r, ks) != (4, 4) and ms != 4:
        r, ks = 4, 4
    name = f"kspec_{st}_r{r}_k{ks}_m{ms}" + os.environ.get("GLM53F_KDA_SPEC3_PROBE", "")   # debug: _p1 / _p2 / _p3
    ptrs = [q, k, v, g, beta, o, state, idx, nacc, cu, _f32(a_log), _f32(g_bias)]
    s_slot, a_slot, s_idx, sq, sk, sv, sg, sb, so = strides
    buf = struct.pack("<12Q2q8i2fq", *[t.data_ptr() for t in ptrs], s_slot, a_slot, s_idx, sq, sk, sv, sg, sb, so, H,
                      float(scale), float(lb), int(r0))
    kb = ctypes.create_string_buffer(buf, len(buf))
    size = ctypes.c_size_t(len(buf))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(kb), 2, ctypes.addressof(size), 3)
    keep = _S["keep"] if "keep" in _S else _S.setdefault("keep", [])
    keep += [kb, size, extra]
    del keep[:-3000]
    _check(hip().hipModuleLaunchKernel(_fn(name), N * H * 2, 1, 1, 64 * ks // r, 1, 1, 0,
                                       torch.cuda.current_stream().cuda_stream, None, extra), "hipModuleLaunchKernel")
    return o
