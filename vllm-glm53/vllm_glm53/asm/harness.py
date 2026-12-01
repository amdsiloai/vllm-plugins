"""Timing harness: build raw gfx950 asm kernels from template.s and launch them via HIP.

Usage:

    from vllm_glm53.asm.harness import Kernel
    k = Kernel("nop8", body="s_nop 7", waves_per_wg=1)
    rec = k.run(n_wg=1)
    print(rec.cycles)

Register and record contract: see template.s.
"""
import ctypes
import hashlib
import re
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# assembled kernels by source hash: GLM_KERNEL_CACHE, else ~/.cache/vllm_glm53/kernels/<version> (not the package dir:
# site-packages may be read-only, and a new version must not reuse old objects)
def _build_dir():
    from .. import __version__

    return os.environ.get("GLM_KERNEL_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "vllm_glm53",
                                                              "kernels", __version__)


BUILD_DIR = _build_dir()
REC_DWORDS = 16


# ---------------------------------------------------------------- toolchain

def _tool(name):
    p = shutil.which(name)
    if p:
        return p
    # pip ROCm SDK layout
    import glob
    for c in glob.glob(f"/usr/local/lib/python3*/dist-packages/_rocm_sdk_devel/lib/llvm/bin/{name}") + \
             glob.glob(f"/opt/rocm*/llvm/bin/{name}"):
        return c
    raise FileNotFoundError(name)


CLANG = _tool("clang")
LLD = _tool("ld.lld")


def _max_reg(src, file):
    """Highest register index of file 'v' or 'a' referenced in src (single regs and ranges)."""
    hi = -1
    for m in re.finditer(rf"(?<![\w.]){file}\[(\d+):(\d+)\]", src): hi = max(hi, int(m.group(2)))
    for m in re.finditer(rf"(?<![\w.]){file}(\d+)(?![\w\[])", src): hi = max(hi, int(m.group(1)))
    return hi


def render(name, pre="", body="", post="", waves_per_wg=1, vgprs=32, agprs=0, lds=0):
    """Return asm source. vgprs = arch VGPRs (>=17 for the harness store), agprs = AccVGPRs.
    Refuses registers beyond the allocation: out-of-range VGPR writes are silently dropped by the hardware
    (and reads return garbage), which has already produced bogus results twice."""
    vgprs = max(vgprs, 17)
    user = "\n".join((pre, body, post))
    for f, n in (("v", vgprs), ("a", agprs)):
        hi = _max_reg(user, f)
        if hi >= n:
            raise ValueError(f"kernel {name}: uses {f}{hi} but only {n} {'VGPRs' if f == 'v' else 'AGPRs'} allocated")
    accum_offset = (vgprs + 3) // 4 * 4
    with open(os.path.join(HERE, "template.s")) as f:
        src = f.read()
    for k, v in {
        "NAME": name, "PRE": pre, "BODY": body, "POST": post, "WAVES": str(waves_per_wg),
        "LDS": str(lds), "ACCUM_OFFSET": str(accum_offset),
        "NEXT_FREE_VGPR": str(accum_offset + agprs), "AGPRS": str(agprs),
    }.items():
        src = src.replace("{{" + k + "}}", v)
    return src


def build(src, name):
    """Assemble + link; returns code object bytes. Cached by source hash in build/."""
    os.makedirs(BUILD_DIR, exist_ok=True)
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    base = os.path.join(BUILD_DIR, f"{name}-{h}")
    co = base + ".co"
    if not os.path.exists(co):
        # per-process files, then an atomic rename: several processes (vLLM's TP ranks) build the same new
        # kernel at once, and a shared .s / .o gave a half-written source (clang crashed on one rank)
        tmp = f"{base}.{os.getpid()}"
        with open(tmp + ".s", "w") as f:
            f.write(src)
        r = subprocess.run([CLANG, "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx950",
                            "-c", tmp + ".s", "-o", tmp + ".o"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"assemble failed ({tmp}.s):\n" + "\n".join(r.stderr.splitlines()[:12]))
        r = subprocess.run([LLD, "-shared", tmp + ".o", "-o", tmp + ".co"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"link failed:\n{r.stderr}")
        os.replace(tmp + ".s", base + ".s")
        os.remove(tmp + ".o")
        os.replace(tmp + ".co", co)
    with open(co, "rb") as f:
        return f.read()


# ---------------------------------------------------------------- HIP via ctypes

def _load_hip():
    torch.zeros(1, device="cuda")  # make torch load + init the runtime
    with open("/proc/self/maps") as f:
        for line in f:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


_hip = None


def hip():
    global _hip
    if _hip is None:
        _hip = _load_hip()
        _hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + \
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _hip.hipGetErrorString.restype = ctypes.c_char_p
    return _hip


def _check(err, what):
    if err:
        raise RuntimeError(f"{what}: hip error {err} {hip().hipGetErrorString(err).decode()}")


# ---------------------------------------------------------------- records

@dataclass
class Records:
    raw: np.ndarray  # (n_waves, 16) uint32

    def _u64(self, i):
        return self.raw[:, i].astype(np.uint64) | (self.raw[:, i + 1].astype(np.uint64) << np.uint64(32))

    @property
    def t0(self): return self._u64(0)
    @property
    def t1(self): return self._u64(2)
    @property
    def rt0(self): return self._u64(4)
    @property
    def rt1(self): return self._u64(6)
    @property
    def cycles(self): return (self.t1 - self.t0).astype(np.int64)
    @property
    def rt_ticks(self): return (self.rt1 - self.rt0).astype(np.int64)
    @property
    def hw_id(self): return self.raw[:, 8]
    @property
    def xcc_id(self): return self.raw[:, 9] & 0xF
    @property
    def gpr_alloc(self): return self.raw[:, 10]
    @property
    def lds_alloc(self): return self.raw[:, 11]
    @property
    def ib_sts(self): return self.raw[:, 12]
    @property
    def wg(self): return self.raw[:, 13]
    @property
    def wave(self): return self.raw[:, 14]
    @property
    def user(self): return self.raw[:, 15]

    # HW_ID fields (CDNA3 ISA guide Table 6)
    @property
    def simd_id(self): return (self.hw_id >> 4) & 0x3
    @property
    def wave_id(self): return self.hw_id & 0xF
    @property
    def cu_id(self): return (self.hw_id >> 8) & 0xF
    @property
    def sh_id(self): return (self.hw_id >> 12) & 0x1
    @property
    def se_id(self): return (self.hw_id >> 13) & 0x7


def stats(x):
    x = np.asarray(x)
    return dict(min=int(x.min()), p50=int(np.median(x)), max=int(x.max()), n=len(x))


# ---------------------------------------------------------------- kernel

class Kernel:
    def __init__(self, name, pre="", body="", post="", waves_per_wg=1, vgprs=32, agprs=0, lds=0, patch=None, kargs=64):
        """patch: optional function applied to the rendered source (descriptor/metadata experiments);
        kargs: kernarg segment bytes passed at launch (>= 64; must match the patched metadata)."""
        self.name = name
        self.waves_per_wg = waves_per_wg
        self.src = render(name, pre, body, post, waves_per_wg, vgprs, agprs, lds)
        if patch: self.src = patch(self.src)
        self.kargs = kargs
        self.image = build(self.src, name)
        h = hip()
        self._image_buf = ctypes.create_string_buffer(self.image, len(self.image))
        self.module = ctypes.c_void_p()
        _check(h.hipModuleLoadData(ctypes.byref(self.module), self._image_buf), "hipModuleLoadData")
        self.func = ctypes.c_void_p()
        _check(h.hipModuleGetFunction(ctypes.byref(self.func), self.module, name.encode()),
               "hipModuleGetFunction")

    def run(self, n_wg=1, bufs=(), params=(), sync=True, out=None, shared=0):
        """Launch n_wg workgroups of waves_per_wg*64 threads. bufs: up to 4 torch cuda tensors.
        out: optional preallocated record buffer (>= n_wg*waves_per_wg*16 int32); avoids the per-launch zero-fill kernel."""
        n_waves = n_wg * self.waves_per_wg
        if out is None:
            out = torch.zeros(n_waves * REC_DWORDS, dtype=torch.int32, device="cuda")
        args = np.zeros(self.kargs // 8, dtype=np.uint64)  # 64 bytes unless patched
        args[0] = out.data_ptr()
        for i, b in enumerate(bufs):
            args[1 + i] = b.data_ptr()
        p32 = args.view(np.uint32)
        for i, p in enumerate(params):
            p32[10 + i] = np.uint32(p & 0xFFFFFFFF)
        argbuf = ctypes.create_string_buffer(args.tobytes(), self.kargs)
        size = ctypes.c_size_t(self.kargs)
        extra = (ctypes.c_void_p * 5)(1, ctypes.cast(argbuf, ctypes.c_void_p),
                                      2, ctypes.cast(ctypes.pointer(size), ctypes.c_void_p), 3)
        stream = torch.cuda.current_stream().cuda_stream
        _check(hip().hipModuleLaunchKernel(self.func, n_wg, 1, 1, self.waves_per_wg * 64, 1, 1, shared,
                                           stream, None, extra), "hipModuleLaunchKernel")
        if not sync:
            return out
        torch.cuda.synchronize()
        return Records(out.view(n_waves, REC_DWORDS).cpu().numpy().view(np.uint32))
