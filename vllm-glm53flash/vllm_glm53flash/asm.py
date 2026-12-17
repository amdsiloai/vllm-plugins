"""Build, load and launch a generated gfx950 kernel. One ``KArgs`` spec gives the asm kernarg offsets, the code-object
metadata and the host packing. Pipeline: a generator's instruction lines -> ``kernel_source`` -> ``build`` (ROCm clang
assembler -> ld.lld -> code object, cached by source hash in GLM53F_KERNEL_CACHE, default
~/.cache/vllm_glm53flash/kernels) -> ``Kernel`` (hipModuleLoadData, hipModuleLaunchKernel on torch's current stream)."""

import collections
import ctypes
import os
import struct
import sys

import glob
import hashlib
import shutil
import subprocess

BUILD_DIR = os.environ.get("GLM53F_KERNEL_CACHE", os.path.expanduser("~/.cache/vllm_glm53flash/kernels"))


def _tool(name):
    p = shutil.which(name)
    if p:
        return p
    for c in glob.glob(f"/opt/rocm*/llvm/bin/{name}"):
        return c
    raise FileNotFoundError(name)


def build(src, name):
    """Assemble + link; returns code object bytes, cached by source hash. Per-process temporaries and an atomic
    rename: the TP ranks build the same kernel at once."""
    os.makedirs(BUILD_DIR, exist_ok=True)
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    base = os.path.join(BUILD_DIR, f"{name}-{h}")
    co = base + ".co"
    if not os.path.exists(co):
        tmp = f"{base}.{os.getpid()}"
        with open(tmp + ".s", "w") as f:
            f.write(src)
        r = subprocess.run([_tool("clang"), "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx950",
                            "-c", tmp + ".s", "-o", tmp + ".o"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"assemble failed ({tmp}.s):\n" + "\n".join(r.stderr.splitlines()[:12]))
        r = subprocess.run([_tool("ld.lld"), "-shared", tmp + ".o", "-o", tmp + ".co"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"link failed:\n{r.stderr}")
        os.replace(tmp + ".s", base + ".s")
        os.remove(tmp + ".o")
        os.replace(tmp + ".co", co)
    with open(co, "rb") as f:
        return f.read()


_hip = None


def hip():
    global _hip
    if _hip is None:
        import torch

        torch.zeros(1, device="cuda")
        lib = None
        with open("/proc/self/maps") as f:
            for line in f:
                if "libamdhip64.so" in line:
                    lib = line.split()[-1]
                    break
        _hip = ctypes.CDLL(lib or "libamdhip64.so")
        _hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + \
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _hip.hipGetErrorString.restype = ctypes.c_char_p
    return _hip


def _check(err, what):
    if err:
        raise RuntimeError(f"{what}: hip error {err} {hip().hipGetErrorString(err).decode()}")

RSRC3 = 0x00020000  # buffer resource dword 3: gfx9 raw dword format


class KArgs:
    """Ordered kernargs: ("name", "ptr") 8 B, ("name", "u32") or ("name", "f32") 4 B, natural
    alignment, in declaration order."""

    def __init__(self, *args: tuple[str, str]):
        self.args, self.off, o = list(args), {}, 0
        for name, kind in args:
            size = 8 if kind == "ptr" else 4
            o = (o + size - 1) // size * size
            self.off[name] = o
            o += size
        self.size = (o + 7) // 8 * 8

    def pack(self, **vals) -> bytes:
        buf = bytearray(self.size)
        for name, kind in self.args:
            v = vals[name]
            if kind == "ptr":
                struct.pack_into("<Q", buf, self.off[name], v.data_ptr() if hasattr(v, "data_ptr") else int(v))
            elif kind == "f32":
                struct.pack_into("<f", buf, self.off[name], float(v))
            else:
                struct.pack_into("<I", buf, self.off[name], int(v) & 0xFFFFFFFF)
        return bytes(buf)

    def metadata(self) -> str:
        out = []
        for name, kind in self.args:
            if kind == "ptr":
                out.append(f"      - {{ .name: {name}, .size: 8, .offset: {self.off[name]}, "
                           ".value_kind: global_buffer, .address_space: global }")
            else:
                out.append(f"      - {{ .name: {name}, .size: 4, .offset: {self.off[name]}, .value_kind: by_value }}")
        return "\n".join(out)


def kernel_source(name: str, body: list[str], ka: KArgs, *, lds: int, vgprs: int,
                  agprs: int, sgprs: int, block: int) -> str:
    acc_off = (vgprs + 3) // 4 * 4
    total = acc_off + agprs
    assert vgprs <= 256 and agprs <= 256 and total <= 512, (vgprs, agprs)
    return f""".amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl {name}
.p2align 8
.type {name},@function
{name}:
{chr(10).join(body)}
.Lfunc_end:
.size {name}, .Lfunc_end-{name}

.rodata
.p2align 6
.amdhsa_kernel {name}
  .amdhsa_group_segment_fixed_size {lds}
  .amdhsa_kernarg_size {ka.size}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_next_free_vgpr {total}
  .amdhsa_accum_offset {acc_off}
  .amdhsa_next_free_sgpr {sgprs}
  .amdhsa_reserve_vcc 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: {name}
    .symbol: {name}.kd
    .kernarg_segment_size: {ka.size}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: {lds}
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: {sgprs}
    .vgpr_count: {total}
    .agpr_count: {agprs}
    .max_flat_workgroup_size: {block}
    .args:
{ka.metadata()}
...
.end_amdgpu_metadata
"""


RING = 4096   # launches whose kernarg memory a Kernel keeps alive


class Kernel:
    def __init__(self, name: str, src: str | None, ka: KArgs, img: bytes | None = None):
        """From asm source (built here) or a ready code object image (`img`, e.g. compiled HIP)."""
        self.name, self.ka, self._check, self.h = name, ka, _check, hip()
        img = build(src, name) if img is None else img
        self._img = ctypes.create_string_buffer(img, len(img))
        self.mod, self.fn = ctypes.c_void_p(), ctypes.c_void_p()
        _check(self.h.hipModuleLoadData(ctypes.byref(self.mod), self._img), "hipModuleLoadData")
        _check(self.h.hipModuleGetFunction(ctypes.byref(self.fn), self.mod, name.encode()),
               "hipModuleGetFunction")
        # Every launch's kernarg memory stays alive for the next RING launches: HIP can read it after the launch
        # call returns (deferred submission, graph nodes; freeing it gave intermittent stale / garbage kernargs).
        # It lives in one raw byte ring per kernel, slot addresses precomputed: a launch packs integers into its
        # slot and creates no Python objects (per-launch ctypes cells / pointers / casts kept ~50 objects per
        # launch alive, millions in a server, which slowed Python's full collections).
        n = len(ka.args)
        self._n = n
        self._vfmt = "<" + "".join("Q" if kind == "ptr" else "I4x" for _, kind in ka.args)
        ksz = (ka.size + 15) // 16 * 16
        self._pslot = 16 * n                                   # params path: n value cells + n pointers
        self._xslot = ksz + 48                                 # extra path: kernarg bytes + extra[5] + size
        self._slot = max(self._pslot, self._xslot)
        self._ring = ctypes.create_string_buffer(self._slot * RING)
        base = self._base = ctypes.addressof(self._ring)
        for i in range(RING):
            o = i * self._slot
            if n:
                struct.pack_into(f"<{n}Q", self._ring, o + 8 * n, *[base + o + 8 * j for j in range(n)])
        self._ksz = ksz
        self._k = 0

    use_params = os.environ.get("MONO_ASM_KERNARGS", "params") == "params"

    def _next(self) -> int:
        o = (self._k % RING) * self._slot
        self._k += 1
        return o

    def _launch_params(self, grid: int, block: int, vals: dict) -> None:
        """kernelParams path: an array of pointers to each argument value; HIP
        copies them using the code object's argument metadata."""
        import torch

        v = []
        for name, kind in self.ka.args:
            x = vals[name]
            if kind == "ptr":
                v.append(x.data_ptr() if hasattr(x, "data_ptr") else int(x))
            elif kind == "f32":
                v.append(struct.unpack("<I", struct.pack("<f", float(x)))[0])
            else:
                v.append(int(x) & 0xFFFFFFFF)
        o = self._next()
        struct.pack_into(self._vfmt, self._ring, o, *v)
        self._check(self.h.hipModuleLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, 0,
                                                 torch.cuda.current_stream().cuda_stream,
                                                 self._base + o + 8 * self._n, None),
                    "hipModuleLaunchKernel")

    def __call__(self, grid: int, block: int, **vals) -> None:
        if self.use_params:
            return self._launch_params(grid, block, vals)
        import torch

        a = self.ka.pack(**vals)
        o = self._next()
        b = self._base + o
        self._ring[o:o + len(a)] = a
        struct.pack_into("<5QQ", self._ring, o + self._ksz, 1, b, 2, b + self._ksz + 40, 3, len(a))
        self._check(self.h.hipModuleLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, 0,
                                                 torch.cuda.current_stream().cuda_stream, None, b + self._ksz),
                    "hipModuleLaunchKernel")


def rsrc(sbase: int, ptr_sgpr: int, nbytes_sgpr: int | None = None, nbytes: int | None = None) -> list[str]:
    """Buffer resource in s[sbase:sbase+3] from a 64-bit pointer in
    s[ptr_sgpr:ptr_sgpr+1] and a byte size (SGPR or constant)."""
    n = f"s{nbytes_sgpr}" if nbytes_sgpr is not None else str(nbytes)
    return [f"  s_mov_b32 s{sbase}, s{ptr_sgpr}",
            f"  s_and_b32 s{sbase + 1}, s{ptr_sgpr + 1}, 0xffff",
            f"  s_mov_b32 s{sbase + 2}, {n}",
            f"  s_mov_b32 s{sbase + 3}, {RSRC3:#x}"]
