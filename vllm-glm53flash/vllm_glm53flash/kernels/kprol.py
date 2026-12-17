"""KDA chunk prologue with the short conv fused (kprol_p2.hip): built with hipcc at first use (cached by source hash
in the plugin's kernel cache), launched by hipModuleLaunchKernel with the PrologueParams struct as the kernarg buffer.
Same outputs as vLLM's `fused_kda_prologue` with conv_weight given (bitwise), each band's conv computed once.

GLM53F_KPROL=<variant> picks another source, kernels/kprol_<variant>.hip (default p2):
p9 and p10: rel <= 2e-5 against vLLM's op (v_rcp_f32 in the silu / gate sigmoid instead of the IEEE division), conv
cache bitwise. Same struct, grid and LDS as p2."""

import ctypes
import glob
import hashlib
import os
import shutil
import struct
import subprocess

from ..asm import BUILD_DIR, _check, hip

VARIANT = os.environ.get("GLM53F_KPROL", "p2")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"kprol_{VARIANT}.hip")
SYM = "_ZN5kprol18kda_chunk_prologueILi1024ELb1EEEvNS_14PrologueParamsE"
KBT, KK, KSG, KSK, KNC = 64, 128, 132, 136, 4
SMEM = KBT * KSG * 4 + 2 * KBT * KSK * 2 + 10 * 256 * 4 + 2 * KBT * 4 + KNC * KK * 4
_S = {}


def _tool(hipcc, name):
    p = os.path.join(os.path.dirname(hipcc), "..", "lib", "llvm", "bin", name)
    return p if os.path.exists(p) else (shutil.which(name) or glob.glob(f"/opt/rocm*/llvm/bin/{name}")[0])


def _build():
    src = open(SRC).read()
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    co = os.path.join(BUILD_DIR, f"kprol_{VARIANT}-{h}.co")
    if not os.path.exists(co):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{co}.{os.getpid()}"
        r = subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-std=c++17", "-o", tmp + ".bundle",
                            SRC], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("kprol build failed:\n" + r.stderr[-2000:])
        r = subprocess.run([_tool(hipcc, "clang-offload-bundler"), "--type=o", "--unbundle",
                            f"--input={tmp}.bundle", f"--output={tmp}", "--targets=hipv4-amdgcn-amd-amdhsa--gfx950"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("kprol unbundle failed:\n" + r.stderr[-2000:])
        os.remove(tmp + ".bundle")
        os.replace(tmp, co)
    return open(co, "rb").read()


def _fn():
    if "fn" not in _S:
        img = _build()
        _S["img"] = ctypes.create_string_buffer(img, len(img))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        _check(hip().hipModuleLoadData(ctypes.byref(mod), _S["img"]), "hipModuleLoadData")
        _check(hip().hipModuleGetFunction(ctypes.byref(fn), mod, SYM.encode()), "hipModuleGetFunction")
        _S["mod"], _S["fn"], _S["keep"] = mod, fn, []
    return _S["fn"]


def prologue_fused(q, k, v, raw_g, raw_beta, A_log, dt_bias, scale, lower_bound, cu, chunk_indices, conv_w32,
                   conv_state, state_idx, has_init):
    """q / k / v: the raw bands [1, T, H, 128] (strided views of the projection); conv_w32 [3, 4, LP] fp32
    contiguous; conv_state [slots, 3 LP, 3] (channels dense, rolled in place). Returns the workspaces of
    vLLM's fused_kda_prologue."""
    import torch

    _, T, H, D = q.shape
    if conv_state.stride(1) != 1 or conv_state.stride(2) != conv_state.shape[1]:
        raise ValueError(f"kprol: conv cache must be channel-dense (SD layout), strides {conv_state.stride()}")
    nch = chunk_indices.shape[0]
    dev = q.device
    ws = dict(qg=torch.empty(1, T, H, D, dtype=q.dtype, device=dev),
              w=torch.empty(1, T, H, D, dtype=q.dtype, device=dev),
              u=torch.empty(1, T, H, D, dtype=q.dtype, device=dev),
              kg_t=torch.empty(nch, H, D, KBT, dtype=q.dtype, device=dev),
              aqk=torch.empty(1, T, H, KBT, dtype=q.dtype, device=dev),
              decay=torch.empty(nch, H, D, dtype=torch.float32, device=dev))
    ptrs = [q, k, v, raw_g, raw_beta, A_log, dt_bias, ws["qg"], ws["kg_t"], ws["decay"], ws["aqk"], ws["w"],
            ws["u"], cu, chunk_indices, conv_w32, conv_state, state_idx, has_init]
    buf = struct.pack("<19Qq5i2f", *[t.data_ptr() for t in ptrs], conv_state.stride(0), conv_w32.shape[2],
                      q.stride(1), H, raw_g.stride(1), raw_beta.stride(1), float(scale), float(lower_bound))
    buf += b"\0" * (-len(buf) % 8)
    kb = ctypes.create_string_buffer(buf, len(buf))
    size = ctypes.c_size_t(len(buf))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(kb), 2, ctypes.addressof(size), 3)
    keep = _S.setdefault("keep", [])
    keep += [kb, size, extra]
    del keep[:-3000]
    _check(hip().hipModuleLaunchKernel(_fn(), nch, H, 1, 1024, 1, 1, SMEM, torch.cuda.current_stream().cuda_stream,
                                       None, extra), "hipModuleLaunchKernel")
    return ws
