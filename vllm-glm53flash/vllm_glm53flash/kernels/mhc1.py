"""mHC post + the next pre's GEMM / sum of squares in one pass (mhc1.hip; GLM53F_MHC1): built with hipcc at first use
(cached by source hash), launched by hipModuleLaunchKernel. Outputs aiter's split-K partials (go [SK, M, 24] contiguous,
sq [SK, M]) for `mhc_pre_big_fuse_rmsnorm` and the new residual; the K slice's packed bf16 hi/lo weights stay in LDS."""

import ctypes
import glob
import hashlib
import os
import shutil
import struct
import subprocess

from ..asm import BUILD_DIR, _check, hip

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhc1.hip")
H, HC, N3 = 4096, 4, 24
# default variant: C (columns per K slice), waves, load ring depth, nt loads, nt stores, sched barriers, row groups
CFG = dict(C=256, NW=4, D=4, NTL=0, NTS=1, SB=0, V=1, T=2, G=0)
_S = {}
_packed = {}


def _tool(hipcc, name):
    p = os.path.join(os.path.dirname(hipcc), "..", "lib", "llvm", "bin", name)
    return p if os.path.exists(p) else (shutil.which(name) or glob.glob(f"/opt/rocm*/llvm/bin/{name}")[0])


def _build(src_path=SRC, extra=()):
    src = open(src_path).read()
    h = hashlib.sha1((src + " ".join(extra)).encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    co = os.path.join(BUILD_DIR, f"mhc1-{h}.co")
    if not os.path.exists(co):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{co}.{os.getpid()}"
        r = subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-std=c++17", *extra,
                            "-o", tmp + ".bundle", src_path], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("mhc1 build failed:\n" + r.stderr[-2000:])
        r = subprocess.run([_tool(hipcc, "clang-offload-bundler"), "--type=o", "--unbundle",
                            f"--input={tmp}.bundle", f"--output={tmp}", "--targets=hipv4-amdgcn-amd-amdhsa--gfx950"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("mhc1 unbundle failed:\n" + r.stderr[-2000:])
        os.remove(tmp + ".bundle")
        os.replace(tmp, co)
    return open(co, "rb").read()


def _sym(c):
    return f"mhc1_c{c['C']}_w{c['NW']}_d{c['D']}_l{c['NTL']}_s{c['NTS']}_b{c['SB']}_m{c.get('MODE', 0)}_v{c.get('V', 1)}_t{c.get('T', 0)}"


def _fn(c):
    name = _sym(c)
    if name not in _S:
        if "mod" not in _S:
            img = _build()
            _S["img"] = ctypes.create_string_buffer(img, len(img))
            mod = ctypes.c_void_p()
            _check(hip().hipModuleLoadData(ctypes.byref(mod), _S["img"]), "hipModuleLoadData")
            _S["mod"] = mod
        fn = ctypes.c_void_p()
        _check(hip().hipModuleGetFunction(ctypes.byref(fn), _S["mod"], name.encode()), f"hipModuleGetFunction {name}")
        _S[name] = fn
    return _S[name]


def pack_fn(fn, C=256, V=1):
    """fp32 fn [24, 4 H] -> packed MFMA B operands [SK][C/32][4 streams][2 n tiles][hi, lo][64 lanes][8] bf16:
    lane l of block (slice, chunk c) holds n = tile * 16 + l % 16 and k = slice * C + (c / V) * 32 V + (l / 16) * 8 V
    + (c % V) * 8 + j (V 16-byte pieces per lane contiguous)."""
    import torch

    n3, k = fn.shape
    assert n3 == N3 and k == HC * H
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.float()).to(torch.bfloat16)
    w = torch.zeros(2, 32, HC, H, dtype=torch.bfloat16, device=fn.device)
    w[0, :N3] = hi.view(N3, HC, H)
    w[1, :N3] = lo.view(N3, HC, H)
    sk = H // C
    # (hl, t, nl, i, s, q, kg, a, j) -> (s, q, a, i, t, hl, kg, nl, j)
    w = w.view(2, 2, 16, HC, sk, C // (32 * V), 4, V, 8).permute(4, 5, 7, 3, 1, 0, 6, 2, 8).contiguous()
    return w


def packed(fn, C=256, V=1):
    """Cached packed weights per fn tensor (None while capturing a CUDA graph before the first eager call)."""
    import torch

    key = (fn.data_ptr(), C, V)
    e = _packed.get(key)
    if e is not None and e[0] is fn:
        return e[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    w = pack_fn(fn, C, V)
    _packed[key] = (fn, w)
    return w


def smem(C, NW=8, V=1, T=0):
    stage = {0: 0, 1: NW * 16 * (64 * V + 16), 2: NW * 16 * C * 2}[T]
    return C * HC * 32 * 2 * 2 + stage


def post_gemm_sqrsum(x, residual, post, comb, w, cfg=None, out=None):
    """x [M, H] (row stride x.stride(0)), residual [M, 4, H] contiguous bf16, post [M, 4] / comb [M, 4, 4] fp32
    contiguous, w = pack_fn(fn, C, V). Returns (next_residual, go [SK, M, 24], sq [SK, M])."""
    import torch

    c = dict(CFG, **(cfg or {}))
    M = residual.shape[0]
    C = c["C"]
    sk = H // C
    dev = x.device
    nres = torch.empty_like(residual) if out is None else out
    go = torch.empty(sk, M, N3, dtype=torch.float32, device=dev)
    sq = torch.empty(sk, M, dtype=torch.float32, device=dev)
    G = c["G"] or max(1, 256 // sk)
    ptrs = [x, residual, post, comb, w, nres, go, sq]
    cnt = torch.zeros((M + 15) // 16, dtype=torch.int32, device=dev) if c.get("MODE", 0) & 8 else None
    buf = struct.pack("<8Q4iQ", *[t.data_ptr() for t in ptrs], M, x.stride(0), G, 0,
                      cnt.data_ptr() if cnt is not None else 0)
    buf += b"\0" * (-len(buf) % 8)
    kb = ctypes.create_string_buffer(buf, len(buf))
    size = ctypes.c_size_t(len(buf))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(kb), 2, ctypes.addressof(size), 3)
    if torch.cuda.is_current_stream_capturing():  # a graph may replay this launch: keep its kernarg buffer for good
        _S.setdefault("graph_keep", []).extend((kb, size, extra))
    else:
        keep = _S.setdefault("keep", [])
        keep += [kb, size, extra]
        del keep[:-3000]
    _check(hip().hipModuleLaunchKernel(_fn(c), sk * G, 1, 1, c["NW"] * 64, 1, 1, smem(C, c["NW"], c.get("V", 1), c.get("T", 0)),
                                       torch.cuda.current_stream().cuda_stream, None, extra), "hipModuleLaunchKernel")
    return nres, go, sq
