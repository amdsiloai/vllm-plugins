"""GLM53F_KCHUNK=1 (with GLM53F_KDA=1 GLM53F_KDA_FUSE=1): the KDA chunk walk built in the plugin instead of vLLM's
`fused_kda_chunk`. kchunk.hip is vLLM's device source (kda_chunk_fused + kda_group_scan,
csrc/kimi_k3/fused_kda_chunk_kernel_rocm.cu) plus a host launcher, built with hipcc at first use as a shared object
(cached by source hash + flags), called by ctypes on torch's current stream.

Two changes:
- next-chunk loads issued at the start of each step (`-DKC_DEC -DKC_EU -DKC_EA -DKC_EK`; in vLLM's kernel the decay
  row is a load + store at the end of every step and aqk / kg_t / u are loaded only after phase A): same arithmetic,
  outputs and final states bitwise equal to vLLM's kernel at the same group count.
- the group count G from the longest sequence (`GLM53F_KCHUNK_G=max`, default; `vllm` = vLLM's `_chunk_groups`):
  vLLM sizes G from the average chunks per sequence, so a sub-batch of one long sequence plus short ones walks the
  long one serially (G = 1). A different G changes the group composition's bf16 rounding (not bitwise vs vLLM there;
  rel at the kernel's own level). Needs the per-sequence chunk counts on the host: one `.tolist()` per cu_seqlens
  tensor (cached as vLLM's own prepare_chunk_indices does).
"""

import ctypes
import glob
import hashlib
import os
import shutil
import subprocess

from ..asm import BUILD_DIR

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kchunk.hip")
FLAGS = ["-DKC_DEC", "-DKC_EU", "-DKC_EA", "-DKC_EK"]
POLICY = os.environ.get("GLM53F_KCHUNK_G", "max")
_S = {}


def _build():
    src = open(SRC).read()
    h = hashlib.sha1((src + " ".join(FLAGS)).encode()).hexdigest()[:12]
    os.makedirs(BUILD_DIR, exist_ok=True)
    so = os.path.join(BUILD_DIR, f"kchunk-{h}.so")
    if not os.path.exists(so):
        hipcc = shutil.which("hipcc") or glob.glob("/opt/rocm*/bin/hipcc")[0]
        tmp = f"{so}.{os.getpid()}"
        r = subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "-std=c++17", "-shared", "-fPIC", *FLAGS, "-o", tmp,
                            SRC], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("kchunk build failed:\n" + r.stderr[-2000:])
        os.replace(tmp, so)
    return so


def _lib():
    if "lib" not in _S:
        import torch

        lib = ctypes.CDLL(_build())
        f = lib.kchunk_launch
        f.restype = ctypes.c_int
        P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        f.argtypes = [P, P, P, P, P, P, P, P, P, I, F, P, P, I, P, I, I, I, I, P]
        _S["lib"] = lib
        _S["cus"] = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _S["lib"]


def _stats_fn():
    if "stats" not in _S:
        from vllm.third_party.flash_linear_attention.ops.utils import tensor_cache

        @tensor_cache
        def stats(cu):
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            with gpu_sync_allowed():
                counts = ((cu[1:] - cu[:-1] + 63) // 64).tolist()
            m = max(counts) if counts else 0
            return m, sum(1 for c in counts if 4 * c >= m and c > 0)

        _S["stats"] = stats
    return _S["stats"]


def groups(cu, nch, n, h):
    """G for this call: vLLM's rule on (longest sequence, sequences of >= 1/4 its chunks), capped at 4 blocks per CU
    in pass one; GLM53F_KCHUNK_G=vllm: vLLM's _chunk_groups (average chunks per sequence)."""
    from vllm.models.kimi_k3.amd.ops import kda_chunk as kc

    if POLICY == "vllm":
        return kc._chunk_groups(nch // max(n, 1), n, h)
    maxc, nl = _stats_fn()(cu)
    cus = _S["cus"]
    nh = max(h * nl, 1)
    fill1, fill2 = cus // (2 * nh), cus // nh
    cand = fill1
    if fill2 > 0 and maxc // fill2 >= 12:
        cand = fill2
    cand = min(cand, maxc // 4, 32)
    while cand >= 4 and 2 * h * n * cand > 4 * cus:
        cand //= 2
    return cand if cand >= 4 else 1


def chunk(qg, w, u, kg_t, aqk, decay, out, scale, cu32, cu, initial_state, output_final_state):
    """vLLM's fused_kda_chunk in its dense form (initial_state fp32 [N, H, 128, 128] or None; returns (out, final))."""
    import torch
    from vllm.models.kimi_k3.amd.ops import kda_chunk as kc

    lib = _lib()
    if not _S.get("said"):                                  # one line per process: proof the path is live
        _S["said"] = True
        import logging

        logging.getLogger("vllm").info("glm53flash KCHUNK: first chunk walk by kernels/kchunk.py (policy %s)", POLICY)
    n = cu32.numel() - 1
    h = u.shape[2]
    nch = kg_t.shape[0]
    g = groups(cu, nch, n, h)
    if n * h * g > 65535:
        g = 1
    gs = kc._kda_group_workspace(g, n * h, u.device)
    choff = kc.prepare_chunk_offsets(cu32, 64).to(torch.int64)
    final = torch.empty(n, h, u.shape[3], qg.shape[3], dtype=torch.float32, device=u.device) \
        if output_final_state else None
    h0 = None if initial_state is None else initial_state.contiguous()
    r = lib.kchunk_launch(qg.data_ptr(), w.data_ptr(), u.data_ptr(), kg_t.data_ptr(), aqk.data_ptr(),
                          decay.data_ptr(), out.data_ptr(), cu32.data_ptr(), choff.data_ptr(), h, float(scale),
                          0 if h0 is None else h0.data_ptr(), 0 if final is None else final.data_ptr(), n,
                          0 if gs is None else gs.data_ptr(), g, _S["cus"], 0, 0,
                          torch.cuda.current_stream().cuda_stream)
    if r:
        raise RuntimeError(f"glm53flash kchunk launch failed: {r}")
    return out, final
