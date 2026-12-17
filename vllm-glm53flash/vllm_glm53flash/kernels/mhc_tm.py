"""aiter's mHC pre + RMSNorm kernel (`mhc_pre_big_fuse_rmsnorm_kernel`, the op that writes the KDA layers' x) with one
change: x can be stored tile-major (the GEMMs' x layout, 16-row x 32-K tiles of 1 KB). The source is aiter's own, read
from the installed aiter at build time and patched in three places with exact-match edits (no match: `source()` raises
and the plugin stays stock), so the math is stock's by construction:

1. the kernel becomes a device function behind extern "C" wrappers (one per tuned config, plain symbol names), its
   dynamic LDS a static array of the size aiter's launcher computes;
2. a `tile_major` template flag: each lane's 8-element (16-byte) store goes to its place in the tile-major buffer,
   element (row, k) at (row / 16) * 16 * K + (k / 32) * 512 + (k % 32 / 8) * 128 + (row % 16) * 8 + k % 8;
3. a `remap` flag: which workgroup takes which rows (REMAP below), grouping the workgroups whose rows share a
   cache line.

Configs for hidden 4096 (aiter's dispatch, cu_num 256): rows < 1024: 5 waves, 1 row per workgroup, blocks 1024;
1024..2048: 5 waves, 2 rows, blocks 512; above: the same with non-temporal residual loads.
"""

import hashlib
import os
import re
import subprocess

AITER_SRC = "aiter_meta/csrc/kernels/mhc_kernels.cu"
AITER_INC = "aiter_meta/csrc/include"
# (symbol suffix, num_warps, num_rows, residual_block, norm_block, use_nt)
CONFIGS = [("r1", 5, 1, 1024, 1024, False), ("r2", 5, 2, 512, 512, False), ("r2nt", 5, 2, 512, 512, True)]
HIDDEN, HC = 4096, 4
# (symbol suffix, tile_major, remap): rm = stock (the build check), tm = tile-major with the remap, tmn = without
VARIANTS = [("rm", 0, 0), ("tm", 1, 1), ("tmn", 1, 0)]
# Tile-major, one 128-byte line holds 16 B of each of 16 rows, which P = 16 / num_rows workgroups write: they get
# indices of one residue b % 8, adjacent among those (dealt in groups of 8 P workgroups; the tail keeps its index).
REMAP = """
    template <int num_rows>
    __device__ __forceinline__ int glm53f_wg_remap(int b, int g)
    {
        constexpr int P = 16 / num_rows, G = 8 * P;
        if (b >= g / G * G) { return b; }
        const int xcd = b % 8, j = b / 8;
        return (xcd + 8 * (j / P)) * P + j % P;
    }
"""

KERNEL_TEMPLATE = ("    template <typename DTYPE_I, int num_warps, int hc_mult, int num_rows, int hidden_size, "
                   "int residual_block, int norm_block, bool use_nt>\n"
                   "    __global__ __launch_bounds__(num_warps * opus::get_warp_size(), 2)\n"
                   "    void mhc_pre_big_fuse_rmsnorm_kernel(\n")
KERNEL_END = "#define MHC_PRE_BIG_FUSE_RM_KERNEL_IMPL("
SMEM = "        extern __shared__ char s_work[];\n"
OUT_PTR = ("            DTYPE_I* out_ptr = out + static_cast<int64_t>(m_idx) * hidden_size;\n"
           "            auto buffer_out = opus::make_gmem<DTYPE_I>(out_ptr, m_oob * hidden_size * sizeof(DTYPE_I));\n")
STORE = ("                        store_vector_nbytes<DTYPE_I, float, norm_block_vecs, norm_load_bytes, 0, false>"
         "(buffer_out, v_layer_input_f, r * hidden_size + norm_block_id * norm_block + lane_id * norm_block_vecs);\n")


def _aiter_root():
    import importlib.util

    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("aiter not installed")
    return os.path.dirname(list(spec.submodule_search_locations)[0])


def _one(src, old, new, what):
    if src.count(old) != 1:
        raise RuntimeError(f"mhc_tm: aiter source changed ({what}: {src.count(old)} matches)")
    return src.replace(old, new)


def source() -> str:
    with open(os.path.join(_aiter_root(), AITER_SRC)) as f:
        full = f.read()
    # Prefix (includes, constants, helpers) up to the first kernel; the 4-thread reducers; our kernel.
    first = full.index("    template <typename DTYPE_I, int num_warps, int tile_m")
    red0 = full.index("    template <typename T, typename F>\n    __device__ constexpr T reduce_in_4threads")
    red1 = full.index("    template <typename DTYPE_I", red0)
    k0 = full.index(KERNEL_TEMPLATE)
    k1 = full.index(KERNEL_END, k0)
    kern = full[k0:k1]
    if kern.count("blockIdx") != 1:            # the remap must cover every use
        raise RuntimeError("mhc_tm: aiter source changed (blockIdx uses)")
    kern = _one(kern, KERNEL_TEMPLATE,
                "    template <typename DTYPE_I, int num_warps, int hc_mult, int num_rows, int hidden_size, "
                "int residual_block, int norm_block, bool use_nt, bool tile_major, bool remap>\n"
                "    __device__ __forceinline__ void mhc_pre_big_fuse_rmsnorm_body(\n", "signature")
    kern = _one(kern, "        const int m_idx = num_rows * blockIdx.x;\n",
                "        const int m_idx = num_rows * (remap ? glm53f_wg_remap<num_rows>(blockIdx.x, gridDim.x)\n"
                "                                            : (int)blockIdx.x);\n", "row block index")
    kern = _one(kern, SMEM,
                "        static constexpr int s_work_bytes =\n"
                "            num_rows * hidden_size * (int)sizeof(DTYPE_I) > reduce_splits_per_round * num_rows * "
                "hc_mult3 * 4\n"
                "            ? num_rows * hidden_size * (int)sizeof(DTYPE_I) : reduce_splits_per_round * num_rows * "
                "hc_mult3 * 4;\n"
                "        __shared__ __attribute__((aligned(16))) char s_work[s_work_bytes];\n", "dynamic LDS")
    kern = _one(kern, OUT_PTR,
                "            DTYPE_I* out_ptr = tile_major ? out + static_cast<int64_t>(m_idx / 16) * 16 * hidden_size\n"
                "                                          : out + static_cast<int64_t>(m_idx) * hidden_size;\n"
                "            auto buffer_out = opus::make_gmem<DTYPE_I>(out_ptr, (tile_major ? 16 : m_oob) * "
                "hidden_size * sizeof(DTYPE_I));\n", "output pointer")
    kern = _one(kern, STORE,
                "                        if constexpr (tile_major) {\n"
                "                            static_assert(norm_block_vecs % 8 == 0, \"8-element pieces\");\n"
                "                            const int rr = (m_idx + r) % 16;\n"
                "                            #pragma unroll\n"
                "                            for(int h = 0; h < norm_block_vecs / 8; h++) {\n"
                "                                const int k = norm_block_id * norm_block + lane_id * "
                "norm_block_vecs + 8 * h;\n"
                "                                opus::vector_t<float, 8> v8;\n"
                "                                #pragma unroll\n"
                "                                for(int j = 0; j < 8; j++) { v8[j] = v_layer_input_f[8 * h + j]; }\n"
                "                                store_vector_nbytes<DTYPE_I, float, 8, 16, 0, false>(buffer_out, v8,\n"
                "                                    (k / 32) * 512 + (k % 32 / 8) * 128 + rr * 8 + k % 8);\n"
                "                            }\n"
                "                        } else {\n"
                "    " + STORE +
                "                        }\n", "store")
    out = [full[:first], full[red0:red1], REMAP, kern, "}  // namespace aiter\n"]
    for sfx, nw, nr, rb, nb, nt in CONFIGS:
        for var, tm, rm in VARIANTS:
            out.append(f"""
extern "C" __global__ __launch_bounds__({nw * 64}, 2) void glm53f_mhc_rms_{sfx}_{var}(
    float* post_mix, float* comb_mix, void* out, float* gemm_out_mul, float* gemm_out_sqrsum, float* hc_scale,
    float* hc_base, void* residual, void* norm_weight, int m, int n_splits, int gemm_out_mul_stride,
    int residual_stride, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float norm_eps,
    float hc_post_mult_value, int sinkhorn_repeat, int res_preshuffle)
{{
    using T = opus::bf16_t;
    aiter::mhc_pre_big_fuse_rmsnorm_body<T, {nw}, {HC}, {nr}, {HIDDEN}, {rb}, {nb}, {str(nt).lower()}, {str(bool(tm)).lower()}, {str(bool(rm)).lower()}>(
        post_mix, comb_mix, reinterpret_cast<T*>(out), gemm_out_mul, gemm_out_sqrsum, hc_scale, hc_base,
        reinterpret_cast<T*>(residual), reinterpret_cast<T*>(norm_weight), m, n_splits, gemm_out_mul_stride,
        residual_stride, rms_eps, hc_pre_eps, hc_sinkhorn_eps, norm_eps, hc_post_mult_value, sinkhorn_repeat,
        res_preshuffle);
}}
""")
    return "".join(out)


# aiter's JIT flags (aiter/jit/core.py) that matter for device code
FLAGS = ["-O3", "-std=c++20", "-fgpu-flush-denormals-to-zero", "-fno-offload-uniform-block",
         "-D__HIP_PLATFORM_AMD__=1", "-U__HIP_NO_HALF_CONVERSIONS__", "-U__HIP_NO_HALF_OPERATORS__",
         "-Wno-unused-result", "-Wno-switch-bool", "-Wno-vla-cxx-extension", "-Wno-undefined-func-template",
         "-Wno-macro-redefined", "-Wno-missing-template-arg-list-after-template-kw",
         "-mllvm", "--amdgpu-kernarg-preload-count=32", "-mllvm", "--lsr-drop-solution=1",
         "-mllvm", "-enable-post-misched=0", "-mllvm", "-amdgpu-early-inline-all=true",
         "-mllvm", "-amdgpu-function-calls=false"]


def build() -> bytes:
    """Code object (cached by source hash, like asm.build)."""
    from ..asm import BUILD_DIR, _tool

    src = source()
    hipcc = "/opt/rocm/bin/hipcc" if os.path.exists("/opt/rocm/bin/hipcc") else _tool("hipcc")
    cmd = [hipcc, "--genco", "--no-gpu-bundle-output", "--offload-arch=gfx950", *FLAGS,
           "-I", os.path.join(_aiter_root(), AITER_INC)]
    os.makedirs(BUILD_DIR, exist_ok=True)
    h = hashlib.sha1((src + " ".join(cmd)).encode()).hexdigest()[:12]
    base = os.path.join(BUILD_DIR, f"mhc_tm-{h}")
    co = base + ".co"
    if not os.path.exists(co):
        tmp = f"{base}.{os.getpid()}"
        with open(tmp + ".hip", "w") as f:
            f.write(src)
        r = subprocess.run(cmd + [tmp + ".hip", "-o", tmp + ".co"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"mhc_tm build failed ({tmp}.hip):\n" + "\n".join(
                [l for l in r.stderr.splitlines() if re.search(r"error", l)][:12] or r.stderr.splitlines()[:12]))
        os.replace(tmp + ".hip", base + ".hip")
        os.replace(tmp + ".co", co)
    with open(co, "rb") as f:
        return f.read()


def _ka():
    from ..asm import KArgs

    return KArgs(("post_mix", "ptr"), ("comb_mix", "ptr"), ("out", "ptr"), ("gemm_out_mul", "ptr"),
                 ("gemm_out_sqrsum", "ptr"), ("hc_scale", "ptr"), ("hc_base", "ptr"), ("residual", "ptr"),
                 ("norm_weight", "ptr"), ("m", "u32"), ("n_splits", "u32"), ("gemm_out_mul_stride", "u32"),
                 ("residual_stride", "u32"), ("rms_eps", "f32"), ("hc_pre_eps", "f32"), ("hc_sinkhorn_eps", "f32"),
                 ("norm_eps", "f32"), ("hc_post_mult_value", "f32"), ("sinkhorn_repeat", "u32"),
                 ("res_preshuffle", "u32"))


_kernels = {}


def config(m: int, cu_num: int = 256) -> tuple:
    """aiter's choice for hidden 4096 (MHC_PRE_BIG_FUSE_RM_KERNEL_DISPATCH)."""
    return CONFIGS[0] if m < 4 * cu_num else CONFIGS[1] if m <= 8 * cu_num else CONFIGS[2]


def mhc_pre_big_fuse_rmsnorm(post_mix, comb_mix, out, gemm_out_mul, gemm_out_sqrsum, hc_scale, hc_base, residual,
                             norm_weight, rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6, norm_eps=1e-6,
                             hc_post_mult_value=1.0, sinkhorn_repeat=20, res_preshuffle=0, *, tile_major=False,
                             remap=True, cu_num=256):
    """aiter.ops.mhc.mhc_pre_big_fuse_rmsnorm with aiter's host-side argument derivation; tile_major=True writes `out`
    tile-major (it must hold the rows rounded up to 16)."""
    import torch

    from ..asm import Kernel

    m, hc, hidden = residual.shape
    assert hc == HC and hidden == HIDDEN and not res_preshuffle and residual.dtype == torch.bfloat16
    n_splits = gemm_out_mul.size(0) if gemm_out_mul.dim() > 2 else 1
    assert out.numel() >= (-(-m // 16) * 16 if tile_major else m) * hidden
    sfx, nw, nr = config(m, cu_num)[:3]
    name = f"glm53f_mhc_rms_{sfx}_{('tm' if remap else 'tmn') if tile_major else 'rm'}"
    if name not in _kernels:
        if "img" not in _kernels:
            _kernels["img"] = build()
        _kernels[name] = Kernel(name, None, _ka(), img=_kernels["img"])
    _kernels[name](-(-m // nr), nw * 64, post_mix=post_mix, comb_mix=comb_mix, out=out, gemm_out_mul=gemm_out_mul,
                   gemm_out_sqrsum=gemm_out_sqrsum, hc_scale=hc_scale, hc_base=hc_base, residual=residual,
                   norm_weight=norm_weight, m=m, n_splits=n_splits, gemm_out_mul_stride=gemm_out_mul.stride(1),
                   residual_stride=residual.stride(0), rms_eps=rms_eps, hc_pre_eps=hc_pre_eps,
                   hc_sinkhorn_eps=hc_sinkhorn_eps, norm_eps=norm_eps, hc_post_mult_value=hc_post_mult_value,
                   sinkhorn_repeat=sinkhorn_repeat, res_preshuffle=0)
