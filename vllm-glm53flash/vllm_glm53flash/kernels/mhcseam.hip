// GLM-5.3-Flash mHC seam in one launch: the post fold of a sublayer output into the 4-stream residual plus the next pre
// (sum of squares, 24 mixes against hc_fn, pre / post / comb with Sinkhorn, the collapse to the layer input and its
// RMSNorm). Replaces aiter's two kernels (`mhc_fused_post_pre_gemm_sqrsum` + `mhc_pre_big_fuse_rmsnorm`) with one
// launch of NC workgroups:
//
//   stage A  workgroup c owns hidden columns [c*COLS, (c+1)*COLS) of all 4 streams; thread t takes token t (t + 256,
//            ...): R_new = the post fold (fp32, aiter's contraction order) stored bf16 (next residual), its sum of
//            squares and 24 mix partials (fp32 R_new x fp32 fn, as aiter's fp32-MFMA small-M path) ->
//            partials[t][j][c], agent-coherent stores (sc1)
//   barrier  grid-wide: per-workgroup arrival flags (sc1 store after the partials' stores completed), wave 0 of every
//            workgroup polls all NC flags (all NC workgroups resident: NC <= CUs, one per CU)
//   stage B  workgroup c takes token c (its inputs prefetched before the barrier): the partials summed, rstd, mixes,
//            pre (sigmoid + eps), post (sigmoid * mult), comb (softmax + eps, column normalize, Sinkhorn repeat - 1),
//            the collapse sum_h bf16(R_new_h) * pre_h (R_new recomputed from the inputs, same arithmetic as stage A)
//            -> bf16, its RMSNorm (bf16((x w) rstd)) -> layer input.
//
// Split-K sums (sum of squares, mixes) differ from aiter's in split and order only; elementwise steps follow aiter's
// HIP kernels (mhc_kernels.cu). Debug flags: SEAM_NO_A / SEAM_NO_BAR / SEAM_NO_B (wrong output).
#include <hip/hip_runtime.h>
#include <cstdint>

namespace mhcseam {

constexpr int H = 4096;
constexpr int HC = 4;
constexpr int NMIX = 24;
constexpr int NP = NMIX + 1;            // + sum of squares
constexpr int NPAD = 28;                // floats per (workgroup, token) partial: 7 x 16 bytes
constexpr int NC = 256;                 // workgroups
constexpr int COLS = H / NC;            // 16 hidden columns per workgroup
constexpr int THREADS = 256;
constexpr int PER = H / THREADS;        // stage-B columns per thread
constexpr int FLAG0 = 64;
constexpr int PREF_CHUNKS = 40;         // 1 KB chunks: x row 8, residual rows 32               // bar[FLAG0 + c * 16]: workgroup c's arrival flag

__device__ __forceinline__ float bf2f(uint32_t v16) { return __uint_as_float(v16 << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {   // round to nearest even (gfx950: v_cvt_pk_bf16_f32)
  return __builtin_bit_cast(uint16_t, static_cast<__bf16>(f));
}
__device__ __forceinline__ void st_sc1(float* p, float v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float ld_sc1(const float* p) {
  return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
typedef float f4v __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void st4_sc1(float* p, float a, float b, float c, float d) {
  f4v v = {a, b, c, d};
  asm volatile("global_store_dwordx4 %0, %1, off sc1" ::"v"(p), "v"(v) : "memory");
}
typedef unsigned v4u __attribute__((ext_vector_type(4)));
#define DPP(x, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), ctrl, 0xf, 0xf, false))
__device__ __forceinline__ float row_sum16(float x) {   // every lane: the sum of its 16-lane row
  x += DPP(x, 0x128);
  x += DPP(x, 0x124);
  x += DPP(x, 0x122);
  return x + DPP(x, 0x121);
}
__device__ __forceinline__ float wave_sum(float x) {    // uniform: the wave's sum
  x = row_sum16(x);
  const int xi = __float_as_int(x);
  return (__int_as_float(__builtin_amdgcn_readlane(xi, 0)) + __int_as_float(__builtin_amdgcn_readlane(xi, 16))) +
         (__int_as_float(__builtin_amdgcn_readlane(xi, 32)) + __int_as_float(__builtin_amdgcn_readlane(xi, 48)));
}
__device__ __forceinline__ void wait_vm0() { __builtin_amdgcn_s_waitcnt(0x0F70); }   // vmcnt(0) (gfx9 encoding)

struct Params {
  const uint16_t* x;        // [n, H] bf16 sublayer output (reduced)
  const uint16_t* res;      // [n, HC, H] bf16 residual in
  const float* post_in;     // [n, HC]
  const float* comb_in;     // [n, HC, HC]
  const float* fn;          // [NMIX, HC*H] fp32
  const float* hc_scale;    // [3]
  const float* hc_base;     // [NMIX]
  const uint16_t* norm_w;   // [H] bf16
  uint16_t* res_out;        // [n, HC, H] bf16
  float* post_out;          // [n, HC]
  float* comb_out;          // [n, HC, HC]
  uint16_t* out;            // [n, H] bf16 normed layer input
  float* partials;          // [n, NC, NPAD]
  unsigned* bar;            // [0] generation, [FLAG0 + c * 16] flags
  int n;
  float rms_eps, pre_eps, sk_eps, post_mult, norm_eps;
  int sk_repeat;
};

// aiter's post fold: fma(x, post_o, r0 * comb[0][o]) then fma(r_h, comb[h][o], .) for h = 1..3
__device__ __forceinline__ float fold(float xv, const float rv[HC], const float* post, const float* comb, int o) {
  float a = rv[0] * comb[0 * HC + o];
  a = __builtin_fmaf(xv, post[o], a);
#pragma unroll
  for (int h = 1; h < HC; ++h) a = __builtin_fmaf(rv[h], comb[h * HC + o], a);
  return a;
}

__global__ __launch_bounds__(THREADS, 1) void seam_kernel(Params p) {
  __shared__ __attribute__((aligned(16))) float s_fn[NMIX * HC * COLS];   // 6 KB: [j][k = o*16 + cc]
  __shared__ __attribute__((aligned(16))) float s_r[64 * HC * COLS];      // 16 KB: a 64-token chunk's R_new [t][k]
  __shared__ float s_sq[64];
  __shared__ float s_red[THREADS / 64][32];
  __shared__ float s_mix[32];
  __shared__ float s_pre[HC];
  __shared__ __attribute__((aligned(16))) uint16_t s_pref[PREF_CHUNKS * 512];   // 40 KB: x | residual x4

  const int tid = threadIdx.x, c = blockIdx.x, col0 = c * COLS;
  const int n = p.n;
  const unsigned gen = __hip_atomic_load(p.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const __amdgpu_buffer_rsrc_t prs = __builtin_amdgcn_make_buffer_rsrc(p.partials, (short)0, 0x7fffffff, 0x00020000);
  for (int i = tid; i < NMIX * HC * (COLS / 4); i += THREADS) {
    int j = i / (HC * COLS / 4), o = (i / (COLS / 4)) % HC, q = i % (COLS / 4);
    *reinterpret_cast<float4*>(s_fn + j * HC * COLS + o * COLS + q * 4) =
        *reinterpret_cast<const float4*>(p.fn + size_t(j) * HC * H + size_t(o) * H + col0 + q * 4);
  }
  // stage-B prefetch (token c) straight into LDS (global_load_lds, no registers held across stage A): the x row,
  // the 4 residual rows, the norm weight; post / comb in registers
  const int tb = c;
  float bpc[HC + HC * HC];
  if (tb < n) {
    const int w = tid >> 6, l = tid & 63;
#pragma unroll
    for (int i = 0; i < PREF_CHUNKS / 4; ++i) {
      const int g = i * 4 + w;   // 1 KB chunk
      const char* src = g < 8 ? reinterpret_cast<const char*>(p.x + size_t(tb) * H) + g * 1024
                              : reinterpret_cast<const char*>(p.res + size_t(tb) * HC * H) + (g - 8) * 1024;
      __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)(void*)(src + l * 16),
                                       (__attribute__((address_space(3))) void*)(s_pref + g * 512), 16, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < HC; ++k) bpc[k] = p.post_in[tb * HC + k];
#pragma unroll
    for (int k = 0; k < HC * HC; ++k) bpc[HC + k] = p.comb_in[tb * HC * HC + k];
  }
  __syncthreads();
#ifndef SEAM_NO_A
  // ---- stage A, a 64-token chunk at a time: elementwise (item = (token, column): R_new for the 4 streams, the
  // next residual, the sum of squares), then the 24 mixes on MFMA (wave w: token tile w; v_mfma_f32_16x16x4f32,
  // A = R_new [16 tokens x 4 k] from LDS, B = fn [4 k x 16 mixes], 16 k steps, 2 mix tiles), then the partial rows
  const int lane64 = tid & 63, wave = tid >> 6;
  for (int t0 = 0; t0 < n; t0 += 64) {
    const int nt = min(64, n - t0);
    {
      // item = (token, 4-column group): 64 tokens x 4 groups = one per thread
      const int tl = tid >> 2, g4 = tid & 3, cb = col0 + g4 * 4;
      float sq = 0.f;
      if (tl < nt) {
        const int t = t0 + tl;
        const uint2 xq = *reinterpret_cast<const uint2*>(p.x + size_t(t) * H + cb);
        uint2 rq[HC];
#pragma unroll
        for (int h = 0; h < HC; ++h) rq[h] = *reinterpret_cast<const uint2*>(p.res + (size_t(t) * HC + h) * H + cb);
        float pc[HC + HC * HC];
        const float4 a4 = *reinterpret_cast<const float4*>(p.post_in + t * HC);
        pc[0] = a4.x; pc[1] = a4.y; pc[2] = a4.z; pc[3] = a4.w;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 b4 = *reinterpret_cast<const float4*>(p.comb_in + t * HC * HC + q * 4);
          pc[HC + 4 * q] = b4.x; pc[HC + 4 * q + 1] = b4.y; pc[HC + 4 * q + 2] = b4.z; pc[HC + 4 * q + 3] = b4.w;
        }
        float r[HC][4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t xw = e < 2 ? xq.x : xq.y;
          const float xv = bf2f((xw >> ((e & 1) * 16)) & 0xffffu);
          float rv[HC];
#pragma unroll
          for (int h = 0; h < HC; ++h) {
            const uint32_t rw = e < 2 ? rq[h].x : rq[h].y;
            rv[h] = bf2f((rw >> ((e & 1) * 16)) & 0xffffu);
          }
#pragma unroll
          for (int o = 0; o < HC; ++o) {
            r[o][e] = fold(xv, rv, pc, pc + HC, o);
            sq = __builtin_fmaf(r[o][e], r[o][e], sq);
          }
        }
#pragma unroll
        for (int o = 0; o < HC; ++o) {
          *reinterpret_cast<float4*>(s_r + tl * (HC * COLS) + o * COLS + g4 * 4) = make_float4(r[o][0], r[o][1], r[o][2], r[o][3]);
          *reinterpret_cast<uint2*>(p.res_out + (size_t(t) * HC + o) * H + cb) =
              make_uint2(f2bf(r[o][0]) | (f2bf(r[o][1]) << 16), f2bf(r[o][2]) | (f2bf(r[o][3]) << 16));
        }
      }
      sq += DPP(sq, 0xB1);
      sq += DPP(sq, 0x4E);   // the token's 4 groups (a quad)
      if (tl < nt && g4 == 0) s_sq[tl] = sq;
    }
    __syncthreads();
    f4v d0 = {0.f, 0.f, 0.f, 0.f}, d1 = {0.f, 0.f, 0.f, 0.f};
    const int m = lane64 & 15, kq = lane64 >> 4;
    if (wave * 16 < nt) {
#pragma unroll
      for (int kk = 0; kk < (HC * COLS) / 4; ++kk) {
        const int k = kk * 4 + kq;
        const float a = s_r[(wave * 16 + m) * (HC * COLS) + k];
        const float b0 = s_fn[m * (HC * COLS) + k];
        const float b1 = m + 16 < NMIX ? s_fn[(m + 16) * (HC * COLS) + k] : 0.f;
        d0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b0, d0, 0, 0, 0);
        d1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b1, d1, 0, 0, 0);
      }
    }
    __syncthreads();   // s_r -> partial rows [64][NPAD] (aliased)
    float* s_out = s_r;
    if (wave * 16 < nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tl = wave * 16 + kq * 4 + i;
        s_out[tl * NPAD + m] = d0[i];
        if (m + 16 < NMIX) s_out[tl * NPAD + m + 16] = d1[i];
      }
    }
    if (tid < 64) {
      s_out[tid * NPAD + NMIX] = tid < nt ? s_sq[tid] : 0.f;
      s_out[tid * NPAD + NMIX + 1] = 0.f;
      s_out[tid * NPAD + NMIX + 2] = 0.f;
      s_out[tid * NPAD + NMIX + 3] = 0.f;
    }
    __syncthreads();
    for (int it = tid; it < nt * (NPAD / 4); it += THREADS) {
      const int tl = it / (NPAD / 4), q = it % (NPAD / 4);
      const float4 f = *reinterpret_cast<const float4*>(s_out + tl * NPAD + q * 4);
      v4u dd = {__float_as_uint(f.x), __float_as_uint(f.y), __float_as_uint(f.z), __float_as_uint(f.w)};
      __builtin_amdgcn_raw_buffer_store_b128(dd, prs, int(((size_t(t0 + tl) * NC + c) * NPAD + q * 4) * 4), 0, 16);
    }
    __syncthreads();
  }
#endif
#ifndef SEAM_NO_BAR
  // ---- barrier
  wait_vm0();
  __syncthreads();
  if (tid == 0) __hip_atomic_store(p.bar + FLAG0 + c * 16, gen + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  if (tid < 64) {
    for (;;) {
      bool ok = true;
#pragma unroll
      for (int i = 0; i < NC / 64; ++i)
        ok &= __hip_atomic_load(p.bar + FLAG0 + (tid + 64 * i) * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) ==
              gen + 1;
      if (__all(ok)) break;
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  if (c == 0 && tid == 0) __hip_atomic_store(p.bar, gen + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
#ifdef SEAM_NO_B
  return;
#endif
  // ---- stage B (token tb; the host keeps n <= NC)
  if (tb >= n) return;
  const int lane = tid & 63, wv = tid >> 6;
  {
    float v[NPAD];
    const int off = int((size_t(tb) * NC + tid) * NPAD * 4);
#pragma unroll
    for (int q = 0; q < NPAD / 4; ++q) {
      v4u d = __builtin_amdgcn_raw_buffer_load_b128(prs, off + q * 16, 0, 16);   // sc1
      v[4 * q] = __uint_as_float(d.x); v[4 * q + 1] = __uint_as_float(d.y);
      v[4 * q + 2] = __uint_as_float(d.z); v[4 * q + 3] = __uint_as_float(d.w);
    }
#pragma unroll
    for (int j = 0; j < NP; ++j) v[j] = wave_sum(v[j]);
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < NP; ++j) s_red[wv][j] = v[j];
    }
  }
  __syncthreads();
  if (tid < NP) s_mix[tid] = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
  __syncthreads();
  if (tid < 64) {
    const float rstd = rsqrtf(s_mix[NMIX] / float(HC * H) + p.rms_eps);
    if (tid < HC) {
      float z = s_mix[tid] * rstd;
      s_pre[tid] = 1.0f / (1.0f + __expf(-(z * p.hc_scale[0] + p.hc_base[tid]))) + p.pre_eps;
      float zp = s_mix[HC + tid] * rstd;
      p.post_out[tb * HC + tid] = 1.0f / (1.0f + __expf(-(zp * p.hc_scale[1] + p.hc_base[HC + tid]))) * p.post_mult;
    }
    float cm = 0.f;
    if (tid < HC * HC) cm = s_mix[2 * HC + tid] * rstd * p.hc_scale[2] + p.hc_base[2 * HC + tid];
    auto rmax = [](float a) { a = fmaxf(a, DPP(a, 0xB1)); return fmaxf(a, DPP(a, 0x4E)); };
    auto rsum = [](float a) { a += DPP(a, 0xB1); return a + DPP(a, 0x4E); };
    auto csum = [](float a) { a += DPP(a, 0x128); return a + DPP(a, 0x124); };
    cm = expf(cm - rmax(cm));
    cm = cm / rsum(cm) + p.sk_eps;
    cm = cm / (csum(cm) + p.sk_eps);
#ifndef SEAM_B_NOSK
    for (int i = 0; i < p.sk_repeat - 1; ++i) {
      cm = cm * __builtin_amdgcn_rcpf(rsum(cm) + p.sk_eps);
      cm = cm * __builtin_amdgcn_rcpf(csum(cm) + p.sk_eps);
    }
#endif
    if (tid < HC * HC) p.comb_out[tb * HC * HC + tid] = cm;
  }
  __syncthreads();
#ifdef SEAM_B_NOCOLL
  return;
#endif
  float li[PER];
  float sumsq = 0.f;
  const float pre0 = s_pre[0], pre1 = s_pre[1], pre2 = s_pre[2], pre3 = s_pre[3];
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int col = tid + k * THREADS;
    const float xk = bf2f(s_pref[col]);
    float rr[HC] = {bf2f(s_pref[H + col]), bf2f(s_pref[2 * H + col]), bf2f(s_pref[3 * H + col]),
                    bf2f(s_pref[4 * H + col])};
    float w0 = bf2f(f2bf(fold(xk, rr, bpc, bpc + HC, 0))) * pre0;
    float w1 = bf2f(f2bf(fold(xk, rr, bpc, bpc + HC, 1))) * pre1;
    float w2 = bf2f(f2bf(fold(xk, rr, bpc, bpc + HC, 2))) * pre2;
    float w3 = bf2f(f2bf(fold(xk, rr, bpc, bpc + HC, 3))) * pre3;
    float s = (w0 + w1) + (w2 + w3);
    sumsq = __builtin_fmaf(s, s, sumsq);
    li[k] = bf2f(f2bf(s));
  }
  sumsq = wave_sum(sumsq);
  if (lane == 0) s_red[wv][31] = sumsq;
  __syncthreads();
  const float rn = rsqrtf(((s_red[0][31] + s_red[1][31]) + (s_red[2][31] + s_red[3][31])) / float(H) + p.norm_eps);
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int col = tid + k * THREADS;
    p.out[size_t(tb) * H + col] = uint16_t(f2bf(li[k] * bf2f(p.norm_w[col]) * rn));
  }
}

}  // namespace mhcseam

extern "C" int mhcseam_launch(const void* x, const void* res, const float* post_in, const float* comb_in,
                              const float* fn, const float* hc_scale, const float* hc_base, const void* norm_w,
                              void* res_out, float* post_out, float* comb_out, void* out, float* partials,
                              unsigned* bar, int n, float rms_eps, float pre_eps, float sk_eps, float post_mult,
                              float norm_eps, int sk_repeat, hipStream_t stream) {
  using namespace mhcseam;
  if (n < 1 || n > NC) return -1;
  Params p{};
  p.x = static_cast<const uint16_t*>(x);
  p.res = static_cast<const uint16_t*>(res);
  p.post_in = post_in;
  p.comb_in = comb_in;
  p.fn = fn;
  p.hc_scale = hc_scale;
  p.hc_base = hc_base;
  p.norm_w = static_cast<const uint16_t*>(norm_w);
  p.res_out = static_cast<uint16_t*>(res_out);
  p.post_out = post_out;
  p.comb_out = comb_out;
  p.out = static_cast<uint16_t*>(out);
  p.partials = partials;
  p.bar = bar;
  p.n = n;
  p.rms_eps = rms_eps;
  p.pre_eps = pre_eps;
  p.sk_eps = sk_eps;
  p.post_mult = post_mult;
  p.norm_eps = norm_eps;
  p.sk_repeat = sk_repeat;
  hipLaunchKernelGGL(seam_kernel, dim3(NC), dim3(THREADS), 0, stream, p);
  return int(hipGetLastError());
}

extern "C" int mhcseam_nc() { return mhcseam::NC; }
extern "C" int mhcseam_pstride() { return mhcseam::NPAD; }
