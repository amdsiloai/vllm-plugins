// GLM-5.3-Flash KDA output gate projection fused into the output norm:
//   g[t, h, :] = g_a[t, :] @ W_gb[h*128 : h*128+128, :]^T      (g_b_proj, K = 128, rounded to bf16 as GLM's GEMM)
//   x[t, h, :] = rms_norm(x[t, h, :]) * w * sigmoid(g[t, h, :])  (FusedRMSNormGated "sigmoid", in place, as onorm.hip)
// The [T, 64 x 128] bf16 g tensor never goes to HBM: each block takes one head and a range of tokens, holds the head's
// [128 x 128] weight slice in registers (MFMA A operand; wave w: channels 32w..32w+31), computes NS x 16 tokens of g
// per iteration by v_mfma_f32_16x16x32_bf16 (D[c, t], B operand = g_a rows), stages it as bf16 in LDS (double
// buffered), and runs onorm.hip's row math (16 lanes per row, 16 B per lane, fp32) on it.
#include <hip/hip_runtime.h>
#include <cstdint>

using bf16_t = __bf16;
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

#ifndef NS
#define NS 4  // 16-token MFMA subtiles per iteration
#endif
#define TS (16 * NS)
#ifndef NW
#define NW 4  // waves per block: wave w holds channels (128 / NW) w.. of the head's weight
#endif
#define CT (8 / NW)          // 16-channel MFMA tiles per wave
#define RPT (4 * NS / NW)    // norm-phase rows per thread per tile (16 lanes per row)
static_assert(RPT >= 1, "NS >= NW / 4");
#define LDP 136
#ifdef XHM  // diagnostic: x read head-major ([H, T, 128]), contiguous per block
#define XROW(r) (static_cast<int64_t>(h) * T + (r))
#else
#define XROW(r) (static_cast<int64_t>(r) * H + h)
#endif
#ifndef WPE
#define WPE 3  // waves per SIMD the register budget is set for
#endif  // LDS row pitch in bf16 (272 B: 16 B aligned, write conflicts <= 2-way)

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  bf16_t lo = static_cast<bf16_t>(a), hi = static_cast<bf16_t>(b);
  return static_cast<uint32_t>(__builtin_bit_cast(uint16_t, lo)) |
         (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, hi)) << 16);
}

template <typename WT>
__device__ __forceinline__ void load_w8(const WT* w, int c0, float* wv);
template <>
__device__ __forceinline__ void load_w8<float>(const float* w, int c0, float* wv) {
  const f32x4 w0 = *reinterpret_cast<const f32x4*>(w + c0);
  const f32x4 w1 = *reinterpret_cast<const f32x4*>(w + c0 + 4);
  for (int j = 0; j < 4; ++j) wv[j] = w0[j], wv[4 + j] = w1[j];
}
template <>
__device__ __forceinline__ void load_w8<bf16_t>(const bf16_t* w, int c0, float* wv) {
  const u32x4 v = *reinterpret_cast<const u32x4*>(w + c0);
  for (int d = 0; d < 4; ++d) {
    wv[2 * d] = __builtin_bit_cast(float, v[d] << 16);
    wv[2 * d + 1] = __builtin_bit_cast(float, v[d] & 0xffff0000u);
  }
}

template <typename WT, bool GONLY = false>  // GONLY: the projection alone, g written to x's layout
__device__ __forceinline__ void gbnorm_body(bf16_t* __restrict__ x, const bf16_t* __restrict__ ga,
                                            const bf16_t* __restrict__ W, const WT* __restrict__ nw, int T, int H,
                                            long long ga_stride, int tpb, float eps) {
  __shared__ __attribute__((aligned(16))) bf16_t gs[2][TS * LDP];
  const int tid = threadIdx.x, lane = tid & 63, wv = tid >> 6;
#ifdef HEAD_SLOW
  const int h = blockIdx.y;
  const int tbeg = blockIdx.x * tpb;
#else
  const int h = blockIdx.x;
  const int tbeg = blockIdx.y * tpb;
#endif
  if (tbeg >= T) return;
  const int tend = min(tbeg + tpb, T);
  const int l16 = lane & 15, lq = lane >> 4;

  bf16x8 Wr[CT][4];
#pragma unroll
  for (int ct = 0; ct < CT; ++ct)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      Wr[ct][ks] = *reinterpret_cast<const bf16x8*>(
          W + static_cast<int64_t>(h * 128 + 16 * CT * wv + 16 * ct + l16) * 128 + 32 * ks + 8 * lq);
  const int c0 = (tid & 15) * 8;
  const int rq = tid >> 4;  // 0 .. 4 NW - 1
  float wn[8];
  load_w8<WT>(nw, c0, wn);

  // Software pipeline: the next tile's g_a rows are loaded right after this tile's MFMAs (into the same registers),
  // and each x row of the next tile right after this tile's norm consumed that register.
  auto load_x = [&](u32x4& v, int t) {
    const int r = min(t, T - 1);
#ifdef XNT  // x streamed once: nontemporal loads / stores
    v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(x + XROW(r) * 128 + c0));
#else
    v = *reinterpret_cast<const u32x4*>(x + XROW(r) * 128 + c0);
#endif
  };
  auto load_b = [&](bf16x8* b, int t) {
    const int tr = min(t, T - 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      b[ks] = *reinterpret_cast<const bf16x8*>(ga + static_cast<int64_t>(tr) * ga_stride + 32 * ks + 8 * lq);
  };
  u32x4 xv[RPT];
#ifdef ALDS
  // ALDS: the tile's g_a rows go through LDS once per block (not loaded by every wave); the next-but-one tile's rows
  // are prefetched into NA registers per thread and written to the other buffer during this tile.
  __shared__ __attribute__((aligned(16))) bf16_t sa[2][TS * LDP];
  constexpr int NA = TS * 16 / (64 * NW);   // 16 B chunks per thread per tile
  u32x4 ap[NA];
  auto load_a = [&](int t) {
#pragma unroll
    for (int i = 0; i < NA; ++i) {
      const int q = tid + 64 * NW * i;
      const int tr = min(t + q / 16, T - 1);
      ap[i] = *reinterpret_cast<const u32x4*>(ga + static_cast<int64_t>(tr) * ga_stride + 8 * (q % 16));
    }
  };
  auto store_a = [&](bf16_t* dst) {
#pragma unroll
    for (int i = 0; i < NA; ++i) {
      const int q = tid + 64 * NW * i;
      *reinterpret_cast<u32x4*>(dst + (q / 16) * LDP + 8 * (q % 16)) = ap[i];
    }
  };
  load_a(tbeg);
  store_a(sa[0]);
  if (tbeg + TS < tend) load_a(tbeg + TS);
  __syncthreads();
#else
  bf16x8 Bv[NS][4];
#pragma unroll
  for (int s = 0; s < NS; ++s) load_b(Bv[s], tbeg + 16 * s + l16);
#endif
  if constexpr (!GONLY) {
#pragma unroll
    for (int i = 0; i < RPT; ++i) load_x(xv[i], tbeg + rq + 4 * NW * i);
  }
  int buf = 0;
  for (int t0 = tbeg; t0 < tend; t0 += TS) {
    const bool more = t0 + TS < tend;
    bf16_t* g = gs[buf];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#ifdef ALDS
      bf16x8 Bs[4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        Bs[ks] = *reinterpret_cast<const bf16x8*>(sa[buf] + (16 * s + l16) * LDP + 32 * ks + 8 * lq);
#else
      bf16x8* Bs = Bv[s];
#endif
#pragma unroll
      for (int ct = 0; ct < CT; ++ct) {
        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(Wr[ct][ks], Bs[ks], acc, 0, 0, 0);
        // lane: token 16 s + l16, channels 16 CT wv + 16 ct + 4 lq + {0..3}
        u32x2 p;
        p[0] = pack_bf16(acc[0], acc[1]);
        p[1] = pack_bf16(acc[2], acc[3]);
        *reinterpret_cast<u32x2*>(g + (16 * s + l16) * LDP + 16 * CT * wv + 16 * ct + 4 * lq) = p;
      }
#ifndef ALDS
      if (more) load_b(Bv[s], t0 + TS + 16 * s + l16);
#endif
    }
#ifdef ALDS
    if (more) {
      store_a(sa[buf ^ 1]);
      if (t0 + 2 * TS < tend) load_a(t0 + 2 * TS);
    }
#endif
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      const int j = rq + 4 * NW * i;
      const int r = t0 + j;
      const u32x4 gv = *reinterpret_cast<const u32x4*>(g + j * LDP + c0);
      if constexpr (GONLY) {
#ifdef XNT
        if (r < tend) __builtin_nontemporal_store(gv, reinterpret_cast<u32x4*>(x + XROW(r) * 128 + c0));
#else
        if (r < tend) *reinterpret_cast<u32x4*>(x + XROW(r) * 128 + c0) = gv;
#endif
        continue;
      }
      float xf[8], gf[8];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        xf[2 * d] = __builtin_bit_cast(float, xv[i][d] << 16);
        xf[2 * d + 1] = __builtin_bit_cast(float, xv[i][d] & 0xffff0000u);
        gf[2 * d] = __builtin_bit_cast(float, gv[d] << 16);
        gf[2 * d + 1] = __builtin_bit_cast(float, gv[d] & 0xffff0000u);
      }
      if (more) load_x(xv[i], t0 + TS + j);
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += xf[k] * xf[k];
#pragma unroll
      for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor(ss, m, 16);
      const float rstd = 1.0f / __builtin_sqrtf(ss / 128.0f + eps);
      u32x4 yv;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        float y2[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int k = 2 * d + u;
#ifdef EXACT_SIG
          const float sg = 1.0f / (1.0f + __builtin_expf(-gf[k]));
#else  // v_exp_f32 + v_rcp_f32 instead of the IEEE expf / division sequences
          const float sg = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(gf[k] * -1.4426950408889634f));
#endif
          y2[u] = xf[k] * rstd * wn[k] * sg;
        }
        yv[d] = pack_bf16(y2[0], y2[1]);
      }
#ifdef XNT
      if (r < tend) __builtin_nontemporal_store(yv, reinterpret_cast<u32x4*>(x + XROW(r) * 128 + c0));
#else
      if (r < tend) *reinterpret_cast<u32x4*>(x + XROW(r) * 128 + c0) = yv;
#endif
    }
    buf ^= 1;
  }
}

extern "C" __global__ __launch_bounds__(64 * NW) __attribute__((amdgpu_waves_per_eu(WPE))) void gbnorm_sigmoid(bf16_t* x, const bf16_t* ga, const bf16_t* W,
                                                                 const float* nw, int T, int H, long long ga_stride,
                                                                 int tpb, float eps) {
  gbnorm_body<float>(x, ga, W, nw, T, H, ga_stride, tpb, eps);
}
extern "C" __global__ __launch_bounds__(64 * NW) __attribute__((amdgpu_waves_per_eu(WPE))) void gbnorm_sigmoid_wbf16(bf16_t* x, const bf16_t* ga, const bf16_t* W,
                                                                       const bf16_t* nw, int T, int H,
                                                                       long long ga_stride, int tpb, float eps) {
  gbnorm_body<bf16_t>(x, ga, W, nw, T, H, ga_stride, tpb, eps);
}
// The projection alone (GLM's f_b_proj: out [T, H x 128] bf16 = ga @ W^T), same tiling.
#ifndef WPE_G
#define WPE_G 5
#endif
extern "C" __global__ __launch_bounds__(64 * NW) __attribute__((amdgpu_waves_per_eu(WPE_G))) void gb_gemm(
    bf16_t* out, const bf16_t* ga, const bf16_t* W, const float* unused, int T, int H, long long ga_stride, int tpb,
    float eps) {
  gbnorm_body<float, true>(out, ga, W, unused, T, H, ga_stride, tpb, eps);
}
