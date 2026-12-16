// GLM-5.3-Flash KDA output norm (vLLM FusedRMSNormGated, activation "sigmoid", D = 128): y = rms_norm(x) * w *
// sigmoid(g), in place on x (as vLLM's Triton kernel).
// One row of 128 per 16-lane group (16 B per lane), 16 rows per 256-thread block; fp32 math, bf16 out.
#include <hip/hip_runtime.h>
#include <cstdint>

using bf16_t = __bf16;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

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

template <typename WT>
__device__ __forceinline__ void onorm_body(bf16_t* x, const bf16_t* g, const WT* w, int rows, int H,
                                           long long g_stride_n, float eps) {
  const int lane16 = threadIdx.x % 16;
  const int c0 = lane16 * 8;
  float wv[8];
  load_w8<WT>(w, c0, wv);
#ifndef RPI
#define RPI 1
#endif
  // RPI rows per 16-lane group per step (rows r, r + stride, ...): their loads are all in flight together.
  const int stride = gridDim.x * 16;
  for (int r0 = blockIdx.x * 16 + threadIdx.x / 16; r0 < rows; r0 += stride * RPI) {
    u32x4 xv[RPI], gv[RPI];
#pragma unroll
    for (int i = 0; i < RPI; ++i) {
      const int r = min(r0 + i * stride, rows - 1);
      const int t = r / H, hh = r - t * H;
#ifdef ONORM_NT
      // streamed once: nontemporal loads
      xv[i] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(x + static_cast<int64_t>(r) * 128 + c0));
      gv[i] = __builtin_nontemporal_load(
          reinterpret_cast<const u32x4*>(g + static_cast<int64_t>(t) * g_stride_n + hh * 128 + c0));
#else
      xv[i] = *reinterpret_cast<const u32x4*>(x + static_cast<int64_t>(r) * 128 + c0);
      gv[i] = *reinterpret_cast<const u32x4*>(g + static_cast<int64_t>(t) * g_stride_n + hh * 128 + c0);
#endif
    }
#pragma unroll
    for (int i = 0; i < RPI; ++i) {
      const int r = r0 + i * stride;
      float xf[8], gf[8];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        xf[2 * d] = __builtin_bit_cast(float, xv[i][d] << 16);
        xf[2 * d + 1] = __builtin_bit_cast(float, xv[i][d] & 0xffff0000u);
        gf[2 * d] = __builtin_bit_cast(float, gv[i][d] << 16);
        gf[2 * d + 1] = __builtin_bit_cast(float, gv[i][d] & 0xffff0000u);
      }
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) ss += xf[j] * xf[j];
#pragma unroll
      for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor(ss, m, 16);
      const float rstd = 1.0f / __builtin_sqrtf(ss / 128.0f + eps);
      u32x4 yv;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        float y2[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int j = 2 * d + u;
          const float sg = 1.0f / (1.0f + __builtin_expf(-gf[j]));
          y2[u] = xf[j] * rstd * wv[j] * sg;
        }
        yv[d] = pack_bf16(y2[0], y2[1]);
      }
#ifdef ONORM_NTS
      if (r < rows) __builtin_nontemporal_store(yv, reinterpret_cast<u32x4*>(x + static_cast<int64_t>(r) * 128 + c0));
#else
      if (r < rows) *reinterpret_cast<u32x4*>(x + static_cast<int64_t>(r) * 128 + c0) = yv;
#endif
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void onorm_sigmoid(bf16_t* x, const bf16_t* g, const float* w, int rows,
                                                                int H, long long g_stride_n, float eps) {
  onorm_body<float>(x, g, w, rows, H, g_stride_n, eps);
}
extern "C" __global__ __launch_bounds__(256) void onorm_sigmoid_wbf16(bf16_t* x, const bf16_t* g, const bf16_t* w,
                                                                      int rows, int H, long long g_stride_n,
                                                                      float eps) {
  onorm_body<bf16_t>(x, g, w, rows, H, g_stride_n, eps);
}
