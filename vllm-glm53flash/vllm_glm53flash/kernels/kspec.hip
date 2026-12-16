// KDA MTP verify recurrence, one state row group per lane.
// Same semantics and memory layout as kda_spec.py::_kda_spec with BV 64: one workgroup per (sequence, head, half
// of V = 64 state rows); the state after token 0 goes to slot idx[n, 0], the draft tokens' raw bf16 inputs (v rows,
// then this block's own copy of k / g / beta) into their slots idx[n, t], and the previous step's accepted drafts
// (slots idx[n, 1 .. nacc - 1]) are replayed first.
//
// Layout: a group of KS lanes owns R state rows; lane c of the group holds columns {8 c + 8 KS j + e} (j < 128 / (8
// KS), e < 8) of those rows in fp32 registers, so h k and h q are in-thread dot products plus a log2(KS)-step DPP
// reduction, and h += v' k^T is in-thread FMAs. The per-step vectors (normalized k, decay exp(gate), normalized q
// times scale, sigmoid(beta), v rows) are computed once by wave 0 into LDS before the serial chain.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace kspec {

struct Params {
  const uint16_t *q, *k, *v, *g, *beta;
  uint16_t *o;
  void *h;
  const int *idx, *nacc, *cu;
  const float *a_log, *g_bias;
  long long s_slot, a_slot;  // slot strides: state elements, bf16 elements
  int s_idx, sq, sk, sv, sg, sb, so, H;
  float scale, lb;
  long long raw_off;  // bf16 elements from a slot's start to its draft inputs (prefix caching: the page padding)
};

typedef float f2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf2f(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ uint32_t f2bf(float f) {  // round to nearest even (finite values)
  uint32_t u = __float_as_uint(f);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

template <int CTRL>
__device__ __forceinline__ float movdpp(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), CTRL, 0xf, 0xf, false));
}

template <int KS>
__device__ __forceinline__ float group_sum(float x) {
  if (KS >= 2) x += movdpp<0xB1>(x);   // quad_perm [1,0,3,2]
  if (KS >= 4) x += movdpp<0x4E>(x);   // quad_perm [2,3,0,1]
  if (KS >= 8) x += movdpp<0x141>(x);  // row_half_mirror
  if (KS >= 16) x += movdpp<0x140>(x); // row_mirror
  return x;
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for (int m = 32; m >= 1; m >>= 1) x += __shfl_xor(x, m, 64);
  return x;
}

template <typename ST>
struct SIO;
template <>
struct SIO<uint16_t> {  // bf16 state: 8 columns = one 16 B load
  static __device__ __forceinline__ void load8(const uint16_t* p, float* d) {
    uint4 u = *reinterpret_cast<const uint4*>(p);
    uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      d[2 * i] = __uint_as_float(w[i] << 16);
      d[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
  }
  static __device__ __forceinline__ void store8(uint16_t* p, const float* s) {
    uint4 u;
    u.x = f2bf(s[0]) | (f2bf(s[1]) << 16);
    u.y = f2bf(s[2]) | (f2bf(s[3]) << 16);
    u.z = f2bf(s[4]) | (f2bf(s[5]) << 16);
    u.w = f2bf(s[6]) | (f2bf(s[7]) << 16);
    *reinterpret_cast<uint4*>(p) = u;
  }
};
template <>
struct SIO<float> {
  static __device__ __forceinline__ void load8(const float* p, float* d) {
    float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w; d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
  }
  static __device__ __forceinline__ void store8(float* p, const float* s) {
    *reinterpret_cast<float4*>(p) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(s[4], s[5], s[6], s[7]);
  }
};

template <typename ST, int R, int KS, int MS, int MODE = 0>  // MODE (debug): 1 state only, 2 no state traffic, 3 no prep
__device__ __forceinline__ void run(const Params& p) {
  constexpr int K = 128, MV = 2 * MS - 1;
  constexpr int NJ = K / (8 * KS), NC = 8 * NJ, NC2 = NC / 2;
  __shared__ float4 s_k[MV][K / 4], s_e[MV][K / 4], s_q[MS][K / 4];
  __shared__ float s_v[MV][64];
  __shared__ float s_b[MV];

  const int bid = blockIdx.x;
  const int iv = bid & 1, ih = (bid >> 1) % p.H, in = (bid >> 1) / p.H;
  const int tid = threadIdx.x;
  const long long bos = p.cu[in];
  const int T = p.cu[in + 1] - (int)bos;
  if (T <= 0) return;
  const int* ix = p.idx + (long long)in * p.s_idx;
  const long long slot = ix[0];
  if (slot <= 0) return;
  const int nrep = p.nacc[in] - 1;
  const int ns = nrep + T;

  // the state rows: issue the loads first
  const int gi = tid / KS, c = tid % KS;
  const int row0 = iv * 64 + gi * R;
  ST* hp = reinterpret_cast<ST*>(p.h) + slot * p.s_slot + (long long)ih * K * K;
  f2 h[R][NC2];
#pragma unroll
  for (int i = 0; i < R; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      float t8[8];
      if (MODE == 2) {
#pragma unroll
        for (int e = 0; e < 8; ++e) t8[e] = (tid + e + i * j) * 1e-6f;
      } else {
        SIO<ST>::load8(hp + (row0 + i) * K + 8 * c + 8 * KS * j, t8);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) h[i][4 * j + e] = f2{t8[2 * e], t8[2 * e + 1]};
    }

  uint16_t* ha = reinterpret_cast<uint16_t*>(p.h) + p.raw_off;
  const int o_a = ih * (K + 2 * (2 * K + 1)), o_kgb = K + iv * (2 * K + 1);
  if (MODE == 1) {
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        float t8[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) { t8[2 * e] = h[i][4 * j + e].x; t8[2 * e + 1] = h[i][4 * j + e].y; }
        SIO<ST>::store8(hp + (row0 + i) * K + 8 * c + 8 * KS * j, t8);
      }
    return;
  }
  if (MODE != 3 && tid < 64) {  // wave 0: the per-step vectors into LDS, the drafts' raw inputs into their slots
    // straight-line over all MV steps (invalid steps computed on zeros) so the 2 x MV wave sums interleave
    const int l = tid, e0 = 2 * l;
    const float A = __expf(p.a_log[ih]);
    const float gb0 = p.g_bias[ih * K + e0], gb1 = p.g_bias[ih * K + e0 + 1];
    uint32_t rk[MV], rg[MV], rq[MS], rv[MV], rb[MV];
#pragma unroll
    for (int s = 0; s < MV; ++s) {
      rk[s] = rg[s] = rv[s] = rb[s] = 0;
      if (s < nrep) {
        const uint16_t* pa = ha + (long long)ix[s + 1] * p.a_slot + o_a;
        rk[s] = pa[o_kgb + e0] | ((uint32_t)pa[o_kgb + e0 + 1] << 16);
        rg[s] = pa[o_kgb + K + e0] | ((uint32_t)pa[o_kgb + K + e0 + 1] << 16);
        rb[s] = pa[o_kgb + 2 * K];
        rv[s] = pa[iv * 64 + l];
      } else if (s < ns) {
        const long long tok = bos + (s - nrep);
        rk[s] = *reinterpret_cast<const uint32_t*>(p.k + tok * p.sk + ih * K + e0);
        rg[s] = *reinterpret_cast<const uint32_t*>(p.g + tok * p.sg + ih * K + e0);
        rb[s] = p.beta[tok * p.sb + ih];
        rv[s] = p.v[tok * p.sv + ih * K + iv * 64 + l];
      }
    }
#pragma unroll
    for (int t = 0; t < MS; ++t) {
      rq[t] = 0;
      if (t < T) rq[t] = *reinterpret_cast<const uint32_t*>(p.q + (bos + t) * p.sq + ih * K + e0);
    }
    float kx[MV][2], qx[MS][2], ss[MV + MS];
#pragma unroll
    for (int s = 0; s < MV; ++s) {
      kx[s][0] = bf2f(rk[s] & 0xffff); kx[s][1] = bf2f(rk[s] >> 16);
      ss[s] = kx[s][0] * kx[s][0] + kx[s][1] * kx[s][1];
    }
#pragma unroll
    for (int t = 0; t < MS; ++t) {
      qx[t][0] = bf2f(rq[t] & 0xffff); qx[t][1] = bf2f(rq[t] >> 16);
      ss[MV + t] = qx[t][0] * qx[t][0] + qx[t][1] * qx[t][1];
    }
#pragma unroll
    for (int s = 0; s < MV + MS; ++s) ss[s] += movdpp<0xB1>(ss[s]);
#pragma unroll
    for (int s = 0; s < MV + MS; ++s) ss[s] += movdpp<0x4E>(ss[s]);
#pragma unroll
    for (int s = 0; s < MV + MS; ++s) ss[s] += movdpp<0x141>(ss[s]);
#pragma unroll
    for (int s = 0; s < MV + MS; ++s) ss[s] += movdpp<0x140>(ss[s]);
#pragma unroll
    for (int s = 0; s < MV + MS; ++s) {
      const int x = __float_as_int(ss[s]);
      ss[s] = (__int_as_float(__builtin_amdgcn_readlane(x, 0)) + __int_as_float(__builtin_amdgcn_readlane(x, 16))) +
              (__int_as_float(__builtin_amdgcn_readlane(x, 32)) + __int_as_float(__builtin_amdgcn_readlane(x, 48)));
    }
#pragma unroll
    for (int s = 0; s < MV; ++s) {
      const float rn = 1.f / sqrtf(ss[s] + 1e-6f);
      const float g0 = bf2f(rg[s] & 0xffff) + gb0, g1 = bf2f(rg[s] >> 16) + gb1;
      const float e0v = __expf(__fdividef(p.lb, 1.f + __expf(-(A * g0))));
      const float e1v = __expf(__fdividef(p.lb, 1.f + __expf(-(A * g1))));
      reinterpret_cast<float2*>(s_k[s])[l] = make_float2(kx[s][0] * rn, kx[s][1] * rn);
      reinterpret_cast<float2*>(s_e[s])[l] = make_float2(e0v, e1v);
      s_v[s][l] = bf2f(rv[s]);
      if (l == 0) s_b[s] = __fdividef(1.f, 1.f + __expf(-bf2f(rb[s])));
    }
#pragma unroll
    for (int t = 0; t < MS; ++t) {
      const float rq_ = p.scale / sqrtf(ss[MV + t] + 1e-6f);
      reinterpret_cast<float2*>(s_q[t])[l] = make_float2(qx[t][0] * rq_, qx[t][1] * rq_);
    }
#pragma unroll
    for (int t = 1; t < MS; ++t) {  // the drafts' raw inputs (bf16 bits as loaded)
      if (t < T) {
        const int s = nrep + t;
        uint32_t vk = rk[MV - 1], vg = rg[MV - 1], vv = rv[MV - 1], vb = rb[MV - 1];
#pragma unroll
        for (int u = 0; u < MV; ++u)
          if (u == s) { vk = rk[u]; vg = rg[u]; vv = rv[u]; vb = rb[u]; }
        uint16_t* pd = ha + (long long)ix[t] * p.a_slot + o_a;
        pd[iv * 64 + l] = (uint16_t)vv;
        pd[o_kgb + e0] = (uint16_t)vk; pd[o_kgb + e0 + 1] = (uint16_t)(vk >> 16);
        pd[o_kgb + K + e0] = (uint16_t)vg; pd[o_kgb + K + e0 + 1] = (uint16_t)(vg >> 16);
        if (l == 0) pd[o_kgb + 2 * K] = (uint16_t)vb;
      }
    }
  }
  __syncthreads();

  // the serial chain
  for (int s = 0; s < nrep; ++s) {  // replayed drafts: no output
    f2 kv[NC2], ev[NC2];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const float4 a = s_k[s][2 * c + 2 * KS * j + u], b = s_e[s][2 * c + 2 * KS * j + u];
        kv[4 * j + 2 * u] = f2{a.x, a.y}; kv[4 * j + 2 * u + 1] = f2{a.z, a.w};
        ev[4 * j + 2 * u] = f2{b.x, b.y}; ev[4 * j + 2 * u + 1] = f2{b.z, b.w};
      }
    float vp[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      f2 acc = f2{0.f, 0.f};
#pragma unroll
      for (int e = 0; e < NC2; ++e) {
        h[i][e] *= ev[e];
        acc = __builtin_elementwise_fma(h[i][e], kv[e], acc);
      }
      vp[i] = group_sum<KS>(acc.x + acc.y);
    }
    const float b = s_b[s];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const float w = (s_v[s][gi * R + i] - vp[i]) * b;
      const f2 w2 = f2{w, w};
#pragma unroll
      for (int e = 0; e < NC2; ++e) h[i][e] = __builtin_elementwise_fma(w2, kv[e], h[i][e]);
    }
  }
  for (int t = 0; t < T; ++t) {
    const int s = nrep + t;
    f2 kv[NC2], ev[NC2], qv[NC2];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int x = 2 * c + 2 * KS * j + u;
        const float4 a = s_k[s][x], b = s_e[s][x], d = s_q[t][x];
        kv[4 * j + 2 * u] = f2{a.x, a.y}; kv[4 * j + 2 * u + 1] = f2{a.z, a.w};
        ev[4 * j + 2 * u] = f2{b.x, b.y}; ev[4 * j + 2 * u + 1] = f2{b.z, b.w};
        qv[4 * j + 2 * u] = f2{d.x, d.y}; qv[4 * j + 2 * u + 1] = f2{d.z, d.w};
      }
    float vp[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      f2 acc = f2{0.f, 0.f};
#pragma unroll
      for (int e = 0; e < NC2; ++e) {
        h[i][e] *= ev[e];
        acc = __builtin_elementwise_fma(h[i][e], kv[e], acc);
      }
      vp[i] = group_sum<KS>(acc.x + acc.y);
    }
    const float b = s_b[s];
    float ov[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const float w = (s_v[s][gi * R + i] - vp[i]) * b;
      const f2 w2 = f2{w, w};
      f2 acc = f2{0.f, 0.f};
#pragma unroll
      for (int e = 0; e < NC2; ++e) {
        h[i][e] = __builtin_elementwise_fma(w2, kv[e], h[i][e]);
        acc = __builtin_elementwise_fma(h[i][e], qv[e], acc);
      }
      ov[i] = group_sum<KS>(acc.x + acc.y);
    }
    float o = ov[0];
#pragma unroll
    for (int i = 1; i < R; ++i) o = (c == i) ? ov[i] : o;
    if (c < R) p.o[(bos + t) * p.so + ih * K + row0 + c] = (uint16_t)f2bf(o);
    if (t == 0 && (MODE != 2 || o == 1234.5f)) {
#pragma unroll
      for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          float t8[8];
#pragma unroll
          for (int e = 0; e < 4; ++e) { t8[2 * e] = h[i][4 * j + e].x; t8[2 * e + 1] = h[i][4 * j + e].y; }
          SIO<ST>::store8(hp + (row0 + i) * K + 8 * c + 8 * KS * j, t8);
        }
    }
  }
}

}  // namespace kspec

#define KSPEC(NAME, ST, R, KS, MS, ...)                                                       \
  extern "C" __global__ __launch_bounds__(64 * KS / R) void NAME(kspec::Params p) {           \
    kspec::run<ST, R, KS, MS, ##__VA_ARGS__>(p);                                              \
  }

KSPEC(kspec_bf16_r4_k4_m4, uint16_t, 4, 4, 4)
KSPEC(kspec_bf16_r4_k8_m4, uint16_t, 4, 8, 4)
KSPEC(kspec_bf16_r2_k4_m4, uint16_t, 2, 4, 4)
KSPEC(kspec_bf16_r2_k8_m4, uint16_t, 2, 8, 4)
KSPEC(kspec_bf16_r8_k8_m4, uint16_t, 8, 8, 4)
KSPEC(kspec_bf16_r4_k4_m8, uint16_t, 4, 4, 8)
KSPEC(kspec_bf16_r4_k4_m2, uint16_t, 4, 4, 2)
KSPEC(kspec_f32_r4_k4_m4, float, 4, 4, 4)
KSPEC(kspec_f32_r4_k8_m4, float, 4, 8, 4)
KSPEC(kspec_f32_r4_k4_m2, float, 4, 4, 2)
KSPEC(kspec_f32_r4_k4_m8, float, 4, 4, 8)
// debug only (wrong output): state traffic only / no state traffic / no prep
KSPEC(kspec_bf16_r4_k4_m4_p1, uint16_t, 4, 4, 4, 1)
KSPEC(kspec_bf16_r4_k4_m4_p2, uint16_t, 4, 4, 4, 2)
KSPEC(kspec_bf16_r4_k4_m4_p3, uint16_t, 4, 4, 4, 3)
KSPEC(kspec_bf16_r8_k8_m4_p1, uint16_t, 8, 8, 4, 1)
KSPEC(kspec_bf16_r8_k8_m4_p2, uint16_t, 8, 8, 4, 2)
KSPEC(kspec_bf16_r8_k8_m4_p3, uint16_t, 8, 8, 4, 3)
