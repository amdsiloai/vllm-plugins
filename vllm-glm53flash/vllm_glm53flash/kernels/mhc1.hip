// mHC post + the next pre's GEMM / sum of squares in one pass (GLM53F_MHC1).
//
// new_res[m, i, k] = bf16(x[m, k] * post[m, i] + sum_h res[m, h, k] * comb[m, h, i])   (aiter mhc_post's fp32 math)
// go[s, m, n]      = sum over the K slice s of new_res[m, i, k] * fn[n, i * H + k]      (fn as bf16 hi + lo)
// sq[s, m]         = sum over the K slice s of new_res[m, i, k]^2
// go / sq are aiter's split-K partials for mhc_pre_big_fuse_rmsnorm (go stored [SK, M, 24], row stride 24).
//
// Layout: workgroup = (K slice s of C columns, row group g), persistent over 16-row tiles. The slice's hi/lo weights
// (C cols x 4 streams x 32 n x 2 bf16 = 512 C bytes) sit in LDS for the whole kernel, packed as MFMA B operands
// (one 1 KB block per 32 cols x stream x n tile x hi/lo, lane l's 16 bytes at l * 16). Each wave owns a 16-row tile
// at a time; lane l takes row l % 16 and 8 columns (l / 16) * 8 of each 32-column chunk, i.e. exactly its A operand
// of v_mfma_f32_16x16x32_bf16, so the post output feeds the MFMA from registers (no LDS for activations). The
// chunk loads run D chunks ahead in a register ring (also across tiles). Stores (STG): 0 = straight from the MFMA
// layout (16 rows x 16 B pieces per instruction), 1 = per segment through a small LDS area (16 / V rows x 64 V
// B per instruction), 2 = the tile's outputs kept in registers and stored at the end of the tile through a 16 x 2C B
// LDS area (2 rows x 512 B per instruction at C = 256; the default). Sum of squares by v_dot2_f32_bf16.
// MODE bits are debug only (1, 2, 4: wrong output): 1 no MFMA, 2 no stores, 4 loads only, 8 a cross-WG barrier per
// tile.
// Default (kernels/mhc1.py CFG): C 256, 4 waves (one per SIMD), D 4, V 1, STG 2, nt stores; 128 KB weights + 32 KB
// staging = the whole 160 KB LDS.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

#ifndef MHC1_SQ_DOT2
#define MHC1_SQ_DOT2 1  // sum of squares by v_dot2_f32_bf16 on the packed result
#endif

namespace mhc1 {

constexpr int H = 4096, HC = 4, N3 = 24;

struct Params {
    const __bf16* x;      // [M, x_stride]
    const __bf16* res;    // [M, 4, H]
    const float* post;    // [M, 4]
    const float* comb;    // [M, 4, 4]
    const u32x4* w;       // packed [SK][C/32][4][2][2][64] x 16 B
    __bf16* nres;         // [M, 4, H]
    float* go;            // [SK, M, 24]
    float* sq;            // [SK, M]
    int M;
    int x_stride;
    int G;                // row groups (grid = SK * G)
    int pad_;
    int* cnt;             // MODE & 8 (debug): per-tile arrival counters (zeroed), a cross-WG barrier per tile
};

// Buffer loads / stores: SGPR base, 32-bit VGPR offset, chunk offsets as immediates; rows past M fall outside
// num_records (loads return 0, stores are dropped).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, bytes, 0x00020000);
}
template <bool NT>
__device__ __forceinline__ u32x4 ld16(__amdgpu_buffer_rsrc_t r, int off, int soff) {
    return __builtin_amdgcn_raw_buffer_load_b128(r, off, soff, NT ? 2 : 0);
}
template <bool NT>
__device__ __forceinline__ void st16(__amdgpu_buffer_rsrc_t r, int off, int soff, u32x4 v) {
    __builtin_amdgcn_raw_buffer_store_b128(v, r, off, soff, NT ? 2 : 0);
    // gfx950 WAR hazard (aiter's store_vector_nbytes notes it too): the compiler may overwrite vdata before the
    // store has read it. Keep vdata live through 3 wait states placed after the store.
    asm volatile("s_nop 2" ::"v"(v));
}

__device__ __forceinline__ float bf_lo(unsigned u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float bf_hi(unsigned u) { return __builtin_bit_cast(float, u & 0xffff0000u); }

struct Chunk {
    u32x4 x, r[HC];
};

template <int C, int NW, int D, bool NTL, bool NTS, int SB, int MODE = 0, int V = 1, int STG = 0>
__device__ __forceinline__ void body(const Params& p) {
    constexpr int SK = H / C, NCH = C / 32, WBLK = NCH * HC * 2 * 2 * 64;  // u32x4 per slice
    static_assert(NCH % D == 0 && D % V == 0, "ring must divide the chunks of a tile, segments the ring");
    constexpr int NQ = NCH / V, DQ = D / V;
    // 32-col sub-chunk c: lane group kg holds cols coff(c) + kg * 8 V + j of the slice (V sub-chunks = one segment
    // of 32 V cols, each lane's V 16-byte pieces contiguous, so V back-to-back loads cover 16 rows x 64 V bytes)
    auto coff = [](int c) { return (c / V) * 32 * V + (c % V) * 8; };
    extern __shared__ u32x4 wl[];
    const int s = blockIdx.x % SK, g = blockIdx.x / SK;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    {
        const u32x4* src = p.w + (size_t)s * WBLK;
        for (int i = tid; i < WBLK; i += NW * 64) wl[i] = src[i];
    }
    __syncthreads();
    const int rl = lane & 15, kg = lane >> 4;
    const int M = p.M;
    const int ntiles = (M + 15) / 16;
    const int col0 = s * C + kg * 8 * V;
    const int step = p.G * NW;
    int tile = g * NW + wave;
    if (tile >= ntiles) return;

    const auto rx = rsrc(p.x, (uint32_t)M * p.x_stride * 2);
    const auto rr_ = rsrc(p.res, (uint32_t)M * HC * H * 2);
    const auto rn = rsrc(p.nres, (uint32_t)M * HC * H * 2);
    auto row_of = [&](int t) { return t * 16 + rl; };   // may be >= M: buffer range check
    auto load = [&](int rw, int c, Chunk& b) {
        const int k = col0 + c * 32;
        b.x = ld16<NTL>(rx, (rw * p.x_stride + col0) * 2, coff(c) * 2);
#pragma unroll
        for (int h = 0; h < HC; ++h) b.r[h] = ld16<NTL>(rr_, (rw * HC * H + col0) * 2, (h * H + coff(c)) * 2);
        (void)k;
    };
    float mx[20], nmx[20];  // post[4], comb[16] of this lane's row (current, next tile)
    auto load_mix = [&](int rw_, float (&m)[20]) {
        const int rw = rw_ < M ? rw_ : M - 1;
        const floatx4 pv = *reinterpret_cast<const floatx4*>(p.post + (size_t)rw * HC);
#pragma unroll
        for (int i = 0; i < 4; ++i) m[i] = pv[i];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const floatx4 cv = *reinterpret_cast<const floatx4*>(p.comb + (size_t)rw * 16 + q * 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) m[4 + q * 4 + i] = cv[i];
        }
    };
    floatx4 acc0, acc1;
    float sqs;
    int wlane = lane;  // made opaque per tile below: keeps LICM from hoisting the weight reads out of the tile loop
    auto stream = [&](int c, int i, const Chunk& b) -> u32x4 {
        u32x4 o;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v0 = bf_lo(b.x[e]) * mx[i];
            float v1 = bf_hi(b.x[e]) * mx[i];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                v0 = __builtin_fmaf(bf_lo(b.r[h][e]), mx[4 + h * 4 + i], v0);
                v1 = __builtin_fmaf(bf_hi(b.r[h][e]), mx[4 + h * 4 + i], v1);
            }
            bf16x2 b2 = {(__bf16)v0, (__bf16)v1};
            unsigned u = __builtin_bit_cast(unsigned, b2);
            o[e] = u;
#if MHC1_SQ_DOT2
            sqs = __builtin_amdgcn_fdot2_f32_bf16(b2, b2, sqs, false);  // lo^2 + hi^2 + sqs, products exact
#else
            float f0 = bf_lo(u), f1 = bf_hi(u);
            sqs = __builtin_fmaf(f0, f0, sqs);
            sqs = __builtin_fmaf(f1, f1, sqs);
#endif
        }
        const bf16x8 nb = __builtin_bit_cast(bf16x8, o);
        const int blk = (c * HC + i) * 4;
        const bf16x8 b0 = __builtin_bit_cast(bf16x8, wl[(blk + 0) * 64 + wlane]);
        const bf16x8 b1 = __builtin_bit_cast(bf16x8, wl[(blk + 1) * 64 + wlane]);
        const bf16x8 b2_ = __builtin_bit_cast(bf16x8, wl[(blk + 2) * 64 + wlane]);
        const bf16x8 b3 = __builtin_bit_cast(bf16x8, wl[(blk + 3) * 64 + wlane]);
        if (MODE & 1) {
            acc0[0] += __builtin_bit_cast(float, o[0] ^ o[3]);
        } else {
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(nb, b0, acc0, 0, 0, 0);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(nb, b1, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(nb, b2_, acc1, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(nb, b3, acc1, 0, 0, 0);
        }
        return o;
    };
    auto compute = [&](int rw, int c, const Chunk& b) {
        if constexpr ((MODE & 4) != 0) {  // debug: loads only
            u32x4 t = b.x ^ b.r[0] ^ b.r[1] ^ b.r[2] ^ b.r[3];
            acc0[0] += __builtin_bit_cast(float, t[0] ^ t[1] ^ t[2] ^ t[3]);
            return;
        }
        (void)rw;
#pragma unroll
        for (int i = 0; i < HC; ++i) {
            const u32x4 o = stream(c, i, b);
            if (!(MODE & 2)) st16<NTS>(rn, (rw * HC * H + col0) * 2, (i * H + coff(c)) * 2, o);
            if (SB > 1) __builtin_amdgcn_sched_barrier(0);
        }
    };
    // Staged stores (STG): a segment's 16 rows x 64 V bytes per stream go through LDS so each store instruction
    // writes 16 / V rows x 64 V contiguous bytes (instead of 16 rows x 16-byte pieces).
    constexpr int PITCH = 4 * V + 1;  // u32x4 per staged row (+16 B: no bank conflicts)
    u32x4* stg = wl + WBLK + wave * 16 * PITCH;
    const int srow = lane / (4 * V), spos = lane % (4 * V);
    auto compute_seg = [&](int rw, int q, Chunk* seg) {
#pragma unroll
        for (int i = 0; i < HC; ++i) {
#pragma unroll
            for (int a = 0; a < V; ++a) {
                const u32x4 o = stream(q * V + a, i, seg[a]);
                stg[rl * PITCH + kg * V + a] = o;
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");  // other lanes read what this lane wrote
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
            for (int bb = 0; bb < V; ++bb) {
                const int r2 = srow + (16 / V) * bb;
                const u32x4 o = stg[r2 * PITCH + spos];
                if (!(MODE & 2))
                    st16<NTS>(rn, (((rw - rl + r2) * HC) * H + s * C + spos * 8) * 2, (i * H + q * 32 * V) * 2, o);
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");  // reads done before the next stream's writes
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
            if (SB > 1) __builtin_amdgcn_sched_barrier(0);
        }
    };
    // STG == 2: the tile's outputs stay in registers (NCH x 4 streams x 16 B per lane) and go out at the end of the
    // tile through a per-wave 16 x C x 2-byte LDS area (16-byte units XOR-swizzled by row), each store instruction
    // writing 64 / U rows x 2 C contiguous bytes (2 rows x 512 B at C = 256).
    constexpr int U = C / 8;  // 16-byte units per staged row
    u32x4 ob[STG == 2 ? NCH : 1][HC];
    auto compute_keep = [&](int c, const Chunk& b) {
#pragma unroll
        for (int i = 0; i < HC; ++i) {
            ob[STG == 2 ? c : 0][i] = stream(c, i, b);
            if (SB > 1) __builtin_amdgcn_sched_barrier(0);
        }
    };
    auto flush = [&](int rw) {
        u32x4* st2 = wl + WBLK + wave * 16 * U;
#pragma unroll
        for (int i = 0; i < HC; ++i) {
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                const int u = coff(c) / 8 + kg * V;
                st2[rl * U + (u ^ (rl & (U - 1)))] = ob[STG == 2 ? c : 0][i];
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
            for (int bb = 0; bb < U / 4; ++bb) {
                const int r2 = lane / U + (64 / U) * bb, u = lane % U;
                const u32x4 o = st2[r2 * U + (u ^ (r2 & (U - 1)))];
                if (!(MODE & 2)) st16<NTS>(rn, (((rw - rl + r2) * HC) * H + s * C + u * 8) * 2, i * H * 2, o);
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
            if (SB > 1) __builtin_amdgcn_sched_barrier(0);
        }
    };

    Chunk ring[D];
    int row = row_of(tile);
    load_mix(row, mx);
#pragma unroll
    for (int c = 0; c < D; ++c) load(row, c, ring[c]);
    while (true) {
        const int ntile = tile + step;
        const bool more = ntile < ntiles;
        const int nrow = row_of(more ? ntile : tile);
        const bool ok = tile * 16 + rl < M;
        acc0 = floatx4{0.f, 0.f, 0.f, 0.f};
        acc1 = floatx4{0.f, 0.f, 0.f, 0.f};
        sqs = 0.f;
        wlane = lane;
        asm volatile("" : "+v"(wlane));
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if constexpr (STG == 2) {
#pragma unroll
                for (int a = 0; a < V; ++a) compute_keep(q * V + a, ring[(q % DQ) * V + a]);
            } else if constexpr (STG == 1) {
                compute_seg(row, q, &ring[(q % DQ) * V]);
            } else {
#pragma unroll
                for (int a = 0; a < V; ++a) compute(row, q * V + a, ring[(q % DQ) * V + a]);
            }
            if (SB) __builtin_amdgcn_sched_barrier(0);
            if (q + DQ < NQ) {
#pragma unroll
                for (int a = 0; a < V; ++a) load(row, (q + DQ) * V + a, ring[(q % DQ) * V + a]);
            } else {  // unconditional (the last tile re-loads itself): keeps vmcnt static across the branch
                if (q + DQ == NQ) load_mix(nrow, nmx);
#pragma unroll
                for (int a = 0; a < V; ++a) load(nrow, (q + DQ - NQ) * V + a, ring[(q % DQ) * V + a]);
            }
            if (SB) __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (STG == 2) flush(row);
        {
            float v = sqs;
            v += __shfl_xor(v, 16);
            v += __shfl_xor(v, 32);
            const int r0 = tile * 16;
            if (kg == 0 && ok) p.sq[(size_t)s * M + r0 + rl] = v;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = r0 + kg * 4 + j;
                if (rr < M) {
                    float* o = p.go + ((size_t)s * M + rr) * N3;
                    o[rl] = acc0[j];
                    if (rl < N3 - 16) o[16 + rl] = acc1[j];
                }
            }
        }
        if constexpr ((MODE & 8) != 0) {  // debug: all SK slices of this tile arrive before any goes on
            if (lane == 0) {
                __hip_atomic_fetch_add(p.cnt + tile, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                while (__hip_atomic_load(p.cnt + tile, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < SK)
                    __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_wave_barrier();
        }
        if (!more) break;
        tile = ntile;
        row = nrow;
#pragma unroll
        for (int i = 0; i < 20; ++i) mx[i] = nmx[i];
    }
}

}  // namespace mhc1

#define MHC1_VARIANT_T(C, NW, D, NTL, NTS, SB, MODE, V, T)                                                        \
    extern "C" __global__ __launch_bounds__(NW * 64, 1) void                                                      \
        mhc1_c##C##_w##NW##_d##D##_l##NTL##_s##NTS##_b##SB##_m##MODE##_v##V##_t##T(mhc1::Params p) {              \
        mhc1::body<C, NW, D, NTL, NTS, SB, MODE, V, T>(p);                                                        \
    }
#define MHC1_VARIANT_V(C, NW, D, NTL, NTS, SB, MODE, V) MHC1_VARIANT_T(C, NW, D, NTL, NTS, SB, MODE, V, 0)
#define MHC1_VARIANT_M(C, NW, D, NTL, NTS, SB, MODE) MHC1_VARIANT_V(C, NW, D, NTL, NTS, SB, MODE, 1)
#define MHC1_VARIANT(C, NW, D, NTL, NTS, SB) MHC1_VARIANT_V(C, NW, D, NTL, NTS, SB, 0, 1)

MHC1_VARIANT_V(256, 4, 4, 0, 0, 2, 6, 2)
MHC1_VARIANT_V(256, 4, 8, 0, 0, 2, 6, 2)
MHC1_VARIANT_V(256, 8, 4, 0, 0, 2, 6, 2)
MHC1_VARIANT_V(256, 4, 4, 1, 0, 2, 6, 2)
MHC1_VARIANT_V(256, 4, 4, 0, 0, 2, 6, 1)
MHC1_VARIANT_V(256, 4, 4, 0, 0, 2, 0, 2)
MHC1_VARIANT_T(256, 4, 4, 0, 0, 2, 0, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 2, 0, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 1, 0, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 0, 0, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 2, 0, 2, 1)
MHC1_VARIANT_T(256, 4, 8, 0, 1, 2, 0, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 2, 2, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 2, 1, 4, 1)
MHC1_VARIANT_T(128, 8, 4, 0, 1, 2, 0, 4, 1)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 2, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 1, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 0, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 2, 0, 2, 2)
MHC1_VARIANT_T(256, 4, 8, 0, 1, 2, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 0, 0, 2, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 1, 1, 0, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 1, 0, 0, 0, 1, 2)
MHC1_VARIANT_T(256, 4, 4, 0, 1, 0, 8, 1, 2)
MHC1_VARIANT_T(256, 4, 2, 0, 1, 0, 0, 1, 2)
