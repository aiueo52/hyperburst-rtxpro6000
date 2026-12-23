#pragma once

#include "m5_quant.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace hbm5 {

using bf = __nv_bfloat16;
constexpr unsigned full = 0xffffffffu;
constexpr int width = 3072;
constexpr int max_rows = 1048576;
constexpr int max_width = 262144;

inline bool shape(int rows, int k, int multiple = 1) {
    return rows > 0 && rows <= max_rows && k > 0 && k <= max_width && k % multiple == 0;
}
inline bool valid(const Hbm5Mx8& x) { return x.data && x.scale; }
inline size_t align16(size_t a) { return (a + 15) & ~size_t(15); }
inline bool valid_workspace(const void* p, size_t bytes, size_t need) {
    return p && !(reinterpret_cast<uintptr_t>(p) & 15) && need && bytes >= need;
}

__device__ __forceinline__ const bf* as_bf(const void* x) { return static_cast<const bf*>(x); }
__device__ __forceinline__ bf* as_bf(void* x) { return static_cast<bf*>(x); }
__device__ __forceinline__ float f32(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ bf bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rounded(float x) { return f32(bf16(x)); }

__device__ __forceinline__ float sigmoid(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

// Match wide_residual.py's E8M0 round-up, including zero/subnormal handling.
__device__ __forceinline__ unsigned ue8m0(float amax) {
    const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
    const unsigned frac = bits & 0x7fffffu;
    const unsigned exp = (bits >> 23) & 255u;
    return min(254u, exp + ((frac != 0) && (exp != 0 || frac > 0x400000u)));
}
__device__ __forceinline__ float inv_ue8m0(unsigned e) {
    if (e == 0) return 0.0f;
    if (e >= 254u) return __uint_as_float(0x00400000u);
    return __uint_as_float((254u - e) << 23);
}
__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {
    return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

// The two feed-forward branches have different BF16 rounding points.
template<bool Routed>
__device__ __forceinline__ float activate(float value) {
    float c = tanhf(rounded(value) * (1.0f / 16.0f)) * 16.0f;
    if constexpr (Routed) c = rounded(c);
    c = c < 0.0f ? 0.0f : c;
    return rounded(c * c);
}

// Eight lanes encode one 32-value block, in K order.
__device__ __forceinline__ void quant4(float a, float b, float c, float d,
                                      uint8_t* dst, uint8_t* scales, size_t i,
                                      unsigned active = full) {
    float peak = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    #pragma unroll
    for (int offset = 4; offset; offset /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(active, peak, offset, 8));
    const unsigned e = ue8m0(peak);
    const float inv = inv_ue8m0(e);
    const uint32_t bits = uint32_t(e4m3x2(a * inv, b * inv)) |
                          uint32_t(e4m3x2(c * inv, d * inv)) << 16;
    *reinterpret_cast<uint32_t*>(dst + i) = bits;
    if ((i & 31) == 0) scales[i / 32] = uint8_t(e);
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(full, x, d);
    return x;
}

// Contiguous float mean over the final 3072 columns in ATen Reduce.cuh.
// 512 logical lanes per original CTA, shared across 1, 2, 4, 8 or 16 rows.
// Here each CTA handles one row, preserving its lane order in isolation.
inline int contiguous_rms_threads(int rows) {
    return rows >= 16 ? 32 : rows >= 8 ? 64 : rows >= 4 ? 128 : rows >= 2 ? 256 : 512;
}
struct alignas(8) RmsVec4 { bf x[4]; };

__device__ __forceinline__ void rms_3072_row(const bf* src, const bf* norm,
                                              bf* dst, float eps) {
    const int tid = threadIdx.x, threads = blockDim.x;
    constexpr int vectors = width / 4;
    const auto* input = reinterpret_cast<const RmsVec4*>(src);
    const auto* scale = reinterpret_cast<const RmsVec4*>(norm);
    auto* output = reinterpret_cast<RmsVec4*>(dst);
    float acc[4] = {};
    for (int i = tid; i < vectors; i += threads) {
        const auto a = input[i];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float v = f32(a.x[p]);
            acc[p] = __fadd_rn(acc[p], __fmul_rn(v, v));
        }
    }
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    __shared__ float partial[512];
    if (threads > 32) {
        partial[tid] = sum;
        __syncthreads();
        // Reduce higher bits before the final five warp shuffle bits.
        for (int d = threads / 2; d >= 32; d >>= 1) {
            if (tid < d) partial[tid] = __fadd_rn(partial[tid], partial[tid + d]);
            __syncthreads();
        }
        sum = partial[tid & 31];
    }
    constexpr float inv = 1.0f / float(width);
    const float factor = rsqrtf(__fadd_rn(__fmul_rn(warp_sum(sum), inv), eps));
    // Each lane owns the same vectors on both passes, including in-place calls.
    for (int i = tid; i < vectors; i += threads) {
        const auto a = input[i], w = scale[i];
        RmsVec4 out;
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            out.x[p] = bf16(f32(a.x[p]) * factor * f32(w.x[p]));
        output[i] = out;
    }
}

// Match the contiguous FP32 mean over a four-value vector dimension.
// Small row counts split the input over additional warps. Wide and latent
// kernels both use exactly one CTA per row, even if two readers share it.
template<int K>
struct alignas(16) RowMean {
    static_assert(K==3072 || K==768);
    static constexpr int limit=K==3072 ? 512 : 128;
    float square[K];
    float columns[limit];
    __device__ __forceinline__ float scale(float eps, int logical_rows=0) {
        const int tid=threadIdx.x, rows=logical_rows ? logical_rows : int(gridDim.x);
        const int lanes=min(limit,rows>=16 ? 32 : rows>=8 ? 64 :
                                   rows>=4 ? 128 : rows>=2 ? 256 : 512);
        __syncthreads();
        if (tid<lanes) {
            float a=0.f,b=0.f,c=0.f,d=0.f;
            for (int i=tid;i<K/4;i+=lanes) {
                const auto v=reinterpret_cast<const float4*>(square)[i];
                a=__fadd_rn(a,v.x);
                b=__fadd_rn(b,v.y);
                c=__fadd_rn(c,v.z);
                d=__fadd_rn(d,v.w);
            }
            columns[tid]=__fadd_rn(__fadd_rn(__fadd_rn(a,b),c),d);
        }
        __syncthreads();
        for (int off=lanes/2;off>=32;off/=2) {
            if (tid<off) columns[tid]=__fadd_rn(columns[tid],columns[tid+off]);
            __syncthreads();
        }
        const float sum=warp_sum(columns[tid&31]);
        return rsqrtf(__fadd_rn(__fmul_rn(sum,1.f/float(K)),eps));
    }
};

template<int Threads>
__device__ __forceinline__ float rms_scale(float sum, float* partial,
                                          int k, float eps) {
    constexpr int warps = Threads / 32;
    static_assert(warps <= 32 && (warps & (warps-1)) == 0);
    const int lane = threadIdx.x % 32;
    sum = warp_sum(sum);
    if (lane == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    // All warps need the result. Redundant shuffles save a barrier.
    sum = partial[lane % warps];
    #pragma unroll
    for (int d = warps / 2; d; d >>= 1) sum += __shfl_xor_sync(full, sum, d);
    return rsqrtf(__fdiv_rn(sum, float(k)) + eps);
}

} // namespace hbm5
