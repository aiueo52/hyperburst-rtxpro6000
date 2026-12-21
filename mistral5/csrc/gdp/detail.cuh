#pragma once

#include "gdp.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace hbm5::gdp {
using BF = __nv_bfloat16;
using Args = Hbm5GdpArgs;
constexpr int H = HBM5_GDP_HEADS, K = 128, V = 64, R = 3;
constexpr int C = HBM5_GDP_CHANNELS, P = HBM5_GDP_PROJECTED, O = HBM5_GDP_OUTPUT;
constexpr int Q0 = 0, K0 = H*K, V0 = K0 + H*R*K, G0 = V0 + H*R*V;
constexpr float scale_q = 0.08838834764831844f;  // 1 / sqrt(128)
static_assert(G0 == C && C + O == P);

inline bool valid_shape(int t, int b) {
    return t > 0 && t <= 1048576 && b > 0 && b <= 64;
}

inline bool valid(const Args &a) {
    return valid_shape(a.tokens, a.sequences) && a.slots > 0 &&
        (a.offsets || a.tokens % a.sequences == 0) &&
        (a.read_slots || a.slots >= a.sequences) &&
        a.qkv_gate && a.decay_beta && a.conv && a.a_log && a.dt_bias &&
        a.o_norm && a.pre_wo && a.state && a.history &&
        (a.error_bits || !(a.offsets || a.positions || a.read_slots || a.write_slots)) &&
        !(reinterpret_cast<uintptr_t>(a.state) & 15) &&
        (!a.state_stride || (a.state_stride >= HBM5_GDP_STATE_FLOATS &&
                             a.state_stride % 4 == 0 &&
                             a.state_stride <= INT64_MAX / a.slots / 4)) &&
        (!a.history_stride || (a.history_stride >= HBM5_GDP_HISTORY_BF16 &&
                               a.history_stride <= INT64_MAX / a.slots / 2));
}

template<class F, class... Param>
inline cudaError_t launch(F kernel, dim3 grid, int threads, cudaStream_t stream,
                          const Args &a, Param... params) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (a.use_pdl==1) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, a, params...);
}

__device__ __forceinline__ void begin(const Args &a) {
    if (a.use_pdl) {
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

__device__ __forceinline__ void error(const Args &a, int bits) {
    if (a.error_bits) atomicOr(a.error_bits, bits);
}

__device__ __forceinline__ int offset(const Args &a, int b) {
    return a.offsets ? a.offsets[b] : b * (a.tokens / a.sequences);
}

struct Row {
    int first, end, slot;
    __device__ __forceinline__ bool init(const Args &a, int b, int limit) {
        first = offset(a, b);
        end = offset(a, b+1);
        slot = a.read_slots ? a.read_slots[b] : b;
        if (first < 0 || end > a.tokens || first > end || end-first > limit ||
            (b == 0 && first != 0) || (b == a.sequences-1 && end != a.tokens)) {
            if (!threadIdx.x) error(a, HBM5_GDP_BAD_RANGE);
            return false;
        }
        if (slot < HBM5_GDP_PAD || slot >= a.slots) {
            if (!threadIdx.x) error(a, HBM5_GDP_BAD_SLOT);
            return false;
        }
        return first < end;
    }
    __device__ __forceinline__ int dest(const Args &a, int t) const {
        int dst = a.write_slots ? a.write_slots[t] : (t+1 == end ? slot : -1);
        if (dst < -1 || dst >= a.slots) {
            error(a, HBM5_GDP_BAD_SLOT);
            return -1;
        }
        return dst;
    }
};

__device__ __forceinline__ float *state(const Args &a, int slot, int h) {
    const int64_t stride = a.state_stride ? a.state_stride : HBM5_GDP_STATE_FLOATS;
    return a.state + int64_t(slot) * stride + h * V * K;
}
__device__ __forceinline__ BF *history(const Args &a, int slot) {
    const int64_t stride = a.history_stride ? a.history_stride : HBM5_GDP_HISTORY_BF16;
    return static_cast<BF *>(a.history) + int64_t(slot) * stride;
}
__device__ __forceinline__ const BF *input(const Args &a, int t) {
    return static_cast<const BF *>(a.qkv_gate) + int64_t(t) * P;
}
__device__ __forceinline__ const BF *logits(const Args &a, int t) {
    return static_cast<const BF *>(a.decay_beta) + int64_t(t) * HBM5_GDP_LOGITS;
}
__device__ __forceinline__ BF *output(const Args &a, int t, int h) {
    return static_cast<BF *>(a.pre_wo) + int64_t(t) * O + h * V;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
__device__ __forceinline__ float decay_log(const Args &a, int t, int h) {
    const float x = float(logits(a,t)[h]) + a.dt_bias[h];
    return -expf(a.a_log[h]) * (x > 20.f ? x : log1pf(expf(x)));
}
__device__ __forceinline__ float conv4(const BF *w, BF p0, BF p1, BF p2, BF x) {
    float y = float(w[0]) * float(p0);
    y = fmaf(float(w[1]), float(p1), y);
    y = fmaf(float(w[2]), float(p2), y);
    y = fmaf(float(w[3]), float(x), y);
    return float(__float2bfloat16_rn(y / (1.f + expf(-y))));
}
template<int Width>
__device__ __forceinline__ float sum(float x) {
    #pragma unroll
    for (int mask = Width / 2; mask; mask >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, mask, Width);
    return x;
}

// The ATen contiguous FP32 reduction takes four consecutive K columns
// per lane, then folds the lanes with offsets 16, 8, 4, 2, 1. Preserve
// the intermediate normalization divide before applying Q's scalar.
__device__ __forceinline__ void normalize4(float (&x)[4], float scale) {
    float local = x[0]*x[0];
    #pragma unroll
    for (int i=1; i<4; ++i) local = __fadd_rn(local, __fmul_rn(x[i],x[i]));
    const float den = __fsqrt_rn(sum<32>(local) + 1.e-6f);
    #pragma unroll
    for (int i=0; i<4; ++i) x[i] = __fdiv_rn(x[i], den) * scale;
}

// Exactly one warp, two V channels per lane. Input is rounded to BF16
// before the gate, matching the materialization in MistralGDPAttention.
__device__ __forceinline__ void gate(const Args &a, int t, int h,
                                     float x, float y) {
    // V=64 uses a non-vectorized reduction over pairs separated by 32.
    const int i = threadIdx.x % 32;
    const BF *g = input(a, t) + G0 + h*V + i;
    const BF *w = static_cast<const BF *>(a.o_norm) + h*V + i;
    const float g0 = float(g[0]), g1 = float(g[32]);
    x = float(__float2bfloat16_rn(x)) * __fdiv_rn(g0, 1.f + expf(-g0));
    y = float(__float2bfloat16_rn(y)) * __fdiv_rn(g1, 1.f + expf(-g1));
    const float ss = __fadd_rn(__fmul_rn(x,x), __fmul_rn(y,y));
    const float inv = rsqrtf(sum<32>(ss) / float(V) + 1.e-5f);
    BF *dst = output(a,t,h) + i;
    dst[0] = __float2bfloat16_rn(x * inv * float(w[0]));
    dst[32] = __float2bfloat16_rn(y * inv * float(w[32]));
}

// Column groups of eight give each lane a single ordered FMA chain.
// Keep the public [head,value,key] state layout and the WY vector loads.
struct DecodeRow {
    float z[K/8];
    __device__ __forceinline__ int col(int i) const {
        return int(threadIdx.x & 7) + i*8;
    }
    __device__ __forceinline__ void load(const Args &a, int slot, int h, int v) {
        #pragma unroll
        for (int i=0; i<K/8; ++i)
            z[i] = slot < 0 ? 0.f : state(a,slot,h)[v*K + col(i)];
    }
    __device__ __forceinline__ void store(const Args &a, int slot, int h, int v) const {
        #pragma unroll
        for (int i=0; i<K/8; ++i)
            state(a,slot,h)[v*K + col(i)] = z[i];
    }
    __device__ __forceinline__ void scale(float d) {
        #pragma unroll
        for (int i=0; i<K/8; ++i) z[i] *= d;
    }
    __device__ __forceinline__ float dot(const float *k) const {
        float x = 0.f;
        #pragma unroll
        for (int i=0; i<K/8; ++i)
            x = fmaf(z[i], k[col(i)], x);
        return sum<8>(x);
    }
    __device__ __forceinline__ void add(const float *k, float d) {
        #pragma unroll
        for (int i=0; i<K/8; ++i)
            z[i] = fmaf(d,k[col(i)],z[i]);
    }
};

// Eight neighboring lanes own one complete value row. Each lane holds
// four coalesced float4 fragments across K, addressed only at compile time.
struct StateRow {
    float4 z[4];
    __device__ __forceinline__ int col(int i) const {
        return int(threadIdx.x & 7) * 4 + i * 32;
    }
    __device__ __forceinline__ void load(const Args &a, int slot, int h, int v) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            z[i] = slot < 0 ? make_float4(0,0,0,0) :
                *reinterpret_cast<const float4 *>(state(a,slot,h) + v*K + col(i));
        }
    }
    __device__ __forceinline__ void store(const Args &a, int slot, int h, int v) const {
        #pragma unroll
        for (int i=0; i<4; ++i)
            *reinterpret_cast<float4 *>(state(a,slot,h) + v*K + col(i)) = z[i];
    }
    __device__ __forceinline__ void scale(float d) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            z[i].x *= d; z[i].y *= d; z[i].z *= d; z[i].w *= d;
        }
    }
    __device__ __forceinline__ float dot(const float *k) const {
        float x=0.f, y=0.f;
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const float4 v = *reinterpret_cast<const float4 *>(k + col(i));
            x = fmaf(z[i].x,v.x,x); y = fmaf(z[i].y,v.y,y);
            x = fmaf(z[i].z,v.z,x); y = fmaf(z[i].w,v.w,y);
        }
        float v = x + y;
        #pragma unroll
        for (int step=1; step<8; step*=2)
            v += __shfl_xor_sync(0xffffffffu, v, step, 8);
        return v;
    }
    __device__ __forceinline__ void add(const float *k, float d) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const float4 v = *reinterpret_cast<const float4 *>(k + col(i));
            z[i].x = fmaf(d,v.x,z[i].x); z[i].y = fmaf(d,v.y,z[i].y);
            z[i].z = fmaf(d,v.z,z[i].z); z[i].w = fmaf(d,v.w,z[i].w);
        }
    }
};
}  // namespace hbm5::gdp
