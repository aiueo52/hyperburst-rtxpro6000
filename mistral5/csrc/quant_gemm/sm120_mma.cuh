#pragma once

#include "sm120_math.cuh"

// Warp MMA fragments. A is a tile of 16 weight rows, B is 8 token rows.
// Each lane owns four accumulators: two token columns in each of two rows.
// Checkpoint scales stay row-major. Lane 4g+0 supplies A[g], lane 4g+1
// supplies A[g+8], and lane 4g+0 supplies B[g] (byte and thread selector 0).
namespace hbm5 {

struct AFrag { unsigned lo0, lo1, hi0, hi1, scale; };
struct BFrag { unsigned lo, hi, scale; };

__device__ __forceinline__ unsigned word(const uint8_t* data) {
    return *reinterpret_cast<const uint32_t*>(data);
}

// MXF8F6F4 accepts E2M1 in bits 5:2 of each byte. Preserve both signs of
// zero, subnormals and all other codes. Even K is the low transport nibble.
__device__ __forceinline__ unsigned expand_e2m1(const uint8_t* data) {
    const unsigned pair = *reinterpret_cast<const uint16_t*>(data);
    const unsigned bytes = __byte_perm(pair, 0, 0x1100);
    return ((bytes << 2) & 0x003c003cu) | ((bytes >> 2) & 0x3c003c00u);
}

template<bool Fp4>
__device__ __forceinline__ AFrag load_mx_a(const uint8_t* data, const uint8_t* sf,
                                            int k, int row0, int row1, int block) {
    const int p = threadIdx.x & 3;
    constexpr int step = Fp4 ? 2 : 4;
    const size_t stride = k / (Fp4 ? 2 : 1);
    const int col = (block * 8 + p) * step;
    const auto* a = data + size_t(row0) * stride + col;
    const auto* b = data + size_t(row1) * stride + col;
    const unsigned e = sf[size_t((p & 1) ? row1 : row0) * (k / 32) + block];
    if constexpr (Fp4) {
        return {expand_e2m1(a), expand_e2m1(b), expand_e2m1(a + 8),
                expand_e2m1(b + 8), e};
    } else {
        return {word(a), word(b), word(a + 16), word(b + 16), e};
    }
}

__device__ __forceinline__ BFrag load_mx_b(Hbm5Mx8 x, int k, int row, int block) {
    const size_t offset = size_t(row) * k + block * 32 + (threadIdx.x & 3) * 4;
    return {word(x.data + offset), word(x.data + offset + 16), x.scale[offset / 32]};
}

template<bool Fp4>
__device__ __forceinline__ void mx_mma(float4& acc, AFrag a, BFrag b) {
    constexpr uint16_t zero = 0;
    if constexpr (Fp4) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
            ".f32.e2m1.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "{%10}, {%12,%12}, {%11}, {%12,%12};"
            : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
            : "r"(a.lo0), "r"(a.lo1), "r"(a.hi0), "r"(a.hi1),
              "r"(b.lo), "r"(b.hi), "r"(a.scale), "r"(b.scale), "h"(zero));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
            ".f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "{%10}, {%12,%12}, {%11}, {%12,%12};"
            : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
            : "r"(a.lo0), "r"(a.lo1), "r"(a.hi0), "r"(a.hi1),
              "r"(b.lo), "r"(b.hi), "r"(a.scale), "r"(b.scale), "h"(zero));
    }
}

// Ordinary independent K32 Tensor Core products and short, contiguous
// FP32 sums. Local association is constant across all positions in a tile.
__device__ __forceinline__ void mx_append(float4& sum,const float4& value) {
    sum.x+=value.x; sum.y+=value.y; sum.z+=value.z; sum.w+=value.w;
}
template<bool F4>
__device__ __forceinline__ void mx_product(float4& sum,AFrag a,BFrag b) {
    float4 dot{};
    mx_mma<F4>(dot,a,b);
    mx_append(sum,dot);
}

__host__ __device__ __forceinline__ int mx_chunk_blocks(int m,int n,int k) {
    // Block sizes are expressed in complete groups of 32. These common
    // projection shapes use the same policy for all weights and layers.
    if (m<=16) return 8;
    if (k==3072) {
        if (n==256) return 3;
        if (n==512) return 4;
        if (n==4096) return m<=32 ? 5:m<=36 ? 10:20;
        if (n==12288) return m<=32 ? 12:11;
    }
    if (n==3072) {
        if (k==4096) return 10;
        if (k==6144) return m<=32 ? 15:11;
        if (k==12288) return m<=32 ? 14:17;
    }
    return 8;
}

// A split CTA already combines independently rounded warp contributions.
// The single-warp case uses a short consecutive run of native products.
template<int Split,int Frags>
__device__ __forceinline__ void mx_chunked(float4 (&out)[Frags],Hbm5Mx8 x,Hbm5Mx8 w,
                          int k,int tok,int a0,int a1,int chunk) {
    if constexpr (Split==1) {
        for (int base=0;base<k/32;base+=chunk) {
            float4 local[Frags]={};
            const int stop=min(k/32,base+chunk);
            #pragma unroll 2
            for (int j=base;j<stop;++j) {
                const BFrag b=load_mx_b(x,k,tok,j);
                #pragma unroll
                for (int i=0;i<Frags;++i)
                    mx_product<false>(local[i],load_mx_a<false>(w.data,w.scale,k,a0+16*i,a1+16*i,j),b);
            }
            #pragma unroll
            for (int i=0;i<Frags;++i) mx_append(out[i],local[i]);
        }
    } else {
        #pragma unroll 4
        for (int j=int(threadIdx.x)/32;j<k/32;j+=Split) {
            const BFrag b=load_mx_b(x,k,tok,j);
            #pragma unroll
            for (int i=0;i<Frags;++i)
                mx_product<false>(out[i],load_mx_a<false>(w.data,w.scale,k,a0+16*i,a1+16*i,j),b);
        }
    }
}

__device__ __forceinline__ void bf_mma(float4& acc, const bf* a0, const bf* a1,
                                        const bf* b, bool valid_b=true) {
    const int offset = (threadIdx.x & 3) * 2;
    const auto* r = reinterpret_cast<const unsigned*>(a0 + offset);
    const auto* s = reinterpret_cast<const unsigned*>(a1 + offset);
    const auto* t = reinterpret_cast<const unsigned*>(b + offset);
    // A masked B column participates in the same warp-wide MMA with
    // zeros. No global load is needed for that physical row.
    const unsigned lo=valid_b?t[0]:0u,hi=valid_b?t[4]:0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(r[0]), "r"(s[0]), "r"(r[4]), "r"(s[4]), "r"(lo), "r"(hi));
}

// Split K among warps of a single CTA only. Warp 0 combines the FP32 sums in
// a fixed order. No atomics on model outputs and no global scratch for splits.
template<int Split, int Frags>
__device__ __forceinline__ bool finish_k(float4 (&acc)[Frags]) {
    if constexpr (Split > 1) {
        __shared__ float4 tmp[Split-1][Frags][32];
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp > 0) {
            #pragma unroll
            for (int i = 0; i < Frags; i++) tmp[warp-1][i][lane] = acc[i];
        }
        __syncthreads();
        if (warp > 0) return false;
        #pragma unroll
        for (int w = 0; w < Split-1; w++) {
            #pragma unroll
            for (int i = 0; i < Frags; i++) {
                const auto v = tmp[w][i][lane];
                acc[i].x += v.x; acc[i].y += v.y;
                acc[i].z += v.z; acc[i].w += v.w;
            }
        }
    }
    return true;
}

template<bool F32>
__device__ __forceinline__ void put(void* y, size_t i, float value) {
    if constexpr (F32) static_cast<float*>(y)[i] = value;
    else as_bf(y)[i] = bf16(value);
}

// Output columns are indexed by token, not by expert. A negative token is
// padding. All 32 lanes enter the shuffles even for a partial group.
template<bool Routed>
__device__ __forceinline__ void emit_activation(float a, float b, float c, float d,
                                               int token, int n, int col,
                                               uint8_t* data, uint8_t* scale) {
    const int g = (threadIdx.x & 31) >> 2;
    a = activate<Routed>(a);
    b = activate<Routed>(b);
    c = activate<Routed>(c);
    d = activate<Routed>(d);
    float peak = fmaxf(fmaxf(a, b), fmaxf(c, d));
    #pragma unroll
    for (int offset = 16; offset >= 4; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(full, peak, offset));
    if (token < 0) return;
    const unsigned e = ue8m0(peak);
    const float inv = inv_ue8m0(e);
    const size_t i = size_t(token) * n + col + g;
    const uint16_t ab = e4m3x2(a * inv, b * inv), cd = e4m3x2(c * inv, d * inv);
    data[i] = uint8_t(ab);
    data[i+8] = uint8_t(ab >> 8);
    data[i+16] = uint8_t(cd);
    data[i+24] = uint8_t(cd >> 8);
    if (g == 0) scale[i / 32] = uint8_t(e);
}

template<int Split>
constexpr int tile_threads() { return Split == 1 ? 128 : 32 * Split; }
template<int Split>
inline unsigned tile_blocks(size_t tiles) {
    return unsigned(Split == 1 ? (tiles + 3) / 4 : tiles);
}
template<int Split>
__device__ __forceinline__ unsigned tile_id() {
    return Split == 1 ? blockIdx.x * 4 + threadIdx.x / 32 : blockIdx.x;
}
template<int Split>
__device__ __forceinline__ int k_start() {
    return Split == 1 ? 0 : int(threadIdx.x) / 32;
}

// A warp dot for single-token BF16 projections and the FP32 router.
// Each thread reads eight aligned BF16 scalars in one 128-bit vector.
struct alignas(16) B8 { bf x[8]; };
template<int Rows, int Warps = 1>
__device__ __forceinline__ void bf_dot(const bf* x, const bf* w, int k,
                                      float (&acc)[Rows]) {
    const int group_lane = threadIdx.x % (32 * Warps);
    const auto* weight = reinterpret_cast<const B8*>(w);
    const auto* input = reinterpret_cast<const B8*>(x);
    const int vectors = k / 8;
    for (int i = group_lane; i < vectors; i += 32 * Warps) {
        const B8 rhs = weight[i];
        #pragma unroll
        for (int r = 0; r < Rows; r++) {
            const B8 lhs = input[r * vectors + i];
            #pragma unroll
            for (int j = 0; j < 8; j++) acc[r] = fmaf(f32(lhs.x[j]), f32(rhs.x[j]), acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; r++) acc[r] = warp_sum(acc[r]);
}

} // namespace hbm5
