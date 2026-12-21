#pragma once

#include "sm120_mma.cuh"

// Tiled E4M3 weights with a paired, positive binary16 multiplier
// per K=32 block. Inputs are split into high and residual E4M3 fragments.
// Both use the same power-of-two scale so the two native QMMA products
// need just one FP16 weight scale and one final accumulation per block.
namespace hbm5 {
// One 16x32 warp tile. Weight row r = 16*t + 8*h + g and column
// c = 32*b + 16*d + 4*p + j map to [t,b,g,p,d,h,j]. Lane 4*g+p
// consumes one aligned uint4. The binary16 scale pair lives at [t,b,g].
__host__ __device__ __forceinline__ size_t fp8_tile(int r,int k,int b) {
    return size_t(r/16)*(k/32)+b;
}
__host__ __device__ __forceinline__ size_t fp8_weight_index(int r,int k,int c) {
    const size_t t=fp8_tile(r,k,c/32);
    const int lane=(r&7)*4+((c>>2)&3);
    return t*512+16*lane+((c&16)>>1)+((r&8)>>1)+(c&3);
}
__host__ __device__ __forceinline__ size_t fp8_scale_index(int r,int k,int b) {
    return fp8_tile(r,k,b)*16+2*(r&7)+((r&8)>>3);
}

struct Fp8Pair {
    BFrag hi, lo;
};

__device__ __forceinline__ float2 unpack_fp8(uint16_t pair) {
    const __half2 decoded = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
    return __half22float2(decoded);
}

// Low 16 bits = codes for the high approximation, high 16 bits = codes
// for 16 times its residual. BF16's low four mantissa bits then fit E4M3
// on normal inputs. Tiny residuals can round in the E4M3 subnormal range.
__device__ __forceinline__ unsigned split_fp8(float x0, float x1, float inv) {
    const float a=x0*inv, b=x1*inv;
    const uint16_t hi=e4m3x2(a,b);
    const float2 q=unpack_fp8(hi);
    const uint16_t lo=e4m3x2((a-q.x)*16.f,(b-q.y)*16.f);
    return unsigned(hi) | (unsigned(lo)<<16);
}

__device__ __forceinline__ uint2 split4_fp8(RmsVec4 x, float inv) {
    const unsigned ab=split_fp8(f32(x.x[0]),f32(x.x[1]),inv);
    const unsigned cd=split_fp8(f32(x.x[2]),f32(x.x[3]),inv);
    return make_uint2(__byte_perm(ab,cd,0x5410),__byte_perm(ab,cd,0x7632));
}

__device__ __forceinline__ float peak4_fp8(RmsVec4 x) {
    return fmaxf(fmaxf(fabsf(f32(x.x[0])),fabsf(f32(x.x[1]))),
                 fmaxf(fabsf(f32(x.x[2])),fabsf(f32(x.x[3]))));
}

__device__ __forceinline__ Fp8Pair fp8_input(const bf* x,int k,int tok,int block) {
    const size_t i = size_t(tok)*k + block*32 + (threadIdx.x & 3)*4;
    const auto* src = reinterpret_cast<const RmsVec4*>(x+i);
    const RmsVec4 a=src[0], b=src[4];
    float peak = fmaxf(peak4_fp8(a),peak4_fp8(b));
    peak = fmaxf(peak, __shfl_xor_sync(full,peak,2,4));
    peak = fmaxf(peak, __shfl_xor_sync(full,peak,1,4));
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    const uint2 qa=split4_fp8(a,inv), qb=split4_fp8(b,inv);
    return {{qa.x,qb.x,e},{qa.y,qb.y,e}};
}

__device__ __forceinline__ Fp8Pair fp8_prepared(const uint8_t* scratch,
                                                int rows,int k,int tok,int block) {
    const size_t count=size_t(rows)*k;
    const size_t i = size_t(tok)*k + block*32 + (threadIdx.x & 3)*4;
    const unsigned e=scratch[count*2+i/32];
    return {{word(scratch+i),word(scratch+i+16),e},
            {word(scratch+count+i),word(scratch+count+i+16),e}};
}

__device__ __forceinline__ void fp8_mma_pair(float4& acc,Hbm5Fp8W w,Fp8Pair x,
                                             int k,int row0,int /*row1*/,int block) {
    const int lane=threadIdx.x&31;
    const size_t t=fp8_tile(row0,k,block);
    const uint4 v=reinterpret_cast<const uint4*>(w.data)[t*32+lane];
    const AFrag w_frag{v.x,v.y,v.z,v.w,127};
    const auto sc=reinterpret_cast<const __half2*>(w.scale)[t*8+lane/4];
    const float2 scales=__half22float2(sc);
    const float s0=scales.x,s1=scales.y;
    float4 hi{}, lo{};
    mx_mma<false>(hi,w_frag,x.hi);
    mx_mma<false>(lo,w_frag,x.lo);
    acc.x=fmaf(hi.x+lo.x*0.0625f,s0,acc.x);
    acc.y=fmaf(hi.y+lo.y*0.0625f,s0,acc.y);
    acc.z=fmaf(hi.z+lo.z*0.0625f,s1,acc.z);
    acc.w=fmaf(hi.w+lo.w*0.0625f,s1,acc.w);
}

// The caller supplies valid row0, row1 and tok for every lane, including
// partial tiles. g=lane/4 selects the weight row and input column of B.
__device__ __forceinline__ void fp8_mma(float4& acc,Hbm5Fp8W w,const bf* x,
                                        int k,int row0,int row1,int tok,int block) {
    fp8_mma_pair(acc,w,fp8_input(x,k,tok,block),k,row0,row1,block);
}

// Turbo-only dense 2-bit residual. Each 16x32 tile has the common
// 512-byte payload followed by 128 correction bytes. The paired FP16
// scales remain a separate 32-byte plane per tile. Each lane reads one
// uint4 and one selector word. Selector bit pairs 0/1 and 2/3 in each
// nibble describe the two weight rows. The second K half starts at bit 16.
__device__ __forceinline__ unsigned d2_expand(unsigned q,unsigned select) {
    // The high approximation is bounded by 240. For a normal high code
    // with exponent e, the low code is +/- {1,3} * 2^e. Adding 0x0c
    // increments the exponent and sets the leading mantissa bit. No byte
    // can exceed 0xfc. The exponent-zero case uses 0 and 0x0c exactly.
    const unsigned extra=__byte_perm(0x8c800c00u,0u,select&0x3333u);
    return (q&0x78787878u)+extra;
}

__device__ __forceinline__ void fp8_d2_mma_pair(float4& acc,Hbm5Fp8W w,Fp8Pair x,
                                                int k,int row0,int /*row1*/,int block) {
    const unsigned lane=threadIdx.x&31;
    const size_t t=fp8_tile(row0,k,block);
    const auto* tile=w.data+t*640;
    const uint4 v=reinterpret_cast<const uint4*>(tile)[lane];
    const unsigned code=reinterpret_cast<const unsigned*>(tile+512)[lane];
    const auto scales=__half22float2(reinterpret_cast<const __half2*>(w.scale)[t*8+lane/4]);
    const AFrag high{v.x,v.y,v.z,v.w,127};
    const AFrag low{d2_expand(v.x,code),d2_expand(v.y,code>>2),
                    d2_expand(v.z,code>>16),d2_expand(v.w,code>>18),121};
    float4 hi{},lo{};
    mx_mma<false>(hi,high,x.hi);
    mx_mma<false>(lo,high,x.lo);
    // The native UE8M0 scale 121 on the residual plane is exactly 1/64.
    // Retain the low-by-low cross term and the original activation pair.
    mx_mma<false>(hi,low,x.hi);
    mx_mma<false>(lo,low,x.lo);
    acc.x=fmaf(hi.x+lo.x*0.0625f,scales.x,acc.x);
    acc.y=fmaf(hi.y+lo.y*0.0625f,scales.x,acc.y);
    acc.z=fmaf(hi.z+lo.z*0.0625f,scales.y,acc.z);
    acc.w=fmaf(hi.w+lo.w*0.0625f,scales.y,acc.w);
}
__device__ __forceinline__ void fp8_d2_mma(float4& acc,Hbm5Fp8W w,const bf* x,
                                           int k,int row0,int row1,int tok,int block) {
    fp8_d2_mma_pair(acc,w,fp8_input(x,k,tok,block),k,row0,row1,block);
}
} // namespace hbm5
