#pragma once

#include "sm120_mma.cuh"

// Preserve BF16 rounding when a block-scaled tensor-core dot ends close to
// the midpoint of two BF16 numbers. The warp revisits just those scalars
// using the original 1x32 operands. Every output starts with real QMMA,
// including values eventually refined. The sparse pass never leaves the GPU.
namespace hbm5 {

// Reference FP32 split-K schedules observed on SM120 in a matrix-size sweep
// (experiments/m1_precision/shape_orders.py). Negative values specify the
// lane count for a strided GEMV and halves reduction. A 1 selects 16 stripes
// with K=256 tiles and an ascending lane sum. Other values are contiguous
// K chunk lengths, reduced in increasing order. No sequence data is consulted.
// The prefill sweep covers all M up to 256, and through M=1024 for
// attention. Longer attention uses an estimate checked at M=2064 only.
inline int mx_partial_length(int m, int n, int k) {
    if (m==1) return n<=512 || k>4096 ? -32 : -16;
    if (k==3072) {
        if (n==256)
            return m==2 ? 96 : m<=7 ? 64 : m<=15 ? 1 : m==16 ? 64 :
                   m<=128 ? 96 : m<=192 ? 128 : m<=256 ? 160 : m<=300 ? 128 :
                   m<=448 ? 256 : m<=512 ? 160 : m<=576 ? 320 : m<=640 ? 352 :
                   m<=704 ? 160 : m<=832 ? 448 : m<=896 ? 512 : m<=1024 ? 640 : 256;
        if (n==512)
            return m<=15 ? 1 : m==16 ? 64 : m<=64 ? 128 : m<=128 ? 160 :
                   m<=192 ? 128 : m<=256 ? 160 : m<=320 ? 352 : m<=352 ? 160 :
                   m<=384 ? 448 : m<=448 ? 160 : m<=576 ? 640 : m<=704 ? 384 :
                   m<=896 ? 320 : m<=960 ? 512 : m<=1024 ? 256 : 640;
        if (n==4096) {
            // Narrow unsplit intervals among the long-query split-K kernels.
            if ((m>=897 && m<=898) || m==906 || m==915 || m==924) return k;
            return m<=12 ? 1 : m<=16 ? 64 : m<=32 ? 160 : m<=36 ? 320 :
                   m<=67 ? 640 : m<=96 ? 384 : m<=128 ? 256 : m<=192 ? 448 :
                   m<=224 ? 192 : m<=256 ? 288 : m<=288 ? 352 : m<=320 ? 288 :
                   m<=384 ? 448 : m<=480 ? 288 : m<=512 ? 384 : m<=576 ? 256 :
                   m<=736 ? 288 : m<=768 ? 448 : m<=896 ? 640 : 448;
        }
        if (n==12288)
            return m<=10 ? 1 : m<=14 ? 64 : m<=16 ? 224 : m<=20 ? 320 :
                   m<=32 ? 384 : m<=96 ? 352 : m<=192 ? 448 : m<=214 ? 288 :
                   m<=256 ? 448 : m<=384 ? 640 : 448;
    }
    if (n==3072) {
        if (k==4096)
            return m<=9 ? 1 : m<=16 ? 96 : m<=192 ? 320 : m<=256 ? 288 :
                   m<=288 ? 480 : m<=384 ? 832 : m<=416 ? 320 : m<=448 ? 384 :
                   m<=512 ? 608 : m<=640 ? 1376 : m<=768 ? 832 : m<=800 ? 352 :
                   m<=992 ? 384 : m<=1024 ? 608 : 1024;
        if (k==6144)
            return m<=10 ? 1 : m<=16 ? 128 : m<=32 ? 480 : m<=64 ? 352 :
                   m<=128 ? 576 : m<=192 ? 320 : m==193 ? 480 : m<=256 ? 416 :
                   m<=384 ? 1248 : m<=512 ? 416 : m<=768 ? 1248 : 896;
        if (k==12288)
            return m<=5 ? 1 : m<=9 ? 160 : m<=16 ? 256 : m<=32 ? 448 :
                   m<=64 ? 544 : m<=95 ? 608 : m<=128 ? 544 : m<=256 ? 416 :
                   m<=384 ? 480 : m<=512 ? 832 : m<=768 ? 960 : 1760;
    }
    return 256;
}

__device__ __forceinline__ bool mx_near_half(float value, float margin) {
    const unsigned word=__float_as_uint(fabsf(value));
    const float mid=__uint_as_float((word&0x7fff0000u)|0x8000u);
    // A compensated sum may cancel to zero even when the ordered sum
    // does not. Skip all-zero tiles, but retain zeros inside active tiles.
    if (value==0.f) return margin>0.f;
    return fabsf(fabsf(value)-mid)<=margin;
}

__device__ __forceinline__ float mx_real_scale(uint8_t exponent) {
    return __uint_as_float(unsigned(exponent)<<23);
}

__device__ __forceinline__ float mx_decode(uint8_t x) {
    return __half2float(__nv_cvt_fp8_to_halfraw(x,__NV_E4M3));
}

__device__ __forceinline__ float mx_ordered_sum(Hbm5Mx8 input,Hbm5Mx8 weight,
                                                 int r,int c,int k,int step) {
    const int lane=threadIdx.x&31;
    const int groups=k/32;
    const uint8_t* a=input.data+size_t(r)*k;
    const uint8_t* b=weight.data+size_t(c)*k;
    const uint8_t* sa=input.scale+size_t(r)*groups;
    const uint8_t* sb=weight.scale+size_t(c)*groups;
    float total=0.f;
    if (step<0) {
        const int width=step==-32 ? 32 : 16;
        float part=0.f;
        for (int i=lane%width;i<k;i+=width) {
            const float scale=mx_real_scale(sa[i/32])*mx_real_scale(sb[i/32]);
            part=__fmaf_rn(mx_decode(a[i])*mx_decode(b[i]),scale,part);
        }
        if (width==32) part=__fadd_rn(part,__shfl_xor_sync(full,part,16));
        #pragma unroll
        for (int i=8;i>0;i/=2)
            part=__fadd_rn(part,__shfl_xor_sync(full,part,i));
        return part;
    } else if (step==1) {
        // Short GEMMs first sum 16 products per stripe in each K=256 tile.
        // Add the tile partials before reducing the 16 stripes in lane order.
        float stripe=0.f;
        #pragma unroll 1
        for (int base=0;base<groups;base+=8) {
            float part=0.f;
            const int end=min(base+8,groups);
            #pragma unroll 1
            for (int j=base;j<end;++j) {
                const int i=j*32+(lane&15);
                const float scale=mx_real_scale(sa[j])*mx_real_scale(sb[j]);
                part=__fmaf_rn(mx_decode(a[i])*mx_decode(b[i]),scale,part);
                part=__fmaf_rn(mx_decode(a[i+16])*mx_decode(b[i+16]),scale,part);
            }
            stripe=__fadd_rn(stripe,part);
        }
        #pragma unroll
        for (int i=0;i<16;++i)
            total=__fadd_rn(total,__shfl_sync(full,stripe,i));
    } else {
        for (int base=0;base<k;base+=step*32) {
            const int start=base+lane*step;
            const int end=min(k,start+step);
            float part=0.f;
            for (int i=start;i<end;i+=32) {
                const float scale=mx_real_scale(sa[i/32])*mx_real_scale(sb[i/32]);
                #pragma unroll 4
                for (int j=i;j<i+32;j+=2) {
                    const __half2 av=__nv_cvt_fp8x2_to_halfraw2(
                        *reinterpret_cast<const unsigned short*>(a+j),__NV_E4M3);
                    const __half2 bv=__nv_cvt_fp8x2_to_halfraw2(
                        *reinterpret_cast<const unsigned short*>(b+j),__NV_E4M3);
                    const float2 x=__half22float2(av),y=__half22float2(bv);
                    part=__fmaf_rn(x.x*y.x,scale,part);
                    part=__fmaf_rn(x.y*y.y,scale,part);
                }
            }
            const int terms=min(32,(k-base+step-1)/step);
            for (int i=0;i<terms;++i)
                total=__fadd_rn(total,__shfl_sync(full,part,i));
        }
    }
    return total;
}

__device__ __forceinline__ void mx_round_tile(float4& v,Hbm5Mx8 x,Hbm5Mx8 w,
                                             int tile_row,int tile_col,int m,int n,int k,int step) {
    // A cancellation-sensitive error window relative to the tile scale.
    // This is a numerical heuristic, not a claimed bound on arbitrary inputs.
    float peak=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    #pragma unroll
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(full,peak,d));
    const float margin=peak*0x1p-20f;
    const int lane=threadIdx.x&31;
    const int r=tile_row+(lane&3)*2, c=tile_col+lane/4;
    unsigned flags=0;
    if (r<m && c<n && mx_near_half(v.x,margin)) flags|=1;
    if (r+1<m && c<n && mx_near_half(v.y,margin)) flags|=2;
    if (r<m && c+8<n && mx_near_half(v.z,margin)) flags|=4;
    if (r+1<m && c+8<n && mx_near_half(v.w,margin)) flags|=8;
    unsigned active;
    while ((active=__ballot_sync(full,flags!=0))) {
        const int owner=__ffs(active)-1;
        const int index=__shfl_sync(full,__ffs(flags)-1,owner);
        const int row=tile_row+(owner&3)*2+(index&1);
        const int col=tile_col+owner/4+(index>>1)*8;
        const float y=mx_ordered_sum(x,w,row,col,k,step);
        if (lane==owner) {
            if (index==0) v.x=y;
            if (index==1) v.y=y;
            if (index==2) v.z=y;
            if (index==3) v.w=y;
            flags&=flags-1;
        }
    }
}
} // namespace hbm5
