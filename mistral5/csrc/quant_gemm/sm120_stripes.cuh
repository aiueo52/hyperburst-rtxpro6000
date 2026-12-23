#pragma once
#include "sm120_mma.cuh"

// Reuse the independent columns of an m16n8k32 instruction at small M.
// Each nonzero product belongs to a single QMMA. No second evaluation of
// an output, conversion of FP8 weights to scalars, or intermediate buffer.
namespace hbm5 {

// Negative widths fold a power-of-two row of stripes. Zero first forms
// 16 stripe sums over K256. Positive counts specify contiguous K32 groups.
__host__ __device__ __forceinline__ int mx8_plan(int m,int n,int k) {
    if (m==1) return n<=512 || k>4096 ? -32:-16;
    if (k==3072 && m<=16) {
        if (n==256) return m==2 ? 3 : (m<=7 || m==16) ? 2 : 0;
        if (n==512) return m==16 ? 2:0;
        if (n==4096) return m>12 ? 2:0;
        if (n==12288) return m<=10 ? 0 : m<=14 ? 2:7;
    }
    if (k==3072 && n==12288 && m<=20) return 10;
    if (n==3072 && m<=16) {
        if (k==4096) return m<=9 ? 0:3;
        if (k==6144) return m<=10 ? 0:4;
        if (k==12288) return m<=5 ? 0 : m<=9 ? 5:8;
    }
    return mx_chunk_blocks(m,n,k);
}

__device__ __forceinline__ float2 mx8_fold(float4 v) {
    #pragma unroll
    for (int offset=2;offset;offset>>=1) {
        v.x+=__shfl_xor_sync(full,v.x,offset,4);
        v.y+=__shfl_xor_sync(full,v.y,offset,4);
        v.z+=__shfl_xor_sync(full,v.z,offset,4);
        v.w+=__shfl_xor_sync(full,v.w,offset,4);
    }
    return {v.x+v.y,v.z+v.w};
}
// Native MXFP8 for single-query contractions. Four scale bytes are
// selected by constant QMMA operands. As in the scalar-scale path,
// every nonzero product contributes exactly once to its K stripe.
namespace columns {
template<int Byte>
__device__ __forceinline__ void partial(float4& a,uint4 w,unsigned lo,unsigned hi,unsigned sa,unsigned sb) {
    float4 dot{};
    constexpr uint16_t i=Byte,z=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(dot.x), "+f"(dot.y), "+f"(dot.z), "+f"(dot.w)
        : "r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),
          "r"(lo),"r"(hi),"r"(sa),"r"(sb),"h"(i),"h"(z));
    mx_append(a,dot);
}
template<int Byte,int Width>
__device__ __forceinline__ void whole(float4* acc,const uint8_t* ptr,int k,
                                    const uint8_t* x,unsigned lo,unsigned hi,unsigned sa,unsigned sb) {
    int p=threadIdx.x&3;
    auto* weight_ptr=ptr+Byte*32+4*p;
    uint4 w{word(weight_ptr),word(weight_ptr+8*k),word(weight_ptr+16),word(weight_ptr+8*k+16)};
    unsigned a=word(x+Byte*32+4*p),b=word(x+Byte*32+4*p+16);
    partial<Byte>(acc[0],w,a&lo,0,sa,sb);
    partial<Byte>(acc[1],w,a&hi,0,sa,sb);
    partial<Byte>(acc[Width==32?2:0],w,0,b&lo,sa,sb);
    partial<Byte>(acc[Width==32?3:1],w,0,b&hi,sa,sb);
}
template<int Width,int Iter>
__device__ __forceinline__ float2 direct(Hbm5Mx8 x,Hbm5Mx8 weight,int row,int a,int k) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3, count=k/32;
    unsigned mask=0xffu<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    const auto* d=weight.data+size_t(a)*k;
    const auto* w=reinterpret_cast<const unsigned*>(weight.scale+size_t(a+8*(p&1))*count);
    const auto* b=x.data+size_t(row)*k;
    const auto* sx=reinterpret_cast<const unsigned*>(x.scale+size_t(row)*count);
    float4 acc[Width==32?4:2]={};
    #pragma unroll Iter
    for(int j=0;j<count/4;++j) {
        unsigned sa=w[j],sb=sx[j];
        const auto* base=d+j*128;
        const auto* y=b+j*128;
        whole<0,Width>(acc,base,k,y,lo,hi,sa,sb);
        whole<1,Width>(acc,base,k,y,lo,hi,sa,sb);
        whole<2,Width>(acc,base,k,y,lo,hi,sa,sb);
        whole<3,Width>(acc,base,k,y,lo,hi,sa,sb);
    }
    if constexpr (Width==32) { mx_append(acc[0],acc[2]); mx_append(acc[1],acc[3]); }
    mx_append(acc[0],acc[1]);
    return mx8_fold(acc[0]);
}
__host__ __device__ __forceinline__ bool aligned(Hbm5Mx8 x,Hbm5Mx8 w,int k) {
    return !(k%128) &&
           !((reinterpret_cast<uintptr_t>(x.scale)|reinterpret_cast<uintptr_t>(w.scale)|
              reinterpret_cast<uintptr_t>(x.data)|reinterpret_cast<uintptr_t>(w.data))&3);
}
} // namespace columns

__device__ __forceinline__ void mx8_append_columns(float2& sum,float4 v) {
    #pragma unroll
    for (int p=0;p<4;++p) {
        sum.x+=__shfl_sync(full,v.x,p,4);
        sum.y+=__shfl_sync(full,v.z,p,4);
        sum.x+=__shfl_sync(full,v.y,p,4);
        sum.y+=__shfl_sync(full,v.w,p,4);
    }
}

template<int Width>
__device__ __forceinline__ float2 mx8_stripes(Hbm5Mx8 x,Hbm5Mx8 w,int k,int row,int a0,int a1) {
    static_assert(Width==16 || Width==32 || Width==0);
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned mask=0xffu<<(8*(g&3));
    const bool upper=p>=2, active=(p&1)==(g>>2);
    float4 acc[Width==32 ? 4:2]={},sums[2]={};
    #pragma unroll 1
    for (int j=0;j<k/32;++j) {
        const auto a=load_mx_a<false>(w.data,w.scale,k,a0,a1,j);
        const auto b=load_mx_b(x,k,row,j);
        const unsigned lo=active ? (b.lo&mask):0,hi=active ? (b.hi&mask):0;
        #pragma unroll
        for (int u=0;u<4;++u) {
            const bool match=bool(u&1)==upper;
            BFrag z{(match && u<2) ? lo:0,(match && u>=2) ? hi:0,b.scale};
            mx_product<false>(acc[Width==32 ? u : (u&1)],a,z);
        }
        if constexpr (Width==0) {
            if ((j&7)==7) {
                mx_append(sums[0],acc[0]); mx_append(sums[1],acc[1]);
                acc[0]={}; acc[1]={};
            }
        }
    }
    if constexpr (Width==0) {
        mx_append(sums[0],acc[0]); mx_append(sums[1],acc[1]);
        float2 serial{};
        mx8_append_columns(serial,sums[0]); mx8_append_columns(serial,sums[1]);
        return serial;
    } else {
        if constexpr (Width==32) {
            mx_append(acc[0],acc[2]); mx_append(acc[1],acc[3]);
        }
        mx_append(acc[0],acc[1]);
        return mx8_fold(acc[0]);
    }
}

// Each token occupies two adjacent columns, carrying consecutive K terms.
// Sixteen instructions consume a K32 tile for four tokens. The two 16-row
// halves are reused directly without a warp broadcast for every term.
template<int Frags>
__device__ __forceinline__ void mx8_sequences(float2 (&out)[Frags],Hbm5Mx8 x,Hbm5Mx8 w,
                     int k,int first,int rows,int a0,int a1,int chunk) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int row=min(first+(g>>1),rows-1);
    const unsigned mask=0xffu<<(8*(g&1));
    #pragma unroll 1
    for (int base=0;base<k/32;base+=chunk) {
        float2 local[Frags]={};
        const int stop=min(k/32,base+chunk);
        #pragma unroll 1
        for (int j=base;j<stop;++j) {
            AFrag a[Frags];
            #pragma unroll
            for (int i=0;i<Frags;++i)
                a[i]=load_mx_a<false>(w.data,w.scale,k,a0+i*16,a1+i*16,j);
            const auto b=load_mx_b(x,k,row,j);
            #pragma unroll
            for (int u=0;u<16;++u) {
                const bool active=(u&7)/2==p;
                const unsigned pick=mask<<((u&1)*16);
                const BFrag z{(active && u<8) ? (b.lo&pick):0,
                              (active && u>=8) ? (b.hi&pick):0,b.scale};
                #pragma unroll
                for (int i=0;i<Frags;++i) {
                    float4 v{};
                    mx_mma<false>(v,a[i],z);
                    local[i].x+=v.x; local[i].y+=v.z;
                    local[i].x+=v.y; local[i].y+=v.w;
                }
            }
        }
        #pragma unroll
        for (int i=0;i<Frags;++i) {
            out[i].x+=local[i].x; out[i].y+=local[i].y;
        }
    }
}
} // namespace hbm5
