#pragma once
#include "sm120_stripes.cuh"
namespace hbm5::tiles {
// Native FP8 tile arranged by 16 output rows and 32 input columns, with
// factors grouped by 4 successive K blocks at matching logical lanes.
template<int I,int Width>
__device__ __forceinline__ void narrow_k(float4* acc,const uint4* ptr,const uint8_t* x,
                                         unsigned lo,unsigned hi,unsigned sw,unsigned sx) {
    const int p=threadIdx.x&3;
    uint4 w=ptr[I*32];
    unsigned a=word(x+I*32+4*p),b=word(x+I*32+4*p+16);
    columns::partial<I>(acc[0],w,a&lo,0,sw,sx);
    columns::partial<I>(acc[1],w,a&hi,0,sw,sx);
    columns::partial<I>(acc[Width==32?2:0],w,0,b&lo,sw,sx);
    columns::partial<I>(acc[Width==32?3:1],w,0,b&hi,sw,sx);
}

template<int K,int Iter=2,int Width=16>
__device__ __forceinline__ float2 narrow(Hbm5Mx8 x,Hbm5Mx8 w,int row,int tile) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned mask=0xffu<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0, hi=p==2+g/4 ? mask:0;
    const uint4* d=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* scale=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    const auto* b=x.data+size_t(row)*K;
    const auto* sx=reinterpret_cast<const unsigned*>(x.scale)+size_t(row)*(K/128);
    float4 acc[Width==32 ? 4:2]={};
    #pragma unroll Iter
    for(int j=0;j<K/128;++j) {
        unsigned sa=scale[j*16],sb=sx[j];
        const auto* base=d+j*128;
        const auto* y=b+j*128;
        narrow_k<0,Width>(acc,base,y,lo,hi,sa,sb);
        narrow_k<1,Width>(acc,base,y,lo,hi,sa,sb);
        narrow_k<2,Width>(acc,base,y,lo,hi,sa,sb);
        narrow_k<3,Width>(acc,base,y,lo,hi,sa,sb);
    }
    if constexpr(Width==32) {mx_append(acc[0],acc[2]);mx_append(acc[1],acc[3]);}
    mx_append(acc[0],acc[1]);
    return mx8_fold(acc[0]);
}

template<int K,int Frags,int Pack=1,int Unroll=4>
__device__ __forceinline__ void wide(float4 (&acc)[Pack][Frags],Hbm5Mx8 x,Hbm5Mx8 w,
            int base,int n,int tile) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3,warp=threadIdx.x>>5;
    const uint4* __restrict__ data=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* __restrict__ scales=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    // Split 8. Every warp visits K in its original order, j=warp+8*i.
    #pragma unroll Unroll
    for(int j=warp;j<K/32;j+=8) {
        BFrag b[Pack];
        #pragma unroll
        for (int q=0;q<Pack;++q) b[q]=load_mx_b(x,K,min(base+g+q*8,n-1),j);
        #pragma unroll
        for (int i=0;i<Frags;++i) {
            const auto f=data[j*32+i*K];
            const unsigned a=scales[(j/4)*16+i*(K/8)]>>(8*(warp&3));
            const AFrag af{f.x,f.y,f.z,f.w,a};
            #pragma unroll
            for (int q=0;q<Pack;++q) mx_product<false>(acc[q][i],af,b[q]);
        }
    }
}
template<int P,int F>
__device__ __forceinline__ bool finish_tiles(float4 (&acc)[P][F]) {
    __shared__ float4 tmp[7][P][F][32];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    if(warp) {
        #pragma unroll
        for(int q=0;q<P;++q) {
            #pragma unroll
            for(int i=0;i<F;++i) tmp[warp-1][q][i][lane]=acc[q][i];
        }
    }
    __syncthreads();
    if(warp) return false;
    #pragma unroll
    for(int j=0;j<7;++j) {
        #pragma unroll
        for(int q=0;q<P;++q) {
            #pragma unroll
            for(int i=0;i<F;++i) mx_append(acc[q][i],tmp[j][q][i][lane]);
        }
    }
    return true;
}
} // namespace hbm5::tiles
