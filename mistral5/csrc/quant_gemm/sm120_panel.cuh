#pragma once
#include "sm120_projection_tiles.cuh"
namespace hbm5::tiles {
// A weight fragment is common to the full token panel. The FP32
// accumulators for different tokens never alias or exchange terms.
template<int I,int Width,int Rows>
__device__ __forceinline__ void apply_k(float4 (&acc)[Rows][Width/8],const uint4* src,
                    Hbm5Mx8 x,int base,int n,unsigned lo,unsigned hi,unsigned sa,int block,int K) {
    auto a=src[I*32];
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        const int t=min(base+r,n-1);
        const auto* y=x.data+K*t+(4*block+I)*32+4*(threadIdx.x&3);
        unsigned sb=reinterpret_cast<const unsigned*>(x.scale)[t*(K/128)+block];
        unsigned v=word(y),z=word(y+16);
        columns::partial<I>(acc[r][0],a,v&lo,0,sa,sb);
        columns::partial<I>(acc[r][1],a,v&hi,0,sa,sb);
        columns::partial<I>(acc[r][Width==32 ? 2:0],a,0,z&lo,sa,sb);
        columns::partial<I>(acc[r][Width==32 ? 3:1],a,0,z&hi,sa,sb);
    }
}
template<int StaticK,int Width,int Rows,int Iter>
__device__ __forceinline__ void panel_rows(float2 (&out)[Rows],Hbm5Mx8 x,Hbm5Mx8 w,int base,int n,int tile,int stride=StaticK) {
    const int K=StaticK ? StaticK:stride;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned mask=0xffu<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0, hi=p==2+g/4 ? mask:0;
    const uint4* d=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* scale=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    float4 acc[Rows][Width/8]={};
    #pragma unroll Iter
    for(int j=0;j<K/128;++j) {
        unsigned sa=scale[j*16];
        const auto* a=d+j*128;
        apply_k<0,Width>(acc,a,x,base,n,lo,hi,sa,j,K);
        apply_k<1,Width>(acc,a,x,base,n,lo,hi,sa,j,K);
        apply_k<2,Width>(acc,a,x,base,n,lo,hi,sa,j,K);
        apply_k<3,Width>(acc,a,x,base,n,lo,hi,sa,j,K);
    }
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        if constexpr(Width==32) {
            mx_append(acc[r][0],acc[r][2]);
            mx_append(acc[r][1],acc[r][3]);
        }
        mx_append(acc[r][0],acc[r][1]);
        out[r]=mx8_fold(acc[r][0]);
    }
}
template<int Width,bool Act,int Rows,int Iter,bool Flip>
__global__ void ordered_panel(Hbm5Mx8 x,Hbm5Mx8 w,void* out,uint8_t* sy,int rows,int n,int K) {
    constexpr int F=Act ? 2:1;
    const int blocks=(rows+Rows-1)/Rows,cols=n/(16*F);
    int work=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(work>=blocks*cols) return;
    int base=(Flip ? work%blocks:work/cols)*Rows,tile=(Flip ? work/blocks:work%cols)*F;
    const int p=threadIdx.x&3,g=(threadIdx.x&31)>>2,col=tile*16;
    float2 a[Rows],b[Rows];
    panel_rows<0,Width,Rows,Iter>(a,x,w,base,rows,tile,K);
    if constexpr(Act) panel_rows<0,Width,Rows,Iter>(b,x,w,base,rows,tile+1,K);
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        const int t=base+r;
        if constexpr (Act) {
            emit_activation<false>(a[r].x,a[r].y,b[r].x,b[r].y,p || t>=rows ? -1:t,n,col,
                                   static_cast<uint8_t*>(out),sy);
        } else if(!p && t<rows) {
            put<false>(out,t*n+col+g,a[r].x);
            put<false>(out,t*n+col+g+8,a[r].y);
        }
    }
}
} // namespace hbm5::tiles
