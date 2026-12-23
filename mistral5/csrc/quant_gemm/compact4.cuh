#pragma once
#include "sm120_mma.cuh"
namespace hbm5::compact4 {
// A warp reads a contiguous 16x32 tile. Two rows share one byte per K.
template<int K,bool First>
__device__ __forceinline__ void project(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,
                                         int rows,int n,int tile,int first) {
    constexpr int fragments=First?2:1;
    constexpr unsigned mask=0x3c3c3c3cu;
    int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    float4 sum[fragments]={};
    #pragma unroll 4
    for(int j=threadIdx.x/32;j<K/32;j+=8) {
        auto b=load_mx_b(x,K,min(rows-1,first+g),j);
        #pragma unroll
        for(int u=0;u<fragments;++u) {
            int id=(tile*fragments+u)*(K/32)+j;
            auto v=reinterpret_cast<const uint2*>(w.data)[id*32+lane];
            AFrag a{(v.x<<2)&mask,(v.x>>2)&mask,(v.y<<2)&mask,(v.y>>2)&mask,
                    w.scale[id*16+2*g+(p&1)]};
            mx_mma<true>(sum[u],a,b);
        }
    }
    if(!finish_k<8>(sum))return;
    int r=first+2*p;
    auto a=sum[0];
    if constexpr(First) {
        auto b=sum[1];
        emit_activation<false>(a.x,a.z,b.x,b.z,r<rows?r:-1,n,tile*32,static_cast<uint8_t*>(y),sy);
        emit_activation<false>(a.y,a.w,b.y,b.w,r+1<rows?r+1:-1,n,tile*32,static_cast<uint8_t*>(y),sy);
    } else {
        int c=tile*16+g;
        auto out=static_cast<bf*>(y);
        if(r<rows){out[size_t(r)*n+c]=bf16(a.x);out[size_t(r)*n+c+8]=bf16(a.z);}
        if(r+1<rows){out[size_t(r+1)*n+c]=bf16(a.y);out[size_t(r+1)*n+c+8]=bf16(a.w);}
    }
}
}
