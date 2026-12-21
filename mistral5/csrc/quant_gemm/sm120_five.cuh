#pragma once
#include "sm120_dsa_qkv.cuh"
namespace hbm5::tiles::five {
struct Args {
    DsaQkv a;
    const bf *x,*ik,*iw;
    bf *ko,*wo;
};
// Indexer weights in the network's packed tensor arena are vector aligned.
// Each BF16 product keeps the exact thread and reduction order of index_vector.
template<int Rows,int Unroll>
__device__ __forceinline__ void indexer(Args v,int z) {
    const int tid=threadIdx.x,beg=z/132*Rows,j=z%132;
    const bf* w=(j<128?v.ik+j*3072:v.iw+(j-128)*3072);
    const int n=min(Rows,v.a.rows-beg);
    float acc[Rows]={};
    #pragma unroll Unroll
    for(int h=0;h<3;++h) {
        const int k=h*128+tid;
        auto v8=reinterpret_cast<const B8*>(w)[k];
        #pragma unroll
        for(int r=0;r<Rows;++r) if(r<n) {
            auto x8=reinterpret_cast<const B8*>(v.x+(beg+r)*3072)[k];
            #pragma unroll
            for(int l=0;l<8;++l)
                acc[r]=fmaf(float(v8.x[l]),float(x8.x[l]),acc[r]);
        }
    }
    __shared__ float sums[Rows][4];
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        float x=warp_sum(acc[r]);
        if(!(tid&31)) sums[r][tid>>5]=x;
    }
    __syncthreads();
    if(tid<n) {
        float x=(sums[tid][0]+sums[tid][2])+(sums[tid][1]+sums[tid][3]);
        if(j<128)v.ko[(beg+tid)*128+j]=bf16(x);
        else v.wo[(beg+tid)*4+j-128]=bf16(x);
    }
}
template<int Rows,int Unroll,int Iter,int Order,int Tiling>
__global__ void __launch_bounds__(128,2) joined(Args v) {
    const DsaQkv& a=v.a;
    const int count=132*((a.rows+Rows-1)/Rows);
    const int panels=(a.rows+Tiling-1)/Tiling;
    const int nd=panels*72;
    int i=blockIdx.x;
    if constexpr(Order==0) {
        if(i<count)return indexer<Rows,Unroll>(v,i);
        i-=count;
    } else if constexpr(Order==1) {
        if(i>=nd)return indexer<Rows,Unroll>(v,i-nd);
    } else {
        const int limit=min(nd,count);
        if(i<2*limit) {
            if(!(i&1))return indexer<Rows,Unroll>(v,i/2);
            i/=2;
        } else if(nd<count) return indexer<Rows,Unroll>(v,i-nd);
        else i-=count;
    }
    const int w=i*4+threadIdx.x/32;
    const bool horizontal=a.rows<=4;
    const int tile=horizontal?w%288:w/panels;
    const int first=Tiling*(horizontal?w/288:w%panels);
    if(tile<256)
        write_qkv<Tiling,Iter,16>(a.input,a.q,a.qo,4096,first,a.rows,tile);
    else
        write_qkv<Tiling,Iter,32>(a.input,tile<272?a.k:a.v,tile<272?a.ko:a.vo,
                                  256,first,a.rows,tile&15);
}
template<int Rows,int Unroll,int Iter,int Order,int Tiling=1>
inline cudaError_t run(Args v,cudaStream_t stream) {
    auto n=v.a.rows;
    if(n<1 || n>64 || !v.x || !v.ik || !v.iw || !v.ko || !v.wo ||
        ((uintptr_t(v.x)|uintptr_t(v.ik)|uintptr_t(v.iw))&15) ||
        ((uintptr_t(v.ko)|uintptr_t(v.wo))&1))return cudaErrorInvalidValue;
    int grid=132*((n+Rows-1)/Rows)+72*((n+Tiling-1)/Tiling);
    joined<Rows,Unroll,Iter,Order,Tiling><<<grid,128,0,stream>>>(v);
    return cudaGetLastError();
}
} // namespace hbm5::tiles::five
