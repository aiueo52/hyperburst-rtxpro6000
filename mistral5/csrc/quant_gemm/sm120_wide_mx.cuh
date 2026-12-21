#pragma once
#include "sm120_mx_bounds.cuh"
#include "sm120_mx_pairs.cuh"
namespace hbm5::mxwide {
// The center and ordered native reductions stay inside one cooperative
// grid. Only this grid may observe the temporary markers. All lanes of
// each warp participate, including the padded tail of the last panel.
// K and V retain the original width-32 stripe reduction at each size.
using tiles::DsaQkv;
template<int K,bool Act,int Width,bool Attention,int Span,int Unroll,bool Flip>
__global__ void __launch_bounds__(128,1) wide_mx(Call a,DsaQkv qkv) {
    auto grid=cooperative_groups::this_grid();
    const int first=blockIdx.x*4+threadIdx.x/32,step=gridDim.x*4;
    const int units=a.cols/(Act ? 32:16);
    for(int j=first;j<(a.rows+15)/16*units;j+=step)mx_center<K,Act,2,4,(Span>0),Act>(a,j);
    if constexpr(Attention) {
        const int pack=a.rows>64 && a.rows<192 ? 2:1;
        const int panels=(a.rows+pack-1)/pack;
        for(int j=first;j<32*panels;j+=step) {
            const int t=j/panels,r=j%panels;
            auto w=t<16?qkv.k:qkv.v;auto* dst=t<16?qkv.ko:qkv.vo;
            if(pack==2)tiles::write_qkv<2,1,32>(a.x,w,dst,256,r*2,a.rows,t&15);
            else if(a.rows<=64)tiles::write_qkv<1,4,32>(a.x,w,dst,256,r,a.rows,t&15);
            else tiles::write_qkv<1,2,32>(a.x,w,dst,256,r,a.rows,t&15);
        }
    }
    grid.sync();
    if constexpr(Span>0) {
        static_assert(!Act);
        const int jobs=a.rows*((a.cols/2+Span-1)/Span);
        for(int j=first;j<jobs;j+=step)mxgather::gather<K,Width,Span,Unroll,Flip>(a,j);
    }else{
        for(int j=first;j<a.rows*units;j+=step)mx_selected<K,Act,Width>(a,j);
    }
}
template<int K,bool Act,int Width,bool Attention=false,int Span=0,int Unroll=1,bool Flip=false>
inline cudaError_t run(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,int rows,int cols,cudaStream_t s,DsaQkv qkv={}) {
    static thread_local int capacity=0,device=-1;
    auto entry=wide_mx<K,Act,Width,Attention,Span,Unroll,Flip>;
    int dev=0;
    if(auto e=cudaGetDevice(&dev);e!=cudaSuccess)return e;
    if(!capacity || device!=dev) {
        int sm=0,b=0,allowed=0;
        if(auto e=cudaDeviceGetAttribute(&allowed,cudaDevAttrCooperativeLaunch,dev);e!=cudaSuccess)return e;
        if(!allowed)return cudaErrorNotSupported;
        if(auto e=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev);e!=cudaSuccess)return e;
        if(auto e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b,entry,128,0);e!=cudaSuccess)return e;
        if(!b)return cudaErrorNotSupported;
        capacity=b*sm;device=dev;
    }
    Call a{x,w,y,sy,rows,cols,128.f*0x1p-24f};
    int jobs=rows*(cols/(Act?32:16))/4;
    void* args[]={&a,&qkv};
    return cudaLaunchCooperativeKernel((const void*)entry,capacity<jobs?capacity:jobs,128,args,0,s);
}
} // namespace hbm5::mxwide
