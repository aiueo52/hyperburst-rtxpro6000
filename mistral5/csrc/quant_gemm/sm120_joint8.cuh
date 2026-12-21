#pragma once
// Keep both tiny index projections alongside Q, K and V. Each half CTA
// has the original four-warp reduction and handles up to four token rows.
namespace hbm5::centeroct {
using tiles::five::Args;
__device__ __forceinline__ void index8(Args v,int j) {
    const int tid=threadIdx.x&127,beg=(threadIdx.x>>7)*4;
    const bf* w=j<128?v.ik+j*3072:v.iw+(j-128)*3072;
    const bool live=beg<v.a.rows;
    float acc[4]={};
    if(live) {
        #pragma unroll 1
        for(int h=0;h<3;++h) {
            const int k=h*128+tid;
            const auto weight=reinterpret_cast<const B8*>(w)[k];
            #pragma unroll
            for(int r=0;r<4;++r) {
                const auto data=reinterpret_cast<const B8*>(v.x+(beg+r)*3072)[k];
                #pragma unroll
                for(int l=0;l<8;++l)acc[r]=fmaf(float(weight.x[l]),float(data.x[l]),acc[r]);
            }
        }
    }
    __shared__ float sums[8][4];
    #pragma unroll
    for(int r=0;r<4;++r) {
        float x=warp_sum(acc[r]);
        if(!(tid&31))sums[beg+r][tid>>5]=x;
    }
    __syncthreads();
    if(live && tid<4) {
        const int t=beg+tid;
        float x=(sums[t][0]+sums[t][2])+(sums[t][1]+sums[t][3]);
        if(j<128)v.ko[t*128+j]=bf16(x);
        else v.wo[t*4+j-128]=bf16(x);
    }
}
__global__ void __launch_bounds__(256,2) joint8(Args v) {
    const int t=blockIdx.x;
    if(t>=288)return index8(v,t-288);
    auto a=v.a;
    constexpr float radius=24.f*0x1p-24f;
    if(t<256)panel<3072,false,16>({a.input,a.q,a.qo,nullptr,a.rows,4096,radius},t);
    else panel<3072,false,32>({a.input,t<272?a.k:a.v,t<272?a.ko:a.vo,nullptr,a.rows,256,radius},t&15);
}

// Q, K, V each have one N=8 central panel per output tile. A flagged
// 16-channel row is re-evaluated by just its own warp. The launch on
// the same stream orders all flag writes before any flag is inspected.
__global__ void __launch_bounds__(128,2) resolve_qkv(Args v) {
    const int tile=blockIdx.x>>1;
    const int row=(blockIdx.x&1)*4+(threadIdx.x>>5);
    auto a=v.a;
    const int col=tile<256?tile:tile&15;
    const int dim=tile<256?4096:256;
    auto* dst=tile<256?a.qo:(tile<272?a.ko:a.vo);
    int marked=0;
    if(!(threadIdx.x&31))
        marked=__bfloat16_as_ushort(dst[row*dim+col*16])==0x7fc1;
    if(!__shfl_sync(full,marked,0))return;
    if(tile<256)
        tiles::write_qkv<1,2,16>(a.input,a.q,dst,4096,row,8,col);
    else
        tiles::write_qkv<1,2,32>(a.input,tile<272?a.k:a.v,dst,256,row,8,col);
}
inline cudaError_t run_joint(Args v,cudaStream_t s) {
    if(v.a.rows!=8 || ((uintptr_t(v.x)|uintptr_t(v.ik)|uintptr_t(v.iw))&15))
        return cudaErrorInvalidValue;
    joint8<<<420,256,0,s>>>(v);
    if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    resolve_qkv<<<576,128,0,s>>>(v);
    return cudaGetLastError();
}
} // namespace hbm5::centeroct
