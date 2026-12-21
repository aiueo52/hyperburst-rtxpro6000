#pragma once
// Small decode batches. One CTA owns an entire N=8 panel for a unit of
// 32 activated or 16 plain channels. The eight warps partition K. The last
// phase revisits only the rows whose final quantized output is ambiguous.
namespace hbm5::centeroct {
using mxwide::Call;
template<int K,bool Act,int Width,bool Inline=false>
__device__ __forceinline__ void panel(Call a,int unit,int first=0,unsigned* votes=nullptr) {
    constexpr int F=Act?2:1;
    static_assert(K%256==0 && (Width==16||Width==32));
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3,warp=threadIdx.x>>5;
    const int tile=unit*F;
    const auto* __restrict__ w=reinterpret_cast<const uint4*>(a.w.data)+tile*K+lane;
    const auto* __restrict__ scale=reinterpret_cast<const unsigned*>(a.w.scale)+tile*(K/8)+2*g+(p&1);
    float4 sums[2][F]={};
    #pragma unroll 4
    for(int j=warp;j<K/32;j+=8) {
        const BFrag b=load_mx_b(a.x,K,min(first+g,a.rows-1),j);
        #pragma unroll
        for(int i=0;i<F;++i) {
            const uint4 v=w[i*K+j*32];
            const unsigned e=scale[i*(K/8)+(j/4)*16]>>(8*(warp&3));
            const AFrag af{v.x,v.y,v.z,v.w,e};
            float4 z{};
            mx_mma<false>(z,af,b);
            mxwide::merge(sums[0][i],sums[1][i],z);
        }
    }
    if(tiles::finish_tiles(sums)){
        auto lo=sums[0][0],hi=sums[0][F-1],el=sums[1][0],eh=sums[1][F-1];
        int r=first+2*p,c=tile*16;
        if constexpr(Act) {
            mxwide::check_block(a,r,c,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
            mxwide::check_block(a,r+1,c,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        } else if constexpr(Inline) {
            // Hand repair decisions to one warp per row through shared memory.
            // The main and repair passes use the same ordered BF16 boundary
            // test as the sentinel path, without a device read of its output.
            #pragma unroll
            for(int k=0;k<2;++k) {
                const float x=k?lo.y:lo.x,y=k?lo.w:lo.z;
                const float u=k?el.y:el.x,v=k?el.w:el.z;
                const bool fix=mxwide::edge<false>(x,u,a.radius)||mxwide::edge<false>(y,v,a.radius);
                const unsigned flags=__ballot_sync(full,fix);
                if(!lane)votes[k]=flags;
                if(!(flags&(0x11111111u<<p))) {
                    auto* dst=static_cast<bf*>(a.y)+(r+k)*a.cols+c;
                    dst[g]=bf16(x);dst[g+8]=bf16(y);
                }
            }
        } else {
            mxwide::send<false,false>(a,r,c,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
            mxwide::send<false,false>(a,r+1,c,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        }
    }
    // A subsequent grid resolves only marked blocks. All writes at
    // the end of the center grid are visible to its consumer stream.

}
// Adjacent panels read the same weight fragments. Keep one error bound
// per output, with the original ordered fallback at ambiguous boundaries.
template<int K,bool Act,int Width,int Panels=1>
__global__ void __launch_bounds__(256,2) guarded_panel(Call a) {
    panel<K,Act,Width>(a,blockIdx.x/Panels,8*(blockIdx.x%Panels));
}
template<int K,bool Act,int Width>
inline cudaError_t run(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,int rows,int cols,cudaStream_t stream) {
    constexpr int span=Act?32:16;
    if((rows!=4 && rows!=8 && rows!=16) || cols%span || cols<1)return cudaErrorInvalidValue;
    Call a{x,w,y,sy,rows,cols,24.f*0x1p-24f};
    if (rows==16) guarded_panel<K,Act,Width,2><<<2*cols/span,256,0,stream>>>(a);
    else guarded_panel<K,Act,Width><<<cols/span,256,0,stream>>>(a);
    return cudaGetLastError();
}
} // namespace hbm5::centeroct
