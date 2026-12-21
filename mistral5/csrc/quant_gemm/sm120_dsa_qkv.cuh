#pragma once
#include "sm120_panel.cuh"
namespace hbm5::tiles {
// One continuous grid over the disjoint Q,K,V output domains. No concat
// weights or extra matrix copy. Reuse across token rows leaves the
// independent per-channel K16 (Q) and K32 (KV) stripe arithmetic intact.
struct DsaQkv {
    Hbm5Mx8 input,q,k,v;
    bf *qo,*ko,*vo;
    int rows;
};
template<int Rows,int Iter,int Width>
__device__ __forceinline__ void write_qkv(Hbm5Mx8 x,Hbm5Mx8 w,bf* out,
                                          int n,int first,int rows,int tile) {
    float2 r[Rows];
    if constexpr(Rows==1) r[0]=narrow<3072,Iter,Width>(x,w,first,tile);
    else panel_rows<3072,Width,Rows,Iter>(r,x,w,first,rows,tile);
    if(!(threadIdx.x&3)) {
        int col=tile*16+((threadIdx.x&31)>>2);
        #pragma unroll
        for(int i=0;i<Rows;++i) if(first+i<rows) {
            int z=(first+i)*n+col;
            out[z]=bf16(r[i].x);
            out[z+8]=bf16(r[i].y);
        }
    }
}
template<int Rows,int Iter,bool Interleave>
__global__ void qkv_grid(DsaQkv a) {
    int panels=(a.rows+Rows-1)/Rows;
    int w=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (w>=288*panels) return;
    int tile=Interleave?w%288:w/panels;
    int first=Rows*(Interleave?w/288:w%panels);
    if (tile<256)
        write_qkv<Rows,Iter,16>(a.input,a.q,a.qo,4096,first,a.rows,tile);
    else
        write_qkv<Rows,Iter,32>(a.input,tile<272?a.k:a.v,tile<272?a.ko:a.vo,
                                256,first,a.rows,tile&15);
}
template<int Rows,int Iter,bool Interleave=false>
inline void launch_qkv(DsaQkv a,int warps,cudaStream_t s) {
    int tasks=((a.rows+Rows-1)/Rows)*288;
    qkv_grid<Rows,Iter,Interleave><<<(tasks+warps-1)/warps,32*warps,0,s>>>(a);
}
} // namespace hbm5::tiles
