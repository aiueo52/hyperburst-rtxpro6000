#pragma once
namespace hpanel {
// Preserve each 16-wide HMMA reduction exactly while reusing the
// coalesced packed weight fragment across consecutive token panels.
template<int Rows,int Team,bool Pack>
__device__ __forceinline__ void prepare(const Input& a,int row) {
    wide_prep<false,false,Team>(a,row);
    auto* dst=reinterpret_cast<float4*>(a.converted)+(row/Rows)*D*(Rows/4);
    auto* b=reinterpret_cast<unsigned*>(a.converted+4*a.n*D);
    const auto* src=as_bf(a.reader.normed)+row*D;
    #pragma unroll 4
    for (int i=threadIdx.x;i<D/2;i+=Team) {
        const unsigned raw=pair_bf(src+2*i);
        const int j=(i/8)*(4*Rows)+((row%Rows)/2)*8+(i&7);
        reinterpret_cast<float2*>(dst+j)[row&1]=bf_pair(raw);
        if constexpr (Pack && Rows==8) {
            int f=((row/8)*(D/16)+i/8)*64+(row&7)*8+(i&3)*2+((i&7)>>2);
            b[f]=raw;
        }
    }
}
__device__ __forceinline__ void mul(float4& a,uint4 w,uint2 b) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
      : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(b.x), "r"(b.y));
}
template<int Rows,int M,bool Pack>
__device__ __forceinline__ void apply(const Input& a,int t,int col) {
    const int lane=threadIdx.x&31;
    const auto* w=reinterpret_cast<const uint4*>(a.qkv.w)+(col/16)*(D/16)*32+lane;
    const auto* b=reinterpret_cast<const uint2*>(a.converted+4*a.n*D)+(t/8)*(D/16)*32+lane;
    const auto* x=as_bf(a.reader.normed)+min(t+lane/4,a.n-1)*D+2*(lane&3);
    float4 sum[M]={};
    #pragma unroll 4
    for (int k=0;k<D/16;++k) {
        const uint4 f=w[k*32];
        #pragma unroll
        for (int i=0;i<M;++i) {
            if constexpr (Pack && Rows==8) mul(sum[i],f,b[(i*(D/16)+k)*32]);
            else mul_bf(sum[i],f,x+i*8*D+k*16);
        }
    }
    const int r=2*(lane&3);
    if (r<Rows) {
        #pragma unroll
        for (int i=0;i<M;++i) {
            auto* dst=a.out+(t+r+i*Rows)*P+col+lane/4;
            dst[0]=bf16(sum[i].x);
            dst[P]=bf16(sum[i].y);
            dst[8]=bf16(sum[i].z);
            dst[P+8]=bf16(sum[i].w);
        }
    }
}
template<int Rows,int M,bool Pack>
__global__ void __launch_bounds__(256,1) gdp_fused_in_proj_pack_hpanel(DecodeInput d) {
    const auto& a=d.a;
    constexpr int Team=256;
    for (int row=blockIdx.x;row<a.n;row+=gridDim.x) prepare<Rows,Team,Pack>(a,row);
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int groups=a.n/Rows;
    constexpr int Warps=Team/32;
    constexpr int channels=(P-V0+K0)/8;
    constexpr int jobs=(channels+Gates)/Warps;
    constexpr int keys=(V0-K0)/(16*Warps);
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    __shared__ float4 buffer[2*panels::Slice*(Rows/4)];
    for (int item=blockIdx.x;item<jobs*groups+keys*(groups/M);item+=gridDim.x) {
        if (item>=jobs*groups) {
            const int sequence=item-jobs*groups;
            const int t=(sequence/keys)*Rows*M;
            const int col=K0+(sequence%keys*Warps+warp)*16;
            apply<Rows,M,Pack>(a,t,col);
            continue;
        }
        const bool group=a.n>=256;
        const int t=(group?item/jobs:item%groups)*Rows;
        int id=(group?item%jobs:item/groups)*Warps+warp;
        if (id>=channels) {
            ordered_gate<Rows>(a,t,id-channels);
            continue;
        }
        if (id>=K0/8) id+=(V0-K0)/8;
        const int col=(id/2)*16+(id&1)*4+lane/8;
        const auto* x=reinterpret_cast<const float4*>(a.converted)+size_t(t)*D/4;
        const float2 v=col>=G0?panels::project<Rows,Team,true,false,true>(a.qkv.w,x,buffer,col)
                             :panels::project<Rows,Team,true,false,false>(a.qkv.w,x,buffer,col);
        if ((lane&7)<Rows) {
            auto* out=a.out+(t+(lane&7))*P+col;
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}
template<int Rows,int M,bool Pack>
cudaError_t launch(DecodeInput d,cudaStream_t s) {
    constexpr int jobs=((P-V0+K0)/8+Gates)/8;
    constexpr int keys=(V0-K0)/(16*8);
    const int panels=d.a.n/Rows;
    return batch_launch<gdp_fused_in_proj_pack_hpanel<Rows,M,Pack>,256,independent_decode<4>>(
          d,jobs*panels+keys*(panels/M),s);
}
} // namespace hpanel
