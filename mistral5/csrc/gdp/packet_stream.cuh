#pragma once
// Eight rows in one panel, existing K64 packets and mask headers. The
// eight-row Tile performs the same ordered reduction as panels::project.
namespace stream12 {
using namespace panels;
using packet12::Call;
using packet12::Plan;
using slab12::Data;
using slab12::Copies;
using slab12::fetch;
using slab12::load_masked;
using slab12::word;
template<bool Serial,bool Single,int J>
__device__ __forceinline__ void append(Tile<8>& total,Tile<8>& extra,uint2 v,const float4* b) {
    if constexpr(Serial||(!Single&&(J&1)))extra.dot(v,b+32*J);
    else total.dot(v,b+32*J);
}
template<bool Serial,bool Single,bool IsRaw>
__device__ __forceinline__ void quartet(Tile<8>& total,Tile<8>& extra,const uint2* w,const Data& d,const float4* b) {
    append<Serial,Single,0>(total,extra,IsRaw?w[0]:word<0>(d),b);
    append<Serial,Single,1>(total,extra,IsRaw?w[64]:word<1>(d),b);
    append<Serial,Single,2>(total,extra,IsRaw?w[128]:word<2>(d),b);
    append<Serial,Single,3>(total,extra,IsRaw?w[192]:word<3>(d),b);
}
template<int Rows,int Team,bool Stage,bool Serial,bool Single,int Policy,int Unroll>
__device__ __forceinline__ float2 project(const BF* src,const float4* x,float4* buffer,int col,const Plan& plan) {
    static_assert(Rows==8 && Slice==256);
    constexpr int Step=Copies<Policy>;
    constexpr bool Duplicate=Policy&2,Unconditional=Policy&4;
    static_assert(Stage && (Policy&1) && D%(Step*Slice)==0);
    const int p=threadIdx.x&7;
    const int lane=(col&7)*8+(p&3)*2+(p>>2);
    const int base=col/16*(D/16);
    const uint2* w=reinterpret_cast<const uint2*>(src);
    Tile<8> total{},extra{};
    load_masked<Team,2*Step>(buffer,x,0);
    uint2 bits=reinterpret_cast<const uint2*>(plan.slab)[(col/16)*2+lane/32];
    #pragma unroll 1
    for(int tile=0;tile<D/Slice;++tile) {
        if(!(tile%Step)) {
            __pipeline_wait_prior(0);
            __syncthreads();
            if(tile+Step<D/Slice)load_masked<Team,2*Step>(buffer,x,(tile/Step)+1);
        }
        const float4* b=buffer+(tile%(2*Step))*Slice*2+p;
        int first=base+tile*16;
        const unsigned mask=bits.x;
        bits.x=(bits.x>>4)|(bits.y<<28);
        bits.y>>=4;
        #pragma unroll Unroll
        for(int k=0;k<4;++k) {
            const int id=slab12::packet_index(col/16,tile*4+k,lane);
            const uint2* raw=w+(first+4*k)*64+lane;
            bool escaped=mask&(1u<<k);
            Data d{};
            if(Unconditional||!escaped)d=fetch<Policy>(plan,id);
            const float4* act=b+128*k;
            if constexpr(Duplicate) {
                if(escaped)quartet<Serial,Single,true>(total,extra,raw,d,act);
                else quartet<Serial,Single,false>(total,extra,raw,d,act);
            } else {
                uint2 q0,q1,q2,q3;
                if(escaped){q0=raw[0];q1=raw[64];q2=raw[128];q3=raw[192];}
                else {q0=word<0>(d);q1=word<1>(d);q2=word<2>(d);q3=word<3>(d);}
                append<Serial,Single,0>(total,extra,q0,act);
                append<Serial,Single,1>(total,extra,q1,act);
                append<Serial,Single,2>(total,extra,q2,act);
                append<Serial,Single,3>(total,extra,q3,act);
            }
        }
        if constexpr(Serial) {
            if((tile&1)||(col>=K0&&col<V0)){total.join(extra);extra={};}
        }
    }
    if constexpr(Stage)__syncthreads();
    if constexpr(!Single)total.join(extra);
    return total.template reduce<Serial>();
}
template<int Rows,int Team,bool Stage,int Policy,int Unroll,int Fixed=0>
__global__ void __launch_bounds__(Team,2) gdp_fused_in_proj_pack_stream(Call c) {
    const auto& d=c.d;
    const auto& a=d.a;
    for (int row=blockIdx.x;row<a.n;row+=gridDim.x) prepare<Rows,Team>(a,row);
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int align=Fixed?Fixed:d.alignment,panels=a.n/Rows;
    constexpr int Warps=Team/32;
    static_assert((K0/8)%Warps==0 && ((V0-K0)/16)%Warps==0 && ((G0-V0)/8)%Warps==0 &&
                  ((P-G0)/8)%Warps==0 && Gates%Warps==0);
    const int channels=align==16?WideA16:P/8;
    const int jobs=(channels+Gates)/Warps;
    const int lane=threadIdx.x&31;
    __shared__ float4 buffer[Stage?2*Copies<Policy>*Slice*(Rows/4):1];
    for (int item=blockIdx.x;item<jobs*panels;item+=gridDim.x) {
        const bool group=a.n>=256;
        const int t=(group?item/jobs:item%panels)*Rows;
        int id=(group?item%jobs:item/panels)*Warps+threadIdx.x/32;
        if (id>=channels) {
            ordered_gate<Rows>(a,t,id-channels);
            continue;
        }
        if (align==16 && id>=K0/8) {
            if (id<K0/8+(V0-K0)/16) {
                const int col=K0+(id-K0/8)*16;
                const auto v=partition_bf<D,true>(as_bf(a.reader.normed),a.qkv.w,a.n,t,col,a.plan.k);
                const int row=2*(lane&3);
                if (row<Rows) {
                    auto* out=a.out+size_t(t+row)*P+col+lane/4;
                    out[0]=bf16(v.x);out[P]=bf16(v.y);
                    out[8]=bf16(v.z);out[P+8]=bf16(v.w);
                }
                continue;
            }
            id+=(V0-K0)/16;
        }
        const int col=(id/2)*16+(id&1)*4+lane/8;
        const auto* x=reinterpret_cast<const float4*>(a.converted)+size_t(t)*D/4;
        const float2 v=align==2?stream12::project<Rows,Team,Stage,true,true,Policy,Unroll>(a.qkv.w,x,buffer,col,c.pack):
            align==16 && col>=G0?stream12::project<Rows,Team,Stage,false,true,Policy,Unroll>(a.qkv.w,x,buffer,col,c.pack)
                               :stream12::project<Rows,Team,Stage,false,false,Policy,Unroll>(a.qkv.w,x,buffer,col,c.pack);
        if ((lane&7)<Rows) {
            auto* out=a.out+size_t(t+(lane&7))*P+col;
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}

inline cudaError_t fallback(Call c,cudaStream_t s) {return ordered_input<4>(c.d,s);}
template<int Rows,int Team,bool Stage,int Policy,int Unroll,int Fixed=0>
cudaError_t run(Call c,cudaStream_t s) {
    constexpr auto kernel=gdp_fused_in_proj_pack_stream<Rows,Team,Stage,Policy,Unroll,Fixed>;
    int jobs=(c.d.alignment==16?WideA16:P/8)+Gates;
    return batch_launch<kernel,Team,fallback>(c,jobs/(Team/32)*(c.d.a.n/Rows),s);
}
} // namespace stream12
