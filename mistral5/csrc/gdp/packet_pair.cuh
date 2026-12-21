#pragma once
namespace pair12 {
using namespace panels;
using packet12::Call;
using packet12::Plan;
using slab12::Data;
using slab12::Copies;
using slab12::fetch;
using slab12::word;
using slab12::quartet;
using slab12::append;
// Each logical half reads a separate T4 activation packet. Warps share
// the exact same weight address in adjacent or half-group placement.
template<int Team,int Count,bool Interleave>
__device__ __forceinline__ void load_dual(float4* sm,const float4* x,int block) {
    constexpr int Items=Count*Slice;
    int tid=Interleave?(threadIdx.x/64)*32+(threadIdx.x&31):threadIdx.x%(Team/2);
    #pragma unroll
    for(int i=tid;i<Items;i+=Team/2)
        __pipeline_memcpy_async(sm+(block&1)*Items+i,x+block*Items+i,sizeof(float4));
    __pipeline_commit();
}
template<int Rows,int Team,bool Stage,bool Serial,bool Single,int Policy,int Unroll,bool Interleave>
__device__ __forceinline__ float2 project(const BF* src,const float4* x,float4* buffer,int col,const Plan& plan) {
    static_assert(Rows==4 && Slice==256);
    constexpr int Step=Copies<Policy>;
    constexpr bool Duplicate=Policy&2,Unconditional=Policy&4;
    static_assert(Stage && (Policy&1) && D%(Step*Slice)==0);
    const int p=threadIdx.x&7;
    const int lane=(col&7)*8+(p&3)*2+(p>>2);
    const int base=col/16*(D/16);
    const uint2* w=reinterpret_cast<const uint2*>(src);
    Tile<4> total{},extra{};
    load_dual<Team,Step,Interleave>(buffer,x,0);
    uint2 bits=reinterpret_cast<const uint2*>(plan.slab)[(col/16)*2+lane/32];
    #pragma unroll 1
    for(int tile=0;tile<D/Slice;++tile) {
        if(!(tile%Step)) {
            __pipeline_wait_prior(0);
            __syncthreads();
            if(tile+Step<D/Slice)load_dual<Team,Step,Interleave>(buffer,x,(tile/Step)+1);
        }
        const float4* b=buffer+(tile%(2*Step))*Slice+p;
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
            const float4* act=b+64*k;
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
template<int Team,int Policy,int Unroll,bool Interleave>
__global__ void __launch_bounds__(Team,1)
gdp_fused_in_proj_pack_pair(Call c) {
    const auto& d=c.d;
    const auto& a=d.a;
    for(int row=blockIdx.x;row<8;row+=gridDim.x)prepare<4,Team>(a,row);
    cooperative_groups::this_grid().sync();
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    constexpr int Warps=Team/32;
    static_assert(Team==128 || Team==256);
    const int align=d.alignment;
    const int channels=(align==16?(P+K0-V0):P)/8;
    const int first=channels*2/Warps, second=first+(align==16?(V0-K0)/(16*Warps):0);
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    constexpr int Size=2*Copies<Policy>*Slice;
    __shared__ float4 buffer[2*Size];
    for(int item=blockIdx.x;item<second+Gates/Warps;item+=gridDim.x) {
        if(item>=second) {
            ordered_gate<8>(a,0,(item-second)*Warps+warp);
            continue;
        }
        if(item>=first) {
            int col=K0+((item-first)*Warps+warp)*16;
            auto v=partition_bf<D,true>(as_bf(a.reader.normed),a.qkv.w,a.n,0,col,a.plan.k);
            int row=2*(lane&3);
            auto* out=a.out+size_t(row)*P+col+lane/4;
            out[0]=bf16(v.x);out[P]=bf16(v.y);
            out[8]=bf16(v.z);out[P+8]=bf16(v.w);
            continue;
        }
        const int part=Interleave?(warp&1):warp/(Warps/2);
        int id=item*(Warps/2)+(Interleave?warp/2:warp%(Warps/2));
        if(align==16 && id>=K0/8)id+=(V0-K0)/8;
        int col=(id/2)*16+(id&1)*4+lane/8;
        auto* x=reinterpret_cast<const float4*>(a.converted)+part*D;
        auto* local=buffer+part*Size;
        const float2 v=align==2?pair12::project<4,Team,true,true,true,Policy,Unroll,Interleave>(a.qkv.w,x,local,col,c.pack):
            align==16 && col>=G0?pair12::project<4,Team,true,false,true,Policy,Unroll,Interleave>(a.qkv.w,x,local,col,c.pack)
                               :pair12::project<4,Team,true,false,false,Policy,Unroll,Interleave>(a.qkv.w,x,local,col,c.pack);
        if((lane&7)<4) {
            auto* out=a.out+(part*4+(lane&7))*P+col;
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}
inline cudaError_t fallback(Call c,cudaStream_t s) {return ordered_input<4>(c.d,s);}
template<int Team,int Policy,int Unroll,bool Interleave>
cudaError_t run(Call c,cudaStream_t s) {
    constexpr auto kernel=gdp_fused_in_proj_pack_pair<Team,Policy,Unroll,Interleave>;
    int jobs=c.d.alignment==16 ? (P+K0-V0)/4+(V0-K0)/16:P/4;
    return batch_launch<kernel,Team,fallback>(c,(jobs+Gates)/(Team/32),s);
}
} // namespace pair12
