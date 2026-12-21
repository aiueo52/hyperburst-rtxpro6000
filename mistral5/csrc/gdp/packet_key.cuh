#pragma once
// The two K64 payloads for a 16-channel group each encode one
// complementary half of an A16 key fragment. Pair adjacent records
// and preserve ascending K16 HMMA order for every logical output.
// Unroll the K64 loop twice at T4 and once at T8. When either
// eight-channel record escapes, the HMMA uses four original raw
// fragments. Other rows use the same packet and gate arithmetic.
namespace key17 {
using packet12::Call;
using packet12::Plan;
using slab12::Data;
using namespace panels;
struct Duplex {Data a,b;};
template<bool Wide>
__device__ __forceinline__ Duplex load(Plan p,unsigned id) {
    const uint4* m=slab12::body<true>(p,id);
    const auto* t=reinterpret_cast<const uint4*>(slab12::tail<true>(p,id));
    uint4 a,b,c;
    static_assert(Wide);
    asm("ld.global.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];":
        "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w),
        "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"l"(m));
    c=*t;
    return {{a,{c.x,c.y}},{b,{c.z,c.w}}};
}
template<int Offset>
__device__ __forceinline__ uint4 fragment(const Duplex& d) {
    auto a=slab12::word<Offset>(d.a);
    auto b=slab12::word<Offset>(d.b);
    return {a.x,a.y,b.x,b.y};
}
template<int Rows,int Mode>
__device__ __forceinline__ float4 dot(Call c,int col) {
    const Input& a=c.d.a;
    const int lane=threadIdx.x&31;
    const BF* b=as_bf(a.reader.normed)+min(Rows-1,lane/4)*D+2*(lane&3);
    const auto* raw=reinterpret_cast<const uint4*>(a.qkv.w)+(col/16)*(D/16)*32+lane;
    float4 acc{};
    static_assert((Rows==4 && Mode==6) || (Rows==8 && Mode==4));
    auto h=reinterpret_cast<const uint4*>(c.pack.slab)[col/16];
    unsigned mask=h.x|h.z;
    unsigned high=h.y|h.w;
    constexpr int unroll=Mode==4 ? 1:2;
    #pragma unroll unroll
    for(int j=0;j<D/64;++j) {
        uint4 x0,x1,x2,x3;
        if(mask&1) {
            auto u=raw+j*128;
            x0=u[0];x1=u[32];x2=u[64];x3=u[96];
        } else {
            auto v=load<true>(c.pack,slab12::packet_index(col/16,j,2*lane));
            x0=fragment<0>(v);x1=fragment<1>(v);x2=fragment<2>(v);x3=fragment<3>(v);
        }
        mul_bf(acc,x0,b+64*j);
        mul_bf(acc,x1,b+64*j+16);
        mul_bf(acc,x2,b+64*j+32);
        mul_bf(acc,x3,b+64*j+48);
        mask=(mask>>1)|(high<<31);
        high>>=1;
    }
    return {__fadd_rn(0.0f,acc.x),__fadd_rn(0.0f,acc.y),__fadd_rn(0.0f,acc.z),__fadd_rn(0.0f,acc.w)};
}
template<int Rows,int Mode> __device__ __forceinline__ void key(Call c,int col) {
    auto v=dot<Rows,Mode>(c,col);
    int lane=threadIdx.x&31,row=2*(lane&3);
    if(row<Rows) {
        auto* out=c.d.a.out+size_t(row)*P+col+lane/4;
        out[0]=bf16(v.x);out[P]=bf16(v.y);
        out[8]=bf16(v.z);out[P+8]=bf16(v.w);
    }
}
template<int Rows,int Mode>
__global__ void __launch_bounds__(256,2) gdp_fused_in_proj_pack_keys(Call c) {
    static_assert(Rows==4 || Rows==8);
    constexpr int Warps=8,Size=2*Slice;
    const auto& a=c.d.a;
    for(int row=blockIdx.x;row<Rows;row+=gridDim.x)prepare<4,256>(a,row);
    cooperative_groups::this_grid().sync();
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    constexpr int First=(P+K0-V0)/8*2/Warps;
    constexpr int Begin=Rows==4?(K0/8/Warps):First;
    constexpr int End=Begin+(V0-K0)/16/Warps;
    constexpr int GatesAt=Rows==4?WideA16/Warps:End;
    constexpr int Jobs=GatesAt+Gates/Warps;
    __shared__ float4 buffer[(Rows/4)*Size];
    for(int i=blockIdx.x;i<Jobs;i+=gridDim.x) {
        if(i>=GatesAt) {
            ordered_gate<Rows>(a,0,(i-GatesAt)*Warps+warp);
            continue;
        }
        if(i>=Begin && i<End) {
            key<Rows,Mode>(c,K0+((i-Begin)*Warps+warp)*16);
            continue;
        }
        const int part=Rows==4?0:warp&1;
        int id=Rows==4?i*Warps+warp:i*(Warps/2)+warp/2;
        if constexpr(Rows==4){if(i>=End)id+=(V0-K0)/16;}
        else {if(id>=K0/8)id+=(V0-K0)/8;}
        const int col=(id/2)*16+(id&1)*4+lane/8;
        const auto* x=reinterpret_cast<const float4*>(a.converted)+part*D;
        auto* local=buffer+part*Size;
        float2 v;
        if constexpr(Rows==4) {
            if(col>=G0)v=slab12::project<4,256,true,false,true,129,2>(a.qkv.w,x,local,col,c.pack);
            else v=slab12::project<4,256,true,false,false,129,2>(a.qkv.w,x,local,col,c.pack);
        } else {
            if(col>=G0)v=pair12::project<4,256,true,false,true,129,1,true>(a.qkv.w,x,local,col,c.pack);
            else v=pair12::project<4,256,true,false,false,129,1,true>(a.qkv.w,x,local,col,c.pack);
        }
        if((lane&7)<4) {
            auto* dst=a.out+(4*part+(lane&7))*P+col;
            dst[0]=bf16(v.x);dst[8]=bf16(v.y);
        }
    }
}
inline cudaError_t fallback(Call c,cudaStream_t s) {return ordered_input<4>(c.d,s);}
template<int Rows,int Mode> cudaError_t run(Call c,cudaStream_t s) {
    const auto& a=c.d.a;
    if(c.d.alignment!=16 || a.n!=Rows || a.plan.k.step!=D/16 || a.plan.k.half)
        return cudaErrorInvalidValue;
    if(uintptr_t(c.pack.packed)&31u)return cudaErrorInvalidValue;
    constexpr auto kernel=gdp_fused_in_proj_pack_keys<Rows,Mode>;
    return batch_launch<kernel,256,fallback>(c,Rows==4?228:372,s);
}
} // namespace key17
