#pragma once
// Guarded tensor-core projection for singleton turbo tree16. The packet
// itself is lossless. The rounding test is empirical. Other row widths,
// normal precision and A16 stay on their established reduction paths.
// Recover the existing 12-bit K64 packet as native HMMA register pairs.
// Replay ambiguous BF16 results through the ordered FP32 contraction.
namespace packed_guard {
using packet12::Plan;
struct Params {
    DecodeInput d;
    Plan pack;
    float scale;
};
template<int Part,int M>
__device__ __forceinline__ void add_words(float4 (&v)[M],const uint2* x,
                  const slab12::Data& u,const slab12::Data& w,const uint4* raw,bool escape) {
    uint4 f;
    if(escape) f=raw[Part*32];
    else {
        auto a=slab12::word<Part>(u);
        auto b=slab12::word<Part>(w);
        f={a.x,a.y,b.x,b.y};
    }
    #pragma unroll
    for(int i=0;i<M;++i) hpanel::mul(v[i],f,x[i*(D/16)*32+Part*32]);
}
template<int Split,int M,int Hints,int Unroll>
__device__ __forceinline__ void fragment(Params p,int tile,int part,float4 (&acc)[M],float4 (&energy)[M]) {
    constexpr int Count=D/(64*Split);
    int lane=threadIdx.x&31;
    const auto& a=p.d.a;
    const auto& plan=p.pack;
    auto bits=reinterpret_cast<const uint2*>(plan.slab)[tile*2+lane/16];
    if constexpr(Hints&1) {
        auto h=reinterpret_cast<const uint4*>(plan.slab)[tile];
        bits={h.x|h.z,h.y|h.w};
    }
    auto* raw=reinterpret_cast<const uint4*>(a.qkv.w)+tile*(D/16)*32+lane;
    auto* x=reinterpret_cast<const uint2*>(a.converted)+lane;
    #pragma unroll Unroll
    for(int i=0;i<Count;++i) {
        const int k=i*Split+part;
        const int pos=slab12::packet_index(tile,k,2*lane);
        const bool escape=1u&((k<32?bits.x:bits.y)>>(k&31));
        slab12::Data lo{},hi{};
        if((Hints&2)||!escape) {
            auto pair=key17::load<true>(plan,pos);
            lo=pair.a;
            hi=pair.b;
        }
        float4 v[M]={};
        const auto* b=x+k*128;
        const auto* w=raw+k*128;
        add_words<0>(v,b,lo,hi,w,escape);
        add_words<1>(v,b,lo,hi,w,escape);
        add_words<2>(v,b,lo,hi,w,escape);
        add_words<3>(v,b,lo,hi,w,escape);
        #pragma unroll
        for(int j=0;j<M;++j) bcompact::append(acc[j],energy[j],v[j]);
    }
}
__device__ __forceinline__ void accumulate(float4& x,float4 y) {
    x.x+=y.x;x.y+=y.y;x.z+=y.z;x.w+=y.w;
}
template<int Split,int M,int Hints,int Unroll,int Team>
__global__ void __launch_bounds__(Team,2) gdp_fused_in_proj_pack_guard(Params p) {
    const auto& d=p.d;
    const auto& a=d.a;
    constexpr int Rows=M*8,Warps=Team/32,Groups=Warps/Split;
    static_assert(Warps%Split==0 && (D/64)%Split==0 && (P/16)%Groups==0);
    auto grid=cooperative_groups::this_grid();
    if (!(blockIdx.x|threadIdx.x)) *bcompact::list(a,Rows)=0;
    for(int row=blockIdx.x;row<a.n;row+=gridDim.x)bcompact::pack<Team>(a,row,Rows);
    grid.sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int tid=threadIdx.x,lane=tid&31,group=tid/(32*Split),part=tid/32%Split;
    const int warp=blockIdx.x*Warps+tid/32,step=gridDim.x*Warps;
    __shared__ float4 tmp[2*M][Team];
    for(int task=blockIdx.x;task<P/(16*Groups);task+=gridDim.x) {
        const int tile=task*Groups+group;
        float4 acc[M]={},energy[M]={};
        fragment<Split,M,Hints,Unroll>(p,tile,part,acc,energy);
        if constexpr(Split>1) {
            #pragma unroll
            for(int j=0;j<M;++j) {
                tmp[2*j][tid]=acc[j];
                tmp[2*j+1][tid]=energy[j];
            }
            __syncthreads();
        }
        if(!part) {
            #pragma unroll
            for(int j=0;j<M;++j) {
                #pragma unroll
                for(int z=1;z<Split;++z) {
                    accumulate(acc[j],tmp[2*j][tid+z*32]);
                    accumulate(energy[j],tmp[2*j+1][tid+z*32]);
                }
                const int row=8*j+2*(lane&3);
                const bool live=row<a.n;
                auto* dst=a.out+(live?row:0)*P+tile*16+lane/4;
                uint4 vote;
                vote.x=bcompact::emit(dst,live,acc[j].x,energy[j].x,p.scale);
                vote.y=bcompact::emit(dst+P,live,acc[j].y,energy[j].y,p.scale);
                vote.z=bcompact::emit(dst+8,live,acc[j].z,energy[j].z,p.scale);
                vote.w=bcompact::emit(dst+P+8,live,acc[j].w,energy[j].w,p.scale);
                if(!lane) bcompact::masks(a,Rows)[tile*M+j]=vote;
                bcompact::enqueue(a,tile,j,vote,Rows);
            }
        }
        if constexpr(Split>1)__syncthreads();
    }
    for(int j=warp;j<(a.n/4)*Gates;j+=step)ordered_gate<4>(a,(j/Gates)*4,j%Gates);
    grid.sync();
    int count=int(*bcompact::list(a,Rows));
    if(count<=bcompact::capacity(a,Rows)) {
        for(int j=warp;j<count;j+=step) {
            const int idx=bcompact::list(a,Rows)[1+j];
            float y=bcompact::coordinate(a,d.alignment,idx/P,idx%P);
            if(!lane)a.out[idx]=bf16(y);
        }
    } else {
        for(int j=warp;j<M*(P/16);j+=step)bcompact::commit(d,j,Rows);
    }
}
inline cudaError_t fallback(Params p,cudaStream_t s) {return independent_decode<4>(p.d,s);}
template<int Split,int M,int Hints,int Unroll,int Team>
cudaError_t launch(Params p,cudaStream_t s) {
    return batch_launch<gdp_fused_in_proj_pack_guard<Split,M,Hints,Unroll,Team>,Team,fallback>(
       p,(P/16*Split)/(Team/32),s);
}

inline cudaError_t run(packet12::Call c,cudaStream_t s) {
    if(c.d.alignment==16 || c.d.a.n!=16 || (uintptr_t(c.pack.packed)&31u)) return cudaErrorInvalidValue;
    // The wider margin of 64 times 2^-24 of the segment norm adds a
    // factor of two to the smallest tested margin without disagreements.
    return launch<4,2,1,1,256>({c.d,c.pack,64.f*0x1p-24f},s);
}
} // namespace packed_guard
