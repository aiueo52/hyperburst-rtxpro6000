#pragma once
namespace strip_wo {
using namespace q4dual;
// A2 uses three independent 512-column segments. The remaining alignments
// use four K8 stripes. Each projection retains its native order, ticket,
// and the original single-token normalization tree for every active row.
struct Single {
    AFrag a;
    float4 scale;
};
__device__ __forceinline__ Single one(Encoded pack,int slot,const uint8_t* tail) {
    const auto h=pack.h;const auto n=pack.n;
    unsigned selector=0x40u+0x11u*slot;
    unsigned ac=__byte_perm(h.x,h.z,selector),bd=__byte_perm(h.y,h.w,selector);
    unsigned raw=__byte_perm(ac,bd,0x5140u);
    unsigned lo=__byte_perm(n.x,n.y,0x6420u+0x1111u*(slot/2));
    unsigned mant=(lo>>(4*(slot&1)))&0x0f0f0f0fu;
    unsigned tiny=l4_tiny(raw);
    auto digits=l4_digits<true>(raw,mant,tiny);
    AFrag a{__byte_perm(digits.x,digits.y,0x4400u),__byte_perm(digits.x,digits.y,0x5511u),
            __byte_perm(digits.x,digits.y,0x6622u),__byte_perm(digits.x,digits.y,0x7733u),
            101+(pack.e&15)};
    float4 f=make_float4(1,1,1,1);
    if(__any_sync(full,tiny!=0)) {
        unsigned mask=(l4_tiny(h.x)>>7)|(l4_tiny(h.y)>>6)|(l4_tiny(h.z)>>5)|(l4_tiny(h.w)>>4);
        unsigned rank=0,active=__ballot_sync(full,mask!=0);
        if(active&(active-1)) {
            unsigned count=__popc(mask),sum=count;
            #pragma unroll
            for(int k=1;k<32;k*=2) {
                unsigned add=__shfl_up_sync(full,sum,k);
                if((threadIdx.x&31)>=k)sum+=add;
            }
            rank=sum-count;
        }
        unsigned bit=1u<<(slot*8);
        f={coefficient(mask,bit,rank,tail),coefficient(mask,bit<<2,rank,tail),
           coefficient(mask,bit<<1,rank,tail),coefficient(mask,bit<<3,rank,tail)};
    }
    return {a,f};
}
// A2 keeps the three 512-column segments independent. Other alignments
// use four independent K8 stripes, joined in the original K32 order.
template<int Rows,bool Half,bool Fused,bool Small>
__global__ void __launch_bounds__(Half?(Small?192:256):128,2)
gdp_wo_wide_write_d4_stripes(Output a,int align) {
    constexpr int Warps=Half?6:4,Team=Half?(Small?192:256):128;
    static_assert(O==1536 && (Rows==2||Rows==4));
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int c=(blockIdx.x%OutTiles)*16,t=blockIdx.x/OutTiles*Rows;
    __shared__ WideFactors f;
    __shared__ float4 partial[Warps][Rows][32];
    writers::load_factors(a,f);
    if(warp<Warps) {
        Operands p{q4::setup(a.wo.fp8,a.x,D*O,align),nullptr,nullptr};
        float4 sum[Rows]={};
        const int first=Half?(warp/2)*16:0,last=first+(Half?16:O/32),start=(c/16)*(O/32);
        auto value=fields(p.l4,start+first);
        #pragma unroll 1
        for(int k=first;k<last;++k) {
            auto encoded=value;
            if(k+1<last)value=fields(p.l4,start+k+1);
            const uint8_t* tail=p.l4.meta+(start+k)*16;
            if constexpr(Half) {
                int u=warp&1;
                auto w=unpack(encoded,u);
                ScalePair s{};
                if constexpr(Fused)s=scales(w,tail,u);
                #pragma unroll
                for(int row=0;row<Rows;++row) {
                    float4 x{},y{};
                    contract<O,ActivationLayout::Ordinary,Fused>(p,w,tail,t+row,k,u,x,y);
                    append<Fused>(sum[row],x,s.a);
                    append<Fused>(sum[row],y,s.b);
                }
            } else {
                auto w=one(encoded,warp,tail);
                #pragma unroll
                for(int row=0;row<Rows;++row) {
                    unsigned raw=__bfloat16_as_ushort(a.x[(t+row)*O+k*32+warp*8+lane/4]);
                    auto b=column(activation(raw)*0x00010001u+0xe0000020u,(raw>>7)&255);
                    float4 v{};
                    mx_mma<false>(v,w.a,b);
                    if constexpr(Fused)append<true>(sum[row],v,w.scale);
                    else {
                        q4dual::multiply(v,w.scale);
                        mx_append(sum[row],v);
                    }
                }
            }
        }
        #pragma unroll
        for(int row=0;row<Rows;++row)partial[warp][row][lane]=sum[row];
    }
    __syncthreads();
    if(warp<Rows) {
        float4 lo=partial[0][warp][lane],hi=partial[1][warp][lane];
        mx_append(lo,partial[2][warp][lane]);mx_append(hi,partial[3][warp][lane]);
        if constexpr(Half) {
            mx_append(lo,partial[4][warp][lane]);mx_append(hi,partial[5][warp][lane]);
        }
        float2 v=q4::two_finish(lo,hi,Half);
        float low=__shfl_sync(full,v.x,(lane&7)*4),high=__shfl_sync(full,v.y,(lane&7)*4);
        if(lane<16)write_streams(a,f,t+warp,c+lane,(lane&8)?high:low);
    }
    if constexpr(Half&&Small) {
        // Only the first Rows warps own final row reductions. All six
        // participate in both CTA handoff barriers and the single ticket.
        writers::finish<Rows*32,Rows,OutTiles>(a,t);
    } else writers::finish<Team,Rows,OutTiles>(a,t);
}
template<int Rows,bool Fused,bool Small>
inline void run_split(Output a,int align,cudaStream_t stream) {
    if(align==2)gdp_wo_wide_write_d4_stripes<Rows,true,Fused,Small><<<a.n*OutTiles/Rows,Small?192:256,0,stream>>>(a,align);
    else gdp_wo_wide_write_d4_stripes<Rows,false,Fused,false><<<a.n*OutTiles/Rows,128,0,stream>>>(a,align);
}
} // namespace strip_wo
