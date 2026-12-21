#pragma once
namespace virtual_key {
using tier::Launch;
using d4::L4Tile;
using d4::L4Weight;
constexpr int Channels=V0-K0,Tiles=Channels/16;
constexpr int Columns=D/32;
// Use Q, V and output gate only until all WK rows are complete. Each row
// starts with a 576-byte selection mask in Q. Up to 1,024 16-byte
// coefficient rank records per row occupy columns [1024,K0) and [V0,P).
static_assert(Channels==9216 && Tiles<=2*1024 && K0==3072 && P-V0==6144);
static_assert(Tiles*Columns<=64*1024);
__device__ __forceinline__ uint8_t* records(BF* out,int tile) {
    unsigned part=tile&1023;
    int base=(tile>>10)*P;
    if(part<256)return reinterpret_cast<uint8_t*>(out+base+1024)+part*16;
    return reinterpret_cast<uint8_t*>(out+base+V0)+(part-256)*16;
}
__device__ __forceinline__ uint8_t* masks(BF* out,int t) {
    return reinterpret_cast<uint8_t*>(out+size_t(t)*P);
}
__device__ __forceinline__ void rank_prefix(unsigned bits,uint8_t* output) {
    int lane=threadIdx.x&31;
    unsigned count=__popc(bits),inc=count;
    #pragma unroll
    for(int shift=1;shift<=16;shift*=2) {
        auto prev=__shfl_up_sync(full,inc,shift);
        if(lane>=shift)inc+=prev;
    }
    unsigned before=inc-count;
    unsigned peer=__shfl_xor_sync(full,before,1);
    if(!(lane&1))output[lane>>1]=uint8_t(before|(peer<<4));
}
__device__ __forceinline__ bool ambiguous(float v,float bound,float level) {
    return !isfinite(v)||!isfinite(bound)||tier::clearance(v)<=bound*level;
}
__device__ __forceinline__ unsigned flag(Launch a,int row,int col,float lo,float hi,
                                           float low_scale,float high_scale,float level) {
    bool active=row<a.n;
    bool selected=active && (level<0 || ambiguous(lo,low_scale,level) || ambiguous(hi,high_scale,level));
    if(active&&!selected) {
        a.output[row*P+col]=bf16(lo);
        a.output[row*P+col+8]=bf16(hi);
    }
    return __ballot_sync(full,selected);
}
__global__ void __launch_bounds__(128,2) classify(Launch a,float level) {
    int groups=(a.n+7)/8,warp=blockIdx.x*4+threadIdx.x/32;
    int t=(warp%groups)*8,panel=warp/groups,col=K0+panel*16;
    int lane=threadIdx.x&31,g=lane/4,base=col/16*Columns;
    auto p=q4::setup(a.weights,a.x,D*P,0);
    float4 acc[4]={},abs{};
    #pragma unroll 1
    for(int k=0;k<Columns;++k) {
        auto w=paired::weights(p.l4,base+k);
        // All virtual rows from the same physical tile will share these ranks.
        if (!t&&w.exceptional) rank_prefix(w.mask,records(a.output,panel*Columns+k));
        Fp8Pair b[1]={paired::activation<D>(a.packed,a.n,min(a.n-1,t+g),k)};
        float4 partial[1]={};
        paired::contract<1,D>(partial,w,p.l4.meta+(base+k)*16,b,a.x,a.n,t,k);
        auto v=partial[0];
        abs.x+=fabsf(v.x);abs.y+=fabsf(v.y);abs.z+=fabsf(v.z);abs.w+=fabsf(v.w);
        float4 here=acc[0];
        mx_append(here,v);
        acc[0]=acc[1];acc[1]=acc[2];acc[2]=acc[3];acc[3]=here;
    }
    mx_append(acc[0],acc[1]);mx_append(acc[2],acc[3]);mx_append(acc[0],acc[2]);
    auto y=acc[0];
    int row=t+2*(lane&3),c=col+g;
    unsigned even=flag(a,row,c,y.x,y.z,abs.x,abs.z,level);
    unsigned odd=flag(a,row+1,c,y.y,y.w,abs.y,abs.w,level);
    if(lane<8 && t+lane<a.n) {
        unsigned b=((lane&1?odd:even)>>(lane>>1))&0x11111111u;
        b=(b|(b>>3))&0x03030303u;b=(b|(b>>6))&0x000f000fu;
        b=(b|(b>>12))&255;
        masks(a.output,t+lane)[panel]=uint8_t(b);
    }
}
// One lane quartet is the physical (c,c+8) output pair. Independently
// select its original four compressed weight fragments and scale bytes.
// Within that quartet, K indices and all aligned_k arithmetic stay fixed.
__device__ __forceinline__ L4Tile selected_tile(L4Weight w,BF* out,int tile,int group) {
    using d4::l4_tiny;using d4::l4_digits;
    unsigned part=threadIdx.x&3,src=group*4+part;
    unsigned at=tile*32+src;
    uint4 h=w.hi[at];uint2 n=w.lo[at];
    unsigned e=105+(w.meta[tile*16+2*group+(part&1)]&15);
    unsigned a=l4_tiny(h.x),b=l4_tiny(h.y),c=l4_tiny(h.z),d=l4_tiny(h.w);
    unsigned bitmap=(a>>7)|(b>>6)|(c>>5)|(d>>4),offset=0;
    if(bitmap) {
        auto meta=records(out,tile-(K0/16)*Columns);
        offset=(meta[src>>1]>>(4*(src&1)))&15u;
    }
    auto x=l4_digits<true>(h.x,__byte_perm(n.x,n.x>>4,0x5140)&0x0f0f0f0fu,a);
    auto y=l4_digits<true>(h.y,__byte_perm(n.x,n.x>>4,0x7362)&0x0f0f0f0fu,b);
    auto z=l4_digits<true>(h.z,__byte_perm(n.y,n.y>>4,0x5140)&0x0f0f0f0fu,c);
    auto q=l4_digits<true>(h.w,__byte_perm(n.y,n.y>>4,0x7362)&0x0f0f0f0fu,d);
    return {{x.x,y.x,z.x,q.x,e},{x.y,y.y,z.y,q.y,e-4},bitmap,offset,bool(bitmap)};
}
template<bool Normal>
__device__ __forceinline__ float2 project(q4dual::Operands a,BF* out,int col,int row) {
    using q4dual::aligned_product;using q4dual::shift;
    int lane=threadIdx.x&31,group=col&7;
    int initial=(col/16)*Columns;
    float2 sum{};
    #pragma unroll 1
    for(int k=0;k<Columns;++k) {
        auto w=selected_tile(a.l4,out,initial+k,group);
        auto* tail=a.l4.meta+(initial+k)*16;
        int base=row*D+k*32,g=lane/4;
        uint2 even=a.codes[base/2+g],odd=a.codes[base/2+8+g];
        uint2 m=reinterpret_cast<const uint2*>(a.mantissa)[base/8+(lane&3)];
        unsigned exp=reinterpret_cast<const unsigned*>(a.exponents)[base/4+g];
        float4 d0=aligned_product<0>(w,even.x,exp),d1=aligned_product<1>(w,odd.x,exp);
        float4 d2=aligned_product<2>(w,even.y,exp),d3=aligned_product<3>(w,odd.y,exp);
        if (w.mask) {
            shift<0>(d0,w,tail);shift<1>(d1,w,tail);
            shift<2>(d2,w,tail);shift<3>(d3,w,tail);
        }
        const unsigned a0=__byte_perm(m.x,0,0x4140), a1=__byte_perm(m.x,0,0x4342);
        const unsigned a2=__byte_perm(m.y,0,0x4140), a3=__byte_perm(m.y,0,0x4342);
        sum=q4dual::channel_pair<Normal>(sum,d0,d1,a0,a1);
        sum=q4dual::channel_pair<Normal>(sum,d2,d3,a2,a3);
    }
    return sum;
}
template<int Panel>
__global__ void __launch_bounds__(128,2) selected(Input a) {
    constexpr int Words=Panel/64,Groups=Channels/Panel;
    static_assert(Channels%Panel==0 && Panel%64==0 && Words<=32);
    int warp=blockIdx.x*4+threadIdx.x/32,t=warp%a.n,first=warp/a.n;
    if(first>=Groups)return;
    const int lane=threadIdx.x&31,g=lane/4;
    auto mask=reinterpret_cast<const unsigned*>(masks(a.out,t));
    unsigned bits=lane<Words?mask[first*Words+lane]:0;
    unsigned active=__ballot_sync(full,bits!=0);
    if(!active)return;
    const uint8_t* exponents=a.converted+4*size_t(a.n)*D;
    q4dual::Operands p{q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,16,a.converted),
                      exponents,exponents+size_t(a.n)*D};
    const bool normal=p.mantissa[t*D]&128;
    while(active) {
        int pair=0;
        bool live=false;
        #pragma unroll 1
        for(int q=0;q<8 && active;++q) {
            unsigned index=__ffs(active)-1;
            unsigned have=__shfl_sync(full,bits,index);
            if(g==q) {pair=index*32+__ffs(have)-1;live=true;}
            if(lane==index)bits&=bits-1;
            active=__ballot_sync(full,bits!=0);
        }
        int col=K0+first*Panel+(pair/8)*16+(pair&7);
        float2 v=normal?project<true>(p,a.out,col,t):project<false>(p,a.out,col,t);
        if(live && !(lane&3)) {
            auto* dest=a.out+t*P+col;
            dest[0]=bf16(v.x);dest[8]=bf16(v.y);
        }
    }
}
} // namespace virtual_key

namespace virtual_key {
// WK classification has consumed the initial two-digit K32 features.
// Reuse exactly this buffer for the aligned, selected K16 products.
__global__ void codes(Input a) {
    q4dual::aligned_read<false>(a,blockIdx.x);
}
} // namespace virtual_key
