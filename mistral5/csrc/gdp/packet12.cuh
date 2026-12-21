// Lossless representation for adjacent HMMA pairs. Payload for each uint2
// uses one word plus one halfword. Exponents outside 108..123 are always
// read exactly from the original. Invalid exponents never affect a dot.
namespace packet12 {
constexpr int words=P*D/4;
constexpr int quads=words/32;
constexpr int slabs=quads/16;
struct Plan {
    unsigned *packed, *outliers;
    unsigned short *tails, *slab;
};
struct Call { DecodeInput d; Plan pack; };

__device__ __forceinline__ unsigned outside(unsigned x) {
    return unsigned(((x>>7)&255u)-108u)>=16u;
}
static_assert(size_t(words)*6+slabs*2==HBM5_GDP_PACKET_BYTES && HBM5_GDP_PACKET_BYTES%256==0);
inline Plan bind(void* data,void* tmp=nullptr) {
    auto* v=static_cast<unsigned*>(data);
    auto* t=reinterpret_cast<unsigned short*>(v+words);
    return {v,static_cast<unsigned*>(tmp),t,t+words};
}
} // namespace packet12

// Same byte budget as packet12. Four K16 subtiles use one aligned uint4
// plus one aligned uint2 per lane. The escape index has one bit per
// 32-lane group, exactly preserving the original 4-subtile raw choice.
namespace slab12 {
using packet12::Call;
using packet12::Plan;
using packet12::words;
using packet12::slabs;
using packet12::quads;
static_assert(words%1024==0 && quads%4==0 && words*6+slabs*2==HBM5_GDP_PACKET_BYTES);
struct Data {uint4 main;uint2 tail;};
template<bool Adjacent> __device__ __forceinline__ uint4* body(Plan p,unsigned id) {
    if constexpr(Adjacent)return reinterpret_cast<uint4*>(p.packed)+(id/32)*48+(id&31);
    else return reinterpret_cast<uint4*>(p.packed)+id;
}
template<bool Adjacent> __device__ __forceinline__ uint2* tail(Plan p,unsigned id) {
    if constexpr(Adjacent)return reinterpret_cast<uint2*>(p.packed)+(id/32)*96+64+(id&31);
    else return reinterpret_cast<uint2*>(p.tails)+id;
}
__device__ __forceinline__ unsigned header(Plan p,unsigned i) {
    const uint2 m=reinterpret_cast<const uint2*>(p.slab)[(i/24)*2+(i&1)];
    const unsigned shift=(i/2)%12;
    return ((shift<8?m.x:m.y)>>((shift&7)*4))&15;
}
template<int N> __device__ __forceinline__ uint2 word(const Data& d) {
    unsigned u=N==0?d.main.x:N==1?d.main.y:N==2?d.main.z:d.main.w;
    unsigned m,v=N<2?d.tail.x:d.tail.y;
    // Each PRMT builds two replicated sign bytes directly from one half.
    if constexpr(N&1) asm("prmt.b32 %0, %1, 0, 0xb3a2;":"=r"(m):"r"(v));
    else asm("prmt.b32 %0, %1, 0, 0x9180;":"=r"(m):"r"(v));
    return {(u&0x87ff87ffu)+0x36003600u,
            ((m&0x807f807fu)|((u>>4)&0x07800780u))+0x36003600u};
}
// Interleave the 16-channel groups within each K64 slice. Adjacent
// warps stream adjacent payloads while headers, escape bits and the
// original BF16 matrix retain their logical channel-major order.
__device__ __forceinline__ unsigned packet_index(unsigned group,unsigned k64,unsigned lane) {
    return (k64*(P/16)+group)*64+lane;
}
__device__ __forceinline__ unsigned packet_index(unsigned logical) {
    return packet_index(logical/D,(logical/64)%(D/64),logical&63);
}
template<bool Adjacent>
__global__ void build(const uint2* src,Plan p) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned first=(id/64)*256+(id&63),bad=0;
    unsigned a[4],b[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        const auto t=src[first+64*j];
        bad|=packet12::outside(t.x)|packet12::outside(t.x>>16)|packet12::outside(t.y)|packet12::outside(t.y>>16);
        a[j]=((t.x-0x36003600u)&0x87ff87ffu)|(((t.y-0x36003600u)&0x07800780u)<<4);
        unsigned m=(t.y&0x007f007fu)|((t.y>>8)&0x00800080u);
        b[j]=(m&255u)|(m>>8);
    }
    const unsigned pos=packet_index(id);
    *body<Adjacent>(p,pos)=make_uint4(a[0],a[1],a[2],a[3]);
    *tail<Adjacent>(p,pos)=make_uint2(b[0]|b[1]<<16,b[2]|b[3]<<16);
    unsigned flags=__ballot_sync(full,bad);
    if(!(id&31))p.outliers[id/32]=flags;
}
__global__ void headers(Plan p) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=slabs/12)return;
    // One 48-bit escape stream per channel warp, with 16 bits of padding.
    unsigned a=0,b=0;
    #pragma unroll
    for(int k=0;k<48;++k) {
        const unsigned flag=unsigned(p.outliers[(i/2)*96+2*k+(i&1)]!=0);
        if(k<32)a|=flag<<(k&31);
        else b|=flag<<(k&31);
    }
    reinterpret_cast<uint2*>(p.slab)[i]=make_uint2(a,b);
}
template<int K>
__device__ __forceinline__ unsigned mismatch(Data d,const uint2* raw,bool keep) {
    uint2 expected=raw[K*64],actual=keep?expected:word<K>(d);
    return (actual.x!=expected.x)+(actual.y!=expected.y);
}
template<bool Adjacent>
__global__ void verify(const uint2* src,Plan p,unsigned* bad) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned first=(id/64)*256+(id&63);
    unsigned m=header(p,(id/256)*2+((id>>5)&1));
    bool escape=(m>>((id/64)&3))&1;
    auto* raw=src+first;
    unsigned wrong=0;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const auto u=raw[64*i];
        wrong|=packet12::outside(u.x)|packet12::outside(u.x>>16)|packet12::outside(u.y)|packet12::outside(u.y>>16);
    }
    if(escape!=__any_sync(full,wrong))atomicOr(bad,2u);
    const unsigned pos=packet_index(id);
    Data d{*body<Adjacent>(p,pos),*tail<Adjacent>(p,pos)};
    if(mismatch<0>(d,raw,escape)|mismatch<1>(d,raw,escape)|mismatch<2>(d,raw,escape)|mismatch<3>(d,raw,escape))
        atomicOr(bad,1u);
}
template<bool Adjacent>
inline cudaError_t encode(const void* w,void* data,void* tmp,unsigned* bad,cudaStream_t s) {
    auto p=packet12::bind(data,tmp);
    const auto* src=static_cast<const uint2*>(w);
    build<Adjacent><<<words/1024,256,0,s>>>(src,p);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    slab12::headers<<<(slabs/12+255)/256,256,0,s>>>(p);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    verify<Adjacent><<<words/1024,256,0,s>>>(src,p,bad);
    return cudaGetLastError();
}
} // namespace slab12

namespace slab12 {
using namespace panels;
template<int Policy> inline constexpr int Copies=(Policy&32)?4:((Policy&16)?2:1);
template<int Team,int Count>
__device__ __forceinline__ void load_masked(float4* sm,const float4* x,int block) {
    constexpr int Items=Count*Slice;
    #pragma unroll
    for(int i=threadIdx.x;i<Items;i+=Team)
        __pipeline_memcpy_async(sm+(block&1)*Items+i,x+block*Items+i,sizeof(float4));
    __pipeline_commit();
}
template<int Policy>
__device__ __forceinline__ Data fetch(Plan p,int id) {
    uint4* x=body<true>(p,id);uint2* y=tail<true>(p,id);
    if constexpr(Policy&64)return {__ldcg(x),__ldcg(y)};
    else if constexpr(Policy&128) {
        Data v;
        asm("ld.global.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.main.x),"=r"(v.main.y),"=r"(v.main.z),"=r"(v.main.w):"l"(x));
        asm("ld.global.L2::256B.v2.b32 {%0,%1}, [%2];" : "=r"(v.tail.x),"=r"(v.tail.y):"l"(y));
        return v;
    } else return {*x,*y};
}
template<bool Serial,bool Single,int J>
__device__ __forceinline__ void append(Tile<4>& total,Tile<4>& extra,uint2 v,const float4* b) {
    if constexpr(Serial||(!Single&&(J&1)))extra.dot(v,b+16*J);
    else total.dot(v,b+16*J);
}
template<bool Serial,bool Single,bool IsRaw>
__device__ __forceinline__ void quartet(Tile<4>& total,Tile<4>& extra,const uint2* w,const Data& d,const float4* b) {
    append<Serial,Single,0>(total,extra,IsRaw?w[0]:word<0>(d),b);
    append<Serial,Single,1>(total,extra,IsRaw?w[64]:word<1>(d),b);
    append<Serial,Single,2>(total,extra,IsRaw?w[128]:word<2>(d),b);
    append<Serial,Single,3>(total,extra,IsRaw?w[192]:word<3>(d),b);
}
template<int Rows,int Team,bool Stage,bool Serial,bool Single,int Policy,int Unroll>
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
    load_masked<Team,Step>(buffer,x,0);
    uint2 bits=reinterpret_cast<const uint2*>(plan.slab)[(col/16)*2+lane/32];
    #pragma unroll 1
    for(int tile=0;tile<D/Slice;++tile) {
        if(!(tile%Step)) {
            __pipeline_wait_prior(0);
            __syncthreads();
            if(tile+Step<D/Slice)load_masked<Team,Step>(buffer,x,(tile/Step)+1);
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
template<int Rows,int Team,bool Stage,int Policy,int Unroll,int Fixed=0>
__global__ void __launch_bounds__(Team,1) gdp_fused_in_proj_pack_masked(Call c) {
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
        const float2 v=align==2?slab12::project<Rows,Team,Stage,true,true,Policy,Unroll>(a.qkv.w,x,buffer,col,c.pack):
            align==16 && col>=G0?slab12::project<Rows,Team,Stage,false,true,Policy,Unroll>(a.qkv.w,x,buffer,col,c.pack)
                               :slab12::project<Rows,Team,Stage,false,false,Policy,Unroll>(a.qkv.w,x,buffer,col,c.pack);
        if ((lane&7)<Rows) {
            auto* out=a.out+size_t(t+(lane&7))*P+col;
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}

inline cudaError_t fallback(Call c,cudaStream_t s) {return ordered_input<4>(c.d,s);}
template<int Rows,int Team,bool Stage,int Policy,int Unroll,int Fixed=0>
cudaError_t run(Call c,cudaStream_t s) {
    constexpr auto kernel=gdp_fused_in_proj_pack_masked<Rows,Team,Stage,Policy,Unroll,Fixed>;
    int jobs=(c.d.alignment==16?WideA16:P/8)+Gates;
    return batch_launch<kernel,Team,fallback>(c,jobs/(Team/32),s);
}
template<int Policy,int Unroll>
cudaError_t specialize(Call c,cudaStream_t stream) {
    if(c.d.alignment==16)return run<4,256,true,Policy,Unroll,16>(c,stream);
    if(c.d.alignment==2)return run<4,256,true,Policy,Unroll,2>(c,stream);
    return run<4,256,true,Policy,Unroll,4>(c,stream);
}
} // namespace slab12
