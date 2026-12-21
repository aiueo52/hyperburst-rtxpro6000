#pragma once
// Self-contained 12-bit K64. 8 channels x 64 K values. Each half-warp
// chooses up to three redirections from unused 4-bit exponent indices.
// One descriptor applies to the entire half-warp. No raw BF16 or other
// coefficient stream is used by the reader.
namespace palette18 {
using packet12::Plan;
using slab12::Data;
constexpr int records=packet12::words/128;
constexpr int streams=P/8;
constexpr int maps=(HBM5_GDP_PACKET_BYTES-size_t(packet12::words)*6-size_t(streams)*8)/4;
static_assert(records==110592 && streams==2304 && maps==9216 && records*4==packet12::quads);
__device__ __forceinline__ unsigned* table(Plan p) {
    return reinterpret_cast<unsigned*>(p.slab)+2*streams;
}
__device__ __forceinline__ uint2 read(Plan p,unsigned i) {
    return reinterpret_cast<const uint2*>(p.slab)[i];
}
__device__ __forceinline__ uint32_t alias(Plan p,unsigned i,unsigned lane) {
    // A leading pair of bits selects either half, both, or distinct
    // palettes. Auxiliary entries grow backwards from the end.
    const unsigned* t=table(p);
    unsigned u=t[i],group=u>>30;
    unsigned part=1+((lane>>4)&1);
    u&=0x3fffffffu;
    if (group==3) return t[maps-(2*u+part)];
    return !group||part==group ? u:0;
}
__device__ __forceinline__ unsigned convert(unsigned x,unsigned from,unsigned change) {
    // An exponent is seven bits above the bottom of a BF16. Matching
    // packed halves independently cannot carry into the next half.
    unsigned diff=(x^from)&0x7f807f80u;
    unsigned equal=(~(diff+0x7f807f80u)&0x80008000u)>>15;
    return x^(equal*change);
}
__device__ __forceinline__ void convert_pair(uint2& x,unsigned from,unsigned change) {
    x.x=convert(x.x,from,change);
    x.y=convert(x.y,from,change);
}
__device__ __forceinline__ void apply(unsigned tag,uint2& a,uint2& b,uint2& c,uint2& d) {
    #pragma unroll 1
    while(tag) {
        unsigned e=108+(tag&15);
        unsigned from=e*0x00800080u;
        unsigned change=(e^(((tag>>4)&63)+87))<<7;
        convert_pair(a,from,change);
        convert_pair(b,from,change);
        convert_pair(c,from,change);
        convert_pair(d,from,change);
        tag>>=10;
    }
}
__device__ __forceinline__ unsigned bits(unsigned t) {
    return (t>>7)&255;
}
__device__ __forceinline__ void observe(unsigned t,unsigned& ordinary,unsigned& unusual,unsigned& fail) {
    unsigned e=bits(t);
    if(e>=108 && e<=123)ordinary|=1u<<(e-108);
    else if(e>=88 && e<=125)unusual|=1u<<(e<108?e-88:e-104);
    else fail=1;
}
__device__ __forceinline__ unsigned narrow(unsigned t,unsigned code) {
    unsigned e=bits(t),result=e-108;
    #pragma unroll
    for(int j=0;j<3;++j) {
        unsigned q=code>>(10*j);
        if (e==87+((q>>4)&63))result=q&15;
    }
    return result&15;
}
__global__ void make_packets(const uint2* src,Plan p,unsigned* invalid) {
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned first=(id/64)*256+(id&63);
    uint2 values[4];
    unsigned ordinary=0,unusual=0,err=0;
    #pragma unroll
    for (int j=0;j<4;++j) {
        const auto a=src[first+64*j];
        observe(a.x,ordinary,unusual,err);
        observe(a.y,ordinary,unusual,err);
        observe(a.x>>16,ordinary,unusual,err);
        observe(a.y>>16,ordinary,unusual,err);
        values[j]=a;
    }
    unsigned tag=0;
    if(__any_sync(full,unusual|err)) {
        unsigned half=0xffffu<<(id&16);
        unsigned slots=(~__reduce_or_sync(half,ordinary))&65535;
        unsigned extra=__reduce_or_sync(half,unusual);
        #pragma unroll
        for(int j=0;j<3;++j)if(extra && slots) {
            unsigned pos=__ffs(extra)-1;
            unsigned e=pos<20?pos+88:pos+104;
            tag|=((__ffs(slots)-1)|((e-87)<<4))<<(10*j);
            slots&=slots-1;
            extra&=extra-1;
        }
        if(err || extra)atomicOr(invalid,4u);
    }
    if(!(id&15))p.outliers[id/16]=tag;
    unsigned a[4],b[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        const auto t=values[j];
        unsigned left=narrow(t.x,tag)|(narrow(t.x>>16,tag)<<16);
        unsigned right=narrow(t.y,tag)|(narrow(t.y>>16,tag)<<16);
        a[j]=(t.x&0x807f807fu)|(left<<7)|(right<<11);
        unsigned m=(t.y&0x007f007fu)|((t.y>>8)&0x00800080u);
        b[j]=(m&255u)|(m>>8);
    }
    unsigned pos=slab12::packet_index(id);
    *slab12::body<true>(p,pos)=make_uint4(a[0],a[1],a[2],a[3]);
    *slab12::tail<true>(p,pos)=make_uint2(b[0]|b[1]<<16,b[2]|b[3]<<16);
}
__device__ __forceinline__ unsigned pair_index(unsigned line,unsigned k) {
    return 2*((line/2)*96+k*2+(line&1));
}
__global__ void counts(Plan p) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=streams)return;
    unsigned size=0;
    #pragma unroll 1
    for(unsigned k=0;k<48;++k) {
        unsigned j=pair_index(i,k);
        unsigned a=p.outliers[j],b=p.outliers[j+1];
        size+=unsigned((a|b)!=0)+((a&&b&&a!=b)?65536:0);
    }
    p.outliers[2*records+i]=size;
}
// Startup only. Deterministic scan in nine waves, in integer arithmetic.
// Each 16-bit count is bounded by 48 per line. Use independent words for
// both prefix sums so that a malformed source cannot wrap a counter.
__global__ void offsets(Plan p,unsigned* invalid) {
    __shared__ uint2 temp[256];
    __shared__ uint2 carry;
    unsigned t=threadIdx.x;
    if(!t)carry={0,0};
    #pragma unroll 1
    for(int first=0;first<streams;first+=256) {
        unsigned i=first+t;
        auto count=p.outliers[i+2*records];
        uint2 u{count&65535,count>>16};
        __syncthreads();
        temp[t]=u;
        __syncthreads();
        #pragma unroll
        for(unsigned j=1;j<256;j*=2) {
            uint2 a=t>=j?temp[t-j]:uint2{};
            __syncthreads();
            u.x+=a.x;u.y+=a.y;
            temp[t]=u;
            __syncthreads();
        }
        unsigned low=u.x+carry.x,high=u.y+carry.y;
        p.outliers[i+2*records]=(low-(count&65535))|((high-(count>>16))<<16);
        __syncthreads();
        if(t==255) {
            carry={low,high};
            if(i==streams-1 && low+2*high>maps)atomicOr(invalid,8u);
        }
    }
}
__global__ void describe(Plan p,const unsigned* invalid) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=streams)return;
    if(*invalid){reinterpret_cast<uint2*>(p.slab)[i]={0,0xffff0000u};return;}
    unsigned offset=p.outliers[i+2*records];
    unsigned index=offset&65535,tail=offset>>16;
    unsigned a=0,b=index<<16;
    #pragma unroll 1
    for(unsigned k=0;k<48;++k) {
        unsigned j=pair_index(i,k);
        unsigned x=p.outliers[j],y=p.outliers[j+1];
        if(x|y) {
            unsigned entry;
            if(x==y) entry=x;
            else if(!x || !y) entry=(x|y)|(x?0x40000000u:0x80000000u);
            else {
                table(p)[maps-(2*tail+1)]=x;
                table(p)[maps-(2*tail+2)]=y;
                entry=0xc0000000u|tail++;
            }
            table(p)[index++]=entry;
            if(k<32)a|=1u<<k;
            else b|=1u<<(k&31);
        }
    }
    reinterpret_cast<uint2*>(p.slab)[i]={a,b};
}
__global__ void verify(const uint2* src,Plan p,unsigned* invalid) {
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned first=(id/64)*256+(id&63),k=(id/64)%48;
    unsigned pos=slab12::packet_index(id);
    Data d{*slab12::body<true>(p,pos),*slab12::tail<true>(p,pos)};
    auto m=read(p,(id/D)*2+((id/32)&1));
    if ((m.y>>16)==65535)return;
    unsigned active=(k<32?m.x:m.y)>>(k&31);
    unsigned lower=(1u<<(k&31))-1;
    unsigned rank=(m.y>>16)+(k<32?__popc(m.x&lower):__popc(m.x)+__popc(m.y&lower));
    unsigned tag=active&1?alias(p,rank,id):0;
    uint2 a=slab12::word<0>(d),b=slab12::word<1>(d),c=slab12::word<2>(d),q=slab12::word<3>(d);
    apply(tag,a,b,c,q);
    const auto* raw=src+first;
    auto different=[](uint2 a,uint2 b){return (a.x^b.x)|(a.y^b.y);};
    if(tag!=p.outliers[id/16] || different(a,raw[0]) || different(b,raw[64]) ||
       different(c,raw[128]) || different(q,raw[192]))atomicOr(invalid,1u);
}
inline cudaError_t encode(const void* w,void* data,void* tmp,unsigned* bad,cudaStream_t s) {
    auto p=packet12::bind(data,tmp);
    const auto* src=static_cast<const uint2*>(w);
    make_packets<<<records/8,256,0,s>>>(src,p,bad);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    counts<<<streams/256,256,0,s>>>(p);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    offsets<<<1,256,0,s>>>(p,bad);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    describe<<<streams/256,256,0,s>>>(p,bad);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    verify<<<records/8,256,0,s>>>(src,p,bad);
    return cudaGetLastError();
}
} // namespace palette18

namespace ahead18 {
using packet12::Plan;
struct Preload {
    unsigned stored;
    __device__ __forceinline__ Preload(Plan p,uint2 h,unsigned lane) {
        unsigned count=__popc(h.x)+__popc(h.y&65535u);
        unsigned position=h.y>>16;
        stored=lane<count ? palette18::table(p)[position+lane]:0;
    }
    template<int Group>
    __device__ __forceinline__ unsigned get(Plan p,unsigned r,unsigned lane) const {
        const unsigned select=Group==32 ? full:(0xffffu<<(threadIdx.x&16));
        auto u=__shfl_sync(select,stored,r&(Group-1),Group);
        const unsigned* t=palette18::table(p);
        if((r&63)>=Group)u=t[(r>>6)+(r&63)];
        unsigned group=u>>30,part=1+((lane>>4)&1);
        u&=0x3fffffffu;
        if(group==3)return t[palette18::maps-(2*u+part)];
        return !group||part==group ? u:0;
    }
};
} // namespace ahead18

namespace slab19 {
using namespace panels;
using packet12::Call;
using packet12::Plan;
using slab12::Data;
using slab12::Copies;
using slab12::fetch;
using slab12::word;
using slab12::append;
using slab12::load_masked;
template<int Rows,int Team,bool Stage,bool Serial,bool Single,int Policy,int Unroll>
__device__ __forceinline__ float2 project(const float4* x,float4* buffer,int col,const Plan& plan) {
    static_assert(Rows==4 && Slice==256 && !Serial);
    constexpr int Step=Copies<Policy>;
    static_assert(Stage && (Policy&1) && D%(Step*Slice)==0);
    const int p=threadIdx.x&7;
    const int lane=(col&7)*8+(p&3)*2+(p>>2);
    Tile<4> total{},extra{};
    load_masked<Team,Step>(buffer,x,0);
    uint2 bits=palette18::read(plan,(col/16)*2+lane/32);
    ahead18::Preload dictionary(plan,bits,threadIdx.x&31);
    unsigned position=(bits.y>>16)<<6;
    #pragma unroll 1
    for(int tile=0;tile<D/Slice;++tile) {
        if(!(tile%Step)) {
            __pipeline_wait_prior(0);
            __syncthreads();
            if(tile+Step<D/Slice)load_masked<Team,Step>(buffer,x,(tile/Step)+1);
        }
        const float4* b=buffer+(tile%(2*Step))*Slice+p;
        const unsigned mask=bits.x;
        bits.x=(bits.x>>4)|(bits.y<<28);
        bits.y>>=4;
        #pragma unroll Unroll
        for(int k=0;k<4;++k) {
            const int id=slab12::packet_index(col/16,tile*4+k,lane);
            Data d=fetch<Policy>(plan,id);
            uint2 q0=word<0>(d),q1=word<1>(d),q2=word<2>(d),q3=word<3>(d);
            if(mask&(1u<<k)) {
                unsigned tag=dictionary.get<32>(plan,position++,lane);
                palette18::apply(tag,q0,q1,q2,q3);
            }
            const float4* act=b+64*k;
            append<Serial,Single,0>(total,extra,q0,act);
            append<Serial,Single,1>(total,extra,q1,act);
            append<Serial,Single,2>(total,extra,q2,act);
            append<Serial,Single,3>(total,extra,q3,act);
        }
    }
    if constexpr(Stage)__syncthreads();
    if constexpr(!Single)total.join(extra);
    return total.template reduce<Serial>();
}
} // namespace slab19

// HMMA order and two-record vector reads are retained for aligned keys.
namespace key19 {
using packet12::Call;
using packet12::Plan;
using slab12::Data;
using namespace panels;
using key17::load;
using key17::fragment;
template<int Rows,int Mode>
__device__ __forceinline__ float4 dot(Call c,int col) {
    const Input& a=c.d.a;
    const int lane=threadIdx.x&31;
    const BF* b=as_bf(a.reader.normed)+min(Rows-1,lane/4)*D+2*(lane&3);
    float4 acc{};
    static_assert(Rows==4 && Mode==6);
    auto h=palette18::read(c.pack,col/8+lane/16);
    ahead18::Preload dictionary(c.pack,h,lane&15);
    unsigned mask=h.x,high=h.y,position=(h.y>>16)<<6;
    constexpr int unroll=2;
    #pragma unroll unroll
    for(int j=0;j<D/64;++j) {
        auto v=load<true>(c.pack,slab12::packet_index(col/16,j,2*lane));
        uint4 x0=fragment<0>(v),x1=fragment<1>(v),x2=fragment<2>(v),x3=fragment<3>(v);
        if(mask&1) {
            unsigned tag=dictionary.get<16>(c.pack,position++,2*lane);
            uint2 p0{x0.x,x0.y},p1{x1.x,x1.y},p2{x2.x,x2.y},p3{x3.x,x3.y};
            uint2 q0{x0.z,x0.w},q1{x1.z,x1.w},q2{x2.z,x2.w},q3{x3.z,x3.w};
            palette18::apply(tag,p0,p1,p2,p3);
            palette18::apply(tag,q0,q1,q2,q3);
            x0={p0.x,p0.y,q0.x,q0.y};x1={p1.x,p1.y,q1.x,q1.y};
            x2={p2.x,p2.y,q2.x,q2.y};x3={p3.x,p3.y,q3.x,q3.y};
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
    static_assert(Rows==4 && Mode==6);
    constexpr int Warps=8,Size=2*Slice;
    const auto& a=c.d.a;
    for(int row=blockIdx.x;row<Rows;row+=gridDim.x)prepare<4,256>(a,row);
    cooperative_groups::this_grid().sync();
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    constexpr int Begin=K0/8/Warps;
    constexpr int End=Begin+(V0-K0)/16/Warps;
    constexpr int GatesAt=WideA16/Warps;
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
        int id=i*Warps+warp;
        if(i>=End)id+=(V0-K0)/16;
        const int col=(id/2)*16+(id&1)*4+lane/8;
        const auto* x=reinterpret_cast<const float4*>(a.converted);
        float2 v;
        if(col>=G0)v=slab19::project<4,256,true,false,true,129,2>(x,buffer,col,c.pack);
        else v=slab19::project<4,256,true,false,false,129,2>(x,buffer,col,c.pack);
        if((lane&7)<4) {
            auto* dst=a.out+(lane&7)*P+col;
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
    return batch_launch<kernel,256,fallback>(c,228,s);
}
} // namespace key19
