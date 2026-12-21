#pragma once
// Temporary, dense D4 operand tiles for the long prefill only. These
// consume the recurrence's future scratch without changing weight storage.
namespace expanded {
constexpr int TileCount=(P/16)*(D/32);
struct alignas(16) Planes {uint4 hi[32],lo[32];};
struct alignas(16) Metadata {uint8_t exp[16];uint2 extra[8];};
static_assert(sizeof(Planes)==1024 && sizeof(Metadata)==80);
struct Storage {Planes* data;Metadata* meta;};
__host__ __device__ inline size_t activation_bytes(int n) {
    return (size_t(n)*(2*D+D/32)+127)&~size_t(127);
}
// layer.cpp places the readiness counters immediately after the reusable
// activation/recurrence scratch. Leave those counters untouched. The normal
// decode-only scratch can be smaller than a whole temporary weight pack.
inline bool fits(Input a,const unsigned* tickets) {
    constexpr size_t bytes=size_t(TileCount)*(sizeof(Planes)+sizeof(Metadata));
    const uintptr_t first=reinterpret_cast<uintptr_t>(a.converted);
    const uintptr_t last=reinterpret_cast<uintptr_t>(tickets);
    return first && !(first&127) && last>=first && last-first>=activation_bytes(a.n)+bytes;
}
__host__ __device__ inline Storage storage(Input a) {
    auto* data=reinterpret_cast<Planes*>(a.converted+activation_bytes(a.n));
    return {data,reinterpret_cast<Metadata*>(data+TileCount)};
}
__device__ __forceinline__ uint4 vector(AFrag p) {
    return make_uint4(p.lo0,p.lo1,p.hi0,p.hi1);
}
__device__ __forceinline__ unsigned digit(AFrag p,unsigned pos) {
    unsigned pair=pos&2 ? (pos&1?p.hi1:p.hi0):(pos&1?p.lo1:p.lo0);
    return (pair>>(pos&24))&255;
}
__device__ __forceinline__ void decode(d4::L4Weight matrix,Storage s,int id) {
    const int lane=threadIdx.x&31;
    auto v=q4d::weights(matrix,id);
    auto& data=s.data[id];auto& meta=s.meta[id];
    if(!(lane&2))meta.exp[(lane/4)*2+(lane&1)]=uint8_t(v.hi.scale+(v.exceptional?128:0));
    data.hi[lane]=vector(q4d::select<true>(v.hi,v.mask));
    data.lo[lane]=vector(q4d::select<true>(v.lo,v.mask));
    if(!v.exceptional)return;
    unsigned rest=v.mask,rank=0;
    unsigned active=__ballot_sync(full,rest!=0);
    while(active) {
        const int owner=__ffs(active)-1;
        unsigned bit=lane==owner?(rest&-rest):0;
        rest^=bit;
        active=__ballot_sync(full,rest!=0);
        if(lane==owner) {
            unsigned pos=__ffs(bit)-1;
            unsigned code=digit(v.hi,pos)|(digit(v.lo,pos)<<8)|(pos<<16)|(lane<<21);
            unsigned rec=reinterpret_cast<const uint16_t*>(matrix.meta+id*16)[rank];
            unsigned shift=1+(((rec>>4)&15)|((rec>>8)&240));
            meta.extra[rank]=make_uint2(code,shift|(active?512u:0u));
        }
        ++rank;
    }
}
__global__ void __launch_bounds__(128) prepare(Input a) {
    int b=blockIdx.x;
    if(b<a.n) {
        wide_prep<false,false,128,false,true>(a,b);
        return;
    }
    int id=(b-a.n)*4+threadIdx.x/32;
    auto p=q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,0);
    decode(p.l4,storage(a),id);
}
__device__ __forceinline__ AFrag one(unsigned data,unsigned pos,unsigned e) {
    unsigned shifted=(data&255u)<<(pos&24),reg=pos&3;
    return {reg==0?shifted:0,reg==1?shifted:0,reg==2?shifted:0,reg==3?shifted:0,e};
}
template<int M>
__device__ __forceinline__ void extra(float4 (&sum)[M],const Fp8Pair (&b)[M],const Metadata* meta,unsigned e) {
    unsigned rank=0;
    #pragma unroll 1
    while(true) {
        uint2 r=meta->extra[rank++];
        unsigned code=(r.x>>21)==(threadIdx.x&31)?r.x:0;
        unsigned exp=e-(r.y&511);
        q4d::products(sum,one(code,r.x>>16,exp),one(code>>8,r.x>>16,exp-4),b);
        if(!(r.y&512)) break;
    }
}
template<int M,int N,int Order,int Resident>
__global__ void __launch_bounds__(128,Resident) gdp_fused_in_proj_pack_d4_expanded(Input a) {
    if(a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    int id=blockIdx.x*4+threadIdx.x/32;
    const int groups=(a.n+8*M-1)/(8*M),tiles=groups*(P/(16*N));
    if(id>=tiles) {
        if(id-tiles<((a.n+7)/8)*6)q4::gates(a,id-tiles);
        return;
    }
    static_assert(M==8 && N==2 && Order==2 && Resident==2);
    int t=((id/4)%groups)*(8*M),col=(id/(4*groups)*4+(id&3))*N;
    auto s=storage(a);
    const int lane=threadIdx.x&31,off=col*(D/32);
    float4 sum[N][M]={};
    #pragma unroll 1
    for(int k=0;k<D/32;++k) {
        Fp8Pair b[M];
        #pragma unroll
        for(int j=0;j<M;++j)b[j]=q4d::activation<D>(a.converted,a.n,min(a.n-1,t+8*j+lane/4),k);
        #pragma unroll
        for(int i=0;i<N;++i) {
            auto v=s.data+off+k+i*(D/32);auto meta=s.meta+off+k+i*(D/32);
            uint4 x=v->hi[lane],y=v->lo[lane];
            unsigned q=meta->exp[(lane/4)*2+(lane&1)],e=q&127;
            q4d::products(sum[i],{x.x,x.y,x.z,x.w,e},{y.x,y.y,y.z,y.w,e-4},b);
            if(q&128)extra(sum[i],b,meta,e);
        }
    }
    #pragma unroll
    for(int i=0;i<N;++i)emit_batch<M,1>(sum[i],a.out,P,a.n,t,col+i);
}
template<int M,int N,int Order,int Resident>
cudaError_t launch(Input a,cudaStream_t s) {
    if(a.n<2048 || a.n>4096 || a.rms_rows!=a.n)return cudaErrorInvalidValue;
    KPlan k(D);a.plan={k,k,k,k,false};
    prepare<<<a.n+TileCount/4,128,0,s>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int groups=(a.n+8*M-1)/(8*M),gates=((a.n+7)/8)*6;
    gdp_fused_in_proj_pack_d4_expanded<M,N,Order,Resident><<<groups*(P/(64*N))+(gates+3)/4,128,0,s>>>(a);
    return cudaPeekAtLastError();
}
} // namespace expanded
