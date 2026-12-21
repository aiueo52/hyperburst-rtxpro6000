#pragma once
// Dense BF16 on the original HMMA permutation. Use the vector BF16
// contraction for ambiguous coordinates only. The margin is empirical.
// The two stages use exactly the same physical weights and normalized input.
namespace bcompact {
struct Config {
    DecodeInput d;
    float scale;
    int padded;
};
// The first 2*T*D bytes store the native B operands. The remainder
// holds all flags plus a bounded index list. The flags alone always suffice.
static_assert(2*(D*2+P/8)<=D*6 && P%128==0 && D%32==0 && Gates%8==0);
__device__ __forceinline__ uint4* masks(const Input& a,int padded) {
    return reinterpret_cast<uint4*>(a.converted+size_t(2)*padded*D);
}
template<int Team>
__device__ __forceinline__ void pack(const Input& a,int t,int padded) {
    wide_prep<false,false,Team>(a,t);
    const auto* x=as_bf(a.reader.normed)+size_t(t)*D;
    auto* dst=reinterpret_cast<uint2*>(a.converted);
    #pragma unroll 2
    for(int i=threadIdx.x;i<D/4;i+=Team) {
        auto* p=x+(i>>2)*16+2*(i&3);
        uint2 v{pair_bf(p),pair_bf(p+8)};
        const int pos=(i>>2)*32+(i&3);
        dst[(t/8)*(D/16)*32+(t&7)*4+pos]=v;
        // Initialize unused MMA columns in scratch. The store and
        // selection masks suppress every padded column unconditionally.
        if (t+a.n<padded) {
            const int spare=t+a.n;
            dst[(spare/8)*(D/16)*32+(spare&7)*4+pos]={};
        }
    }
}
__device__ __forceinline__ void append(float4& s,float4& ss,const float4& v) {
    s.x=__fadd_rn(s.x,v.x); s.y=__fadd_rn(s.y,v.y);
    s.z=__fadd_rn(s.z,v.z); s.w=__fadd_rn(s.w,v.w);
    ss.x=__fmaf_rn(v.x,v.x,ss.x); ss.y=__fmaf_rn(v.y,v.y,ss.y);
    ss.z=__fmaf_rn(v.z,v.z,ss.z); ss.w=__fmaf_rn(v.w,v.w,ss.w);
}
__device__ __forceinline__ unsigned emit(BF* dst,bool live,float y,float energy,float radius) {
    // For finite positive y, the distance to the nearest bfloat16
    // midpoint in the same exponent bin uses the low 16 FP32 bits.
    // Use absolute values and bitwise construction at exponent crossings.
    const unsigned bits=__float_as_uint(y)&0x7fffffffu;
    const float midpoint=__uint_as_float((bits&0xffff0000u)|0x8000u);
    const unsigned base=bits&0xffff0000u;
    const float below=__uint_as_float(base?base-32768u:0u);
    float delta=fabsf(fabsf(y)-midpoint);
    if(base)delta=fminf(delta,fabsf(fabsf(y)-below));
    bool inspect=!(delta>radius*sqrtf(energy)) || !isfinite(energy);
    // Allocate every dense result. Flagged lanes commit after the grid
    // barrier below, so the two writers never race.
    if (live && !inspect) *dst=bf16(y);
    return __ballot_sync(full,live && inspect);
}
static_assert((4*D-P/8)>0 && ((4*D-P/8)%4)==0);
__device__ __forceinline__ unsigned* list(const Input& a,int padded) {
    return reinterpret_cast<unsigned*>(a.converted+size_t(padded)*(2*D+P/8));
}
__device__ __forceinline__ int capacity(const Input& a,int padded) {
    return (a.n*6*D-padded*(2*D+P/8))/4-1;
}
__device__ __forceinline__ void enqueue(const Input& a,int tile,int t8,uint4 votes,int padded) {
    const int lane=threadIdx.x&31;
    const unsigned total=__popc(votes.x)+__popc(votes.y)+__popc(votes.z)+__popc(votes.w);
    if (!total) return;
    unsigned* queue=list(a,padded);
    unsigned pos=0;
    if(!lane) pos=atomicAdd(queue,total);
    pos=__shfl_sync(full,pos,0);
    if(pos+total>unsigned(capacity(a,padded)))return;
    const unsigned lt=(1u<<lane)-1;
    const int index=(8*t8+2*(lane&3))*P+tile*16+lane/4;
    #pragma unroll
    for(int i=0;i<4;++i){
        unsigned group=i==0?votes.x:i==1?votes.y:i==2?votes.z:votes.w;
        if (group&(1u<<lane))
            queue[1+pos+__popc(group & lt)]=index+(i&1)*P+8*(i>>1);
        pos+=__popc(group);
    }
}
template<int M,int Segment,bool Compact>
__device__ __forceinline__ void dense(const DecodeInput& d,int tile,int t8,float radius,int padded) {
    const Input& a=d.a;
    constexpr int steps=D/16;
    static_assert(steps%Segment==0);
    const int lane=threadIdx.x&31;
    const auto* w=reinterpret_cast<const uint4*>(a.qkv.w)+tile*steps*32+lane;
    const auto* b=reinterpret_cast<const uint2*>(a.converted)+t8*steps*32+lane;
    float4 acc[M]={},energy[M]={};
    if (d.alignment==16 && tile>=K0/16 && tile<V0/16) {
        // Aligned WK already uses a full ordered K16 HMMA contraction.
        #pragma unroll 2
        for(int k=0;k<steps;++k) {
            uint4 f=w[32*k];
            #pragma unroll
            for(int i=0;i<M;++i)hpanel::mul(acc[i],f,b[(i*steps+k)*32]);
        }
        #pragma unroll
        for(int i=0;i<M;++i){
            const int row=(t8+i)*8+2*(lane&3);
            if(row<a.n){
                auto* p=a.out+row*P+tile*16+lane/4;
                p[0]=bf16(acc[i].x);p[P]=bf16(acc[i].y);
                p[8]=bf16(acc[i].z);p[P+8]=bf16(acc[i].w);
            }
            if(!lane)masks(a,padded)[tile*(padded/8)+t8+i]={};
        }
        return;
    }
    #pragma unroll 1
    for(int k=0;k<steps;k+=Segment) {
        float4 v[M]={};
        #pragma unroll
        for(int j=0;j<Segment;++j) {
            uint4 f=w[32*(k+j)];
            #pragma unroll
            for(int i=0;i<M;++i) hpanel::mul(v[i],f,b[((i*steps)+k+j)*32]);
        }
        #pragma unroll
        for(int i=0;i<M;++i) append(acc[i],energy[i],v[i]);
    }
    #pragma unroll
    for(int i=0;i<M;++i) {
        const int row=(t8+i)*8+2*(lane&3);
        const bool live=row<a.n;
        BF* p=a.out+(live?row:0)*P+tile*16+lane/4;
        uint4 vote;
        vote.x=emit(p,live,acc[i].x,energy[i].x,radius);
        vote.y=emit(p+P,live,acc[i].y,energy[i].y,radius);
        vote.z=emit(p+8,live,acc[i].z,energy[i].z,radius);
        vote.w=emit(p+8+P,live,acc[i].w,energy[i].w,radius);
        if (!lane) masks(a,padded)[tile*(padded/8)+t8+i]=vote;
        if constexpr (Compact) enqueue(a,tile,t8+i,vote,padded);
    }
}
// One lane per K32 stripe. The serialized A2 path assigns consecutive
// K256 or K512 spans to the lower and upper half warp. Both consume
// the original 16 BF16 stripes and fold spans in ascending order.
__device__ __forceinline__ float packed_word(const unsigned* w,int tile) {
    const int shift=(threadIdx.x&1) ? 0:16;
    return __uint_as_float((w[tile*128]<<shift)&0xffff0000u);
}
__device__ __forceinline__ float coordinate(const Input& a,int align,int t,int c) {
    const int lane=threadIdx.x&31;
    const int part=lane&15;
    const unsigned* w=reinterpret_cast<const unsigned*>(a.qkv.w)+(c/16)*(D/16)*128+
            (c&7)*16+((part/2)&3)*4+(part>>3)*2+((c>>3)&1);
    const BF* x=as_bf(a.reader.normed)+size_t(t)*D;
    if (align==2) {
        const int len=c>=K0 && c<V0 ? 16:32;
        float total=0.f;
        for(int start=0;start<D/16;start+=2*len) {
            float sum=0.f;
            const int first=start+(lane/16)*len;
            #pragma unroll 8
            for(int j=0;j<len;++j) {
                const int k=first+j;
                sum=__fmaf_rn(packed_word(w,k),f32(x[16*k+part]),sum);
            }
            const float next=__shfl_xor_sync(full,sum,16);
            total=__fadd_rn(__fadd_rn(total,sum),next);
        }
        float y=0.f;
        #pragma unroll
        for (int i=0;i<16;++i) y=__fadd_rn(y,__shfl_sync(full,total,i));
        return y;
    }
    float v=0.f;
    if (align==16 && c>=G0) {
        // An aligned output gate has sixteen stripes, folded as
        // neighboring BF16 pairs after distances 8, 4 and 2.
        #pragma unroll 8
        for(int k=0;k<D/16;++k)
            v=__fmaf_rn(packed_word(w,k),f32(x[k*16+part]),v);
        #pragma unroll
        for(int offset=8;offset;offset>>=1)v=__fadd_rn(v,__shfl_xor_sync(full,v,offset,16));
        return v;
    }
    #pragma unroll 8
    for(int k=0;k<D/32;++k)
        v=__fmaf_rn(packed_word(w,k*2+lane/16),f32(x[k*32+lane]),v);
    return warp_sum(v);
}
__device__ __forceinline__ void commit(const DecodeInput& d,int job,int padded) {
    const Input& a=d.a;
    uint4 mask=masks(a,padded)[job];
    int tile=job/(padded/8),t8=job%(padded/8);
    while (mask.x|mask.y|mask.z|mask.w) {
        int f=mask.x?0:(mask.y?1:(mask.z?2:3));
        unsigned z=mask.x?mask.x:(mask.y?mask.y:(mask.z?mask.z:mask.w));
        int lane=__ffs(z)-1;
        if (f==0) mask.x=z&(z-1);
        if (f==1) mask.y=z&(z-1);
        if (f==2) mask.z=z&(z-1);
        if (f==3) mask.w=z&(z-1);
        const int c=tile*16+lane/4+(f/2)*8,t=t8*8+(lane&3)*2+(f&1);
        float y=coordinate(a,d.alignment,t,c);
        if (!(threadIdx.x&31)) a.out[size_t(t)*P+c]=bf16(y);
    }
}

template<int M,int Segment,bool Compact,int Team>
__global__ void __launch_bounds__(Team,1) gdp_fused_in_proj_pack_bpanel(Config cfg) {
    const auto& d=cfg.d;
    const auto& a=d.a;
    auto grid=cooperative_groups::this_grid();
    if constexpr (Compact) if (!(blockIdx.x|threadIdx.x)) *list(a,cfg.padded)=0;
    for(int row=blockIdx.x;row<a.n;row+=gridDim.x) pack<Team>(a,row,cfg.padded);
    grid.sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int w=(blockIdx.x*Team+threadIdx.x)/32, step=gridDim.x*(Team/32);
    const int tiles=cfg.padded/(8*M);
    for(int job=w;job<tiles*(P/16);job+=step)
        dense<M,Segment,Compact>(d,job/tiles,(job%tiles)*M,cfg.scale,cfg.padded);
    for(int j=w;j<(a.n/4)*Gates;j+=step) ordered_gate<4>(a,(j/Gates)*4,j%Gates);
    grid.sync();
    if constexpr(Compact) {
        const int count=int(*list(a,cfg.padded));
        if (count<=capacity(a,cfg.padded)) {
            for(int j=w;j<count;j+=step) {
                const int idx=list(a,cfg.padded)[1+j];
                float y=coordinate(a,d.alignment,idx/P,idx%P);
                if (!(threadIdx.x&31)) a.out[idx]=bf16(y);
            }
            return;
        }
    }
    // No work is dropped, even on the forced-all check.
    for(int j=w;j<(cfg.padded/8)*(P/16);j+=step)commit(d,j,cfg.padded);
}
inline cudaError_t fallback(Config cfg,cudaStream_t s) {return independent_decode<4>(cfg.d,s);}
template<int M,int Segment,bool Compact=true,int Team=128>
cudaError_t run(DecodeInput d,int margin,cudaStream_t s) {
    int n=d.a.n,groups=(n+8*M-1)/(8*M),padded=groups*8*M;
    if (margin<=0 || n<4 || n>256 || n%4 || padded>2*n || d.a.rms_rows!=1 ||
        (d.alignment!=2 && d.alignment!=4 && d.alignment!=8 && d.alignment!=16) ||
        (d.alignment==16 && (d.a.plan.k.step!=D/16 || d.a.plan.k.half))) return cudaErrorInvalidValue;
    return batch_launch<gdp_fused_in_proj_pack_bpanel<M,Segment,Compact,Team>,Team,fallback>(
        Config{d,float(margin)*0x1p-24f,padded},groups*(P/16)/(Team/32),s);
}
} // namespace bcompact
