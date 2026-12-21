#pragma once
// Both projection paths use native E4M3 QMMA. The L1 margin is an
// empirical selector. All flagged pairs use the original ordered sum.
// Logical T64 dictates the gates,
// K8/K16 group widths, segment breaks, and reader/writer reductions.
namespace terminal {
using tier::Launch;
using d4::L4Tile;
using d4::L4Weight;
constexpr int Rows=64;
template<int K> constexpr int N=tier::columns<K>;
struct Codes {uint16_t* digits;uint8_t* exponents;uint8_t* masks;uint8_t* earliest;};
template<int K>
__host__ __device__ inline Codes extra(uint8_t* scratch) {
    constexpr int tiles=K/32*(N<K>/16);
    static_assert(Rows*(5*K+K/32+N<K>/16)+tiles<=Rows*(K==D?D*6:(P-2*D)*2));
    auto digits=reinterpret_cast<uint16_t*>(scratch+Rows*(2*K+K/32));
    auto exp=reinterpret_cast<uint8_t*>(digits+Rows*K);
    auto masks=exp+Rows*K;
    return {digits,exp,masks,masks+Rows*(N<K>/16)};
}
template<int K>
__device__ __forceinline__ void pack(const BF* x,uint8_t* scratch) {
    int row=blockIdx.x;
    auto q=extra<K>(scratch);
    #pragma unroll
    for(int col=threadIdx.x*4;col<K;col+=512) {
        auto src=reinterpret_cast<const RmsVec4*>(x+row*K+col)[0];
        float values[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            int k=col+j,loc=row*K+(k&~31)+(k&7)*4+(k>>3&3);
            auto raw=__bfloat16_as_ushort(src.x[j]);
            unsigned exp=(raw>>7)&255;
            q.digits[loc]=exp ? d4::activation(raw):0;
            q.exponents[loc]=exp ? exp:127;
            values[j]=f32(src.x[j]);
        }
        paired::pack_x<K>(values,scratch,Rows,row,col);
    }
}
__global__ void prepare(Input a) {
    wide_prep<false,false,128>(a,blockIdx.x);
    pack<D>(as_bf(a.reader.normed),a.converted);
}
__global__ void prepare(Launch a) {pack<O>(a.x,a.packed);}
__device__ __forceinline__ bool ambiguous(float x,float bound,float margin) {
    return !isfinite(x)||!isfinite(bound)||tier::clearance(x)<=bound*margin;
}
template<int K>
__device__ __forceinline__ unsigned flag(Launch a,int row,int col,float lo,float hi,
                                           float l1,float h1,float margin) {
    bool take=margin<0 || ambiguous(lo,l1,margin) || ambiguous(hi,h1,margin);
    if(!take) {
        a.output[row*N<K>+col]=bf16(lo);
        a.output[row*N<K>+col+8]=bf16(hi);
    }
    return __ballot_sync(full,take);
}
template<int K>
__global__ void __launch_bounds__(128,2) dense(Launch a,float level,float wk_level=0.f) {
    constexpr int blocks=K/32;
    int warp=blockIdx.x*4+threadIdx.x/32,t=(warp&7)*8,panel=warp/8,col=panel*16;
    int lane=threadIdx.x&31,g=lane/4,base=panel*blocks;
    auto p=q4::setup(a.weights,a.x,K*N<K>,0);
    auto code=extra<K>(a.packed);
    if constexpr(K==D) {
        if(col>=K0 && col<V0) {
            level=wk_level;
            if(level<0.f) {
                // Always compute the ordered key. Populate the sparse metadata
                // without first issuing a redundant center product for the key.
                if(!t) {
                    #pragma unroll 1
                    for(int k=0;k<blocks;++k) {
                        auto w=paired::weights(p.l4,base+k);
                        unsigned active=__ballot_sync(full,w.mask!=0);
                        if(!lane && active)code.earliest[base+k]=uint8_t(__ffs(active)-1);
                    }
                }
                if(lane<8)code.masks[(t+lane)*(N<K>/16)+panel]=255;
                return;
            }
        }
    }
    float4 acc[4]={},abs{};
    #pragma unroll 1
    for(int k=0;k<blocks;++k) {
        auto w=paired::weights(p.l4,base+k);
        // One byte per tile identifies the first physical lane with
        // any exceptional coefficient. Most affected tiles have only one.
        if (!t&&w.exceptional) {
            unsigned bits=__ballot_sync(full,w.mask!=0);
            if(!lane)code.earliest[base+k]=uint8_t(__ffs(bits)-1);
        }
        Fp8Pair b[1]={paired::activation<K>(a.packed,Rows,t+g,k)};
        float4 part[1]={};
        paired::contract<1,K>(part,w,p.l4.meta+(base+k)*16,b,a.x,Rows,t,k);
        auto v=part[0];
        abs.x+=fabsf(v.x);abs.y+=fabsf(v.y);abs.z+=fabsf(v.z);abs.w+=fabsf(v.w);
        float4 here=acc[0];mx_append(here,v);
        acc[0]=acc[1];acc[1]=acc[2];acc[2]=acc[3];acc[3]=here;
    }
    mx_append(acc[0],acc[1]);mx_append(acc[2],acc[3]);mx_append(acc[0],acc[2]);
    auto y=acc[0];
    int row=t+2*(lane&3),c=col+g;
    unsigned even=flag<K>(a,row,c,y.x,y.z,abs.x,abs.z,level);
    unsigned odd=flag<K>(a,row+1,c,y.y,y.w,abs.y,abs.w,level);
    if(lane<8) {
        unsigned b=((lane&1?odd:even)>>(lane>>1))&0x11111111u;
        b=(b|(b>>3))&0x03030303u;b=(b|(b>>6))&0x000f000fu;
        b=(b|(b>>12))&255;
        code.masks[(t+lane)*(N<K>/16)+panel]=uint8_t(b);
    }
}
__device__ __forceinline__ L4Tile select_tile(L4Weight w,const uint8_t* earliest,int tile,int group) {
    using d4::l4_tiny;using d4::l4_digits;
    const unsigned part=threadIdx.x&3,src=group*4+part;
    const unsigned at=tile*32+src;
    uint4 h=w.hi[at];uint2 n=w.lo[at];
    unsigned e=105+(w.meta[tile*16+2*group+(part&1)]&15);
    unsigned a=l4_tiny(h.x),b=l4_tiny(h.y),c=l4_tiny(h.z),d=l4_tiny(h.w);
    unsigned bits=(a>>7)|(b>>6)|(c>>5)|(d>>4),offset=0;
    if(bits) {
        #pragma unroll 1
        for(unsigned i=earliest[tile];i<src;++i) {
            auto h0=w.hi[tile*32+i];
            offset+=__popc((l4_tiny(h0.x)>>7)|(l4_tiny(h0.y)>>6)|(l4_tiny(h0.z)>>5)|(l4_tiny(h0.w)>>4));
        }
    }
    auto x=l4_digits<true>(h.x,__byte_perm(n.x,n.x>>4,0x5140)&0x0f0f0f0fu,a);
    auto y=l4_digits<true>(h.y,__byte_perm(n.x,n.x>>4,0x7362)&0x0f0f0f0fu,b);
    auto z=l4_digits<true>(h.z,__byte_perm(n.y,n.y>>4,0x5140)&0x0f0f0f0fu,c);
    auto q=l4_digits<true>(h.w,__byte_perm(n.y,n.y>>4,0x7362)&0x0f0f0f0fu,d);
    return {{x.x,y.x,z.x,q.x,e},{x.y,y.y,z.y,q.y,e-4},bits,offset,bool(bits)};
}
__device__ __forceinline__ unsigned quartet(unsigned x) {return x?x*0x00010001u+0xe0000020u:0;}
template<int K,bool Half>
__device__ __forceinline__ float2 project(Launch a,Codes code,int col,int row,KPlan plan) {
    using q4dual::aligned_product;using q4dual::shift;
    using grouped::digits::channel_pair;
    int lane=threadIdx.x&31,group=col&7,base=col/16*(K/32);
    auto p=q4::setup(a.weights,a.x,K*N<K>,0);
    float2 v{},total{};int boundary=plan.step/2;
    #pragma unroll 1
    for(int k=0;k<K/32;++k) {
        int tile=base+k;
        auto w=select_tile(p.l4,code.earliest,tile,group);
        auto* tail=p.l4.meta+tile*16;
        int loc=row*K+k*32,g=lane/4;
        uint2 x=reinterpret_cast<const uint2*>(code.digits)[loc/4+g];
        unsigned exp=reinterpret_cast<const unsigned*>(code.exponents)[loc/4+g];
        float4 d0=aligned_product<0>(w,quartet(x.x&65535),exp),d1=aligned_product<1>(w,quartet(x.x>>16),exp);
        float4 d2=aligned_product<2>(w,quartet(x.y&65535),exp),d3=aligned_product<3>(w,quartet(x.y>>16),exp);
        if (w.mask) {
            shift<0>(d0,w,tail);shift<1>(d1,w,tail);
            shift<2>(d2,w,tail);shift<3>(d3,w,tail);
        }
        const BF* src=a.x+loc+2*(lane&3);
        const unsigned ab=pair_bf(src),cd=pair_bf(src+8),ef=pair_bf(src+16),gh=pair_bf(src+24);
        if constexpr(Half) {
            v=channel_pair<false,true>(v,d0,{},ab,0);
            v=channel_pair<false,true>(v,d1,{},cd,0);
            v=channel_pair<false,true>(v,d2,{},ef,0);
            v=channel_pair<false,true>(v,d3,{},gh,0);
        } else {
            v=channel_pair<false,false>(v,d0,d1,ab,cd);
            v=channel_pair<false,false>(v,d2,d3,ef,gh);
        }
        if(k+1==boundary || k+1==K/32) {
            total.x+=v.x;total.y+=v.y;v={};boundary+=plan.step/2;
        }
    }
    return total;
}
template<int K,bool Half,int Panel=256>
__device__ __forceinline__ void group(Launch a,int warp,KPlan plan) {
    constexpr int Words=Panel/64,Groups=N<K>/Panel;
    static_assert(N<K>%Panel==0 && Panel%64==0 && Words<=32);
    static_assert(K0%Panel==0 && V0%Panel==0 && G0%Panel==0);
    int row=warp%Rows,first=warp/Rows;
    if(first>=Groups)return;
    const int lane=threadIdx.x&31,g=lane/4;
    auto code=extra<K>(a.packed);
    auto mask=reinterpret_cast<const unsigned*>(code.masks+row*(N<K>/16));
    unsigned bits=lane<Words?mask[first*Words+lane]:0;
    unsigned active=__ballot_sync(full,bits!=0);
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
        int col=first*Panel+(pair/8)*16+(pair&7);
        float2 v=project<K,Half>(a,code,col,row,plan);
        if(live && !(lane&3)) {
            auto* dst=a.output+row*N<K>+col;
            dst[0]=bf16(v.x);dst[8]=bf16(v.y);
        }
    }
}
constexpr int Qjobs=Rows*(P/256),Gatejobs=Rows/8*7;
template<bool Half>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_d4_tail(Input a) {
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    int warp=blockIdx.x*4+threadIdx.x/32;
    if(warp>=Qjobs) {q4::gates(a,warp-Qjobs);return;}
    int col=(warp/Rows)*256;
    auto plan=col<K0?a.plan.q:col<V0?a.plan.k:col<G0?a.plan.v:a.plan.gate;
    group<D,Half>({a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,Rows},warp,plan);
}
template<bool Half>
__global__ void __launch_bounds__(128,2) project_wo(Launch w,KPlan plan) {
    group<O,Half>(w,blockIdx.x*4+threadIdx.x/32,plan);
}
__global__ void write_final(Output a) {
    __shared__ WideFactors f;
    const int tid=threadIdx.x,row=blockIdx.x;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    __syncthreads();
    for (int col=tid;col<D;col+=blockDim.x)
        write_streams(a,f,row,col,f32(a.update[row*D+col]));
    if (!a.next.read_logit) return;
    __syncthreads();
    if (tid<32) {
        size_t start=size_t(row)*D;
        float ss=mean_segment<false>(a.mixed+start,tid,32);
        normalize_reader(a,start,tid,32,inverse_rms(warp_sum(ss)));
    }
}
inline cudaError_t submit(Input a,int align,float level,float wk_level,cudaStream_t s) {
    Launch w{a.qkv.fp8,static_cast<const BF*>(a.reader.normed),a.converted,a.out,a.n};
    dense<D><<<(P/64)*(Rows/8),128,0,s>>>(w,level,wk_level);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    constexpr int grid=(Qjobs+Gatejobs)/4;
    if(align==2)gdp_fused_in_proj_pack_d4_tail<true><<<grid,128,0,s>>>(a);
    else gdp_fused_in_proj_pack_d4_tail<false><<<grid,128,0,s>>>(a);
    return cudaPeekAtLastError();
}
inline cudaError_t configure(Input a,int align,float level,float wk_level,cudaStream_t s) {
    if(a.n!=Rows||a.rms_rows!=Rows)return cudaErrorInvalidValue;
    prepare<<<Rows,128,0,s>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    return submit(a,align,level,wk_level,s);
}
cudaError_t input(Input a,int align,float level,cudaStream_t s) {
    // Only the two unsegmented W_K schedules carry across all 3072
    // columns. Their empirical margins reflect 384 and 192 updates.
    float shorter=level*.5f;
    float key=align==2 ? 2.f*level : align==16 ? level : shorter;
    return configure(a,align,shorter,key,s);
}
cudaError_t output(Output a,int align,float level,cudaStream_t s) {
    if(a.n!=Rows||a.rms_rows!=Rows)return cudaErrorInvalidValue;
    Launch w{a.wo.fp8,a.x,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D),a.update,a.n};
    prepare<<<Rows,128,0,s>>>(w);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    dense<O><<<(D/64)*(Rows/8),128,0,s>>>(w,level);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    constexpr int grid=Rows*(D/256)/4;
    if(align==2)project_wo<true><<<grid,128,0,s>>>(w,a.plan);
    else project_wo<false><<<grid,128,0,s>>>(w,a.plan);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    write_final<<<Rows,128,0,s>>>(a);
    return cudaPeekAtLastError();
}
} // namespace terminal
