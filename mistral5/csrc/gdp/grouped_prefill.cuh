#pragma once
// Shared prefill launch for a packed set of individually short prompts.
// Offset and alignment metadata retain the standalone K partitions.
namespace grouped {
struct Segments {
    const int* offsets;
    int count,n,alignment,db_alignment;
    int* errors;
    __host__ __device__ int groups() const { return (n+7)/8+count-1; }
};
struct Span { int index,first,end,rows; };

// Segment i starts at virtual octet floor(offset[i]/8)+i. A partial
// octet is fully owned by one prompt. The next prompt's first octet
// follows it, with at most one unused virtual slot between them.
template<bool Octet>
__device__ __forceinline__ Span locate(Segments m,int item) {
    int lo=0,hi=m.count;
    while (hi-lo>1) {
        int mid=(lo+hi)/2;
        int offset=m.offsets[mid];
        int key=Octet ? offset/8+mid:offset;
        if (item>=key) lo=mid;
        else hi=mid;
    }
    const int first=m.offsets[lo], end=m.offsets[lo+1];
    if (first<0 || end>m.n || end<first || end-first<17 || end-first>64 ||
        (!lo && first) || (lo+1==m.count && end!=m.n)) {
        if (!(threadIdx.x&31)) atomicOr(m.errors,HBM5_GDP_BAD_RANGE);
        return {};
    }
    const int t=Octet ? first+8*(item-first/8-lo):item;
    if (t<first || t>=end) return {};
    return {lo,t,end,end-first};
}

namespace digits {
using namespace d4;
struct Operands : q4::Params {const uint8_t* exponents;const uint8_t* mantissa;};
template<bool Half>
__device__ __forceinline__ void aligned_read(Input a,int row) {
    compact_prep<false,false,128>(a,row);
    const auto* x=as_bf(a.reader.normed)+row*D;
    const size_t stride=size_t(a.n)*D;
    bool valid=true;
    #pragma unroll 4
    for (int k=threadIdx.x;k<D;k+=128) {
        unsigned r=__bfloat16_as_ushort(x[k]),e=(r>>7)&255;
        // A validated D4 weight has biased exponent >= 112-34. A
        // single activation >= 75 per K8 or K16 therefore gives peak >=26
        // for every corresponding output, including the initial term.
        {
            unsigned present=__ballot_sync(full,e>=75 && e<255);
            constexpr unsigned target=Half?255:65535;
            const unsigned shift=threadIdx.x&(Half?24:16);
            valid &= (present&(target<<shift))!=0;
        }
        size_t base=size_t(row)*D+(k&~31);
        int digit=(k>>3)&3, g=k&7;
        unsigned q=e?activation(r)*0x00010001u+0xe0000020u:0;
        reinterpret_cast<unsigned*>(a.converted)[base+(digit&1)*16+g*2+(digit>>1)]=q;
        a.converted[4*stride+base+g*4+digit]=uint8_t(e?e:127);
        a.converted[5*stride+base+8*(g>>1)+digit*2+(g&1)]=uint8_t(r&127);
    }
    {
        int normal=__syncthreads_and(valid);
        // A mantissa has seven bits. The high bit of its first byte is
        // spare and the native product reader masks it out unconditionally.
        if (!threadIdx.x && normal) a.converted[5*stride+size_t(row)*D]|=128;
    }
}
__device__ __forceinline__ float coefficient(unsigned mask,unsigned bit,unsigned prefix,const uint8_t* tail) {
    if (!(mask&bit)) return 1.f;
    unsigned rank=prefix+__popc(mask&(bit-1));
    unsigned info=reinterpret_cast<const uint16_t*>(tail)[rank];
    unsigned e=126u-(((info>>4)&15u)|((info>>8)&240u));
    return __uint_as_float(e<<23);
}
template<int Byte>
__device__ __forceinline__ float4 selected(AFrag a,unsigned d,unsigned e) {
    int lane=threadIdx.x&31, g=lane/4;
    bool active=(lane&3)==(g>>1);
    unsigned lo=active && !(g&1) ? d:0,hi=active && (g&1) ? d:0;
    float4 v{};
    constexpr uint16_t zero=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%12}, {%11}, {%13,%12};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.lo0),"r"(a.lo1),"r"(a.hi0),"r"(a.hi1),
          "r"(lo),"r"(hi),"r"(a.scale),"r"(e),"h"(zero),"n"(Byte));
    return v;
}
template<int U>
__device__ __forceinline__ float4 aligned_product(L4Tile a,unsigned value,unsigned exp) {
    constexpr unsigned select=0x4400u+U*0x1111u;
    const AFrag w{__byte_perm(a.hi.lo0,a.lo.lo0,select),__byte_perm(a.hi.lo1,a.lo.lo1,select),
                  __byte_perm(a.hi.hi0,a.lo.hi0,select),__byte_perm(a.hi.hi1,a.lo.hi1,select),
                  a.hi.scale-4};
    return selected<U>(w,value,exp);
}
template<int U>
__device__ __forceinline__ void shift(float4& q,L4Tile a,const uint8_t* tail) {
    constexpr unsigned bit=1u<<(8*U);
    l4_restore(q.x,a.mask,bit,a.offset,tail);
    l4_restore(q.y,a.mask,bit<<2,a.offset,tail);
    l4_restore(q.z,a.mask,bit<<1,a.offset,tail);
    l4_restore(q.w,a.mask,bit<<3,a.offset,tail);
}
// The upper 16 bits of abs(product) contain every bit retained by
// subtracting (activation_mantissa << 16) before exponent extraction.
// Bias each halfword by 0x8000 so zero products stay nonnegative even
// with a nonzero mantissa and there can be no borrow across channels.
__device__ __forceinline__ unsigned biased_pair(float x,float y,unsigned f) {
    const unsigned pair=__byte_perm(__float_as_uint(x),__float_as_uint(y),0x7632);
    return (pair|0x80008000u)-(f&127u)*0x10001u;
}
__device__ __forceinline__ unsigned max_pair(unsigned a,unsigned b) {
    unsigned value;
    asm("max.u16x2 %0, %1, %2;" : "=r"(value) : "r"(a),"r"(b));
    return value;
}
template<bool Normal,bool Half>
__device__ __forceinline__ float grouped_sum(int peak,float carry,float a,float b,float c,float d) {
    if constexpr (!Normal) if (peak<26) {
        const float fix=__uint_as_float((153-peak)<<23);
        carry=q4::renormalize(carry,fix);
        a=q4::renormalize(a,fix); b=q4::renormalize(b,fix);
        c=q4::renormalize(c,fix); d=q4::renormalize(d,fix);
    }
    const int unit=Normal ? peak:max(26,peak);
    const float scale=__uint_as_float((279-unit)<<23);
    int s=q4::scaled_term(a,scale)+q4::scaled_term(b,scale);
    if constexpr (!Half) s+=q4::scaled_term(c,scale)+q4::scaled_term(d,scale);
    s+=__shfl_xor_sync(full,s,2,4);
    const int peer=__shfl_xor_sync(full,s,1,4);
    float v;
    if constexpr (Half) v=__int2float_rz(s+peer+q4::scaled_term(carry,scale));
    else v=__ll2float_rz(static_cast<long long>(s)+peer+q4::scaled_term(carry,scale));
    if constexpr (!Normal) if (peak<26)
        return (v*0x1p-26f)*__uint_as_float((peak+1)<<23);
    return __fmul_rn(v,__uint_as_float((peak-25)<<23));
}
template<bool Normal,bool Half>
__device__ __forceinline__ float2 channel_pair(float2 initial,float4 first,float4 second,
                                               unsigned ab,unsigned cd) {
    const unsigned p=biased_pair(first.x,first.z,ab);
    const unsigned q=biased_pair(first.y,first.w,ab>>16);
    const unsigned r=biased_pair(second.x,second.z,cd);
    const unsigned s=biased_pair(second.y,second.w,cd>>16);
    const unsigned carry=biased_pair(initial.x,initial.y,0);
    unsigned peak;
    if constexpr (Half) peak=__vimax3_u16x2(p,q,carry);
    else peak=__vimax3_u16x2(__vimax3_u16x2(p,q,r),s,carry);
    peak=max_pair(peak,__shfl_xor_sync(full,peak,2,4));
    peak=max_pair(peak,__shfl_xor_sync(full,peak,1,4));
    return {grouped_sum<Normal,Half>((peak>>7)&255,initial.x,first.x,first.y,second.x,second.y),
            grouped_sum<Normal,Half>((peak>>23)&255,initial.y,first.z,first.w,second.z,second.w)};
}
__device__ __forceinline__ void multiply(float4& v,float4 scale) {
    v.x*=scale.x;v.y*=scale.y;v.z*=scale.z;v.w*=scale.w;
}
template<int Rows,bool Half,bool Normal>
__device__ __forceinline__ void project(Operands a,int col,int t,int n,float2 (&total)[Rows],int step) {
    float2 v[Rows]={};
    int boundary=step/2;
    const int lane=threadIdx.x&31;
    #pragma unroll 1
    for (int j=0;j<D/32;++j) {
        unsigned index=(col/16)*(D/32)+j;
        auto w=l4_tile<true>(a.l4,index);
        auto* tail=a.l4.meta+index*16;
        float4 correction[4];
        if (w.mask) {
            #pragma unroll
            for (int m=0;m<4;++m) {
                const unsigned bit=1u<<(m*8);
                correction[m]={coefficient(w.mask,bit,w.offset,tail),
                               coefficient(w.mask,bit<<2,w.offset,tail),
                               coefficient(w.mask,bit<<1,w.offset,tail),
                               coefficient(w.mask,bit<<3,w.offset,tail)};
            }
        }
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            int base=min(t+i,n-1)*D+j*32;
            int g=lane/4;
            uint2 even=a.codes[base/2+g];
            uint2 odd=a.codes[base/2+8+g];
            uint2 m=reinterpret_cast<const uint2*>(a.mantissa)[base/8+(lane&3)];
            unsigned exp=reinterpret_cast<const unsigned*>(a.exponents)[base/4+g];
            float4 d0=aligned_product<0>(w,even.x,exp),d1=aligned_product<1>(w,odd.x,exp);
            float4 d2=aligned_product<2>(w,even.y,exp),d3=aligned_product<3>(w,odd.y,exp);
            if (w.mask) {
                multiply(d0,correction[0]);multiply(d1,correction[1]);
                multiply(d2,correction[2]);multiply(d3,correction[3]);
            }
            const unsigned a0=__byte_perm(m.x,0,0x4140), a1=__byte_perm(m.x,0,0x4342);
            const unsigned a2=__byte_perm(m.y,0,0x4140), a3=__byte_perm(m.y,0,0x4342);
            if constexpr (Half) {
                v[i]=channel_pair<Normal,true>(v[i],d0,{},a0,0);
                v[i]=channel_pair<Normal,true>(v[i],d1,{},a1,0);
                v[i]=channel_pair<Normal,true>(v[i],d2,{},a2,0);
                v[i]=channel_pair<Normal,true>(v[i],d3,{},a3,0);
            } else {
                v[i]=channel_pair<Normal,false>(v[i],d0,d1,a0,a1);
                v[i]=channel_pair<Normal,false>(v[i],d2,d3,a2,a3);
            }
        }
        if (j+1==boundary || j+1==D/32) {
            #pragma unroll
            for (int i=0;i<Rows;++i) {
                total[i].x+=v[i].x;
                total[i].y+=v[i].y;
                v[i]={};
            }
            boundary+=step/2;
        }
    }
}
template<bool Half>
__global__ void __launch_bounds__(128) prepare_window(Input a) {
    aligned_read<Half>(a,blockIdx.x);
}
} // namespace digits
struct Read {Input a;Segments m;bool prepared=false;};
template<bool D4,bool Half,int Rows>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_grouped(Read w) {
    const auto& a=w.a;
    const auto m=w.m;
    if (!w.prepared) {
        // All validated prompts use 32 logical lanes for each mean.
        for (int r=blockIdx.x;r<a.n;r+=gridDim.x) {
            if constexpr (D4) digits::aligned_read<Half>(a,r);
            else compact_prep<false,false,128>(a,r);
        }
        cooperative_groups::this_grid().sync();
    }
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    constexpr int panels=D4 ? 8/Rows:1;
    const int g=m.groups(),count=panels*g*(P/16);
    const BF* x=as_bf(a.reader.normed);
    const int lane=threadIdx.x&31;
    for (int id=4*blockIdx.x+threadIdx.x/32;id<count+7*g;id+=gridDim.x*4) {
        const bool db=id>=count;
        if constexpr (D4) if (!db) {
            const auto span=locate<true>(m,(id/panels)%g);
            const int t=span.first+(id%panels)*Rows;
            if (!span.rows || t>=span.end) continue;
            const int col=id/(g*panels)*16;
            const auto plan=partition(span.rows,m.alignment,m.db_alignment);
            const auto block=col<K0?plan.q:col<V0?plan.k:col<G0?plan.v:plan.gate;
            const auto base=q4::setup(a.qkv.fp8,x,P*D,m.alignment,a.converted);
            const auto* e=a.converted+size_t(a.n)*D*4;
            digits::Operands p{base,e,e+size_t(a.n)*D};
            bool normal=true;
            #pragma unroll
            for (int i=0;i<Rows;++i) normal &= bool(p.mantissa[min(t+i,span.end-1)*D]&128);
            float2 out[Rows]={};
            if (normal) digits::project<Rows,Half,true>(p,col,t,span.end,out,block.step);
            else digits::project<Rows,Half,false>(p,col,t,span.end,out,block.step);
            #pragma unroll
            for (int i=0;i<Rows;++i) if ((lane&3)==i && t+i<span.end) {
                auto* dst=a.out+size_t(t+i)*P+col+lane/4;
                dst[0]=bf16(out[i].x);dst[8]=bf16(out[i].y);
            }
            continue;
        }
        const int item=db?id-count:id;
        const auto span=locate<true>(m,item%g);
        if (!span.rows) continue;
        const auto plan=partition(span.rows,m.alignment,m.db_alignment);
        int col=(item/g)*16;
        float4 sum{};
        bool tail=false;
        if (db) {
            if (col>=32) col-=8;
            tail=col==16 || col==88;
            sum=(plan.pair_decay && col<24)
                ? gate_partition<true>(x,a.db,span.end,span.first,col,tail)
                : gate_partition<false>(x,a.db,span.end,span.first,col,tail);
        } else if constexpr (!D4) {
            const auto block=col<K0?plan.q:col<V0?plan.k:col<G0?plan.v:plan.gate;
            sum=partition_tile<D>(x,a.qkv,span.end,span.first,col,block);
        }
        const int r=span.first+2*(lane&3),stride=db?Gates:P;
        if (r<span.end) {
            auto* dst=(db?a.logits:a.out)+size_t(r)*stride+col+lane/4;
            dst[0]=bf16(sum.x);
            if (!tail) dst[8]=bf16(sum.z);
            if (r+1<span.end) {
                dst[stride]=bf16(sum.y);
                if (!tail) dst[stride+8]=bf16(sum.w);
            }
        }
    }
}
template<bool D4,bool Half,int Rows>
cudaError_t ordinary(Read w,cudaStream_t s) {
    if constexpr (D4) digits::prepare_window<Half><<<w.a.n,128,0,s>>>(w.a);
    else gdp_read_input<false><<<w.a.n,Threads,0,s>>>(w.a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    const int g=w.m.groups();
    const int tasks=(D4?(8/Rows)*g:g)*(P/16)+7*g;
    w.prepared=true;
    gdp_fused_in_proj_pack_grouped<D4,Half,Rows><<<(tasks+3)/4,128,0,s>>>(w);
    return cudaGetLastError();
}
template<bool D4,bool Half,int Rows>
cudaError_t schedule(Read w,cudaStream_t s) {
    const int g=w.m.groups();
    const int tasks=(D4?(8/Rows)*g:g)*(P/16)+7*g;
    return batch_launch<gdp_fused_in_proj_pack_grouped<D4,Half,Rows>,128,ordinary<D4,Half,Rows>>(
        w,(tasks+3)/4,s);
}

template<bool D4>
cudaError_t input(Read w,cudaStream_t s) {
    if constexpr (!D4) return schedule<false,false,8>(w,s);
    if (w.m.alignment==2) return schedule<true,true,2>(w,s);
    return schedule<true,false,2>(w,s);
}

template<bool D4>
__global__ void __launch_bounds__(D4?128:256,2) gdp_wo_wide_write_grouped(Output a,Segments m) {
    constexpr int warps=D4?4:8, tiles=OutTiles/warps;
    const int tid=threadIdx.x,lane=tid&31;
    const int count=D4?a.n:m.groups();
    const auto span=locate<!D4>(m,blockIdx.x%count);
    if (!span.rows) return;
    const int t=span.first,col=(int(blockIdx.x)/count*warps+tid/32)*16;
    const auto plan=partition_wo(span.rows,m.alignment);
    __shared__ WideFactors factors;
    if (tid<3) {
        factors.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        factors.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) factors.read[tid]=read_weight(a.next,tid);
    }
    if constexpr (D4) {
        const auto p=q4::setup(a.wo.fp8,a.x,D*O,m.alignment);
        const auto v=q4::segment<O>(p,col,t,plan);
        __syncthreads();
        if (!(lane&3)) {
            write_streams(a,factors,t,col+lane/4,v.x);
            write_streams(a,factors,t,col+lane/4+8,v.y);
        }
    } else {
        const auto v=partition_tile<O>(a.x,a.wo,span.end,t,col,plan);
        __syncthreads();
        int r=t+2*(lane&3),c=col+lane/4;
        if (r<span.end) {
            write_streams(a,factors,r,c,v.x);
            write_streams(a,factors,r,c+8,v.z);
            if (r+1<span.end) {
                write_streams(a,factors,r+1,c,v.y);
                write_streams(a,factors,r+1,c+8,v.w);
            }
        }
    }
    if (!a.next.read_logit) return;
    const int first=D4 ? (t&~7):t;
    const int last_row=min(first+8,D4?a.n:span.end);
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> counter(a.tickets[first/8]);
        if constexpr (D4) {
            last=counter.fetch_add(1,cuda::memory_order_acq_rel)==unsigned((last_row-first)*tiles-1);
        } else {
            // At most two prompts can begin a tile in a physical octet.
            // Such prompts are consecutive because every length is >=17.
            // Two disjoint byte counters share the existing ticket.
            const int shift=8*(span.index&1);
            const unsigned prior=counter.fetch_add(1u<<shift,cuda::memory_order_acq_rel);
            last=((prior>>shift)&255u)==tiles-1;
        }
    }
    __syncthreads();
    if (!last) return;
    for (int r=first+tid/32;r<last_row;r+=warps) {
        const size_t start=size_t(r)*D;
        float ss=mean_segment<false>(a.mixed+start,lane,32);
        normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
    }
}
cudaError_t output(Output a,Segments m,cudaStream_t s) {
    gdp_wo_wide_write_grouped<false><<<(OutTiles/8)*m.groups(),256,0,s>>>(a,m);
    return cudaGetLastError();
}
} // namespace grouped
