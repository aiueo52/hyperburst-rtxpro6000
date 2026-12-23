#pragma once
namespace q4 {
using namespace d4;
// Four native E4M3 QMMA groups generate the K32 block. Accumulation
// follows each independent token's logical 16 or 32 stripes.
__device__ __forceinline__ float2 two_finish(float4 a,float4 b,bool serial) {
    if (serial) {
        float2 pair{};
        #pragma unroll
        for (int i=0;i<2;++i) {
            const float4 v=i ? b:a;
            #pragma unroll
            for (int j=0;j<4;++j) {
                pair.x+=__shfl_sync(full,v.x,j,4); pair.y+=__shfl_sync(full,v.z,j,4);
                pair.x+=__shfl_sync(full,v.y,j,4); pair.y+=__shfl_sync(full,v.w,j,4);
            }
        }
        return pair;
    }
    auto v=a;
    mx_append(v,b);
    #pragma unroll
    for (int d=2;d;d/=2) {
        v.x+=__shfl_xor_sync(full,v.x,d,4);v.y+=__shfl_xor_sync(full,v.y,d,4);
        v.z+=__shfl_xor_sync(full,v.z,d,4);v.w+=__shfl_xor_sync(full,v.w,d,4);
    }
    return make_float2(v.x+v.y,v.z+v.w);
}
// Exact dyadic reduction of native E4M3 two-digit QMMA products.
// A product normalizes by one iff its normalized mantissa falls below
// the activation mantissa. Subtract the latter to recover the raw
// exponent sum without unpacking or multiplying any weight again.
__device__ __forceinline__ int product_exponent(float product,unsigned activation) {
    return __float_as_int(fabsf(product))-int((activation&127u)<<16);
}
// Products are generated exactly by a native QMMA. Scaling by a power
// of two is exact over every nonzero term that survives truncation, and
// a product contributes less than 2^27 signed units. Each eight-term
// partial consequently fits int32, even if every term has the same sign.
__device__ __forceinline__ int scaled_term(float q,float scale) {
    return __float2int_rz(__fmul_rn(q,scale));
}
// The original bit-shift rule gives zero to biased-exponent zero.
__device__ __forceinline__ float renormalize(float x,float scale) {
    float z;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(scale));
    return z;
}
template<bool Short>
__device__ __forceinline__ float fold_products(float initial,float x,float y,float z,float w,
                                             unsigned ab,unsigned cd) {
    int peak=max(product_exponent(x,ab),product_exponent(y,ab>>16));
    if constexpr (!Short)
        peak=max(peak,max(product_exponent(z,cd),product_exponent(w,cd>>16)));
    peak=max(peak,__float_as_int(fabsf(initial)))>>23;
    peak=max(peak,__shfl_xor_sync(full,peak,2,4));
    peak=max(peak,__shfl_xor_sync(full,peak,1,4));
    // e >= 26 uses just one multiplication. For smaller e, renormalize
    // all terms together and undo this additional shift on the result.
    const int unit=max(peak,26);
    if (peak<26) {
        const float fix=__uint_as_float((153-peak)<<23);
        initial=renormalize(initial,fix);
        x=renormalize(x,fix);y=renormalize(y,fix);
        if constexpr (!Short) {z=renormalize(z,fix);w=renormalize(w,fix);}
    }
    const float scale=__uint_as_float((279-unit)<<23);
    int s=scaled_term(x,scale)+scaled_term(y,scale);
    if constexpr (!Short) s+=scaled_term(z,scale)+scaled_term(w,scale);
    s+=__shfl_xor_sync(full,s,2,4);
    const int peer=__shfl_xor_sync(full,s,1,4);
    const int carry=scaled_term(initial,scale);
    float v;
    if constexpr (Short) v=__int2float_rz(s+peer+carry);
    else v=__ll2float_rz(static_cast<long long>(s)+peer+carry);
    if (peak<26) return (v*0x1p-26f)*__uint_as_float((peak+1)<<23);
    return __fmul_rn(v,__uint_as_float((peak-25)<<23));
}
struct Params {
    L4Weight l4;
    const BF* x;
    int align;
    const uint2* codes;
};
__device__ __forceinline__ Params setup(Hbm5Fp8W p,const BF* x,int count,int align,const uint8_t* converted=nullptr) {
    auto* data=const_cast<uint8_t*>(p.data);
    return {{reinterpret_cast<uint4*>(data),reinterpret_cast<uint2*>(data+count),
             reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(p.scale))},x,align,reinterpret_cast<const uint2*>(converted)};
}
template<int Width,bool Half>
__device__ __forceinline__ float2 stripes(Params a,int col,int t) {
    constexpr int Rows=1;
    float4 sums[Rows][2]={};
    const int span=Half && a.align==2 ? (Width==D && col>=K0 && col<V0 ? 8:16) : Width/32;
    #pragma unroll 1
    for (int begin=0;begin<Width/32;begin+=span) {
        float4 acc[Rows][4]={};
        #pragma unroll 1
        for (int j=begin;j<begin+span;++j) {
            unsigned index=(col/16)*(Width/32)+j;
            auto w=l4_tile<true>(a.l4,index);
            auto* tail=a.l4.meta+index*16;
            #pragma unroll
            for (int i=0;i<Rows;++i) {
                auto* row=a.x+size_t(t+i)*Width+j*32;
                uint2 codes{};
                if constexpr (Width==D) codes=a.codes[size_t(t+i)*(D/4)+j*8+((threadIdx.x&31)>>2)];
                mx_append(acc[i][0],l4_stripe<0,Width==D>(w,tail,row,codes));
                mx_append(acc[i][1],l4_stripe<1,Width==D>(w,tail,row,codes));
                mx_append(acc[i][Half ? 0:2],l4_stripe<2,Width==D>(w,tail,row,codes));
                mx_append(acc[i][Half ? 1:3],l4_stripe<3,Width==D>(w,tail,row,codes));
            }
        }
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            if constexpr (!Half) {mx_append(acc[i][0],acc[i][2]);mx_append(acc[i][1],acc[i][3]);}
            mx_append(sums[i][0],acc[i][0]);mx_append(sums[i][1],acc[i][1]);
        }
    }
    return two_finish(sums[0][0],sums[0][1],a.align==2);
}
// Prefill folds each independent contiguous segment before its terminal
// FP32 sum. Tiny weights are restored on each ordered QMMA fragment.
template<int Width>
__device__ __forceinline__ float2 segment(Params a,int col,int t,KPlan plan) {
    float2 total{},v{};
    int end=plan.step/2;
    #pragma unroll 1
    for (int j=0;j<Width/32;++j) {
        unsigned index=(col/16)*(Width/32)+j;
        auto w=l4_tile<true>(a.l4,index);
        auto* tail=a.l4.meta+index*16;
        auto* row=a.x+size_t(t)*Width+j*32;
        uint2 codes{};
        if constexpr (Width==D) codes=a.codes[size_t(t)*(D/4)+j*8+((threadIdx.x&31)>>2)];
        float4 d0=l4_stripe<0,Width==D>(w,tail,row,codes), d1=l4_stripe<1,Width==D>(w,tail,row,codes);
        float4 d2=l4_stripe<2,Width==D>(w,tail,row,codes), d3=l4_stripe<3,Width==D>(w,tail,row,codes);
        const int p=(threadIdx.x&3)*2;
        const unsigned a0=pair_bf(row+p), a1=pair_bf(row+p+8);
        const unsigned a2=pair_bf(row+p+16), a3=pair_bf(row+p+24);
        if (plan.half) {
            v.x=fold_products<true>(v.x,d0.x,d0.y,0,0,a0,0);
            v.y=fold_products<true>(v.y,d0.z,d0.w,0,0,a0,0);
            v.x=fold_products<true>(v.x,d1.x,d1.y,0,0,a1,0);
            v.y=fold_products<true>(v.y,d1.z,d1.w,0,0,a1,0);
            v.x=fold_products<true>(v.x,d2.x,d2.y,0,0,a2,0);
            v.y=fold_products<true>(v.y,d2.z,d2.w,0,0,a2,0);
            v.x=fold_products<true>(v.x,d3.x,d3.y,0,0,a3,0);
            v.y=fold_products<true>(v.y,d3.z,d3.w,0,0,a3,0);
        } else {
            v.x=fold_products<false>(v.x,d0.x,d0.y,d1.x,d1.y,a0,a1);
            v.y=fold_products<false>(v.y,d0.z,d0.w,d1.z,d1.w,a0,a1);
            v.x=fold_products<false>(v.x,d2.x,d2.y,d3.x,d3.y,a2,a3);
            v.y=fold_products<false>(v.y,d2.z,d2.w,d3.z,d3.w,a2,a3);
        }
        if (j+1==end || j+1==Width/32) {
            total.x+=v.x; total.y+=v.y;
            v={};end+=plan.step/2;
        }
    }
    return total;
}

template<int Width>
__device__ __forceinline__ float2 product(Params a,int col,int t,int rms_rows,KPlan plan) {
    if (rms_rows!=1 || (Width==D && a.align==16 && col>=K0 && col<V0))
        return segment<Width>(a,col,t,plan);
    if (a.align==2 || (Width==D && a.align==16 && col>=G0))
        return stripes<Width,true>(a,col,t);
    return stripes<Width,false>(a,col,t);
}
__device__ __forceinline__ void gates(const Input& a,int task) {
    if (a.rms_rows==1) {
        ordered_gate<1>(a,task/Gates,task%Gates);
        return;
    }
    const bool calibrated=a.n>16 && a.n<=64;
    const int tiles=calibrated ? 7:6;
    int t=task/tiles*8,col=task%tiles*16;
    float4 v{};
    bool short_tile=false;
    const auto* row=as_bf(a.reader.normed);
    if (calibrated) {
        if (col>=32) col-=8;
        short_tile=col==16 || col==88;
        v=a.plan.pair_decay && col<24
            ? gate_partition<true>(row,a.db,a.n,t,col,short_tile)
            : gate_partition<false>(row,a.db,a.n,t,col,short_tile);
    } else v=partition_bf<D,false>(row,a.db,a.n,t,col,a.plan.q);
    const int r=t+2*(threadIdx.x&3);
    if (r<a.n) {
        auto* out=a.logits+size_t(r)*Gates+col+(threadIdx.x&31)/4;
        out[0]=bf16(v.x);
        if (!short_tile) out[8]=bf16(v.z);
        if (r+1<a.n) {
            out[Gates]=bf16(v.y);
            if (!short_tile) out[Gates+8]=bf16(v.w);
        }
    }
}
struct Launch {Input a; int align,warp_count;bool prepared=false;};
__global__ void __launch_bounds__(128,4) gdp_fused_in_proj_pack_d4(Launch args) {
    const auto& a=args.a;
    if (!args.prepared) {
        for (int r=blockIdx.x;r<a.n;r+=gridDim.x) compact_prep<false,false,128,true>(a,r);
        cooperative_groups::this_grid().sync();
    }
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const auto p=setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,args.align,a.converted);
    const int count=a.n*(P/16);
    for (int task=4*blockIdx.x+threadIdx.x/32;task<args.warp_count;task+=4*gridDim.x) {
        if (task>=count) {gates(a,task-count);continue;}
        int t=task%a.n,col=task/a.n*16;
        auto plan=col<K0 ? a.plan.q : col<V0 ? a.plan.k : col<G0 ? a.plan.v : a.plan.gate;
        auto v=product<D>(p,col,t,a.rms_rows,plan);
        if (!(threadIdx.x&3)) {
            auto* out=a.out+size_t(t)*P+col+(threadIdx.x&31)/4;
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}
__global__ void __launch_bounds__(128,4) d4_ready_inputs(Input a) {compact_prep<false,false,128,true>(a,blockIdx.x);}
cudaError_t ordinary(Launch args,cudaStream_t s) {
    d4_ready_inputs<<<args.a.n,128,0,s>>>(args.a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    args.prepared=true;
    gdp_fused_in_proj_pack_d4<<<(args.warp_count+3)/4,128,0,s>>>(args);
    return cudaGetLastError();
}

__global__ void __launch_bounds__(128,1) gdp_wo_wide_write_d4(Output a,int alignment) {
    constexpr int tiles=OutTiles/4;
    __shared__ WideFactors f;
    const int tid=threadIdx.x, lane=tid&31;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    const auto p=setup(a.wo.fp8,a.x,D*O,alignment);
    int t=blockIdx.x%a.n,col=(blockIdx.x/a.n*4+tid/32)*16;
    auto v=product<O>(p,col,t,a.rms_rows,a.plan);
    __syncthreads();
    if (!(lane&3)) {
        write_streams(a,f,t,col+lane/4,v.x);
        write_streams(a,f,t,col+lane/4+8,v.y);
    }
    if (!a.next.read_logit) return;
    __shared__ int last;
    int first=t&~7,live=min(8,a.n-first);
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
        last=done.fetch_add(1u,cuda::memory_order_acq_rel)==unsigned(live*tiles-1);
    }
    __syncthreads();
    if (!last) return;
    if (a.rms_rows==1 || a.rms_rows>=16) {
        #pragma unroll 1
        for (int r=first+tid/32;r<first+live;r+=4) {
            size_t start=size_t(r)*D;
            float ss=a.rms_rows==1 ? row_warp_512(a.mixed+start,lane)
                                   : mean_segment<false>(a.mixed+start,lane,32);
            normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
        }
    } else {
        #pragma unroll 1
        for (int r=first;r<first+live;++r) {
            size_t start=size_t(r)*D;
            float inv=read_scale<false,128>(a.mixed+start,a.rms_rows);
            normalize_reader(a,start,tid,128,inv);
        }
    }
}
} // namespace q4

cudaError_t d4_input(Input a,int alignment,cudaStream_t s) {
    if (a.rms_rows!=1 && (a.n<=16 || a.n>64)) {
        KPlan plan(a.n<=16 ? 768:D);
        a.plan={plan,plan,plan,plan,false};
    }
    const int gates=a.rms_rows==1 ? a.n*Gates : ((a.n+7)/8)*(a.n>16&&a.n<=64 ? 7:6);
    q4::Launch args{a,alignment,a.n*(P/16)+gates};
    return batch_launch<q4::gdp_fused_in_proj_pack_d4,128,q4::ordinary>(
            args,(args.warp_count+3)/4,s);
}

cudaError_t d4_output(Output a,int alignment,cudaStream_t s) {
    if (a.rms_rows!=1 && (a.n<=16 || a.n>64)) a.plan=KPlan(a.n<=16 ? 192:768);
    q4::gdp_wo_wide_write_d4<<<(OutTiles/4)*a.n,128,0,s>>>(a,alignment);
    return cudaGetLastError();
}
