#pragma once
// Production decode projection. Weight scales are fitted per output and K32.
// Prepare both E4M3 activation fragments once per reader and share them
// across all 1152 WQ output tiles. Each output uses its own K32 multiplier.
namespace fine32 {
using single_fp8::Read;

template<int Width>
__device__ __forceinline__ void activation(const float* x,uint8_t* dst,int rows,int row,int col) {
    float peak=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    #pragma unroll
    for (int d=4;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,d,8));
    // The lower fragment's tensor-core scale is 1/16 of the high one's.
    const unsigned e=max(5u,ue8m0(peak));
    const float inv=inv_ue8m0(e);
    const unsigned a=split_fp8(x[0],x[1],inv), b=split_fp8(x[2],x[3],inv);
    const unsigned hi=__byte_perm(a,b,0x5410),lo=__byte_perm(a,b,0x7632);
    const unsigned hi2=__shfl_xor_sync(full,hi,4,8),lo2=__shfl_xor_sync(full,lo,4,8);
    const int i=col/32*rows+row;
    if (!(col&16)) reinterpret_cast<uint4*>(dst)[i*4+(col&15)/4]=make_uint4(hi,hi2,lo,lo2);
    if (!(col&31)) dst[2*rows*Width+i]=uint8_t(e);
}

// One CTA per reader. The two RMS reductions are independent. Keep the BF16
// shortcut for the MoE and the original BF16 gate input intact in both modes.
__device__ __forceinline__ void reader(const Input& a,int unit) {
    constexpr int Team=128, Vectors=D/(4*Team);
    const int tid=threadIdx.x,row=unit%a.n;
    const bool second=unit>=a.n;
    const Hbm5WideRead r=second?a.shortcut:a.reader;
    if (!second && !(row&7) && !tid) a.tickets[row/8]=0;
    float factor[3];
    #pragma unroll
    for(int i=0;i<3;++i) factor[i]=read_weight(r,i);
    const auto* streams=reinterpret_cast<const RmsVec4*>(a.streams)+row*(3*D/4);
    RmsVec4 values[Vectors];
    #pragma unroll
    for(int j=0;j<Vectors;++j) {
        int col=j*Team+tid;
        float x[4]={};
        #pragma unroll
        for(int i=0;i<3;++i) {
            RmsVec4 v=streams[i*(D/4)+col];
            #pragma unroll
            for(int c=0;c<4;++c)x[c]=__fmaf_rn(factor[i],f32(v.x[c]),x[c]);
        }
        #pragma unroll
        for(int c=0;c<4;++c)values[j].x[c]=bf16(x[c]);
    }
    const float inv=single_fp8::inv512<Team>(values);
    #pragma unroll
    for(int j=0;j<Vectors;++j) {
        const int col=j*Team+tid,idx=row*(D/4)+col;
        const auto gamma=reinterpret_cast<const RmsVec4*>(r.norm)[col];
        RmsVec4 out;
        float x[4];
        #pragma unroll
        for(int c=0;c<4;++c) {
            out.x[c]=bf16(f32(values[j].x[c])*inv*f32(gamma.x[c]));
            x[c]=f32(out.x[c]);
        }
        if(r.normed)reinterpret_cast<RmsVec4*>(r.normed)[idx]=out;
        if(r.data)quant4(x[0],x[1],x[2],x[3],r.data,r.scale,idx*4);
        if(!second)activation<D>(x,a.converted,a.n,row,col*4);
    }
}

template<int M,bool MX,bool Four=false>
__device__ __forceinline__ void products(Hbm5Fp8W w,const uint8_t* packed,
        int rows,int t,int tile,float4 (&result)[M]) {
    constexpr int Width=D,Split=4,Span=Width/(32*Split);
    // The short WQ loop keeps each fragment live for one K32 step.
    constexpr int Unroll=MX?4:1;
    static_assert(Width%(32*Split)==0);
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int begin=(threadIdx.x/32)*Span;
    const auto* x=reinterpret_cast<const uint4*>(packed);
    const auto* exp=packed+2*rows*Width;
    const auto* scales=reinterpret_cast<const __half2*>(w.scale);
    #pragma unroll Unroll
    for(int i=0;i<Span;++i) {
        const int k=begin+i,idx=tile*(Width/32)+k;
        const auto* data=w.data+idx*512;
        const uint4 u=Four?uint4{}:reinterpret_cast<const uint4*>(data)[lane];
        float2 s;
        const unsigned se=Four?0:fine_k32_scale(scales[idx*8+g],p,s);
        AFrag high;
        if constexpr(Four)high=e2m1_fragment(w,idx,lane);else high={u.x,u.y,u.z,u.w,se};
        #pragma unroll
        for (int m=0;m<M;++m) {
            const int row=t+8*m+g,at=k*rows+min(row,rows-1);
            const uint4 b=x[at*4+p];
            const unsigned e=exp[at];
            const BFrag hi{b.x,b.y,e},lo{b.z,b.w,e-4u};
            if constexpr (MX) {
                // Power-of-two scales have unit mantissas. Both activation
                // fragments accumulate directly on the tensor cores.
                mx_mma<Four>(result[m],high,hi);
                mx_mma<Four>(result[m],high,lo);
            } else {
                float4 v{};
                mx_mma<false>(v,high,hi);
                mx_mma<false>(v,high,lo);
                auto& a=result[m];
                a.x=__fmaf_rn(v.x,s.x,a.x);
                a.y=__fmaf_rn(v.y,s.x,a.y);
                a.z=__fmaf_rn(v.z,s.y,a.z);
                a.w=__fmaf_rn(v.w,s.y,a.w);
            }
        }
    }
    reduce_tiles<Split>(result);
}

template<int M,bool MX,bool Four=false,bool All=false>
__global__ void __launch_bounds__(128,7) gdp_fused_in_proj_pack_single_fine(Read task) {
    const auto& a=task.a;
    if (!task.prepared) {
        const int count=a.shortcut.read_logit?2*a.n:a.n;
        for(int unit=blockIdx.x;unit<count;unit+=gridDim.x) reader(a,unit);
        cooperative_groups::this_grid().sync();
    }
    if(task.prepared)cudaGridDependencySynchronize();
    if(a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int panels=(a.n+8*M-1)/(8*M);
    for (int job=blockIdx.x;job<task.work;job+=gridDim.x) {
        if(job<task.tiles) {
            const int tile=job/panels,t=(job%panels)*(8*M);
            float4 acc[M]={};
            if constexpr(Four) {
                if constexpr(All)
                    products<M,true,true>(a.qkv.fp8,a.converted,a.n,t,tile,acc);
                else if(tile<D/16)products<M,true,false>(a.qkv.fp8,a.converted,a.n,t,tile,acc);
                else{
                    auto w=a.qkv.fp8;
                    w.data+=D*D;
                    w.scale+=D*D/32;
                    products<M,true,true>(w,a.converted,a.n,t,tile-D/16,acc);
                }
            }else
            products<M,MX,Four>(a.qkv.fp8,a.converted,a.n,t,tile,acc);
            if(threadIdx.x<32) emit_batch<M,1>(acc,a.out,P,a.n,t,tile);
        } else {
            const int id=4*(job-task.tiles)+threadIdx.x/32;
            ordered_gate<4>(a,id/Gates*4,id%Gates);
        }
    }
}
// Two adjacent tiles share both components of each activation. Keep
// identical K partitions, tensor operations and reduction order per output.
template<bool Four>
__device__ __forceinline__ void pair_products(Hbm5Fp8W w,const uint8_t* x,int tile,float4 (&acc)[2]) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    constexpr int span=D/128;
    #pragma unroll 2
    for(int i=0;i<span;++i) {
        int k=(threadIdx.x/32)*span+i;
        auto b=reinterpret_cast<const uint4*>(x)[(k*8+g)*4+p];
        unsigned e=x[16*D+k*8+g];
        #pragma unroll
        for(int h=0;h<2;++h) {
            int idx=(tile+h)*(D/32)+k;
            AFrag a;
            if constexpr(Four)a=e2m1_fragment(w,idx,lane);
            else {
                auto u=reinterpret_cast<const uint4*>(w.data)[idx*32+lane];
                float2 unused;
                auto se=fine_k32_scale(reinterpret_cast<const __half2*>(w.scale)[idx*8+g],p,unused);
                a={u.x,u.y,u.z,u.w,se};
            }
            mx_mma<Four>(acc[h],a,BFrag{b.x,b.y,e});
            mx_mma<Four>(acc[h],a,BFrag{b.z,b.w,e-4u});
        }
    }
    reduce_tiles<4>(acc);
}
template<bool All>
__global__ void __launch_bounds__(128,5) gdp_fused_in_proj_pack_single_fine_pair(Read task) {
    cudaGridDependencySynchronize();
    const auto& a=task.a;
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    int tile=2*blockIdx.x;
    if(tile>=task.tiles) {
        int id=4*(blockIdx.x-task.tiles/2)+threadIdx.x/32;
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    float4 acc[2]={};
    auto w=a.qkv.fp8;
    if constexpr(All)pair_products<true>(w,a.converted,tile,acc);
    else if(tile<D/16)pair_products<false>(w,a.converted,tile,acc);
    else {
        w.data+=D*D;
        w.scale+=D*D/32;
        pair_products<true>(w,a.converted,tile-D/16,acc);
    }
    if(threadIdx.x<32) {
        float4 lo[1]={acc[0]},hi[1]={acc[1]};
        emit_batch<1,1>(lo,a.out,P,8,0,tile);
        emit_batch<1,1>(hi,a.out,P,8,0,tile+1);
    }
}
__global__ void prepare_input(Input a) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    reader(a,blockIdx.x);
}
template<int M,bool MX,bool Four=false,bool All=false>
cudaError_t separate(Read task,cudaStream_t s) {
    const int count=task.a.n*(task.a.shortcut.read_logit?2:1);
    prepare_input<<<count,128,0,s>>>(task.a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    task.prepared=true;
    if constexpr(M==1 && MX && Four)
        if(task.a.n==8)
            return single_fp8::dependent(gdp_fused_in_proj_pack_single_fine_pair<All>,task,
                                         task.work-task.tiles/2,128,s);
    return single_fp8::dependent(gdp_fused_in_proj_pack_single_fine<M,MX,Four,All>,task,
                                  task.work,128,s);
}
template<int M,bool MX,bool Four=false,bool All=false>
cudaError_t launch(Input a,cudaStream_t s) {
    const int tiles=P/16*((a.n+8*M-1)/(8*M));
    const int count=tiles+((a.n+3)/4)*(Gates/4);
    Read task{a,{},tiles,count,true,false};
    if(MX && a.n<=16)return separate<M,MX,Four,All>(task,s);
    return batch_launch<gdp_fused_in_proj_pack_single_fine<M,MX,Four,All>,128,separate<M,MX,Four,All>>(task,count,s);
}
template<bool MX=false>
inline cudaError_t input(Input a,cudaStream_t s) {
    // A fully compressed plane stores scales directly after P*D nibbles.
    // The mixed layout has an additional half-byte per WQ coefficient.
    if(MX && reinterpret_cast<const uint8_t*>(a.qkv.fp8.scale)==a.qkv.fp8.data+P*D/2)
        return a.n<=8?launch<1,true,true,true>(a,s):launch<2,true,true,true>(a,s);
    if(MX && reinterpret_cast<const uint8_t*>(a.qkv.fp8.scale)==a.qkv.fp8.data+(P+D)*D/2)
        return a.n<=8?launch<1,true,true>(a,s):launch<2,true,true>(a,s);
    return a.n<=8 ? launch<1,MX>(a,s) : launch<2,MX>(a,s);
}
} // namespace fine32
