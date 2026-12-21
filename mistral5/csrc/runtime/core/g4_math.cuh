#pragma once
// Included after the common BF16 RMS and embedding readers in ops.cu.
#include "g4_math.hpp"
#include "../../quant_gemm/sm120_mma.cuh"

namespace hbm5::native {
namespace g4 {
constexpr int rank=192, middle=1344;
static_assert(K==3072);

__global__ void __launch_bounds__(256) pair_mx(const int32_t* ids,const bf* table,
        const bf* hidden,const bf* norm_e,const bf* norm_h,bf* pair,
        uint8_t* codes,uint8_t* scales,int32_t* errors,const uint8_t* flag,const float* bias,float* selected) {
    // The first two CTAs stage one router bias. No additional graph node.
    if (flag && blockIdx.x<2) {
        int i=blockIdx.x*256+threadIdx.x;
        selected[i]=step_bank(bias,flag)[i];
    }
    const int row=blockIdx.x/2;
    const bool h=blockIdx.x&1;
    const auto* src=h ? hidden+row*K : input_embedding(row,ids,table,{},errors);
    DecodeRms v;
    v.load(src);
    __shared__ float sums[256];
    sums[threadIdx.x]=v.lanes();
    __syncthreads();
    v.output<true,true>(step_bank(h?norm_h:norm_e,flag),DecodeRms::scale(sums),pair+blockIdx.x*K,codes,scales);
}

enum class Finish { linear, add, relu2 };
template<Finish Op>
__device__ __forceinline__ void put_result(bf* p,float v) {
    if constexpr (Op==Finish::add)
        *p=bf16(__fadd_rn(f32(*p),rounded(v)));
    else if constexpr (Op==Finish::relu2) {
        const float x=fmaxf(0.f,rounded(v));
        *p=bf16(__fmul_rn(x,x));
    } else *p=bf16(v);
}

// A CTA owns one physical n8 tile and sixteen output channels. Split
// warps cover disjoint 16-wide K ranges and share a fixed FP32 fold
// across all physical batch sizes. No global partial sums are needed.
template<int In,int Out,int Split,Finish Op>
__global__ void __launch_bounds__(Split*32) reduce(const bf* x,const bf* w,bf* dst,int rows,const uint8_t* flag) {
    if constexpr(In==256 || Out==256) w=step_bank(w,flag);
    static_assert(In%(16*Split)==0 && Out%16==0);
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int col=blockIdx.x*16+g,row=blockIdx.y*8;
    const bf* a=w+col*In;
    // Only the D8 down projection uses this specialization. Suppress
    // padded-row reads, including on the two-lane sibling frontier.
    constexpr bool d8=In==2*K && Out==256 && Op==Finish::linear;
    const bool live=!d8 || row+g<rows;
    const bf* b=x+(live?min(row+g,rows-1):0)*In;
    float4 acc[1]={};
    #pragma unroll 3
    for(int j=(threadIdx.x/32)*16;j<In;j+=16*Split)
        bf_mma(acc[0],a+j,a+8*In+j,b+j,live);
    if(!finish_k<Split>(acc))return;
    const int t=row+2*p;
    if(t<rows) {
        put_result<Op>(dst+t*Out+col,acc[0].x);
        put_result<Op>(dst+t*Out+col+8,acc[0].z);
    }
    if(t+1<rows) {
        put_result<Op>(dst+(t+1)*Out+col,acc[0].y);
        put_result<Op>(dst+(t+1)*Out+col+8,acc[0].w);
    }
}

template<int In,int Out,int Split,Finish Op>
cudaError_t linear(const uint16_t* x,const uint16_t* w,uint16_t* dst,int rows,cudaStream_t s,const uint8_t* flag=nullptr) {
    reduce<In,Out,Split,Op><<<dim3(Out/16,(rows+7)/8),32*Split,0,s>>>(
        ptr_bf(x),ptr_bf(w),ptr_bf(dst),rows,flag);
    return cudaPeekAtLastError();
}

// Keep the four U vectors in FP32. The parent vector is saved before
// mixing because the final residual uses X[2], including at depth one.
__global__ void __launch_bounds__(256) prepare(const int32_t* ids,const bf* embedding,
        const bf* anchor,const bf* z0,const bf* parent,const bf* mix,bf* out,
        float* unit_parent,int32_t* errors) {
    const int off=blockIdx.x*K,tid=threadIdx.x;
    const bf* src[4]={anchor+off,z0+off,parent+off,
                      input_embedding(blockIdx.x,ids,embedding,{},errors)};
    DecodeRms input[4];
    __shared__ float sums[4][256];
    #pragma unroll
    for(int i=0;i<4;++i) {
        input[i].load(src[i]);
        sums[i][tid]=input[i].lanes();
    }
    __syncthreads();
    float scale[4];
    #pragma unroll
    for(int i=0;i<4;++i)scale[i]=DecodeRms::scale(sums[i]);
    #pragma unroll
    for(int j=0;j<3;++j) {
        const int v=tid+256*j;
        float acc[4]={};
        float4 u;
        #pragma unroll
        for(int i=0;i<4;++i) {
            const auto a=reinterpret_cast<const RmsVec4*>(mix+i*K)[v];
            float y[4];
            #pragma unroll
            for(int c=0;c<4;++c) {
                y[c]=__fmul_rn(f32(input[i].v[j].x[c]),scale[i]);
                acc[c]=__fadd_rn(acc[c],__fmul_rn(y[c],f32(a.x[c])));
            }
            if(i==2)u=make_float4(y[0],y[1],y[2],y[3]);
        }
        RmsVec4 m;
        #pragma unroll
        for(int c=0;c<4;++c)m.x[c]=bf16(acc[c]);
        reinterpret_cast<float4*>(unit_parent+off)[v]=u;
        reinterpret_cast<RmsVec4*>(out+off)[v]=m;
    }
}

template<bool First=false>
__global__ void __launch_bounds__(256) finish(float* unit_parent,const bf* expanded,
                                              const bf* gate,const bf* norm,bf* output) {
    const int off=blockIdx.x*K,tid=threadIdx.x;
    float values[3][4];
    #pragma unroll
    for(int j=0;j<3;++j) {
        const int v=tid+j*256;
        const auto a=reinterpret_cast<const RmsVec4*>(expanded+off)[v];
        const auto g=reinterpret_cast<const RmsVec4*>(gate)[v];
        const auto r=reinterpret_cast<const float4*>(unit_parent+off)[v];
        const float x[4]={r.x,r.y,r.z,r.w};
        #pragma unroll
        for(int c=0;c<4;++c) {
            const float y=__fmul_rn(sigmoid(f32(g.x[c])),f32(a.x[c]));
            values[j][c]=__fadd_rn(x[c],y);
        }
    }
    // Identical lane association to DecodeRms::lanes, with no BF16
    // conversion of the FP32 residual before computing its norm.
    float lo=0.f,hi=0.f;
    #pragma unroll
    for(int c=0;c<4;++c) {
        const float x=values[0][c],y=values[1][c],z=values[2][c];
        lo=__fadd_rn(lo,__fadd_rn(__fmul_rn(x,x),__fmul_rn(z,z)));
        hi=__fadd_rn(hi,__fmul_rn(y,y));
    }
    __shared__ float sums[256];
    sums[tid]=__fadd_rn(lo,hi);
    __syncthreads();
    const float inv=DecodeRms::scale(sums);
    #pragma unroll
    for(int j=0;j<3;++j) {
        const int v=tid+256*j;
        RmsVec4 gain{};
        if constexpr (!First) gain=reinterpret_cast<const RmsVec4*>(norm)[v];
        else reinterpret_cast<float4*>(unit_parent+off)[v]=make_float4(
            values[j][0],values[j][1],values[j][2],values[j][3]);
        RmsVec4 z;
        #pragma unroll
        for(int c=0;c<4;++c)
            z.x[c]=bf16(__fmul_rn(__fmul_rn(values[j][c],inv),First?1.f:f32(gain.x[c])));
        reinterpret_cast<RmsVec4*>(output+off)[v]=z;
    }
}

template<uintptr_t Alignment,typename... T>
bool pointers(T... p) {
    return ((p && !(reinterpret_cast<uintptr_t>(p)&(Alignment-1))) && ...);
}
} // namespace g4

cudaError_t g4_pair_mx(const int32_t* ids,const uint16_t* table,const uint16_t* hidden,
                       const uint16_t* norm_e,const uint16_t* norm_h,uint16_t* pair,
                       uint8_t* codes,uint8_t* scales,int rows,int32_t* errors,cudaStream_t stream,
                       const uint8_t* flag,const float* bias,float* selected) {
    if(flag && (!bias || !selected))return cudaErrorInvalidValue;
    if(rows<1 || rows>65535 || !scales || !g4::pointers<4>(ids,errors,codes) ||
       !g4::pointers<8>(table,hidden,norm_e,norm_h,pair))return cudaErrorInvalidValue;
    g4::pair_mx<<<2*rows,256,0,stream>>>(ids,ptr_bf(table),ptr_bf(hidden),ptr_bf(norm_e),
        ptr_bf(norm_h),ptr_bf(pair),codes,scales,errors,flag,bias,selected);
    return cudaPeekAtLastError();
}

cudaError_t g4_lora(const uint16_t* pair,const uint16_t* a,const uint16_t* b,
                    uint16_t* low,uint16_t* residual,int rows,cudaStream_t stream) {
    return g4_lora_rank(pair,a,b,low,residual,rows,stream,g4::rank);
}
cudaError_t g4_lora_rank(const uint16_t* pair,const uint16_t* a,const uint16_t* b,
                    uint16_t* low,uint16_t* residual,int rows,cudaStream_t stream,int rank,const uint8_t* flag) {
    if(rows<1 || rows>65535 || !g4::pointers<4>(pair,a,b,low,residual) ||
       pair==low || low==residual)return cudaErrorInvalidValue;
    if (rank==256) {
        auto err=g4::linear<2*K,256,16,g4::Finish::linear>(pair,a,low,rows,stream,flag);
        if (err!=cudaSuccess) return err;
        return g4::linear<256,K,4,g4::Finish::add>(low,b,residual,rows,stream,flag);
    }
    if (rank!=g4::rank) return cudaErrorInvalidValue;
    const auto error=g4::linear<2*K,g4::rank,16,g4::Finish::linear>(pair,a,low,rows,stream);
    if(error!=cudaSuccess)return error;
    return g4::linear<g4::rank,K,4,g4::Finish::add>(low,b,residual,rows,stream);
}

cudaError_t g4_lite(const int32_t* ids,const uint16_t* embedding,const uint16_t* anchor,
                    const uint16_t* z0,const uint16_t* parent,const uint16_t* mix,
                    const uint16_t* trunk,const uint16_t* up,const uint16_t* gate,
                    const uint16_t* norm,uint16_t* mixed,uint16_t* bottle,float* unit_parent,
                    uint16_t* out,int rows,int32_t* errors,cudaStream_t stream) {
    if(rows<1 || rows>65535 || !g4::pointers<4>(ids,errors,trunk,up,bottle) ||
       !g4::pointers<8>(embedding,anchor,z0,parent,mix,gate,norm,mixed,out) ||
       !g4::pointers<16>(unit_parent) || mixed==bottle || mixed==out || bottle==out ||
       static_cast<void*>(unit_parent)==mixed || static_cast<void*>(unit_parent)==bottle ||
       static_cast<void*>(unit_parent)==out)return cudaErrorInvalidValue;
    g4::prepare<<<rows,256,0,stream>>>(ids,ptr_bf(embedding),ptr_bf(anchor),ptr_bf(z0),
        ptr_bf(parent),ptr_bf(mix),ptr_bf(mixed),unit_parent,errors);
    auto error=cudaPeekAtLastError();
    if(error!=cudaSuccess)return error;
    error=g4::linear<K,g4::middle,8,g4::Finish::relu2>(mixed,trunk,bottle,rows,stream);
    if(error!=cudaSuccess)return error;
    error=g4::linear<g4::middle,K,4,g4::Finish::linear>(bottle,up,mixed,rows,stream);
    if(error!=cudaSuccess)return error;
    g4::finish<false><<<rows,256,0,stream>>>(unit_parent,ptr_bf(mixed),ptr_bf(gate),ptr_bf(norm),ptr_bf(out));
    return cudaPeekAtLastError();
}
#include "g4_lite_v2.cuh"
} // namespace hbm5::native
