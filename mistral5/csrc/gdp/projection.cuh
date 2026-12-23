#pragma once
#include "detail.cuh"
#include "project.h"
#include "d4_weights.cuh"
#include "../quant_gemm/sm120_fp8.cuh"
#include "../quant_gemm/sm120_fine_scale.cuh"
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cstdlib>
#include <cuda_pipeline.h>

namespace hbm5::gdp {
namespace {
constexpr int D=3072;
constexpr int Gates=HBM5_GDP_LOGITS;
constexpr int Threads=256;
constexpr int Warps=Threads/32;
constexpr int InTiles=(P+Gates)/16;
constexpr int OutTiles=D/16;
static_assert(P%16==0 && Gates%16==0 && D%16==0);

// A single coalesced uint4 per lane is a complete HMMA A fragment.
// The dense projection is a permutation of all BF16 bit patterns. The
// original row-major path remains available to callers that have no loader.
__device__ __forceinline__ unsigned pair_bf(const BF* x) {
    return unsigned(__bfloat16_as_ushort(x[0])) | (unsigned(__bfloat16_as_ushort(x[1]))<<16);
}

__device__ __forceinline__ uint4 fragment(const BF* a,const BF* b) {
    return make_uint4(pair_bf(a),pair_bf(b),pair_bf(a+8),pair_bf(b+8));
}

__global__ void pack_hmma(const BF* w,uint4* packed,int blocks) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=idx/32, k=blocks*16;
    int row=(tile/blocks)*16+(idx&31)/4, col=(tile%blocks)*16+(idx&3)*2;
    const BF* p=w+size_t(row)*k+col;
    packed[idx]=fragment(p,p+8*k);
}

__device__ __forceinline__ void mul_bf(float4& a,uint4 m,const BF* b) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
      : "r"(m.x), "r"(m.y), "r"(m.z), "r"(m.w), "r"(pair_bf(b)), "r"(pair_bf(b+8)));
}

struct Matrix {
    const BF* w;
    Hbm5Fp8W fp8;
    bool packed;
};

template<int Kdim,int Split,int Frags,bool Packed>
__device__ __forceinline__ void project_bf(const BF* x,Matrix w,int rows,int t,int col,
                                           float4 (&acc)[Frags]) {
    constexpr int span=Kdim/(16*Split);
    const int lane=threadIdx.x&31, g=lane/4, p=(lane&3)*2;
    const int base=((threadIdx.x/32)%Split)*span;
    const int tile=(col/16)*(Kdim/16);
    #pragma unroll 4
    for (int j=0;j<span;++j) {
        int k=base+j;
        uint4 a;
        if constexpr (Packed) {
            const uint4* src=reinterpret_cast<const uint4*>(w.w)+(tile+k)*32+lane;
            a=*src;
        } else {
            const BF* src=w.w+(col+g)*Kdim+k*16+p;
            a=fragment(src,src+8*Kdim);
        }
        #pragma unroll
        for (int f=0;f<Frags;++f) {
            const int tok=min(rows-1,t+8*f+g);
            mul_bf(acc[f],a,x+size_t(tok)*Kdim+k*16+p);
        }
    }
}

template<bool Turbo,int Kdim,int Split,int Frags>
__device__ __forceinline__ void project_tiles(const BF* x,const uint8_t* converted,
                                              Matrix w,int rows,int t,int col,
                                              float4 (&acc)[Frags]) {
    if constexpr (Turbo) {
        constexpr int span=Kdim/(32*Split);
        const int base=((threadIdx.x/32)%Split)*span;
        const int g=(threadIdx.x&31)/4;
        #pragma unroll 2
        for (int j=0;j<span;++j) {
            int k=base+j;
            #pragma unroll
            for (int f=0;f<Frags;++f) {
                const int tok=min(rows-1,t+8*f+g);
                const auto b=Kdim==D ? fp8_prepared(converted,rows,Kdim,tok,k)
                                      : fp8_input(x,Kdim,tok,k);
                fp8_mma_pair(acc[f],w.fp8,b,Kdim,col+g,col+g+8,k);
            }
        }
    } else if (w.packed) {
        project_bf<Kdim,Split,Frags,true>(x,w,rows,t,col,acc);
    } else {
        project_bf<Kdim,Split,Frags,false>(x,w,rows,t,col,acc);
    }
}

// All warps participate even if one tile is outside the matrix. A second
// barrier protects the next grid-stride iteration's use of the same storage.
template<int Split,int Frags>
__device__ __forceinline__ void reduce_tiles(float4 (&acc)[Frags]) {
    if constexpr (Split>1) {
        __shared__ float4 partial[Warps][Frags][32];
        const int w=threadIdx.x/32, lane=threadIdx.x&31;
        if (w%Split) {
            #pragma unroll
            for (int f=0;f<Frags;++f) partial[w][f][lane]=acc[f];
        }
        __syncthreads();
        if (w%Split==0) {
            #pragma unroll
            for (int j=1;j<Split;++j) {
                #pragma unroll
                for (int f=0;f<Frags;++f) {
                    const auto a=partial[w+j][f][lane];
                    acc[f].x+=a.x; acc[f].y+=a.y; acc[f].z+=a.z; acc[f].w+=a.w;
                }
            }
        }
        __syncthreads();
    }
}

// Both supported SM120a BF16 instructions consume the same packed 16-column
// fragment. HMMA.1688 consumes the low and high halves in order.
struct KPlan {
    int step;
    bool half;
    __host__ __device__ constexpr explicit KPlan(int width=3072,bool use_half=false) : step(width/16),half(use_half) {}
};

struct InputPlan {
    KPlan q,k,v,gate;
    bool pair_decay;
};

__host__ __device__ inline InputPlan partition(int rows,int alignment,int db_alignment) {
    bool small=rows<=32;
    bool db=(db_alignment==4 || db_alignment==8) && rows<=40;
    if (alignment==2)
        return {KPlan(small?192:320,true),KPlan(small?512:3072,true),
                KPlan(small?256:512,true),KPlan(192,true),db};
    if (alignment==4 || alignment==8)
        return {KPlan(small?768:640),KPlan(640),KPlan(640),KPlan(256),db};
    return {KPlan(small?448:512),KPlan(3072),KPlan(small?320:640),KPlan(256),db};
}

__host__ __device__ inline KPlan partition_wo(int rows,int alignment) {
    if (alignment==2) return KPlan(rows<=32 ? 128 : rows<=40 ? 192 : 256,true);
    return KPlan(rows<=32 ? 1536 : 256);
}

__device__ __forceinline__ void mul_bf_half(float4& a,uint4 m,const BF* b) {
    asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
      : "r"(m.x), "r"(m.y), "r"(pair_bf(b)));
    asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
      : "r"(m.z), "r"(m.w), "r"(pair_bf(b+8)));
}

// A warp owns all partials for its 16 x 8 tile. The K dimension is covered
// once in ascending order, accumulating on HMMA and combining FP32 partials
// before the single BF16 store. No global intermediate or replay kernel.
template<int Kdim,bool Packed,bool Half=false>
__device__ __forceinline__ float4 partition_bf(const BF* x,const BF* w,int rows,
                                                int t,int col,KPlan plan) {
    constexpr int length=Kdim/16;
    int lane=threadIdx.x&31, g=lane/4, p=(lane&3)*2;
    const auto* a=reinterpret_cast<const uint4*>(w)+(col/16)*length*32+lane;
    const auto* b=x+size_t(min(rows-1,t+g))*Kdim+p;
    float4 total{};
    int begin=0;
    #pragma unroll 1
    while (begin<length) {
        int end=min(length,begin+plan.step);
        float4 acc{};
        #pragma unroll 4
        for (int i=begin;i<end;++i) {
            uint4 f;
            if constexpr (Packed) f=a[i*32];
            else {
                const auto* s=w+size_t(col+g)*Kdim+i*16+p;
                f=fragment(s,s+8*Kdim);
            }
            if constexpr (Half) mul_bf_half(acc,f,b+i*16);
            else mul_bf(acc,f,b+i*16);
        }
        total.x=__fadd_rn(total.x,acc.x);
        total.y=__fadd_rn(total.y,acc.y);
        total.z=__fadd_rn(total.z,acc.z);
        total.w=__fadd_rn(total.w,acc.w);
        begin=end;
    }
    return total;
}

template<int Kdim>
__device__ __forceinline__ float4 partition_tile(const BF* x,Matrix w,int rows,
                                                  int t,int col,KPlan plan) {
    if (plan.half)
        return w.packed ? partition_bf<Kdim,true,true>(x,w.w,rows,t,col,plan)
                        : partition_bf<Kdim,false,true>(x,w.w,rows,t,col,plan);
    return w.packed ? partition_bf<Kdim,true>(x,w.w,rows,t,col,plan)
                    : partition_bf<Kdim,false>(x,w.w,rows,t,col,plan);
}

// Decay and beta retain BF16 operands at all times. The two matrices have
// widths 24 and 72, so each has an independent eight-column final fragment.
// Every logical dot is evaluated once. The second packed operand of a
// short fragment is ignored and never addresses a row outside the tensor.
template<bool Pair>
__device__ __forceinline__ float4 gate_partition(const BF* x,const BF* w,int rows,
                                                 int t,int col,bool short_tile) {
    constexpr int cols=Pair ? 192 : 128;
    constexpr int pieces=Pair ? 2 : 1;
    static_assert(D%(cols*pieces)==0);
    int lane=threadIdx.x&31, g=lane/4, p=(lane&3)*2;
    const BF* a=w+(col+g)*D+p;
    const BF* b=x+size_t(min(rows-1,t+g))*D+p;
    const int delta=short_tile ? 0 : 8*D;
    float4 total{};
    #pragma unroll 1
    for (int first=0;first<D;first+=cols*pieces) {
        float4 group{};
        #pragma unroll
        for (int piece=0;piece<pieces;++piece) {
            float4 acc{};
            #pragma unroll 4
            for (int k=0;k<cols;k+=16) {
                int i=first+piece*cols+k;
                mul_bf(acc,fragment(a+i,a+i+delta),b+i);
            }
            if (piece==0) group=acc;
            else {
                group.x=__fadd_rn(group.x,acc.x); group.y=__fadd_rn(group.y,acc.y);
                group.z=__fadd_rn(group.z,acc.z); group.w=__fadd_rn(group.w,acc.w);
            }
        }
        total.x=__fadd_rn(total.x,group.x); total.y=__fadd_rn(total.y,group.y);
        total.z=__fadd_rn(total.z,group.z); total.w=__fadd_rn(total.w,group.w);
    }
    return total;
}

struct Input {
    const BF* streams;
    Hbm5WideRead reader,shortcut;
    Matrix qkv;
    const BF* db;
    BF *out,*logits;
    uint8_t* converted;
    unsigned* tickets;
    int n,pdl;
    InputPlan plan;
    int rms_rows;
};

__device__ __forceinline__ void quant_pair(const float* x,uint8_t* scratch,int n,size_t idx) {
    float peak=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    #pragma unroll
    for (int d=4;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d,8));
    unsigned e=ue8m0(peak);
    float inv=inv_ue8m0(e);
    unsigned ab=split_fp8(x[0],x[1],inv), cd=split_fp8(x[2],x[3],inv);
    size_t elems=size_t(n)*D;
    *reinterpret_cast<unsigned*>(scratch+idx)=__byte_perm(ab,cd,0x5410);
    *reinterpret_cast<unsigned*>(scratch+elems+idx)=__byte_perm(ab,cd,0x7632);
    if (!(idx&31)) scratch[2*elems+idx/32]=uint8_t(e);
}

__device__ __forceinline__ float read_weight(const Hbm5WideRead& r,int j) {
    return rounded(hbm5::sigmoid(f32(as_bf(r.read_logit)[j])));
}

// Match the existing wide-reader RMS layout while retaining a single GDP
// projection and the cooperative launch path. The number of reduction lanes
// comes from the logical row count, independent of cooperative grid size.
__device__ __forceinline__ int mean_lanes(int rows) {
    return rows>=16 ? 32 : rows>=8 ? 64 : rows>=4 ? 128 : rows>=2 ? 256 : 512;
}

__device__ __forceinline__ float channel_total(float4 x) {
    return __fadd_rn(__fadd_rn(__fadd_rn(x.x,x.y),x.z),x.w);
}

__device__ __forceinline__ float inverse_rms(float x) {
    return rsqrtf(__fadd_rn(__fmul_rn(x,1.f/D),1.e-5f));
}

template<bool Squares>
__device__ __forceinline__ float mean_segment(const void* data,int i,int lanes) {
    float4 acc{};
    #pragma unroll 1
    for (;i<D/4;i+=lanes) {
        float4 v;
        if constexpr (Squares) v=static_cast<const float4*>(data)[i];
        else {
            auto b=static_cast<const RmsVec4*>(data)[i];
            v=make_float4(__fmul_rn(f32(b.x[0]),f32(b.x[0])),__fmul_rn(f32(b.x[1]),f32(b.x[1])),
                          __fmul_rn(f32(b.x[2]),f32(b.x[2])),__fmul_rn(f32(b.x[3]),f32(b.x[3])));
        }
        acc.x=__fadd_rn(acc.x,v.x); acc.y=__fadd_rn(acc.y,v.y);
        acc.z=__fadd_rn(acc.z,v.z); acc.w=__fadd_rn(acc.w,v.w);
    }
    return channel_total(acc);
}

template<bool Squares,int Team=Threads>
__device__ __forceinline__ float read_scale(const void* data,int rows) {
    __shared__ float cols[Threads];
    int tid=threadIdx.x, lanes=mean_lanes(rows);
    static_assert(Team==128 || Team==Threads);
    #pragma unroll
    for (int i=0;i<Threads;i+=Team) {
        int lane=tid+i;
        if (lane<lanes) {
            float sum=mean_segment<Squares>(data,lane,lanes);
            if (lanes>Threads)
                sum=__fadd_rn(sum,mean_segment<Squares>(data,lane+Threads,lanes));
            cols[lane]=sum;
        }
    }
    __syncthreads();
    for (int delta=min(lanes,Threads)/2;delta>=32;delta>>=1) {
        if (tid<delta) cols[tid]=__fadd_rn(cols[tid],cols[tid+delta]);
        __syncthreads();
    }
    float v=inverse_rms(warp_sum(cols[tid&31]));
    __syncthreads();
    return v;
}

// For a warp consuming B, store K-major uint2 or uint4 words in lane order.
// The BF16 normalized activation remains available to the unquantized gates.
template<bool Turbo,int Width>
__device__ __forceinline__ void batch_fragment(const float* x,uint8_t* dst,int rows,int row,int col) {
    if constexpr (Turbo) {
        float peak=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
        #pragma unroll
        for (int d=4;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,d,8));
        const unsigned e=ue8m0(peak);
        const float inv=inv_ue8m0(e);
        const unsigned hi=unsigned(e4m3x2(x[0]*inv,x[1]*inv)) |
                          (unsigned(e4m3x2(x[2]*inv,x[3]*inv))<<16);
        const unsigned hi2=__shfl_xor_sync(full,hi,4,8);
        const size_t off=size_t(col/32)*rows+row;
        if (!(col&16))
            reinterpret_cast<uint2*>(dst)[off*4+(col&15)/4]=make_uint2(hi,hi2);
        if (!(col&31)) dst[size_t(rows)*Width+off]=uint8_t(e);
    } else {
        const unsigned a=unsigned(__bfloat16_as_ushort(bf16(x[0]))) |
                         unsigned(__bfloat16_as_ushort(bf16(x[1])))<<16;
        const unsigned b=unsigned(__bfloat16_as_ushort(bf16(x[2]))) |
                         unsigned(__bfloat16_as_ushort(bf16(x[3])))<<16;
        const unsigned c=__shfl_xor_sync(full,a,2,4), d=__shfl_xor_sync(full,b,2,4);
        const int off=(col/16)*rows+row;
        if (!(col&8)) reinterpret_cast<uint4*>(dst)[off*2+(col&4)/4]=make_uint4(a,c,b,d);
    }
}

#include "d4_dense_input.cuh"

// Exactly one CTA produces each normalized token. Both readers use the
// unmodified three-stream residual. No input component is downcast to FP8
// on the decay/beta path.
template<bool Turbo,bool PackedX=false,int Team=Threads,bool D4X=false,bool DenseX=false>
__device__ __forceinline__ void wide_prep(const Input& a,int row) {
    constexpr int vectors=D/(4*Team);
    static_assert(vectors*4*Team==D);
    const int tid=threadIdx.x;
    const size_t base=size_t(row)*D;
    if (!(row&7) && !tid) a.tickets[row/8]=0;
    for (int pass=0;pass<(a.shortcut.read_logit ? 2 : 1);++pass) {
        const Hbm5WideRead r=pass ? a.shortcut : a.reader;
        float factor[3];
        #pragma unroll
        for (int i=0;i<3;++i) factor[i]=read_weight(r,i);
        float vals[vectors][4];
        __shared__ float4 squares[D/4];
        #pragma unroll
        for (int v=0;v<vectors;++v) {
            int col=(v*Team+tid)*4;
            #pragma unroll
            for (int j=0;j<4;++j) {
                float x=0;
                #pragma unroll
                for (int i=0;i<3;++i)
                    x=fmaf(factor[i],f32(a.streams[base*3+i*D+col+j]),x);
                vals[v][j]=rounded(x);
            }
            squares[col/4]=make_float4(__fmul_rn(vals[v][0],vals[v][0]),__fmul_rn(vals[v][1],vals[v][1]),
                                        __fmul_rn(vals[v][2],vals[v][2]),__fmul_rn(vals[v][3],vals[v][3]));
        }
        __syncthreads();
        float inv=read_scale<true,Team>(squares,a.rms_rows);
        #pragma unroll
        for (int v=0;v<vectors;++v) {
            int col=(v*Team+tid)*4;
            size_t idx=base+col;
            float x[4];
            #pragma unroll
            for (int j=0;j<4;++j) {
                x[j]=rounded(vals[v][j]*inv*f32(as_bf(r.norm)[col+j]));
                if (r.normed) as_bf(r.normed)[idx+j]=bf16(x[j]);
            }
            if (r.data) quant4(x[0],x[1],x[2],x[3],r.data,r.scale,idx);
            if (!pass) {
                if constexpr (DenseX) q4d::pack_x<D>(x,a.converted,a.n,row,col);
                else if constexpr (D4X) {
                    // Each warp loads the four K8 digits for its activation
                    // column with one aligned uint2. Raw BF16 remains intact
                    // for the gates, the exponent and the ordered reduction.
                    auto* dst=reinterpret_cast<uint16_t*>(a.converted)+base+(col&~31);
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        dst[4*((col+j)&7)+(col&31)/8]=d4::activation(__bfloat16_as_ushort(bf16(x[j])));
                } else if constexpr (PackedX) batch_fragment<Turbo,D>(x,a.converted,a.n,row,col);
                else if constexpr (Turbo) quant_pair(x,a.converted,a.n,idx);
            }
        }
        __syncthreads();
    }
}

// A cold reader can retain each rounded BF16 ordinate in 6 KiB of
// shared memory and form its square in mean_segment. The same per-lane
// FP32 sums and cross-lane tree are used for all RMS widths.
template<bool Turbo,bool PackedX=false,int Team=Threads,bool D4X=false,bool DenseX=false>
__device__ __forceinline__ void compact_prep(const Input& a,int row) {
    constexpr int vectors=D/(4*Team);
    static_assert(vectors*4*Team==D);
    const int tid=threadIdx.x;
    const size_t base=size_t(row)*D;
    if (!(row&7) && !tid) a.tickets[row/8]=0;
    for (int pass=0;pass<(a.shortcut.read_logit ? 2 : 1);++pass) {
        const Hbm5WideRead r=pass ? a.shortcut : a.reader;
        float factor[3];
        #pragma unroll
        for (int i=0;i<3;++i) factor[i]=read_weight(r,i);
        __shared__ RmsVec4 values[D/4];
        #pragma unroll 1
        for (int v=0;v<vectors;++v) {
            int col=(v*Team+tid)*4;
            RmsVec4 value;
            #pragma unroll
            for (int j=0;j<4;++j) {
                float x=0;
                #pragma unroll
                for (int i=0;i<3;++i)
                    x=fmaf(factor[i],f32(a.streams[base*3+i*D+col+j]),x);
                value.x[j]=bf16(x);
            }
            values[col/4]=value;
        }
        __syncthreads();
        float inv=read_scale<false,Team>(values,a.rms_rows);
        #pragma unroll 1
        for (int v=0;v<vectors;++v) {
            int col=(v*Team+tid)*4;
            size_t idx=base+col;
            auto value=values[col/4];
            float x[4];
            #pragma unroll
            for (int j=0;j<4;++j) {
                x[j]=rounded(f32(value.x[j])*inv*f32(as_bf(r.norm)[col+j]));
                if (r.normed) as_bf(r.normed)[idx+j]=bf16(x[j]);
            }
            if (r.data) quant4(x[0],x[1],x[2],x[3],r.data,r.scale,idx);
            if (!pass) {
                if constexpr (DenseX) q4d::pack_x<D>(x,a.converted,a.n,row,col);
                else if constexpr (D4X) {
                    // Each warp loads the four K8 digits for its activation
                    // column with one aligned uint2. Raw BF16 remains intact
                    // for the gates, the exponent and the ordered reduction.
                    auto* dst=reinterpret_cast<uint16_t*>(a.converted)+base+(col&~31);
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        dst[4*((col+j)&7)+(col&31)/8]=d4::activation(__bfloat16_as_ushort(bf16(x[j])));
                } else if constexpr (PackedX) batch_fragment<Turbo,D>(x,a.converted,a.n,row,col);
                else if constexpr (Turbo) quant_pair(x,a.converted,a.n,idx);
            }
        }
        __syncthreads();
    }
}

template<bool Turbo>
__global__ void gdp_read_input(Input a) { wide_prep<Turbo>(a,blockIdx.x); }

// All six projections share one launch. The 24 decay and 72 beta
// weights keep independent eight-column tails for 17..64 rows. No packing
// buffer, six isolated GEMM outputs, or post-GEMM transpose is needed.
template<bool Turbo,bool Cooperate,int Split,int Frags,bool CalibratedGates>
__global__ void __launch_bounds__(Threads) gdp_fused_in_proj_pack(Input a) {
    if constexpr (Cooperate) {
        for (int row=blockIdx.x;row<a.n;row+=gridDim.x) wide_prep<Turbo>(a,row);
        cooperative_groups::this_grid().sync();
    }
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    constexpr int per_cta=Warps/Split;
    constexpr bool partitioned=!Turbo && Split==1 && Frags==1;
    constexpr int tiles=InTiles+int(CalibratedGates);
    const int total=((a.n+8*Frags-1)/(8*Frags))*tiles;
    const int group=(threadIdx.x/32)/Split;
    for (int first=blockIdx.x*per_cta;first<total;first+=gridDim.x*per_cta) {
        const int id=first+group;
        int t=(id/tiles)*8*Frags, col=(id%tiles)*16;
        float4 acc[Frags]={};
        const auto* x=as_bf(a.reader.normed);
        bool gates=col>=P;
        if (gates) {
            col-=P;
            if constexpr (!CalibratedGates)
                project_bf<D,Split,Frags,false>(x,{a.db,{},false},a.n,t,col,acc);
        } else if (id<total) {
            if constexpr (partitioned) {
                KPlan plan=col<K0 ? a.plan.q : col<V0 ? a.plan.k :
                           col<G0 ? a.plan.v : a.plan.gate;
                acc[0]=partition_tile<D>(x,a.qkv,a.n,t,col,plan);
            } else {
                project_tiles<Turbo,D,Split,Frags>(x,a.converted,a.qkv,a.n,t,col,acc);
            }
        }
        reduce_tiles<Split>(acc);
        if ((threadIdx.x/32)%Split==0 && id<total) {
            bool short_tile=false;
            // This dot's K grouping is independent of QKV precision.
            // Only the writer warp evaluates it, after QKV's split-K sum.
            if constexpr (CalibratedGates) {
                if (gates) {
                    if (col>=32) col-=8;
                    short_tile=col==16 || col==88;
                    #pragma unroll
                    for (int j=0;j<Frags;++j) {
                        const int row=t+8*j;
                        if (row<a.n)
                            acc[j]=(a.plan.pair_decay && col<24)
                                ? gate_partition<true>(x,a.db,a.n,row,col,short_tile)
                                : gate_partition<false>(x,a.db,a.n,row,col,short_tile);
                    }
                }
            }
            int r=t+2*(threadIdx.x&3), c=col+(threadIdx.x&31)/4;
            BF* out=gates ? a.logits : a.out;
            int stride=gates ? Gates : P;
            #pragma unroll
            for (int j=0;j<Frags;++j) {
                int i=r+j*8;
                if (i<a.n) {
                    BF* dst=out+size_t(i)*stride+c;
                    dst[0]=bf16(acc[j].x);
                    if (!short_tile) dst[8]=bf16(acc[j].z);
                    if (i+1<a.n) {
                        dst[stride]=bf16(acc[j].y);
                        if (!short_tile) dst[stride+8]=bf16(acc[j].w);
                    }
                }
            }
        }
    }
}

struct Output {
    const BF* x;
    Matrix wo;
    const BF* streams;
    Hbm5WideWrite writer;
    Hbm5WideRead next;
    BF* update;
    BF* mixed;
    unsigned* tickets;
    int n;
    KPlan plan;
    int rms_rows;
};

struct WideFactors { float write[3],retain[3],read[3]; };

__device__ __forceinline__ void write_streams(const Output& a,const WideFactors& f,
                                              int row,int col,float sum) {
    const size_t i=size_t(row)*D+col;
    BF u=bf16(sum);
    // The M1 projection fixture also checks the raw, pre-writer update.
    a.update[i]=u;
    float m=0;
    #pragma unroll
    for (int j=0;j<3;++j) {
        size_t at=(size_t(row)*3+j)*D+col;
        float v=rounded(fmaf(f32(u),f.write[j],f32(a.streams[at])*f.retain[j]));
        as_bf(a.writer.streams_out)[at]=bf16(v);
        if (a.next.read_logit) m=fmaf(f.read[j],v,m);
    }
    if (a.next.read_logit) a.mixed[i]=bf16(m);
}

// All channel CTAs publish disjoint BF16 residuals and unnormalized FFN
// inputs. The last CTA for an eight-row group completes its row norms.
// There is no spin loop, global barrier or extra initialization launch.
__device__ __forceinline__ void normalize_reader(const Output& a,size_t start,
                                                 int first,int stride,float inv) {
    const auto* x=reinterpret_cast<const RmsVec4*>(a.mixed+start);
    #pragma unroll 1
    for (int j=first;j<D/4;j+=stride) {
        auto v=x[j];
        float z[4];
        size_t idx=start+j*4;
        #pragma unroll
        for (int i=0;i<4;++i) {
            z[i]=rounded(f32(v.x[i])*inv*f32(as_bf(a.next.norm)[j*4+i]));
            if (a.next.normed) as_bf(a.next.normed)[idx+i]=bf16(z[i]);
        }
        if (a.next.data) quant4(z[0],z[1],z[2],z[3],a.next.data,a.next.scale,idx);
    }
}

__device__ __forceinline__ void finish_reader(const Output& a,int t) {
    if (a.rms_rows>=16) {
        int r=t+threadIdx.x/32;
        if (r>=a.n) return;
        const size_t start=size_t(r)*D;
        int lane=threadIdx.x&31;
        float ss=mean_segment<false>(a.mixed+start,lane,32);
        normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
    } else {
        // Keep small-row reductions within the winning CTA. All eight
        // warps participate in every live row, including an incomplete tail.
        for (int r=t;r<min(a.n,t+8);++r) {
            const size_t start=size_t(r)*D;
            float inv=read_scale<false>(a.mixed+start,a.rms_rows);
            normalize_reader(a,start,threadIdx.x,Threads,inv);
        }
    }
}

// One physical warp evaluates the 512-lane reduction tree of a logical
// single-token reader. Its lanes visit 16 stripes in the same high-bit
// order as read_scale: 256, 128, 64, 32 then the warp shuffles.
__device__ __forceinline__ float row_segment_512(const RmsVec4* data,int index) {
    auto u=data[index];
    float4 x=make_float4(__fmul_rn(f32(u.x[0]),f32(u.x[0])),__fmul_rn(f32(u.x[1]),f32(u.x[1])),
                         __fmul_rn(f32(u.x[2]),f32(u.x[2])),__fmul_rn(f32(u.x[3]),f32(u.x[3])));
    auto v=data[index+512];
    x.x=__fadd_rn(x.x,__fmul_rn(f32(v.x[0]),f32(v.x[0])));
    x.y=__fadd_rn(x.y,__fmul_rn(f32(v.x[1]),f32(v.x[1])));
    x.z=__fadd_rn(x.z,__fmul_rn(f32(v.x[2]),f32(v.x[2])));
    x.w=__fadd_rn(x.w,__fmul_rn(f32(v.x[3]),f32(v.x[3])));
    auto w=data[index+256];
    float4 y=make_float4(__fmul_rn(f32(w.x[0]),f32(w.x[0])),__fmul_rn(f32(w.x[1]),f32(w.x[1])),
                         __fmul_rn(f32(w.x[2]),f32(w.x[2])),__fmul_rn(f32(w.x[3]),f32(w.x[3])));
    return __fadd_rn(channel_total(x),channel_total(y));
}

__device__ __forceinline__ float row_warp_512(const BF* x,int lane) {
    const auto* data=reinterpret_cast<const RmsVec4*>(x);
    float z[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int p=lane+32*i;
        z[i]=__fadd_rn(row_segment_512(data,p),row_segment_512(data,p+128));
    }
    return __fadd_rn(__fadd_rn(z[0],z[2]),__fadd_rn(z[1],z[3]));
}

__device__ __forceinline__ void finish_reader_fast(const Output& a,int t) {
    if (a.rms_rows!=1) { finish_reader(a,t); return; }
    int r=t+threadIdx.x/32;
    if (r>=a.n) return;
    const size_t start=size_t(r)*D;
    int lane=threadIdx.x&31;
    float ss=row_warp_512(a.mixed+start,lane);
    normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
}

template<bool Turbo,int Split,int Frags>
__global__ void __launch_bounds__(Threads,3) gdp_wo_wide_write(Output a) {
    constexpr int per_cta=Warps/Split;
    constexpr int tiles=OutTiles/per_cta;
    static_assert(OutTiles%per_cta==0 && Warps==8);
    __shared__ WideFactors factors;
    const int tid=threadIdx.x;
    if (tid<3) {
        factors.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        factors.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) factors.read[tid]=read_weight(a.next,tid);
    }
    int t=int(blockIdx.x)/tiles*(8*Frags);
    int col=((int(blockIdx.x)%tiles)*per_cta+(tid/32)/Split)*16;
    float4 acc[Frags]={};
    if constexpr (!Turbo && Split==1 && Frags==1)
        acc[0]=partition_tile<O>(a.x,a.wo,a.n,t,col,a.plan);
    else project_tiles<Turbo,O,Split,Frags>(a.x,nullptr,a.wo,a.n,t,col,acc);
    reduce_tiles<Split>(acc);
    if constexpr (Split==1) __syncthreads();
    if ((tid/32)%Split==0) {
        int u=t+2*(tid&3), c=col+(tid&31)/4;
        #pragma unroll
        for (int j=0;j<Frags;++j) {
            int r=u+8*j;
            if (r<a.n) {
                write_streams(a,factors,r,c,acc[j].x);
                write_streams(a,factors,r,c+8,acc[j].z);
                if (r+1<a.n) {
                    write_streams(a,factors,r+1,c,acc[j].y);
                    write_streams(a,factors,r+1,c+8,acc[j].w);
                }
            }
        }
    }
    if (!a.next.read_logit) return;
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
        last=done.fetch_add(1u,cuda::memory_order_acq_rel)==tiles-1;
    }
    __syncthreads();
    if (last) {
        #pragma unroll 1
        for (int j=0;j<Frags;++j) finish_reader(a,t+8*j);
    }
}

#include "batch_projection.cuh"
#include "decode_projection.cuh"
#include "d4_projection.cuh"
#include "narrow_cached_wo.cuh"
#include "wo_groups.cuh"
#include "grouped_prefill.cuh"

// Cap the persistent grid by actual resident capacity. The noncooperative
// path uses the same arithmetic and one independent row-parallel read.
template<bool Turbo,int Split=4,bool CalibratedGates=(!Turbo && Split==1)>
cudaError_t input_launch(Input a,cudaStream_t stream) {
    constexpr int tiles=InTiles+int(CalibratedGates);
    if (a.n<=32) {
        static thread_local int configured=-1,capacity=0;
        int device=-1;
        if (auto e=cudaGetDevice(&device);e!=cudaSuccess) return e;
        constexpr auto fused=gdp_fused_in_proj_pack<Turbo,true,Split,1,CalibratedGates>;
        if (configured!=device) {
            int support=0,sm=0,blocks=0;
            const char* flag=std::getenv("HBM5_GDP_COOPERATIVE");
            if (!flag || *flag!='0') {
                if (auto e=cudaDeviceGetAttribute(&support,cudaDevAttrCooperativeLaunch,device);
                    e!=cudaSuccess) return e;
            }
            if (support) {
                if (auto e=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device);
                    e!=cudaSuccess) return e;
                if (auto e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fused,Threads,0);
                    e!=cudaSuccess) return e;
            }
            capacity=blocks*sm;
            configured=device;
        }
        if (capacity) {
            constexpr int groups=Warps/Split;
            const int count=((a.n+7)/8*tiles+groups-1)/groups;
            int passes=(count+capacity-1)/capacity;
            int blocks=(count+passes-1)/passes;
            void* params[]={&a};
            return cudaLaunchCooperativeKernel(fused,dim3(blocks),dim3(Threads),params,0,stream);
        }
    }
    gdp_read_input<Turbo><<<a.n,Threads,0,stream>>>(a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    if (a.n<=32 || Split==1) {
        constexpr int groups=Warps/Split;
        int grid=((a.n+7)/8*tiles+groups-1)/groups;
        gdp_fused_in_proj_pack<Turbo,false,Split,1,CalibratedGates><<<grid,Threads,0,stream>>>(a);
    } else if constexpr (Split!=1) {
        int grid=((a.n+31)/32*tiles+Warps-1)/Warps;
        gdp_fused_in_proj_pack<Turbo,false,1,4,CalibratedGates><<<grid,Threads,0,stream>>>(a);
    }
    return cudaGetLastError();
}

#include "bf16_wo_tier.cuh"
#include "middle_wo.cuh"

template<bool Turbo>
cudaError_t output_launch(Output a,cudaStream_t s) {
    if (!Turbo && a.n>16 && a.n<=64)
        gdp_wo_wide_write<false,1,1><<<(OutTiles/Warps)*((a.n+7)/8),Threads,0,s>>>(a);
    else if (a.n<=32)
        gdp_wo_wide_write<Turbo,8,1><<<OutTiles*((a.n+7)/8),Threads,0,s>>>(a);
    else if constexpr (Turbo)
        gdp_wo_wide_write<true,2,2><<<(OutTiles/(Warps/2))*((a.n+15)/16),Threads,0,s>>>(a);
    else
        gdp_wo_wide_write<false,2,4><<<(OutTiles/(Warps/2))*((a.n+31)/32),Threads,0,s>>>(a);
    return cudaGetLastError();
}
#include "packet12.cuh"
#include "packet_stream.cuh"
#include "packet_pair.cuh"
#include "legacy_conversion.cuh"
#include "single_fp8.cuh"
#include "fine_fp8.cuh"
#include "packet_key.cuh"
#include "guard_k64.cuh"
#include "packet_palette.cuh"
} // namespace

cudaError_t project_input(const Hbm5GdpLayer& l,const Args& a,void* scratch,
                          unsigned* tickets,cudaStream_t s,void* packet,bool specialized) {
    Input in{static_cast<const BF*>(l.streams_in),l.reader,l.shortcut ? *l.shortcut : Hbm5WideRead{},
             {static_cast<const BF*>(l.w_qkv_gate),l.qkv_fp8,bool(l.packed_bf16)},static_cast<const BF*>(l.w_decay_beta),
             static_cast<BF*>(const_cast<void*>(a.qkv_gate)),static_cast<BF*>(const_cast<void*>(a.decay_beta)),
             static_cast<uint8_t*>(scratch),tickets,a.tokens,a.use_pdl,
             partition(a.tokens,l.qkv_alignment,l.db_alignment),l.decode_rms?1:a.tokens};
    if (l.decode_rms && l.packed_bf16 && !l.qkv_fp8.data && ordered_decode(a.tokens)) {
        // The model-owned packet uses a specialized A16 palette at T4.
        // At T16 only turbo opts in to the guarded HMMA reader on ordinary
        // K64 packets. Other T16 calls reuse the ordered octets.
        if (packet && a.tokens==16 && narrow_enabled()) {
            packet12::Call c{{in,l.qkv_alignment},packet12::bind(packet)};
            if (specialized && l.qkv_alignment!=16 && !(uintptr_t(packet)&31u)) return packed_guard::run(c,s);
            if (l.qkv_alignment==2) return stream12::run<8,256,true,129,2,2>(c,s);
            if (l.qkv_alignment==16) return stream12::run<8,128,true,129,4,16>(c,s);
            return stream12::run<8,256,true,129,1,4>(c,s);
        }
        if (packet && l.qkv_alignment==16 && (a.tokens==4 || a.tokens==8) &&
            !(uintptr_t(packet)&31u) && in.plan.k.step==D/16 && !in.plan.k.half && narrow_enabled()) {
            packet12::Call c{{in,l.qkv_alignment},packet12::bind(packet)};
            if (specialized && a.tokens==4) return key19::run<4,6>(c,s);
            return a.tokens==4 ? key17::run<4,6>(c,s) : key17::run<8,4>(c,s);
        }
        if (packet && a.tokens==8 && narrow_enabled()) {
            packet12::Call c{{in,l.qkv_alignment},packet12::bind(packet)};
            if (l.qkv_alignment==2)
                return stream12::run<8,256,true,129,2,2>(c,s);
            if (l.qkv_alignment==16)
                return pair12::run<256,129,1,true>(c,s);
            // A4 and A8 use the same eight-column BF16 association.
            if (l.qkv_alignment==4 || l.qkv_alignment==8)
                return stream12::run<8,256,true,129,1,4>(c,s);
        }
        if (packet && a.tokens==4 && narrow_enabled())
            return slab12::run<4,256,true,129,2>({{in,l.qkv_alignment},packet12::bind(packet)},s);
        DecodeInput d{in,l.qkv_alignment};
        // The cooperative pack uses earlier decode scratch and preserves
        // the existing projection -> recurrence dependency with a single launch.
        if ((a.tokens==12 || a.tokens>=20) && a.tokens<=256 && !(a.tokens&3) &&
            (d.alignment!=16 || (in.plan.k.step==D/16 && !in.plan.k.half))) {
            if (a.tokens==12) return bcompact::run<2,4>(d,128,s);
            if (a.tokens>64) return reuse::run<4,8,4,2,2,4,3>(d,48,s);
            if (a.tokens>=64) return reuse::run<4,8,4,1,4,4,2>(d,48,s);
            if (a.tokens>=32) return reuse::run<4,8,4,1,4,16,2>(d,128,s);
            return bcompact::run<4,4>(d,128,s);
        }
        return ordered_input<4>(d,s);
    }
    if (l.packed_bf16==decode_mx32) return fine32::input<true>(in,s);
    if (l.packed_bf16==decode_b32) return fine32::input(in,s);
    if (l.qkv_fp8.data) return single_fp8::input(in,l.decode_rms,s);
    if (l.packed_bf16 && batch_enabled(a.tokens)) return dispatch_input<false>(in,s);
    if (a.tokens>16 && a.tokens<=64)
        return input_launch<false,1>(in,s);
    return input_launch<false>(in,s);
}

cudaError_t project_output(const Hbm5GdpLayer& l,const Args& a,unsigned* tickets,cudaStream_t s,void* wo_lanes_ptr) {
    BF* tmp=static_cast<BF*>(const_cast<void*>(a.qkv_gate));
    Output out{static_cast<const BF*>(a.pre_wo),{static_cast<const BF*>(l.w_o),l.wo_fp8,bool(l.packed_bf16)},
               static_cast<const BF*>(l.streams_in),l.writer,l.next ? *l.next : Hbm5WideRead{},
               tmp,tmp+size_t(a.tokens)*D,tickets,a.tokens,
               partition_wo(a.tokens,l.wo_alignment),l.decode_rms?1:a.tokens};
    if (l.decode_rms && l.packed_bf16 && !l.wo_fp8.data && ordered_decode(a.tokens)) {
        if (a.tokens==16 && a.sequences==1 && a.parent_idx && !a.offsets &&
            narrow_enabled() && live_wo::eligible(out) &&
            !(reinterpret_cast<uintptr_t>(out.x)&3u)) {
            if (l.wo_alignment==2)
                wo17::gdp_wo_wide_write_groups<4,2,1,true,true><<<4*(OutTiles/2),384,0,s>>>(out);
            else live_wo::normal<4,false,2>(out,l.wo_alignment,s);
            return cudaGetLastError();
        }
        if ((a.tokens==4 || a.tokens==8) && narrow_enabled() && live_wo::eligible(out)) {
            if (l.wo_alignment==2 && !(reinterpret_cast<uintptr_t>(out.x)&3u))
                return wo17::segments(out,s);
            return live_wo::run(out,l.wo_alignment,s);
        }
        if (a.tokens>=20 && a.tokens<=124 && (a.tokens&7)==4 &&
            narrow_enabled() && live_wo::eligible(out)) {
            if (a.tokens<=60 && l.wo_alignment!=2) {
                live_wo::normal<4,false,2>(out,l.wo_alignment,s);
                return cudaGetLastError();
            }
            return middle_wo::tail<256>(out,l.wo_alignment,s);
        }
        if ((a.tokens>=192 || (a.tokens>=124 && (a.tokens&7))) && a.tokens<=512 && !(a.tokens&3))
            return hwo::output(out,l.wo_alignment,s);
        return ordered_output<4>(out,l.wo_alignment,s);
    }
    if (l.wo_fp8.data) return single_fp8::output(out,s,l.packed_bf16==decode_mx32);
    if (l.packed_bf16 && batch_enabled(a.tokens)) return dispatch_output<false>(out,s);
    return output_launch<false>(out,s);
}

cudaError_t grouped_input(const Hbm5GdpLayer& l,const Args& a,void* scratch,
                          unsigned* tickets,cudaStream_t s) {
    Input in{static_cast<const BF*>(l.streams_in),l.reader,l.shortcut ? *l.shortcut : Hbm5WideRead{},
             {static_cast<const BF*>(l.w_qkv_gate),l.qkv_fp8,bool(l.packed_bf16)},static_cast<const BF*>(l.w_decay_beta),
             static_cast<BF*>(const_cast<void*>(a.qkv_gate)),static_cast<BF*>(const_cast<void*>(a.decay_beta)),
             static_cast<uint8_t*>(scratch),tickets,a.tokens,a.use_pdl,
             partition(a.tokens,l.qkv_alignment,l.db_alignment),l.decode_rms?1:a.tokens};
    grouped::Segments m{a.offsets,a.sequences,a.tokens,l.qkv_alignment,l.db_alignment,a.error_bits};
    if (!l.packed_bf16 && l.qkv_fp8.data) return single_fp8::input(in,false,s,m);
    return grouped::input<false>({in,m},s);
}

cudaError_t grouped_output(const Hbm5GdpLayer& l,const Args& a,unsigned* tickets,cudaStream_t s) {
    BF* tmp=static_cast<BF*>(const_cast<void*>(a.qkv_gate));
    Output out{static_cast<const BF*>(a.pre_wo),{static_cast<const BF*>(l.w_o),l.wo_fp8,bool(l.packed_bf16)},
               static_cast<const BF*>(l.streams_in),l.writer,l.next ? *l.next : Hbm5WideRead{},
               tmp,tmp+size_t(a.tokens)*D,tickets,a.tokens,
               partition_wo(a.tokens,l.wo_alignment),l.decode_rms?1:a.tokens};
    grouped::Segments m{a.offsets,a.sequences,a.tokens,l.wo_alignment,l.db_alignment,a.error_bits};
    if (!l.packed_bf16 && l.wo_fp8.data) return single_fp8::output(out,s);
    return grouped::output(out,m,s);
}
} // namespace hbm5::gdp

extern "C" cudaError_t hbm5_gdp_pack_bf16(void* w,int n,int k,void* scratch,size_t bytes,
                                           cudaStream_t stream) {
    using namespace hbm5::gdp;
    if (!((n==P && k==D) || (n==D && k==O)) || !w || !scratch ||
        ((reinterpret_cast<uintptr_t>(w)|reinterpret_cast<uintptr_t>(scratch))&15))
        return cudaErrorInvalidValue;
    size_t size=size_t(n)*k*sizeof(BF);
    auto x=reinterpret_cast<uintptr_t>(w), y=reinterpret_cast<uintptr_t>(scratch);
    if (bytes<size || (x>y ? x-y : y-x)<size) return cudaErrorInvalidValue;
    pack_hmma<<<size/(sizeof(uint4)*Threads),Threads,0,stream>>>(
        static_cast<const BF*>(w),static_cast<uint4*>(scratch),k/16);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    return cudaMemcpyAsync(w,scratch,size,cudaMemcpyDeviceToDevice,stream);
}

extern "C" cudaError_t hbm5_gdp_pack_d4(const void* src,uint8_t* data,uint16_t* metadata,
                                           int n,int k,uint32_t* invalid,cudaStream_t s) {
    using namespace hbm5::gdp;
    if (!src || !data || !metadata || !invalid || !((n==P && k==D) || (n==D && k==O)) ||
        (reinterpret_cast<uintptr_t>(data)&15) || (reinterpret_cast<uintptr_t>(metadata)&1) ||
        (reinterpret_cast<uintptr_t>(src)&1) || (reinterpret_cast<uintptr_t>(invalid)&3))
        return cudaErrorInvalidValue;
    const size_t count=size_t(n)*k;
    d4::L4Weight dst{reinterpret_cast<uint4*>(data),reinterpret_cast<uint2*>(data+count),
                     reinterpret_cast<uint8_t*>(metadata)};
    d4::pack_l4<true><<<count/512,512,0,s>>>(static_cast<const BF*>(src),dst,k,invalid);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_gdp_pack_packet(const void* source,void* packet,size_t bytes,
                                 void* tmp,size_t scratch,unsigned* errors,cudaStream_t s) {
    return hbm5::gdp::pack_model_packet(0,source,packet,bytes,tmp,scratch,errors,s);
}

cudaError_t hbm5::gdp::pack_model_packet(int alignment,const void* source,void* packet,size_t bytes,
                                         void* tmp,size_t scratch,unsigned* errors,cudaStream_t s) {
    using namespace hbm5::gdp::packet12;
    const size_t tmp_bytes=size_t(quads)*4;
    if (!source || !packet || !tmp || !errors || bytes<HBM5_GDP_PACKET_BYTES ||
        (uintptr_t(source)&7) || (uintptr_t(packet)&15) || (uintptr_t(tmp)&3) ||
        (uintptr_t(errors)&3) || scratch<tmp_bytes) return cudaErrorInvalidValue;
    auto overlaps=[](const void* a,size_t na,const void* b,size_t nb){
        const auto xa=uintptr_t(a),xb=uintptr_t(b);
        return xa>xb ? xa-xb<nb : xb-xa<na;
    };
    const size_t src_bytes=size_t(P)*D*sizeof(BF);
    if (overlaps(packet,HBM5_GDP_PACKET_BYTES,tmp,tmp_bytes) ||
        overlaps(packet,HBM5_GDP_PACKET_BYTES,source,src_bytes) ||
        overlaps(packet,HBM5_GDP_PACKET_BYTES,errors,sizeof(unsigned)) ||
        overlaps(tmp,tmp_bytes,source,src_bytes) ||
        overlaps(tmp,tmp_bytes,errors,sizeof(unsigned)) ||
        overlaps(source,src_bytes,errors,sizeof(unsigned)))
        return cudaErrorInvalidValue;
    if (model_palette(alignment,packet)) return palette18::encode(source,packet,tmp,errors,s);
    return hbm5::gdp::slab12::encode<true>(source,packet,tmp,errors,s);
}

extern "C" cudaError_t hbm5_gdp_pack_lanes(Hbm5Fp8W source,void* lanes,size_t bytes,
                                             uint32_t* errors,cudaStream_t s) {
    using namespace hbm5::gdp;
    constexpr size_t count=size_t(P)*D;
    static_assert(HBM5_GDP_LANE_BYTES==count*2 && count%128==0);
    if (!source.data || !source.scale || !lanes || !errors || bytes<HBM5_GDP_LANE_BYTES ||
        ((uintptr_t(source.data)|uintptr_t(lanes))&15) || (uintptr_t(source.scale)&1) ||
        (uintptr_t(errors)&3)) return cudaErrorInvalidValue;
    auto overlaps=[&](const void* p,size_t n){
        auto x=uintptr_t(lanes),y=uintptr_t(p);
        return x>y ? x-y<n : y-x<HBM5_GDP_LANE_BYTES;
    };
    if (overlaps(source.data,count*3/2) || overlaps(source.scale,count/32) ||
        overlaps(errors,sizeof(uint32_t))) return cudaErrorInvalidValue;
    paired_codes::fill<4><<<count/128,128,0,s>>>(source,{static_cast<uint16_t*>(lanes)},errors);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_gdp_pack_wo_lanes(Hbm5Fp8W source,void* lanes,size_t bytes,
                                             uint32_t* errors,cudaStream_t s) {
    using namespace hbm5::gdp;
    constexpr size_t count=size_t(D)*O;
    static_assert(HBM5_GDP_WO_LANE_BYTES==count*2 && count%128==0);
    if (!source.data || !source.scale || !lanes || !errors || bytes<HBM5_GDP_WO_LANE_BYTES ||
        ((uintptr_t(source.data)|uintptr_t(lanes))&15) || (uintptr_t(source.scale)&1) ||
        (uintptr_t(errors)&3)) return cudaErrorInvalidValue;
    auto overlaps=[&](const void* p,size_t n){
        auto x=uintptr_t(lanes),y=uintptr_t(p);
        return x>y ? x-y<n : y-x<HBM5_GDP_WO_LANE_BYTES;
    };
    if (overlaps(source.data,count*3/2) || overlaps(source.scale,count/32) ||
        overlaps(errors,sizeof(uint32_t))) return cudaErrorInvalidValue;
    wo_lanes::fill_wo<<<count/128,128,0,s>>>(source,{static_cast<uint16_t*>(lanes)},errors);
    return cudaGetLastError();
}
