#include <cuda_fp4.h>
#include "vocab.hpp"
#include "../../quant_gemm/sm120_fp8.cuh"
#include <cuda_runtime.h>
#include <cfloat>

namespace hbm5::native {
namespace {
constexpr int K=3072, V=vocabulary, choices=512, bins=256, parts=128;
constexpr int group=8, per_part=V/parts;
static_assert(V==262144 && K%32==0 && choices%16==0 && per_part==2048);

// The draft uses the same 16x32 native register layout as the tiled
// target head, with one E8M0 byte per row rather than a half multiplier.
// A CTA owns 16 complete rows. Load every byte into registers before the
// first write, so retile never needs an auxiliary weight allocation.
constexpr int draft_warps=16, draft_k=K/32;
static_assert(K==3072 && draft_k%draft_warps==0 && shortlist%64==0);
__global__ void __launch_bounds__(draft_warps*32)
retile_draft(uint8_t* data,uint8_t* scale) {
    const int lane=threadIdx.x&31, g=lane>>2, p=lane&3;
    const int row=blockIdx.x*16+g;
    constexpr int iters=draft_k/draft_warps;
    uint4 payload[iters];
    unsigned factors[iters];
    #pragma unroll
    for (int j=0;j<iters;++j) {
        int b=threadIdx.x/32+j*draft_warps;
        AFrag raw=load_mx_a<false>(data,scale,K,row,row+8,b);
        payload[j]=make_uint4(raw.lo0,raw.lo1,raw.hi0,raw.hi1);
        factors[j]=raw.scale;
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<iters;++j) {
        int b=threadIdx.x/32+j*draft_warps;
        size_t t=fp8_tile(row,K,b);
        reinterpret_cast<uint4*>(data)[t*32+lane]=payload[j];
        if (p<2) {
            // Group four successive K blocks in one little-endian word so
            // QMMA can use its native constant byte selector.
            int si=((int(t)/4)*16+2*g+p)*4+(b&3);
            scale[si]=uint8_t(factors[j]);
        }
    }
}

template<int Byte>
__device__ __forceinline__ void draft_mma(float4& acc,uint4 a,uint2 b,
                                           unsigned as,unsigned bs) {
    constexpr uint16_t i=Byte,z=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y), "r"(as), "r"(bs), "h"(i), "h"(z));
}

// D8 only. 16 rows by one K32 per warp, two distinct rows per lane.
// BF16 weights remain intact. Store the two MMA fragments in paired nibbles.
__global__ void pack_draft4(const bf* w,const int* ids,uint2* packed,unsigned char* scales) {
    int tile=(4*blockIdx.x+threadIdx.x/32)/draft_k;
    int b=(4*blockIdx.x+threadIdx.x/32)%draft_k;
    int lane=threadIdx.x%32,g=lane/4,p=lane%4;
    unsigned v[2][2];
    #pragma unroll
    for (int u=0;u<2;++u) {
        const bf* a=w+size_t(ids[16*tile+g+8*u])*K+32*b+p*4;
        float z[2][4],peak=0;
        #pragma unroll
        for (int h=0;h<2;h++) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                z[h][i]=f32(a[h*16+i]);
                peak=fmaxf(peak,fabsf(z[h][i]));
            }
        }
        for(int off=2;off;off>>=1)peak=fmaxf(peak,__shfl_xor_sync(full,peak,off,4));
        // Permit up to 20% clipping to reduce rounding error for smaller values.
        unsigned e=ue8m0(peak*(448.f/7.5f));
        float inv=inv_ue8m0(e);
        if (!p) scales[((tile*draft_k/4+b/4)*16+g*2+u)*4+b%4]=uint8_t(e);
        #pragma unroll
        for (int h=0;h<2;h++) {
            unsigned x=0;
            #pragma unroll
            for (int i=0;i<2;i++){
                unsigned ab=__nv_cvt_float2_to_fp4x2(
                     make_float2(z[h][2*i]*inv,z[h][2*i+1]*inv),__NV_E2M1,cudaRoundNearest);
                x|=((ab&15)|((ab&240)<<4))<<(16*i);
            }
            v[u][h]=x;
        }
    }
    packed[(tile*draft_k+b)*32+lane]=make_uint2(v[0][0]|v[1][0]<<4,v[0][1]|v[1][1]<<4);
}
__device__ __forceinline__ uint4 spread4(uint2 a) {
    constexpr unsigned mask=0x3c3c3c3cu;
    return make_uint4((a.x<<2)&mask,(a.x>>2)&mask,(a.y<<2)&mask,(a.y>>2)&mask);
}
template<int Byte>
__device__ __forceinline__ void draft_mma(float4& acc,uint2 bits,uint2 b,
                                           unsigned as,unsigned bs) {
    const auto a=spread4(bits);
    constexpr uint16_t i=Byte,z=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y), "r"(as), "r"(bs), "h"(i), "h"(z));
}

// Keep all 96 QMMA products in ascending K order. The preceding activation
// quantizer and the following compact sampler retain their original formats.
template<bool Single,class Packed>
__global__ void __launch_bounds__(128) draft_mx8_tiled(Hbm5Mx8 x,
                const Packed* __restrict__ w,const uint8_t* __restrict__ scale,
                float* __restrict__ y,int rows,int columns) {
    const int lane=threadIdx.x&31, g=lane>>2, p=lane&3;
    const int tile=int(blockIdx.x)*4+int(threadIdx.x)/32;
    const int row=Single?0:min(int(blockIdx.y)*8+g,rows-1);
    const Packed* payload=w+tile*draft_k*32+lane;
    const auto* ws=reinterpret_cast<const unsigned*>(scale)+tile*(draft_k/4)*16+g*2+(p&1);
    const auto* xs=reinterpret_cast<const unsigned*>(x.scale)+row*(draft_k/4);
    const auto* xr=x.data+row*K+p*4;
    float4 acc{};
    #pragma unroll 3
    for (int block=0;block<draft_k/4;++block) {
        unsigned as=ws[block*16],bs=xs[block];
        const Packed* f=payload+block*128;
        const uint8_t* src=xr+block*128;
        if constexpr (Single) {
            // All eight B rows use the same 128 bytes for this group.
            // Lane p needs words p and p+4 of each successive K32.
            const unsigned x4=word(x.data+block*128+4*lane);
            draft_mma<0>(acc,f[0],{__shfl_sync(full,x4,p+0),
                                      __shfl_sync(full,x4,p+4)},as,bs);
            draft_mma<1>(acc,f[32],{__shfl_sync(full,x4,p+8),
                                      __shfl_sync(full,x4,p+12)},as,bs);
            draft_mma<2>(acc,f[64],{__shfl_sync(full,x4,p+16),
                                      __shfl_sync(full,x4,p+20)},as,bs);
            draft_mma<3>(acc,f[96],{__shfl_sync(full,x4,p+24),
                                      __shfl_sync(full,x4,p+28)},as,bs);
        } else {
            draft_mma<0>(acc,f[0],{word(src),word(src+16)},as,bs);
            draft_mma<1>(acc,f[32],{word(src+32),word(src+48)},as,bs);
            draft_mma<2>(acc,f[64],{word(src+64),word(src+80)},as,bs);
            draft_mma<3>(acc,f[96],{word(src+96),word(src+112)},as,bs);
        }
    }
    const int pos=int(blockIdx.y)*8+2*p;
    const int i=pos*columns+tile*16+g;
    if (Single?p==0:pos<rows) {
        y[i]=acc.x;
        y[i+8]=acc.z;
    }
    if (!Single && pos+1<rows) {
        y[i+columns]=acc.y;
        y[i+columns+8]=acc.w;
    }
}


struct alignas(16) Row {
    uint64_t cutoff;
    int coarse, count;
    float peak, floor;
    VocabNorm x;
    double tail, budget;
};

struct Workspace {
    uint8_t* base;
    size_t cursor=0;
    uint8_t* x;
    Row* row{};
    int *hist{}, *list{}, *selected{};
    float *exact{};
    template<class T> T* take(size_t n) {
        auto p=base?reinterpret_cast<T*>(base+cursor):nullptr;
        cursor+=(n*sizeof(T)+15)&~size_t(15);
        return p;
    }
    Workspace(void* memory,size_t rows,bool turbo):base(static_cast<uint8_t*>(memory)) {
        x=take<uint8_t>(rows*(2*K+K/32));
        if (turbo) return;
        row=take<Row>(rows);
        hist=take<int>(rows*parts*bins);
        list=take<int>(rows*V);
        selected=take<int>(rows*choices);
        exact=take<float>(rows*choices);
    }
};

__global__ void rank_ids(int32_t* out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<shortlist) out[i]=int(i);
}

// Gather and quantize directly from the global checkpoint rows, using
// the same per-32 UE8M0 and E4M3 conversion as the rank control.
__global__ void pack_selected(const bf* weights,const int32_t* ids,
                              uint8_t* data,uint8_t* scales) {
    constexpr int block_width=4*256;
    static_assert(K%block_width==0);
    const int row=blockIdx.x/(K/block_width);
    const int col=blockIdx.x%(K/block_width)*block_width+4*threadIdx.x;
    const bf* src=weights+size_t(ids[row])*K+col;
    quant4(f32(src[0]),f32(src[1]),f32(src[2]),f32(src[3]),data,scales,size_t(row)*K+col);
}

// The two vectors stored per row are upper bounds, rounded outwards. All
// reconstructed products are exact as binary64. Both bounds are measured
// against the actual packed bytes, including half-scale and clipping error.
__device__ __forceinline__ double sum_up(double x) {
    #pragma unroll
    for (int d=16;d;d/=2) x=__dadd_ru(x,__shfl_xor_sync(full,x,d));
    return x;
}
template<bool activation>
__device__ __forceinline__ VocabNorm norms(const bf* input,const uint8_t* data,
                                            const uint16_t* scale,int row,int rows) {
    const int lane=threadIdx.x&31;
    double original=0.,delta=0.;
    const size_t count=size_t(rows)*K;
    #pragma unroll 2
    for (int i=lane*2;i<K;i+=64) {
        const size_t j=size_t(row)*K+i;
        const size_t q=activation ? j : fp8_weight_index(row,K,i);
        const auto codes=unpack_fp8(*reinterpret_cast<const uint16_t*>(data+q));
        const auto src=*reinterpret_cast<const __nv_bfloat162*>(input+j);
        const float2 v=__bfloat1622float2(src);
        double a,b;
        if constexpr (activation) {
            const auto lo=unpack_fp8(*reinterpret_cast<const uint16_t*>(data+count+j));
            unsigned e=data[count*2+j/32];
            const double s=__uint_as_float(e<<23);
            a=(double(codes.x)+double(lo.x)*0.0625)*s;
            b=(double(codes.y)+double(lo.y)*0.0625)*s;
        } else {
            const double s=__half2float(__ushort_as_half(scale[fp8_scale_index(row,K,i/32)]));
            a=double(codes.x)*s;
            b=double(codes.y)*s;
        }
        original=__fma_ru(double(v.x),double(v.x),original);
        original=__fma_ru(double(v.y),double(v.y),original);
        // Round the absolute error away from zero before squaring.
        const double dx=a>v.x ? __dsub_ru(a,double(v.x)):__dsub_ru(double(v.x),a);
        const double dy=b>v.y ? __dsub_ru(b,double(v.y)):__dsub_ru(double(v.y),b);
        delta=__fma_ru(dx,dx,delta);
        delta=__fma_ru(dy,dy,delta);
    }
    return {__double2float_ru(__dsqrt_ru(sum_up(original))),
            __double2float_ru(__dsqrt_ru(sum_up(delta)))};
}
__global__ void weight_bounds(const bf* original,Hbm5Fp8W w,VocabNorm* norm) {
    const int row=blockIdx.x*4+threadIdx.x/32;
    const auto n=norms<false>(original,w.data,w.scale,row,V);
    if (!(threadIdx.x&31)) norm[row]=n;
}

// First pass coarse radix bins. Each SM120a warp computes 64 rows of the
// vocabulary, with all eight token columns sharing each loaded weight tile.
// Histogram shards are independent, with a single warp reduction per shard
// in the next stage. Saturating bins only affect work, never candidate rank.
__device__ __forceinline__ int bucket(float score) {
    return max(0,min(bins-1,__float2int_rd(score*8.f+64.f)));
}
// A single octet needs only one B fragment per lane and per K block.
// Store its two high words and two low words in one aligned vector. The
// normal path also writes the original planes for the exact norm check.
// Its transient interleaved copy occupies the future candidate-list arena.
constexpr int scan_tokens=8, scan_steps=K/32, scan_warps=4;
static_assert(scan_steps==96 && V%(scan_warps*64)==0);
template<bool Planar>
__global__ void small_prepare(const bf* x,uint8_t* packed,int rows,uint8_t* planar) {
    const int b=int(blockIdx.x)*scan_warps+int(threadIdx.x)/32;
    const int g=(threadIdx.x&31)/4,p=threadIdx.x&3;
    const int row=min(g,rows-1),i=row*K+b*32+p*4;
    const auto* v=reinterpret_cast<const RmsVec4*>(x+i);
    const auto a=v[0],d=v[4];
    float peak=fmaxf(peak4_fp8(a),peak4_fp8(d));
    peak=fmaxf(peak,__shfl_xor_sync(full,peak,2,4));
    peak=fmaxf(peak,__shfl_xor_sync(full,peak,1,4));
    unsigned e=ue8m0(peak);
    float inv=inv_ue8m0(e);
    auto lo=split4_fp8(a,inv),hi=split4_fp8(d,inv);
    if (g>=rows) return;
    const int q=b*rows+g, n=K*rows;
    reinterpret_cast<uint4*>(packed)[q*4+p]=make_uint4(lo.x,hi.x,lo.y,hi.y);
    if (!p) packed[2*n+q]=uint8_t(e);
    if constexpr (Planar) {
        *reinterpret_cast<unsigned*>(planar+i)=lo.x;
        *reinterpret_cast<unsigned*>(planar+i+16)=hi.x;
        *reinterpret_cast<unsigned*>(planar+n+i)=lo.y;
        *reinterpret_cast<unsigned*>(planar+n+i+16)=hi.y;
        if (!p) planar[2*n+i/32]=uint8_t(e);
    }
}

// One warp streams F adjacent 16-row weight tiles. Two native products
// use a single loaded A fragment and independent fresh FP32 accumulators.
// Keep the same high-plus-residual arithmetic and the same K order.
template<bool Histogram,int F>
__global__ void __launch_bounds__(128)
small_scan(const uint4* __restrict__ data,const __half2* __restrict__ factors,
           const uint8_t* __restrict__ packed,float* __restrict__ out,
           int rows,int* histogram,int* errors,
           const bf* original,const uint8_t* planar,Row* metadata) {
    // Independent leading CTAs use the same one-warp FP64 accumulation
    // as the old threshold stage. They depend only on the completed
    // activation pack. No ordering among CTAs is needed for correctness.
    const int reserved=Histogram ? 2:0;
    if constexpr (Histogram) {
        if (int(blockIdx.x)<reserved) {
            const int row=int(blockIdx.x)*scan_warps+int(threadIdx.x)/32;
            if (row<rows) {
                const auto value=norms<true>(original,planar,nullptr,row,rows);
                if (!(threadIdx.x&31)) metadata[row].x=value;
            }
            return;
        }
    }
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int tile=((int(blockIdx.x)-reserved)*scan_warps+int(threadIdx.x)/32)*F;
    const int col=tile*16+g;
    const int r=min(g,rows-1);
    const uint4* codes=reinterpret_cast<const uint4*>(packed)+r*4+p;
    const uint8_t* scales=packed+rows*(2*K)+r;
    const uint4* values=data+tile*(scan_steps*32)+lane;
    const __half2* mult=factors+tile*(scan_steps*8)+g;
    float4 acc[F]={};
    #pragma unroll 3
    for (int b=0;b<scan_steps;++b) {
        const uint4 input=codes[b*rows*4];
        const unsigned e=scales[b*rows];
        #pragma unroll
        for (int j=0;j<F;++j) {
            int k=b+j*scan_steps;
            const uint4 raw=values[k*32];
            AFrag a{raw.x,raw.y,raw.z,raw.w,127};
            float2 s=__half22float2(mult[k*8]);
            float4 hi{},lo{};
            mx_mma<false>(hi,a,{input.x,input.y,e});
            mx_mma<false>(lo,a,{input.z,input.w,e});
            acc[j].x=fmaf(hi.x+lo.x*0.0625f,s.x,acc[j].x);
            acc[j].y=fmaf(hi.y+lo.y*0.0625f,s.x,acc[j].y);
            acc[j].z=fmaf(hi.z+lo.z*0.0625f,s.y,acc[j].z);
            acc[j].w=fmaf(hi.w+lo.w*0.0625f,s.y,acc[j].w);
        }
    }
    #pragma unroll
    for (int j=0;j<F;++j) {
        int id=col+16*j;
        #pragma unroll
        for (int z=0;z<2;++z) if (2*p+z<rows) {
            int row=2*p+z;
            float a=z?acc[j].y:acc[j].x,b=z?acc[j].w:acc[j].z;
            out[row*V+id]=a;
            out[row*V+id+8]=b;
            if constexpr (Histogram) {
                if (!isfinite(a) || !isfinite(b)) atomicOr(errors,ERR_LOGITS);
                int* h=histogram+(row*parts+id/per_part)*bins;
                atomicAdd(h+bucket(a),1);
                atomicAdd(h+bucket(b),1);
            }
        }
    }
}

template<bool Histogram>
cudaError_t dispatch_small(const VocabWeights& w,const uint16_t* x,Workspace a,float* y,
                           int rows,int* errors,cudaStream_t s) {
    constexpr int fragments=2;
    static_assert(V%(16*fragments*scan_warps)==0);
    uint8_t* packed=Histogram?reinterpret_cast<uint8_t*>(a.list):a.x;
    small_prepare<Histogram><<<scan_steps/scan_warps,128,0,s>>>(
        reinterpret_cast<const bf*>(x),packed,rows,a.x);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    small_scan<Histogram,fragments><<<V/(16*fragments*scan_warps)+(Histogram?2:0),128,0,s>>>(
        reinterpret_cast<const uint4*>(w.target.data),
        reinterpret_cast<const __half2*>(w.target.scale),packed,y,rows,a.hist,errors,
        reinterpret_cast<const bf*>(x),a.x,a.row);
    return cudaPeekAtLastError();
}

// A consecutive group of octets shares a single loaded A fragment. Put
// adjacent token CTAs on the same weight tiles before moving to another
// vocabulary range. Prepared inputs are K-major in this private buffer.
template<bool Planar>
__global__ void batch_prepare(const bf* x,uint8_t* packed,int rows,uint8_t* planar) {
    const int b=blockIdx.x*scan_warps+threadIdx.x/32;
    const int g=blockIdx.y*8+((threadIdx.x&31)>>2),p=threadIdx.x&3;
    const int row=min(g,rows-1),i=row*K+b*32+p*4;
    const auto* v=reinterpret_cast<const RmsVec4*>(x+i);
    const auto a=v[0],d=v[4];
    float peak=fmaxf(peak4_fp8(a),peak4_fp8(d));
    peak=fmaxf(peak,__shfl_xor_sync(full,peak,2,4));
    peak=fmaxf(peak,__shfl_xor_sync(full,peak,1,4));
    unsigned e=ue8m0(peak);
    float inv=inv_ue8m0(e);
    auto lo=split4_fp8(a,inv),hi=split4_fp8(d,inv);
    if (g>=rows) return;
    const int q=b*rows+g,n=K*rows;
    reinterpret_cast<uint4*>(packed)[q*4+p]=make_uint4(lo.x,hi.x,lo.y,hi.y);
    if (!p) packed[2*n+q]=uint8_t(e);
    if constexpr (Planar) {
        *reinterpret_cast<unsigned*>(planar+i)=lo.x;
        *reinterpret_cast<unsigned*>(planar+i+16)=hi.x;
        *reinterpret_cast<unsigned*>(planar+n+i)=lo.y;
        *reinterpret_cast<unsigned*>(planar+n+i+16)=hi.y;
        if (!p) planar[2*n+i/32]=uint8_t(e);
    }
}

template<bool Histogram,int M,int N,bool Overlap=true>
__global__ void __launch_bounds__(128)
batch_scan(const uint4* __restrict__ data,const __half2* __restrict__ factors,
           const uint8_t* __restrict__ packed,float* __restrict__ out,
           int rows,int* histogram,int* errors,
           const bf* original,const uint8_t* planar,Row* metadata) {
    // Independent leading CTAs use the same one-warp FP64 accumulation
    // as the old threshold stage. They depend only on the completed
    // activation pack. No ordering among CTAs is needed for correctness.
    const int reserved=Histogram && Overlap ? int(gridDim.y)-V/(16*N*scan_warps):0;
    if constexpr (Histogram && Overlap) {
        if (int(blockIdx.y)<reserved) {
            const int row=int(blockIdx.x+gridDim.x*blockIdx.y)*scan_warps+int(threadIdx.x)/32;
            if (row<rows) {
                const auto value=norms<true>(original,planar,nullptr,row,rows);
                if (!(threadIdx.x&31)) metadata[row].x=value;
            }
            return;
        }
    }
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int tile=((int(blockIdx.y)-reserved)*scan_warps+int(threadIdx.x)/32)*N;
    const int col=tile*16+g;
    const int t=blockIdx.x*(8*M);
    const uint4* codes=reinterpret_cast<const uint4*>(packed)+p;
    const uint8_t* scales=packed+rows*2*K;
    const uint4* values=data+tile*(scan_steps*32)+lane;
    const __half2* mult=factors+tile*(scan_steps*8)+g;
    float4 acc[M][N]={};
    #pragma unroll 2
    for (int b=0;b<scan_steps;++b) {
        uint4 raw[N];
        __half2 factor[N];
        #pragma unroll
        for (int j=0;j<N;++j) {
            const int k=b+j*scan_steps;
            raw[j]=values[k*32];
            factor[j]=mult[k*8];
        }
        #pragma unroll
        for (int m=0;m<M;++m) {
            const int offset=b*rows+min(t+g+m*8,rows-1);
            const uint4 input=codes[offset*4];
            const unsigned e=scales[offset];
            #pragma unroll
            for (int j=0;j<N;++j) {
                AFrag a{raw[j].x,raw[j].y,raw[j].z,raw[j].w,127};
                float2 s=__half22float2(factor[j]);
                float4 hi{},lo{};
                mx_mma<false>(hi,a,{input.x,input.y,e});
                mx_mma<false>(lo,a,{input.z,input.w,e});
                acc[m][j].x=fmaf(hi.x+lo.x*0.0625f,s.x,acc[m][j].x);
                acc[m][j].y=fmaf(hi.y+lo.y*0.0625f,s.x,acc[m][j].y);
                acc[m][j].z=fmaf(hi.z+lo.z*0.0625f,s.y,acc[m][j].z);
                acc[m][j].w=fmaf(hi.w+lo.w*0.0625f,s.y,acc[m][j].w);
            }
        }
    }
    #pragma unroll
    for (int m=0;m<M;++m) {
        #pragma unroll
        for (int j=0;j<N;++j) {
            int id=col+16*j;
            #pragma unroll
            for (int z=0;z<2;++z) {
                int row=t+m*8+2*p+z;
                if (row>=rows) continue;
                float a=z?acc[m][j].y:acc[m][j].x,b=z?acc[m][j].w:acc[m][j].z;
                out[size_t(row)*V+id]=a;
                out[size_t(row)*V+id+8]=b;
                if constexpr (Histogram) {
                    if (!isfinite(a) || !isfinite(b)) atomicOr(errors,ERR_LOGITS);
                    int* h=histogram+(row*parts+id/per_part)*bins;
                    atomicAdd(h+bucket(a),1);
                    atomicAdd(h+bucket(b),1);
                }
            }
        }
    }
}

template<bool Histogram,int M,int N,bool Overlap=true>
cudaError_t dispatch_batch(const VocabWeights& w,const uint16_t* x,Workspace a,float* y,
                           int rows,int* errors,cudaStream_t s) {
    static_assert(V%(16*N*scan_warps)==0 && per_part%(16*N)==0);
    uint8_t* packed=Histogram?reinterpret_cast<uint8_t*>(a.list):a.x;
    batch_prepare<Histogram><<<dim3(scan_steps/scan_warps,(rows+7)/8),128,0,s>>>(
        reinterpret_cast<const bf*>(x),packed,rows,a.x);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    const int col_tiles=(rows+8*M-1)/(8*M);
    const int leading=Histogram && Overlap ? (rows+4*col_tiles-1)/(4*col_tiles):0;
    dim3 grid(col_tiles,V/(16*N*scan_warps)+leading);
    batch_scan<Histogram,M,N,Overlap><<<grid,128,0,s>>>(
        reinterpret_cast<const uint4*>(w.target.data),
        reinterpret_cast<const __half2*>(w.target.scale),packed,y,rows,a.hist,errors,
        reinterpret_cast<const bf*>(x),a.x,a.row);
    return cudaPeekAtLastError();
}

// Calibrated on real output weights and 256 frozen target and MTP activations.
// Preserve K order within a logit while reusing a weight tile across octets.
template<bool Histogram>
cudaError_t scan_tiled(const VocabWeights& w,const uint16_t* x,Workspace a,float* y,
                       int rows,int* errors,cudaStream_t s) {
    if (rows<=scan_tokens) return dispatch_small<Histogram>(w,x,a,y,rows,errors,s);
    // Paired controls measured a shorter 9..32 path when the
    // bound stays in the histogram CTA. Keep every other width overlapped.
    if constexpr (Histogram) {
        if (rows<=16) return dispatch_batch<true,2,4,false>(w,x,a,y,rows,errors,s);
        if (rows<=32) return dispatch_batch<true,4,2,false>(w,x,a,y,rows,errors,s);
    } else if (rows<=32) return dispatch_batch<false,2,4>(w,x,a,y,rows,errors,s);
    if (rows<=64) return dispatch_batch<Histogram,4,2>(w,x,a,y,rows,errors,s);
    return dispatch_batch<Histogram,8,2>(w,x,a,y,rows,errors,s);
}

// Consume the scanned histogram before reusing two integers per row for
// the actual and expected count strictly above the boundary bucket.
// Every higher bucket is guaranteed to fit. Only the boundary needs ranking.
__device__ __forceinline__ int* counts(Workspace a,int row) {
    return a.hist+size_t(row)*parts*bins;
}
template<bool Overlap>
__global__ void coarse_threshold(Workspace a,const bf* x) {
    static_assert(parts==128 && bins==256);
    __shared__ int totals[bins];
    __shared__ int4 partial[bins];
    const int t=threadIdx.x,i=blockIdx.x;
    // Four independent stripes with 16-byte lanes. The lane sums cover
    // disjoint histogram partitions and all integer counts fit in 32 bits.
    if (!Overlap && t>=256) {
        auto value=norms<true>(x,a.x,nullptr,i,gridDim.x);
        if (t==256) a.row[i].x=value;
    } else {
        const auto* bins4=reinterpret_cast<const int4*>(counts(a,i));
        int4 acc{};
        #pragma unroll 8
        for (int j=0;j<32;++j) {
            int4 a=bins4[t+j*256];
            acc.x+=a.x; acc.y+=a.y; acc.z+=a.z; acc.w+=a.w;
        }
        partial[t]=acc;
    }
    __syncthreads();
    if (t<64) {
        int4 n=partial[t];
        #pragma unroll
        for (int j=1;j<4;++j) {
            int4 v=partial[t+j*64];
            n.x+=v.x; n.y+=v.y; n.z+=v.z; n.w+=v.w;
        }
        totals[4*t]=n.x; totals[4*t+1]=n.y;
        totals[4*t+2]=n.z; totals[4*t+3]=n.w;
    }
    __syncthreads();
    if (t>=32 && t<64) {
        const int lane=t&31;
        int need=choices;
        for (int base=bins-32;base>=0;base-=32) {
            const int own=totals[base+lane];
            const int width=__reduce_add_sync(full,own);
            if (need>width) {
                need-=width;
                continue;
            }
            int sum=own;
            #pragma unroll
            for (int d=16;d;d>>=1) {
                int more=__shfl_down_sync(full,sum,d);
                if (lane+d<32) sum+=more;
            }
            if (sum>=need && sum-own<need) {
                a.row[i].coarse=base+lane;
                a.row[i].count=0;
                int* c=counts(a,i);
                c[0]=0;
                c[1]=choices-need+(sum-own);
            }
            break;
        }
    }
}
__device__ __forceinline__ void compact(bool include,int id,int* list,int* size) {
    const int lane=threadIdx.x&31;
    const unsigned ballot=__ballot_sync(full,include);
    if (!ballot) return;
    int base=0;
    if (lane==0) base=atomicAdd(size,__popc(ballot));
    base=__shfl_sync(full,base,0);
    if (include) list[base+__popc(ballot&((1u<<lane)-1))]=id;
}
__global__ void coarse_list(Workspace a,const float* logits) {
    const int row=blockIdx.y,threshold=a.row[row].coarse;
    #pragma unroll
    for (int k=0;k<per_part;k+=256) {
        const int j=blockIdx.x*per_part+threadIdx.x+k;
        const int digit=bucket(logits[size_t(row)*V+j]);
        compact(digit>threshold,j,a.selected+row*choices,counts(a,row));
        compact(digit==threshold,j,a.list+size_t(row)*V,&a.row[row].count);
    }
}

// The key orders all finite scores and breaks exact ties by ascending ID.
// Shared-memory broadcast gives every boundary member its exact rank. The
// full descending radix handles wide buckets, including a 262144-way tie.
__global__ void warp_top512(Workspace a,const float* logits,int* errors) {
    __shared__ int bin[256], need, selected;
    __shared__ uint64_t prefix, keys[256];
    const int row=blockIdx.x,t=threadIdx.x;
    const int* list=a.list+size_t(row)*V;
    const float* x=logits+size_t(row)*V;
    const int n=a.row[row].count;
    const int* c=counts(a,row);
    const int higher=c[0];
    if (higher!=c[1] || higher<0 || higher>=choices || n<choices-higher || n>V) {
        if (!t) atomicOr(errors,ERR_LOGITS);
        return;
    }
    if (n<=256) {
        const int id=t<n ? list[t]:0;
        const uint64_t key=t<n ? logit_key(__float_as_uint(x[id]),id):0;
        keys[t]=key;
        __syncthreads();
        if (!t) a.row[row].count=0;
        if (t>=n) return;
        int rank=higher;
        #pragma unroll 8
        for (int j=0;j<n;++j) rank+=int(keys[j]>key);
        if (rank<choices) a.selected[row*choices+rank]=id;
        if (rank==choices-1) a.row[row].cutoff=key;
        return;
    }
    if (!t) {need=choices-higher;prefix=0;selected=higher;}
    for (int shift=48;shift>=0;shift-=8) {
        bin[t]=0;
        __syncthreads();
        const uint64_t mask=~uint64_t{0}<<(shift+8);
        for (int j=t;j<n;j+=256) {
            int id=list[j];
            const uint64_t key=logit_key(__float_as_uint(x[id]),id);
            if ((key&mask)==prefix) atomicAdd(bin+((key>>shift)&255),1);
        }
        __syncthreads();
        if (!t) {
            for (int j=255;j>=0;--j) {
                if (need<=bin[j]) {prefix|=uint64_t(j)<<shift; break;}
                need-=bin[j];
            }
        }
        __syncthreads();
    }
    for (int j=t;j<n;j+=256) {
        const int id=list[j];
        if (logit_key(__float_as_uint(x[id]),id)>=prefix) {
            int index=atomicAdd(&selected,1);
            if (index<choices) a.selected[row*choices+index]=id;
        }
    }
    __syncthreads();
    if (!t) {
        if (selected!=choices) atomicOr(errors,ERR_LOGITS);
        a.row[row].cutoff=prefix;
        a.row[row].count=0;
    }
}

// A sparse group is scored from its compact list. A nearly complete
// group instead reuses contiguous weight tiles across up to eight groups.
// The bitset reproduces the original union exactly, including any holes.
constexpr int dense_floor=V-choices, mask_columns=V/32;
static_assert(1+mask_columns<=parts*bins && V%32==0);
__device__ __forceinline__ int* extra_map(Workspace a,int rows,int octet) {
    return a.hist+rows+octet*mask_columns;
}
__device__ __forceinline__ void extra_compact(bool include,int id,int* list,
                                               int* size,int* map) {
    const int lane=threadIdx.x&31;
    const unsigned ballot=__ballot_sync(full,include);
    if (!lane) map[id/32]=int(ballot);
    if (!ballot) return;
    int base=0;
    if (!lane) base=atomicAdd(size,__popc(ballot));
    base=__shfl_sync(full,base,0);
    if (include) list[base+__popc(ballot&((1u<<lane)-1))]=id;
}
__device__ __forceinline__ void ordered_mma(float4& acc,uint4 w,uint2 x) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x.x),"r"(x.y));
}
// Once certification has consumed the activation planes, reuse their storage
// for BF16 B fragments. Each eight-token group is contiguous in K16 order.
// A partial final group occupies only its actual rows.
__device__ __forceinline__ void pack_exact(Workspace a,const uint16_t* x,int rows) {
    const int row=blockIdx.x,begin=row&~7,count=min(group,rows-begin);
    const unsigned* src=reinterpret_cast<const unsigned*>(x+row*K);
    auto* dst=reinterpret_cast<uint2*>(a.x)+begin*(K/4)+(row&7)*4;
    #pragma unroll
    for (int j=threadIdx.x;j<K/4;j+=choices) {
        const int k=j>>2,p=j&3;
        dst[k*count*4+p]={src[k*8+p],src[k*8+4+p]};
    }
}

template<int Step>
struct alignas(16) RescoreStage {
    static_assert(Step==32 || Step==64);
    static constexpr int pitch=Step/8;
    uint4 v[16*pitch];

    // Four consecutive 16-byte vectors per half-row for K32, eight for
    // K64. Swizzle to give ldmatrix all 32 shared banks per 8-row group.
    static __device__ __forceinline__ int offset(int row,int col) {
        return row*pitch+(col^((row&7)/(8/pitch)));
    }
    __device__ __forceinline__ void load(const bf* w,int id0,int id1,int col) {
        const int lane=threadIdx.x&31;
        #pragma unroll
        for (int j=0;j<pitch/2;++j) {
            const int r=lane/pitch+j*(32/pitch),c=lane%pitch;
            int id=j<pitch/4 ? id0:id1;
            if constexpr (Step==64) id=__shfl_sync(full,id,4*(r&7));
            const auto* src=w+size_t(id)*K+col+c*8;
            unsigned dst=unsigned(__cvta_generic_to_shared(v+offset(r,c)));
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                         :: "r"(dst),"l"(src): "memory");
        }
    }
    __device__ __forceinline__ uint4 fragment(int i) const {
        const int lane=threadIdx.x&31;
        const auto* ptr=v+offset(lane&15,2*i+(lane>>4));
        unsigned src=unsigned(__cvta_generic_to_shared(ptr));
        uint4 a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w): "r"(src): "memory");
        return a;
    }
};

// Independent warp double buffers. The first warp barrier acquires all
// lane copies. The second protects the read stage from a future overwrite.
// No output atomics or alternative FP32 association, including sparse tails.
template<int M,int N,int Step>
__device__ __forceinline__ void staged_rescore(float4 (&acc)[M][N],const bf* w,
        Workspace a,int id0,int id1,int base,int rows,unsigned active) {
    static_assert(K%Step==0 && M<=8 && N<=4);
    __shared__ RescoreStage<Step> shared[4][2][N];
    auto& buffers=shared[threadIdx.x/32];
    constexpr int chunks=K/Step;
    const int lane=threadIdx.x&31;
    const uint2* src[M];
    int stride[M];
    #pragma unroll
    for (int m=0;m<M;++m) {
        int row=min((base+m)*group+lane/4,rows-1);
        stride[m]=min(group,rows-(row&~7))*4;
        src[m]=reinterpret_cast<const uint2*>(a.x)+(row&~7)*(K/4)+(row&7)*4+(lane&3);
    }
    #pragma unroll
    for (int p=0;p<2;++p) {
        #pragma unroll
        for (int n=0;n<N;++n) buffers[p][n].load(w,id0+16*n,id1+16*n,p*Step);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    #pragma unroll 1
    for (int i=0;i<chunks;++i) {
        if (i+1<chunks) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        uint4 weights[N][Step/16];
        #pragma unroll
        for (int n=0;n<N;++n) {
            #pragma unroll
            for (int k=0;k<Step/16;++k) weights[n][k]=buffers[i&1][n].fragment(k);
        }
        __syncwarp();
        if (i+2<chunks) {
            #pragma unroll
            for (int n=0;n<N;++n)
                buffers[i&1][n].load(w,id0+16*n,id1+16*n,(i+2)*Step);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        #pragma unroll
        for (int m=0;m<M;++m) {
            if constexpr (M>1) if (!(active&(1u<<m))) continue;
            #pragma unroll
            for (int k=0;k<Step/16;++k) {
                uint2 x=src[m][(i*(Step/16)+k)*stride[m]];
                #pragma unroll
                for (int n=0;n<N;++n) ordered_mma(acc[m][n],weights[n][k],x);
            }
        }
    }
}

template<int M,int N>
__global__ void rescore_dense(const bf* __restrict__ w,
                               float* __restrict__ out,int rows,Workspace a) {
    static_assert(V%(64*N)==0 && K%16==0 && group==8 && M<=8);
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3;
    const int base=blockIdx.y*M;
    unsigned active=0;
    #pragma unroll
    for (int m=0;m<M;++m) {
        if ((base+m)*group<rows && a.row[base+m].count>=dense_floor)
            active|=1u<<m;
    }
    if (!active) return;
    const int warp=int(blockIdx.x)*4+int(threadIdx.x)/32;
    for (int tile=warp*16*N;tile<V;tile+=gridDim.x*64*N) {
        float4 acc[M][N]={};
        staged_rescore<M,N,64>(acc,w,a,tile+g,tile+g+8,base,rows,active);
        #pragma unroll
        for (int m=0;m<M;++m) {
            if (!(active&(1u<<m))) continue;
            int row=(base+m)*group+2*p;
            auto map=extra_map(a,rows,base+m);
            #pragma unroll
            for (int n=0;n<N;++n) {
                int id=tile+n*16+g;
                unsigned mask=unsigned(map[id/32])>>(id&31);
                auto t=acc[m][n];
                if (row<rows) {
                    if (mask&1u) out[size_t(row)*V+id]=t.x;
                    if (mask&256u) out[size_t(row)*V+id+8]=t.z;
                }
                if (row+1<rows) {
                    if (mask&1u) out[size_t(row+1)*V+id]=t.y;
                    if (mask&256u) out[size_t(row+1)*V+id+8]=t.w;
                }
            }
        }
    }
}
template<int M,int N>
void dense_launch(const VocabWeights& w,float* y,int rows,
                  Workspace a,cudaStream_t stream) {
    rescore_dense<M,N><<<dim3(512,(rows+8*M-1)/(8*M)),128,0,stream>>>(
        reinterpret_cast<const bf*>(w.bf16),y,rows,a);
}

// Eight candidates per warp increase parallelism at small widths.
// All 16 rows of operand A repeat the exact same hidden row. Operand B
// holds the eight selected checkpoint rows as columns of the product.
__global__ void first_columns(const bf* w,const bf* x,Workspace a) {
    const int row=blockIdx.y,lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int base=row*choices+blockIdx.x*8;
    const int id=a.selected[base+g];
    auto b=reinterpret_cast<const unsigned*>(w+size_t(id)*K)+p;
    auto r=reinterpret_cast<const unsigned*>(x+size_t(row)*K)+p;
    float4 acc{};
    #pragma unroll 8
    for (int i=0;i<K/2;i+=8) {
        const unsigned u=r[i],v=r[i+4];
        ordered_mma(acc,{u,u,v,v},{b[i],b[i+4]});
    }
    if (!g) {
        a.exact[base+2*p]=acc.x;
        a.exact[base+2*p+1]=acc.y;
    }
}

// Ordered HMMA fragments are shared by dense diagnostics, sparse rescoring,
// and every expansion. Every path uses the same checkpoint rows and the
// same K traversal, including at c=1 and for an incomplete last octet.
enum class Exact { Dense, First, Extra };
template<Exact kind>
__global__ void rescore(const bf* w,const bf* x,float* out,int rows,Workspace a) {
    constexpr bool first=kind==Exact::First;
    constexpr bool extra=kind==Exact::Extra;
    const int t=first?blockIdx.y:group*blockIdx.y;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int n=first?choices:(extra?a.row[blockIdx.y].count:V);
    if constexpr (extra) if (n>=dense_floor) return;
    const int input=first?t:min(t+g,rows-1);
    constexpr int warps=first?1:4;
    for (int col=(blockIdx.x*warps+threadIdx.x/32)*16;col<n;col+=gridDim.x*warps*16) {
        const int a0=col+g, a1=a0+8;
        int id0=a0,id1=a1;
        if constexpr (first) {
            id0=a.selected[t*choices+a0];
            id1=a.selected[t*choices+a1];
        } else if constexpr (extra) {
            const int* list=a.list+size_t(blockIdx.y)*V;
            id0=list[min(a0,n-1)];
            id1=list[min(a1,n-1)];
        }
        float4 acc{};
        if constexpr (extra) {
            float4 packed[1][1]={};
            staged_rescore<1,1,64>(packed,w,a,id0,id1,blockIdx.y,rows,1);
            acc=packed[0][0];
        } else {
            #pragma unroll 4
            for (int k=0;k<K;k+=16)
                bf_mma(acc,w+size_t(id0)*K+k,w+size_t(id1)*K+k,x+size_t(input)*K+k);
        }
        if constexpr (first) {
            if (!p) {
                a.exact[t*choices+a0]=acc.x;
                a.exact[t*choices+a1]=acc.z;
            }
        } else {
            int r=t+2*p;
            if (r<rows) {
                if (a0<n) out[size_t(r)*V+id0]=acc.x;
                if (a1<n) out[size_t(r)*V+id1]=acc.z;
            }
            if (r+1<rows) {
                if (a0<n) out[size_t(r+1)*V+id0]=acc.y;
                if (a1<n) out[size_t(r+1)*V+id1]=acc.w;
            }
        }
    }
}

__global__ void candidate_limits(Workspace a,Sampling p,int stride) {
    auto* errors=p.errors;
    const int row=blockIdx.x,t=threadIdx.x;
    __shared__ float lo[8], hi[8];
    const float* vals=a.exact+row*choices;
    float u=vals[t],v=vals[t+256];
    if (!isfinite(u) || !isfinite(v)) atomicOr(errors,ERR_LOGITS);
    float minv=fminf(u,v),maxv=fmaxf(u,v);
    #pragma unroll
    for (int d=16;d;d/=2) {
        minv=fminf(minv,__shfl_xor_sync(full,minv,d));
        maxv=fmaxf(maxv,__shfl_xor_sync(full,maxv,d));
    }
    if (!(t&31)) {lo[t/32]=minv;hi[t/32]=maxv;}
    __syncthreads();
    Row& r=a.row[row];
    if (!t) {
        #pragma unroll
        for (int j=1;j<8;++j) {minv=fminf(minv,lo[j]);maxv=fmaxf(maxv,hi[j]);}
        r.floor=minv;
        r.peak=maxv;
        r.budget=0.;
        r.tail=0.;
    }
    const auto& s=p.seq[p.slots[row/(stride*p.branches)]];
    if (!s.temperature || s.min_p || s.top_p>.99f || (s.top_k && s.top_k<choices)) return;
    // Descend the very same mass-and-token radix as the sampler on the
    // exact head, then bound the possible perturbation of its last token.
    __shared__ double hist[256],total,need;
    __shared__ uint64_t prefix;
    if (!t) prefix=0;
    __syncthreads();
    const float m0=expf(__fdiv_rn(u-r.peak,s.temperature));
    const float m1=expf(__fdiv_rn(v-r.peak,s.temperature));
    const int* ids=a.selected+row*choices;
    const uint64_t k0=mass_key(__float_as_uint(m0),ids[t]);
    const uint64_t k1=mass_key(__float_as_uint(m1),ids[t+256]);
    for (int shift=48;shift>=0;shift-=8) {
        hist[t]=0.;
        __syncthreads();
        const uint64_t mask=~uint64_t{0}<<(shift+8);
        if ((k0&mask)==prefix && m0>0) atomicAdd(hist+((k0>>shift)&255),double(m0));
        if ((k1&mask)==prefix && m1>0) atomicAdd(hist+((k1>>shift)&255),double(m1));
        __syncthreads();
        if (!t) {
            if (shift==48) {
                double sum=0.;
                for (int i=0;i<256;++i) sum+=hist[i];
                total=sum;
                need=total*s.top_p;
            }
            int digit=mass_digit(hist,need);
            if (digit<0) {atomicOr(errors,ERR_LOGITS);digit=0;}
            prefix|=uint64_t(digit)<<shift;
        }
        __syncthreads();
    }
    if (!t) r.budget=nucleus_room(need,__uint_as_float(unsigned(prefix>>24)),total,s.top_p);
}

// |dot(w,x)-dot(wq,xq)| <= ||w-wq|| ||x|| + ||wq|| ||x-xq||.
// Outward rounding and a guard for both dot-product reduction orders protect
// scores close to a threshold. The guard 2^-8 exceeds even 3072 successive
// reductions at 2^-20 times the product norm, plus the final FP32 FMAs.
// Outside normal range, missing a finite bound forces explicit BF16 work.
__device__ __forceinline__ float upper_score(const Row& r,VocabNorm w,float approx) {
    VocabNorm x=r.x;
    float wq=__fadd_ru(w.original,w.delta);
    float xq=__fadd_ru(x.original,x.delta);
    float quant=__fmaf_ru(w.delta,x.original,__fmul_ru(wq,x.delta));
    float guard=__fmaf_ru(__fmul_ru(wq,xq),0x1p-8f,0x1p-18f);
    return __fadd_ru(approx,__fadd_ru(quant,guard));
}

// Bound the complete tail, even for a top-k request. The positive safety
// factor covers expf and the roundoff of at most 8192 binary64 atomics.
// A possible peak change invalidates certification, as does any nonfinite
// bound. Ordinary positive min-p and greedy requests require no tail work.
__global__ void bound_tail(Workspace a,const VocabNorm* norm,const float* logits,
                           Sampling p,int stride) {
    const int row=blockIdx.y;
    Row& r=a.row[row];
    if (!(r.budget>0.)) return;
    const auto& s=p.seq[p.slots[row/(stride*p.branches)]];
    double tail=0.;
    #pragma unroll 2
    for (int d=0;d<per_part;d+=256) {
        int id=blockIdx.x*per_part+threadIdx.x+d;
        float y=logits[size_t(row)*V+id];
        if (logit_key(__float_as_uint(y),id)>=r.cutoff) continue;
        float upper=upper_score(r,norm[id],y);
        if (!(upper<r.peak)) {tail=2.;break;}
        float exponent=__fdiv_ru(__fsub_ru(upper,r.peak),s.temperature);
        tail=__dadd_ru(tail,double(expf(exponent))*1.00002+0x1p-140);
    }
    tail=sum_up(tail);
    if (!(threadIdx.x&31)) atomicAdd(&r.tail,tail);
}

__device__ __forceinline__ bool uncertain(const Row& r,VocabNorm w,float approx,
                                         const Sequence& s) {
    if (r.tail<r.budget) return false;
    if (s.temperature>0 && s.min_p==0 && (!s.top_k || s.top_k>choices)) return true;
    float upper=upper_score(r,w,approx);
    if (!isfinite(upper)) return true;
    if (s.temperature==0) return upper>=r.peak;
    if (s.top_k>0 && s.top_k<=choices && upper<r.floor) return false;
    if (s.min_p==0 || upper>=r.peak) return true;
    // max(exact shortlist) is a lower bound on the true peak. Test the
    // same exponential as the sampler, with outward rounding at the edge.
    return expf(__fdiv_ru(__fsub_ru(upper,r.peak),s.temperature))>=s.min_p*0.99999f;
}

// Coalesce ambiguous IDs across eight tokens, including arbitrary top-p
// requests. Every candidate and every ambiguous score is recomputed exactly.
// Excluded scores are finite sentinels and get zero mass. A min_p=0
// policy needs a certified head nucleus, an exact rank bound, or a full
// expansion over all unfiltered tokens.
template<bool Greedy>
__global__ void certify(Workspace a,const VocabNorm* norm,float* scores,int rows,
                        Sampling p,int stride,VocabStats* counts) {
    const int row0=blockIdx.y*group;
    int local[8]={};
    #pragma unroll 2
    for (int d=0;d<per_part;d+=256) {
        const int id=blockIdx.x*per_part+threadIdx.x+d;
        const auto w=norm[id];
        bool need=false;
        #pragma unroll
        for (int j=0;j<group;++j) {
            const int row=row0+j;
            if (row>=rows) break;
            float* v=scores+size_t(row)*V+id;
            const float approx=*v;
            const auto& r=a.row[row];
            bool candidate=logit_key(__float_as_uint(approx),id)>=r.cutoff;
            bool extra;
            if constexpr (Greedy) {
                // The capture key guarantees temperature zero for every
                // active sequence. Both tail and budget are exactly zero.
                const float bound=upper_score(r,w,approx);
                extra=!candidate && (!isfinite(bound) || bound>=r.peak);
            } else {
                const auto& s=p.seq[p.slots[row/(stride*p.branches)]];
                extra=!candidate && uncertain(r,w,approx,s);
            }
            if (!candidate) *v=-FLT_MAX;
            need|=extra;
            local[j]+=int(extra);
        }
        extra_compact(need,id,a.list+size_t(blockIdx.y)*V,&a.row[blockIdx.y].count,
                      extra_map(a,rows,blockIdx.y));
    }
    #pragma unroll
    for (int j=0;j<group;++j) {
        if (row0+j>=rows) break;
        const int n=__reduce_add_sync(full,local[j]);
        if (!(threadIdx.x&31) && n>0) atomicAdd(a.hist+row0+j,n);
    }
    (void)counts;
}

__global__ void install_candidates(Workspace a,float* scores,VocabStats* counts,
                                   const uint16_t* x,int rows) {
    const int i=blockIdx.x,t=threadIdx.x;
    if (a.row[i/group].count>0) pack_exact(a,x,rows);
    const int k=i*choices+t;
    scores[size_t(i)*V+a.selected[k]]=a.exact[k];
    if (!t && counts) {
        const int n=a.hist[i];
        atomicAdd(&counts->rows,1ull);
        if (n) {
            atomicAdd(&counts->extra_rows,1ull);
            atomicAdd(&counts->extra_tokens,static_cast<unsigned long long>(n));
            if (n==V-choices) atomicAdd(&counts->full_rows,1ull);
        }
    }
}
} // namespace


// Both BF16 and raw MXFP8 sources produce compact K32 E2M1 planes.
template<bool FFN>
__global__ void fit_k32_e2m1(const bf* w,Hbm5Mx8 raw,uint8_t* data,uint8_t* scale,int k) {
    int id=blockIdx.x*4+threadIdx.x/32;
    int b=id%(k/32),base=(id/(k/32))*16;
    int lane=threadIdx.x&31,g=lane/4,p=lane%4;
    uint2 bits{};
    #pragma unroll 1
    for(int u=0;u<2;++u){
        int row=base+g+8*u;
        float z[8],peak=0;
        #pragma unroll
        for(int i=0;i<8;++i){
            int idx=row*k+32*b+p*4+(i/4)*16+i%4;
            if constexpr(FFN){
                float s=__uint_as_float(unsigned(raw.scale[idx/32])<<23);
                z[i]=unpack_fp8(raw.data[idx]).x*s;
            }else z[i]=f32(w[idx]);
            peak=fmaxf(peak,fabsf(z[i]));
        }
        for(int off=2;off;off/=2) peak=fmaxf(peak,__shfl_xor_sync(full,peak,off,4));
        int e0=int(__float_as_uint(peak)>>23)-2;
        float best=FLT_MAX;
        int e=127;
        #pragma unroll 1
        for(int j=-4;j<=2;++j){
            int trial=min(250,max(4,e0+j));
            float inv=inv_ue8m0(trial),s=__uint_as_float(trial<<23),err=0;
            #pragma unroll
            for(int i=0;i<8;++i){
                float v=fabsf(z[i]);
                unsigned q=__nv_cvt_float_to_fp4(v*inv,__NV_E2M1,cudaRoundNearest);
                float diff=v-s*(q<4?q*.5f:q<6?q-2.f:q==6?4.f:6.f);
                err+=diff*diff;
            }
            for(int off=2;off;off/=2)err+=__shfl_xor_sync(full,err,off,4);
            if(err<best){best=err;e=trial;}
        }
        if(!p)scale[id*16+2*g+u]=e;
        #pragma unroll
        for(int i=0;i<8;++i){
            unsigned q=__nv_cvt_float_to_fp4(z[i]*inv_ue8m0(e),__NV_E2M1,cudaRoundNearest);
            {
                unsigned code=q<<(8*(i%4)+u*4);
                if(i<4)bits.x|=code;else bits.y|=code;
            }
        }
    }
    reinterpret_cast<uint2*>(data)[id*32+lane]=bits;
}
cudaError_t pack_k32_e2m1(const uint16_t* w,uint8_t* data,uint8_t* scale,int n,int k,cudaStream_t s){
    fit_k32_e2m1<false><<<n*k/2048,128,0,s>>>(reinterpret_cast<const bf*>(w),{},data,scale,k);
    return cudaGetLastError();
}
cudaError_t pack_ffn_k32_e2m1(Hbm5Mx8 w,Hbm5Mx8 dst,int n,int k,cudaStream_t s){
    fit_k32_e2m1<true><<<n*k/2048,128,0,s>>>(nullptr,w,const_cast<uint8_t*>(dst.data),const_cast<uint8_t*>(dst.scale),k);
    return cudaGetLastError();
}
__global__ void logits_k32_e2m1(const uint2* w,const uint8_t* scales,Hbm5Mx8 x,float* out,int rows,int prefix){
    int lane=threadIdx.x&31,g=lane/4,p=lane%4;
    int tile=blockIdx.x*4+threadIdx.x/32;
    float4 acc{};
    #pragma unroll 4
    for(int b=0;b<K/32;++b){
        int idx=tile*(K/32)+b;
        auto v=load_mx_b(x,K,min(rows-1,int(blockIdx.y)*8+g),b);
        if(tile*16<prefix) {
            auto a=reinterpret_cast<const uint4*>(w)[idx*32+lane];
            unsigned e=__float_as_uint(__half2float(__ushort_as_half(
                reinterpret_cast<const uint16_t*>(scales)[idx*16+2*g+(p&1)])))>>23;
            mx_mma<false>(acc,{a.x,a.y,a.z,a.w,e},v);
        } else {
            idx+=prefix*K/512;
            uint4 a=spread4(w[idx*32+lane]);
            mx_mma<true>(acc,{a.x,a.y,a.z,a.w,scales[idx*16+2*g+(p&1)]},v);
        }
    }
    int r=blockIdx.y*8+2*p,c=tile*16+g;
    if(r<rows){out[r*V+c]=acc.x;out[r*V+c+8]=acc.z;}
    if(r+1<rows){out[(r+1)*V+c]=acc.y;out[(r+1)*V+c+8]=acc.w;}
}
cudaError_t project_draft(Hbm5Mx8 x,Hbm5Mx8 w,float* out,int n,cudaStream_t s) {
    return project_draft_columns(x,w,out,n,s,shortlist);
}
cudaError_t project_draft_columns(Hbm5Mx8 x,Hbm5Mx8 w,float* out,int n,cudaStream_t s,int columns,bool packed4) {
    if (!compact_size(columns) || !x.data || !x.scale || !w.data || !w.scale || !out || n<1 || n>4096 ||
        (reinterpret_cast<uintptr_t>(w.data)&15) ||
        ((reinterpret_cast<uintptr_t>(x.data)|reinterpret_cast<uintptr_t>(x.scale)|
          reinterpret_cast<uintptr_t>(w.scale)|reinterpret_cast<uintptr_t>(out))&3))
        return cudaErrorInvalidValue;
    if (packed4) {
        if (columns!=wide_shortlist) return cudaErrorInvalidValue;
        auto packed=reinterpret_cast<const uint2*>(w.data);
        if (n==1) draft_mx8_tiled<true><<<columns/64,128,0,s>>>(x,packed,w.scale,out,n,columns);
        else draft_mx8_tiled<false><<<dim3(columns/64,(n+7)/8),128,0,s>>>(x,packed,w.scale,out,n,columns);
        return cudaPeekAtLastError();
    }
    auto weights=reinterpret_cast<const uint4*>(w.data);
    if (n==1) draft_mx8_tiled<true><<<columns/64,128,0,s>>>(x,weights,w.scale,out,n,columns);
    else draft_mx8_tiled<false><<<dim3(columns/64,(n+7)/8),128,0,s>>>(x,weights,w.scale,out,n,columns);
    return cudaPeekAtLastError();
}

cudaError_t prepare_vocabulary(const VocabWeights& w,int32_t* ids,VocabNorm* norm,cudaStream_t s) {
    if (w.packed4 && (w.columns!=wide_shortlist || !w.inverse)) return cudaErrorInvalidValue;
    if (!compact_size(w.columns) || (!w.inverse && w.columns!=shortlist) || !ids || !w.bf16 || !w.target.data || !w.target.scale) return cudaErrorInvalidValue;
    if (w.inverse) {
        if (!w.draft.data || !w.draft.scale || w.ids!=ids ||
            (reinterpret_cast<uintptr_t>(w.draft.data)&15) ||
            (reinterpret_cast<uintptr_t>(w.draft.scale)&3)) return cudaErrorInvalidValue;
        // These two allocations are mutable only during model construction.
        if (w.packed4)
            pack_draft4<<<w.columns/64*draft_k,128,0,s>>>(reinterpret_cast<const bf*>(w.bf16),ids,
                 reinterpret_cast<uint2*>(const_cast<uint8_t*>(w.draft.data)),const_cast<uint8_t*>(w.draft.scale));
        else pack_selected<<<w.columns*(K/1024),256,0,s>>>(reinterpret_cast<const bf*>(w.bf16),ids,
                         const_cast<uint8_t*>(w.draft.data),const_cast<uint8_t*>(w.draft.scale));
    } else rank_ids<<<shortlist/256,256,0,s>>>(ids);
    if (!w.draft.data || !w.draft.scale || (reinterpret_cast<uintptr_t>(w.draft.data)&15) ||
        (reinterpret_cast<uintptr_t>(w.draft.scale)&3))
        return cudaErrorInvalidValue;
    // During upload this view owns writable allocations from Weights::packed.
    // After the transform they remain read-only for the network's lifetime.
    if (!w.packed4) retile_draft<<<w.columns/16,draft_warps*32,0,s>>>(const_cast<uint8_t*>(w.draft.data),
                                                       const_cast<uint8_t*>(w.draft.scale));
    if (norm) weight_bounds<<<V/4,128,0,s>>>(reinterpret_cast<const bf*>(w.bf16),w.target,norm);
    return cudaPeekAtLastError();
}

size_t vocabulary_workspace_bytes(int rows,bool turbo) {
    return rows>0 ? Workspace(nullptr,rows,turbo).cursor : 0;
}

cudaError_t project_vocabulary(const VocabWeights& w,const uint16_t* x,int rows,float* y,
                               void* tmp,size_t bytes,const Sampling* p,int stride,
                               VocabStats* counts,cudaStream_t s) {
    if (!x || !y || rows<1 || !w.bf16 || !w.target.data || !w.target.scale || !tmp)
        return cudaErrorInvalidValue;
    const bool turbo=!w.norm;
    Workspace a(tmp,rows,turbo || !p);
    const int groups=(rows+group-1)/group;
    if (!p && !turbo) {
        rescore<Exact::Dense><<<dim3(V/64,groups),128,0,s>>>(reinterpret_cast<const bf*>(w.bf16),reinterpret_cast<const bf*>(x),y,rows,a);
        return cudaPeekAtLastError();
    }
    if (a.cursor>bytes) return cudaErrorInvalidValue;
    cudaError_t rc=cudaSuccess;
    if (turbo) {
        const bool split=reinterpret_cast<const uint8_t*>(w.target.scale)==w.target.data+(V+32768)*K/2;
        if(split || reinterpret_cast<const uint8_t*>(w.target.scale)==w.target.data+V*K/2){
            auto* sc=a.x+rows*K;
            if(auto err=hbm5_quantize(x,a.x,sc,rows,K,s);err!=cudaSuccess)return err;
            logits_k32_e2m1<<<dim3(V/64,(rows+7)/8),128,0,s>>>(reinterpret_cast<const uint2*>(w.target.data),
               reinterpret_cast<const uint8_t*>(w.target.scale),{a.x,sc},y,rows,split?32768:0);
            return cudaGetLastError();
        }
        // This private target requires exactly one tiled E4M3 plane.
        if (reinterpret_cast<uintptr_t>(w.target.scale)!=
            reinterpret_cast<uintptr_t>(w.target.data)+size_t(V)*K)
            return cudaErrorInvalidValue;
        // A single load of each E4M3 weight fragment serves both components
        // of the input activation. No histogram, candidate scan or BF16 rescore.
        return scan_tiled<false>(w,x,a,y,rows,nullptr,s);
    }
    if (stride<=0 || !p || !p->errors || !p->seq || !p->slots || !counts) return cudaErrorInvalidValue;
    rc=cudaMemsetAsync(a.hist,0,size_t(rows)*parts*bins*sizeof(int),s);
    if (rc!=cudaSuccess) return rc;
    rc=scan_tiled<true>(w,x,a,y,rows,p->errors,s);
    if (rc!=cudaSuccess) return rc;
    if (rows>8 && rows<=32)
        coarse_threshold<false><<<rows,288,0,s>>>(a,reinterpret_cast<const bf*>(x));
    else
        coarse_threshold<true><<<rows,256,0,s>>>(a,nullptr);
    coarse_list<<<dim3(parts,rows),256,0,s>>>(a,y);
    warp_top512<<<rows,256,0,s>>>(a,y,p->errors);
    if (rows<=8)
        first_columns<<<dim3(choices/8,rows),32,0,s>>>(reinterpret_cast<const bf*>(w.bf16),
                                                       reinterpret_cast<const bf*>(x),a);
    else
        rescore<Exact::First><<<dim3(choices/16,rows),32,0,s>>>(reinterpret_cast<const bf*>(w.bf16),reinterpret_cast<const bf*>(x),y,rows,a);
    candidate_limits<<<rows,256,0,s>>>(a,*p,stride);
    if (!p->greedy_only) bound_tail<<<dim3(parts,rows),256,0,s>>>(a,w.norm,y,*p,stride);
    rc=cudaMemsetAsync(a.hist,0,size_t(rows)*sizeof(int),s);
    if (rc!=cudaSuccess) return rc;
    if (p->greedy_only) certify<true><<<dim3(parts,groups),256,0,s>>>(a,w.norm,y,rows,*p,stride,counts);
    else certify<false><<<dim3(parts,groups),256,0,s>>>(a,w.norm,y,rows,*p,stride,counts);
    install_candidates<<<rows,choices,0,s>>>(a,y,counts,x,rows);
    const int blocks=groups<4?512:128;
    rescore<Exact::Extra><<<dim3(blocks,groups),128,0,s>>>(reinterpret_cast<const bf*>(w.bf16),reinterpret_cast<const bf*>(x),y,rows,a);
    if (rows<=8) dense_launch<1,1>(w,y,rows,a,s);
    else if (rows<=16) dense_launch<2,1>(w,y,rows,a,s);
    else if (rows<=32) dense_launch<4,1>(w,y,rows,a,s);
    else dense_launch<8,1>(w,y,rows,a,s);
    return cudaPeekAtLastError();
}
} // namespace hbm5::native
