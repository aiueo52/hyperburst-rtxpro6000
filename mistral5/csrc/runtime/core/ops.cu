#include "ops.hpp"
#include "../../quant_gemm/sm120_math.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace hbm5::native {
namespace {
constexpr int V = 262144, K = 3072;
const bf* ptr_bf(const uint16_t* p) { return reinterpret_cast<const bf*>(p); }
bf* ptr_bf(uint16_t* p) { return reinterpret_cast<bf*>(p); }
__device__ __forceinline__ const bf* input_embedding(int row, const int32_t* ids,
        const bf* embedding, Images images, int32_t* error) {
    const int id = ids[row];
    const int img = images.map ? images.map[row] : -1;
    if (unsigned(id) >= V || img < -1 || img >= images.count) {
        if (!threadIdx.x) atomicOr(error,128);
        return embedding; // keep the launch memory-safe. Errors invalidate the turn.
    }
    if (img != -1) return reinterpret_cast<const bf*>(images.features) + size_t(img)*K;
    return embedding + size_t(id)*K;
}

__global__ void gather_wide(const int32_t* ids, const bf* table, bf* dst,
                            Images images, int32_t* errors) {
    constexpr int stride = K/8;
    const int row = blockIdx.x;
    auto input = reinterpret_cast<const uint4*>(input_embedding(row,ids,table,images,errors));
    auto out = reinterpret_cast<uint4*>(dst + row*3*K);
    #pragma unroll
    for (int j=threadIdx.x;j<stride;j+=256) {
        const uint4 v = input[j];
        out[j] = out[stride+j] = out[2*stride+j] = v;
    }
}

// One CTA per half-row. Separate RMS reductions reproduce the two MTP norms
// exactly where the official path rounds to BF16 before the MXFP8 projection.
__global__ void norm_pair(const int32_t* ids, const bf* table, const bf* hidden,
                          const bf* norm_e, const bf* norm_h, bf* dst,
                          Images images, int32_t* errors) {
    const int row = blockIdx.x/2;
    const bool h = (blockIdx.x & 1) != 0;
    const bf* src = h ? hidden+row*K : input_embedding(row,ids,table,images,errors);
    const bf* norm = h ? norm_h : norm_e;
    rms_3072_row(src, norm, dst + size_t(blockIdx.x) * K, 1e-5f);
}

template<bool pair>
__global__ void add_bf16(const bf* post, const bf* x, const bf* y, bf* out) {
    const int i=blockIdx.x*256+threadIdx.x;
    float delta = f32(x[i]);
    if constexpr (pair) delta=rounded(delta+f32(y[i]));
    out[i]=bf16(f32(post[i])+delta);
}

__global__ void collect_last(const int* indices,const uint4* src1,const uint4* src2,
                             uint4* dst1,uint4* dst2,int rows,int* errors) {
    int row=indices[blockIdx.x];
    if (row<0 || row>=rows) {
        if (!threadIdx.x) atomicOr(errors,1024);
        row=0;
    }
    constexpr int vectors=K/8;
    for (int t=threadIdx.x;t<vectors;t+=blockDim.x) {
        const int src=row*vectors+t,dst=blockIdx.x*vectors+t;
        dst1[dst]=src1[src];
        dst2[dst]=src2[src];
    }
}
// Reproduce the T=1 RMSNorm path in all four decode-only MTP reductions.
// Each of the 256 threads owns three 4-element vectors, covering all 3072
// components. The first 256 logical lanes sum vectors i and i+512 per
// component before horizontal reduction. Logical lane i+256 owns one
// vector. Combine their two sums first, preserving the 512-lane tree.
struct DecodeRms {
    RmsVec4 v[3];

    __device__ __forceinline__ void load(const bf* x) {
        #pragma unroll
        for (int j=0;j<3;++j)
            v[j]=reinterpret_cast<const RmsVec4*>(x)[threadIdx.x+256*j];
    }
    __device__ __forceinline__ void store(bf* out) const {
        #pragma unroll
        for (int j=0;j<3;++j)
            reinterpret_cast<RmsVec4*>(out)[threadIdx.x+256*j]=v[j];
    }
    __device__ __forceinline__ float lanes() const {
        float lo=0.f,hi=0.f;
        #pragma unroll
        for (int p=0;p<4;++p) {
            const float x=f32(v[0].x[p]), y=f32(v[1].x[p]), z=f32(v[2].x[p]);
            lo=__fadd_rn(lo,__fadd_rn(__fmul_rn(x,x),__fmul_rn(z,z)));
            hi=__fadd_rn(hi,__fmul_rn(y,y));
        }
        return __fadd_rn(lo,hi);
    }
    // All eight warps reload the same conflict-free stripes. Keep the
    // original 128,64,32 order, then the XOR ladder over the low five bits.
    static __device__ __forceinline__ float scale(const float* partial) {
        const auto* a=partial+(threadIdx.x&31);
        float u=__fadd_rn(a[0],a[128]),v=__fadd_rn(a[64],a[192]);
        float w=__fadd_rn(a[32],a[160]),z=__fadd_rn(a[96],a[224]);
        float sum=warp_sum(__fadd_rn(__fadd_rn(u,v),__fadd_rn(w,z)));
        return rsqrtf(__fadd_rn(__fmul_rn(sum,1.f/K),1e-5f));
    }
    template<bool Pair>
    __device__ __forceinline__ void residual(const bf* x,const bf* y=nullptr) {
        #pragma unroll
        for (int j=0;j<3;++j) {
            int i=threadIdx.x+256*j;
            auto a=reinterpret_cast<const RmsVec4*>(x)[i];
            RmsVec4 b;
            if constexpr (Pair) b=reinterpret_cast<const RmsVec4*>(y)[i];
            #pragma unroll
            for (int p=0;p<4;++p) {
                float d=f32(a.x[p]);
                if constexpr (Pair) d=rounded(__fadd_rn(d,f32(b.x[p])));
                v[j].x[p]=bf16(__fadd_rn(f32(v[j].x[p]),d));
            }
        }
    }
    template<bool Write,bool Pack>
    __device__ __forceinline__ void output(const bf* norm,float factor,bf* out=nullptr,
                                           uint8_t* codes=nullptr,uint8_t* scales=nullptr) const {
        #pragma unroll
        for (int j=0;j<3;++j) {
            const int i=threadIdx.x+256*j;
            const auto w=reinterpret_cast<const RmsVec4*>(norm)[i];
            RmsVec4 value;
            #pragma unroll
            for (int p=0;p<4;++p)
                value.x[p]=bf16(f32(v[j].x[p])*factor*f32(w.x[p]));
            if constexpr (Write) reinterpret_cast<RmsVec4*>(out)[i]=value;
            if constexpr (Pack)
                quant4(f32(value.x[0]),f32(value.x[1]),f32(value.x[2]),f32(value.x[3]),
                       codes,scales,size_t(blockIdx.x)*K+4*i);
        }
    }
};

template<bool Pair>
__global__ void __launch_bounds__(256)
decode_mtp_mx(const int32_t* ids,const bf* table,const bf* x,const bf* norm_e,
              const bf* norm_h,bf* out,uint8_t* codes,uint8_t* scales,int32_t* errors) {
    const int row=Pair?blockIdx.x/2:blockIdx.x;
    const bool hidden=!Pair || (blockIdx.x&1);
    const bf* src=hidden?x+row*K:input_embedding(row,ids,table,{},errors);
    DecodeRms input;
    input.load(src);
    __shared__ float sums[256];
    sums[threadIdx.x]=input.lanes();
    __syncthreads();
    input.output<!Pair,true>(hidden?norm_h:norm_e,DecodeRms::scale(sums),
                             Pair?nullptr:out+row*K,codes,scales);
}

__global__ void __launch_bounds__(256)
decode_mtp_ffn(const int* last_rows,const bf* x,const bf* attn,const bf* shortcut_norm,
               const bf* ffn_norm,bf* post,bf* shortcut,uint8_t* codes,uint8_t* scales,
               int rows,int32_t* errors) {
    int row=last_rows?last_rows[blockIdx.x]:int(blockIdx.x);
    if (row<0 || row>=rows) {
        if (!threadIdx.x) atomicOr(errors,1024);
        row=0;
    }
    DecodeRms before;
    before.load(x+row*K);
    DecodeRms after=before;
    after.residual<false>(attn+row*K);
    after.store(post+blockIdx.x*K);
    __shared__ float pre[256],added[256];
    pre[threadIdx.x]=before.lanes();
    added[threadIdx.x]=after.lanes();
    __syncthreads();
    before.output<true,false>(shortcut_norm,DecodeRms::scale(pre),shortcut+blockIdx.x*K);
    after.output<false,true>(ffn_norm,DecodeRms::scale(added),nullptr,codes,scales);
}

template<typename T>
__device__ __forceinline__ const T* step_bank(const T* p,const uint8_t* flag) {
    constexpr int stride=8*((3*K+256*3*K)*sizeof(bf)+512*sizeof(float));
    return flag && *flag ? p+stride/sizeof(T):p;
}
__global__ void __launch_bounds__(256)
decode_mtp_final(const bf* x,const bf* routed,const bf* shared,const bf* norm,bf* output,const uint8_t* flag) {
    norm=step_bank(norm,flag);
    const int off=blockIdx.x*K;
    DecodeRms input;
    input.load(x+off);
    input.residual<true>(routed+off,shared+off);
    __shared__ float sums[256];
    sums[threadIdx.x]=input.lanes();
    __syncthreads();
    input.output<true,false>(norm,DecodeRms::scale(sums),output+off);
}

bool valid(Images x) {
    return (x.map && x.features && x.count>0) || (!x.map && !x.features && x.count==0);
}
}

cudaError_t embed_target(const int32_t* ids, const uint16_t* table, uint16_t* out, int n,
                         Images images, int32_t* errors, cudaStream_t s) {
    if (!ids || !table || !out || !errors || n<1 || n>65535 || !valid(images))
        return cudaErrorInvalidValue;
    gather_wide<<<n,256,0,s>>>(ids,ptr_bf(table),ptr_bf(out),images,errors);
    return cudaPeekAtLastError();
}
cudaError_t embed_mtp(const int32_t* ids, const uint16_t* table, const uint16_t* hidden,
                      const uint16_t* norm_e, const uint16_t* norm_h, uint16_t* out, int n,
                      Images images, int32_t* errors, cudaStream_t s, bool decode_order) {
    if (!ids || !table || !hidden || !norm_e || !norm_h || !out || !errors ||
        n<1 || n>65535 || !valid(images)) return cudaErrorInvalidValue;
    norm_pair<<<n*2,contiguous_rms_threads(decode_order?1:n),0,s>>>(ids,ptr_bf(table),ptr_bf(hidden),ptr_bf(norm_e),ptr_bf(norm_h),
                              ptr_bf(out),images,errors);
    return cudaPeekAtLastError();
}
cudaError_t gather_mtp_tail(const int* indices,const uint16_t* src1,const uint16_t* src2,
                             uint16_t* dst1,uint16_t* dst2,int rows,int sequences,
                             int* errors,cudaStream_t stream) {
    if (!indices || !src1 || !src2 || !dst1 || !dst2 || !errors ||
        sequences<1 || sequences>rows || sequences>64) return cudaErrorInvalidValue;
    collect_last<<<sequences,256,0,stream>>>(indices,reinterpret_cast<const uint4*>(src1),
        reinterpret_cast<const uint4*>(src2),reinterpret_cast<uint4*>(dst1),
        reinterpret_cast<uint4*>(dst2),rows,errors);
    return cudaPeekAtLastError();
}
cudaError_t residual_add(const uint16_t* post, const uint16_t* x, const uint16_t* y,
                         uint16_t* out, int n, cudaStream_t s) {
    if (!post || !x || !out || n<1 || n>65535) return cudaErrorInvalidValue;
    if (y) add_bf16<true><<<n*(K/256),256,0,s>>>(ptr_bf(post),ptr_bf(x),ptr_bf(y),ptr_bf(out));
    else add_bf16<false><<<n*(K/256),256,0,s>>>(ptr_bf(post),ptr_bf(x),nullptr,ptr_bf(out));
    return cudaPeekAtLastError();
}

cudaError_t mtp_pair_mx(const int32_t* ids,const uint16_t* table,const uint16_t* x,
                        const uint16_t* norm_e,const uint16_t* norm_h,uint8_t* codes,uint8_t* scales,
                        int n,int32_t* errors,cudaStream_t s) {
    if (!ids || !table || !x || !norm_e || !norm_h || !codes || !scales || !errors ||
        n<1 || n>65535) return cudaErrorInvalidValue;
    decode_mtp_mx<true><<<2*n,256,0,s>>>(ids,ptr_bf(table),ptr_bf(x),ptr_bf(norm_e),
                                          ptr_bf(norm_h),nullptr,codes,scales,errors);
    return cudaPeekAtLastError();
}
cudaError_t mtp_norm_mx(const uint16_t* x,const uint16_t* norm,uint16_t* out,uint8_t* codes,
                        uint8_t* scales,int n,cudaStream_t s) {
    if (!x || !norm || !out || !codes || !scales || n<1 || n>65535)
        return cudaErrorInvalidValue;
    decode_mtp_mx<false><<<n,256,0,s>>>(nullptr,nullptr,ptr_bf(x),nullptr,ptr_bf(norm),
                                         ptr_bf(out),codes,scales,nullptr);
    return cudaPeekAtLastError();
}
cudaError_t mtp_ffn_mx(const int* last,const uint16_t* residual,const uint16_t* attn,
                       const uint16_t* shortcut_norm,const uint16_t* ffn_norm,uint16_t* post,
                       uint16_t* shortcut,uint8_t* codes,uint8_t* scales,int rows,int n,
                       int32_t* errors,cudaStream_t s) {
    if (!residual || !attn || !shortcut_norm || !ffn_norm || !post || !shortcut ||
        !codes || !scales || !errors || n<1 || rows<n || rows>65535 ||
        (last ? (n>64 || post==residual || post==attn) : n!=rows))
        return cudaErrorInvalidValue;
    decode_mtp_ffn<<<n,256,0,s>>>(last,ptr_bf(residual),ptr_bf(attn),ptr_bf(shortcut_norm),
                                 ptr_bf(ffn_norm),ptr_bf(post),ptr_bf(shortcut),codes,scales,
                                 rows,errors);
    return cudaPeekAtLastError();
}
cudaError_t mtp_final_rms(const uint16_t* residual,const uint16_t* routed,const uint16_t* shared,
                          const uint16_t* norm,uint16_t* out,int n,cudaStream_t s,const uint8_t* flag) {
    if (!residual || !routed || !shared || !norm || !out || n<1 || n>65535)
        return cudaErrorInvalidValue;
    decode_mtp_final<<<n,256,0,s>>>(ptr_bf(residual),ptr_bf(routed),ptr_bf(shared),ptr_bf(norm),ptr_bf(out),flag);
    return cudaPeekAtLastError();
}
} // namespace hbm5::native

#include "g4_math.cuh"

namespace hbm5::native {
namespace {
constexpr int loop_width=3*K;
constexpr int loop_cols=loop_width/loop_chunks;
static_assert(loop_cols%8==0 && K%loop_cols==0);

// One FP32 RMS denominator per stream. No reduction crosses row boundaries.
__global__ void loop_rms(const bf* end,float* inv) {
    __shared__ float part[8];
    const int t=threadIdx.x;
    float sum=0;
    #pragma unroll
    for (int k=t;k<K;k+=256) {
        const float x=f32(end[blockIdx.x*K+k]);
        sum=fmaf(x,x,sum);
    }
    sum=warp_sum(sum);
    if (!(t&31)) part[t/32]=sum;
    __syncthreads();
    if (t<32) {
        sum=warp_sum(t<8 ? part[t]:0.f);
        if (!t) inv[blockIdx.x]=rsqrtf(sum/float(K)+1e-5f);
    }
}

// Each warp reads consecutive rank columns. Eight warps split a consecutive
// piece of one stream. Emit a deterministic partial dot for each piece.
__global__ void loop_project_a(const bf* end,const bf* norm,const bf* a,const float* inv,
                               float* parts,int rank) {
    __shared__ float sums[8][32];
    const int t=threadIdx.x,warp=t/32,lane=t&31,col=blockIdx.x*32+lane;
    const int piece=blockIdx.y,row=blockIdx.z;
    const int first=piece*loop_cols;
    const float factor=inv[row*3+first/K];
    float sum=0;
    if (col<rank) {
        #pragma unroll 4
        for (int k=first+warp;k<first+loop_cols;k+=8) {
            const float v=f32(end[row*loop_width+k])*factor*f32(norm[k]);
            sum=fmaf(v,f32(a[k*rank+col]),sum);
        }
    }
    sums[warp][lane]=sum;
    __syncthreads();
    if (!warp && col<rank) {
        float dot=0;
        #pragma unroll
        for (int w=0;w<8;++w) dot+=sums[w][lane];
        parts[(row*loop_chunks+piece)*rank+col]=dot;
    }
}
__global__ void loop_reduce_a(const float* parts,float* low,int rank) {
    const int col=blockIdx.x*128+threadIdx.x;
    if (col>=rank) return;
    float sum=0;
    #pragma unroll
    for (int p=0;p<loop_chunks;++p) sum+=parts[(blockIdx.y*loop_chunks+p)*rank+col];
    low[blockIdx.y*rank+col]=sum;
}
__device__ __forceinline__ bf loop_checked(float x,int* errors) {
    const bf y=bf16(x);
    if (!isfinite(f32(y))) atomicOr(errors,1<<24);
    return y;
}
__global__ void loop_project_b(const bf* entry,bf* end,const bf* b,const float* low,
                               const float* gate,int rank,int* errors) {
    const int col=blockIdx.x*128+threadIdx.x,row=blockIdx.y;
    const int i=row*loop_width+col;
    float delta=0;
    #pragma unroll 4
    for (int k=0;k<rank;++k) delta=fmaf(low[row*rank+k],f32(b[k*loop_width+col]),delta);
    end[i]=loop_checked(fmaf(gate[col],delta,f32(entry[i])),errors);
}
__global__ void loop_scale_residual(const bf* before,bf* after,const float* scale,int* errors) {
    const int i=blockIdx.x*256+threadIdx.x;
    const float gain=scale[(i/K)%3];
    if (gain!=1.f) {
        const float x=f32(before[i]);
        after[i]=loop_checked(fmaf(gain,f32(after[i])-x,x),errors);
    }
}
} // namespace

cudaError_t loop_bridge(const uint16_t* entry,uint16_t* end,const uint16_t* norm,
                        const uint16_t* a,const uint16_t* b,const float* gate,
                        int rank,float* scratch,int rows,int32_t* errors,cudaStream_t s) {
    if (!entry || !end || !norm || !a || !b || !gate || !scratch || !errors ||
        rows<1 || rows>4096 || rank<1 || rank>loop_width) return cudaErrorInvalidValue;
    float* low=scratch+rows*3;
    float* parts=low+rows*rank;
    loop_rms<<<rows*3,256,0,s>>>(ptr_bf(end),scratch);
    loop_project_a<<<dim3((rank+31)/32,loop_chunks,rows),256,0,s>>>(
        ptr_bf(end),ptr_bf(norm),ptr_bf(a),scratch,parts,rank);
    loop_reduce_a<<<dim3((rank+127)/128,rows),128,0,s>>>(parts,low,rank);
    loop_project_b<<<dim3(loop_width/128,rows),128,0,s>>>(
        ptr_bf(entry),ptr_bf(end),ptr_bf(b),low,gate,rank,errors);
    return cudaPeekAtLastError();
}
cudaError_t loop_scale(const uint16_t* before,uint16_t* after,const float* scale,
                       int rows,int32_t* errors,cudaStream_t s) {
    if (!before || !after || !scale || !errors || rows<1 || rows>4096) return cudaErrorInvalidValue;
    loop_scale_residual<<<rows*(loop_width/256),256,0,s>>>(ptr_bf(before),ptr_bf(after),scale,errors);
    return cudaPeekAtLastError();
}
} // namespace hbm5::native
