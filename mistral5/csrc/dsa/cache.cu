#include "impl.cuh"
#include "prefix.h"
#include "../quant_gemm/sm120_mma.cuh"
#include <algorithm>

namespace hbm5::dsa {
namespace {
// Eight or fewer tokens do not expose enough independent 16x8 HMMA
// tiles for the tiny indexer. One CTA owns a weight row and reuses each
// vector across the active queries. A cache-only update launches 128 CTAs.
template<int Rows>
__global__ void index_vector(const bf* x,const bf* wk,const bf* ww,
                             bf* yk,bf* yw,int n) {
    const int j=int(blockIdx.x), tid=threadIdx.x;
    // Independent token panels keep the same 128-thread expansion and
    // reduction for every decoder row. Caller-owned outputs stay disjoint.
    const int base=blockIdx.y*Rows;
    x+=base*3072;
    yk+=base*128;
    if (yw) yw+=base*4;
    n=min(n-base,Rows);
    const bf* w=j<128 ? wk+j*3072 : ww+(j-128)*3072;
    float acc[Rows]={};
    // Natural halfword alignment is enough for the standalone C API.
    // The network's loader stores whole matrices on 16-byte boundaries.
    if (!(reinterpret_cast<uintptr_t>(w)&15)) {
        #pragma unroll
        for (int k=tid;k<3072/8;k+=128) {
            auto v=reinterpret_cast<const hbm5::B8*>(w)[k];
            #pragma unroll
            for (int r=0;r<Rows;++r) {
                if (r>=n) break;
                auto t=reinterpret_cast<const hbm5::B8*>(x+r*3072)[k];
                #pragma unroll
                for (int i=0;i<8;++i) acc[r]=fmaf(float(v.x[i]),float(t.x[i]),acc[r]);
            }
        }
    } else {
        #pragma unroll 4
        for (int k=tid;k<3072;k+=128) {
            float v=float(w[k]);
            #pragma unroll
            for (int r=0;r<Rows;++r)
                if (r<n) acc[r]=fmaf(v,float(x[r*3072+k]),acc[r]);
        }
    }
    __shared__ float sums[Rows][4];
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        float v=warp_sum(acc[r]);
        if (!(tid&31)) sums[r][tid/32]=v;
    }
    __syncthreads();
    if (tid<n) {
        float v=(sums[tid][0]+sums[tid][2])+(sums[tid][1]+sums[tid][3]);
        if (j<128) yk[tid*128+j]=__float2bfloat16_rn(v);
        else yw[tid*4+j-128]=__float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ unsigned bf_pair(const bf* v) {
    return unsigned(__bfloat16_as_ushort(v[0])) | (unsigned(__bfloat16_as_ushort(v[1]))<<16);
}

template<int Split,bool Large=false>
__global__ void index_hmma(const bf* x,const bf* wk,const bf* ww,
                           bf* yk,bf* yw,int n) {
    const int t=blockIdx.y*8, col=blockIdx.x*16;
    const int g=(threadIdx.x&31)/4, p=(threadIdx.x&3)*2;
    const bool key=col<128;
    const bf* w=key ? wk+col*3072 : ww;
    const bf* u=w+(key ? g : min(3,g))*3072+p;
    const bf* v=key ? u+8*3072 : u;
    const bf* z=x+min(n-1,t+g)*3072+p;
    float4 a[1]={};
    // Each subgroup computes a contiguous K interval. A single warp
    // combines the FP32 partials and emits BF16 once, including short tails.
    // A long prefill key uses five partials (640,640,640,640,512).
    // Unused key warps still take part in the CTA reduction. The narrow
    // weights projection retains its eight equal 384-column partials.
    const int span=Large && key ? 640 : 3072/Split;
    const int origin=threadIdx.x/32*span;
    const int end=Large ? min(3072,origin+span) : origin+span;
    #pragma unroll 4
    for (int k=origin;k<end;k+=16) {
        asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(a[0].x), "+f"(a[0].y), "+f"(a[0].z), "+f"(a[0].w)
          : "r"(bf_pair(u+k)), "r"(bf_pair(v+k)), "r"(bf_pair(u+k+8)), "r"(bf_pair(v+k+8)),
            "r"(bf_pair(z+k)), "r"(bf_pair(z+k+8)));
    }
    if (!hbm5::finish_k<Split>(a)) return;
    if (!key && g>=4) return;
    const int row=t+p;
    const int stride=key ? 128 : 4;
    if (row>=n) return;
    bf* out=(key ? yk+col : yw)+row*stride+g;
    out[0]=__float2bfloat16_rn(a[0].x);
    if (key) out[8]=__float2bfloat16_rn(a[0].z);
    if (row+1<n) {
        out[stride]=__float2bfloat16_rn(a[0].y);
        if (key) out[stride+8]=__float2bfloat16_rn(a[0].w);
    }
}

// Match the reference's ascending float4 groups and equal-count Welford
// reductions. 128 threads own 24 values each for Q. One full warp owns K.
struct Moments { float mean, m2; };

__device__ __forceinline__ Moments combine(Moments a, Moments b, float count) {
    // Each operand covers the same number of inputs. The two weights in
    // the combined mean are exactly 1/2 at every reduction depth.
    float delta=__fsub_rn(a.mean,b.mean);
    float term=__fmul_rn(count,__fmul_rn(delta,delta));
    return {__fmaf_rn(0.5f,b.mean,__fmul_rn(0.5f,a.mean)),
            __fmaf_rn(0.5f,term,__fadd_rn(a.m2,b.m2))};
}

template<int Count>
__device__ __forceinline__ Moments warp_moments(const float (&x)[Count]) {
    Moments v{x[0],0.f};
    #pragma unroll
    for (int j=1;j<Count;++j) {
        float delta=__fsub_rn(x[j],v.mean);
        v.mean=__fmaf_rn(delta,1.f/float(j+1),v.mean);
        v.m2=__fmaf_rn(delta,__fsub_rn(x[j],v.mean),v.m2);
    }
    #pragma unroll
    for (int d=16;d;d>>=1) {
        Moments other{__shfl_down_sync(mask,v.mean,d),__shfl_down_sync(mask,v.m2,d)};
        v=combine(v,other,float(Count*(16/d)));
    }
    return v;
}

__global__ void q_norm(const bf* x, const bf* weight, const bf* bias, bf* out) {
    __shared__ Moments scratch[4];
    const int first=threadIdx.x*4;
    const int base=blockIdx.x*3072;
    float value[24];
    #pragma unroll
    for (int j=0;j<24;++j)
        value[j]=__bfloat162float(x[base+first+(j/4)*512+(j%4)]);
    Moments v=warp_moments(value);
    if (!(threadIdx.x&31)) scratch[threadIdx.x>>5]=v;
    __syncthreads();
    // The reference combines warp 0 with 2, 1 with 3, then 0 with 1.
    Moments even=combine(scratch[0],scratch[2],768.f);
    Moments odd=combine(scratch[1],scratch[3],768.f);
    Moments row=combine(even,odd,1536.f);
    float inv=rsqrtf(__fadd_rn(__fdiv_rn(row.m2,3072.f),1.e-6f));
    #pragma unroll
    for (int j=0;j<24;++j) {
        int col=first+(j/4)*512+(j%4);
        float normalized=__fmul_rn(__fsub_rn(value[j],row.mean),inv);
        out[base+col]=__float2bfloat16_rn(
            __fmaf_rn(normalized,__bfloat162float(weight[col]),__bfloat162float(bias[col])));
    }
}

__device__ __forceinline__ float encode128(const bf* x, const bf* weight, const bf* bias,
                                           uint8_t* y, int* errors) {
    int lane = threadIdx.x & 31;
    // Both target and draft config remappers default omitted amax floors to
    // zero. In particular, an all-zero key must retain a zero FP32 scale.
    float v[4], peak = 0;
    #pragma unroll
    for (int k=0; k<4; ++k)
        v[k] = __bfloat162float(x[weight ? 4*lane+k : lane+32*k]);
    if (weight) {
        Moments row=warp_moments(v);
        float mean=__shfl_sync(mask,row.mean,0);
        float m2=__shfl_sync(mask,row.m2,0);
        float inv=rsqrtf(__fadd_rn(__fmul_rn(m2,1.f/128.f),1.e-6f));
        #pragma unroll
        for (int k=0; k<4; ++k) {
            int c = 4*lane+k;
            float normalized=__fmul_rn(__fsub_rn(v[k],mean),inv);
            v[k] = __bfloat162float(__float2bfloat16_rn(
                __fmaf_rn(normalized, __bfloat162float(weight[c]), __bfloat162float(bias[c]))));
        }
    }
    #pragma unroll
    for (int k=0; k<4; ++k) {
        if (!isfinite(v[k])) atomicOr(errors, HBM5_DSA_NONFINITE);
        peak = fmaxf(fabsf(v[k]), peak);
    }
    #pragma unroll
    for (int d=16; d; d>>=1) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d));
    float s = __uint_as_float(scale_bits(__float_as_uint(peak/448.f)));
    float r = s == 0.f ? 0.f : 1.f/s;
    #pragma unroll
    for (int k=0; k<4; ++k)
        y[weight ? 4*lane+k : lane+32*k] = __nv_cvt_float_to_fp8(v[k]*r, __NV_SATFINITE, __NV_E4M3);
    return s;
}

template<bool Draft, bool Reuse>
__global__ void cache_write(Pages p, Input in, uint8_t* iq, float* iw) {
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = length(p, row);
    int s;
    if constexpr (Draft) {
        if (p.tree_ancestors) {
            // Write only the current depth. A sibling may be padded, but
            // live pairs must agree on the prefix and rollout depth.
            s=n ? shifted_slot(p,row,n-1) : -1;
            if (n && s<0 && !threadIdx.x) atomicOr(p.errors,HBM5_DSA_BAD_ROW);
        } else s=n ? slot<true>(p,row,n-1) : -1;
    } else {
        if (p.tree_ancestors && !threadIdx.x && !valid_path(p,row))
            atomicOr(p.errors, HBM5_DSA_BAD_ROW);
        // Target writes never use an untrusted mask to choose a node.
        s=!n ? -1 : p.tree_ancestors ? (p.tree_page_base+row/(p.tree_stride?16:8))*tile+(row&(p.tree_stride?15:7))
                                      : slot<false>(p,row,n-1);
    }
    if (s < 0) {
        // Invalid pages set sticky error bits. The selector can still run for
        // a long row, so do not leave its query or weights uninitialized.
        if constexpr (!Reuse) {
            if (warp >= 5) {
                int h = row * 4 + warp - 5;
                #pragma unroll
                for (int i=lane; i<128; i+=32) iq[h*128+i] = 0;
                if (!lane) iw[h] = 0;
            }
        }
        return;
    }
    if (warp < 4) {
        auto x = static_cast<const bf*>(warp < 2 ? in.key : in.value)
                 + row * 256 + (warp & 1)*128;
        if constexpr (Draft) {
            bf* dst = reinterpret_cast<bf*>(p.kv) + size_t(s)*512 + warp*128;
            #pragma unroll
            for (int i=lane; i<128; i+=32) {
                bf value = x[i];
                if (!isfinite(__bfloat162float(value))) atomicOr(p.errors, HBM5_DSA_NONFINITE);
                dst[i] = value;
            }
        } else {
            uint8_t* dst = p.kv + size_t(s)*528;
            float scale = encode128(x, nullptr, nullptr, dst + warp*128, p.errors);
            if (!lane) reinterpret_cast<float*>(dst + 512)[warp] = scale;
        }
    } else if constexpr (!Reuse) {
        if (warp == 4) {
            float scale = encode128(static_cast<const bf*>(in.index_k) + row*128,
                                    static_cast<const bf*>(in.k_norm_w),
                                    static_cast<const bf*>(in.k_norm_b),
                                    key_bytes(p.index, s), p.errors);
            if (!lane) *key_scale(p.index, s) = scale;
        } else {
            int h = row * 4 + warp - 5;
            float scale = encode128(static_cast<const bf*>(in.index_q) + h*128, nullptr,
                                    nullptr, iq + h*128, p.errors);
            if (!lane) {
                float w = __bfloat162float(static_cast<const bf*>(in.weights)[h])
                            * scale * 0.04419417382415922f;
                if (!isfinite(w)) atomicOr(p.errors, HBM5_DSA_NONFINITE);
                iw[h] = w;
            }
        }
    }
}

// Public selector IDs stay chronological. Only fresh selections with a
// sparse descriptor need a private traversal for the 64-key softmax tiles.
constexpr int sort_threads = 512;
using TraversalKey = unsigned long long;
static_assert(topk==2048 && topk%(2*sort_threads)==0 && sizeof(TraversalKey)==8);

inline size_t core_bytes(int rows, int context) {
    return std::max(Selector(nullptr,rows,context).bytes,partial_bytes(rows,context));
}
inline size_t traversal_bytes(int rows, int context) {
    return context>topk ? size_t(rows)*topk*sizeof(int) : 0;
}

// score_code is increasing in numerical score, with the two zeros tied.
// Ascending lexicographic sort of (~score_code, position) therefore gives
// descending score and ascending logical position, including exact ties.
__host__ __device__ constexpr TraversalKey traversal_key(unsigned code, int position) {
    return (static_cast<TraversalKey>(~code)<<32) | static_cast<unsigned>(position);
}
__host__ __device__ constexpr int pair_index(int j, int distance) {
    return (j<<1)-(j&(distance-1));  // insert a zero at the distance bit
}
__host__ __device__ constexpr bool exchange_pair(int i, int span, TraversalKey a, TraversalKey b) {
    return (i&span) ? a<b : a>b;
}

__global__ void score_traversal(Pages p, const unsigned* scores, const int* selected,
                                int* ordered) {
    __shared__ TraversalKey rank[topk];
    int row=blockIdx.x, tid=threadIdx.x;
    int n=length(p,row);
    size_t base=size_t(row)*topk;
    if (n<=topk) {
        // No scores were generated for these rows. Preserve chronological
        // IDs, and never touch a padded row's selector payload.
        for (int i=tid; i<topk; i+=sort_threads)
            ordered[base+i]=i<n ? selected[base+i] : -1;
        return;
    }
    const unsigned* codes=scores+size_t(row)*p.max_context;
    #pragma unroll
    for (int i=tid; i<topk; i+=sort_threads) {
        int id=selected[base+i];
        if (unsigned(id)<unsigned(n)) rank[i]=traversal_key(codes[id],id);
        else {
            atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
            rank[i]=~TraversalKey{0};
        }
    }
    __syncthreads();
    // A comparator owns both slots. Every stage covers all 2048 slots
    // exactly once, then publishes the complete permutation to this CTA.
    #pragma unroll 1
    for (int span=2; span<=topk; span*=2) {
        #pragma unroll 1
        for (int d=span/2; d>0; d/=2) {
            #pragma unroll
            for (int j=tid; j<topk/2; j+=sort_threads) {
                int i=pair_index(j,d);
                TraversalKey a=rank[i], b=rank[i+d];
                bool swap=exchange_pair(i,span,a,b);
                rank[i]=swap ? b : a;
                rank[i+d]=swap ? a : b;
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i=tid; i<topk; i+=sort_threads)
        ordered[base+i]=static_cast<int>(static_cast<unsigned>(rank[i]));
}
} // namespace
} // namespace hbm5::dsa

using namespace hbm5::dsa;
extern "C" cudaError_t hbm5_dsa_index_proj(const void* x, const void* wk, const void* ww,
                                              void* out_k, void* out_w, int n, cudaStream_t stream) {
    uint8_t natural=(reinterpret_cast<uintptr_t>(wk)&2) ? 2 : 4;
    return hbm5_dsa_index_proj_aligned(x,wk,ww,out_k,out_w,n,natural,stream);
}

extern "C" cudaError_t hbm5_dsa_index_proj_aligned(const void* x,const void* wk,const void* ww,
                                                      void* out_k,void* out_w,int n,uint8_t wk_alignment,
                                                      cudaStream_t stream) {
    return hbm5_dsa_index_proj_ordered(x,wk,ww,out_k,out_w,n,wk_alignment,stream,0);
}
static cudaError_t index_project(const void* x,const void* wk,const void* ww,
                                                      void* out_k,void* out_w,int n,uint8_t wk_alignment,
                                                      cudaStream_t stream,int decode,bool cohort) {
    if (unsigned(decode)>1) return cudaErrorInvalidValue;
    if (!valid(n,1) || !aligned(x) || !aligned(wk,2) || !aligned(out_k,2) ||
        (out_w && (!aligned(ww,2) || !aligned(out_w,2)))) return cudaErrorInvalidValue;
    auto* input=static_cast<const bf*>(x);
    auto* k=static_cast<const bf*>(wk);
    auto* w=static_cast<const bf*>(ww);
    auto* y=static_cast<bf*>(out_k);
    auto* z=static_cast<bf*>(out_w);
    const int width=out_w ? 132 : 128;
    if (decode && n>8) {
        dim3 panels(width,ceil_div(n,8));
        index_vector<8><<<panels,128,0,stream>>>(input,k,w,y,z,n);
    } else if (n<=8) {
        if (n==1) index_vector<1><<<width,128,0,stream>>>(input,k,w,y,z,n);
        else if (n<=4) index_vector<4><<<width,128,0,stream>>>(input,k,w,y,z,n);
        else index_vector<8><<<width,128,0,stream>>>(input,k,w,y,z,n);
    } else {
        dim3 grid(ceil_div(width,16),ceil_div(n,8));
        if ((cohort || n<=64) && wk_alignment==2)
            index_hmma<24><<<grid,768,0,stream>>>(input,k,w,y,z,n);
        else if (cohort || n<=64)
            index_hmma<16><<<grid,512,0,stream>>>(input,k,w,y,z,n);
        else if (n>=1024)
            index_hmma<8,true><<<grid,256,0,stream>>>(input,k,w,y,z,n);
        else index_hmma<8><<<grid,256,0,stream>>>(input,k,w,y,z,n);
    }
    return cudaPeekAtLastError();
}

extern "C" cudaError_t hbm5_dsa_index_proj_ordered(const void* x,const void* wk,const void* ww,
                                                      void* out_k,void* out_w,int n,uint8_t wk_alignment,
                                                      cudaStream_t stream,int decode) {
    return index_project(x,wk,ww,out_k,out_w,n,wk_alignment,stream,decode,false);
}
extern "C" cudaError_t hbm5_dsa_index_proj_short(const void* x,const void* wk,const void* ww,
                                     void* out_k,void* out_w,int n,uint8_t wk_alignment,cudaStream_t stream) {
    if (n<34) return cudaErrorInvalidValue;
    return index_project(x,wk,ww,out_k,out_w,n,wk_alignment,stream,0,true);
}

extern "C" cudaError_t hbm5_dsa_q_norm(const void* x, const void* w, const void* b,
                                         void* out, int tokens, cudaStream_t stream) {
    if (!aligned(x,2) || !aligned(w,2) || !aligned(b,2) || !aligned(out,2) ||
        !valid(tokens, 1)) return cudaErrorInvalidValue;
    q_norm<<<tokens,128,0,stream>>>(static_cast<const bf*>(x),static_cast<const bf*>(w),
                                     static_cast<const bf*>(b),static_cast<bf*>(out));
    return cudaPeekAtLastError();
}

extern "C" size_t hbm5_dsa_workspace_bytes(int tokens, int context) {
    if (!valid(tokens, context)) return 0;
    return size_t(tokens) * (512 + 4*sizeof(float)) +
        core_bytes(tokens,context) + traversal_bytes(tokens,context);
}

extern "C" cudaError_t hbm5_dsa_cache_write(const Pages* pages, const Input* input,
                                               cudaStream_t stream) {
    if (!pages || !input || !valid(*pages) || !aligned(pages->kv) || !aligned(pages->index) ||
        !aligned(input->key,2) || !aligned(input->value,2) || !aligned(input->index_k,2) ||
        !aligned(input->k_norm_w,2) || !aligned(input->k_norm_b,2))
        return cudaErrorInvalidValue;
    Input in{};
    in.key = input->key;
    in.value = input->value;
    in.index_k = input->index_k;
    in.k_norm_w = input->k_norm_w;
    in.k_norm_b = input->k_norm_b;
    // Launch just warps 0..3 (K/V) and 4 (index K). The query path, including
    // its failed-page cleanup, can only be entered by warps >= 5.
    constexpr int threads = 5 * 32;
    if (pages->draft)
        cache_write<true,false><<<pages->tokens,threads,0,stream>>>(*pages,in,nullptr,nullptr);
    else
        cache_write<false,false><<<pages->tokens,threads,0,stream>>>(*pages,in,nullptr,nullptr);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t hbm5_dsa_forward(const Pages* pages, const Input* input,
                                          void* workspace, size_t bytes, cudaStream_t stream) {
    // The standalone API has no prefill flag. Each supplied query
    // contracts its actual causal history, including batched tree paths.
    return hbm5_dsa_forward_ordered(pages,input,workspace,bytes,stream,1);
}

static cudaError_t forward_target(const Pages* pages, const Input* input,
                                          void* workspace, size_t bytes, cudaStream_t stream,int decode_order,bool broadcast) {
    if (decode_order!=0 && decode_order!=1) return cudaErrorInvalidValue;
    if (!pages || !input || !valid(*pages) || !aligned(workspace) ||
        bytes < hbm5_dsa_workspace_bytes(pages->tokens,pages->max_context))
        return cudaErrorInvalidValue;
    auto p = *pages;
    auto in = *input;
    if (broadcast && (p.draft || !decode_order || in.reuse_indices || p.max_context<=topk ||
                      (p.tokens!=4 && p.tokens!=8 && p.tokens!=16) ||
                      bytes<size_t(p.tokens)*528+traversal_bytes(p.tokens,p.max_context)+
                            hbm5_dsa_selected_workspace_bytes(p.tokens,p.max_context)))
        return cudaErrorInvalidValue;
    // Reject malformed inputs before cache_write modifies any page.
    if (!aligned(p.kv) || !aligned(in.key,2) || !aligned(in.value,2) || !aligned(in.query) ||
        !aligned(in.indices,4) || !aligned(in.output,2) ||
        (in.reuse_indices != 0 && in.reuse_indices != 1)) return cudaErrorInvalidValue;
    if (!in.reuse_indices && (!aligned(p.index) || !aligned(in.index_q,2) ||
        !aligned(in.index_k,2) || !aligned(in.k_norm_b,2) || !aligned(in.k_norm_w,2) ||
        !aligned(in.weights,2) || (in.quant_q && !aligned(in.quant_q)) ||
        (in.scaled_weights && !aligned(in.scaled_weights,4))))
        return cudaErrorInvalidValue;
    auto iq = in.quant_q ? in.quant_q : static_cast<uint8_t*>(workspace);
    auto iw = in.scaled_weights ? in.scaled_weights :
              reinterpret_cast<float*>(static_cast<uint8_t*>(workspace) + p.tokens*512);
    auto* mem = static_cast<uint8_t*>(workspace) + p.tokens*528;
    bytes -= p.tokens*528;
    if (in.reuse_indices) {
        if (p.draft) cache_write<true,true><<<p.tokens,128,0,stream>>>(p,in,iq,iw);
        else cache_write<false,true><<<p.tokens,128,0,stream>>>(p,in,iq,iw);
    } else {
        if (p.draft) cache_write<true,false><<<p.tokens,288,0,stream>>>(p,in,iq,iw);
        else cache_write<false,false><<<p.tokens,288,0,stream>>>(p,in,iq,iw);
    }
    auto err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;
    const int* traversal=in.indices;
    if (!in.reuse_indices) {
        err = hbm5_dsa_select(&p,iq,iw,in.indices,mem,bytes,stream);
        if (err != cudaSuccess) return err;
        if (p.max_context>topk) {
            // Keep scores alive through the permutation. The stream-ordered
            // attention pass can then reuse the entire core for partials.
            bytes=core_bytes(p.tokens,p.max_context);
            if (broadcast)
                bytes=std::max(bytes,hbm5_dsa_selected_workspace_bytes(p.tokens,p.max_context));
            auto* ordered=reinterpret_cast<int*>(mem+bytes);
            score_traversal<<<p.tokens,sort_threads,0,stream>>>(
                p,reinterpret_cast<const unsigned*>(mem),in.indices,ordered);
            if (auto e=cudaPeekAtLastError(); e!=cudaSuccess) return e;
            traversal=ordered;
        }
    }
    if (broadcast)
        return hbm5_dsa_attend_selected(&p,in.query,traversal,in.output,mem,bytes,stream);
    // A reuse-only caller supplies logical IDs without a score buffer.
    // Its traversal stays in the supplied order. Never read stale scratch.
    return hbm5_dsa_attend_ordered(&p,in.query,traversal,in.output,mem,bytes,stream,decode_order);
}

extern "C" cudaError_t hbm5_dsa_forward_ordered(const Pages* pages, const Input* input,
        void* workspace,size_t bytes,cudaStream_t stream,int decode_order) {
    return forward_target(pages,input,workspace,bytes,stream,decode_order,false);
}
extern "C" cudaError_t hbm5_dsa_forward_selected(const Pages* pages, const Input* input,
        void* workspace,size_t bytes,cudaStream_t stream,int decode_order) {
    return forward_target(pages,input,workspace,bytes,stream,decode_order,true);
}
