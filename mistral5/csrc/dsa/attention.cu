#include "impl.cuh"
#include "prefix.h"
#include "attention_shape.cuh"
#include <math_constants.h>

namespace hbm5::dsa {
namespace {
__device__ __forceinline__ unsigned pair(const bf* ptr) {
    return *reinterpret_cast<const unsigned*>(ptr);
}
__device__ __forceinline__ unsigned load_pair(const uint8_t* row, int col, float scale) {
    auto packed = *reinterpret_cast<const unsigned short*>(row + col);
    __half2 decoded(__nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3));
    const float2 f = __half22float2(decoded);
    auto a = __bfloat16_as_ushort(__float2bfloat16_rn(f.x*scale));
    auto b = __bfloat16_as_ushort(__float2bfloat16_rn(f.y*scale));
    return unsigned(a) | (unsigned(b) << 16);
}
template<bool Draft>
__device__ __forceinline__ unsigned read_pair(const uint8_t* kv, int slot_id,
                                               int col, const float4& scales) {
    if (slot_id < 0) return 0;
    if constexpr (Draft) return pair(reinterpret_cast<const bf*>(kv) + size_t(slot_id)*512 + col);
    float s = col < 256 ? (col < 128 ? scales.x : scales.y)
                        : (col < 384 ? scales.z : scales.w);
    return load_pair(kv + size_t(slot_id)*528, col, s);
}

__device__ __forceinline__ void mma(float (&x)[4], const bf* a0, const bf* a1,
                                    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(pair(a0)), "r"(pair(a1)), "r"(pair(a0+8)), "r"(pair(a1+8)),
          "r"(b0), "r"(b1));
}

// First pass uses part of the existing 4096-float numerator allocation for
// the logits, then the selected physical slots and V scales. The second pass
// overwrites these words only after a CTA-wide barrier. Local peaks remain
// immutable until the merge because other CTAs read them.
constexpr int slot_start = 16 * tile;
constexpr int vscale_start = slot_start + tile;
constexpr int peak_start = 16 * 256;
constexpr int mass_start = peak_start + 16;
static_assert(vscale_start + 2 * tile <= peak_start && mass_start + 16 == split_width);
static_assert(topk / tile == 32);

__device__ __forceinline__ float head_peak(float peak) {
    #pragma unroll
    for (int d=4; d>0; d>>=1) peak = fmaxf(peak,__shfl_xor_sync(mask,peak,d));
    return peak;
}

// All 16 heads share one staged copy of each V fragment. The one-page
// specialization consumes the QK logits directly from this CTA's shared memory.
template<bool Draft, bool Single>
__device__ __forceinline__ void value_product(Pages p, int row, const int* physical,
        const float4* scale, const float (*logits)[64], float* out,
        const float* first_peak, bf* result) {
    __shared__ float denominator[16];
    __shared__ __align__(16) unsigned short weights[16][64];
    __shared__ __align__(16) unsigned short values[64][264];
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5, g = lane / 4, p2 = 2 * (lane % 4);
    for (int index=tid; index<64*128; index+=128) {
        int r = index/128, col = (index%128)*2;
        float4 sc = Draft ? make_float4(1,1,1,1) : scale[r];
        unsigned v = read_pair<Draft>(p.kv,physical[r],col+256,sc);
        *reinterpret_cast<unsigned*>(&values[r][col]) = v;
    }
    __syncthreads();
    const int head = tid / 8, part = tid % 8;
    float peak = -CUDART_INF_F;
    if constexpr (Single) {
        #pragma unroll
        for (int i=0; i<64; i+=8) peak = fmaxf(peak,logits[head][i+part]);
    } else {
        // The eight lanes for this head cover every previous tile and this
        // one. At most four FP32 reads per lane in a 2048-key context.
        for (int s=part; s<=int(blockIdx.x); s+=8)
            peak = fmaxf(peak,first_peak[s*split_width+head]);
    }
    peak = head_peak(peak);
    // Fold a contiguous 64-key row as two 32-key slices followed by
    // reductions at distances 16, 8, 4, 2 and 1. Eight physical lanes
    // per head each retain four of the 32 logical lanes.
    float partial[4] = {};
    #pragma unroll
    for (int i=0; i<64; i+=8) {
        float v = logits[head][i+part];
        float e = v == -CUDART_INF_F ? 0.f : exp2f(v-peak);
        weights[head][i+part] = __bfloat16_as_ushort(__float2bfloat16_rn(e));
        partial[(i/8)%4] = __fadd_rn(partial[(i/8)%4],e);
    }
    float sum = __fadd_rn(__fadd_rn(partial[0],partial[2]),__fadd_rn(partial[1],partial[3]));
    #pragma unroll
    for (int d=4; d>0; d>>=1) sum = __fadd_rn(sum,__shfl_xor_sync(mask,sum,d));
    if (!part) {
        if constexpr (Single) {
            if (!isfinite(sum) || sum <= 0.f) atomicOr(p.errors, HBM5_DSA_NONFINITE);
            denominator[head] = sum > 0.f ? sum : 1.f;
        } else {
            out[mass_start+head] = sum;
        }
    }
    // All reads of this tile's temporary logits/metadata precede any
    // in-place PV write. Cross-CTA accesses only touch the immutable peaks.
    __syncthreads();
    #pragma unroll 2
    for (int c=warp*64; c<(warp+1)*64; c+=8) {
        float a[4] = {};
        #pragma unroll
        for (int k=0; k<64; k+=16) {
            int t = k+p2;
            unsigned b0 = values[t][c+g] | (unsigned(values[t+1][c+g]) << 16);
            unsigned b1 = values[t+8][c+g] | (unsigned(values[t+9][c+g]) << 16);
            mma(a,reinterpret_cast<const bf*>(&weights[g][t]),
                reinterpret_cast<const bf*>(&weights[g+8][t]),b0,b1);
        }
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int h = g+8*(j/2);
            int offset = h*256+c+p2+(j&1);
            if constexpr (Single) {
                if (!isfinite(a[j])) atomicOr(p.errors, HBM5_DSA_NONFINITE);
                result[size_t(row)*4096+offset] = __float2bfloat16_rn(__fdiv_rn(a[j],denominator[h]));
            } else {
                out[offset] = a[j];
            }
        }
    }
}

// 4 warps handle disjoint 16-key stripes of one 64-key split. Every K pair
// enters one warp as the B operand for all 16 heads. V is staged once,
// then consumed by four nonoverlapping 64-feature output tiles.
template<bool Draft, bool Single>
__global__ void mqa(Pages p, const bf* query, const int* ids, float* partial, bf* result) {
    __shared__ int physical[64];
    __shared__ float4 scale[64];
    __shared__ float logits[16][64];
    int split = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5, g = lane / 4, p2 = 2 * (lane % 4);
    int n = length(p,row);
    int count = min(n,topk);
    int begin = split * tile;
    if (begin >= count) {
        if constexpr (Single)
            for (int i=tid; i<4096; i+=128) result[size_t(row)*4096+i] = __float2bfloat16_rn(0);
        return;
    }
    float* out = partial + (size_t(row)*gridDim.x + split)*split_width;
    if (tid < tile) {
        int ix = -1;
        // Mask padding and validate causality before page-table or KV access.
        if (begin+tid < count) {
            int id = ids[size_t(row)*topk+begin+tid];
            if (unsigned(id) < unsigned(n)) ix = slot<Draft>(p,row,id);
            else atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
        }
        physical[tid] = ix;
        if constexpr (!Single) out[slot_start+tid] = __int_as_float(ix);
        if constexpr (!Draft) {
            float4 sc = ix >= 0 ? *reinterpret_cast<const float4*>(p.kv + size_t(ix)*528 + 512)
                                : make_float4(0,0,0,0);
            scale[tid] = sc;
            if constexpr (!Single)
                reinterpret_cast<float2*>(out+vscale_start)[tid] = make_float2(sc.z, sc.w);
        }
    }
    __syncthreads();
    const bf* q=query + size_t(row)*4096 + g*256 + p2;
    constexpr int q_hi=8*256;
    #pragma unroll
    for (int sub=0; sub<16; sub+=8) {
        int key = warp*16 + sub + g;
        int ix = physical[key];
        float4 sc = Draft ? make_float4(1,1,1,1) : scale[key];
        constexpr int chains = 4;
        float parts[chains][4] = {};
        #pragma unroll (4 / chains)
        for (int base=0; base<256; base+=16*chains) {
            #pragma unroll
            for (int i=0; i<chains; ++i) {
                int c = base+16*i;
                unsigned b0 = read_pair<Draft>(p.kv,ix,c+p2,sc);
                unsigned b1 = read_pair<Draft>(p.kv,ix,c+p2+8,sc);
                mma(parts[i],q+c,q+c+q_hi,b0,b1);
            }
        }
        auto& a = parts[0];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            a[j]=__fadd_rn(a[j],parts[1][j]);
            if constexpr (chains==4)
                a[j]=__fadd_rn(a[j],__fadd_rn(parts[2][j],parts[3][j]));
        }
        int col = warp*16+sub+p2;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int k = col + (j & 1);
            // Vendor logits use log2(e) / sqrt(256) with an exp2 softmax.
            logits[g+8*(j/2)][k] = physical[k] >= 0 ? a[j] * 0.09016844005556021f
                                                     : -CUDART_INF_F;
        }
    }

    if constexpr (Single) {
        // Each value warp only needs physical and scale here. The CTA
        // barrier after staging V also publishes all QK logits.
        value_product<Draft,true>(p,row,physical,scale,logits,nullptr,nullptr,result);
    } else {
        __syncthreads();
        const int head=tid/8, part=tid%8;
        float peak=-CUDART_INF_F;
        #pragma unroll
        for (int i=0; i<64; i+=8) {
            float x=logits[head][i+part];
            out[head*tile+i+part]=x;
            peak=fmaxf(peak,x);
        }
        peak=head_peak(peak);
        if (!part) out[peak_start+head]=peak;
    }
}

// QK and PV run on the same stream. That kernel boundary exposes every
// completed local peak without any inter-block waiting or device-wide fence.
template<bool Draft>
__global__ void finish_tiles(Pages p, float* partial) {
    __shared__ int physical[64];
    __shared__ float4 scale[64];
    int split = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (split*tile >= min(length(p,row),topk)) return;
    float* base = partial + size_t(row)*gridDim.x*split_width;
    float* out = base + split*split_width;
    if (tid < tile) {
        physical[tid] = __float_as_int(out[slot_start+tid]);
        if constexpr (!Draft) {
            float2 sv = reinterpret_cast<const float2*>(out+vscale_start)[tid];
            scale[tid] = make_float4(0,0,sv.x,sv.y);
        }
    }
    __syncthreads();
    value_product<Draft,false>(p,row,physical,scale,
        reinterpret_cast<const float (*)[64]>(out),out,base+peak_start,nullptr);
}

template<bool Prefix=false>
__global__ void combine(Pages p, const float* partial, int stride, bf* result) {
    __shared__ float coeff[32];
    __shared__ float mass[32];
    int row = blockIdx.y, h = blockIdx.x, c = threadIdx.x;
    int n = Prefix ? prefix_depth(p, row, length(p, 0) - 1) : length(p, row);
    int parts = int(ceil_div(min(n,topk),tile));
    const float* base = partial + size_t(row)*stride*split_width;
    if (c < 32) {
        // Inclusive max has no rounding error. One warp reconstructs the same
        // ordered peaks as the PV kernel, sharing its rescale factors across
        // all 256 output channels. Never inspect an inactive split.
        float peak = c < parts ? base[c*split_width+peak_start+h] : -CUDART_INF_F;
        mass[c] = c < parts ? base[c*split_width+mass_start+h] : 0.f;
        #pragma unroll
        for (int d=1; d<32; d*=2) {
            float other = __shfl_up_sync(mask,peak,d);
            if (c >= d) peak = fmaxf(peak,other);
        }
        float prev = __shfl_up_sync(mask,peak,1);
        coeff[c] = c && prev != -CUDART_INF_F ? exp2f(prev-peak) : 0.f;
    }
    __syncthreads();
    float numerator = 0, denominator = 0;
    for (int i=0; i<parts; ++i) {
        // Match the reference recurrence: first rescale the old accumulator,
        // then add this tile, whose BF16 probabilities used its running peak.
        float a = coeff[i];
        denominator = __fadd_rn(__fmul_rn(denominator,a),mass[i]);
        numerator = __fadd_rn(__fmul_rn(numerator,a),base[i*split_width+h*256+c]);
    }
    if (n && (!isfinite(denominator) || !isfinite(numerator) || denominator <= 0))
        atomicOr(p.errors,HBM5_DSA_NONFINITE);
    result[size_t(row)*4096 + h*256+c] =
        __float2bfloat16_rn(denominator > 0.f ? numerator/denominator : 0.f);
}
// Each CTA owns four heads and an independent section of a 64-key split.
// The logical contraction width is taken from live rows, never graph capacity.
// K and V occupy the same padded shared tile at different times. Each dot
// product runs once, on pairs of BF16 inputs with native FP32 accumulation.
constexpr int ordered_heads = 4;
constexpr int ordered_width = ordered_heads*256;
constexpr int ordered_slots = ordered_heads*tile;
constexpr int ordered_scales = ordered_slots + tile;
static_assert(ordered_scales + 2*tile <= ordered_width);
using DensePage = unsigned short (*)[258];

__device__ __forceinline__ float low_bf(unsigned x) { return __uint_as_float(x<<16); }
__device__ __forceinline__ float high_bf(unsigned x) { return __uint_as_float(x & 0xffff0000u); }

struct PageContraction {
    int width;
    int pv_span;
    bool stripes;
    bool single_key;
};

__device__ __forceinline__ PageContraction page_shape(const Pages& p,int row,int count,
                                                      int begin,bool decode) {
    int q = decode ? 1 : min(128,p.tokens-(row/128)*128);
    int width=min(tile, (q==1 ? count : min(p.max_context,topk))-begin);
    int span=tile;
    if (q==1) span=width>=63 ? 16 : (width+1)/2;
    else if (q<=16 && q*width>=512) span=(width+1)/2;
    return {width,span,q==1 || width==1 || (q*width>=512 && width<=45),
            q<=9 && width==1 && begin>0};
}

__device__ __forceinline__ PageContraction page_shape(const Pages& p,int row,int count,
                                                      int begin,const ShortWidths& widths) {
    Pages prompt=p;
    prompt.tokens=prompt.max_context=widths.rows[row];
    return page_shape(prompt,0,count,begin,false);
}

__device__ __forceinline__ float score_pairs(const bf* q,const unsigned short* key,
                                            PageContraction shape) {
    float sum=0.f;
    if (shape.single_key) {
        float partial[16];
        #pragma unroll
        for (int j=0; j<16; ++j) {
            float f=0.f;
            #pragma unroll
            for (int i=j*16; i<(j+1)*16; i+=2) {
                unsigned x=pair(q+i), y=*reinterpret_cast<const unsigned*>(key+i);
                f=__fmaf_rn(low_bf(x),low_bf(y),f);
                f=__fmaf_rn(high_bf(x),high_bf(y),f);
            }
            partial[j]=f;
        }
        #pragma unroll
        for (int s=8; s; s/=2) {
            #pragma unroll
            for (int j=0; j<s; ++j) partial[j]=__fadd_rn(partial[j],partial[j+s]);
        }
        sum=partial[0];
    } else if (shape.stripes) {
        float partial[16]={};
        #pragma unroll 2
        for (int base=0; base<256; base+=16) {
            #pragma unroll
            for (int i=0; i<16; i+=2) {
                unsigned x=pair(q+base+i), y=*reinterpret_cast<const unsigned*>(key+base+i);
                partial[i]=__fmaf_rn(low_bf(x),low_bf(y),partial[i]);
                partial[i+1]=__fmaf_rn(high_bf(x),high_bf(y),partial[i+1]);
            }
        }
        #pragma unroll
        for (int i=0; i<16; ++i) sum=__fadd_rn(sum,partial[i]);
    } else {
        #pragma unroll 8
        for (int i=0; i<256; i+=2) {
            unsigned x=pair(q+i), y=*reinterpret_cast<const unsigned*>(key+i);
            sum=__fmaf_rn(low_bf(x),low_bf(y),sum);
            sum=__fmaf_rn(high_bf(x),high_bf(y),sum);
        }
    }
    return __fmul_rn(sum,0.09016844005556021f);
}

template<bool Draft,int Offset>
__device__ __forceinline__ void fill_dense(const Pages& p,const int* physical,
                                          const float4* scale,DensePage data,int active) {
    #pragma unroll 4
    for (int i=threadIdx.x; i<active*128; i+=256) {
        int k=i/128, c=2*(i%128);
        float4 sc=Draft ? make_float4(1,1,1,1) : scale[k];
        *reinterpret_cast<unsigned*>(data[k]+c)=read_pair<Draft>(p.kv,physical[k],c+Offset,sc);
    }
}

template<bool Draft,bool Single>
__device__ __forceinline__ void dense_values(const Pages& p,int row,
        const int* physical,const float4* scale,DensePage data,
        const float* scores,float* base,float* out,bf* result,
        PageContraction shape,int active) {
    __shared__ unsigned short weights[ordered_heads][64];
    __shared__ float mass[ordered_heads];
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32, h0=blockIdx.z*ordered_heads;
    fill_dense<Draft,256>(p,physical,scale,data,active);
    if (warp<ordered_heads) {
        float a=scores[warp*64+lane], b=scores[warp*64+lane+32];
        float peak=-CUDART_INF_F;
        if constexpr (Single) peak=fmaxf(a,b);
        else if (lane<=int(blockIdx.x)) peak=base[lane*split_width+peak_start+h0+warp];
        #pragma unroll
        for (int d=16; d; d>>=1) peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d));
        float x=a == -CUDART_INF_F ? 0.f : exp2f(a-peak);
        float y=b == -CUDART_INF_F ? 0.f : exp2f(b-peak);
        weights[warp][lane]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
        weights[warp][lane+32]=__bfloat16_as_ushort(__float2bfloat16_rn(y));
        float sum=warp_sum(__fadd_rn(x,y));
        if (!lane) {
            if constexpr (Single) {
                if (!isfinite(sum) || sum<=0.f) atomicOr(p.errors,HBM5_DSA_NONFINITE);
                mass[warp]=sum>0.f ? sum : 1.f;
            } else {
                out[mass_start+h0+warp]=sum;
            }
        }
    }
    __syncthreads();
    int h=tid/64, c=(tid%64)*2;
    float total[4]={};
    for (int start=0; start<active; start+=shape.pv_span) {
        float part[4]={};
        int stop=min(active,start+shape.pv_span);
        #pragma unroll 4
        for (int i=start; i<stop; ++i) {
            float w=low_bf(weights[h][i]);
            #pragma unroll
            for (int u=0; u<2; ++u) {
                unsigned v=*reinterpret_cast<unsigned*>(data[i]+c+128*u);
                part[u*2]=__fmaf_rn(w,low_bf(v),part[u*2]);
                part[u*2+1]=__fmaf_rn(w,high_bf(v),part[u*2+1]);
            }
        }
        #pragma unroll
        for (int i=0; i<4; ++i) total[i]=__fadd_rn(total[i],part[i]);
    }
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int index=(h0+h)*256+c+(i/2)*128+(i%2);
        if constexpr (Single) {
            if (!isfinite(total[i])) atomicOr(p.errors,HBM5_DSA_NONFINITE);
            result[size_t(row)*4096+index]=__float2bfloat16_rn(__fdiv_rn(total[i],mass[h]));
        } else out[index]=total[i];
    }
}

template<bool Draft,bool Single,bool Values,class Order>
__device__ __forceinline__ void apply_pairs(Pages p,const bf* query,const int* ids,float* partial,
                                            bf* result,const Order& decode) {
    __shared__ __align__(16) unsigned short data[64][258];
    __shared__ int physical[64];
    __shared__ float4 scale[64];
    __shared__ float logits[ordered_heads*64];
    int row=blockIdx.y, split=blockIdx.x, h0=blockIdx.z*ordered_heads;
    int tid=threadIdx.x, h=tid/64, k=tid%64;
    int n=length(p,row), count=min(n,topk), begin=split*tile;
    if (begin>=count) {
        if constexpr (Single) {
            for (int i=tid; i<ordered_width; i+=256)
                result[size_t(row)*4096+h0*256+i]=__float2bfloat16_rn(0);
        }
        return;
    }
    int active=min(tile,count-begin);
    float* base=partial+size_t(row)*gridDim.x*split_width;
    float* out=base+split*split_width;
    float* local=out+h0*256;
    PageContraction shape=page_shape(p,row,count,begin,decode);
    if (tid<tile) {
        if constexpr (Values) {
            physical[tid]=__float_as_int(local[ordered_slots+tid]);
            if constexpr (!Draft) {
                auto sc=reinterpret_cast<float2*>(local+ordered_scales)[tid];
                scale[tid]=make_float4(0,0,sc.x,sc.y);
            }
        } else {
            int ix=-1;
            if (tid<active) {
                int id=ids[size_t(row)*topk+begin+tid];
                if (unsigned(id)<unsigned(n)) ix=slot<Draft>(p,row,id);
                else atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
            }
            physical[tid]=ix;
            if constexpr (!Single) local[ordered_slots+tid]=__int_as_float(ix);
            if constexpr (!Draft) {
                float4 sc=ix>=0 ? *reinterpret_cast<const float4*>(p.kv+size_t(ix)*528+512)
                                : make_float4(0,0,0,0);
                scale[tid]=sc;
                if constexpr (!Single)
                    reinterpret_cast<float2*>(local+ordered_scales)[tid]=make_float2(sc.z,sc.w);
            }
        }
    }
    __syncthreads();
    if constexpr (Values) {
        dense_values<Draft,false>(p,row,physical,scale,data,local,base,out,result,shape,active);
    } else {
        fill_dense<Draft,0>(p,physical,scale,data,active);
        __syncthreads();
        const bf* q=query+size_t(row)*4096+(h0+h)*256;
        float score=physical[k]>=0 ? score_pairs(q,data[k],shape) : -CUDART_INF_F;
        logits[tid]=score;
        __syncthreads(); // Last K read before the shared tile is reused for V.
        if constexpr (Single) {
            dense_values<Draft,true>(p,row,physical,scale,data,logits,base,out,result,shape,active);
        } else {
            local[tid]=score;
            if (tid<ordered_heads*32) {
                int head=tid/32, lane=tid%32;
                float peak=fmaxf(logits[head*64+lane],logits[head*64+lane+32]);
                #pragma unroll
                for (int d=16; d; d>>=1)
                    peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d));
                if (!lane) out[peak_start+h0+head]=peak;
            }
        }
    }
}

template<bool Draft,bool Single,bool Values>
__global__ void page_pairs(Pages p,const bf* query,const int* ids,float* partial,
                           bf* result,bool decode) {
    apply_pairs<Draft,Single,Values>(p,query,ids,partial,result,decode);
}

template<bool Draft>
__global__ void short_pairs(Pages p,const bf* query,const int* ids,float* partial,
                            bf* result,const __grid_constant__ ShortWidths widths) {
    apply_pairs<Draft,true,false>(p,query,ids,partial,result,widths);
}

template<bool Draft>
cudaError_t run_pairs(Pages p,const bf* q,const int* ids,float* partial,
                      bf* result,bool decode,cudaStream_t stream) {
    int stride=splits(p.max_context);
    dim3 grid(stride,p.tokens,16/ordered_heads);
    if (stride==1) {
        page_pairs<Draft,true,false><<<grid,256,0,stream>>>(p,q,ids,partial,result,decode);
        return cudaPeekAtLastError();
    }
    page_pairs<Draft,false,false><<<grid,256,0,stream>>>(p,q,ids,partial,result,decode);
    if (auto e=cudaPeekAtLastError(); e!=cudaSuccess) return e;
    page_pairs<Draft,false,true><<<grid,256,0,stream>>>(p,q,ids,partial,result,decode);
    if (auto e=cudaPeekAtLastError(); e!=cudaSuccess) return e;
    combine<<<dim3(16,p.tokens),256,0,stream>>>(p,partial,stride,result);
    return cudaPeekAtLastError();
}


#include "sm120_decode_attention.cuh"
#include "sm120_prefix.cuh"
#include "sm120_sparse.cuh"
} // namespace
} // namespace hbm5::dsa

using namespace hbm5::dsa;
extern "C" cudaError_t hbm5_dsa_attend(const Pages* pages, const void* query,
                                        const int32_t* ids, void* output, void* workspace,
                                        size_t bytes, cudaStream_t stream) {
    // The standalone API has no prefill flag. Each supplied query
    // contracts its actual causal history, including batched tree paths.
    return hbm5_dsa_attend_ordered(pages,query,ids,output,workspace,bytes,stream,1);
}

extern "C" cudaError_t hbm5_dsa_attend_ordered(const Pages* pages, const void* query,
                                        const int32_t* ids, void* output, void* workspace,
                                        size_t bytes, cudaStream_t stream,int decode_order) {
    if (decode_order!=0 && decode_order!=1) return cudaErrorInvalidValue;
    if (!pages || !valid(*pages) || !aligned(pages->kv) || !aligned(query) ||
        !aligned(ids,4) || !aligned(output,2) ||
        !aligned(workspace) || bytes < partial_bytes(pages->tokens,pages->max_context))
        return cudaErrorInvalidValue;
    const Pages p = *pages;
    const auto* q = static_cast<const bf*>(query);
    auto partial = static_cast<float*>(workspace);
    auto result = static_cast<bf*>(output);
    // The page length of a live row can be less than the graph bucket.
    // Use the same slot(), ancestor mask and cumulative maxima on all rows.
    if (decode_order && p.tokens<=128) {
        if (p.draft) {
            if (p.max_context<=64 || (p.tokens>=64 && p.max_context<=2048))
                return focus::run<true,1,4,4>(p,q,ids,partial,result,stream);
            if (p.tokens<=8 || p.max_context<=512)
                return focus::run<true,3,4,4>(p,q,ids,partial,result,stream);
        } else {
            if (p.max_context<=64) {
                if (p.tokens<=16) return focus::run<false,1,8,4>(p,q,ids,partial,result,stream);
                return focus::run<false,1,4,4>(p,q,ids,partial,result,stream);
            }
            return focus::run<false,3,4,4>(p,q,ids,partial,result,stream);
        }
    }
    // A cohort can supply more than 64 rows, each from a short prompt.
    if (decode_order || p.tokens<=64 || p.max_context<=64) {
        return p.draft ? run_pairs<true>(p,q,ids,partial,result,decode_order,stream)
                       : run_pairs<false>(p,q,ids,partial,result,decode_order,stream);
    }
    int stride = splits(p.max_context);
    dim3 grid(stride,p.tokens);
    // The mask in slot() is shared by selector and attention. Only
    // ancestor slots enter the local QK maxima, including at 2048+ tokens.
    // A short row needs no partials. Long rows use separate stream-ordered
    // QK and PV launches to publish all running peaks without a grid barrier.
    if (stride==1) {
        if (p.draft) mqa<true,true><<<grid,128,0,stream>>>(p,q,ids,partial,result);
        else mqa<false,true><<<grid,128,0,stream>>>(p,q,ids,partial,result);
        return cudaPeekAtLastError();
    }
    if (p.draft) mqa<true,false><<<grid,128,0,stream>>>(p,q,ids,partial,result);
    else mqa<false,false><<<grid,128,0,stream>>>(p,q,ids,partial,result);
    if (auto error=cudaPeekAtLastError(); error!=cudaSuccess) return error;
    if (p.draft) finish_tiles<true><<<grid,128,0,stream>>>(p,partial);
    else finish_tiles<false><<<grid,128,0,stream>>>(p,partial);
    if (auto error=cudaPeekAtLastError(); error!=cudaSuccess) return error;
    combine<<<dim3(16,p.tokens),256,0,stream>>>(p,partial,stride,result);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t hbm5_dsa_attend_short(const Pages* pages,const void* query,
                                            const int32_t* ids,void* output,void* workspace,
                                            size_t bytes,cudaStream_t stream,
                                            const int32_t* host_offsets,int count,int first) {
    ShortWidths widths{};
    if (!pages || !valid(*pages) || pages->tree_ancestors ||
        !short_widths(widths,host_offsets,count,first,pages->tokens,pages->max_context) ||
        !aligned(pages->kv) || !aligned(query) || !aligned(ids,4) || !aligned(output,2) ||
        !aligned(workspace) || bytes<partial_bytes(pages->tokens,pages->max_context))
        return cudaErrorInvalidValue;
    dim3 grid(1,pages->tokens,16/ordered_heads);
    auto* q=static_cast<const bf*>(query);
    auto* result=static_cast<bf*>(output);
    auto* partial=static_cast<float*>(workspace);
    if (pages->draft)
        short_pairs<true><<<grid,256,0,stream>>>(*pages,q,ids,partial,result,widths);
    else short_pairs<false><<<grid,256,0,stream>>>(*pages,q,ids,partial,result,widths);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t hbm5_dsa_attend_prefix(const Hbm5DsaPages* pages,
        const void* query,void* output,void* workspace,size_t bytes,cudaStream_t stream) {
    if(!pages || !valid(*pages) || pages->draft || pages->max_context>topk ||
       !aligned(pages->kv) || !aligned(query) || !aligned(output,2) || !aligned(workspace) ||
       bytes<size_t(pages->tokens)*splits(pages->max_context)*(split_width+prefix::logit_stride)*sizeof(float))
        return cudaErrorInvalidValue;
    const auto* q=static_cast<const bf*>(query);
    auto* result=static_cast<bf*>(output);
    auto* partial=static_cast<float*>(workspace);
    switch(pages->tokens) {
        case 4: return prefix::run<4>(*pages,q,result,partial,stream);
        case 8: return prefix::run<8>(*pages,q,result,partial,stream);
        case 16: return prefix::run<16>(*pages,q,result,partial,stream);
        default: return cudaErrorInvalidValue;
    }
}

extern "C" cudaError_t hbm5_dsa_attend_selected(const Hbm5DsaPages* pages,
        const void* query,const int* ids,void* output,void* workspace,size_t bytes,cudaStream_t stream) {
    if(!pages || !valid(*pages) || pages->draft || pages->max_context<=topk || !aligned(ids,4) ||
       !aligned(pages->kv) || !aligned(query) || !aligned(output,2) || !aligned(workspace) ||
       bytes<hbm5_dsa_selected_workspace_bytes(pages->tokens,pages->max_context))
        return cudaErrorInvalidValue;
    const auto* q=static_cast<const bf*>(query);
    auto* result=static_cast<bf*>(output);
    auto* partial=static_cast<float*>(workspace);
    switch(pages->tokens) {
        case 4: return prefix::sparse<4>(*pages,q,ids,result,partial,stream);
        case 8: return prefix::sparse<8>(*pages,q,ids,result,partial,stream);
        case 16: return prefix::sparse<16>(*pages,q,ids,result,partial,stream);
        default: return cudaErrorInvalidValue;
    }
}
