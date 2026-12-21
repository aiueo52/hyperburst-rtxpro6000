#include "impl.cuh"

namespace hbm5::dsa {
namespace {
// K is the 16-row operand. Columns 0..3 are the actual query heads. Padding
// columns are zero. FP8 products accumulate in F32 before the weighted ReLU.
__device__ __forceinline__ void score_mma(float (&d)[4], unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ unsigned word(const uint8_t* p, int off) {
    return p ? *reinterpret_cast<const unsigned*>(p + off) : 0u;
}
__device__ inline unsigned order(float x) {
    return score_code(__float_as_uint(x));
}

template<bool Shifted>
__device__ __forceinline__ void score_rows(Pages p, const uint8_t* q, const float* weights, Selector s) {
    int row = blockIdx.y, lane = threadIdx.x % 32, quad = lane % 4, g = lane / 4;
    int n = length(p, row);
    int begin = (blockIdx.x * 8 + threadIdx.x / 32) * 16;
    if (n <= topk || begin >= n) return;
    int i0 = begin + g;
    int i1 = i0 + 8;
    int a = i0 < n ? slot<Shifted>(p, row, i0) : -1;
    int b = i1 < n ? slot<Shifted>(p, row, i1) : -1;
    auto p0 = a < 0 ? nullptr : key_bytes(p.index,a);
    auto p1 = b < 0 ? nullptr : key_bytes(p.index,b);
    auto pq = g < 4 ? q + row * 512 + g * 128 : nullptr;
    float acc[4] = {};
    #pragma unroll
    for (int j=0; j<128; j+=32) {
        int off = j + quad*4;
        score_mma(acc,word(p0,off),word(p1,off),word(p0,off+16),word(p1,off+16),
                  word(pq,off),word(pq,off+16));
    }
    const auto w = weights + row*4;
    float wa = quad < 2 ? w[quad*2] : 0.f, wb = quad < 2 ? w[quad*2+1] : 0.f;
    // Round each weighted head separately, then add in logical order
    // 0,1,2,3. Adjacent lanes own head pairs 0/1 and 2/3 for each key.
    float x0=__fmul_rn(wa,fmaxf(acc[0],0.f)), y0=__fmul_rn(wb,fmaxf(acc[1],0.f));
    float x1=__fmul_rn(wa,fmaxf(acc[2],0.f)), y1=__fmul_rn(wb,fmaxf(acc[3],0.f));
    float z0=__shfl_xor_sync(mask,x0,1), w0=__shfl_xor_sync(mask,y0,1);
    float z1=__shfl_xor_sync(mask,x1,1), w1=__shfl_xor_sync(mask,y1,1);
    float r0=__fadd_rn(__fadd_rn(__fadd_rn(x0,y0),z0),w0);
    float r1=__fadd_rn(__fadd_rn(__fadd_rn(x1,y1),z1),w1);
    if (quad == 0) {
        auto y = s.codes + size_t(row) * s.stride;
        if (i0 < n) {
            float v = a >= 0 ? r0 * *key_scale(p.index,a) : 0.f;
            if (!isfinite(v)) atomicOr(p.errors, HBM5_DSA_NONFINITE);
            y[i0] = order(v);
        }
        if (i1 < n) {
            float v = b >= 0 ? r1 * *key_scale(p.index,b) : 0.f;
            if (!isfinite(v)) atomicOr(p.errors, HBM5_DSA_NONFINITE);
            y[i1] = order(v);
        }
    }
}

// The ordinary target and draft indexers keep the same kernel and
// address arithmetic. Only the two-lane D6 tree needs the shifted map.
__global__ void score(Pages p, const uint8_t* q, const float* weights, Selector s) {
    score_rows<false>(p,q,weights,s);
}
__global__ void shifted_score(Pages p, const uint8_t* q, const float* weights, Selector s) {
    score_rows<true>(p,q,weights,s);
}

// Include in select.cu next to score(). This path has one logical sequence,
// at least one full group of queries and no provisional tree pages.
// K is common across every pair. Both halves of the N=8 tile are now live.
// Causal visibility, F32 head order, key scale, error bits and tie rules stay
// per query. Empty or short rows do not read their query or emit a score.
template<int Pairs>
__global__ void score_multi(Pages p,const uint8_t* q,const float* weights,Selector s) {
    constexpr int rows=2*Pairs;
    const int first=blockIdx.y*rows, lane=threadIdx.x&31, g=lane/4, quad=lane&3;
    const int begin=(blockIdx.x*8+threadIdx.x/32)*16;
    int last=0, n[rows];
    #pragma unroll
    for (int i=0;i<rows;++i) {
        int end=length(p,first+i);
        n[i]=end>topk?end:0;
        last=max(last,n[i]);
    }
    if (begin>=last) return;
    // 16 divides 64, hence both halves always share a physical page.
    // The only valid sequence is zero. A malformed or padded first
    // row cannot redirect valid siblings by changing its sequence.
    const int page=p.table[begin/tile];
    int base=-1;
    if (unsigned(page)>=unsigned(p.physical_pages)) {
        atomicOr(p.errors,HBM5_DSA_BAD_PAGE);
    } else {
        base=page*tile+begin%tile;
    }
    const int i0=begin+g,i1=i0+8;
    const int a=i0<last && base>=0?base+g:-1;
    const int b=i1<last && base>=0?base+g+8:-1;
    const auto* p0=a>=0?key_bytes(p.index,a):nullptr;
    const auto* p1=b>=0?key_bytes(p.index,b):nullptr;
    float acc[Pairs][4]={};
    #pragma unroll
    for (int k=0;k<128;k+=32) {
        int off=k+quad*4;
        unsigned x=word(p0,off),y=word(p1,off),z=word(p0,off+16),w=word(p1,off+16);
        #pragma unroll
        for (int j=0;j<Pairs;++j) {
            auto pq=n[2*j+g/4]>begin?q+(first+2*j)*512+g*128:nullptr;
            score_mma(acc[j],x,y,z,w,word(pq,off),word(pq,off+16));
        }
    }
    float sa=a>=0?*key_scale(p.index,a):0.f;
    float sb=b>=0?*key_scale(p.index,b):0.f;
    #pragma unroll
    for (int j=0;j<Pairs;++j) {
        int r=2*j+(quad>>1),row=first+r;
        auto w=weights+row*4+(quad&1)*2;
        float wa=n[r]>begin?w[0]:0.f,wb=n[r]>begin?w[1]:0.f;
        float x0=__fmul_rn(wa,fmaxf(acc[j][0],0.f)), y0=__fmul_rn(wb,fmaxf(acc[j][1],0.f));
        float x1=__fmul_rn(wa,fmaxf(acc[j][2],0.f)), y1=__fmul_rn(wb,fmaxf(acc[j][3],0.f));
        float z0=__shfl_xor_sync(mask,x0,1), w0=__shfl_xor_sync(mask,y0,1);
        float z1=__shfl_xor_sync(mask,x1,1), w1=__shfl_xor_sync(mask,y1,1);
        float r0=__fadd_rn(__fadd_rn(__fadd_rn(x0,y0),z0),w0);
        float r1=__fadd_rn(__fadd_rn(__fadd_rn(x1,y1),z1),w1);
        if (!(quad&1)) {
            auto y=s.codes+size_t(row)*s.stride;
            if (i0<n[r]) {
                float v=a>=0?r0*sa:0.f;
                if (!isfinite(v)) atomicOr(p.errors,HBM5_DSA_NONFINITE);
                y[i0]=order(v);
            }
            if (i1<n[r]) {
                float v=b>=0?r1*sb:0.f;
                if (!isfinite(v)) atomicOr(p.errors,HBM5_DSA_NONFINITE);
                y[i1]=order(v);
            }
        }
    }
}

// Sum every disjoint chunk and find the unique interval containing the
// remaining quota in descending radix order. Disjoint integer counts
// permit an inclusive scan using eight warp totals.
__global__ void choose_scan(Pages p,Selector s,int shift) {
    __shared__ unsigned subtotal[8];
    __shared__ uint2 prior;
    int row=blockIdx.x, t=threadIdx.x,l=t&31,w=t>>5;
    int n=length(p,row);
    if (n<=topk) return;
    if (!t) prior=shift==24?make_uint2(0,topk):s.threshold[row];
    unsigned c=0;
    const int digit=255-t;
    for (int i=0;i<int(ceil_div(n,keys_per_chunk));++i)
        c+=s.bins[(size_t(row)*s.chunks+i)*256+digit];
    unsigned upto=c;
    #pragma unroll
    for(int delta=1;delta<32;delta+=delta) {
        unsigned a=__shfl_up_sync(mask,upto,delta);
        if (l>=delta) upto+=a;
    }
    if(l==31) subtotal[w]=upto;
    __syncthreads();
    unsigned end=upto;
    #pragma unroll
    for(int k=0;k<7;++k) if(w>k) end+=subtotal[k];
    if(end-c<prior.y && prior.y<=end)
        s.threshold[row]=make_uint2(prior.x|(unsigned(digit)<<shift),prior.y-(end-c));
    if(t==255 && (!prior.y || end<prior.y)) atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
}

// Four 8-bit passes over monotone IEEE keys. No candidate cap. Each row's
// Kth threshold and tie quota stay on device. All chunks are independent.
__global__ void histogram(Pages p, Selector s, int shift) {
    __shared__ unsigned bins[256];
    int row = blockIdx.y, chunk = blockIdx.x, tid = threadIdx.x;
    int n = length(p,row);
    if (n <= topk) return;
    bins[tid] = 0;
    unsigned high = shift == 24 ? 0u : ~0u << (shift + 8);
    unsigned prefix = shift == 24 ? 0u : s.threshold[row].x;
    auto x = s.codes + size_t(row)*s.stride;
    int start = chunk*keys_per_chunk;
    __syncthreads();
    for (int i=start+tid; i<min(n,start+keys_per_chunk); i+=block) {
        unsigned c = x[i];
        if ((c & high) == prefix) atomicAdd(&bins[(c >> shift) & 255u], 1u);
    }
    __syncthreads();
    s.bins[(size_t(row)*s.chunks + chunk)*256 + tid] = bins[tid];
}

__global__ void choose(Pages p, Selector s, int shift) {
    __shared__ unsigned total[256];
    int row = blockIdx.x, tid = threadIdx.x;
    int n = length(p,row);
    if (n <= topk) return;
    unsigned count = 0;
    for (int chunk=0; chunk<int(ceil_div(n,keys_per_chunk)); ++chunk)
        count += s.bins[(size_t(row)*s.chunks+chunk)*256 + tid];
    total[tid] = count;
    __syncthreads();
    if (tid == 0) {
        uint2 state = shift == 24 ? make_uint2(0,topk) : s.threshold[row];
        for (int digit=255; digit>=0; --digit) {
            unsigned v = total[digit];
            if (state.y > v) { state.y -= v; continue; }
            state.x |= unsigned(digit) << shift;
            s.threshold[row] = state;
            return;
        }
        atomicOr(p.errors, HBM5_DSA_BAD_SELECTION);
    }
}

// Return exclusive ordinal and total count within this thread block.
__device__ __forceinline__ uint2 rank_if(bool selected, unsigned* warps) {
    int tid = threadIdx.x, lane = tid % 32, warp = tid >> 5;
    unsigned votes = __ballot_sync(mask, selected);
    unsigned before = __popc(votes & ((1u << lane)-1));
    if (!lane) warps[warp] = __popc(votes);
    __syncthreads();
    unsigned prefix = 0, total = 0;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        unsigned w = warps[i];
        total += w;
        if (i < warp) prefix += w;
    }
    __syncthreads();
    return make_uint2(prefix + before, total);
}

__global__ void count_chunk(Pages p, Selector s) {
    __shared__ unsigned warps[8];
    int row = blockIdx.y, chunk = blockIdx.x, tid = threadIdx.x;
    int n = length(p,row);
    if (n <= topk || chunk * keys_per_chunk >= n) return;
    auto x = s.codes + size_t(row)*s.stride;
    unsigned cut = s.threshold[row].x;
    unsigned greater = 0, equal = 0;
    for (int j=0; j<keys_per_chunk; j+=block) {
        int i = chunk * keys_per_chunk + j + tid;
        if (i < n) { unsigned c = x[i]; greater += c > cut; equal += c == cut; }
    }
    unsigned value = greater + (equal << 16);
    for (int d=16; d; d>>=1) value += __shfl_xor_sync(mask,value,d);
    if (!(tid & 31)) warps[tid/32] = value;
    __syncthreads();
    if (!tid) {
        unsigned count = 0;
        #pragma unroll
        for (int j=0; j<8; ++j) count += warps[j];
        s.offsets[size_t(row)*s.chunks+chunk] = make_uint2(count & 65535u,count>>16);
    }
}

__global__ void prefix_chunks(Pages p, Selector s) {
    int row = blockIdx.x;
    int n = length(p,row);
    if (n <= topk || threadIdx.x != 0) return;
    auto off = s.offsets + size_t(row)*s.chunks;
    unsigned greater = 0, equal = 0, quota = s.threshold[row].y;
    for (int i=0; i<int(ceil_div(n,keys_per_chunk)); ++i) {
        uint2 counts = off[i];
        off[i] = make_uint2(greater + min(equal,quota), equal);
        greater += counts.x;
        equal += counts.y;
    }
    if (greater + quota != topk || quota > equal) atomicOr(p.errors, HBM5_DSA_BAD_SELECTION);
}

__global__ void compact(Pages p, Selector s, int* indices) {
    __shared__ unsigned warps[8];
    int row = blockIdx.y, chunk = blockIdx.x, tid = threadIdx.x;
    int n = length(p,row);
    auto y = indices + size_t(row)*topk;
    if (n <= topk) {
        if (chunk == 0)
            for (int i=tid; i<topk; i+=block) y[i] = i < n ? i : -1;
        return;
    }
    int start = chunk * keys_per_chunk;
    if (start >= n) return;
    auto x = s.codes + size_t(row)*s.stride;
    uint2 state = s.threshold[row], prefix = s.offsets[size_t(row)*s.chunks + chunk];
    for (int j=0; j<keys_per_chunk && start+j<n; j+=block) {
        int i = start+j+tid;
        unsigned c = i < n ? x[i] : 0;
        bool tie = i < n && c == state.x;
        uint2 eq = rank_if(tie, warps);
        bool kept = i < n && (c > state.x || (tie && prefix.y + eq.x < state.y));
        uint2 rank = rank_if(kept, warps);
        if (kept) {
            unsigned at = prefix.x + rank.x;
            if (at < topk) y[at] = i;
            else atomicOr(p.errors, HBM5_DSA_BAD_SELECTION);
        }
        prefix.x += rank.y;
        prefix.y += eq.y;
    }
}
} // namespace
} // namespace hbm5::dsa

using namespace hbm5::dsa;
extern "C" cudaError_t hbm5_dsa_select(const Pages* pages, const uint8_t* q,
                                        const float* w, int32_t* indices,
                                        void* workspace, size_t bytes, cudaStream_t stream) {
    if (!pages || !valid(*pages) || !aligned(indices,4) || !aligned(pages->index) ||
        !aligned(q) || !aligned(w,4))
        return cudaErrorInvalidValue;
    Pages p = *pages;
    Selector s(workspace,p.tokens,p.max_context);
    dim3 chunks(s.chunks,p.tokens);
    if (p.max_context > topk) {
        if (!aligned(workspace) || bytes < s.bytes) return cudaErrorInvalidValue;
        // Only the profiled full target panel shares a physical key page.
        // All other layouts retain the row-specific slot and tree lookup.
        const bool shared=p.tokens==128 && !p.draft && p.sequences==1 && !p.tree_ancestors;
        if (shared)
            score_multi<4><<<dim3(ceil_div(p.max_context,128),p.tokens/8),256,0,stream>>>(p,q,w,s);
        else if (p.draft && p.tree_ancestors)
            shifted_score<<<dim3(ceil_div(p.max_context,128),p.tokens),256,0,stream>>>(p,q,w,s);
        else score<<<dim3(ceil_div(p.max_context,128),p.tokens),256,0,stream>>>(p,q,w,s);
        for (int shift=24; shift>=0; shift-=8) {
            histogram<<<chunks,256,0,stream>>>(p,s,shift);
            if (shared) choose_scan<<<p.tokens,256,0,stream>>>(p,s,shift);
            else choose<<<p.tokens,256,0,stream>>>(p,s,shift);
        }
        count_chunk<<<chunks,256,0,stream>>>(p,s);
        prefix_chunks<<<p.tokens,32,0,stream>>>(p,s);
    }
    compact<<<chunks,256,0,stream>>>(p,s,indices);
    return cudaPeekAtLastError();
}
