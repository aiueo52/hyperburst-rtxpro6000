#pragma once
#include "dsa.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace hbm5::dsa {
using bf = __nv_bfloat16;
using Pages = Hbm5DsaPages;
using Input = Hbm5DsaInput;
constexpr int topk = HBM5_DSA_K;
constexpr int tile = 64;
constexpr int block = 256;
constexpr int max_queries = 65535;
constexpr int max_context = 1 << 20;
constexpr int keys_per_chunk = 4096;
constexpr int split_width = 16 * 258;
constexpr unsigned mask = 0xffffffffu;

__host__ __device__ constexpr size_t ceil_div(size_t n, size_t d) { return (n + d - 1) / d; }
__host__ __device__ constexpr size_t align16(size_t n) { return (n + 15) & ~size_t{15}; }
inline bool valid(int tokens, int context) {
    return tokens > 0 && tokens <= max_queries && context > 0 && context <= max_context;
}
inline bool aligned(const void* ptr, uintptr_t alignment = 16) {
    return ptr && !(reinterpret_cast<uintptr_t>(ptr) & (alignment - 1));
}
inline bool valid(const Pages& p) {
    return valid(p.tokens, p.max_context) && p.sequences > 0 && p.sequences <= 64 &&
           p.pages_per_sequence >= int(ceil_div(p.max_context, tile)) &&
           p.pages_per_sequence <= max_context / tile &&
           p.physical_pages > 0 && p.physical_pages <= 64 * max_context / tile &&
           (p.sequence ? aligned(p.sequence,4) : p.sequences == 1) &&
           aligned(p.position,4) && aligned(p.table,4) && aligned(p.errors,4) &&
           (p.draft == 0 || p.draft == 1) &&
           (!p.tree_ancestors || (p.tree_stride ?
              (p.tree_stride>0 && p.tree_stride<=16 && (p.draft || p.tree_stride==16) &&
               p.tokens%p.tree_stride==0 && p.tree_page_base>0 &&
               p.tree_page_base<=p.physical_pages-p.tokens/p.tree_stride) : p.draft
              ? p.tokens%2 == 0 && p.tokens<=128 && p.tree_page_base>0 &&
                p.tree_page_base <= p.physical_pages - p.tokens/2
              : p.tokens%8 == 0 && p.tree_page_base>=0 &&
                p.tree_page_base <= p.physical_pages - p.tokens/8));
}
__host__ __device__ constexpr size_t index_offset(int slot) {
    return size_t(slot / tile)*tile*HBM5_DSA_INDEX_BYTES + (slot % tile)*128;
}
__host__ __device__ constexpr size_t scale_offset(int slot) {
    return size_t(slot / tile)*tile*HBM5_DSA_INDEX_BYTES + tile*128 + (slot % tile)*4;
}
__host__ __device__ constexpr unsigned scale_bits(unsigned nonnegative_bits) {
    return (nonnegative_bits + 0x7fffffu) & 0x7f800000u;
}
__host__ __device__ constexpr unsigned score_code(unsigned bits) {
    if ((bits << 1) == 0) bits = 0; // The two signed zero scores are one tie.
    return (bits >> 31) ? ~bits : bits ^ 0x80000000u;
}

// A tree stores KV in breadth- or depth-first *physical* order. Consumers
// still see a compact chronological range, with no gaps for sibling nodes.
// The mask is inclusive. Its kth set bit is the ancestor at depth k.
__host__ __device__ inline int ancestor_at(unsigned path, int depth) {
    if (unsigned(depth) >= 16u) return -1;
#ifdef __CUDA_ARCH__
    return int(__fns(unsigned(path),0,depth+1));
#else
    for (int i=0;i<16;++i)
        if ((path&(1u<<i)) && !depth--) return i;
    return -1;
#endif
}

__host__ __device__ inline unsigned tree_path(const Pages& p,int row) {
    return p.tree_ancestors[row] | (p.tree_stride ? unsigned(p.tree_ancestors[p.tokens+row])<<8:0u);
}
__host__ __device__ inline bool valid_path(const Pages& p, int row) {
    const int root=p.tree_stride ? (row&~15):(row&~7), pos=p.position[row], begin=p.position[root];
    if (pos==-1) return true;
    if (begin<0 || pos<begin || pos>=p.max_context) return false;
    unsigned path=tree_path(p,row);
    const int self=row-root;
    if (!(path&1) || (path>>self)!=1) return false;
    int depth=0;
    for (int j=0;j<=self;++j) {
        if (!(path&(1u<<j))) continue;
        const int node=root+j;
        if (p.position[node]!=begin+depth ||
            (p.sequence && p.sequence[node]!=p.sequence[row]) ||
            tree_path(p,node)!=(path & ((2u<<j)-1))) return false;
        ++depth;
    }
    return pos==begin+depth-1;
}

// One shifted MTP call per sibling depth. Each branch owns its parity
// within a private draft page. The target tree uses separate layer storage.
// Only the d=0 refresh can append to shared history after verification.
__host__ __device__ inline int shifted_depth(const Pages& p,int row) {
    if (p.tree_stride) {
#ifdef __CUDA_ARCH__
        return __popc(tree_path(p,row));
#else
        return __builtin_popcount(tree_path(p,row));
#endif
    }
    const unsigned path=p.tree_ancestors[row],bit=1u<<(row&1);
    return path==bit ? 1 : path==5u*bit ? 2 : 0;
}
__host__ __device__ inline bool valid_shifted_path(const Pages& p,int row) {
    const int pos=p.position[row];
    if (pos==-1) return true;
    const int d=shifted_depth(p,row),other=row^1;
    if (!d || pos<d || pos>=p.max_context ||
        (p.sequence && unsigned(p.sequence[row])>=unsigned(p.sequences))) return false;
    if (p.tree_stride) return d<=7 && (tree_path(p,row)&1u)==0;
    return p.position[other]==-1 || (p.position[other]==pos &&
           (!p.sequence || p.sequence[other]==p.sequence[row]) && shifted_depth(p,other)==d);
}
// A malformed depth or ordinal never redirects a write to the committed
// prefix or a sibling. Both attention and sparse index scoring use this
// translation. -1 denotes invalid selection, -2 an unmapped/reserved page.
__host__ __device__ inline int shifted_slot(const Pages& p,int row,int position) {
    const int pos=p.position[row];
    if (pos<0 || unsigned(position)>unsigned(pos) || !valid_shifted_path(p,row)) return -1;
    const int start=pos+1-shifted_depth(p,row);
    if (position>=start && p.tree_stride) {
        const int index=ancestor_at(tree_path(p,row),position-start);
        return index>0 && index<16 ? (p.tree_page_base+row/p.tree_stride)*tile+index:-1;
    }
    if (position>=start)
        return (p.tree_page_base+row/2)*tile+2*(position-start)+(row&1);
    const int seq=p.sequence ? p.sequence[row] : 0;
    if (unsigned(seq)>=unsigned(p.sequences)) return -1;
    const int page=p.table[seq*p.pages_per_sequence+position/tile];
    if (unsigned(page)>=unsigned(p.tree_page_base)) return -2;
    return page*tile+(position%tile);
}

#ifdef __CUDACC__
__device__ inline int length(const Pages& p, int row) {
    int pos = p.position[row];
    int seq = p.sequence ? p.sequence[row] : 0;
    if (pos == -1) return 0;
    if (pos < 0 || pos >= p.max_context || unsigned(seq) >= unsigned(p.sequences)) {
        atomicOr(p.errors, HBM5_DSA_BAD_ROW);
        return 0;
    }
    return pos + 1;
}
__device__ __forceinline__ int prefix_depth(const Pages& p, int row, int base) {
    const int n = length(p, row);
    if (n && (base < 0 || n <= base || n - base > p.tokens ||
         (p.sequence && p.sequence[row] != p.sequence[0]))) {
        atomicOr(p.errors, HBM5_DSA_BAD_ROW);
        return 0;
    }
    return n;
}
template<bool Draft>
__device__ inline int slot(const Pages& p, int row, int position) {
    if constexpr (Draft) {
        if (p.tree_ancestors) {
            int s=shifted_slot(p,row,position);
            if (s<0) atomicOr(p.errors,s==-2?HBM5_DSA_BAD_PAGE:HBM5_DSA_BAD_SELECTION);
            return s<0?-1:s;
        }
    }
    int seq = p.sequence ? p.sequence[row] : 0;
    if (p.tree_ancestors) {
        const int stride=p.tree_stride?16:8;
        const int base=p.position[row&-stride];
        if (position>=base) {
            int node=base<0 ? -1 : ancestor_at(tree_path(p,row),position-base);
            if (unsigned(node)>unsigned(row&(stride-1))) {
                atomicOr(p.errors, HBM5_DSA_BAD_SELECTION);
                return -1;
            }
            return (p.tree_page_base+row/stride)*tile+node;
        }
    }
    int page = p.table[seq * p.pages_per_sequence + position / tile];
    if (unsigned(page) >= unsigned(p.physical_pages) ||
        (p.tree_ancestors && page>=p.tree_page_base && page<p.tree_page_base+p.tokens/(p.tree_stride?16:8))) {
        atomicOr(p.errors, HBM5_DSA_BAD_PAGE);
        return -1;
    }
    return page * tile + (position % tile);
}
__device__ inline uint8_t* key_bytes(uint8_t* cache, int s) {
    return cache + index_offset(s);
}
__device__ inline float* key_scale(uint8_t* cache, int s) {
    return reinterpret_cast<float*>(cache + scale_offset(s));
}
__device__ inline float warp_sum(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(mask, v, i);
    return v;
}
#endif

struct Selector {
    unsigned* codes;
    unsigned* bins;
    uint2* threshold;
    uint2* offsets;
    int chunks;
    int stride;
    size_t bytes;
    Selector(void* mem, int rows, int context) {
        stride = context;
        chunks = int(ceil_div(context, keys_per_chunk));
        size_t groups = size_t(chunks) * rows;
        size_t b = align16(size_t(rows) * stride * sizeof(unsigned));
        size_t t = b + groups * block * sizeof(unsigned);
        size_t o = t + align16(rows * sizeof(uint2));
        bytes = context <= topk ? 0 : o + align16(groups * sizeof(uint2));
        auto ptr = reinterpret_cast<uintptr_t>(mem);
        codes = reinterpret_cast<unsigned*>(ptr);
        bins = reinterpret_cast<unsigned*>(ptr + b);
        threshold = reinterpret_cast<uint2*>(ptr + t);
        offsets = reinterpret_cast<uint2*>(ptr + o);
    }
};
inline int splits(int context) { return int(ceil_div(context < topk ? context : topk, tile)); }
inline size_t partial_bytes(int rows, int context) {
    return size_t(rows) * splits(context) * split_width * sizeof(float);
}

} // namespace hbm5::dsa
