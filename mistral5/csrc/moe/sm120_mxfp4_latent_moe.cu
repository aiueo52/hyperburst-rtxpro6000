#include <cooperative_groups.h>
#include "../quant_gemm/compact4.cuh"
#include "../quant_gemm/sm120_prefill.cuh"
#include "m5_moe.h"
#include "../quant_gemm/m5_tiles.h"
#include "../quant_gemm/sm120_tiles.cuh"
#include "sm120_moe_l4.cuh"
#include "../quant_gemm/m5_projection.h"
#include "../quant_gemm/sm120_fp8.cuh"
#include "../quant_gemm/sm120_stripes.cuh"
#include "../quant_gemm/sm120_mx_pairs.cuh"
#include "../quant_gemm/sm120_mx_bounds.cuh"
#include "../quant_gemm/sm120_guard8.cuh"



namespace hbm5 {
namespace {

constexpr int experts = 512;
constexpr int top = 10;
constexpr int latent_dim = 768;
constexpr int hidden_dim = 4096;
constexpr int group_width = 16;

struct Groups {
    int* counts;  // [512] expert lengths, followed by device tile count
    int* slots;   // [512,T] route indices into top-k (unique expert per token)
    int2* tiles;  // (expert, offset into slots[expert])
    uint32_t* prefix = nullptr;
};

inline int group_bound(int rows) {
    // Each tile covers one or two N=8 fragments of the same expert.
    // Each active expert costs one route to start its first tile.
    // Every additional tile requires another sixteen routes.
    const int routes = rows * top;
    return routes<=experts ? routes : experts+(routes-experts)/group_width;
}

struct Scratch {
    uint8_t* base;
    size_t size = 0;

    template<typename T>
    T* take(size_t count) {
        auto* ptr = base ? reinterpret_cast<T*>(base + size) : nullptr;
        size += align16(count * sizeof(T));
        return ptr;
    }
};

struct Layout {
    float* logits;
    int32_t* ids;
    float* weights;
    bf* latent;
    uint8_t* x;
    uint8_t* sx;
    uint8_t* hidden;
    uint8_t* sh;
    bf* projected;
    bf* normalized;
    Groups groups{};
    uint8_t* shared_hidden;
    uint8_t* shared_scales;
    bf* shared_early;
    size_t bytes;

    Layout(void* workspace, int rows, Hbm5MoeDiagnostics diag) {
        Scratch a{static_cast<uint8_t*>(workspace)};
        const size_t routes = size_t(rows) * top;
        logits = a.take<float>(size_t(rows)*experts);
        ids = a.take<int32_t>(routes);
        weights = a.take<float>(routes);
        latent = a.take<bf>(size_t(rows)*latent_dim);
        x = a.take<uint8_t>(size_t(rows)*latent_dim);
        sx = a.take<uint8_t>(size_t(rows)*(latent_dim/32));
        hidden = a.take<uint8_t>(routes*hidden_dim);
        sh = a.take<uint8_t>(routes*(hidden_dim/32));
        projected = a.take<bf>(routes*latent_dim);
        normalized = a.take<bf>(size_t(rows)*latent_dim);
        if (rows >= 2) {
            groups.counts = a.take<int>(experts + 3);
            groups.slots = a.take<int>(size_t(experts) * rows);
            groups.tiles = a.take<int2>(group_bound(rows));
            groups.prefix = a.take<uint32_t>(experts);
        }
        shared_hidden = a.take<uint8_t>(size_t(rows)*hidden_dim);
        shared_scales = a.take<uint8_t>(size_t(rows)*(hidden_dim/32));
        shared_early = a.take<bf>(size_t(std::min(rows,256))*width);
        bytes = a.size;
        if (diag.router_logits) logits = diag.router_logits;
        if (diag.expert_ids) ids = diag.expert_ids;
        if (diag.expert_weights) weights = diag.expert_weights;
        if (diag.latent) latent = static_cast<bf*>(diag.latent);
    }
};

// Rank biased keys by their ordered IEEE bit strings. NaN ranks as +infinity
// and lower expert ids win ties. The final weights use the unbiased scores.
__device__ __forceinline__ unsigned rank_key(float value) {
    const unsigned u = isnan(value) ? 0x7f800000u : __float_as_uint(value);
    return u & 0x80000000u ? ~u : (u ^ 0x80000000u);
}

// Each partition contributes its exact top 10, so an omitted expert
// cannot occur in the global top 10. The second warp selection preserves
// the lower expert index on ties. Carry the unbiased scores through shared
// memory to keep one sigmoid evaluation per logit.
template<int Slots>
__device__ __forceinline__ int2 partition_winner(unsigned (&keys)[Slots],const int (&ids)[Slots]) {
    unsigned local=keys[0];
    #pragma unroll
    for (int j=1;j<Slots;++j) local=max(local,keys[j]);
    const unsigned peak=__reduce_max_sync(full,local);
    int index=experts;
    #pragma unroll
    for (int j=0;j<Slots;++j) index=min(index,keys[j]==peak ? ids[j]:experts);
    const int id=__reduce_min_sync(full,index);
    #pragma unroll
    for (int j=0;j<Slots;++j) if (ids[j]==id) keys[j]=0;
    return make_int2(int(peak),id);
}

#include "sm120_tree_routes.cuh"
template<int Parts,int Rows,bool Planned=false>
__device__ __forceinline__ void route_parallel(const float* logits,const float* bias,
                                               int32_t* ids,float* weights,int first,int rows,
                                               Hbm5RoutePlan plan={}) {
    constexpr int local=experts/(Parts*32),candidate_count=Parts*top;
    constexpr int final_size=(candidate_count+31)/32;
    static_assert(Parts*Rows<=32 && local*Parts*32==experts);
    __shared__ int2 winners[Rows*candidate_count];
    __shared__ float score[Rows*experts];
    const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int slot=warp/Parts,part=warp%Parts;
    if (slot<rows) {
        unsigned key[local];
        int idx[local];
        #pragma unroll
        for (int i=0;i<local;++i) {
            const int id=part*local*32+i*32+lane;
            const float q=sigmoid(logits[size_t(first+slot)*experts+id]);
            score[slot*experts+id]=q;
            float b=bias[id];
            if constexpr(Planned)if(plan.bias_delta)b+=plan.bias_delta[id];
            key[i]=rank_key(q+b);
            idx[i]=id;
        }
        int2 pick{};
        #pragma unroll 1
        for (int i=0;i<top;++i) {
            const auto best=partition_winner(key,idx);
            if (i==lane) pick=best;
        }
        if (lane<top) winners[warp*top+lane]=pick;
    }
    __syncthreads();
    int chosen=0;
    if (warp<rows) {
        unsigned key[final_size];int idx[final_size];
        #pragma unroll
        for (int i=0;i<final_size;++i) {
            const int j=i*32+lane;
            const int2 pair=j<candidate_count ? winners[warp*candidate_count+j]:make_int2(0,experts);
            key[i]=unsigned(pair.x);idx[i]=pair.y;
        }
        #pragma unroll 1
        for (int i=0;i<top;++i) {
            const int id=partition_winner(key,idx).y;
            if (i==lane) chosen=id;
        }
    }
    if constexpr(Planned) {
        tree_routes::select(score,chosen,ids,weights,first,rows,plan);
    } else if(warp<rows) {
        const float y=lane<top ? score[warp*experts+chosen]:0.f;
        const float sum=warp_sum(y);
        if (lane<top) {
            const int i=(first+warp)*top+lane;
            ids[i]=chosen;
            weights[i]=__fdiv_rn(y,sum)*3.16f;
        }
    }
}

// A CTA always spans whole requests on the 4/8/16-row decode paths.
// On prefill there is no pruning, including the partial final CTA.
__global__ void planned_rows(const float* logits,const float* bias,int* ids,float* weights,
                             int rows,Hbm5RoutePlan plan) {
    const int start=blockIdx.x*16;
    route_parallel<2,16,true>(logits,bias,ids,weights,start,min(rows-start,16),plan);
}
cudaError_t target_routes(const Layout& a,const float* bias,int rows,cudaStream_t s) {
    if(!tree_routes::active(hbm5_route_plan))
        return hbm5_route_top10(a.logits,bias,a.ids,a.weights,rows,s);
    planned_rows<<<(rows+15)/16,1024,0,s>>>(a.logits,bias,a.ids,a.weights,rows,hbm5_route_plan);
    return cudaGetLastError();
}

__global__ void route_kernel(const float* logits,const float* bias,
                             int32_t* ids,float* weights,int rows) {
    route_parallel<8,1>(logits,bias,ids,weights,blockIdx.x,1);
}

// The last one or two slots of a partially filled W2 tile receive the
// 16-stripe association. Atomic insertion order must never determine which
// tokens receive it. Place the largest route indices in the final slots.
// Within all full/dense tiles every token has identical arithmetic, so
// no sort is needed there. The original rank-major weighted sum is intact.
__device__ __forceinline__ void stabilize_w2_tail(int* slots,int count) {
    const int lane=threadIdx.x&31;
    const int last=count-(count&(group_width-1));
    for (int end=count;end>last;--end) {
        int largest=-1, index=-1;
        for (int j=lane;j<end;j+=32) {
            const int route=slots[j];
            if (route>largest) { largest=route; index=j; }
        }
        const int selected=__reduce_max_sync(full,largest);
        if (largest==selected && index!=end-1) {
            slots[index]=slots[end-1];
            slots[end-1]=selected;
        }
        __syncwarp();
    }
}

// Build the eight-expert batch geometry once per layer. Each active
// expert contributes one bit at its first route index. The population
// count of preceding bits resolves equal-length ties without a scan of
// all experts in any projection warp. This path is bounded to T<=64.
__device__ __forceinline__ void physical_groups(Groups groups,const int* counts,
                                                const int* first,int* total,int rows) {
    constexpr int max_length=64, words=(max_length*top+31)/32;
    __shared__ unsigned marks[(max_length+1)*words];
    __shared__ int hist[max_length+1],sorted[experts];
    const int tid=threadIdx.x;
    for (int j=tid;j<(rows+1)*words;j+=blockDim.x) marks[j]=0;
    if (tid<=rows) hist[tid]=0;
    __syncthreads();
    for (int e=tid;e<experts;e+=blockDim.x) {
        const int n=counts[e];
        groups.counts[e]=n;
        if (n) {
            const int f=first[e];
            atomicOr(marks+n*words+f/32,1u<<(f&31));
            atomicAdd(hist+n,1);
            atomicAdd(total,1);
        }
    }
    __syncthreads();
    for (int e=tid;e<experts;e+=blockDim.x) if (counts[e]) {
        const int n=counts[e],f=first[e];
        int offset=0;
        for (int j=1;j<n;++j) offset+=hist[j];
        for (int j=0;j<f/32;++j) offset+=__popc(marks[n*words+j]);
        offset+=__popc(marks[n*words+f/32]&((1u<<(f&31))-1u));
        sorted[offset]=e;
    }
    __syncthreads();
    for (int i=tid;i<*total;i+=blockDim.x) {
        const int last=min((i|7),*total-1);
        groups.tiles[i]=make_int2(sorted[i],counts[sorted[last]]);
    }
    if (!tid) groups.counts[experts]=*total;
}

// One CTA computes all top-10 routes for T<=16. Each distinct expert ID
// produces exactly one tile. Atomics only fill positions in shared memory.
// Both expert projections consume the same token/rank addresses. T>16 uses
// the same compact grouper after the parallel top-10 kernel.
template<bool WithRoute,bool Ordered=false,int Parts=0,bool Unique=false,bool Binned=false,int Cut=2>
__global__ void group_kernel(const float* logits,const float* bias,
                             int32_t* ids,float* weights,Groups groups,int rows) {
    __shared__ int counts[experts],first[Ordered ? experts:1];
    __shared__ int total;
    __shared__ int tail_count, tail_ids[WithRoute ? 1:experts];
    __shared__ int small[16*top];
    const int tid=threadIdx.x;
    for (int i=tid;i<experts;i+=blockDim.x) {
        counts[i]=0;
        if constexpr (Ordered) first[i]=rows*top;
    }
    if (!tid) {
        total=0;
        if constexpr (!WithRoute || Binned) tail_count=0;
        if constexpr (Binned) tail_ids[0]=0;
    }
    if constexpr (WithRoute) {
        route_parallel<Parts,32/Parts>(logits,bias,small,weights,0,rows);
    }
    __syncthreads();
    for (int route=tid;route<rows*top;route+=blockDim.x) {
        const int e=WithRoute ? small[route] : ids[route];
        if constexpr (WithRoute) ids[route]=e;
        else if(e<0)continue; // pruned pairs produce neither slots nor tiles
        const int offset=atomicAdd(&counts[e],1);
        groups.slots[size_t(e)*rows+offset]=route;
        if constexpr (Ordered) atomicMin(&first[e],route);
        else if (!Unique && (offset & (group_width-1))==0) {
            const int pos=atomicAdd(&total,1);
            if constexpr (!Binned) groups.tiles[pos]=make_int2(e,offset);
        }
    }
    __syncthreads();
    if constexpr (Binned) {
        static_assert(!Ordered && !Unique);
        // The binned launch has at least 512 threads and up to eight
        // rows. Every expert has at most eight slots. The two atomic
        // cursors fill disjoint ranges of the unique expert list.
        if (tid<experts) {
            const int n=counts[tid];
            groups.counts[tid]=n;
            if (n>0) {
                const int rank=n>Cut ? atomicAdd(&tail_count,1):total-1-atomicAdd(&tail_ids[0],1);
                groups.tiles[rank]=make_int2(tid,0);
            }
        }
        __syncthreads();
        if (!tid) {
            groups.counts[experts]=total;
            groups.counts[experts+1]=tail_count;
            if constexpr (Cut==4) groups.counts[experts+2]=tail_count;
        }
    } else if constexpr (Unique) {
        // Exactly 512 threads, one per expert. Place all multi-tile
        // groups first. Each projection reads this one compact table.
        static_assert(!Ordered && !WithRoute);
        const int n=counts[tid];
        groups.counts[tid]=n;
        if (n>group_width) groups.tiles[atomicAdd(&total,1)]=make_int2(tid,0);
        __syncthreads();
        if (!tid) groups.counts[experts+1]=total;
        __syncthreads();
        if (n>Cut && n<=group_width) groups.tiles[atomicAdd(&total,1)]=make_int2(tid,0);
        __syncthreads();
        if (!tid) groups.counts[experts+2]=total;
        __syncthreads();
        if (n>0 && n<=Cut) groups.tiles[atomicAdd(&total,1)]=make_int2(tid,0);
        __syncthreads();
        if (!tid) groups.counts[experts]=total;
    } else if constexpr (Ordered) {
        physical_groups(groups,counts,first,&total,rows);
    } else {
        for (int i=tid;i<experts;i+=blockDim.x) {
            const int n=counts[i];
            groups.counts[i]=n;
            if constexpr (!WithRoute) {
                const int rem=n&(group_width-1);
                if (n>group_width && (rem==1 || rem==2))
                    tail_ids[atomicAdd(&tail_count,1)]=i;
            }
        }
        if (!tid) groups.counts[experts]=total;
        if constexpr (!WithRoute) {
            __syncthreads();
            for (int i=tid/32;i<tail_count;i+=blockDim.x/32) {
                const int expert=tail_ids[i];
                stabilize_w2_tail(groups.slots+size_t(expert)*rows,counts[expert]);
            }
        }
    }
}

template<bool Ordered>
cudaError_t small_group(const float* logits,const float* bias,int32_t* ids,float* weights,
                        Groups groups,int rows,cudaStream_t s) {
    if (rows<=4) group_kernel<true,Ordered,8><<<1,rows*8*32,0,s>>>(logits,bias,ids,weights,groups,rows);
    else if (rows<=8) group_kernel<true,Ordered,4><<<1,rows*4*32,0,s>>>(logits,bias,ids,weights,groups,rows);
    else group_kernel<true,Ordered,2><<<1,rows*2*32,0,s>>>(logits,bias,ids,weights,groups,rows);
    return cudaGetLastError();
}

#include "sm120_short_routing.cuh"

struct Slot {
    int in, out0, out1;
};
__device__ __forceinline__ Slot resolve_slot(const int* slots,int count) {
    const int g=(threadIdx.x&31)>>2, p=(threadIdx.x&3)*2;
    return {g<count ? slots[g] : slots[0],p<count ? slots[p] : -1,p+1<count ? slots[p+1] : -1};
}

// Transpose four consecutive source 8-byte groups into four K=32 pairs.
// p = lane%4 receives halfwords [p,p+4,p+8,p+12]. The first shuffle moves
// the appropriate 32-bit half between lanes p and p^2. Each adjacent pair
// then transposes two 16-bit fragments in registers.
__device__ __forceinline__ uint2 reorder_halfwords(uint2 v) {
    const int p=threadIdx.x&3;
    const unsigned other=__shfl_xor_sync(full,p<2?v.y:v.x,2,4);
    const unsigned a=p<2?v.x:other, b=p<2?other:v.y;
    const unsigned selector=(p&1)?0x3276:0x5410;
    return make_uint2(__byte_perm(a,__shfl_xor_sync(full,a,1,4),selector),
                      __byte_perm(b,__shfl_xor_sync(full,b,1,4),selector));
}

__device__ __forceinline__ uint4 stream_w4(const uint8_t* addr) {
    uint4 v;
    asm volatile(
        "{ .reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
        "ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(addr));
    return v;
}

// On the tail only, request persisting priority for the actual selected
// expert payloads even when the expert index is outside the static window.
__device__ __forceinline__ uint4 retain_w4(const uint8_t* addr) {
    uint4 v;
    asm volatile(
        "{ .reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
        "ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(addr));
    return v;
}

__device__ __forceinline__ unsigned expand_four(unsigned x, unsigned selector) {
    const unsigned v=__byte_perm(x,0,selector);
    return ((v<<2)&0x003c003cu) | ((v>>2)&0x3c003c00u);
}

// An E2M1 operand occupies bits 5:2 of each byte. Rotating the next K32
// operand by four bits places it in the complementary slots, preserving
// every sign and subnormal. Decode requires only a mask or rotate+mask.
__device__ __forceinline__ unsigned pair_k(unsigned a,unsigned b,unsigned selector) {
    const unsigned second=expand_four(b,selector);
    return expand_four(a,selector) | __funnelshift_l(second,second,4);
}
__device__ __forceinline__ uint4 packed_k(uint2 a,uint2 b) {
    return make_uint4(pair_k(a.x,a.y,0x1100),pair_k(b.x,b.y,0x1100),
                      pair_k(a.x,a.y,0x3322),pair_k(b.x,b.y,0x3322));
}

// For W2 the complementary nibbles carry output rows g and g+8
// at the same K. A 32-byte sector then covers exactly four K positions
// across 16 rows. W1 keeps its original uint4 per lane.
__device__ __forceinline__ uint4 packed_columns(uint2 a,uint2 b) {
    return make_uint4(pair_k(a.x,b.x,0x1100),pair_k(a.x,b.x,0x3322),
                      pair_k(a.y,b.y,0x1100),pair_k(a.y,b.y,0x3322));
}
__device__ __forceinline__ void put_columns(uint4* tile,int lane,uint4 v) {
    auto* dest=reinterpret_cast<unsigned*>(tile)+(lane&3)*8+(lane>>2);
    dest[0]=v.x; dest[32]=v.y; dest[64]=v.z; dest[96]=v.w;
}
__device__ __forceinline__ unsigned unmasked_word(const uint8_t* addr) {
    unsigned v;
    asm volatile(
        "{ .reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
        "ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], pol;\n}"
        : "=r"(v) : "l"(addr));
    return v;
}
template<bool Stream>
__device__ __forceinline__ uint4 get_columns(const uint4* tile,int lane) {
    const auto* p=reinterpret_cast<const unsigned*>(tile)+(lane&3)*8+(lane>>2);
    if constexpr (Stream) {
        const auto* src=reinterpret_cast<const uint8_t*>(p);
        return make_uint4(unmasked_word(src),unmasked_word(src+128),
                          unmasked_word(src+256),unmasked_word(src+384));
    }
    return make_uint4(p[0],p[32],p[64],p[96]);
}

// A CTA owns all K for one 16-row slab, so the in-place transition from
// checkpoint rows to a contiguous [K/64,32] array of uint4 is race-free.
// Every 16x64 tile has one contiguous sector of scale pairs, in lane order.
__global__ void pack_experts_kernel(const Hbm5Expert* table) {
    __shared__ uint4 payload[(hidden_dim/64)*32];
    __shared__ __align__(16) uint16_t scales[(hidden_dim/64)*16];
    const bool first=blockIdx.x<hidden_dim/16;
    const int k=first ? latent_dim : hidden_dim;
    const int slab=first ? blockIdx.x : blockIdx.x-hidden_dim/16;
    const auto& e=table[blockIdx.y];
    auto* w=const_cast<uint8_t*>(first ? e.w1:e.w2)+slab*16*(k/2);
    auto* sf=const_cast<uint8_t*>(first ? e.s1:e.s2)+slab*16*(k/32);
    const int lane=threadIdx.x&31, g=lane>>2, p=lane&3;
    for (int j=threadIdx.x/32;j<k/64;j+=blockDim.x/32) {
        const auto* r=w+g*(k/2)+j*32;
        const auto* s=r+8*(k/2);
        const uint2 a=reorder_halfwords(reinterpret_cast<const uint2*>(r)[p]);
        const uint2 b=reorder_halfwords(reinterpret_cast<const uint2*>(s)[p]);
        payload[j*32+lane]=first ? packed_k(a,b):packed_columns(a,b);
        if (p<2)
            scales[j*16+2*g+p]=reinterpret_cast<const uint16_t*>(sf)[(g+8*p)*(k/64)+j];
    }
    __syncthreads();
    for (int i=threadIdx.x;i<(k/64)*32;i+=blockDim.x) {
        if (first) reinterpret_cast<uint4*>(w)[i]=payload[i];
        else put_columns(reinterpret_cast<uint4*>(w)+(i&~31),lane,payload[i]);
    }
    for (int i=threadIdx.x;i<(k/64)*2;i+=blockDim.x)
        reinterpret_cast<uint4*>(sf)[i]=reinterpret_cast<const uint4*>(scales)[i];
}

struct PackedA { uint4 value; unsigned scales; };
template<int K>
__device__ __forceinline__ PackedA load_w4(const uint8_t* data,const uint8_t* sf,
                                          int row,int block,bool packed) {
    const int lane=threadIdx.x&31, p=lane&3;
    if (packed) {
        const int tile=(row>>4)*(K/64)+block;
        return {K==hidden_dim ? get_columns<true>(reinterpret_cast<const uint4*>(data+tile*512),lane)
                              : stream_w4(data+tile*512+lane*16),
                reinterpret_cast<const uint16_t*>(sf)[tile*16+(lane>>2)*2+(p&1)]};
    }
    const auto* a=data+row*(K/2)+block*32;
    const auto* b=a+8*(K/2);
    const uint2 r=reorder_halfwords(reinterpret_cast<const uint2*>(a)[p]);
    const uint2 s=reorder_halfwords(reinterpret_cast<const uint2*>(b)[p]);
    const auto* scale=sf+(row+8*(p&1))*(K/32)+block*2;
    return {K==hidden_dim ? packed_columns(r,s):packed_k(r,s),*reinterpret_cast<const uint16_t*>(scale)};
}

template<int Half>
__device__ __forceinline__ unsigned e2m1_word(unsigned word) {
    if constexpr (Half) word=__funnelshift_r(word,word,4);
    return word&0x3c3c3c3cu;
}
template<int Half,int K=latent_dim>
__device__ __forceinline__ AFrag unpack_w4(PackedA v) {
    if constexpr (K==hidden_dim) {
        const unsigned a=Half ? v.value.z:v.value.x,b=Half ? v.value.w:v.value.y;
        return {e2m1_word<0>(a),e2m1_word<1>(a),e2m1_word<0>(b),e2m1_word<1>(b),v.scales>>(Half*8)};
    }
    return {e2m1_word<Half>(v.value.x),e2m1_word<Half>(v.value.y),
            e2m1_word<Half>(v.value.z),e2m1_word<Half>(v.value.w),v.scales>>(Half*8)};
}

// A singleton expert would normally broadcast one input column eight
// times. Give each of those columns an independent stripe instead. Two
// QMMAs cover all sixteen stripes, using the same packed weight fragment.
// No source value is discarded or recomputed. For two-token groups both
// contractions use the one weight load. Wider groups use the dense path.
struct StripedW2 {
    float4 sum[2],tile[2];
    __device__ __forceinline__ void consume(AFrag a,BFrag b,int block,bool direct) {
        const int lane=threadIdx.x&31, g=lane>>2, p=lane&3;
        // Each K position belongs to exactly one output column.
        const unsigned digit=255u<<(8*(g&3));
        const unsigned here=(p&1)==(g>>2) ? digit:0;
        #pragma unroll
        for (int s=0;s<2;++s) {
            const unsigned pick=(p>>1)==s ? here:0;
            const BFrag stripe{b.lo&pick,b.hi&pick,b.scale};
            mx_product<true>(tile[s],a,stripe);
            if (!direct && (block&7)==7) {
                mx_append(sum[s],tile[s]);
                tile[s]={};
            }
        }
    }
    __device__ __forceinline__ float2 finish(bool direct) {
        if (direct) {
            auto v=tile[0];
            mx_append(v,tile[1]);
            #pragma unroll
            for (int d=2;d;d/=2) {
                v.x+=__shfl_xor_sync(full,v.x,d,4); v.y+=__shfl_xor_sync(full,v.y,d,4);
                v.z+=__shfl_xor_sync(full,v.z,d,4); v.w+=__shfl_xor_sync(full,v.w,d,4);
            }
            return make_float2(v.x+v.y,v.z+v.w);
        }
        float2 pair{};
        #pragma unroll
        for (int s=0;s<2;++s) {
            const float4 v=sum[s];
            #pragma unroll
            for (int j=0;j<4;++j) {
                pair.x+=__shfl_sync(full,v.x,j,4); pair.y+=__shfl_sync(full,v.z,j,4);
                pair.x+=__shfl_sync(full,v.y,j,4); pair.y+=__shfl_sync(full,v.w,j,4);
            }
        }
        return pair;
    }
};

template<bool Pair>
__device__ __forceinline__ void expert_small_w2(const uint8_t* w,const uint8_t* sw,Hbm5Mx8 x,
                             int first,int second,int col,bool packed,bool decode,bf* dst) {
    const int a=col+((threadIdx.x&31)>>2);
    StripedW2 part[Pair ? 2:1]={};
    const bool direct=!Pair || decode;
    #pragma unroll 1
    for (int j=0;j<hidden_dim/64;++j) {
        const PackedA one=load_w4<hidden_dim>(w,sw,a,j,packed);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const AFrag reg=h ? unpack_w4<1,hidden_dim>(one):unpack_w4<0,hidden_dim>(one);
            const int block=j*2+h;
            part[0].consume(reg,load_mx_b(x,hidden_dim,first,block),block,direct);
            if constexpr (Pair) part[1].consume(reg,load_mx_b(x,hidden_dim,second,block),block,direct);
        }
    }
    #pragma unroll
    for (int s=0;s<(Pair ? 2:1);++s) {
        const auto y=part[s].finish(direct);
        if (!(threadIdx.x&3)) {
            const size_t i=size_t(s ? second:first)*latent_dim+a;
            dst[i]=bf16(y.x); dst[i+8]=bf16(y.y);
        }
    }
}

// In graph verification a neighbouring branch can add routes to any
// expert. Keep the T=1 reduction for every route, independent of slot
// count. Each warp reads one packed W2 fragment and reuses it for up to
// eight blocked contractions. The K32 products and FP32 reductions are
// exactly the same as in expert_small_w2<false>.
template<int MaxRoutes>
__device__ __forceinline__ void verify_w2(const uint8_t* w,const uint8_t* sw,Hbm5Mx8 x,
                        const int* slots,int count,int col,bool packed,bf* dst) {
    const int a=col+((threadIdx.x&31)>>2);
    StripedW2 part[MaxRoutes]={};
    int route[MaxRoutes];
    #pragma unroll
    for (int s=0;s<MaxRoutes;++s) route[s]=s<count ? slots[s] : -1;
    #pragma unroll 1
    for (int j=0;j<hidden_dim/64;++j) {
        const PackedA one=load_w4<hidden_dim>(w,sw,a,j,packed);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const AFrag reg=h ? unpack_w4<1,hidden_dim>(one):unpack_w4<0,hidden_dim>(one);
            const int block=j*2+h;
            #pragma unroll
            for (int s=0;s<MaxRoutes;++s)
                if (s<count)
                    part[s].consume(reg,load_mx_b(x,hidden_dim,route[s],block),block,true);
        }
    }
    #pragma unroll
    for (int s=0;s<MaxRoutes;++s) if (s<count) {
        const auto y=part[s].finish(true);
        if (!(threadIdx.x&3)) {
            const size_t i=size_t(route[s])*latent_dim+a;
            dst[i]=bf16(y.x); dst[i+8]=bf16(y.y);
        }
    }
}

// Select a native partition only from the physical batch dimensions.
// -1 uses sixteen stripes and a pairwise fold, zero uses K256 tiles
// followed by a sequential stripe sum. Positive values count K32 groups.
template<bool W1>
__host__ __device__ __forceinline__ int routed_plan(int batch,int padded) {
    if constexpr (W1) {
        if (padded<=3) return 0;
        if (batch==1 && padded>16) return padded<=32 ? 3:6;
        if (batch<=3 && padded<=16) return 0;
        if (batch==4 && (padded<=6 || padded==8)) return 0;
        if ((batch==5 && padded<=10) || (batch==6 && padded<=9) ||
            (batch==7 && padded<=5)) return 0;
        return latent_dim/32;
    }
    if (padded==1) return -1;
    if (batch==1 && padded>10) return padded<=16 ? 3:4;
    return padded<=16 ? 0:hidden_dim/32;
}

template<int K,bool Columns=(K==hidden_dim)>
__device__ __forceinline__ PackedA slab_word(const uint4* data,const uint4* scales,
                                             int fragment,int step) {
    const int lane=threadIdx.x&31, j=fragment*(K/64)+step;
    const auto* sf=reinterpret_cast<const uint16_t*>(scales);
    return {Columns ? get_columns<false>(data+j*32,lane):data[j*32+lane],sf[j*16+(lane>>2)*2+(lane&1)]};
}

template<bool W1>
__device__ __forceinline__ void ordered_output(float2* q,int slot,int col,uint8_t* hidden,
                                                 uint8_t* sh,bf* result) {
    if constexpr (W1) {
        emit_activation<true>(q[0].x,q[0].y,q[1].x,q[1].y,slot,hidden_dim,col,hidden,sh);
    } else if (slot>=0) {
        const size_t i=size_t(slot)*latent_dim+col+((threadIdx.x&31)>>2);
        result[i]=bf16(q[0].x);
        result[i+8]=bf16(q[0].y);
    }
}

// A token owns all eight N columns. Two source half-blocks enter the
// sixteen independent sums in physical K order. Only the second updates
// the K256 tile boundary. Every product is submitted exactly once.
template<bool W1,bool Direct,bool Staged=false>
__device__ __forceinline__ void routed_stripes(const uint4* data,const uint4* scales,
               Hbm5Mx8 x,int slot,int col,uint8_t* hidden,uint8_t* sh,bf* result) {
    constexpr int k=W1 ? latent_dim:hidden_dim;
    constexpr int frags=W1 ? 2:1;
    const int row=W1 ? slot/top:slot;
    StripedW2 part[frags]={};
    #pragma unroll 1
    for (int j=0;j<k/64;++j) {
        PackedA stage[frags];
        #pragma unroll
        for (int f=0;f<frags;++f) stage[f]=slab_word<k,!W1 && !Staged>(data,scales,f,j);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int block=2*j+h;
            const auto b=load_mx_b(x,k,row,block);
            #pragma unroll
            for (int f=0;f<frags;++f) {
                const AFrag a=h ? unpack_w4<1,k>(stage[f]):unpack_w4<0,k>(stage[f]);
                part[f].consume(a,{b.lo,0,b.scale},block,true);
                part[f].consume(a,{0,b.hi,b.scale},block,Direct);
            }
        }
    }
    float2 out[frags];
    #pragma unroll
    for (int f=0;f<frags;++f) out[f]=part[f].finish(Direct);
    ordered_output<W1>(out,(threadIdx.x&3) ? -1:slot,col,hidden,sh,result);
}

// Four routes share each N8 contraction. Adjacent columns carry the
// consecutive terms for one route. The local reduction follows K in
// increasing order and a final short chunk is included exactly once.
template<bool W1,bool Staged=false>
__device__ __forceinline__ void routed_sequences(const uint4* data,const uint4* scales,
                Hbm5Mx8 x,const int* slots,int count,int col,int chunk,uint8_t* hidden,
                uint8_t* sh,bf* result) {
    constexpr int k=W1 ? latent_dim:hidden_dim;
    constexpr int frags=W1 ? 2:1;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int slot=slots[min(g>>1,count-1)];
    const int row=W1 ? slot/top:slot;
    const unsigned mask=0xffu<<(8*(g&1));
    float2 total[frags]={},local[frags]={};
    int filled=0;
    #pragma unroll 1
    for (int j=0;j<k/64;++j) {
        PackedA stage[frags];
        #pragma unroll
        for (int f=0;f<frags;++f) stage[f]=slab_word<k,!W1 && !Staged>(data,scales,f,j);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int block=2*j+h;
            const auto b=load_mx_b(x,k,row,block);
            AFrag a[frags];
            #pragma unroll
            for (int f=0;f<frags;++f) a[f]=h ? unpack_w4<1,k>(stage[f]):unpack_w4<0,k>(stage[f]);
            #pragma unroll
            for (int u=0;u<16;++u) {
                const bool active=(u&7)/2==p;
                const unsigned pick=mask<<((u&1)*16);
                const BFrag z{active && u<8 ? b.lo&pick:0,active && u>=8 ? b.hi&pick:0,b.scale};
                #pragma unroll
                for (int f=0;f<frags;++f) {
                    float4 dot{};
                    mx_mma<true>(dot,a[f],z);
                    local[f].x+=dot.x; local[f].y+=dot.z;
                    local[f].x+=dot.y; local[f].y+=dot.w;
                }
            }
            if (++filled==chunk || block==k/32-1) {
                #pragma unroll
                for (int f=0;f<frags;++f) {
                    total[f].x+=local[f].x; total[f].y+=local[f].y;
                    local[f]={};
                }
                filled=0;
            }
        }
    }
    ordered_output<W1>(total,p<count ? slots[p]:-1,col,hidden,sh,result);
}

// One CTA and one global read per expert/output slab. The more heavily
// shared experts reuse the same 12.75 KiB (W1) or 34 KiB (W2) tile in
// shared memory. The legacy raw path converts each source tile in registers.
// Short graph decode has a separate warp for every active output tile.
// One or two tokens share the same 16-byte packed payload and scale load.
// The longer groups keep the resident cooperative tile in ordered_expert_kernel.
template<bool W1,bool Pair>
__device__ __forceinline__ void decode_stripes(const uint8_t* w,const uint8_t* sw,Hbm5Mx8 x,
            int first,int second,int col,uint8_t* hidden,uint8_t* sh,bf* result) {
    constexpr int K=W1 ? latent_dim:hidden_dim;
    constexpr int Frags=W1 ? 2:1,Tokens=Pair ? 2:1;
    const int slots[2]={first,second};
    StripedW2 part[Tokens][Frags]={};
    #pragma unroll 2
    for (int j=0;j<K/64;++j) {
        PackedA stage[Frags];
        #pragma unroll
        for (int f=0;f<Frags;++f) stage[f]=load_w4<K>(w,sw,col+16*f,j,true);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int block=2*j+h;
            BFrag in[Tokens];
            #pragma unroll
            for (int i=0;i<Tokens;++i)
                in[i]=load_mx_b(x,K,W1 ? slots[i]/top:slots[i],block);
            #pragma unroll
            for (int f=0;f<Frags;++f) {
                const auto a=h ? unpack_w4<1,K>(stage[f]):unpack_w4<0,K>(stage[f]);
                #pragma unroll
                for (int i=0;i<Tokens;++i) {
                    part[i][f].consume(a,{in[i].lo,0,in[i].scale},block,true);
                    part[i][f].consume(a,{0,in[i].hi,in[i].scale},block,!W1);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<Tokens;++i) {
        float2 v[Frags];
        #pragma unroll
        for (int f=0;f<Frags;++f) v[f]=part[i][f].finish(!W1);
        ordered_output<W1>(v,(threadIdx.x&3) ? -1:slots[i],col,hidden,sh,result);
    }
}

template<bool Pair>
__device__ __forceinline__ void dual_w1(const uint8_t* w,const uint8_t* sw,Hbm5Mx8 x,
            int first,int second,int col,uint8_t* hidden,uint8_t* sh) {
    constexpr int Tokens=Pair ? 2:1;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int slot[2]={first,second};
    const int a=col+warp*16;
    StripedW2 sum[Tokens]={};
    #pragma unroll 2
    for (int j=0;j<latent_dim/64;++j) {
        const auto one=load_w4<latent_dim>(w,sw,a,j,true);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const auto r=h ? unpack_w4<1>(one):unpack_w4<0>(one);
            const int block=2*j+h;
            #pragma unroll
            for (int i=0;i<Tokens;++i) {
                const auto b=load_mx_b(x,latent_dim,slot[i]/top,block);
                sum[i].consume(r,{b.lo,0,b.scale},block,true);
                sum[i].consume(r,{0,b.hi,b.scale},block,false);
            }
        }
    }
    __shared__ float2 stage[Tokens][8];
    float2 local[Tokens];
    #pragma unroll
    for (int i=0;i<Tokens;++i) {
        local[i]=sum[i].finish(false);
        if (warp && !(lane&3)) stage[i][lane/4]=local[i];
    }
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int i=0;i<Tokens;++i) {
            float2 v[2]={local[i],stage[i][lane/4]};
            ordered_output<true>(v,lane&3 ? -1:slot[i],col,hidden,sh,nullptr);
        }
    }
}

template<bool W1,bool Pair>
__global__ void short_expert_kernel(const Hbm5Expert* table,const int32_t* ids,Groups groups,
                      int rows,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,bf* result) {
    constexpr int cols=W1 ? 32:16, tiles=W1 ? hidden_dim/cols:latent_dim/cols;
    constexpr bool dual=W1;
    const int warp=dual ? blockIdx.x:(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int rank=warp/tiles,col=warp%tiles*cols;
    if (rank>=(rows==1 ? top:groups.counts[experts])) return;
    const int e=rows==1 ? ids[rank]:groups.tiles[rank].x;
    if (e<0) return;
    const int count=rows==1 ? 1:groups.counts[e];
    if (count>(Pair ? 2:1)) return;
    const Hbm5Expert obj=table[e];
    const auto* w=W1 ? obj.w1:obj.w2;
    const auto* sf=W1 ? obj.s1:obj.s2;
    const int first=rows==1 ? rank:groups.slots[e*rows];
    if constexpr (Pair) if (count==2) {
        if constexpr (dual) dual_w1<true>(w,sf,x,first,groups.slots[e*rows+1],col,hidden,sh);
        else decode_stripes<W1,true>(w,sf,x,first,groups.slots[e*rows+1],col,hidden,sh,result);
        return;
    }
    if constexpr (dual) dual_w1<false>(w,sf,x,first,-1,col,hidden,sh);
    else decode_stripes<W1,false>(w,sf,x,first,-1,col,hidden,sh,result);
}

template<bool W1,bool Packed>
__global__ void ordered_expert_kernel(const Hbm5Expert* table,const int32_t* ids,Groups groups,
                  int rows,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,bf* result,bool decode) {
    constexpr int k=W1 ? latent_dim:hidden_dim;
    constexpr int n=W1 ? hidden_dim:latent_dim;
    constexpr int cols=W1 ? 32:16, tiles=n/cols;
    constexpr int payload=cols*(k/2)/16, meta=cols*(k/32)/16;
    const int ix=blockIdx.x/tiles,tile=blockIdx.x%tiles,col=tile*cols;
    const int live=rows==1 ? top:groups.counts[experts];
    if (ix>=live) return;
    const int rank=Packed && decode ? live-1-ix:ix;
    const int2 task=rows==1 ? make_int2(ids[rank],1):groups.tiles[rank];
    if (task.x<0) return;
    const int count=rows==1 ? 1:groups.counts[task.x];
    if (Packed && decode && count<=2) return;
    const int batch=min(8,live-(rank&~7));
    const int plan=decode ? (W1 ? 0:-1):routed_plan<W1>(batch,task.y);
    const auto* slots=rows==1 ? nullptr:groups.slots+size_t(task.x)*rows;
    const Hbm5Expert e=table[task.x];
    const auto* w=W1 ? e.w1:e.w2;
    const auto* sf=W1 ? e.s1:e.s2;
    const int warp=threadIdx.x/32, lane=threadIdx.x&31;
    __shared__ uint4 data[payload], scales[meta];
    if constexpr (Packed) {
        for (int j=threadIdx.x;j<payload;j+=blockDim.x)
            data[j]=stream_w4(w+(tile*payload+j)*16);
        for (int j=threadIdx.x;j<meta;j+=blockDim.x)
            scales[j]=stream_w4(sf+(tile*meta+j)*16);
    } else {
        for (int j=warp;j<payload/32;j+=blockDim.x/32) {
            const int base=col+(j/(k/64))*16+(lane>>2);
            const auto q=load_w4<k>(w,sf,base,j%(k/64),false);
            if constexpr (W1) data[j*32+lane]=q.value;
            else put_columns(data+j*32,lane,q.value);
            if ((lane&3)<2)
                reinterpret_cast<uint16_t*>(scales)[j*16+(lane>>2)*2+(lane&1)]=uint16_t(q.scales);
        }
    }
    __syncthreads();
    if (plan<=0) {
        for (int i=warp;i<count;i+=blockDim.x/32) {
            const int slot=rows==1 ? rank:slots[i];
            if constexpr (!W1) {
                if (plan<0) {
                    routed_stripes<false,true>(data,scales,x,slot,col,hidden,sh,result);
                    continue;
                }
            }
            routed_stripes<W1,false>(data,scales,x,slot,col,hidden,sh,result);
        }
    } else {
        for (int i=4*warp;i<count;i+=4*(blockDim.x/32))
            routed_sequences<W1>(data,scales,x,slots+i,count-i,col,plan,hidden,sh,result);
    }
}

template<bool W1>
cudaError_t ordered_expert(const Hbm5Expert* table,const Layout& a,int rows,bool packed,
                           cudaStream_t stream,bool decode) {
    const Hbm5Mx8 x=W1 ? Hbm5Mx8{a.x,a.sx}:Hbm5Mx8{a.hidden,a.sh};
    constexpr int cols=W1 ? hidden_dim/32:latent_dim/16;
    int blocks=std::min(rows*top,experts)*cols;
    // Packed decode uses the dedicated grouped dispatcher. The only
    // packed short expert here is consequently the single prefill row.
    if (packed && rows==1) {
        constexpr int warps=2;
        static_assert(cols%warps==0);
        constexpr int tiles_per_block=W1 ? 1:warps;
        short_expert_kernel<W1,false><<<blocks/tiles_per_block,32*warps,0,stream>>>(table,a.ids,
                                     a.groups,rows,x,a.hidden,a.sh,a.projected);
        return cudaGetLastError();
    }
    if (packed)
        ordered_expert_kernel<W1,true><<<blocks,128,0,stream>>>(table,a.ids,a.groups,rows,x,
                                                         a.hidden,a.sh,a.projected,decode);
    else
        ordered_expert_kernel<W1,false><<<blocks,128,0,stream>>>(table,a.ids,a.groups,rows,x,
                                                         a.hidden,a.sh,a.projected,decode);
    return cudaGetLastError();
}

// The low and high positions occupy the same K32 scale cell.
// A combined native product step adds the pair once to the FP32 stripe.
// Equivalent final BF16 output is tested explicitly against T4 dispatch.
template<int Byte>
__device__ __forceinline__ void partial_stripe(float4& sum,AFrag w,unsigned x,unsigned y,
                                               unsigned sw,unsigned sx) {
    float4 q{};
    constexpr uint16_t i=Byte,z=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(q.x), "+f"(q.y), "+f"(q.z), "+f"(q.w)
        : "r"(w.lo0),"r"(w.lo1),"r"(w.hi0),"r"(w.hi1),
          "r"(x),"r"(y),"r"(sw),"r"(sx),"h"(i),"h"(z));
    mx_append(sum,q);
}
template<int Byte>
__device__ __forceinline__ void partial_k32(StripedW2& sum,const uint8_t* v,unsigned sx,
                                            PackedA a,unsigned lo,unsigned hi) {
    const auto w=unpack_w4<Byte,hidden_dim>(a);
    const unsigned x=word(v+Byte*32),y=word(v+Byte*32+16);
    partial_stripe<Byte>(sum.tile[0],w,x&lo,y&lo,a.scales,sx);
    partial_stripe<Byte>(sum.tile[1],w,x&hi,y&hi,a.scales,sx);
}
__device__ __forceinline__ float2 striped_w2_column(const uint4* data,const uint4* sf,
                                      Hbm5Mx8 x,int row) {
    constexpr int k=hidden_dim;
    const int p=threadIdx.x&3,g=(threadIdx.x&31)/4;
    const unsigned mask=255u<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    const auto* vals=x.data+size_t(row)*k+4*p;
    const auto* factors=reinterpret_cast<const uint16_t*>(x.scale)+size_t(row)*(k/64);
    StripedW2 sum{};
    #pragma unroll 2
    for (int j=0;j<k/64;++j) {
        const auto a=slab_word<k>(data,sf,0,j);
        const unsigned sx=factors[j];
        partial_k32<0>(sum,vals+64*j,sx,a,lo,hi);
        partial_k32<1>(sum,vals+64*j,sx,a,lo,hi);
    }
    return sum.finish(true);
}
// The ordinary grouped table contains starts 0,16,32,... . The first CTA
// per slab handles the entire expert, reusing its payload for every route.
// Nonzero starts return before reading any weights or scales.
template<int Direct=0>
__global__ void grouped_w2_kernel(const Hbm5Expert* table,Groups groups,
                            int rows,Hbm5Mx8 x,bf* result) {
    constexpr int k=hidden_dim;
    constexpr int n=latent_dim;
    constexpr int cols=16,tiles=n/cols;
    constexpr int words=cols*(k/2)/16,meta=cols*(k/32)/16;
    const int group=blockIdx.x/tiles,slab=blockIdx.x%tiles;
    if (group>=groups.counts[experts]) return;
    const int2 task=groups.tiles[group];
    if (task.y) return;
    const int nslots=groups.counts[task.x];
    if (nslots<=Direct) return;
    const int* slots=groups.slots+size_t(task.x)*rows;
    const auto e=table[task.x];
    const auto* w=e.w2;
    const auto* sf=e.s2;
    const int warp=threadIdx.x/32,lane=threadIdx.x&31;
    __shared__ uint4 data[words],scales[meta];
    for (int i=threadIdx.x;i<words;i+=blockDim.x)
        data[i]=stream_w4(w+(slab*words+i)*16);
    for (int i=threadIdx.x;i<meta;i+=blockDim.x)
        scales[i]=stream_w4(sf+(slab*meta+i)*16);
    __syncthreads();
    for (int r=warp;r<nslots;r+=8) {
        const int slot=slots[r];
        float2 q[1]={striped_w2_column(data,scales,x,slot)};
        ordered_output<false>(q,lane&3 ? -1:slot,slab*16,nullptr,nullptr,result);
    }
}
// One warp fetches a single 16x4096 slab for up to four routes.
// Both K positions use the same E2M1/E4M3 scale cell, exactly as
// striped_w2_column. Every token gets sixteen FP32 stripe sums.
template<int N>
__device__ __forceinline__ void direct_stripes(Hbm5Expert e,Hbm5Mx8 x,int rank,
                                const int* slots,int col,bf* output) {
    constexpr int k=hidden_dim;
    const int p=threadIdx.x&3,g=(threadIdx.x&31)/4;
    const unsigned mask=255u<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    int row[N];
    #pragma unroll
    for (int i=0;i<N;++i) row[i]=slots ? slots[i]:rank;
    StripedW2 sums[N]={};
    #pragma unroll 2
    for (int j=0;j<k/64;++j) {
        const auto a=load_w4<k>(e.w2,e.s2,col,j,true);
        #pragma unroll
        for (int i=0;i<N;++i) {
            const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[size_t(row[i])*(k/64)+j];
            const auto* vals=x.data+size_t(row[i])*k+j*64+4*p;
            partial_k32<0>(sums[i],vals,sx,a,lo,hi);
            partial_k32<1>(sums[i],vals,sx,a,lo,hi);
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        float2 pair[1]={sums[i].finish(true)};
        ordered_output<false>(pair,p ? -1:row[i],col,nullptr,nullptr,output);
    }
}
// The shared expert's second map has no routed data dependencies.
// Its independent work can share one of the routed launches and
// supply a rounded BF16 result to the final up-projection writer.
struct EarlyProjection {
    Hbm5Mx8 input,weight;
    bf* dst;
    int rows;
    bool before;
};
template<int K>
__device__ __forceinline__ void shared_two(float2 (&out)[2],Hbm5Mx8,Hbm5Mx8,int,int,int);

template<int Pack>
__host__ __device__ inline int shared_cells(int rows) {
    return (rows+Pack-1)/Pack*(width/16);
}
template<int Pack>
__device__ __forceinline__ int shared_or_route(EarlyProjection op,int task,int count) {
    static_assert(Pack==1 || Pack==2);
    const int cells=shared_cells<Pack>(op.rows);
    if (op.before ? task>=cells:task<count) return task-(op.before ? cells:0);
    const int t=task-(op.before ? 0:count);
    const int chunks=(op.rows+Pack-1)/Pack;
    const int tile=t/chunks,base=t%chunks*Pack;
    const int lane=threadIdx.x&31,g=lane>>2;
    float2 q[Pack];
    if constexpr (Pack==2) shared_two<hidden_dim>(q,op.input,op.weight,base,op.rows,tile);
    else q[0]=tiles::narrow<hidden_dim>(op.input,op.weight,base,tile);
    if (!(lane&3)) {
        #pragma unroll
        for(int i=0;i<Pack;++i) if (base+i<op.rows) {
            const int index=(base+i)*width+tile*16+g;
            op.dst[index]=bf16(q[i].x);
            op.dst[index+8]=bf16(q[i].y);
        }
    }
    return -1;
}

template<int Max,int Plus=0>
__global__ void direct_w2_kernel(const Hbm5Expert* table,const int32_t* ids,Groups groups,
                                 int rows,Hbm5Mx8 x,bf* output,EarlyProjection op={}) {
    static_assert(Max==1 || Max==2 || Max==4);
    constexpr int tiles=latent_dim/16;
    int task=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if constexpr (Plus) {
        task=shared_or_route<Plus>(op,task,min(rows*top,experts)*tiles);
        if (task<0) return;
    }
    const int rank=task/tiles,col=task%tiles*16;
    if (rank>=(rows==1 ? top:groups.counts[experts])) return;
    const int2 group=rows==1 ? make_int2(ids[rank],0):groups.tiles[rank];
    if (group.x<0 || group.y) return;
    const int count=rows==1 ? 1:groups.counts[group.x];
    if (count>Max) return;
    const int* slots=rows==1 ? nullptr:groups.slots+size_t(group.x)*rows;
    const auto e=table[group.x];
    if constexpr (Max==4) {
        if (count==4) {direct_stripes<4>(e,x,rank,slots,col,output);return;}
        if (count==3) {direct_stripes<3>(e,x,rank,slots,col,output);return;}
    }
    if constexpr (Max>=2) if (count==2) {direct_stripes<2>(e,x,rank,slots,col,output);return;}
    direct_stripes<1>(e,x,rank,slots,col,output);
}
cudaError_t split_grouped_w2(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    constexpr int tiles=latent_dim/16;
    const int blocks=std::min(rows*top,experts)*tiles;
    const Hbm5Mx8 x{a.hidden,a.sh};
    if (rows==1) direct_w2_kernel<1><<<blocks/2,64,0,s>>>(table,a.ids,a.groups,rows,x,a.projected);
    else if (rows==2) direct_w2_kernel<2><<<blocks/2,64,0,s>>>(table,a.ids,a.groups,rows,x,a.projected);
    else if (rows<=4) direct_w2_kernel<4><<<blocks/2,64,0,s>>>(table,a.ids,a.groups,rows,x,a.projected);
    else {
        direct_w2_kernel<2><<<blocks/4,128,0,s>>>(table,a.ids,a.groups,rows,x,a.projected);
        const auto err=cudaGetLastError();
        if (err!=cudaSuccess) return err;
        grouped_w2_kernel<2><<<blocks,256,0,s>>>(table,a.groups,rows,x,a.projected);
    }
    return cudaGetLastError();
}

// For four-token verification a single four-route expert can dominate
// the time of the entire W2 grid. Let multiple warps share its weight
// sectors while keeping every individual K accumulator unchanged.
template<int Blocks>
struct SharedW2 {
    uint4 value[Blocks*32], scale[Blocks*2];
};

__device__ __forceinline__ void copy_w2_fragment(uint4* dst,const uint8_t* src) {
    *dst=stream_w4(src);
}

template<int Warps,int Blocks>
__device__ __forceinline__ void copy_w2_slab(SharedW2<Blocks>& stage,Hbm5Expert e,int offset) {
    #pragma unroll
    for (int i=threadIdx.x;i<Blocks*32;i+=Warps*32)
        copy_w2_fragment(stage.value+i,e.w2+16*(offset*32+i));
    if (threadIdx.x<Blocks*2)
        copy_w2_fragment(stage.scale+threadIdx.x,e.s2+16*(offset*2+threadIdx.x));
}

template<int Warps,int Blocks>
__device__ __forceinline__ void shared_w2_routes(Hbm5Expert e,Hbm5Mx8 x,int slab,
                                        const int* slots,int count,bf* result) {
    constexpr int k=hidden_dim,panels=k/(Blocks*64),tokens=4/Warps;
    static_assert((Warps==2 || Warps==4) && (Blocks==4 || Blocks==8));
    const int warp=threadIdx.x/32,p=threadIdx.x&3,g=(threadIdx.x&31)>>2;
    const unsigned mask=255u<<(8*(g&3)),lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    __shared__ SharedW2<Blocks> buffers[2];
    const int offset=slab*(k/64);
    int rows[tokens];
    #pragma unroll
    for (int r=0;r<tokens;++r) rows[r]=warp+r*Warps<count ? slots[warp+r*Warps]:-1;
    StripedW2 sum[tokens]={};
    #pragma unroll 1
    for (int i=0;i<panels;++i) {
        // Alternate complete buffers. The preceding barrier finishes
        // all reads of the chosen buffer before any warp overwrites it.
        copy_w2_slab<Warps>(buffers[i&1],e,offset+i*Blocks);
        __syncthreads();
        const auto& stage=buffers[i&1];
        #pragma unroll 2
        for (int j=0;j<Blocks;++j) {
            const int step=i*Blocks+j;
            const auto a=slab_word<Blocks*64,true>(stage.value,stage.scale,0,j);
            #pragma unroll
            for (int r=0;r<tokens;++r) if (rows[r]>=0) {
                const auto* vals=x.data+size_t(rows[r])*k+step*64+4*p;
                const auto sx=reinterpret_cast<const uint16_t*>(x.scale)[size_t(rows[r])*(k/64)+step];
                partial_k32<0>(sum[r],vals,sx,a,lo,hi);
                partial_k32<1>(sum[r],vals,sx,a,lo,hi);
            }
        }
    }
    #pragma unroll
    for (int r=0;r<tokens;++r) if (rows[r]>=0) {
        float2 v[1]={sum[r].finish(true)};
        ordered_output<false>(v,p ? -1:rows[r],slab*16,nullptr,nullptr,result);
    }
}

// High fanout first in the launch grid. Every remaining CTA handles
// several consecutive slabs of the same one- or two-route expert.
template<int Warps,int Blocks>
__global__ void four_row_w2_kernel(const Hbm5Expert* table,Groups groups,Hbm5Mx8 x,bf* out) {
    constexpr int tiles=latent_dim/16;
    const int high=groups.counts[experts+1],active=groups.counts[experts];
    const int border=high*tiles;
    if (blockIdx.x>=border+(active-high)*(tiles/Warps)) return;
    const bool together=blockIdx.x<border;
    const int task=together ? int(blockIdx.x):border+(blockIdx.x-border)*Warps+threadIdx.x/32;
    const int rank=task/tiles,slab=task%tiles;
    const int e=groups.tiles[rank].x,n=groups.counts[e];
    const int* slots=groups.slots+size_t(e)*4;
    if (together) shared_w2_routes<Warps,Blocks>(table[e],x,slab,slots,n,out);
    else if (n==2) direct_stripes<2>(table[e],x,rank,slots,slab*16,out);
    else direct_stripes<1>(table[e],x,rank,slots,slab*16,out);
}
template<int Warps,int Blocks>
cudaError_t four_row_w2(const Hbm5Expert* table,const Layout& a,cudaStream_t s) {
    // Each high-fanout expert has at least three routes. Its extra CTA
    // cost is paid by two fewer entries in the scattered expert table.
    constexpr int routes=4*top;
    constexpr int bound=Warps==2 ? routes:routes+routes/3;
    constexpr int blocks=bound*(latent_dim/(16*Warps));
    four_row_w2_kernel<Warps,Blocks><<<blocks,Warps*32,0,s>>>(table,a.groups,{a.hidden,a.sh},a.projected);
    return cudaGetLastError();
}

// All 128 K32 cells of a packed 16-output slab fit in 34 KiB.
// Transfer exactly one copy to shared memory, then reuse it across
// all routes of the expert. The K32 QMMA and FP32 associations are
// identical to direct_stripes.
template<int N>
__device__ __forceinline__ void project_w2_cells(const uint4* data,const uint4* sf,Hbm5Mx8 x,
                                          const int (&slot)[N],int col,bf* out) {
    constexpr int k=hidden_dim;
    const int p=threadIdx.x&3,g=(threadIdx.x&31)>>2;
    const unsigned mask=255u<<(8*(g&3)),lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    StripedW2 sums[N]={};
    #pragma unroll 2
    for (int j=0;j<k/64;++j) {
        const auto a=slab_word<k>(data,sf,0,j);
        #pragma unroll
        for (int i=0;i<N;++i) {
            const auto* vals=x.data+size_t(slot[i])*k+j*64+4*p;
            const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[size_t(slot[i])*(k/64)+j];
            partial_k32<0>(sums[i],vals,sx,a,lo,hi);
            partial_k32<1>(sums[i],vals,sx,a,lo,hi);
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        float2 pair[1]={sums[i].finish(true)};
        ordered_output<false>(pair,p ? -1:slot[i],col,nullptr,nullptr,out);
    }
}

template<int Warps>
__global__ void __launch_bounds__(Warps*32) slab_w2_kernel(const Hbm5Expert* table,Groups groups,
                                                     int rows,Hbm5Mx8 x,bf* result) {
    constexpr int tiles=latent_dim/16,words=hidden_dim/2,meta=hidden_dim/32;
    static_assert(Warps==16);
    const int group=blockIdx.x/tiles,slab=blockIdx.x%tiles;
    if (group>=groups.counts[experts+2]) return;
    const int expert=groups.tiles[group].x;
    const int n=groups.counts[expert];
    if (n<=4) return;
    const int* slots=groups.slots+size_t(expert)*rows;
    const auto e=table[expert];
    __shared__ uint4 data[words],scales[meta];
    #pragma unroll
    for (int i=threadIdx.x;i<words;i+=Warps*32) {
        const auto* src=e.w2+16*(slab*words+i);
        data[i]=stream_w4(src);
    }
    if (threadIdx.x<meta) {
        const auto* src=e.s2+16*(slab*meta+threadIdx.x);
        scales[threadIdx.x]=stream_w4(src);
    }
    __syncthreads();
    int r=threadIdx.x/32;
    for (;r<n;r+=Warps) {
        int one[1]={slots[r]};
        project_w2_cells(data,scales,x,one,16*slab,result);
    }
}

template<int Frags> struct W4Stage {
    PackedA a[Frags];
};

template<int K,int Frags>
__device__ __forceinline__ void load_stage(W4Stage<Frags>& stage,const uint8_t* w,
                                           const uint8_t* sw,int row,int block,bool packed) {
    #pragma unroll
    for (int i=0;i<Frags;++i)
        stage.a[i]=load_w4<K>(w,sw,row+i*16,block,packed);
}

// SM120a admits E2M1 x E4M3 on m16n8k32. A 64-deep step shares one packed
// 128 bits per fragment across two QMMAs. Switching the PTX operand
// shape to m16n8k64 would require E2M1 activations as well as E2M1 weights.
template<int K,int Frags,bool Two,bool Independent=false>
__device__ __forceinline__ void consume_stage(float4 (&acc)[Frags*(Two?2:1)],
                                              const W4Stage<Frags>& stage,Hbm5Mx8 x,
                                              int row,int next,int block) {
    #pragma unroll
    for (int h=0;h<2;++h) {
        const BFrag b=load_mx_b(x,K,row,block*2+h);
        BFrag other{};
        if constexpr (Two) if (next>=0) other=load_mx_b(x,K,next,block*2+h);
        #pragma unroll
        for (int i=0;i<Frags;++i) {
            const AFrag a=h ? unpack_w4<1,K>(stage.a[i]) : unpack_w4<0,K>(stage.a[i]);
            // A fresh native K32 dot is appended to the stripe in FP32.
            // Isolate the decode schedule from physical prefill.
            if constexpr (K==latent_dim && !Independent) {
                mx_mma<true>(acc[i],a,b);
                if constexpr (Two) if (next>=0) mx_mma<true>(acc[i+Frags],a,other);
            } else {
                mx_product<true>(acc[i],a,b);
                if constexpr (Two) if (next>=0) mx_product<true>(acc[i+Frags],a,other);
            }
        }
    }
}

template<bool W1>
__device__ __forceinline__ void expert_out(const float4* acc,Slot slot,int col,
                                           uint8_t* hidden,uint8_t* sh,bf* projected) {
    if constexpr (W1) {
        emit_activation<true>(acc[0].x,acc[0].z,acc[1].x,acc[1].z,
                              slot.out0,hidden_dim,col,hidden,sh);
        emit_activation<true>(acc[0].y,acc[0].w,acc[1].y,acc[1].w,
                              slot.out1,hidden_dim,col,hidden,sh);
    } else {
        const int g=(threadIdx.x&31)>>2;
        if (slot.out0>=0) {
            const size_t i=size_t(slot.out0)*latent_dim+col+g;
            projected[i]=bf16(acc[0].x); projected[i+8]=bf16(acc[0].z);
        }
        if (slot.out1>=0) {
            const size_t i=size_t(slot.out1)*latent_dim+col+g;
            projected[i]=bf16(acc[0].y); projected[i+8]=bf16(acc[0].w);
        }
    }
}

// Pipeline two consecutive K=64 blocks. Each group contains up to 16 real
// routes. A second N=8 fragment, when present, reuses every loaded W1/W2
// weight in registers. Padding routes are never written.
template<bool W1,int Split,bool Two,bool packed,bool Independent=false>
__global__ void expert_kernel(const Hbm5Expert* table,const int32_t* ids,Groups groups,
                              int rows,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,
                              bf* projected,bool decode_order) {
    constexpr int n=W1 ? hidden_dim : latent_dim;
    constexpr int k=W1 ? latent_dim : hidden_dim;
    constexpr int frags=W1 ? 2 : 1;
    constexpr int tiles_per_group=n/(16*frags);
    static_assert(k%(64*Split)==0);
    const unsigned tile=tile_id<Split>();
    const unsigned group=tile/tiles_per_group;
    unsigned output_tile=tile%tiles_per_group;
    const int count=rows==1 ? top : groups.counts[experts];
    if (group>=unsigned(count)) return;
    int expert,group_length=1;
    const int* route_slots=nullptr;
    Slot slot,other{-1,-1,-1};
    if (rows==1) {
        expert=ids[group];
        if (expert<0) return;
        slot={int(group),(threadIdx.x&3)==0 ? int(group) : -1,-1};
    } else {
        const int2 task=groups.tiles[group];
        expert=task.x;
        const int total=groups.counts[expert];
        int start=task.y;
        if constexpr (Two && packed) {
            // Transpose the output-tile and 16-token group numbers for
            // high fanout. Adjacent warps now request the same weight
            // slab while producing disjoint token slots. The permutation
            // uses the original group starts, independent of CTA order.
            if (total>group_width) {
                const unsigned n=(total+group_width-1)/group_width;
                const unsigned linear=unsigned(start/group_width)*tiles_per_group+output_tile;
                output_tile=linear/n;
                start=int((linear-output_tile*n)*group_width);
            }
        }
        const auto* slots=groups.slots+size_t(expert)*rows+start;
        const int length=total-start;
        group_length=length;
        route_slots=slots;
        slot=resolve_slot(slots,length);
        if constexpr (Two) if (length>8) other=resolve_slot(slots+8,length-8);
    }
    const int col=output_tile*16*frags;
    const int g=(threadIdx.x&31)>>2;
    const int row=W1 ? slot.in/top : slot.in;
    const int next=other.in<0 ? -1 : W1 ? other.in/top : other.in;
    const Hbm5Expert e=table[expert];
    const auto* w=W1 ? e.w1 : e.w2;
    const auto* sw=W1 ? e.s1 : e.s2;
    if constexpr (!W1 && Split==1) {
        if constexpr (!Two) {
            if (decode_order && group_length>2) {
                verify_w2<8>(w,sw,x,route_slots,group_length,col,packed,projected);
                return;
            }
        }
        if (group_length<=2) {
            const int first=rows==1 ? int(group):route_slots[0];
            if (group_length==1)
                expert_small_w2<false>(w,sw,x,first,-1,col,packed,decode_order,projected);
            else
                expert_small_w2<true>(w,sw,x,first,route_slots[1],col,packed,decode_order,projected);
            return;
        }
    }
    float4 acc[frags*(Two?2:1)]={};
    W4Stage<frags> cur;
    const int start=k_start<Split>();
    load_stage<k>(cur,w,sw,col+g,start,packed);
    #pragma unroll 2
    for (int j=1;j<k/(64*Split);++j) {
        W4Stage<frags> ahead;
        load_stage<k>(ahead,w,sw,col+g,start+j*Split,packed);
        consume_stage<k,frags,Two,Independent>(acc,cur,x,row,next,start+(j-1)*Split);
        cur=ahead;
    }
    consume_stage<k,frags,Two,Independent>(acc,cur,x,row,next,start+k/64-Split);
    if (!finish_k<Split>(acc)) return;
    expert_out<W1>(acc,slot,col,hidden,sh,projected);
    if constexpr (Two) if (next>=0)
        expert_out<W1>(acc+frags,other,col,hidden,sh,projected);
}

#include "sm120_physical_routed.cuh"
#include "sm120_long_routed.cuh"

namespace routed_n8 {
__device__ __forceinline__ unsigned save(float,float,float,float,int,int,uint8_t*,uint8_t*);
}
// The W1 activation writer already owns the four values needed by
// one W2 lane group. Keep that quartet together in the private buffer.
// Consecutive K32 groups form packs of 1, 2 or 4 words. E4M3 and scale
// encoding and the total number of bytes per route are unchanged.
template<int Pack>
__device__ __forceinline__ unsigned save_lane(float a,float b,float c,float d,int slot,int col,
                                          uint8_t* data,uint8_t* scale) {
    static_assert(Pack==1 || Pack==2 || Pack==4 || Pack==8);
    // Pack 8 denotes the per-K64 transpose used by the n8 consumer.
    if constexpr(Pack==8)return routed_n8::save(a,b,c,d,slot,col,data,scale);
    const int g=(threadIdx.x&31)>>2;
    a=activate<true>(a);b=activate<true>(b);c=activate<true>(c);d=activate<true>(d);
    float peak=fmaxf(fmaxf(a,b),fmaxf(c,d));
    #pragma unroll
    for (int offset=16;offset>=4;offset>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,offset));
    if (slot<0) return 0u;
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    const unsigned ab=e4m3x2(a*inv,b*inv),cd=e4m3x2(c*inv,d*inv);
    const size_t k32=size_t(slot)*(hidden_dim/32)+col/32;
    const size_t dst=(k32/Pack*8+g)*Pack+k32%Pack;
    reinterpret_cast<unsigned*>(data)[dst]=ab|(cd<<16);
    if (!g) scale[k32]=uint8_t(e);
    return ab|(cd<<16);
}

template<int Pack>
__device__ __forceinline__ void save_w1(const float4* v,Slot slot,int col,uint8_t* x,uint8_t* sx) {
    save_lane<Pack>(v[0].x,v[0].z,v[1].x,v[1].z,slot.out0,col,x,sx);
    save_lane<Pack>(v[0].y,v[0].w,v[1].y,v[1].w,slot.out1,col,x,sx);
}

template<int Byte>
__device__ __forceinline__ void lane_stripe(StripedW2& sum,unsigned values,unsigned scales,
                                            PackedA a,unsigned lo,unsigned hi) {
    const auto w=unpack_w4<Byte,hidden_dim>(a);
    partial_stripe<Byte>(sum.tile[0],w,__byte_perm(values,0,lo),__byte_perm(values,0,lo|0x2222u),
                         a.scales,scales);
    partial_stripe<Byte>(sum.tile[1],w,__byte_perm(values,0,hi),__byte_perm(values,0,hi|0x2222u),
                         a.scales,scales);
}

__device__ __forceinline__ unsigned extent4(const uint8_t* addr,unsigned flag) {
    unsigned v=0;
    asm volatile(
        "{ .reg .b64 pol; .reg .pred enabled;\n"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
        "setp.ne.u32 enabled, %2, 0;\n"
        "@enabled ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], pol;\n}"
        : "+r"(v) : "l"(addr),"r"(flag));
    return v;
}

// A flag covers exactly one 32-byte sector, shared by eight lanes.
// A suppressed load contributes an all-zero operand to the same QMMA.
__device__ __forceinline__ PackedA channel_word(Hbm5Expert e,int tile,unsigned flags) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const uint8_t* a=e.w2+size_t(tile)*512+(p*8+g)*4;
    const unsigned sf=reinterpret_cast<const uint16_t*>(e.s2)[tile*16+2*g+(p&1)];
    const unsigned select=flags>>p;
    return {make_uint4(extent4(a,select&1u),extent4(a+128,select&0x10u),
                       extent4(a+256,select&0x100u),extent4(a+384,select&0x1000u)),sf};
}
// A producer warp transposes one 512-byte weight tile once. Grouped
// consumers read one aligned uint4 per lane from shared memory.
__device__ __forceinline__ void stage_columns(Hbm5Expert e,int slab,uint4* data) {
    constexpr int words=hidden_dim/2;
    const auto* src=reinterpret_cast<const uint4*>(e.w2)+size_t(slab)*words;
    #pragma unroll 2
    for(int i=threadIdx.x;i<words;i+=blockDim.x)
        data[i]=get_columns<true>(src+(i&~31),threadIdx.x&31);
}

template<bool Shared,bool Staged>
__device__ __forceinline__ PackedA lane_word(Hbm5Expert e,int col,int j,unsigned bits,
                                             const uint4* data,const uint4* sf) {
    if constexpr (Shared) return slab_word<hidden_dim,!Staged>(data,sf,0,j);
    if constexpr (Staged) {
        const unsigned flags=__shfl_sync(full,bits,j/2)>>((j&1)*16);
        return channel_word(e,(col/16)*(hidden_dim/64)+j,flags);
    }
    return load_w4<hidden_dim>(e.w2,e.s2,col,j,true);
}
template<int Pack,int N,bool Shared=false,bool Compact=false,bool Staged=false>
__device__ __forceinline__ void lane_dot(Hbm5Expert e,Hbm5Mx8 x,const int (&slot)[N],int col,
                                          bf* out,const uint4* data=nullptr,const uint4* sf=nullptr,
                                          const uint8_t* mask=nullptr) {
    constexpr int k=hidden_dim;
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3;
    const unsigned shift=4*(g&3);
    const unsigned lo=p==g/4 ? 0x4444u^(4u<<shift):0x4444u;
    const unsigned hi=p==2+g/4 ? 0x4444u^(5u<<shift):0x4444u;
    StripedW2 sum[N]={};
    constexpr int step=Pack==4 ? 2:1;
    const unsigned bits=Staged && !Shared ? reinterpret_cast<const unsigned*>(mask)[threadIdx.x&31]:0u;
    constexpr int depth=Compact && N>=2 ? 1:2;
    #pragma unroll depth
    for (int j=0;j<k/64;j+=step) {
        const auto a=lane_word<Shared,Staged>(e,col,j,bits,data,sf);
        PackedA b;
        if constexpr (Pack==4) b=lane_word<Shared,Staged>(e,col,j+1,bits,data,sf);
        #pragma unroll
        for (int i=0;i<N;++i) {
            const size_t pair=size_t(slot[i])*(k/64)+j;
            if constexpr (Pack==4) {
                const auto v=reinterpret_cast<const uint4*>(x.data)[pair/2*8+g];
                const unsigned sx=reinterpret_cast<const unsigned*>(x.scale)[pair/2];
                lane_stripe<0>(sum[i],v.x,sx,a,lo,hi);
                lane_stripe<1>(sum[i],v.y,sx,a,lo,hi);
                lane_stripe<0>(sum[i],v.z,sx>>16,b,lo,hi);
                lane_stripe<1>(sum[i],v.w,sx>>16,b,lo,hi);
            } else {
                const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[pair];
                uint2 v;
                if constexpr (Pack==2) v=reinterpret_cast<const uint2*>(x.data)[pair*8+g];
                else {
                    const auto* base=reinterpret_cast<const unsigned*>(x.data)+pair*16+g;
                    v=make_uint2(base[0],base[8]);
                }
                lane_stripe<0>(sum[i],v.x,sx,a,lo,hi);
                lane_stripe<1>(sum[i],v.y,sx,a,lo,hi);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        float2 v[1]={sum[i].finish(true)};
        ordered_output<false>(v,p ? -1:slot[i],col,nullptr,nullptr,out);
    }
}

template<int Pack,bool Staged=false>
__global__ void lane_direct(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,bf* out,const uint8_t* mask=nullptr) {
    constexpr int tiles=latent_dim/16;
    const int task=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int rank=task/tiles,col=task%tiles*16;
    if (rank>=groups.counts[experts]) return;
    const int idx=groups.tiles[rank].x,n=groups.counts[idx];
    if (n>4) return;
    const auto* bits=Staged ? mask+rank*(hidden_dim/32):nullptr;
    const auto e=table[idx];
    const auto* slots=groups.slots+size_t(idx)*rows;
    if (n==4) {
        int z[4]={slots[0],slots[1],slots[2],slots[3]};
        lane_dot<Pack,4,false,false,Staged>(e,x,z,col,out,nullptr,nullptr,bits);
    } else if (n==3) {
        int z[3]={slots[0],slots[1],slots[2]};
        lane_dot<Pack,3,false,false,Staged>(e,x,z,col,out,nullptr,nullptr,bits);
    } else if (n==2) {
        int z[2]={slots[0],slots[1]};
        lane_dot<Pack,2,false,false,Staged>(e,x,z,col,out,nullptr,nullptr,bits);
    } else {
        int z[1]={slots[0]};
        lane_dot<Pack,1,false,false,Staged>(e,x,z,col,out,nullptr,nullptr,bits);
    }
}
template<int Pack,int Policy>
__global__ void lane_grouped(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,bf* out) {
    constexpr int tiles=latent_dim/16,words=hidden_dim/2,meta=hidden_dim/32;
    constexpr int warps=8;
    const int group=blockIdx.x/tiles,slab=blockIdx.x%tiles;
    if (group>=groups.counts[experts+2]) return;
    const int idx=groups.tiles[group].x,n=groups.counts[idx];
    if(n<=4) return;
    const auto e=table[idx];
    const auto* slots=groups.slots+size_t(idx)*rows;
    if constexpr (Policy==2) {
        for (int i=2*(threadIdx.x/32);i<n;i+=2*warps) {
            if (i+1<n) {
                int z[2]={slots[i],slots[i+1]};lane_dot<Pack,2>(e,x,z,16*slab,out);
            } else {
                int z[1]={slots[i]};lane_dot<Pack,1>(e,x,z,16*slab,out);
            }
        }
    } else {
        __shared__ uint4 data[words],scales[meta];
        #pragma unroll
        for (int i=threadIdx.x;i<words;i+=warps*32)
            data[i]=stream_w4(e.w2+(slab*words+i)*16);
        if(threadIdx.x<meta) scales[threadIdx.x]=stream_w4(e.s2+(slab*meta+threadIdx.x)*16);
        __syncthreads();
        int i=threadIdx.x/32;
        if constexpr (Policy==1) {
            for (;i+warps<n;i+=2*warps) {
                int z[2]={slots[i],slots[i+warps]};
                lane_dot<Pack,2,true>(e,x,z,16*slab,out,data,scales);
            }
        }
        for (;i<n;i+=warps) {
            int z[1]={slots[i]};lane_dot<Pack,1,true>(e,x,z,16*slab,out,data,scales);
        }
    }
}
template<int Pack,int Policy=0>
cudaError_t packed_lanes_w2(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    const int direct=std::min(rows*top,experts)*(latent_dim/16);
    const int grouped=std::min(rows*top/3,experts)*(latent_dim/16);
    const Hbm5Mx8 x{a.hidden,a.sh};
    lane_direct<Pack><<<direct/2,64,0,s>>>(table,a.groups,rows,x,a.projected);
    if (const auto err=cudaGetLastError();err!=cudaSuccess) return err;
    lane_grouped<Pack,Policy><<<grouped,256,0,s>>>(table,a.groups,rows,x,a.projected);
    return cudaGetLastError();
}

// K128 single scale register per lane. Each pair of original K64 weight
// scale words becomes four adjacent UE8M0 bytes in the CTA-private tile.
__device__ __forceinline__ void pack_scale_pairs(uint4* sx,const uint8_t* sf) {
    const int id=threadIdx.x;
    if (id>=hidden_dim/64) return;
    const int i=id*2-(id&1);
    const uint4 a=stream_w4(sf+i*16),b=stream_w4(sf+(i+2)*16);
    sx[id*2]=make_uint4(__byte_perm(a.x,b.x,0x5410),__byte_perm(a.x,b.x,0x7632),
                        __byte_perm(a.y,b.y,0x5410),__byte_perm(a.y,b.y,0x7632));
    sx[id*2+1]=make_uint4(__byte_perm(a.z,b.z,0x5410),__byte_perm(a.z,b.z,0x7632),
                          __byte_perm(a.w,b.w,0x5410),__byte_perm(a.w,b.w,0x7632));
}

template<int Byte>
__device__ __forceinline__ void scale_stripe(StripedW2& sum,unsigned v,unsigned sx,PackedA a,unsigned lo,unsigned hi) {
    auto w=unpack_w4<Byte&1,hidden_dim>(a);
    partial_stripe<Byte>(sum.tile[0],w,__byte_perm(v,0,lo),__byte_perm(v,0,lo|0x2222u),a.scales,sx);
    partial_stripe<Byte>(sum.tile[1],w,__byte_perm(v,0,hi),__byte_perm(v,0,hi|0x2222u),a.scales,sx);
}

template<int Pack,int N,bool Pairs,int Unroll>
__device__ __forceinline__ void warp_dot(Hbm5Mx8 x,const int (&slot)[N],int col,bf* out,
                                           const uint4* data,const uint4* sf) {
    constexpr int k=hidden_dim;
    static_assert(Pack==4 && Pairs);
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned shift=4*(g&3);
    const unsigned lo=p==g/4 ? 0x4444u^(4u<<shift):0x4444u;
    const unsigned hi=p==2+g/4 ? 0x4444u^(5u<<shift):0x4444u;
    StripedW2 sum[N]={};
    #pragma unroll Unroll
    for (int j=0;j<k/64;j+=2) {
        PackedA a,b;
        {
            const auto w=reinterpret_cast<const unsigned*>(sf)[j*8+g*2+(p&1)];
            a={data[j*32+lane],w};b={data[j*32+32+lane],w};
        }
        #pragma unroll
        for (int i=0;i<N;++i) {
            const size_t pair=size_t(slot[i])*(k/64)+j;
            {
                unsigned sx=reinterpret_cast<const unsigned*>(x.scale)[pair/2];
                const uint4 v=reinterpret_cast<const uint4*>(x.data)[pair/2*8+g];
                scale_stripe<0>(sum[i],v.x,sx,a,lo,hi);
                scale_stripe<1>(sum[i],v.y,sx,a,lo,hi);
                scale_stripe<2>(sum[i],v.z,sx,b,lo,hi);
                scale_stripe<3>(sum[i],v.w,sx,b,lo,hi);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        float2 v[1]={sum[i].finish(true)};
        ordered_output<false>(v,p ? -1:slot[i],col,nullptr,nullptr,out);
    }
}

template<int Pack,int Warps,int MinBlocks,bool Pairs,int Unroll>
__global__ void __launch_bounds__(Warps*32,MinBlocks)
warp_w2(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,bf* out) {
    constexpr int tiles=latent_dim/16,words=hidden_dim/2,meta=hidden_dim/32;
    const int group=blockIdx.x/tiles,slab=blockIdx.x%tiles;
    if (group>=groups.counts[experts+2]) return;
    const int idx=groups.tiles[group].x,n=groups.counts[idx];
    if (n<=4) return;
    const auto e=table[idx];const auto* slots=groups.slots+size_t(idx)*rows;
    __shared__ uint4 data[words],sf[meta];
    stage_columns(e,slab,data);
    pack_scale_pairs(sf,e.s2+slab*meta*16);
    __syncthreads();
    int i=threadIdx.x/32;
    for (;i<n;i+=Warps) {
        int z[1]={slots[i]};
        warp_dot<Pack,1,Pairs,Unroll>(x,z,16*slab,out,data,sf);
    }
}

template<int Pack,int Warps,bool Pairs,int Unroll>
cudaError_t warp_lanes(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    const int direct=std::min(rows*top,experts)*(latent_dim/16);
    const int grouped=std::min(rows*top/3,experts)*(latent_dim/16);
    const Hbm5Mx8 x{a.hidden,a.sh};
    lane_direct<Pack,true><<<direct/2,64,0,s>>>(table,a.groups,rows,x,a.projected,
                                                   reinterpret_cast<const uint8_t*>(a.normalized));
    if (const auto err=cudaGetLastError();err!=cudaSuccess) return err;
    warp_w2<Pack,Warps,2,Pairs,Unroll><<<grouped,Warps*32,0,s>>>(table,a.groups,rows,x,a.projected);
    return cudaGetLastError();
}

// A high rank (n>4) consumes one 16-output W2 slab cooperatively.
// Small ranks consume consecutive slabs, one warp per slab. Both paths
// read all 4096 terms from one instance of the compressed expert weight.
template<int Pack,int Warps>
__global__ void __launch_bounds__(Warps*32,2) compact_kernel(
      const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,bf* out,const uint8_t* mask) {
    constexpr int tiles=latent_dim/16,words=hidden_dim/2,meta=hidden_dim/32;
    static_assert(tiles%Warps==0);
    const int high=groups.counts[experts+2],active=groups.counts[experts];
    const int boundary=high*tiles;
    const int end=boundary+(active-high)*(tiles/Warps);
    const int warp=threadIdx.x>>5;
    for (int c=blockIdx.x;c<end;c+=gridDim.x) {
        const bool big=c<boundary;
        const int id=big ? c:boundary+(c-boundary)*Warps+warp;
        const int idx=groups.tiles[id/tiles].x;
        const auto* bits=mask+(id/tiles)*meta;
        const int n=groups.counts[idx];
        const auto* slots=groups.slots+size_t(idx)*rows;
        const auto e=table[idx];const int slab=id%tiles,col=slab*16;
        if (big) {
            __shared__ uint4 data[words],scales[meta];
            stage_columns(e,slab,data);
            if(threadIdx.x<meta) scales[threadIdx.x]=stream_w4(e.s2+(slab*meta+threadIdx.x)*16);
            __syncthreads();
            int i=warp;
            for (;i+Warps<n;i+=2*Warps) {
                int z[2]={slots[i],slots[i+Warps]};
                lane_dot<Pack,2,true,false,true>(e,x,z,col,out,data,scales);
            }
            for (;i<n;i+=Warps) {
                int z[1]={slots[i]};lane_dot<Pack,1,true,false,true>(e,x,z,col,out,data,scales);
            }
            __syncthreads();
        } else if (n==4) {
            int z[4]={slots[0],slots[1],slots[2],slots[3]};
            lane_dot<Pack,4,false,true,true>(e,x,z,col,out,nullptr,nullptr,bits);
        } else if (n==3) {
            int z[3]={slots[0],slots[1],slots[2]};
            lane_dot<Pack,3,false,true,true>(e,x,z,col,out,nullptr,nullptr,bits);
        } else if (n==2) {
            int z[2]={slots[0],slots[1]};
            lane_dot<Pack,2,false,true,true>(e,x,z,col,out,nullptr,nullptr,bits);
        } else {
            int z[1]={slots[0]};
            lane_dot<Pack,1,false,true,true>(e,x,z,col,out,nullptr,nullptr,bits);
        }
    }
}

template<int Pack,int Warps=8>
cudaError_t compact_w2(const Hbm5Expert* t,const Layout& a,int rows,cudaStream_t s,int grid=4096) {
    compact_kernel<Pack,Warps><<<grid,Warps*32,0,s>>>(t,a.groups,rows,{a.hidden,a.sh},a.projected,
                                                    reinterpret_cast<const uint8_t*>(a.normalized));
    return cudaGetLastError();
}

// Four real decode tokens. The router produces a unique expert list.
// Each 32-channel W1 slab owns all the source rows for one expert.
// Preserve the original fresh K32 product sequence and lane-major
// W1 result layout, with four neighboring K32 words per vector.
// Use the post-quantization, nonnegative E4M3 bytes. One warp owns all
// slots for an expert and produces a union bitmap for its 32-value cell.
// No later route can contribute a nonzero value to a skipped column.
__device__ __forceinline__ void save_extent(const float4* v,Slot s,int col,uint8_t* x,
                                           uint8_t* sx,uint8_t* presence) {
    const auto a=save_lane<4>(v[0].x,v[0].z,v[1].x,v[1].z,s.out0,col,x,sx);
    const auto b=save_lane<4>(v[0].y,v[0].w,v[1].y,v[1].w,s.out1,col,x,sx);
    unsigned bits=0;
    #pragma unroll
    for (int i=0;i<4;i++) {
        unsigned pred=__ballot_sync(full,(a|b)&(255u<<(8*i)));
        bits|=(unsigned((pred&65535u)!=0)+2*unsigned((pred>>16)!=0))<<(2*i);
    }
    if (!(threadIdx.x&31)) presence[col/32]=uint8_t(bits);
}

__global__ void marked_input(const Hbm5Expert* table,Groups groups,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,uint8_t* presence) {
    constexpr int k=latent_dim,slabs=hidden_dim/32;
    const int lane=threadIdx.x&31,tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int rank=tile/slabs,slab=tile%slabs;
    if (rank>=groups.counts[experts]) return;
    const int idx=groups.tiles[rank].x,n=groups.counts[idx];
    const auto slot=resolve_slot(groups.slots+idx*4,n);
    const int row=slot.in/top,col=slab*32+(lane>>2);
    const auto e=table[idx];
    W4Stage<2> cur;
    float4 sum[2]={};
    load_stage<k>(cur,e.w1,e.s1,col,0,true);
    #pragma unroll 2
    for (int j=1;j<k/64;++j) {
        W4Stage<2> ahead;
        load_stage<k>(ahead,e.w1,e.s1,col,j,true);
        consume_stage<k,2,false,true>(sum,cur,x,row,-1,j-1);
        cur=ahead;
    }
    consume_stage<k,2,false,true>(sum,cur,x,row,-1,k/64-1);
    save_extent(sum,slot,slab*32,hidden,sh,presence+rank*(hidden_dim/32));
}

// One load per lane brings the entire 128 B bitmap into the warp.
// A later SHFL selects all 32 mask bits for the two upcoming K64 pairs.
template<bool Skip>
__device__ __forceinline__ PackedA channel_word(Hbm5Expert e,int tile,unsigned flags) {
    if constexpr (Skip) return channel_word(e,tile,flags);
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int t=p*8+g;
    const uint8_t* src=e.w2+size_t(tile)*512+t*4;
    const unsigned sf=reinterpret_cast<const uint16_t*>(e.s2)[tile*16+2*g+(p&1)];
    return {make_uint4(unmasked_word(src),unmasked_word(src+128),
                       unmasked_word(src+256),unmasked_word(src+384)),sf};
}
// One load per lane brings the entire 128 B bitmap into the warp.
// A later SHFL selects all 32 mask bits for the two upcoming K64 pairs.
template<int N,bool Octet=false,bool Shared=false>
__device__ __forceinline__ void stream_group(Hbm5Expert e,Hbm5Mx8 x,const int (&slot)[N],int col,
                                             bf* out,const uint8_t* presence,
                                             const uint4* data=nullptr,const uint4* sf=nullptr) {
    constexpr int k=hidden_dim;
    constexpr bool skip=!Shared && (!Octet || N<=2);
    constexpr int steps=Octet || N<3 ? 2:4;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned bits=skip ? reinterpret_cast<const unsigned*>(presence)[lane]:0u;
    const unsigned shift=4*(g&3);
    const unsigned lo=p==g/4 ? 0x4444u^(4u<<shift):0x4444u;
    const unsigned hi=p==2+g/4 ? 0x4444u^(5u<<shift):0x4444u;
    StripedW2 sum[N]={};
    #pragma unroll steps
    for (int j=0;j<k/64;j+=2) {
        const int tile=(col/16)*(k/64)+j;
        const unsigned flags=skip ? __shfl_sync(full,bits,j/2) : 0xffffffffu;
        const auto a=Shared ? slab_word<k>(data,sf,0,j) : channel_word<skip>(e,tile,flags);
        const auto b=Shared ? slab_word<k>(data,sf,0,j+1) : channel_word<skip>(e,tile+1,flags>>16);
        #pragma unroll
        for (int i=0;i<N;++i) {
            const size_t pair=size_t(slot[i])*(k/64)+j;
            const auto v=reinterpret_cast<const uint4*>(x.data)[pair/2*8+g];
            const unsigned sx=reinterpret_cast<const unsigned*>(x.scale)[pair/2];
            lane_stripe<0>(sum[i],v.x,sx,a,lo,hi);
            lane_stripe<1>(sum[i],v.y,sx,a,lo,hi);
            lane_stripe<0>(sum[i],v.z,sx>>16,b,lo,hi);
            lane_stripe<1>(sum[i],v.w,sx>>16,b,lo,hi);
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        float2 v[1]={sum[i].finish(true)};
        ordered_output<false>(v,p ? -1:slot[i],col,nullptr,nullptr,out);
    }
}
__global__ void stream_w2(const Hbm5Expert* table,Groups groups,Hbm5Mx8 x,bf* out,EarlyProjection op,const uint8_t* presence) {
    constexpr int slabs=latent_dim/16;
    const int task=shared_or_route<1>(op,(blockIdx.x*blockDim.x+threadIdx.x)/32,4*top*slabs);
    if (task<0) return;
    const int rank=task/slabs,col=task%slabs*16;
    if (rank>=groups.counts[experts]) return;
    const int idx=groups.tiles[rank].x,n=groups.counts[idx];
    const auto* slots=groups.slots+idx*4;
    const auto e=table[idx];
    if (n==4) {
        int z[4]={slots[0],slots[1],slots[2],slots[3]};
        stream_group<4>(e,x,z,col,out,presence+rank*(hidden_dim/32));
    } else if (n==3) {
        int z[3]={slots[0],slots[1],slots[2]};
        stream_group<3>(e,x,z,col,out,presence+rank*(hidden_dim/32));
    } else if (n==2) {
        int z[2]={slots[0],slots[1]};
        stream_group<2>(e,x,z,col,out,presence+rank*(hidden_dim/32));
    } else {
        int z[1]={slots[0]};
        stream_group<1>(e,x,z,col,out,presence+rank*(hidden_dim/32));
    }
}



// T8 shares the same W1 fragment across all routes for the slab.
// For T8 only one- and two-slot experts test a sector mask. The
// remaining ranks issue full coalesced loads, once per output slab.
__global__ void __launch_bounds__(128,2) octet_sectors(const Hbm5Expert* table,Groups groups,
                            Hbm5Mx8 x,bf* out,const uint8_t* presence) {
    constexpr int tiles=latent_dim/16,words=hidden_dim/2,meta=hidden_dim/32;
    const int high=groups.counts[experts+2],active=groups.counts[experts];
    const int boundary=high*tiles;
    const int end=boundary+(active-high)*(tiles/4);
    const int warp=threadIdx.x>>5;
    for(int c=blockIdx.x;c<end;c+=gridDim.x) {
        const bool big=c<boundary;
        const int id=big?c:boundary+(c-boundary)*4+warp;
        const int rank=id/tiles,idx=groups.tiles[rank].x;
        const int n=groups.counts[idx];
        const auto* slots=groups.slots+idx*8;
        const auto e=table[idx];const int slab=id%tiles,col=slab*16;
        const auto* bitmap=presence+rank*(hidden_dim/32);
        if(big) {
            __shared__ uint4 data[words],scales[meta];
            #pragma unroll
            for(int i=threadIdx.x;i<words;i+=128)
                data[i]=stream_w4(e.w2+(slab*words+i)*16);
            scales[threadIdx.x]=stream_w4(e.s2+(slab*meta+threadIdx.x)*16);
            __syncthreads();
            if(warp+4<n) {
                int z[2]={slots[warp],slots[warp+4]};
                stream_group<2,true,true>(e,x,z,col,out,bitmap,data,scales);
            } else {
                int z[1]={slots[warp]};
                stream_group<1,true,true>(e,x,z,col,out,bitmap,data,scales);
            }
            __syncthreads();
        } else if(n==4) {
            int z[4]={slots[0],slots[1],slots[2],slots[3]};
            stream_group<4,true>(e,x,z,col,out,bitmap);
        } else if(n==3) {
            int z[3]={slots[0],slots[1],slots[2]};
            stream_group<3,true>(e,x,z,col,out,bitmap);
        } else if(n==2) {
            int z[2]={slots[0],slots[1]};
            stream_group<2,true>(e,x,z,col,out,bitmap);
        } else {
            int z[1]={slots[0]};
            stream_group<1,true>(e,x,z,col,out,bitmap);
        }
    }
}

#include "sm120_short_shared.cuh"

template<int Warps>
__global__ void eight_panel(const Hbm5Expert* table,Groups groups,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,EarlyProjection op,uint8_t* presence) {
    constexpr int k=latent_dim,slabs=hidden_dim/32;
    const int lane=threadIdx.x&31;
    static_assert(hidden_dim==4096 && width==3072);
    if(blockIdx.x<width/16) {
        mxwide::Call c{op.input,op.weight,op.dst,nullptr,8,width,24.f*0x1p-24f};
        if(!table && op.weight.scale==op.weight.data+4096*3072/2)
            compact4::project<4096,false>(op.input,op.weight,op.dst,nullptr,8,width,blockIdx.x,0);
        else short_shared::complete<Warps,8>(c,blockIdx.x);
        return;
    }
    const int tile=(blockIdx.x-width/16)*Warps+threadIdx.x/32;
    const int rank=tile/slabs,slab=tile%slabs;
    if (rank>=groups.counts[experts]) return;
    const int idx=groups.tiles[rank].x,n=groups.counts[idx];
    const auto slot=resolve_slot(groups.slots+idx*8,n);
    const int row=slot.in/top,col=slab*32+(lane>>2);
    const auto e=table[idx];
    W4Stage<2> cur;
    float4 sum[2]={};
    load_stage<k>(cur,e.w1,e.s1,col,0,true);
    #pragma unroll 2
    for (int j=1;j<k/64;++j) {
        W4Stage<2> ahead;
        load_stage<k>(ahead,e.w1,e.s1,col,j,true);
        consume_stage<k,2,false,true>(sum,cur,x,row,-1,j-1);
        cur=ahead;
    }
    consume_stage<k,2,false,true>(sum,cur,x,row,-1,k/64-1);
    save_extent(sum,slot,slab*32,hidden,sh,presence+rank*(hidden_dim/32));
}

template<bool Retain=false>
__global__ void eight_bitmap(const Hbm5Expert* table,Groups groups,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,EarlyProjection op,uint8_t* presence) {
    constexpr int k=latent_dim,slabs=hidden_dim/32;
    const int lane=threadIdx.x&31;
    const int task=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int tile=op.before ? shared_or_route<1>(op,task,0):task;
    if (tile<0) return;
    const int rank=tile/slabs,slab=tile%slabs;
    if (rank>=groups.counts[experts]) return;
    const int idx=groups.tiles[rank].x,n=groups.counts[idx];
    const auto slot=resolve_slot(groups.slots+idx*8,n);
    const int row=slot.in/top,col=slab*32+(lane>>2);
    const auto e=table[idx];
    W4Stage<2> cur;
    float4 sum[2]={};
    auto load=[&](W4Stage<2>& dst,int j) {
        if constexpr (Retain) {
            #pragma unroll
            for (int i=0;i<2;++i) {
                const int tile=((col>>4)+i)*(k/64)+j;
                dst.a[i]={retain_w4(e.w1+tile*512+lane*16),
                          reinterpret_cast<const uint16_t*>(e.s1)[tile*16+(lane>>2)*2+(lane&1)]};
            }
        } else load_stage<k>(dst,e.w1,e.s1,col,j,true);
    };
    load(cur,0);
    #pragma unroll 2
    for (int j=1;j<k/64;++j) {
        W4Stage<2> ahead;
        load(ahead,j);
        consume_stage<k,2,false,true>(sum,cur,x,row,-1,j-1);
        cur=ahead;
    }
    consume_stage<k,2,false,true>(sum,cur,x,row,-1,k/64-1);
    save_extent(sum,slot,slab*32,hidden,sh,presence+rank*(hidden_dim/32));
}

// One CTA covers a high-fanout slab or four independent short slabs.
// Both work types share a single bounded grid. All routes of a given
// (expert,32-channel W1 slab) reuse the same global load.
template<bool High,int Pack>
__device__ __forceinline__ void merged_w1_tile(Hbm5Expert weight,const int* list,int n,int slab,
                                              Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh) {
    constexpr int k=latent_dim,words=k,meta=k/16;
    __shared__ uint4 data[words],scales[meta];
    if constexpr (High) {
        #pragma unroll
        for(int i=threadIdx.x;i<words;i+=128)
            data[i]=stream_w4(weight.w1+(slab*words+i)*16);
        if(threadIdx.x<meta) scales[threadIdx.x]=stream_w4(weight.s1+(slab*meta+threadIdx.x)*16);
        __syncthreads();
    }
    const int warp=threadIdx.x/32;
    constexpr int advance=4*group_width;
    for (int base=High ? group_width*warp:0;base<n;base+=advance) {
        const int count=n-base;
        const int* slots=list+base;
        const Slot first=resolve_slot(slots,count);
        Slot second{-1,-1,-1};
        if (count>8) second=resolve_slot(slots+8,count-8);
        const int row=first.in/top,next=second.in<0 ? -1:second.in/top;
        float4 acc[4]={};
        if constexpr (High) {
            #pragma unroll 2
            for(int j=0;j<k/64;++j) {
                W4Stage<2> pair;
                pair.a[0]=slab_word<k>(data,scales,0,j);
                pair.a[1]=slab_word<k>(data,scales,1,j);
                consume_stage<k,2,true,true>(acc,pair,x,row,next,j);
            }
        } else {
            W4Stage<2> cur;
            const int col=slab*32+((threadIdx.x&31)>>2);
            load_stage<k>(cur,weight.w1,weight.s1,col,0,true);
            #pragma unroll 2
            for(int j=1;j<k/64;++j) {
                W4Stage<2> ahead;
                load_stage<k>(ahead,weight.w1,weight.s1,col,j,true);
                consume_stage<k,2,true,true>(acc,cur,x,row,next,j-1);
                cur=ahead;
            }
            consume_stage<k,2,true,true>(acc,cur,x,row,next,k/64-1);
        }
        if constexpr (Pack) {
            save_w1<Pack>(acc,first,slab*32,hidden,sh);
            if (next>=0) save_w1<Pack>(acc+2,second,slab*32,hidden,sh);
        } else {
            expert_out<true>(acc,first,slab*32,hidden,sh,nullptr);
            if (next>=0) expert_out<true>(acc+2,second,slab*32,hidden,sh,nullptr);
        }
        if constexpr (!High) break;
    }
}
#include "sm120_shared_w2.cuh"
// A bit covers one contiguous four-feature group over the complete expert
// membership. A small warp processes at most 16 routes in two source sets.
template<int Pack>
__device__ __forceinline__ unsigned slot_word(const float4* val,Slot s,int col,
                                               uint8_t* hidden,uint8_t* sh) {
    const auto a=save_lane<Pack>(val[0].x,val[0].z,val[1].x,val[1].z,s.out0,col,hidden,sh);
    const auto b=save_lane<Pack>(val[0].y,val[0].w,val[1].y,val[1].w,s.out1,col,hidden,sh);
    return a|b;
}
__device__ __forceinline__ void bitmap_union(unsigned x,uint8_t* dst) {
    unsigned bits=0;
    #pragma unroll
    for (int i=0;i<4;++i) {
        const auto pred=__ballot_sync(full,x&(255u<<(8*i)));
        bits|=(unsigned((pred&65535u)!=0)+2*unsigned((pred>>16)!=0))<<(2*i);
    }
    if (!(threadIdx.x&31)) *dst=uint8_t(bits);
}

template<int Pack,bool Pair>
__device__ __forceinline__ void gather_tile(Hbm5Expert w,const int* list,int n,int slab,Hbm5Mx8 x,
        uint8_t* hidden,uint8_t* sh,uint8_t* mask) {
    constexpr int k=latent_dim;
    const int col=slab*32+((threadIdx.x&31)>>2);
    const Slot first=resolve_slot(list,n);
    Slot second{-1,-1,-1};
    if constexpr(Pair) if(n>8) second=resolve_slot(list+8,n-8);
    const int row=first.in/top,next=second.in<0 ? -1:second.in/top;
    float4 acc[Pair?4:2]={};
    W4Stage<2> cur;
    load_stage<k>(cur,w.w1,w.s1,col,0,true);
    #pragma unroll 2
    for(int j=1;j<k/64;++j) {
        W4Stage<2> ahead;
        load_stage<k>(ahead,w.w1,w.s1,col,j,true);
        consume_stage<k,2,Pair,true>(acc,cur,x,row,next,j-1);
        cur=ahead;
    }
    consume_stage<k,2,Pair,true>(acc,cur,x,row,next,k/64-1);
    unsigned value=slot_word<Pack>(acc,first,slab*32,hidden,sh);
    if constexpr(Pair) if (next>=0) value|=slot_word<Pack>(acc+2,second,slab*32,hidden,sh);
    bitmap_union(value,mask+slab);
}

template<int Pack,int Plus=0,bool Masked=false>
__global__ void merged_w1_kernel(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,
                                 uint8_t* hidden,uint8_t* sh,EarlyProjection op={},uint8_t* mask=nullptr) {
    constexpr int slabs=hidden_dim/32;
    const int wide=(Pack==8 && rows<=group_width)?0:groups.counts[experts+1];
    const int active=groups.counts[experts];
    const int border=wide*slabs;
    const int work=border+(active-wide)*(slabs/4);
    int total=work;
    if constexpr (Plus) total+=shared_cells<Plus>(rows)/4;
    for (int pos=blockIdx.x;pos<total;pos+=gridDim.x) {
        int job=pos;
        if constexpr (Plus) {
            static_assert(Plus==16);
            const int span=shared_cells<Plus>(rows)/4;
            if (pos<span) {
                shared_output::center(op,4*pos+threadIdx.x/32);
                continue;
            }
            job-=span;
        }
        const bool high=job<border;
        const int linear=high ? job:4*(job-border)+(threadIdx.x/32)+border;
        const int rank=linear/slabs,e=groups.tiles[rank].x;
        const int slab=linear%slabs;
        const auto* list=groups.slots+size_t(e)*rows;
        const int n=groups.counts[e];
        if (high) {
            merged_w1_tile<true,Pack>(table[e],list,n,slab,x,hidden,sh);
            __syncthreads();
        } else if constexpr (Masked) {
            if ((Pack==2 || Pack==8) && n<=8)
                gather_tile<Pack,false>(table[e],list,n,slab,x,hidden,sh,mask+rank*slabs);
            else
                gather_tile<Pack,true>(table[e],list,n,slab,x,hidden,sh,mask+rank*slabs);
        } else merged_w1_tile<false,Pack>(table[e],list,n,slab,x,hidden,sh);
    }
}
template<int Pack=0,bool Masked=false>
cudaError_t merged_w1(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    const int active=std::min(rows*top,experts);
    const int wide=std::min(rows*top/(group_width+1),experts);
    const int grid=std::min((active+3*wide)*(hidden_dim/128),8192);
    // The normalization buffer is dead until after both expert projections.
    static_assert(top*(hidden_dim/32)<=latent_dim*sizeof(bf));
    auto* mask=Masked ? reinterpret_cast<uint8_t*>(a.normalized):nullptr;
    merged_w1_kernel<Pack,0,Masked><<<grid,128,0,s>>>(table,a.groups,rows,{a.x,a.sx},a.hidden,a.sh,{},mask);
    return cudaGetLastError();
}

#include "sm120_high_projection.cuh"
#include "sm120_half.cuh"
#ifndef HBM5_MOE_C1_GUARD
#define HBM5_MOE_C1_GUARD 1
#endif
#include "sm120_c1guard.cuh"

cudaError_t direct_four_w2(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    const int blocks=std::min(rows*top,experts)*(latent_dim/16);
    const Hbm5Mx8 x{a.hidden,a.sh};
    direct_w2_kernel<4><<<blocks/2,64,0,s>>>(table,a.ids,a.groups,rows,x,a.projected);
    const auto err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    // The compact table starts with experts having at least three
    // routes. Its tail cannot contain any of the five-plus groups.
    const int grouped=std::min(rows*top/3,experts)*(latent_dim/16);
    slab_w2_kernel<16><<<grouped,512,0,s>>>(table,a.groups,rows,x,a.projected);
    return cudaGetLastError();
}

#include "sm120_sum.cuh"
#include "sm120_side17.cuh"

__device__ __forceinline__ void sum_norm_row(const bf* projected, const float* weights,
                                const bf* norm, bf* normalized, bf* weighted_sum, int logical_rows) {
    __shared__ RowMean<latent_dim> partial;
    const size_t row = blockIdx.x;
    float val[3];
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        const int col = threadIdx.x + j*256;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < top; i++) {
            const size_t route = row * top + i;
            const float w=weights[route];
            if(w!=0.f)sum = fmaf(w, f32(projected[route*latent_dim + col]), sum);
        }
        val[j] = rounded(sum);
        if (weighted_sum) weighted_sum[row*latent_dim+col] = bf16(sum);
        partial.square[col] = __fmul_rn(val[j], val[j]);
    }
    const float scale = partial.scale(1.0e-5f,logical_rows);
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        const int col = threadIdx.x + j*256;
        normalized[row*latent_dim+col] = bf16(val[j] * scale * f32(norm[col]));
    }
}
__global__ void sum_norm_kernel(const bf* projected,const float* weights,const bf* norm,
                               bf* normalized,bf* weighted_sum,int logical_rows) {
    sum_norm_row(projected,weights,norm,normalized,weighted_sum,logical_rows);
}
__global__ void sum_with_side(const bf* projected,const float* weights,const bf* norm,
                              bf* normalized,bf* weighted_sum,EarlyProjection op) {
    const int row=blockIdx.x;
    if (row<op.rows)
        sum_norm_row(projected,weights,norm,normalized,weighted_sum,1);
    else
        shared_output::selected(op,(row-op.rows)*8+threadIdx.x/32);
}

// The legacy standalone canary buffers preserve the original shard offset,
// so down/up can be 2-byte aligned. The native loader uses aligned arrays.
__device__ __forceinline__ unsigned bf_pair(const bf* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr)&3)==0)
        return *reinterpret_cast<const unsigned*>(ptr);
    return __bfloat16_as_ushort(ptr[0]) | (unsigned(__bfloat16_as_ushort(ptr[1]))<<16);
}

__device__ __forceinline__ unsigned gate_pair(const float* ptr) {
    // The router tensor contains the exact FP32 expansion of checkpoint BF16.
    // Recover the high halfwords with no further rounding or precision loss.
    return __byte_perm(__float_as_uint(ptr[0]),__float_as_uint(ptr[1]),0x7632);
}

template<typename Type>
__device__ __forceinline__ unsigned pair_bits(const Type* ptr) {
    if constexpr (sizeof(Type)==4) return gate_pair(ptr);
    else return bf_pair(ptr);
}

template<int K,typename T>
__device__ __forceinline__ void hmma_b(float4& acc,const T* w,int row,int col,
                                      unsigned x0,unsigned x1) {
    const T* a=w+row*K+col;
    const T* b=a+8*K;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x),"+f"(acc.y),"+f"(acc.z),"+f"(acc.w)
        : "r"(pair_bits(a)),"r"(pair_bits(b)),"r"(pair_bits(a+8)),"r"(pair_bits(b+8)),
          "r"(x0),"r"(x1));
}

__device__ __forceinline__ void store_latent(float a,float b,float c,float d,
                                             int row,int rows,int col,
                                             bf* latent,uint8_t* q,uint8_t* sq) {
    const int g=(threadIdx.x&31)>>2;
    a=rounded(a); b=rounded(b); c=rounded(c); d=rounded(d);
    float peak=fmaxf(fmaxf(fabsf(a),fabsf(b)),fmaxf(fabsf(c),fabsf(d)));
    #pragma unroll
    for (int i=16;i>=4;i/=2) peak=fmaxf(peak,__shfl_xor_sync(full,peak,i));
    if (row>=rows) return;
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    const size_t j=size_t(row)*latent_dim+col+g;
    if (latent) {
        latent[j]=bf16(a); latent[j+8]=bf16(b);
        latent[j+16]=bf16(c); latent[j+24]=bf16(d);
    }
    const uint16_t ab=e4m3x2(a*inv,b*inv), cd=e4m3x2(c*inv,d*inv);
    q[j]=uint8_t(ab); q[j+8]=uint8_t(ab>>8);
    q[j+16]=uint8_t(cd); q[j+24]=uint8_t(cd>>8);
    if (!g) sq[j/32]=uint8_t(e);
}

// Decode uses the same per-token FP32 association for all physical batch
// widths. Each step reads 32 consecutive BF16 words, one per warp lane.
// The matrix stays BF16 in memory, and the router keeps its FP32 weights.
__device__ __forceinline__ void bf_decode_input(const bf* x,const float* gate,const bf* down,
               int slice,int start,int rows,float* logits,bf* latent,uint8_t* q,uint8_t* sq) {
    __shared__ float4 stage[4][8];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const bool project=slice<latent_dim/32;
    const int first=slice*16+warp,second=slice*32+warp;
    #pragma unroll 1
    for (int t=start;t<min(start+8,rows);t+=4) {
        float2 score[4]={};
        float4 out[4]={};
        #pragma unroll 2
        for (int col=lane;col<width;col+=32) {
            const float r0=gate[first*width+col],r1=gate[(first+8)*width+col];
            float a=0,b=0,c=0,d=0;
            if (project) {
                a=f32(down[second*width+col]); b=f32(down[(second+8)*width+col]);
                c=f32(down[(second+16)*width+col]); d=f32(down[(second+24)*width+col]);
            }
            #pragma unroll
            for (int r=0;r<4;++r) if (t+r<rows) {
                const float v=f32(x[size_t(t+r)*width+col]);
                score[r].x=fmaf(v,r0,score[r].x);
                score[r].y=fmaf(v,r1,score[r].y);
                if (project) {
                    out[r].x=fmaf(v,a,out[r].x); out[r].y=fmaf(v,b,out[r].y);
                    out[r].z=fmaf(v,c,out[r].z); out[r].w=fmaf(v,d,out[r].w);
                }
            }
        }
        #pragma unroll
        for (int r=0;r<4;++r) {
            const float2 y=make_float2(warp_sum(score[r].x),warp_sum(score[r].y));
            if (!lane && t+r<rows) {
                const size_t j=size_t(t+r)*experts+first;
                logits[j]=y.x; logits[j+8]=y.y;
            }
            if (project) {
                const float4 v=make_float4(warp_sum(out[r].x),warp_sum(out[r].y),
                                           warp_sum(out[r].z),warp_sum(out[r].w));
                if (!lane) stage[r][warp]=v;
            }
        }
        if (project) {
            __syncthreads();
            if (!warp) {
                const auto v=stage[lane&3][lane/4];
                store_latent(v.x,v.y,v.z,v.w,t+(lane&3),rows,slice*32,latent,q,sq);
            }
            __syncthreads();
        }
    }
}

// Each warp owns two output columns. Four adjacent lanes cover all
// K stripes for one token. The A2 source geometry combines matching
// stripes from the 512-wide head and 256-wide tail in ascending order.
// All other alignments reduce the same 32 stripes by XOR 16,8,4,2,1.
template<int N>
__device__ __forceinline__ uint4 up_words(const bf* x) {
    if constexpr (N==8) return *reinterpret_cast<const uint4*>(x);
    else if constexpr (N==4) {
        const uint2 v=*reinterpret_cast<const uint2*>(x);
        return {v.x,v.y,0,0};
    } else return {*reinterpret_cast<const unsigned*>(x),0,0,0};
}
template<int N>
__device__ __forceinline__ void up_accumulate(float2 (&acc)[N],const bf* x,const bf* a,const bf* b) {
    const auto vx=up_words<N>(x),va=up_words<N>(a),vb=up_words<N>(b);
    #pragma unroll
    for (int i=0;i<N;++i) {
        const unsigned xw=i<2 ? vx.x:i<4 ? vx.y:i<6 ? vx.z:vx.w;
        const unsigned aw=i<2 ? va.x:i<4 ? va.y:i<6 ? va.z:va.w;
        const unsigned bw=i<2 ? vb.x:i<4 ? vb.y:i<6 ? vb.z:vb.w;
        const float value=__uint_as_float(i&1 ? xw&0xffff0000u:xw<<16);
        const float a0=__uint_as_float(i&1 ? aw&0xffff0000u:aw<<16);
        const float b0=__uint_as_float(i&1 ? bw&0xffff0000u:bw<<16);
        acc[i].x=fmaf(a0,value,acc[i].x);
        acc[i].y=fmaf(b0,value,acc[i].y);
    }
}
template<int Tokens,bool Half>
__device__ __forceinline__ float2 up_column(const bf* norm,const bf* up,int start,
                                          int rows,int first) {
    static_assert(Tokens==4 || Tokens==8);
    constexpr int stripes=Half ? 16:32,lanes=32/Tokens,n=stripes/lanes;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,col=first+warp,tid=lane/lanes;
    const int offset=(lane%lanes)*n;
    const auto* a=up+col*latent_dim+offset;
    const auto* b=a+8*latent_dim;
    const auto* x=norm+size_t(min(start+tid,rows-1))*latent_dim+offset;
    float2 lo[n]={},hi[n]={};
    #pragma unroll 2
    for (int k=0;k<(Half ? 512:latent_dim);k+=stripes)
        up_accumulate(lo,x+k,a+k,b+k);
    float2 dot{};
    if constexpr (Half) {
        #pragma unroll 2
        for (int k=512;k<latent_dim;k+=stripes)
            up_accumulate(hi,x+k,a+k,b+k);
        #pragma unroll
        for (int i=0;i<n;++i) {lo[i].x+=hi[i].x;lo[i].y+=hi[i].y;}
        #pragma unroll
        for (int g=0;g<lanes;++g) {
            #pragma unroll
            for (int i=0;i<n;++i) {
                dot.x+=__shfl_sync(full,lo[i].x,g,lanes);
                dot.y+=__shfl_sync(full,lo[i].y,g,lanes);
            }
        }
    } else {
        #pragma unroll
        for (int step=lanes/2;step;step>>=1) {
            #pragma unroll
            for (int i=0;i<n;++i) {
                lo[i].x+=__shfl_xor_sync(full,lo[i].x,step,lanes);
                lo[i].y+=__shfl_xor_sync(full,lo[i].y,step,lanes);
            }
        }
        #pragma unroll
        for (int step=n/2;step;step>>=1) {
            #pragma unroll
            for (int i=0;i<step;++i) {lo[i].x+=lo[i+step].x;lo[i].y+=lo[i+step].y;}
        }
        dot=lo[0];
    }
    return dot;
}
template<int Tokens,bool Half>
__device__ __forceinline__ void up_packed(float4& result,const bf* norm,const bf* up,int start,
                                          int rows,int first) {
    constexpr int lanes=32/Tokens;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,tid=lane/lanes;
    const auto dot=up_column<Tokens,Half>(norm,up,start,rows,first);
    __shared__ float2 stage[Tokens][8];
    if (!(lane%lanes)) stage[tid][warp]=dot;
    __syncthreads();
    if (!warp) {
        const int g=lane/4,p=(lane&3)*2;
        if (p<Tokens) {
            const float2 q=stage[p][g],r=stage[p+1][g];
            result=make_float4(q.x,r.x,q.y,r.y);
        }
    }
}

// The original two-byte-aligned decode projection uses 16 stripes per
// 512-column tile. Two half-warps compute the full tile and tail in
// parallel. Merge matching stripes first, then fold in ascending order.
__device__ __forceinline__ void bf_decode_up_a2(float4& result,const bf* norm,const bf* up,int start,
                                               int rows,int first) {
    static_assert(latent_dim==768);
    __shared__ float2 stripes[16][65];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,c=first+warp;
    const int first_k=lane<16 ? lane : 512+(lane&15);
    const int end_k=lane<16 ? 512 : latent_dim;
    float2 dot[8]={};
    #pragma unroll 2
    for (int j=first_k;j<end_k;j+=16) {
        const float a=f32(up[c*latent_dim+j]),b=f32(up[(c+8)*latent_dim+j]);
        #pragma unroll
        for (int r=0;r<8;++r) if (start+r<rows) {
            const float v=f32(norm[size_t(start+r)*latent_dim+j]);
            dot[r].x=fmaf(a,v,dot[r].x); dot[r].y=fmaf(b,v,dot[r].y);
        }
    }
    #pragma unroll
    for (int r=0;r<8;++r) {
        float2 q=dot[r];
        q.x+=__shfl_xor_sync(0xffffffffu,q.x,16);
        q.y+=__shfl_xor_sync(0xffffffffu,q.y,16);
        if (lane<16) stripes[lane][(r&1)*32+warp*4+(r>>1)]=q;
    }
    __syncthreads();
    if (!warp) {
        float4 sum{};
        #pragma unroll 4
        for (int i=0;i<16;++i) {
            const float2 u=stripes[i][lane],v=stripes[i][lane+32];
            sum.x+=u.x; sum.y+=v.x; sum.z+=u.y; sum.w+=v.y;
        }
        result=sum;
    }
}

__device__ __forceinline__ void bf_decode_up(float4& result,const bf* norm,const bf* up,int start,
                                             int rows,int first) {
    __shared__ float2 stage[8][8];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int c=first+warp;
    float2 dot[8]={};
    #pragma unroll 2
    for (int j=lane;j<latent_dim;j+=32) {
        const float a=f32(up[c*latent_dim+j]),b=f32(up[(c+8)*latent_dim+j]);
        #pragma unroll
        for (int r=0;r<8;++r) if(start+r<rows) {
            const float v=f32(norm[size_t(start+r)*latent_dim+j]);
            dot[r].x=fmaf(a,v,dot[r].x); dot[r].y=fmaf(b,v,dot[r].y);
        }
    }
    #pragma unroll
    for (int r=0;r<8;++r) {
        const float2 v=make_float2(warp_sum(dot[r].x),warp_sum(dot[r].y));
        if (!lane) stage[r][warp]=v;
    }
    __syncthreads();
    if (!warp) {
        const int g=lane/4,p=(lane&3)*2;
        const float2 a=stage[p][g],b=stage[p+1][g];
        result=make_float4(a.x,b.x,a.y,b.y);
    }
}

template<int K>
__device__ __forceinline__ void hmma_k8(float4& acc,const bf* w,int row,int col,unsigned x) {
    const auto* ptr=w+row*K+col;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(acc.x),"+f"(acc.y),"+f"(acc.z),"+f"(acc.w)
        : "r"(bf_pair(ptr)),"r"(bf_pair(ptr+8*K)),"r"(x));
}

// The router is an FP32 projection. Reuse each shortcut pair from the
// BF16 down projection, broadcasting the two adjacent tokens assigned
// to this lane. Each FP32 product is evaluated once in increasing K.
__device__ __forceinline__ void gate_16(float4& part,const float* gate,int row,int col,
                                        int p,unsigned x0,unsigned x1) {
    #pragma unroll
    for (int j=0;j<8;++j) {
        const unsigned pair=j<4 ? x0:x1;
        const unsigned v=__shfl_sync(full,pair,8*p+(j&3));
        const unsigned w=__shfl_sync(full,pair,8*p+4+(j&3));
        const float2 first=*reinterpret_cast<const float2*>(gate+row*width+col+2*j);
        const float2 second=*reinterpret_cast<const float2*>(gate+(row+8)*width+col+2*j);
        const float a=f32(__ushort_as_bfloat16(uint16_t(v)));
        const float b=f32(__ushort_as_bfloat16(uint16_t(w)));
        const float c=f32(__ushort_as_bfloat16(uint16_t(v>>16)));
        const float d=f32(__ushort_as_bfloat16(uint16_t(w>>16)));
        part.x=fmaf(a,first.x,part.x); part.y=fmaf(b,first.x,part.y);
        part.z=fmaf(a,second.x,part.z);part.w=fmaf(b,second.x,part.w);
        part.x=fmaf(c,first.y,part.x);part.y=fmaf(d,first.y,part.y);
        part.z=fmaf(c,second.y,part.z);part.w=fmaf(d,second.y,part.w);
    }
}

// Native BF16 prefill. Sharing the loaded BF16 activation between the
// FP32 gate and the down projection preserves one fused input traversal.
template<bool K8,bool PreciseGate>
__device__ __forceinline__ void bf_prefill_input(float4 (&acc)[3],const bf* x,const float* gate,
          const bf* down,int a,int b,int p,bool project,int chunk,int group=0) {
    float4 partial{};
    for (int base=0;base<width;base+=chunk) {
        float4 first{},second{};
        const int stop=min(base+chunk,width);
        #pragma unroll 2
        for (int j=base;j<stop;j+=16) {
            const int col=j+p*2;
            const unsigned x0=bf_pair(x+col),x1=bf_pair(x+col+8);
            if constexpr (PreciseGate) {
                gate_16(partial,gate,a,j,p,x0,x1);
                if (((j+16)&(group-1))==0) {
                    mx_append(acc[0],partial);
                    partial={};
                }
            } else {
                float4 logits{};
                hmma_b<width>(logits,gate,a,col,x0,x1);
                mx_append(acc[0],logits);
            }
            if (project) {
                if constexpr (K8) {
                    hmma_k8<width>(first,down,b,col,x0);
                    hmma_k8<width>(second,down,b+16,col,x0);
                    hmma_k8<width>(first,down,b,col+8,x1);
                    hmma_k8<width>(second,down,b+16,col+8,x1);
                } else {
                    hmma_b<width>(first,down,b,col,x0,x1);
                    hmma_b<width>(second,down,b+16,col,x0,x1);
                }
            }
        }
        mx_append(acc[1],first); mx_append(acc[2],second);
    }
}

__device__ __forceinline__ void bf_prefill_up(float4& acc,const bf* up,const bf* x,
                                     int a,int p,int rows,unsigned alignment) {
    if (alignment==2) {
        const int chunk=rows<=32 ? 64:128;
        for (int base=0;base<latent_dim;base+=chunk) {
            float4 local{};
            #pragma unroll 4
            for (int j=0;j<chunk;j+=8) {
                const int col=base+j+2*p;
                hmma_k8<latent_dim>(local,up,a,col,bf_pair(x+col));
            }
            mx_append(acc,local);
        }
    } else {
        #pragma unroll 4
        for (int j=0;j<latent_dim;j+=16) {
            const int col=j+2*p;
            hmma_b<latent_dim>(acc,up,a,col,bf_pair(x+col),bf_pair(x+col+8));
        }
    }
}

// Reuse the two 8-byte x slices needed by the FP8 converter for the BF16
// gate as well. The latter needs the 2p and 2p+8 subpairs of each K=16.
__device__ __forceinline__ uint2 bf_from_vec(RmsVec4 v) {
    const unsigned p=threadIdx.x&3;
    const unsigned l=bf_pair(v.x), h=bf_pair(v.x+2);
    const unsigned a=__shfl_sync(full,l,p/2,4), b=__shfl_sync(full,h,p/2,4);
    const unsigned c=__shfl_sync(full,l,p/2+2,4), d=__shfl_sync(full,h,p/2+2,4);
    return make_uint2((p&1)?b:a,(p&1)?d:c);
}

// For physical prefill a lane owns token t+p for each four-token
// group. At short widths the eight columns instead hold 16 stripes.
// Split8 assigns one complete T=1 contraction to each warp.
// Internal plan for decode weights. Public row-major calls retain
// their original address and reduction policies.
constexpr int shared_tiles=-64;
template<int K>
__device__ __forceinline__ float2 shared_columns(Hbm5Mx8 x,Hbm5Mx8 w,int row,int a,int plan) {
    if (plan==shared_tiles) return tiles::narrow<K>(x,w,row,a/16);
    if (columns::aligned(x,w,K)) return columns::direct<16,2>(x,w,row,a,K);
    return mx8_stripes<16>(x,w,K,row,a,a+8);
}
template<int Split>
__device__ __forceinline__ void shared_first_ordered(Hbm5Mx8 x,Hbm5Mx8 w,int col,int t,
                                      int rows,uint8_t* dst,uint8_t* sd,int plan) {
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3,a=col+g;
    if constexpr (Split==8) {
        const int token=t+threadIdx.x/32;
        if (token>=rows) return;
        const auto lo=shared_columns<width>(x,w,token,a,plan);
        const auto hi=shared_columns<width>(x,w,token,a+16,plan);
        emit_activation<false>(lo.x,lo.y,hi.x,hi.y,p ? -1:token,hidden_dim,col,dst,sd);
    } else if (plan>0) {
        #pragma unroll 1
        for (int first=t;first<min(t+8,rows);first+=4) {
            float2 q[2]={};
            mx8_sequences<2>(q,x,w,width,first,rows,a,a+8,plan);
            emit_activation<false>(q[0].x,q[0].y,q[1].x,q[1].y,
                  first+p<rows ? first+p:-1,hidden_dim,col,dst,sd);
        }
    } else {
        #pragma unroll 1
        for (int row=t;row<min(t+8,rows);++row) {
            const auto lo=mx8_stripes<0>(x,w,width,row,a,a+8);
            const auto hi=mx8_stripes<0>(x,w,width,row,a+16,a+24);
            emit_activation<false>(lo.x,lo.y,hi.x,hi.y,p ? -1:row,hidden_dim,col,dst,sd);
        }
    }
}

__device__ __forceinline__ float4 shared_second_ordered(Hbm5Mx8 x,Hbm5Mx8 w,int a,int t,
                                                         int rows,int plan) {
    const int p=threadIdx.x&3;
    float4 result{};
    if (plan>0) {
        #pragma unroll 1
        for (int first=t;first<min(t+8,rows);first+=4) {
            float2 q[1]={};
            mx8_sequences<1>(q,x,w,hidden_dim,first,rows,a,a+8,plan);
            // The routed output owns (t+2p,t+2p+1). Gather those two
            // tokens from the projection of the matching quartet.
            const int j=(2*p)&3;
            const float4 v={__shfl_sync(full,q[0].x,j,4),__shfl_sync(full,q[0].x,j+1,4),
                            __shfl_sync(full,q[0].y,j,4),__shfl_sync(full,q[0].y,j+1,4)};
            if (first==t+4*(p>>1)) result=v;
        }
    } else {
        #pragma unroll 1
        for (int row=t;row<min(t+8,rows);++row) {
            const auto v=mx8_stripes<0>(x,w,hidden_dim,row,a,a+8);
            if (row==t+2*p) {result.x=v.x; result.z=v.y;}
            if (row==t+2*p+1) {result.y=v.x; result.w=v.y;}
        }
    }
    return result;
}

template<int Split>
__device__ __forceinline__ void shared_first(Hbm5Mx8 x,Hbm5Mx8 w,int col,int t,
                                             int rows,uint8_t* dst,uint8_t* sd,int plan) {
    const int g=(threadIdx.x&31)>>2, p=threadIdx.x&3;
    const int r=min(t+g,rows-1);
    float4 acc[2]={};
    if constexpr (Split==8) {
        if (plan==shared_tiles) {
            float4 v[1][2]={};
            tiles::wide<width>(v,x,w,t,rows,col/16);
            acc[0]=v[0][0];
            acc[1]=v[0][1];
        } else mx_chunked<8>(acc,x,w,width,r,col+g,col+g+8,0);
    } else mx_chunked<Split>(acc,x,w,width,r,col+g,col+g+8,mx_chunk_blocks(rows,hidden_dim,width));
    if (!finish_k<Split>(acc)) return;
    const int row=t+2*p;
    emit_activation<false>(acc[0].x,acc[0].z,acc[1].x,acc[1].z,
                           row<rows?row:-1,hidden_dim,col,dst,sd);
    emit_activation<false>(acc[0].y,acc[0].w,acc[1].y,acc[1].w,
                           row+1<rows?row+1:-1,hidden_dim,col,dst,sd);
}

// Normal decode reuses a compact slab across adjacent tokens.
// Gate values are exact FP32 expansions of checkpoint BF16 coefficients.
// Reject a lossy pack and keep the physical prefill matrices intact.
constexpr size_t packed_gate_items=(latent_dim/32)*8*width;
__global__ void pack_gate_down(const float* gate,const bf* down,void* bytes,unsigned* invalid) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int lane=i&31,u=i/width,part=lane/16;
    const int row=(u&7)+part*8;
    const int j=(i/32)%(width/32)*32+(lane&15)*2;
    const int a=(u/8)*16+row,b=(u/8)*32+row;
    const auto c=*reinterpret_cast<const uint2*>(gate+a*width+j);
    const auto x=*reinterpret_cast<const unsigned*>(down+b*width+j);
    const auto y=*reinterpret_cast<const unsigned*>(down+(b+16)*width+j);
    if ((c.x|c.y)&0xffffu) atomicAdd(invalid,1u);
    static_cast<uint2*>(bytes)[i]=uint2{x,y};
    static_cast<unsigned*>(bytes)[2*packed_gate_items+i]=__byte_perm(c.x,c.y,0x7632);
}
__device__ __forceinline__ float2 word_to_pair(unsigned v) {
    return {__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u)};
}

// A half warp contracts a single gate and two down-projection rows.
// Adjacent columns are accumulated separately. The XOR tree on sixteen
// lanes, followed by one pair sum, gives the 32-column stripe order.
__device__ __forceinline__ float panel_sum(float2 v) {
    #pragma unroll
    for (int d=8;d;d>>=1) {
        v.x+=__shfl_xor_sync(full,v.x,d,16);
        v.y+=__shfl_xor_sync(full,v.y,d,16);
    }
    return v.x+v.y;
}
__device__ __forceinline__ float2 panel_bf(const bf* ptr) {
    const unsigned bits=*reinterpret_cast<const unsigned*>(ptr);
    return {__uint_as_float(bits<<16),__uint_as_float(bits&0xffff0000u)};
}
__device__ __forceinline__ void panel_product(float2& v,float2 x,float2 w) {
    v.x=fmaf(x.x,w.x,v.x);
    v.y=fmaf(x.y,w.y,v.y);
}
template<int Panel,bool Prepared>
__device__ __forceinline__ void bf_panel(const bf* shortcut,const float* gate,const bf* down,
                  int slice,int t,int rows,float* logits,bf* latent,uint8_t* q,uint8_t* sq,const void* prepared) {
    static_assert(Panel==1 || Panel==2 || Panel==4 || Panel==8);
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int g=lane/4,p=lane&3;
    const bool project=slice<latent_dim/32;
    const int row=warp+8*(lane/16);
    const int a=slice*16+row,b=slice*32+row;
    float2 score[Panel]={},first[Panel]={},second[Panel]={};
    #pragma unroll 4
    for(int col=(lane&15)*2;col<width;col+=32) {
        float2 r,w0{},w1{};
        if constexpr (!Prepared) {
            r=*reinterpret_cast<const float2*>(gate+a*width+col);
            if (project) {
                w0=panel_bf(down+b*width+col);
                w1=panel_bf(down+(b+16)*width+col);
            }
        } else if (project) {
            const int index=(slice*8+warp)*width+(col&~31)+lane;
            const auto v=static_cast<const uint2*>(prepared)[index];
            const auto g=static_cast<const unsigned*>(prepared)[2*packed_gate_items+index];
            r=word_to_pair(g);w0=word_to_pair(v.x);w1=word_to_pair(v.y);
        } else {
            r=*reinterpret_cast<const float2*>(gate+a*width+col);
        }
        #pragma unroll
        for (int i=0;i<Panel;++i) {
            const float2 v=panel_bf(shortcut+size_t(min(t+i,rows-1))*width+col);
            panel_product(score[i],v,r);
            if (project) {
                panel_product(first[i],v,w0);
                panel_product(second[i],v,w1);
            }
        }
    }
    __shared__ float2 stage[Panel][16];
    #pragma unroll
    for (int i=0;i<Panel;++i) {
        const auto y=panel_sum(score[i]);
        if (!(lane&15) && t+i<rows) logits[size_t(t+i)*experts+a]=y;
        if (project) {
            const float2 v{panel_sum(first[i]),panel_sum(second[i])};
            if (!(lane&15)) stage[i][row]=v;
        }
    }
    if (!project) return;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int base=0;base<Panel;base+=4) {
            const int i=base+(Panel<4 ? p&(Panel-1):p);
            const auto v=stage[i][g],u=stage[i][g+8];
            store_latent(v.x,u.x,v.y,u.y,p<Panel ? t+i:rows,rows,slice*32,latent,q,sq);
        }
    }
}

// One high column pair per lane and token. Pack=1 is common to the
// narrow and multi-row paths, which use this same static shared layout.
template<int Pack>
__device__ __forceinline__ auto& high_columns() {
    __shared__ float2 data[Pack][4][32];
    return data;
}

// Two warps consume the low and high 16-output panels of one shared
// W1 row. The paired panels emit a single 32-element activation block.
__device__ __forceinline__ void shared_input_half(Hbm5Mx8 x,Hbm5Mx8 w,int index,int rows,
                                                  uint8_t* dst,uint8_t* sd) {
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,slot=warp>>1;
    const int row=(index/(hidden_dim/32))*4+slot;
    const int col=index%(hidden_dim/32)*32;
    const int tile=col/16+(warp&1);
    float2 pair{};
    if (row<rows) pair=tiles::narrow<width>(x,w,row,tile);
    // Keep all 32 lanes naturally aligned through the handoff, including
    // those that only participate in the subsequent activation shuffles.
    auto& upper=high_columns<1>()[0];
    if (warp&1) upper[slot][lane]=pair;
    __syncthreads();
    if (!(warp&1) && row<rows) {
        const float2 hi=upper[slot][lane];
        emit_activation<false>(pair.x,pair.y,hi.x,hi.y,(lane&3)?-1:row,hidden_dim,col,dst,sd);
    }
}

// Register reuse across two consecutive rows of the shared expert. The
// same four K32 stripe partials enter each row as in tiles::narrow<16>.
template<int K>
__device__ __forceinline__ void shared_two(float2 (&out)[2],Hbm5Mx8 x,Hbm5Mx8 w,
                                           int row,int rows,int tile) {
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const unsigned mask=0xffu<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    const uint4* __restrict__ d=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* __restrict__ scale=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    const auto* __restrict__ sx=reinterpret_cast<const unsigned*>(x.scale);
    float4 acc[2][2]={};
    #pragma unroll 1
    for(int j=0;j<K/128;++j) {
        const unsigned sw=scale[j*16];
        const auto* base=d+j*128;
        #pragma unroll
        for (int i=0;i<2;++i) if (!i || row+1<rows) {
            const unsigned index=(row+i)*(K/128)+j;
            const auto* b=x.data+index*128;
            const unsigned s=sx[index];
            tiles::narrow_k<0,16>(acc[i],base,b,lo,hi,sw,s);
            tiles::narrow_k<1,16>(acc[i],base,b,lo,hi,sw,s);
            tiles::narrow_k<2,16>(acc[i],base,b,lo,hi,sw,s);
            tiles::narrow_k<3,16>(acc[i],base,b,lo,hi,sw,s);
        }
    }
    #pragma unroll
    for(int i=0;i<2;++i) {
        mx_append(acc[i][0],acc[i][1]);
        out[i]=mx8_fold(acc[i][0]);
    }
}
__device__ __forceinline__ void shared_first_two(Hbm5Mx8 x,Hbm5Mx8 w,int index,
                                              int rows,uint8_t* dst,uint8_t* sd) {
    const int units=(rows+15)/16;
    const int col=(index/units)*32,base=(index%units)*16+2*(threadIdx.x/32);
    if (base>=rows) return;
    float2 lo[2],hi[2];
    shared_two<width>(lo,x,w,base,rows,col/16);
    shared_two<width>(hi,x,w,base,rows,col/16+1);
    #pragma unroll
    for(int i=0;i<2;++i) {
        const int token=base+i;
        emit_activation<false>(lo[i].x,lo[i].y,hi[i].x,hi[i].y,
                     (threadIdx.x&3) || token>=rows ? -1:token,hidden_dim,col,dst,sd);
    }
}

// One CTA per panel and 32 latent outputs, then shared CTAs in the same
// launch. The shared expert reuses weights across adjacent token panels.
// Each 16x32 weight tile serves up to four token panels. A CTA
// owns one 32-channel activation group and all its scales.
template<int Pack>
__device__ __forceinline__ void shared_panels(Hbm5Mx8 x,Hbm5Mx8 w,int index,
                                             int rows,uint8_t* dst,uint8_t* sd) {
    const int units=(rows+Pack*8-1)/(Pack*8);
    const int col=(index/units)*32,base=(index%units)*Pack*8;
    float4 values[Pack][2]={};
    tiles::wide<width>(values,x,w,base,rows,col/16);
    if (!tiles::finish_tiles(values)) return;
    #pragma unroll
    for (int j=0;j<Pack;++j) {
        const int r=base+j*8+2*(threadIdx.x&3);
        const auto a=values[j][0],b=values[j][1];
        emit_activation<false>(a.x,a.z,b.x,b.z,r<rows?r:-1,hidden_dim,col,dst,sd);
        emit_activation<false>(a.y,a.w,b.y,b.w,r+1<rows?r+1:-1,hidden_dim,col,dst,sd);
    }
}
// Keep one A fragment live while advancing all of this warp's independent
// token columns. Four native QMMA partials enter the same FP32 stripe
// chains as tiles::narrow for each K32. Missing rows only affect stores.
template<int Byte,int K,int Pack>
__device__ __forceinline__ void shared_multi_k(float4 (&acc)[Pack][2],uint4 a,
                   unsigned sw,Hbm5Mx8 x,const int (&row)[Pack],int j,unsigned lo,unsigned hi) {
    const int p=threadIdx.x&3;
    #pragma unroll
    for (int i=0;i<Pack;++i) {
        const auto* y=x.data+row[i]*K+j*128+Byte*32+4*p;
        const unsigned sx=reinterpret_cast<const unsigned*>(x.scale)[row[i]*(K/128)+j];
        const unsigned b=word(y),c=word(y+16);
        columns::partial<Byte>(acc[i][0],a,b&lo,0,sw,sx);
        columns::partial<Byte>(acc[i][1],a,b&hi,0,sw,sx);
        columns::partial<Byte>(acc[i][0],a,0,c&lo,sw,sx);
        columns::partial<Byte>(acc[i][1],a,0,c&hi,sw,sx);
    }
}
template<int K,int Pack,int Stride>
__device__ __forceinline__ void shared_multi(float2 (&q)[Pack],Hbm5Mx8 x,Hbm5Mx8 w,
                                             int first,int rows,int tile) {
    static_assert(Pack==1 || Pack==2 || Pack==4);
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned bit=0xffu<<(8*(g&3)),lo=p==g/4 ? bit:0,hi=p==2+g/4 ? bit:0;
    const uint4* __restrict__ d=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* __restrict__ scale=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    int row[Pack];
    #pragma unroll
    for(int i=0;i<Pack;++i) row[i]=min(first+i*Stride,rows-1);
    float4 acc[Pack][2]={};
    #pragma unroll 1
    for(int j=0;j<K/128;++j) {
        const unsigned sw=scale[j*16];
        const auto* base=d+j*128;
        shared_multi_k<0,K>(acc,base[0],sw,x,row,j,lo,hi);
        shared_multi_k<1,K>(acc,base[32],sw,x,row,j,lo,hi);
        shared_multi_k<2,K>(acc,base[64],sw,x,row,j,lo,hi);
        shared_multi_k<3,K>(acc,base[96],sw,x,row,j,lo,hi);
    }
    #pragma unroll
    for(int i=0;i<Pack;++i) {
        mx_append(acc[i][0],acc[i][1]);
        q[i]=mx8_fold(acc[i][0]);
    }
}

template<int Pack>
__device__ __forceinline__ void shared_multi_input(Hbm5Mx8 x,Hbm5Mx8 w,int index,
                                             int rows,uint8_t* dst,uint8_t* sd) {
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,slot=warp>>1;
    const int units=(rows+4*Pack-1)/(4*Pack);
    const int col=index/units*32,row=(index%units)*4*Pack+slot;
    float2 values[Pack]={};
    if (row<rows) shared_multi<width,Pack,4>(values,x,w,row,rows,col/16+(warp&1));
    auto& high=high_columns<Pack>();
    if (warp&1) {
        #pragma unroll
        for(int i=0;i<Pack;++i) high[i][slot][lane]=values[i];
    }
    __syncthreads();
    if (!(warp&1)) {
        #pragma unroll
        for(int i=0;i<Pack;++i) if(row+4*i<rows) {
            const float2 h=high[i][slot][lane];
            emit_activation<false>(values[i].x,values[i].y,h.x,h.y,(lane&3)?-1:row+4*i,
                                   hidden_dim,col,dst,sd);
        }
    }
}

template<int Panel,bool Ordered,bool Prepared=false,int Pack=1,bool Half=false,int Wide=0>
__global__ void bf_graph_input(const bf* shortcut,const float* gate,const bf* down,
                      float* logits,bf* latent,uint8_t* q,uint8_t* sq,Hbm5Mx8 sx,Hbm5Mx8 sw,
                      uint8_t* sh,uint8_t* ssh,int rows,const void* prepared,int plan) {
    const int inputs=(rows+Panel-1)/Panel*(experts/16);
    const int tile=blockIdx.x;
    if (tile<inputs) {
        const int t=tile/(experts/16)*Panel;
        bf_panel<Panel,Prepared>(shortcut,gate,down,tile%(experts/16),t,rows,logits,latent,q,sq,prepared);
        return;
    }
    if constexpr (Wide) {
        shared_multi_input<Wide>(sx,sw,tile-inputs,rows,sh,ssh);
        return;
    }
    if constexpr (Half) {
        shared_input_half(sx,sw,tile-inputs,rows,sh,ssh);
        return;
    }
    if constexpr (Ordered && Pack==2) {
        shared_first_two(sx,sw,tile-inputs,rows,sh,ssh);
        return;
    }
    if constexpr (!Ordered && Prepared) {
        if (Pack>1 || plan==shared_tiles) {
            shared_panels<Pack>(sx,sw,tile-inputs,rows,sh,ssh);
            return;
        }
    }
    const int i=tile-inputs,col=i%(hidden_dim/32)*32,t=i/(hidden_dim/32)*8;
    if constexpr (Ordered)
        shared_first_ordered<8>(sx,sw,col,t,rows,sh,ssh,plan);
    else
        shared_first<8>(sx,sw,col,t,rows,sh,ssh,plan);
}

template<int Panel,bool Ordered,bool Prepared=false,int Pack=1,bool Half=false>
cudaError_t panel_launch(const void* shortcut,const Hbm5MoeWeights& w,Hbm5Mx8 shared,
                         const Layout& a,bool capture,int rows,cudaStream_t s,int plan,const void* prepared=nullptr) {
    constexpr int tokens=Half ? 4:8*Pack;
    const int blocks=(rows+Panel-1)/Panel*(experts/16)+
        (shared.data ? (rows+tokens-1)/tokens*(hidden_dim/32):0);
    bf_graph_input<Panel,Ordered,Prepared,Pack,Half><<<blocks,256,0,s>>>(static_cast<const bf*>(shortcut),w.gate,
        static_cast<const bf*>(w.down),a.logits,capture?a.latent:nullptr,a.x,a.sx,shared,w.shared.w1,
        a.shared_hidden,a.shared_scales,rows,prepared,plan);
    return cudaGetLastError();
}

// Two disjoint CTA ranges run in one launch. The first range reuses one
// shortcut fragment for the gate and latent down projections, directly
// emitting block-scaled MXFP8. The second computes shared W1 + activation.
template<int Split,bool Turbo,bool Ordered,bool L4=false>
__global__ void moe_in_kernel(const bf* shortcut,const float* gate,const bf* down,
                              Hbm5Fp8W down8,float* logits,bf* latent,uint8_t* q,
                              uint8_t* sq,Hbm5Mx8 sx,Hbm5Mx8 sw,uint8_t* sh,
                              uint8_t* ssh,int rows,int stride,unsigned source_alignment,int plan,int l4_mode=0) {
    const int tile=tile_id<Split>();
    int t=tile/stride*8, slice=tile%stride;
    static_assert(!L4);
    if (t>=rows) return;
    if (slice>=experts/16) {
        if constexpr (Ordered)
            shared_first_ordered<Split>(sx,sw,(slice-experts/16)*32,t,rows,sh,ssh,plan);
        else
            shared_first<Split>(sx,sw,(slice-experts/16)*32,t,rows,sh,ssh,plan);
        return;
    }
    const int g=(threadIdx.x&31)>>2, p=threadIdx.x&3;
    const int r=min(t+g,rows-1), a=slice*16+g, b=slice*32+g;
    const bool with_down=slice<latent_dim/32;
    float4 acc[3]={};
    if constexpr (Turbo) {
        #pragma unroll 2
        for (int j=k_start<Split>();j<width/32;j+=Split) {
            const auto* ptr=reinterpret_cast<const RmsVec4*>(shortcut+size_t(r)*width+j*32+p*4);
            const RmsVec4 x=ptr[0],y=ptr[4];
            const uint2 x0=bf_from_vec(x),x1=bf_from_vec(y);
            hmma_b<width>(acc[0],gate,a,j*32+p*2,x0.x,x0.y);
            hmma_b<width>(acc[0],gate,a,j*32+p*2+16,x1.x,x1.y);
            if (with_down) {
                float peak=fmaxf(peak4_fp8(x),peak4_fp8(y));
                peak=fmaxf(peak,__shfl_xor_sync(full,peak,2,4));
                peak=fmaxf(peak,__shfl_xor_sync(full,peak,1,4));
                const unsigned e=ue8m0(peak);
                const float inv=inv_ue8m0(e);
                const uint2 qx=split4_fp8(x,inv), qy=split4_fp8(y,inv);
                const Fp8Pair pair{{qx.x,qy.x,e},{qx.y,qy.y,e}};
                fp8_mma_pair(acc[1],down8,pair,width,b,b+8,j);
                fp8_mma_pair(acc[2],down8,pair,width,b+16,b+24,j);
            }
        }
    } else if constexpr (Split==8) {
        bf_decode_input(shortcut,gate,down,slice,t,rows,logits,latent,q,sq);
        return;
    } else {
        const bf* x=shortcut+size_t(r)*width;
        // The aligned 17..32 row tile uses two consecutive K128
        // panels before each outer FP32 addition.
        const bool double_panel=source_alignment==16 ||
                                (source_alignment>=4 && rows>16 && rows<=32);
        const int chunk=double_panel ? 256:source_alignment==2 || rows>32 ? 192:128;
        if constexpr (Ordered) {
            if (rows>=16) {
                const int group=rows==16 ? 64:128;
                if (source_alignment==2 && rows>32)
                    bf_prefill_input<true,true>(acc,x,gate,down,a,b,p,with_down,192,group);
                else
                    bf_prefill_input<false,true>(acc,x,gate,down,a,b,p,with_down,chunk,group);
            } else {
                bf_prefill_input<false,false>(acc,x,gate,down,a,b,p,with_down,chunk);
            }
        } else if (source_alignment==2 && rows>32)
            bf_prefill_input<true,false>(acc,x,gate,down,a,b,p,with_down,192);
        else
            bf_prefill_input<false,false>(acc,x,gate,down,a,b,p,with_down,chunk);
    }
    if (!finish_k<Split>(acc)) return;
    const int row=t+p*2;
    const size_t i=size_t(row)*experts+a;
    if (row<rows) { logits[i]=acc[0].x; logits[i+8]=acc[0].z; }
    if (row+1<rows) { logits[i+experts]=acc[0].y; logits[i+experts+8]=acc[0].w; }
    if (with_down) {
        store_latent(acc[1].x,acc[1].z,acc[2].x,acc[2].z,row,rows,slice*32,latent,q,sq);
        store_latent(acc[1].y,acc[1].w,acc[2].y,acc[2].w,row+1,rows,slice*32,latent,q,sq);
    }
}

__device__ __forceinline__ void moe_out_pair(int row,int col,float routed,float shared,
                                             bf* dst,bf* extra,Hbm5WideWrite write) {
    const size_t i=size_t(row)*width+col;
    const bf v=bf16(routed), u=bf16(shared);
    if (!write.streams_out) {
        dst[i]=v;
        if (extra) extra[i]=u;
        return;
    }
    const float sum=f32(v)+f32(u);
    bf* streams=as_bf(write.streams_out)+size_t(row)*3*width+col;
    #pragma unroll
    for (int s=0;s<3;++s) {
        const float a=2.f*sigmoid(f32(as_bf(write.write_logit)[s]));
        const float d=fmaf(-0.1f,sigmoid(-f32(as_bf(write.retention_logit)[s])),1.f);
        const float prev=f32(streams[s*width]);
        streams[s*width]=bf16(fmaf(sum,a,prev*d));
    }
}

template<int Split,bool Turbo,bool Ordered,bool L4=false>
__global__ void moe_out_kernel(const bf* norm,const bf* up,Hbm5Fp8W up8,Hbm5Mx8 sh,
                               Hbm5Mx8 sw,bf* dst,bf* extra,Hbm5WideWrite write,int rows,unsigned source_alignment,int plan,int l4_mode=0) {
    const int tile=tile_id<Split>(), t=tile/(width/16)*8;
    if (t>=rows) return;
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3;
    const int a=tile%(width/16)*16+g,r=min(t+g,rows-1);
    float4 acc[2]={};
    static_assert(!L4);
    if constexpr (Turbo) {
        #pragma unroll 2
        for (int j=k_start<Split>();j<latent_dim/32;j+=Split)
            fp8_mma(acc[0],up8,norm,latent_dim,a,a+8,r,j);
    } else if constexpr (Split==8) {
        if (rows>512 || ((uintptr_t(norm)|uintptr_t(up))&15)) {
            if (source_alignment==2) bf_decode_up_a2(acc[0],norm,up,t,rows,a-g);
            else bf_decode_up(acc[0],norm,up,t,rows,a-g);
        } else if (rows-t<=4) {
            if (source_alignment==2) up_packed<4,true>(acc[0],norm,up,t,rows,a-g);
            else up_packed<4,false>(acc[0],norm,up,t,rows,a-g);
        } else {
            if (source_alignment==2) up_packed<8,true>(acc[0],norm,up,t,rows,a-g);
            else up_packed<8,false>(acc[0],norm,up,t,rows,a-g);
        }
    } else {
        bf_prefill_up(acc[0],up,norm+size_t(r)*latent_dim,a,p,rows,source_alignment);
    }
    if constexpr (Ordered && Split==8) {
        __shared__ float2 staged[8][8];
        const int warp=threadIdx.x/32;
        float2 pair{};
        if (sh.data && t+warp<rows)
            pair=shared_columns<hidden_dim>(sh,sw,t+warp,a,plan);
        if (!p) staged[warp][g]=pair;
        // The routed K reduction contains the CTA barrier. The surviving
        // warp now owns both adjacent tokens and all four output values.
        float4 routed[1]={acc[0]};
        if (!finish_k<Split>(routed)) return;
        acc[0]=routed[0];
        const float2 first=staged[2*p][g],second=staged[2*p+1][g];
        acc[1]=make_float4(first.x,second.x,first.y,second.y);
    } else if constexpr (Ordered) {
        if (sh.data) acc[1]=shared_second_ordered(sh,sw,a,t,rows,plan);
    } else {
        if (sh.data) {
            float4 shared_acc[1]={};
            if constexpr (Split==8) {
                if (plan==shared_tiles) {
                    float4 v[1][1]={};
                    tiles::wide<hidden_dim>(v,sh,sw,t,rows,a/16);
                    shared_acc[0]=v[0][0];
                } else mx_chunked<8>(shared_acc,sh,sw,hidden_dim,r,a,a+8,0);
            } else mx_chunked<Split>(shared_acc,sh,sw,hidden_dim,r,a,a+8,mx_chunk_blocks(rows,width,hidden_dim));
            acc[1]=shared_acc[0];
        }
        if (!finish_k<Split>(acc)) return;
    }
    const int row=t+p*2;
    if (row<rows) {
        moe_out_pair(row,a,acc[0].x,acc[1].x,dst,extra,write);
        moe_out_pair(row,a+8,acc[0].z,acc[1].z,dst,extra,write);
    }
    if (row+1<rows) {
        moe_out_pair(row+1,a,acc[0].y,acc[1].y,dst,extra,write);
        moe_out_pair(row+1,a+8,acc[0].w,acc[1].w,dst,extra,write);
    }
}

template<bool W1,int Split,bool Two,bool Independent=false>
cudaError_t expert(const Hbm5Expert* table,const Layout& a,int rows,bool packed,cudaStream_t s,bool decode_order=false) {
    const Hbm5Mx8 x=W1 ? Hbm5Mx8{a.x,a.sx} : Hbm5Mx8{a.hidden,a.sh};
    const size_t tiles=size_t(group_bound(rows))*(W1?hidden_dim/32:latent_dim/16);
    if (packed)
        expert_kernel<W1,Split,Two,true,Independent><<<tile_blocks<Split>(tiles),tile_threads<Split>(),0,s>>>(
            table,a.ids,a.groups,rows,x,a.hidden,a.sh,a.projected,decode_order);
    else
        expert_kernel<W1,Split,Two,false><<<tile_blocks<Split>(tiles),tile_threads<Split>(),0,s>>>(
            table,a.ids,a.groups,rows,x,a.hidden,a.sh,a.projected,decode_order);
    return cudaGetLastError();
}

template<int Pack,bool L4>
cudaError_t multi_input(const void* shortcut,const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,
                   Hbm5Mx8 shared,const Layout& a,bool capture,int rows,cudaStream_t s,
                   const void* prepared) {
    const int blocks=(rows+3)/4*(experts/16)+(rows+4*Pack-1)/(4*Pack)*(hidden_dim/32);
    static_assert(!L4);
    {
        bf_graph_input<4,true,true,1,false,Pack><<<blocks,256,0,s>>>(static_cast<const bf*>(shortcut),
            w.gate,static_cast<const bf*>(w.down),a.logits,capture?a.latent:nullptr,a.x,a.sx,
            shared,w.shared.w1,a.shared_hidden,a.shared_scales,rows,prepared,shared_tiles);
    }
    return cudaGetLastError();
}

// A CTA covers Pack groups of eight tokens and 16 consecutive columns.
// Transpose routed BF16 dots once, then let the shared W2 owner store
// each pair directly. No second K reduction over empty warp partials.
template<int Pack,bool L4>
__global__ void multi_out_kernel(const bf* norm,const bf* up,Hbm5Fp8W up8,Hbm5Mx8 sh,Hbm5Mx8 sw,
                         bf* dst,bf* extra,Hbm5WideWrite write,int rows,unsigned align) {
    constexpr int tokens=Pack*8;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,p=lane&3;
    const int units=(rows+tokens-1)/tokens;
    const int tile=blockIdx.x/units,first=blockIdx.x%units*tokens,base=first+warp;
    const int col=16*tile;
    __shared__ float2 matrix[Pack][8][8];
    if constexpr (!L4) {
        #pragma unroll 1
        for (int i=0;i<Pack;++i) {
            const int t=first+i*8;
            const float2 q=align==2 ? up_column<8,true>(norm,up,t,rows,col)
                                    : up_column<8,false>(norm,up,t,rows,col);
            if (!p) matrix[i][g][warp]=q;
        }
    }
    float2 shared[Pack]={};
    if (base<rows) shared_multi<hidden_dim,Pack,8>(shared,sh,sw,base,rows,tile);
    if constexpr (!L4) __syncthreads();
    #pragma unroll
    for (int i=0;i<Pack;++i) {
        const int row=base+8*i;
        if (row>=rows) break;
        static_assert(!L4);
        const float2 q=matrix[i][warp][g];
        if (!p) {
            moe_out_pair(row,col+g,q.x,shared[i].x,dst,extra,write);
            moe_out_pair(row,col+g+8,q.y,shared[i].y,dst,extra,write);
        }
    }
}
template<int Pack,bool L4>
cudaError_t multi_output(const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,const Layout& a,
                    void* routed,void* shared,Hbm5WideWrite write,int rows,cudaStream_t s,unsigned align) {
    const int blocks=(rows+8*Pack-1)/(8*Pack)*(width/16);
    multi_out_kernel<Pack,L4><<<blocks,256,0,s>>>(a.normalized,static_cast<const bf*>(w.up),
        turbo.up,{a.shared_hidden,a.shared_scales},w.shared.w2,static_cast<bf*>(routed),
        static_cast<bf*>(shared),write,rows,align);
    return cudaGetLastError();
}

// Native BF16 K16 computes each dense
// proposal. Only selected channels use the original FFMA order. The
// margin is empirical. Exact raw comparisons decide whether to proceed.
namespace bfguard {
struct Work {
    const uint4* matrix;
    uint2* x;
    uint4* mask;
    bf* y;
    float margin;
};

template<int K,bool Output>
__global__ void pack(const bf* src,void* dst,int rows) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,lane=i&31;
    constexpr int span=Output ? 16:8;
    const int r=i/(2*K)*span+(lane>>2),j=(i/32)%(K/16)*16+2*(lane&3);
    const auto* u=reinterpret_cast<const unsigned*>(src+min(r,rows-1)*K+j);
    if constexpr (Output) {
        const auto* v=u+4*K;
        static_cast<uint4*>(dst)[i]=make_uint4(u[0],v[0],u[4],v[4]);
    } else static_cast<uint2*>(dst)[i]=make_uint2(u[0],u[4]);
}
template<int K>
cudaError_t weights(const void* src,uint4* dst,int n,cudaStream_t stream) {
    const int count=(n/16)*(2*K);
    pack<K,true><<<count/128,128,0,stream>>>(static_cast<const bf*>(src),dst,n);
    return cudaGetLastError();
}
__device__ __forceinline__ void multiply(float4& d,uint4 a,uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}
__device__ __forceinline__ unsigned propose(Work a,int row,int col,int n,int rows,float y,float energy) {
    const unsigned bits=__float_as_uint(y)&0x7fffffffu;
    const unsigned base=bits&0xffff0000u;
    const float x=__uint_as_float(bits);
    const float hi=__uint_as_float(base|0x8000u);
    const float lo=__uint_as_float(base ? base-0x8000u:0);
    const float gap=fminf(fabsf(x-hi),fabsf(x-lo));
    const bool inspect=row<rows && (!isfinite(y) || !isfinite(energy) ||
                       (a.margin>0.f && !(gap>a.margin*sqrtf(energy))));
    if (row<rows && !inspect) a.y[size_t(row)*n+col]=bf16(y);
    return __ballot_sync(full,inspect);
}
template<int K,int N,int Segment>
__global__ void dense(Work a,int rows,int panels) {
    constexpr int slices=K/16;
    static_assert(slices%(2*Segment)==0);
    const int warp=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    const int t8=warp%panels,n16=warp/panels;
    const auto* w=a.matrix+n16*(2*K)+lane;
    const auto* x=a.x+t8*(2*K)+lane;
    float4 left{},right{},ss{};
    #pragma unroll 1
    for (int j=0;j<slices;j+=2*Segment) {
        #pragma unroll
        for (int side=0;side<2;++side) {
            float4 y{};
            #pragma unroll
            for (int r=0;r<Segment;++r) {
                const int off=32*(j+side*Segment+r);
                multiply(y,w[off],x[off]);
            }
            mx_append(side ? right:left,y);
            ss.x=fmaf(y.x,y.x,ss.x);ss.y=fmaf(y.y,y.y,ss.y);
            ss.z=fmaf(y.z,y.z,ss.z);ss.w=fmaf(y.w,y.w,ss.w);
        }
    }
    mx_append(left,right);
    const int row=t8*8+(lane&3)*2,col=n16*16+(lane>>2);
    const unsigned x0=propose(a,row,  col,  N,rows,left.x,ss.x);
    const unsigned x1=propose(a,row+1,col,  N,rows,left.y,ss.y);
    const unsigned x2=propose(a,row,  col+8,N,rows,left.z,ss.z);
    const unsigned x3=propose(a,row+1,col+8,N,rows,left.w,ss.w);
    if (!lane) a.mask[warp]=make_uint4(x0,x1,x2,x3);
}

template<int K,bool Serial>
__device__ __forceinline__ float ordered(const bf* x,const bf* w) {
    const int lane=threadIdx.x&31;
    float total=0.f;
    if constexpr (Serial) {
        static_assert(K==768);
        const int base=(lane&15)+(lane>=16 ? 512:0);
        #pragma unroll 4
        for (int j=0;j<256;j+=16) total=__fmaf_rn(f32(x[base+j]),f32(w[base+j]),total);
        if (lane<16) {
            #pragma unroll 4
            for (int j=256;j<512;j+=16) total=__fmaf_rn(f32(x[lane+j]),f32(w[lane+j]),total);
        }
        total+=__shfl_xor_sync(full,total,16);
        float dot=0.f;
        #pragma unroll
        for (int i=0;i<16;++i) dot+=__shfl_sync(full,total,i);
        return dot;
    } else {
        #pragma unroll 4
        for (int i=lane;i<K;i+=32) total=__fmaf_rn(f32(x[i]),f32(w[i]),total);
        #pragma unroll
        for (int d=16;d;d>>=1) total+=__shfl_xor_sync(full,total,d);
        return total;
    }
}
template<int K,int N,bool Serial>
__global__ void selected(Work a,const bf* input,const bf* weight,int panels) {
    const int warp=blockIdx.x*4+threadIdx.x/32;
    const int t8=warp%panels,n16=warp/panels;
    const uint4 bits=a.mask[warp];
    #pragma unroll 1
    for (int i=0;i<4;++i) {
        unsigned pending=i==0 ? bits.x:i==1 ? bits.y:i==2 ? bits.z:bits.w;
        while (pending) {
            const int lane=__ffs(pending)-1;
            const int row=t8*8+(lane&3)*2+(i&1);
            const int col=n16*16+(lane>>2)+8*(i>>1);
            float v=ordered<K,Serial>(input+size_t(row)*K,weight+size_t(col)*K);
            if (!(threadIdx.x&31)) a.y[size_t(row)*N+col]=bf16(v);
            pending&=pending-1;
        }
    }
}

template<int K,int N>
cudaError_t project(Work a,const bf* input,const void* raw,int rows,unsigned align,cudaStream_t s) {
    const int panels=(rows+7)/8;
    const int blocks=(N/64)*panels;
    const bf* weight=static_cast<const bf*>(raw);
    pack<K,false><<<panels*(2*K/128),128,0,s>>>(input,a.x,rows);
    if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
    dense<K,N,1><<<blocks,128,0,s>>>(a,rows,panels);
    if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
    if constexpr (K==latent_dim) {
        if (align==2) {
            selected<K,N,true><<<blocks,128,0,s>>>(a,input,weight,panels);
            return cudaGetLastError();
        }
    }
    selected<K,N,false><<<blocks,128,0,s>>>(a,input,weight,panels);
    return cudaGetLastError();
}

// Both inputs have their original BF16 store boundary.
__global__ void output_tail(const bf* y,const bf* ready,bf* dst,bf* extra,Hbm5WideWrite write) {
    const int k=blockIdx.x*256+threadIdx.x;
    moe_out_pair(k/width,k%width,f32(y[k]),f32(ready[k]),dst,extra,write);
}

// The last use of a.projected by sum_norm_kernel completes before
// the next launch on this stream. Reuse that buffer for up projection.
constexpr size_t matrix_bytes=size_t(width)*latent_dim*sizeof(bf);
Work output_stage(const void* prepared,const Layout& a,int rows) {
    const int panels=(rows+7)/8;
    const auto* data=static_cast<const uint8_t*>(prepared)+packed_gate_items*12;
    auto* x=reinterpret_cast<uint2*>(a.projected);
    auto* mask=reinterpret_cast<uint4*>(x+panels*(2*latent_dim));
    auto* y=reinterpret_cast<bf*>(mask+panels*(width/16));
    // At most 17/16 expansion for padding when rows >= 128.
    constexpr size_t per_panel=sizeof(uint2)*2*latent_dim+sizeof(uint4)*(width/16);
    static_assert(17*per_panel+128*width*sizeof(bf)<=128*top*latent_dim*sizeof(bf));
    return {reinterpret_cast<const uint4*>(data),x,mask,y,128*0x1p-24f};
}
cudaError_t outgoing(const Hbm5MoeWeights& w,const void* prepared,const Layout& a,void* routed,
                     void* shared,Hbm5WideWrite wr,int rows,unsigned align,cudaStream_t stream) {
    const auto v=output_stage(prepared,a,rows);
    auto err=project<latent_dim,width>(v,a.normalized,w.up,rows,align,stream);
    if (err!=cudaSuccess) return err;
    static_assert(width%256==0);
    output_tail<<<rows*(width/256),256,0,stream>>>(v.y,a.shared_early,
                         static_cast<bf*>(routed),static_cast<bf*>(shared),wr);
    return cudaGetLastError();
}
} // namespace bfguard

template<bool Turbo>
__global__ void completed_output(const bf* norm,const bf* up,Hbm5Fp8W up8,const bf* ready,
                        bf* dst,bf* extra,Hbm5WideWrite write,int rows,unsigned alignment) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int slab=blockIdx.x%(width/16),col=slab*16;
    cudaTriggerProgrammaticLaunchCompletion();
    {
        const int first=blockIdx.x/(width/16)*8;
        float4 dot{};
        if constexpr(Turbo) {
            float4 sum[1]={};
            #pragma unroll
            for(int k=threadIdx.x/32;k<latent_dim/32;k+=8) {
                auto* v=norm+g*latent_dim+k*32+p*4;
                float peak=0;
                #pragma unroll
                for(int j=0;j<4;++j)peak=fmaxf(peak,fmaxf(fabsf(f32(v[j])),fabsf(f32(v[j+16]))));
                peak=fmaxf(peak,__shfl_xor_sync(full,peak,1));
                peak=fmaxf(peak,__shfl_xor_sync(full,peak,2));
                unsigned exp=ue8m0(peak);
                float inv=inv_ue8m0(exp);
                auto pack=[&](const bf* u){return unsigned(e4m3x2(f32(u[0])*inv,f32(u[1])*inv)) |
                    (unsigned(e4m3x2(f32(u[2])*inv,f32(u[3])*inv))<<16);};
                int t=slab*(latent_dim/32)+k;
                if(reinterpret_cast<const uint8_t*>(up8.scale)==up8.data+width*latent_dim/2) {
                    auto v4=reinterpret_cast<const uint2*>(up8.data)[t*32+lane];
                    constexpr unsigned mask=0x3c3c3c3cu;
                    unsigned s=reinterpret_cast<const uint8_t*>(up8.scale)[t*16+2*g+(p&1)];
                    mx_mma<true>(sum[0],{(v4.x<<2)&mask,(v4.x>>2)&mask,(v4.y<<2)&mask,(v4.y>>2)&mask,s},
                                {pack(v),pack(v+16),exp});
                    continue;
                }
                auto a=reinterpret_cast<const uint4*>(up8.data)[t*32+lane];
                unsigned e=__float_as_uint(__half2float(__ushort_as_half(up8.scale[t*16+2*g+(p&1)])))>>23;
                mx_mma<false>(sum[0],{a.x,a.y,a.z,a.w,e},{pack(v),pack(v+16),exp});
            }
            if(!finish_k<8>(sum))return;
            dot=sum[0];
        } else if (rows-first<=4) {
            if (alignment==2) up_packed<4,true>(dot,norm,up,first,rows,col);
            else up_packed<4,false>(dot,norm,up,first,rows,col);
        } else {
            if (alignment==2) up_packed<8,true>(dot,norm,up,first,rows,col);
            else up_packed<8,false>(dot,norm,up,first,rows,col);
        }
        if (threadIdx.x>=32) return;
        const int row=first+2*p;
        if (row<rows) {
            const auto* b=ready+size_t(row)*width+col+g;
            moe_out_pair(row,col+g,dot.x,f32(b[0]),dst,extra,write);
            moe_out_pair(row,col+g+8,dot.z,f32(b[8]),dst,extra,write);
        }
        if (row+1<rows) {
            const auto* b=ready+size_t(row+1)*width+col+g;
            moe_out_pair(row+1,col+g,dot.y,f32(b[0]),dst,extra,write);
            moe_out_pair(row+1,col+g+8,dot.w,f32(b[8]),dst,extra,write);
        }
    }
}
#include "sm120_shared_panel8.cuh"
#include "sm120_moe_up_wide.cuh"
#include "sm120_shared_w1.cuh"
#include "sm120_moe_down_wide.cuh"
#include "sm120_moe_tiny.cuh"

template<bool Turbo>
cudaError_t finish_early(const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,const Layout& a,const bf* ready,
                    bf* routed,bf* shared,Hbm5WideWrite write,int rows,unsigned align,cudaStream_t s) {
    static_assert(!Turbo);
    const int blocks=(Turbo ? rows:(rows+7)/8)*(width/16);
    completed_output<Turbo><<<blocks,Turbo ? 32:256,0,s>>>(a.normalized,static_cast<const bf*>(w.up),turbo.up,
                                             ready,routed,shared,write,rows,align);
    return cudaGetLastError();
}

template<int Split,bool Turbo,bool L4=false>
cudaError_t prologue(const void* shortcut,const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,
                     Hbm5Mx8 shared,const Layout& a,bool capture,int rows,cudaStream_t s,unsigned source_alignment=16,bool decode=false,int l4_mode=0,bool tiled=false,const void* prepared=nullptr) {
    const int stride=experts/16+(shared.data ? hidden_dim/32 : 0);
    if constexpr (Split==8 && (!Turbo || L4)) {
        if (decode && tiled && rows>=(L4 ? 64:32) && rows<128 && shared.data && (L4 || prepared))
            return multi_input<1,L4>(shortcut,w,turbo,shared,a,capture,rows,s,prepared);
    }
    static_assert(!L4);
    const size_t tiles=size_t((rows+7)/8)*stride;
    const bool ordered=decode || rows<=64;
    const int plan=tiled ? shared_tiles:ordered ? mx8_plan(decode ? 1:rows,hidden_dim,width):0;
    if constexpr (Split==8 && !Turbo) {
        if (!(uintptr_t(w.gate)&7) && !((uintptr_t(shortcut)|uintptr_t(w.down))&3)) {
            // invoke only uses Split=8 for decode or a single physical row.
            // Both shapes select the ordered split and the same shared plan.
            if (tiled && decode && shared.data && rows==8) {
                mxwide::Call v{shared,w.shared.w1,a.shared_hidden,a.shared_scales,rows,
                               hidden_dim,24.f*0x1p-24f};
                shared18::input<<<experts/16+hidden_dim/32,256,0,s>>>(
                    static_cast<const bf*>(shortcut),w.gate,static_cast<const bf*>(w.down),
                    a.logits,capture?a.latent:nullptr,a.x,a.sx,v);
                return cudaGetLastError();
            }
            if (tiled && decode && shared.data && rows<=4)
                return panel_launch<8,true,false,1,true>(shortcut,w,shared,a,capture,rows,s,plan);
            if (prepared && rows>=32 && tiled)
                return panel_launch<8,true,true,2>(shortcut,w,shared,a,capture,rows,s,plan,prepared);
            if (prepared && rows>8)
                return panel_launch<8,true,true>(shortcut,w,shared,a,capture,rows,s,plan,prepared);
            if (!shared.data) return panel_launch<1,true>(shortcut,w,shared,a,capture,rows,s,plan);
            return panel_launch<8,true>(shortcut,w,shared,a,capture,rows,s,plan);
        }
    }
    {
        const auto launch=[&]<bool Ordered>() {
            moe_in_kernel<Split,Turbo,Ordered,L4><<<tile_blocks<Split>(tiles),tile_threads<Split>(),0,s>>>(
                static_cast<const bf*>(shortcut),w.gate,static_cast<const bf*>(w.down),turbo.down,
                a.logits,capture?a.latent:nullptr,a.x,a.sx,shared,w.shared.w1,
                a.shared_hidden,a.shared_scales,rows,stride,source_alignment,plan,l4_mode);
        };
        if constexpr (Split==8) launch.template operator()<true>();
        else if (ordered) launch.template operator()<true>();
        else launch.template operator()<false>();
    }
    return cudaGetLastError();
}

template<int Split,bool Turbo,bool L4=false>
cudaError_t epilogue(const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,const Layout& a,
                     void* routed,void* shared,Hbm5WideWrite write,int rows,cudaStream_t s,unsigned source_alignment=16,bool decode=false,int l4_mode=0,bool tiled=false) {
    const Hbm5Mx8 sh=(shared || write.streams_out) ?
        Hbm5Mx8{a.shared_hidden,a.shared_scales} : Hbm5Mx8{};
    const size_t tiles=size_t((rows+7)/8)*(width/16);
    const bool ordered=decode || rows<=64;
    const int plan=tiled ? shared_tiles:ordered ? mx8_plan(decode ? 1:rows,width,hidden_dim):0;
    if constexpr (Split==8 && (!Turbo || L4)) {
        if (decode && tiled && rows>=32 && rows<=512 && sh.data &&
            (L4 || !((uintptr_t(a.normalized)|uintptr_t(w.up))&15)))
            return multi_output<1,L4>(w,turbo,a,routed,shared,write,rows,s,source_alignment);
    }
    static_assert(!L4);
    {
        const auto launch=[&]<bool Ordered>() {
            moe_out_kernel<Split,Turbo,Ordered,L4><<<tile_blocks<Split>(tiles),tile_threads<Split>(),0,s>>>(
                a.normalized,static_cast<const bf*>(w.up),turbo.up,sh,w.shared.w2,
                static_cast<bf*>(routed),static_cast<bf*>(shared),write,rows,source_alignment,plan,l4_mode);
        };
        if constexpr (Split==8) launch.template operator()<true>();
        else if (ordered) launch.template operator()<true>();
        else launch.template operator()<false>();
    }
    return cudaGetLastError();
}

} // namespace
#include "sm120_physical_panels.cuh"
namespace {

namespace short_span {
cudaError_t execute(const Hbm5Expert* table,const Layout& a,int rows,collective::Plan spans,cudaStream_t s);
}

namespace guard_input {
inline cudaError_t project(const void*,const Hbm5MoeWeights&,Hbm5Mx8,const Layout&,bool,
                           int,const void*,cudaStream_t);
}

#include "sm120_moe_single.cuh"
#include "sm120_moe_n8.cuh"
#include "sm120_moe_n8_wide.cuh"
#include "sm120_moe_bf8.cuh"

cudaError_t invoke(const void* shortcut,const Hbm5Mx8* shared_input,const Hbm5MoeWeights* w,
                   const Hbm5MoeTurbo* turbo,void* routed,void* shared,const Hbm5WideWrite* write,
                   int rows,void* workspace,size_t bytes,const Hbm5MoeDiagnostics* diag,
                   bool packed,cudaStream_t s,int decode_order=0,unsigned source_alignment=16,int l4_mode=0,const void* prepared=nullptr,bool tiled=false,bool guarded=false,Hbm5Fp8W lanes={},
                   const collective::Plan* single=nullptr,bool bf8=false) {
    const Hbm5MoeTurbo fp8=turbo ? *turbo : Hbm5MoeTurbo{};
    const bool with_fp8=fp8.up.data || fp8.up.scale || fp8.down.data || fp8.down.scale;
    if (l4_mode && (!with_fp8 || !packed || unsigned(l4_mode)>2)) return cudaErrorInvalidValue;
    const Hbm5WideWrite wr=write ? *write : Hbm5WideWrite{};
    const Hbm5Mx8 input=shared_input ? *shared_input : Hbm5Mx8{};
    if (!shortcut || !w || !w->gate || !w->router_bias || !w->latent_norm || !w->experts ||
        !valid_workspace(workspace,bytes,hbm5_moe_workspace_bytes(rows)) ||
        (with_fp8 ? (!fp8.up.data || !fp8.up.scale || !fp8.down.data || !fp8.down.scale)
                  : (!w->up || !w->down)) ||
        (write ? (!wr.streams_out || !wr.write_logit || !wr.retention_logit)
               : (!routed || routed==shared)) ||
        (shared_input && (!valid(input) || !valid(w->shared.w1) || !valid(w->shared.w2)
                          || (!write && !shared))))
        return cudaErrorInvalidValue;
    if (single && (!input.data || !packed || l4_mode || prepared || guarded ||
                   lanes.data || lanes.scale || (uintptr_t(shortcut)&7)))
        return cudaErrorInvalidValue;
    if (bf8 && (!single || with_fp8 || ((uintptr_t(w->down)|uintptr_t(w->up))&3)))
        return cudaErrorInvalidValue;
    if (single && !bf8 && (!with_fp8 || ((uintptr_t(fp8.down.data)|uintptr_t(fp8.up.data))&15) ||
        ((uintptr_t(fp8.down.scale)|uintptr_t(fp8.up.scale))&3)))
        return cudaErrorInvalidValue;
    // L4 descriptors use an incompatible layout. Preserve argument validation
    // for historical callers and reject them before the first device launch.
    if (l4_mode) return cudaErrorNotSupported;
    const Hbm5MoeDiagnostics diagnostics=diag ? *diag : Hbm5MoeDiagnostics{};
    const Layout a(workspace,rows,diagnostics);
    // Keep prefill association identical for both precision modes.
    // Graph decode preserves the current high-batch turbo scheduling.
    const bool small=rows==1 || (decode_order && (!with_fp8 || rows<=48));
    cudaError_t err;
    // The projected buffer is dead until W2. It can hold one full
    // two-plane input and a compact list of every down output, even
    // when all guarded positions need the original reduction order.
    const bool joined=single && tiled && !decode_order;
    const bool physical=!single && tiled && !decode_order && rows>256;
    const bool centered=decode_order && tiled && input.data && rows>=64 && rows<=256 &&
                        !with_fp8 && prepared;
    if (bf8)
        err=native8::incoming(shortcut,*w,input,a,rows,s,tiled);
    else if (single)
        err=single16::incoming(shortcut,*w,fp8,input,a,rows,s,tiled,decode_order);
    else if (physical)
        err=physical_panels::incoming(static_cast<const bf*>(shortcut),input,*w,
                                      a,rows,source_alignment,s);
    else if (centered)
        err=guard_input::project(shortcut,*w,input,a,!packed,rows,prepared,s);
    else if (with_fp8)
        err=small ? prologue<8,true>(shortcut,*w,fp8,input,a,!packed,rows,s,source_alignment,decode_order,0,tiled)
                  : prologue<1,true>(shortcut,*w,fp8,input,a,!packed,rows,s,source_alignment,decode_order,0,tiled);
    else
        err=small ? prologue<8,false>(shortcut,*w,fp8,input,a,!packed,rows,s,source_alignment,decode_order,0,tiled,prepared)
                  : prologue<1,false>(shortcut,*w,fp8,input,a,!packed,rows,s,source_alignment,decode_order,0,tiled);
    if (err!=cudaSuccess) return err;
    const bool compact=decode_order && packed && rows>=64 && rows<=128;
    const bool ordered_routes=joined || (decode_order ? (!packed && rows<=8):rows<=64);
    const bool move_shared=decode_order && packed && tiled && input.data &&
                           guarded && rows>=128 && rows<=256;
    // Use a common predicate for marker production and retirement.
    const bool k64=move_shared && (rows==128 || high17::expanded(rows));
    const bool scalar_shared=k64 &&
        !((uintptr_t(a.projected)|uintptr_t(a.normalized)|uintptr_t(w->latent_norm)|
           uintptr_t(diagnostics.weighted_sum))&7);
    const bool side=!single && decode_order && packed && tiled && input.data && rows<=4 &&
        !with_fp8 && !((uintptr_t(w->up)|uintptr_t(a.normalized))&15);
    const bool octet=!single && decode_order && packed && tiled && input.data && rows==8 &&
        !with_fp8 && !((uintptr_t(w->up)|uintptr_t(a.normalized))&15);
    const bool single_octet=single && decode_order && rows==8;
    // Both short guarded widths require Binned Cut=2. The sorted prefix
    // length is in counts[513]. Only the legacy Cut=4 path uses [514].
    const bool short_guard=HBM5_MOE_C1_GUARD && prepared && (octet || (side && rows==4));
    const bool vector_route=short_guard &&
        !((reinterpret_cast<uintptr_t>(a.logits)|reinterpret_cast<uintptr_t>(w->router_bias))&15);
    const bool planned=tree_routes::active(hbm5_route_plan);
    if(planned && rows>=2 && rows<=16) {
        if((err=target_routes(a,w->router_bias,rows,s))!=cudaSuccess)return err;
        if(short_guard || (!side && decode_order && packed && rows==4))
            group_kernel<false,false,0,false,true><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                       a.ids,a.weights,a.groups,rows);
        else if(octet || single_octet)
            group_kernel<false,false,0,false,true,4><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                       a.ids,a.weights,a.groups,rows);
        else if(ordered_routes)
            group_kernel<false,true><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                       a.ids,a.weights,a.groups,rows);
        else
            group_kernel<false><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                  a.ids,a.weights,a.groups,rows);
        if((err=cudaGetLastError())!=cudaSuccess)return err;
    } else if (vector_route && (rows==8 || (rows==4 && decode_order && packed))) {
        if (rows==8)
            short_routing::short_route<8><<<1,1024,0,s>>>(a.logits,w->router_bias,a.ids,a.weights,a.groups);
        else
            short_routing::short_route<4><<<1,1024,0,s>>>(a.logits,w->router_bias,a.ids,a.weights,a.groups);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
    } else if (short_guard && rows==8) {
        group_kernel<true,false,4,false,true><<<1,1024,0,s>>>(a.logits,w->router_bias,a.ids,
                                                               a.weights,a.groups,rows);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
    } else if (octet || single_octet) {
        group_kernel<true,false,4,false,true,4><<<1,1024,0,s>>>(a.logits,w->router_bias,a.ids,
                                                                 a.weights,a.groups,rows);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
    } else if ((!side || short_guard) && decode_order && packed && rows==4) {
        group_kernel<true,false,8,false,true><<<1,1024,0,s>>>(a.logits,w->router_bias,a.ids,
                                                               a.weights,a.groups,rows);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
    } else if (rows>=2 && rows<=16) {
        err=ordered_routes ? small_group<true>(a.logits,w->router_bias,a.ids,a.weights,a.groups,rows,s)
                           : small_group<false>(a.logits,w->router_bias,a.ids,a.weights,a.groups,rows,s);
        if (err!=cudaSuccess) return err;
    } else {
        if (!centered || planned) err=target_routes(a,w->router_bias,rows,s);
        if (err!=cudaSuccess) return err;
        // Ordered packed spans classify each request before merging its
        // expert slabs. execute() owns grouping for this case.
        if (rows>16 && !(ordered_routes && packed)) {
            if (ordered_routes)
                group_kernel<false,true><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                       a.ids,a.weights,a.groups,rows);
            else if (single && decode_order)
                group_kernel<false,false,0,true,false,8><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                                      a.ids,a.weights,a.groups,rows);
            else if (compact)
                group_kernel<false,false,0,true,false,4><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                                      a.ids,a.weights,a.groups,rows);
            else if (decode_order && packed)
                group_kernel<false,false,0,true><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                              a.ids,a.weights,a.groups,rows);
            else
                group_kernel<false><<<1,512,0,s>>>(a.logits,w->router_bias,
                                                  a.ids,a.weights,a.groups,rows);
            if ((err=cudaGetLastError())!=cudaSuccess) return err;
        }
    }
    if (single && decode_order && rows<=8) {
        err=routed_n8::launch(w->experts,a,rows,s);
    } else if (single && decode_order) {
        err=routed_n8::wide(w->experts,a,rows,s);
    } else if (octet) {
        const EarlyProjection op{{a.shared_hidden,a.shared_scales},w->shared.w2,a.shared_early,8,true};
        const int warps=8*top*(hidden_dim/32)+shared_cells<1>(8);
        static_assert(top*(hidden_dim/32)<=latent_dim*sizeof(bf));
        auto* mask=reinterpret_cast<uint8_t*>(a.normalized);
        if (short_guard) {
            constexpr int panels=8;
            static_assert((8*top*(hidden_dim/32))%panels==0);
            eight_panel<panels><<<width/16+8*top*(hidden_dim/32)/panels,panels*32,0,s>>>(
                w->experts,a.groups,{a.x,a.sx},a.hidden,a.sh,op,mask);
        } else eight_bitmap<<<warps/4,128,0,s>>>(w->experts,a.groups,{a.x,a.sx},a.hidden,a.sh,op,mask);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
        // Each group of 5..8 needs four warps per W2 slab. The remaining
        // groups each need one. There are at most 16 such larger groups.
        constexpr int cap=(8*top+(8*top/5)*3)*(latent_dim/16)/4;
        if (short_guard)
            c1guard::paired_slab<<<c1guard::blocks(8),128,0,s>>>(w->experts,a.groups,8,
                {a.hidden,a.sh},a.projected,op,mask,nullptr);
        else octet_sectors<<<cap,128,0,s>>>(w->experts,a.groups,{a.hidden,a.sh},a.projected,mask);
        err=cudaGetLastError();
    } else if (side) {
        const EarlyProjection op{{a.shared_hidden,a.shared_scales},w->shared.w2,a.shared_early,
                                  rows,false};
        if (rows==4) {
            // normalized is unused until reduction of the projected experts.
            static_assert(top*(hidden_dim/32)<=latent_dim*sizeof(bf));
            marked_input<<<4*top*(hidden_dim/128),128,0,s>>>(w->experts,a.groups,
                {a.x,a.sx},a.hidden,a.sh,reinterpret_cast<uint8_t*>(a.normalized));
            err=cudaGetLastError();
        } else err=expert<true,1,true,true>(w->experts,a,rows,true,s);
        if (err!=cudaSuccess) return err;
        if (rows==4) {
            const int blocks=4*top*(latent_dim/16)+shared_cells<1>(4);
            const auto* mask=reinterpret_cast<const uint8_t*>(a.normalized);
            if (short_guard)
                c1guard::paired_slab<<<c1guard::blocks(4)+shared_cells<1>(4)/4,128,0,s>>>(
                    w->experts,a.groups,4,{a.hidden,a.sh},a.projected,op,mask,nullptr);
            else stream_w2<<<blocks/2,64,0,s>>>(w->experts,a.groups,{a.hidden,a.sh},a.projected,op,mask);
            err=cudaGetLastError();
        } else {
            const int blocks=std::min(rows*top,experts)*(latent_dim/16);
            const int extra=shared_cells<1>(rows);
            direct_w2_kernel<4,1><<<(blocks+extra)/2,64,0,s>>>(w->experts,a.ids,a.groups,rows,
                                       {a.hidden,a.sh},a.projected,op);
            err=cudaGetLastError();
        }
    } else if (move_shared) {
        const EarlyProjection op{{a.shared_hidden,a.shared_scales},w->shared.w2,a.shared_early,
                                  rows,true};
        const int active=std::min(rows*top,experts);
        const int wide=std::min(rows*top/(group_width+1),experts);
        const int grid=std::min(shared_cells<16>(rows)/4+(active+3*wide)*(hidden_dim/128),8192);
        auto* mask=reinterpret_cast<uint8_t*>(a.normalized);
        // Keep Cut=2 above 128. Use Pack2 for one to four routes and
        // the contiguous K64 activation layout for every larger owner.
        if (scalar_shared)
            high17::merged_high<2,true><<<grid,128,0,s>>>(w->experts,a.groups,rows,{a.x,a.sx},a.hidden,a.sh,op,mask);
        else if (k64)
            high17::merged_high<2><<<grid,128,0,s>>>(w->experts,a.groups,rows,{a.x,a.sx},a.hidden,a.sh,op,mask);
        else if (compact)
            merged_w1_kernel<2,16,true><<<grid,128,0,s>>>(w->experts,a.groups,rows,{a.x,a.sx},a.hidden,a.sh,op,mask);
        else
            merged_w1_kernel<4,16,true><<<grid,128,0,s>>>(w->experts,a.groups,rows,{a.x,a.sx},a.hidden,a.sh,op,mask);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
        if (rows==128) err=half17::second128(w->experts,a,s);
        else if (k64) err=high17::second<2,8>(w->experts,a,rows,s);
        else if (rows==256)
            err=high17::second<4,4>(w->experts,a,rows,s);
        else err=compact ? compact_w2<2>(w->experts,a,rows,s,2048)
                    : warp_lanes<4,16,true,1>(w->experts,a,rows,s);
#if HBM5_MOE_WIDE_FAMILY
    } else if (decode_order && packed && tiled && input.data && guarded &&
               rows<128 && high17::expanded(rows)) {
        err=width17::shorter(w->experts,a,rows,s);
#endif
    } else if (compact) {
        err=merged_w1<2,true>(w->experts,a,rows,s);
        if (err!=cudaSuccess) return err;
        err=compact_w2<2>(w->experts,a,rows,s,2048);
    } else if (decode_order && packed && rows>128 && rows<=256) {
        err=merged_w1<4,true>(w->experts,a,rows,s);
        if (err!=cudaSuccess) return err;
        err=warp_lanes<4,16,true,1>(w->experts,a,rows,s);
    } else if (decode_order && packed) {
        err=rows>=256 ? merged_w1<2>(w->experts,a,rows,s)
                       : rows>group_width ? merged_w1(w->experts,a,rows,s)
                             : expert<true,1,true,true>(w->experts,a,rows,packed,s);
        if (err!=cudaSuccess) return err;
        if (rows==4) err=four_row_w2<4,4>(w->experts,a,s);
        else if (rows>=256) err=packed_lanes_w2<2,1>(w->experts,a,rows,s);
        else if (rows>=64) err=direct_four_w2(w->experts,a,rows,s);
        else err=split_grouped_w2(w->experts,a,rows,s);
    } else if (ordered_routes && packed && rows>=17) {
        err=short_span::execute(w->experts,a,rows,joined?*single:collective::Plan{nullptr,1,rows,rows},s);
    } else if (ordered_routes) {
        err=ordered_expert<true>(w->experts,a,rows,packed,s,decode_order);
        if (err!=cudaSuccess) return err;
        err=ordered_expert<false>(w->experts,a,rows,packed,s,decode_order);
    } else if (!decode_order && packed && write && rows>=257) {
        if (rows<1024) {
            err=physical_dense::launch<true,2,true>(w->experts,a,rows,s);
            if (err!=cudaSuccess) return err;
            err=physical_dense::launch<false,1,true>(w->experts,a,rows,s);
        } else {
            err=long_route::execute(w->experts,a,rows,s);
        }
    } else {
        // Rows through eight have already selected packed decode or
        // ordered_routes. This fallback always uses the grouped tile.
        err=expert<true,1,true>(w->experts,a,rows,packed,s);
        if (err!=cudaSuccess) return err;
        err=expert<false,1,true>(w->experts,a,rows,packed,s,decode_order);
    }
    if (err!=cudaSuccess) return err;
    if (move_shared) {
        const EarlyProjection op{{a.shared_hidden,a.shared_scales},w->shared.w2,a.shared_early,rows,true};
        if (scalar_shared)
            side17::sum_packed<true><<<side17::blocks(rows),192,0,s>>>(a.projected,a.weights,
                static_cast<const bf*>(w->latent_norm),a.normalized,static_cast<bf*>(diagnostics.weighted_sum),op);
        else
            sum_with_side<<<rows+shared_output::blocks(rows),256,0,s>>>(a.projected,a.weights,
                static_cast<const bf*>(w->latent_norm),a.normalized,static_cast<bf*>(diagnostics.weighted_sum),op);
    } else if (decode_order && rows<=8 &&
               !((uintptr_t(a.projected)|uintptr_t(a.normalized)|uintptr_t(w->latent_norm)|
                  uintptr_t(diagnostics.weighted_sum))&7)) {
        norm17::sum_vec<192><<<rows,192,0,s>>>(a.projected,a.weights,static_cast<const bf*>(w->latent_norm),
            a.normalized,static_cast<bf*>(diagnostics.weighted_sum));
    } else
        sum_norm_kernel<<<rows,256,0,s>>>(a.projected,a.weights,static_cast<const bf*>(w->latent_norm),
            a.normalized,static_cast<bf*>(diagnostics.weighted_sum),decode_order ? 1:rows);
    if ((err=cudaGetLastError())!=cudaSuccess) return err;
    if (bf8)
        return native8::outgoing(*w,a,routed,shared,wr,rows,s,tiled);
    if (single)
        return single16::outgoing(*w,fp8,a,routed,shared,wr,rows,s,tiled,decode_order);
    if (side || octet) {
        auto* dst=static_cast<bf*>(routed);
        auto* aux=static_cast<bf*>(shared);
        return finish_early<false>(*w,fp8,a,a.shared_early,dst,aux,wr,rows,source_alignment,s);
    }
    if (physical)
        return physical_panels::complete(*w,a,routed,shared,wr,rows,source_alignment,s);
    if (guarded && move_shared)
        return bfguard::outgoing(*w,prepared,a,routed,shared,wr,rows,source_alignment,s);
    if (with_fp8)
        return small ? epilogue<8,true>(*w,fp8,a,routed,shared,wr,rows,s,source_alignment,decode_order,0,tiled)
                     : epilogue<1,true>(*w,fp8,a,routed,shared,wr,rows,s,source_alignment,decode_order,0,tiled);
    return small ? epilogue<8,false>(*w,fp8,a,routed,shared,wr,rows,s,source_alignment,decode_order,0,tiled)
                 : epilogue<1,false>(*w,fp8,a,routed,shared,wr,rows,s,source_alignment,decode_order,0,tiled);
}
} // namespace
} // namespace hbm5

extern "C" cudaError_t hbm5_moe_blas_create(Hbm5GdpProjection** out) {
    return Hbm5GdpProjection::create(out);
}
extern "C" cudaError_t hbm5_moe_blas_destroy(Hbm5GdpProjection* ctx) {
    return Hbm5GdpProjection::destroy(ctx);
}
extern "C" cudaError_t hbm5_moe_pack_experts(const Hbm5Expert* table,cudaStream_t stream) {
    using namespace hbm5;
    if (!table) return cudaErrorInvalidValue;
    constexpr int tiles=(hidden_dim+latent_dim)/16;
    pack_experts_kernel<<<dim3(tiles,experts),256,0,stream>>>(table);
    return cudaGetLastError();
}
extern "C" cudaError_t hbm5_route_top10(const float* logits,const float* bias,
                                       int32_t* ids,float* weights,int rows,cudaStream_t stream) {
    if (!logits || !bias || !ids || !weights || !hbm5::shape(rows,hbm5::experts))
        return cudaErrorInvalidValue;
    hbm5::route_kernel<<<rows,256,0,stream>>>(logits,bias,ids,weights,rows);
    return cudaGetLastError();
}
extern "C" size_t hbm5_moe_workspace_bytes(int rows) {
    if (!hbm5::shape(rows,hbm5::width)) return 0;
    return hbm5::Layout(nullptr,rows,{}).bytes;
}
extern "C" cudaError_t hbm5_routed_moe(const void* shortcut,const Hbm5MoeWeights* w,
                                      void* routed,int rows,void* workspace,size_t bytes,
                                      const Hbm5MoeDiagnostics* diag,cudaStream_t stream) {
    return hbm5::invoke(shortcut,nullptr,w,nullptr,routed,nullptr,nullptr,
                        rows,workspace,bytes,diag,false,stream);
}
extern "C" cudaError_t hbm5_moe_forward(const void* shortcut,const Hbm5Mx8* input,
                                       const Hbm5MoeWeights* w,void* routed,void* shared,
                                       int rows,void* workspace,size_t bytes,
                                       const Hbm5MoeDiagnostics* diag,cudaStream_t stream) {
    if (!input) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,nullptr,routed,shared,nullptr,
                        rows,workspace,bytes,diag,false,stream);
}
extern "C" cudaError_t hbm5_moe_fused(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream) {
    return hbm5_moe_fused_ordered(shortcut,input,w,turbo,routed,shared,write,rows,workspace,bytes,stream,0,16);
}
extern "C" cudaError_t hbm5_moe_fused_single(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream, int decode_order,unsigned source_alignment) {
    if (!turbo || !input || unsigned(decode_order)>1 ||
        !(source_alignment==2 || source_alignment==4 || source_alignment==8 || source_alignment==16))
        return cudaErrorInvalidValue;
    const hbm5::collective::Plan single{nullptr,1,rows,rows};
    return hbm5::invoke(shortcut,input,w,turbo,routed,shared,write,rows,workspace,bytes,
                        nullptr,true,stream,decode_order,source_alignment,0,nullptr,decode_order,false,{},&single);
}

extern "C" cudaError_t hbm5_moe_fused_bf8(const void* shortcut,const Hbm5Mx8* input,
                      const Hbm5MoeWeights* w,void* routed,void* shared,const Hbm5WideWrite* write,
                      int rows,void* workspace,size_t bytes,cudaStream_t stream,
                      int decode_order,unsigned source_alignment) {
    if (!input || unsigned(decode_order)>1 ||
        !(source_alignment==2 || source_alignment==4 || source_alignment==8 || source_alignment==16))
        return cudaErrorInvalidValue;
    const hbm5::collective::Plan plan{nullptr,1,rows,rows};
    return hbm5::invoke(shortcut,input,w,nullptr,routed,shared,write,rows,workspace,bytes,
                        nullptr,true,stream,decode_order,source_alignment,0,nullptr,decode_order,
                        false,{},&plan,true);
}

extern "C" cudaError_t hbm5_moe_fused_short_bf8(const void* shortcut,const Hbm5Mx8* input,
                      const Hbm5MoeWeights* tiled,const Hbm5WideWrite* write,int rows,
                      void* workspace,size_t bytes,cudaStream_t stream,
                      unsigned alignment,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan plan{nullptr,1,rows,rows};
    if (spans ? !collective::validate(plan,spans,rows) : (rows<17 || rows>64))
        return cudaErrorInvalidValue;
    if (!input || !tiled || !write ||
        !(alignment==2 || alignment==4 || alignment==8 || alignment==16) ||
        ((uintptr_t(shortcut)|uintptr_t(tiled->gate)|uintptr_t(tiled->shared.w1.data)|
          uintptr_t(tiled->shared.w2.data))&15))
        return cudaErrorInvalidValue;
    return invoke(shortcut,input,tiled,nullptr,nullptr,nullptr,write,rows,workspace,bytes,
                  nullptr,true,stream,0,alignment,0,nullptr,true,false,{},&plan,true);
}

extern "C" cudaError_t hbm5_moe_fused_ordered(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream, int decode_order,unsigned source_alignment) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    if (!input || !(source_alignment==2 || source_alignment==4 ||
                   source_alignment==8 || source_alignment==16)) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,turbo,routed,shared,write,
                        rows,workspace,bytes,nullptr,true,stream,decode_order,source_alignment);
}

extern "C" size_t hbm5_moe_input_bytes(void) {
    return hbm5::packed_gate_items*12;
}

extern "C" cudaError_t hbm5_pack_moe_input(const Hbm5MoeWeights* w,void* storage,size_t bytes,
                                            uint32_t* errors,cudaStream_t stream) {
    if (!w || !w->gate || !w->down || !storage || !errors || bytes<hbm5_moe_input_bytes() ||
        (uintptr_t(w->gate)&7) || (uintptr_t(w->down)&3) || (uintptr_t(storage)&15) ||
        (uintptr_t(errors)&3)) return cudaErrorInvalidValue;
    static_assert(hbm5::packed_gate_items%256==0);
    hbm5::pack_gate_down<<<hbm5::packed_gate_items/256,256,0,stream>>>(
        w->gate,static_cast<const hbm5::bf*>(w->down),storage,errors);
    return cudaGetLastError();
}

// The old slab stays valid for all original entry points, including
// prompt blocks. Only the high-width normal route reads this extension.
extern "C" size_t hbm5_moe_guarded_bytes(void) {
    return hbm5_moe_input_bytes()+hbm5::bfguard::matrix_bytes;
}

extern "C" cudaError_t hbm5_pack_moe_guarded(const Hbm5MoeWeights* w,void* storage,size_t bytes,
                                            uint32_t* errors,cudaStream_t stream) {
    using namespace hbm5;
    if (!w || !w->up || (uintptr_t(w->up)&3) || bytes<hbm5_moe_guarded_bytes())
        return cudaErrorInvalidValue;
    auto err=hbm5_pack_moe_input(w,storage,bytes,errors,stream);
    if (err!=cudaSuccess) return err;
    auto* data=static_cast<uint8_t*>(storage)+hbm5_moe_input_bytes();
    return bfguard::weights<latent_dim>(w->up,reinterpret_cast<uint4*>(data),width,stream);
}

extern "C" cudaError_t hbm5_moe_fused_guarded(const void* shortcut,const Hbm5Mx8* input,
                            const Hbm5MoeWeights* w,const void* prepared,
                            void* routed,void* shared,const Hbm5WideWrite* write,
                            int rows,void* workspace,size_t bytes,cudaStream_t stream,
                            unsigned source_alignment) {
    if (rows<128 || rows>256 || !prepared || (uintptr_t(prepared)&15) ||
        !input || (uintptr_t(shortcut)&3) || !(source_alignment==2 || source_alignment==4 ||
                        source_alignment==8 || source_alignment==16)) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,nullptr,routed,shared,write,rows,workspace,bytes,
                        nullptr,true,stream,1,source_alignment,0,prepared,true,true);
}

extern "C" cudaError_t hbm5_moe_fused_prepared(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const void* prepared,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream,
                                     int decode_order,unsigned source_alignment) {
    if (!prepared || (uintptr_t(prepared)&15) || !input || unsigned(decode_order)>1 ||
        !(source_alignment==2 || source_alignment==4 || source_alignment==8 || source_alignment==16))
        return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,nullptr,routed,shared,write,rows,workspace,bytes,
                        nullptr,true,stream,decode_order,source_alignment,0,prepared);
}

extern "C" cudaError_t hbm5_pack_moe_l4(const void* weights,uint8_t* data,uint16_t* metadata,
                                         int n,int k,uint32_t* errors,cudaStream_t stream) {
    if (!weights || !data || !metadata || !errors || (uintptr_t(data)&15) ||
        (uintptr_t(metadata)&1) || (uintptr_t(weights)&1) || (uintptr_t(errors)&3) ||
        !((n==768 && k==3072) || (n==3072 && k==768))) return cudaErrorInvalidValue;
    auto w=hbm5::moe4::bind_l4(data,metadata);
    hbm5::moe4::pack_l4<<<n*k/512,512,0,stream>>>(static_cast<const hbm5::bf*>(weights),w,k,errors);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_pack_moe_lanes(const void* weights,uint8_t* data,uint16_t* metadata,
                                         int n,int k,uint32_t* errors,cudaStream_t stream) {
    if (!weights || !data || !metadata || !errors || (uintptr_t(data)&15) ||
        (uintptr_t(metadata)&1) || (uintptr_t(weights)&1) || (uintptr_t(errors)&3) ||
        n!=768 || k!=3072) return cudaErrorInvalidValue;
    auto w=hbm5::moe4::bind_l4(data,metadata);
    hbm5::downpack::pack_down_lanes<<<n*k/512,512,0,stream>>>(static_cast<const hbm5::bf*>(weights),w,k,errors);
    return cudaGetLastError();
}


extern "C" cudaError_t hbm5_moe_fused_lanes(const void* shortcut,const Hbm5Mx8* input,
                          const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                          Hbm5Fp8W lanes,void* routed,void* shared,const Hbm5WideWrite* write,
                          int rows,void* workspace,size_t bytes,cudaStream_t stream,unsigned alignment) {
    if (!input || !turbo || !lanes.data || !lanes.scale || (uintptr_t(lanes.data)&15) ||
        (uintptr_t(lanes.scale)&1) || (uintptr_t(shortcut)&7) || rows<128 || rows>256 || (rows&3) ||
        !(alignment==2 || alignment==4 || alignment==8 || alignment==16))
        return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,turbo,routed,shared,write,rows,workspace,bytes,
                        nullptr,true,stream,1,alignment,2,nullptr,true,false,lanes);
}

extern "C" cudaError_t hbm5_moe_fused_l4(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream, int decode_order,unsigned source_alignment) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    if (!input || !(source_alignment==2 || source_alignment==4 ||
                   source_alignment==8 || source_alignment==16)) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,turbo,routed,shared,write,
                        rows,workspace,bytes,nullptr,true,stream,decode_order,source_alignment,2);
}

extern "C" cudaError_t hbm5_moe_fused_l4_float(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream, int decode_order,unsigned source_alignment) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    if (!input || !(source_alignment==2 || source_alignment==4 ||
                   source_alignment==8 || source_alignment==16)) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,turbo,routed,shared,write,
                        rows,workspace,bytes,nullptr,true,stream,decode_order,source_alignment,1);
}

extern "C" cudaError_t hbm5_moe_fused_tiled(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream, int decode_order,unsigned source_alignment,const void* prepared) {
    if (decode_order!=1 || (turbo ? prepared!=nullptr:!prepared || (uintptr_t(prepared)&15))) return cudaErrorInvalidValue;
    if (!input || !(source_alignment==2 || source_alignment==4 ||
                   source_alignment==8 || source_alignment==16)) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,w,turbo,routed,shared,write,
                        rows,workspace,bytes,nullptr,true,stream,decode_order,source_alignment,turbo?2:0,prepared,true);
}

extern "C" cudaError_t hbm5_moe_fused_panels(const void* shortcut,const Hbm5Mx8* input,
                         const Hbm5MoeWeights* tiled,const Hbm5MoeTurbo* turbo,Hbm5Fp8W down_lanes,
                         void* routed,void* shared,const Hbm5WideWrite* write,
                         int rows,void* workspace,size_t bytes,cudaStream_t stream,
                         unsigned source_alignment) {
    if (!input || !tiled || !shortcut || rows<=256 || rows>4096 || (uintptr_t(shortcut)&7) ||
        !(source_alignment==2 || source_alignment==4 || source_alignment==8 || source_alignment==16))
        return cudaErrorInvalidValue;
    if (turbo) {
        if (!down_lanes.data || !down_lanes.scale || (uintptr_t(down_lanes.data)&15) ||
            (uintptr_t(down_lanes.scale)&1) ||
            down_lanes.data==turbo->down.data || !turbo->up.data || !turbo->up.scale)
            return cudaErrorInvalidValue;
    } else if (down_lanes.data || down_lanes.scale) return cudaErrorInvalidValue;
    return hbm5::invoke(shortcut,input,tiled,turbo,routed,shared,write,rows,workspace,bytes,
                        nullptr,true,stream,0,source_alignment,turbo?2:0,nullptr,true,false,down_lanes);
}

namespace hbm5 {
namespace {
namespace together {
using collective::Plan;

// A packed span is still an independent numerical batch. The first pass
// assigns each route the padded eight-expert geometry it had in isolation.
// Keep global route addresses, including the original top-10 rank.
constexpr int temporary_words=experts*3+2;
constexpr int scratch_words=temporary_words+experts;
static_assert(scratch_words*sizeof(int)<=17*latent_dim*sizeof(bf));
static_assert(sizeof(int)==sizeof(int32_t));

__global__ void classify(const int32_t* ids,Groups groups,int rows,Plan info,int* scratch) {
    // The one-dimensional classifier assigns a separate block to each
    // packed request. Projection grids use y for this index.
    const int index=blockIdx.x;
    const int start=info.offsets ? info.offsets[index]:0;
    const int length=info.offsets ? info.offsets[index+1]-start:rows;
    const int tid=threadIdx.x;
    __shared__ int count[experts],first[experts],total;
    count[tid]=0;
    first[tid]=length*top;
    if (!tid) total=0;
    auto* tags=reinterpret_cast<unsigned*>(scratch)+index*experts;
    tags[tid]=0;
    auto* tmp=scratch+info.count*experts+index*temporary_words;
    const Groups local{tmp,nullptr,reinterpret_cast<int2*>(tmp+experts+2)};
    __syncthreads();
    for (int route=tid;route<length*top;route+=experts) {
        const int global=start*top+route;
        const int expert=ids[global];
        if (expert<0) continue;
        const int j=atomicAdd(&count[expert],1);
        groups.slots[expert*rows+start+j]=global;
        atomicMin(&first[expert],route);
    }
    __syncthreads();
    physical_groups(local,count,first,&total,length);
    __syncthreads();
    if (tid<total) {
        const int2 tile=local.tiles[tid];
        const int batch=min(8,total-(tid&~7));
        // start:12, count:7, batch:4, padded:7. Total <=4096.
        tags[tile.x]=(unsigned(start)<<18)|(unsigned(count[tile.x])<<11)|
                     (unsigned(batch)<<7)|unsigned(tile.y);
    }
}

} // namespace together
#include "sm120_short_routes.cuh"
namespace together {

// For all T>=17 the router uses identical K128 groups. BF16
// down projections only change their association across T32. Shared W1
// additionally distinguishes T33..36 from T>=37.
template<bool L4>
__global__ void inputs(const bf* shortcut,const float* gate,const bf* down,Hbm5Fp8W down8,
            float* logits,uint8_t* q,uint8_t* sq,Hbm5Mx8 sx,Hbm5Mx8 sw,uint8_t* sh,
            uint8_t* ssh,int rows,unsigned align,Plan info) {
    const auto span=collective::slice(info,rows);
    const int logical=span.logical;
    const int tile=tile_id<1>();
    const int length=span.end-span.begin;
    const int gate_tiles=(L4 ? length:(length+7)/8)*(experts/16);
    if (tile>=gate_tiles) {
        const int i=tile-gate_tiles;
        const int t=span.begin+(i/(hidden_dim/32))*8;
        if (t<span.end) shared_first_ordered<1>(sx,sw,(i%(hidden_dim/32))*32,t,
                        span.end,sh,ssh,mx8_plan(logical,hidden_dim,width));
        return;
    }
    const int slice=tile%(experts/16),g=(threadIdx.x&31)>>2,p=threadIdx.x&3;
    static_assert(!L4);
    {
        const int t=span.begin+(tile/(experts/16))*8,r=min(t+g,span.end-1);
        const int a=slice*16+g,b=slice*32+g;
        const auto* x=shortcut+size_t(r)*width;
        const bool project=slice<latent_dim/32;
        const bool two=align==16 || (align>=4 && logical<=32);
        float4 acc[3]={};
        if (align==2 && logical>32)
            bf_prefill_input<true,true>(acc,x,gate,down,a,b,p,project,192,128);
        else
            bf_prefill_input<false,true>(acc,x,gate,down,a,b,p,project,two?256:192,128);
        const int row=t+p*2;
        const size_t i=size_t(row)*experts+a;
        if (row<span.end) {logits[i]=acc[0].x;logits[i+8]=acc[0].z;}
        if (row+1<span.end) {logits[i+experts]=acc[0].y;logits[i+experts+8]=acc[0].w;}
        if (project) {
            store_latent(acc[1].x,acc[1].z,acc[2].x,acc[2].z,row,span.end,slice*32,nullptr,q,sq);
            store_latent(acc[1].y,acc[1].w,acc[2].y,acc[2].w,row+1,span.end,slice*32,nullptr,q,sq);
        }
    }
}

// Only 2-byte source alignment changes the up projection's segments at
// T32. Shared W2 always uses K320 with these checkpoint dimensions.
template<bool L4>
__global__ void outputs(const bf* norm,const bf* up,Hbm5Fp8W up8,Hbm5Mx8 sh,Hbm5Mx8 sw,
                        bf* dst,bf* extra,Hbm5WideWrite write,int rows,unsigned align,Plan info) {
    const auto span=collective::slice(info,rows);
    const int tile=tile_id<1>(), t=span.begin+tile/(width/16)*8;
    if (t>=span.end) return;
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3,a=tile%(width/16)*16+g;
    float4 v{};
    static_assert(!L4);
    {
        const int r=min(t+g,span.end-1);
        bf_prefill_up(v,up,norm+size_t(r)*latent_dim,a,p,span.logical,align);
    }
    const float4 u=shared_second_ordered(sh,sw,a,t,span.end,mx8_plan(span.logical,width,hidden_dim));
    const int row=t+2*p;
    if (row<span.end) {
        moe_out_pair(row,a,v.x,u.x,dst,extra,write);
        moe_out_pair(row,a+8,v.z,u.z,dst,extra,write);
    }
    if (row+1<span.end) {
        moe_out_pair(row+1,a,v.y,u.y,dst,extra,write);
        moe_out_pair(row+1,a+8,v.w,u.w,dst,extra,write);
    }
}

template<bool L4>
cudaError_t run(const void* shortcut,Hbm5Mx8 input,const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,
            void* routed,void* shared,Hbm5WideWrite wr,int rows,void* workspace,cudaStream_t s,
            unsigned alignment,Plan info) {
    const Layout a(workspace,rows,{});
    const bool same_panel=info.lo>32 || info.hi<=32;
    Plan first=info;
    if ((same_panel || alignment==16) && collective::uniform(info,hidden_dim,width))
        first={nullptr,1,info.lo,info.hi};
    const int height=first.offsets ? first.hi:rows;
    const int tiles=(L4 ? height:(height+7)/8)*(experts/16)+((height+7)/8)*(hidden_dim/32);
    inputs<L4><<<dim3(tile_blocks<1>(tiles),first.count),tile_threads<1>(),0,s>>>(
        static_cast<const bf*>(shortcut),w.gate,static_cast<const bf*>(w.down),turbo.down,
        a.logits,a.x,a.sx,input,w.shared.w1,a.shared_hidden,a.shared_scales,rows,alignment,first);
    auto err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    err=target_routes(a,w.router_bias,rows,s);
    if (err!=cudaSuccess) return err;
    err=short_span::execute(w.experts,a,rows,info,s);
    if (err!=cudaSuccess) return err;
    // All admitted spans use 32 RMS lanes (the T>=16 policy).
    sum_norm_kernel<<<rows,256,0,s>>>(a.projected,a.weights,static_cast<const bf*>(w.latent_norm),
                                     a.normalized,nullptr,rows);
    if ((err=cudaGetLastError())!=cudaSuccess) return err;
    Plan last=info;
    if (same_panel || alignment!=2) last={nullptr,1,info.lo,info.hi};
    const int outtiles=((last.offsets ? last.hi:rows)+7)/8*(width/16);
    outputs<L4><<<dim3(tile_blocks<1>(outtiles),last.count),tile_threads<1>(),0,s>>>(
        a.normalized,static_cast<const bf*>(w.up),turbo.up,Hbm5Mx8{a.shared_hidden,a.shared_scales},
        w.shared.w2,static_cast<bf*>(routed),static_cast<bf*>(shared),wr,rows,alignment,last);
    return cudaGetLastError();
}

} // namespace together
#include "sm120_short_panels.cuh"
#include "sm120_shared_decode.cuh"
} // namespace
} // namespace hbm5

extern "C" cudaError_t hbm5_moe_fused_prefill(const void* shortcut,const Hbm5Mx8* input,
                             const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                             void* routed,void* shared,const Hbm5WideWrite* write,
                             int rows,void* workspace,size_t bytes,cudaStream_t s,
                             unsigned alignment,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan info{};
    if (!collective::validate(info,spans,rows) || !(alignment==2 || alignment==4 ||
        alignment==8 || alignment==16) || !shortcut || !w || !w->gate || !w->router_bias ||
        !w->experts || !w->latent_norm || !input || !valid(*input) || !valid(w->shared.w1) ||
        !valid(w->shared.w2) || !valid_workspace(workspace,bytes,hbm5_moe_workspace_bytes(rows)) ||
        (write ? (!write->streams_out || !write->write_logit || !write->retention_logit)
               : (!routed || !shared || routed==shared))) return cudaErrorInvalidValue;
    const Hbm5WideWrite wr=write ? *write:Hbm5WideWrite{};
    if (turbo) {
        if (!turbo->up.data || !turbo->up.scale || !turbo->down.data || !turbo->down.scale)
            return cudaErrorInvalidValue;
        return cudaErrorNotSupported;
    }
    if (!w->up || !w->down) return cudaErrorInvalidValue;
    return together::run<false>(shortcut,*input,*w,{},routed,shared,wr,rows,
                                 workspace,s,alignment,info);
}

extern "C" cudaError_t hbm5_moe_fused_short(const void* shortcut,const Hbm5Mx8* input,
                            const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                            Hbm5Fp8W lane,Hbm5Mx8 original_w1,const Hbm5WideWrite* write,int rows,
                            void* workspace,size_t bytes,cudaStream_t s,
                            unsigned align,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan info{nullptr,1,rows,rows};
    if (spans ? !collective::validate(info,spans,rows) : (rows<17 || rows>64))
        return cudaErrorInvalidValue;
    if (!shortcut || !input || !valid(*input) || !valid(original_w1) || !w || !w->gate || !w->router_bias ||
        !w->latent_norm || !w->experts || !valid(w->shared.w1) || !valid(w->shared.w2) ||
        !write || !write->streams_out || !write->write_logit || !write->retention_logit ||
        !(align==2 || align==4 || align==8 || align==16) ||
        ((uintptr_t(shortcut)|uintptr_t(w->gate)|uintptr_t(w->shared.w1.data)|
          uintptr_t(w->shared.w2.data))&15) ||
        !valid_workspace(workspace,bytes,hbm5_moe_workspace_bytes(rows)))
        return cudaErrorInvalidValue;
    const auto* x=static_cast<const bf*>(shortcut);
    if (turbo && !lane.data && !lane.scale)
        return invoke(shortcut,input,w,turbo,nullptr,nullptr,write,rows,workspace,bytes,
                      nullptr,true,s,0,align,0,nullptr,true,false,{},&info);
    if (turbo) {
        if (!turbo->down.data || !turbo->down.scale || !turbo->up.data ||
            !turbo->up.scale || !lane.data || !lane.scale || lane.data==turbo->down.data ||
            ((uintptr_t(lane.data)|uintptr_t(turbo->up.data)|uintptr_t(turbo->down.data))&15))
            return cudaErrorInvalidValue;
        return cudaErrorNotSupported;
    }
    if (lane.data || lane.scale || !w->up || !w->down ||
        ((uintptr_t(w->up)|uintptr_t(w->down))&3))return cudaErrorInvalidValue;
    return short_panels::run<false>(x,*input,*w,{},{},original_w1,*write,rows,align,info,workspace,s);
}

__global__ void router_bf16(const float* src,uint16_t* dst) {
    int i=blockIdx.x*256+threadIdx.x;
    const int k=i%3072,row=i/3072;
    // One uint4 for each lane of m16n8k16 in register operand order.
    int lane=(row%8)*4+(k%8)/2;
    int component=(row%16)/8+2*((k%16)/8);
    dst[(((row/16)*192+k/16)*32+lane)*8+component*2+(k&1)]=__float_as_uint(src[i])>>16;
}
cudaError_t pack_router_bf16(const float* src,uint16_t* dst,cudaStream_t s) {
    router_bf16<<<512*3072/256,256,0,s>>>(src,dst);
    return cudaGetLastError();
}
#include "moe_split17.cuh"
