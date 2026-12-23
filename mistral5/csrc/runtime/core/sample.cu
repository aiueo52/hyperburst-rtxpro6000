#include "cycle.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cfloat>

namespace hbm5::native {
namespace {
constexpr int threads=256, tile=vocabulary/sample_tiles, lane_items=tile/threads;
static_assert(tile==2048 && lane_items==8);
constexpr unsigned full=0xffffffffu;

struct Plan {
    Sampling run;
    Distribution dist,draft;
    SampleScratch work;
    Purpose kind;
    int step;
    int rank_count=0;
    __device__ int stride() const { return kind==Purpose::Target ? run.nodes : 1; }
    __device__ int branch(int i) const {
        // Different in-flight leaves at the same depth may re-use the
        // parent's prefix. Their own draws use disjoint random counters.
        return kind==Purpose::Target && run.tree_position && i%run.nodes>run.rejection_depth ?
               i%run.nodes : (i/stride())%run.branches;
    }
    __device__ int absolute_next(int i) const {
        return run.tree_position ? run.tree_position[i]+1 : state(i).length+1+i%run.nodes;
    }
    __device__ int tiles() const {return dist.columns/tile;}
    __device__ int token(int j) const {
        return dist.inverse && j>=draft_common ? dist.ids[j] : j;
    }
    __device__ int alternatives() const {return rank_count ? rank_count:run.tree_position ? 3 : run.branches;}
    __device__ const Sequence& state(int i) const {
        return run.seq[run.slots[i/(run.branches*stride())]];
    }
    __device__ bool rejection(int i) const {
        return kind==Purpose::Target && (i%run.nodes)<run.rejection_depth;
    }
    __device__ int proposal(int i) const {
        return (i%run.nodes)*(run.batch*run.branches)+i/run.nodes;
    }
    __device__ float* weights(int i) const {return dist.scores+size_t(i)*dist.columns;}
    __device__ double draft_mass(int q,int token) const {
        // Both the acceptance test and all 262,144 residual entries use
        // the same reverse lookup. Unrepresented IDs have exactly zero q.
        const int col=draft_column(token,draft.columns,draft.inverse);
        if (col<0) return 0.;
        if (col>=draft.columns || (draft.inverse && col>=draft_common && draft.ids[col]!=token)) {
            atomicOr(run.errors,ERR_SAMPLE);
            return 0.;
        }
        return draft.scores[size_t(q)*draft.columns+col]/draft.rows[q].total;
    }
    __device__ double* chunks(int i) const {return work.parts+i*sample_tiles;}
    __device__ double mass(int i,int token) const {
        double e=weights(i)[token];
        if (!rejection(i)) return e;
        // For filtered target weight zero the exact positive residual
        // is zero, even when q has support here.
        if (e==0.) return 0.;
        int q=proposal(i);
        return residual_mass(e/dist.rows[i].total,draft_mass(q,token));
    }
};

__device__ __forceinline__ Pick warp_best(Pick a) {
    #pragma unroll
    for (int i=16;i>0;i/=2) {
        Pick b{__shfl_xor_sync(full,a.score,i),__shfl_xor_sync(full,a.id,i)};
        if (better(b,a)) a=b;
    }
    return a;
}
__device__ __forceinline__ Pick best(Pick a,Pick* partial) {
    int t=threadIdx.x;
    a=warp_best(a);
    if ((t&31)==0) partial[t/32]=a;
    __syncthreads();
    if (t<32) {
        a=t<threads/32 ? partial[t] : Pick{-CUDART_INF_F,vocabulary};
        a=warp_best(a);
        if (t==0) partial[0]=a;
    }
    __syncthreads();
    Pick result=partial[0];
    __syncthreads();
    return result;
}
__device__ __forceinline__ double warp_sum(double x) {
    #pragma unroll
    for (int i=16;i>0;i/=2) x+=__shfl_xor_sync(full,x,i);
    return x;
}
__device__ __forceinline__ double sum(double x,double* partial) {
    int t=threadIdx.x;
    x=warp_sum(x);
    if ((t&31)==0) partial[t/32]=x;
    __syncthreads();
    if (t<32) {
        x=warp_sum(t<threads/32 ? partial[t] : 0.);
        if (!t) partial[0]=x;
    }
    __syncthreads();
    return partial[0];
}

// Exactly W distinct best raw scores, including ties. Each chunk contributes
// its W best, which is sufficient for the global W best. Truncation is never
// used for computing the actual primary or residual distributions.
template<bool siblings>
__global__ void maxima(Plan p) {
    __shared__ Pick shared[threads/32];
    const int n=siblings?p.alternatives():1;
    int row=blockIdx.y;
    const float* x=p.weights(siblings?row*p.run.branches:row);
    int base=blockIdx.x*tile;
    Pick bound{CUDART_INF_F,-1};
    for (int j=0;j<n;++j) {
        Pick choice{-CUDART_INF_F,vocabulary};
        #pragma unroll
        for (int k=0;k<lane_items;++k) {
            const int id=base+int(threadIdx.x)+k*threads;
            Pick a{x[id],p.token(id)};
            if (!isfinite(a.score)) {atomicOr(p.run.errors,ERR_LOGITS); continue;}
            if ((!siblings || better(bound,a)) && better(a,choice)) choice=a;
        }
        bound=best(choice,shared);
        if (!threadIdx.x) p.work.candidates[(row*n+j)*p.tiles()+blockIdx.x]=bound;
    }
}
template<bool siblings>
__global__ void finish_max(Plan p) {
    __shared__ Pick shared[threads/32];
    const int n=siblings?p.alternatives():1;
    int row=blockIdx.x;
    const Pick* list=p.work.candidates+row*n*p.tiles();
    Pick bound{CUDART_INF_F,-1};
    for (int j=0;j<n;++j) {
        Pick choice{-CUDART_INF_F,vocabulary};
        for (int i=threadIdx.x;i<p.tiles()*n;i+=threads) {
            Pick a=list[i];
            if ((!siblings || better(bound,a)) && better(a,choice)) choice=a;
        }
        bound=best(choice,shared);
        if (!threadIdx.x) {
            if (bound.id>=vocabulary) {atomicOr(p.run.errors,ERR_LOGITS); bound={0,0};}
            if (siblings) {
                p.work.siblings[row*n+j]=bound.id;
                if (p.work.scores) p.work.scores[row*n+j]=bound.score;
            }
            else {
                p.dist.rows[row]=Sample{1.,0,bound,bound.id,0};
                if (p.work.compact_rows) p.work.compact_rows[row]={0,0,0ULL,0ULL};
            }
        }
    }
}

// Ranking is purely a property of the raw logits. The winner retains its
// original bits, including the sign of zero. The primary and both sibling
// IDs are ordered by actual mapped token ID when scores are equal.
struct Leaders {
    Pick a,b,c;
};
__device__ __forceinline__ Pick missing() {
    return Pick{-CUDART_INF_F,vocabulary};
}
__device__ __forceinline__ void insert_pick(Leaders& top,Pick value) {
    bool first=better(value,top.a);
    Pick carry=first?top.a:value;
    top.a=first?value:top.a;
    bool second=better(carry,top.b);
    Pick last=second?top.b:carry;
    top.b=second?carry:top.b;
    if (better(last,top.c)) top.c=last;
}
__device__ __forceinline__ unsigned rank_key(Pick value) {
    unsigned bits=__float_as_uint(value.score);
    if (!(bits&0x7fffffffU)) bits=0;
    return bits^((bits>>31)?0xffffffffU:0x80000000U);
}
__device__ __forceinline__ Pick rank_peak(Pick value) {
    const unsigned key=rank_key(value);
    const unsigned peak=__reduce_max_sync(full,key);
    const int id=__reduce_min_sync(full,key==peak ? value.id:vocabulary);
    // Distinct columns are a bijection to their mapped IDs. The only
    // repeated ID is the all-missing sentinel, whose bits agree.
    const unsigned bits=__reduce_or_sync(full,value.id==id ? __float_as_uint(value.score):0U);
    return Pick{__uint_as_float(bits),id};
}
__device__ __forceinline__ void consume(Leaders& lane,Pick peak) {
    if (lane.a.id==peak.id) {
        lane.a=lane.b;
        lane.b=lane.c;
    }
}
__device__ __forceinline__ Leaders warp_leaders(Leaders lane) {
    Pick a=rank_peak(lane.a);
    consume(lane,a);
    Pick b=rank_peak(lane.a);
    consume(lane,b);
    return {a,b,rank_peak(lane.a)};
}
// Each of the 32 tiles owns 1,024 raw draft scores. A row uses 96 of
// the 128 existing Pick slots, including for paired DP siblings.
constexpr int rank_tiles=32,rank_warps=threads/32;
static_assert(shortlist==rank_tiles*threads*4 && 3*rank_tiles<=sample_tiles);
__global__ void tree_fragments(Plan p) {
    __shared__ Pick partial[3*rank_warps];
    const int row=blockIdx.y, lane=threadIdx.x%32, warp=threadIdx.x/32;
    const float* raw=p.weights(row);
    Leaders best{missing(),missing(),missing()};
    bool bad=false;
    #pragma unroll
    for (int j=0;j<8;++j) {
        const int col=(int(blockIdx.x)*4+(j&3)+(j>>2)*rank_tiles*4)*threads+threadIdx.x;
        if (col>=p.dist.columns) continue;
        const float s=raw[col];
        if (isfinite(s)) insert_pick(best,{s,p.token(col)});
        else bad=true;
    }
    if (__any_sync(full,bad) && !lane) atomicOr(p.run.errors,ERR_LOGITS);
    Leaders group=warp_leaders(best);
    if (!lane) {
        partial[warp]=group.a;
        partial[warp+rank_warps]=group.b;
        partial[warp+2*rank_warps]=group.c;
    }
    __syncthreads();
    if (!warp) {
        Leaders next{missing(),missing(),missing()};
        if (lane<rank_warps)
            next={partial[lane],partial[lane+rank_warps],partial[lane+2*rank_warps]};
        Leaders tile_best=warp_leaders(next);
        if (!lane) {
            Pick* dst=p.work.candidates+row*(rank_tiles*3)+blockIdx.x;
            dst[0]=tile_best.a;
            dst[rank_tiles]=tile_best.b;
            dst[2*rank_tiles]=tile_best.c;
        }
    }
}
__global__ void tree_peaks(Plan p) {
    const int row=blockIdx.x;
    const Pick* src=p.work.candidates+row*(rank_tiles*3)+threadIdx.x;
    Leaders top=warp_leaders({src[0],src[rank_tiles],src[2*rank_tiles]});
    if (!threadIdx.x) {
        #pragma unroll
        for (int j=0;j<3;++j) {
            Pick value=j==0?top.a:j==1?top.b:top.c;
            if (value.id>=vocabulary) {
                atomicOr(p.run.errors,ERR_LOGITS);
                value={0,0};
            }
            p.work.siblings[3*row+j]=value.id;
            if (p.work.scores) p.work.scores[3*row+j]=value.score;
            // Released DP proposals only use ranks, never a distribution.
            if (!j && p.run.rejection_depth)
                p.dist.rows[row]=Sample{1.,0,value,value.id,0};
            if (!j && p.work.compact_rows)
                p.work.compact_rows[row]={0,0,0ULL,0ULL};
        }
    }
}
void tree_ranks(Plan p,int rows,cudaStream_t stream) {
    tree_fragments<<<dim3(rank_tiles,rows),threads,0,stream>>>(p);
    tree_peaks<<<rows,32,0,stream>>>(p);
}

// Multi-SM fast path for min-p, top-k and nucleus filtering.
// Collects surviving nonzero mass entries across all 2048-column tiles in one
// parallel pass; when at most compact_cap tokens survive (covering min_p > 0
// and bounded nucleus tails at min_p == 0), top-k and nucleus cutoffs are
// solved directly in registers/shared memory without single-CTA full scans.
__global__ void exp_collect(Plan p) {
    __shared__ double partial[threads/32];
    const int i=blockIdx.y;
    const auto& s=p.state(i);
    if (s.temperature==0.f) return;
    const bool need_topk=s.top_k>0 && s.top_k<p.dist.columns;
    const bool need_topp=s.top_p<1.f;
    const bool do_collect=(need_topk || need_topp) && p.work.compact && p.work.compact_rows;
    float* x=p.weights(i);
    float tau=s.temperature;
    if (p.kind==Purpose::Draft && s.draft_gamma!=1.f)
        tau=fminf(FLT_MAX,fmaxf(__int_as_float(1),tau*s.draft_gamma));
    const float peak=p.dist.rows[i].best.score;
    const float theta=(!need_topk && need_topp)
        ? float(double(1.f-s.top_p)/(4.0*double(p.dist.columns)))
        : 0.f;
    double local=0.;
    #pragma unroll
    for (int k=0;k<lane_items;++k) {
        const int j=blockIdx.x*tile+threadIdx.x+k*threads;
        const float raw=x[j];
        const uint32_t raw_bits=__float_as_uint(raw);
        float e=expf(__fdiv_rn(raw-peak,tau));
        e=e>=s.min_p ? e : 0.f;
        if (!need_topk) {
            x[j]=e;
            local+=e;
        }
        const bool keep=do_collect && e>0.f && (need_topk || e>theta);
        const unsigned mask=__ballot_sync(full,keep);
        if (mask) {
            const int lane=threadIdx.x&31;
            const int leader=__ffs(mask)-1;
            int base_idx=0;
            if (lane==leader)
                base_idx=atomicAdd(&p.work.compact_rows[i].count,__popc(mask));
            base_idx=__shfl_sync(full,base_idx,leader);
            const int slot_idx=base_idx+__popc(mask&((1u<<lane)-1u));
            if (keep && slot_idx<compact_cap)
                p.work.compact[size_t(i)*compact_cap+slot_idx]={raw_bits,e,j,p.token(j)};
        }
    }
    if (!need_topk) {
        double total=sum(local,partial);
        if (!threadIdx.x) p.chunks(i)[blockIdx.x]=total;
    }
}

__global__ void solve_compact(Plan p) {
    __shared__ double bins[256],partial[threads/32],need_mass,saved_total,init_need;
    __shared__ int hist[256],need_k,ambiguous;
    __shared__ uint64_t prefix;
    const int i=blockIdx.x,t=threadIdx.x;
    auto& cr=p.work.compact_rows[i];
    const auto& s=p.state(i);
    const bool need_topk=s.top_k>0 && s.top_k<p.dist.columns;
    const bool need_topp=s.top_p<1.f;
    if (s.temperature==0.f || (!need_topk && !need_topp)) {
        if (!t) cr.mode=0;
        return;
    }
    const int count=cr.count;
    if (!p.work.compact || count<=0 || count>compact_cap) {
        if (!t) cr.mode=2;
        return;
    }
    const CompactItem* items=p.work.compact+size_t(i)*compact_cap;
    uint64_t k_prefix=0;
    if (need_topk && count>s.top_k) {
        if (!t) { need_k=s.top_k; prefix=0; }
        for (int shift=48;shift>=0;shift-=8) {
            hist[t]=0;
            __syncthreads();
            const uint64_t mask=~uint64_t{0}<<(shift+8);
            for (int k=t;k<count;k+=threads) {
                const auto item=items[k];
                const auto key=logit_key(item.raw_bits,item.token);
                if ((key&mask)==prefix) atomicAdd(hist+((key>>shift)&255),1);
            }
            __syncthreads();
            if (!t) {
                for (int k=255;k>=0;--k) {
                    if (need_k<=hist[k]) { prefix|=uint64_t(k)<<shift; break; }
                    need_k-=hist[k];
                }
            }
            __syncthreads();
        }
        k_prefix=prefix;
    }
    uint64_t p_cutoff=0;
    if (need_topp) {
        double local_mass=0.;
        if (need_topk) {
            for (int k=t;k<count;k+=threads) {
                const auto item=items[k];
                if (logit_key(item.raw_bits,item.token)>=k_prefix)
                    local_mass+=double(item.mass);
            }
        }
        const double summed=need_topk ? sum(local_mass,partial) : 0.;
        if (!t) {
            double total=summed;
            if (!need_topk) {
                total=0.;
                for (int k=0;k<p.tiles();++k) total+=p.chunks(i)[k];
            }
            saved_total=total;
            init_need=total*s.top_p;
            need_mass=init_need;
            prefix=0;
            ambiguous=0;
        }
        for (int shift=48;shift>=0;shift-=8) {
            bins[t]=0.;
            __syncthreads();
            const uint64_t mask=~uint64_t{0}<<(shift+8);
            for (int k=t;k<count;k+=threads) {
                const auto item=items[k];
                if (need_topk && logit_key(item.raw_bits,item.token)<k_prefix) continue;
                if (!(item.mass>0.f)) continue;
                const uint64_t key=mass_key(__float_as_uint(item.mass),item.token);
                if ((key&mask)==prefix) atomicAdd(bins+((key>>shift)&255),double(item.mass));
            }
            __syncthreads();
            if (!t) {
                int k=mass_digit(bins,need_mass);
                if (k<0) { atomicOr(p.run.errors,ERR_SAMPLE); k=0; }
                prefix|=uint64_t(k)<<shift;
            }
            __syncthreads();
        }
        p_cutoff=prefix;
        if (need_topk) {
            // When top_k is active, insertion-order FP64 summation could differ by a few
            // ULPs from tile-ordered summation. If init_need lands near a cumulative token
            // mass boundary, fall back to mode 2 for exact tile-ordered dense filtering.
            double local_above=0.,local_at=0.;
            for (int k=t;k<count;k+=threads) {
                const auto item=items[k];
                if (logit_key(item.raw_bits,item.token)<k_prefix) continue;
                if (!(item.mass>0.f)) continue;
                const uint64_t key=mass_key(__float_as_uint(item.mass),item.token);
                if (key>p_cutoff) local_above+=double(item.mass);
                else if (key==p_cutoff) local_at+=double(item.mass);
            }
            const double above=sum(local_above,partial);
            const double at=sum(local_at,partial);
            if (!t) {
                const double eps=0x1p-36*saved_total;
                const bool near_lo=above>0. && init_need<=above+eps;
                const bool near_hi=(above+at+eps<saved_total) && (init_need+eps>=above+at);
                ambiguous=(!(at>0.) || near_lo || near_hi) ? 1 : 0;
            }
            __syncthreads();
            if (ambiguous) {
                if (!t) {
                    p.dist.rows[i].cutoff=0;
                    cr.mode=2;
                }
                return;
            }
        }
        if (!t) p.dist.rows[i].cutoff=p_cutoff;
    }
    if (!t) {
        cr.k_prefix=k_prefix;
        cr.p_cutoff=p_cutoff;
        cr.mode=1;
    }
}

__global__ void apply_compact(Plan p) {
    __shared__ double partial[threads/32];
    const int i=blockIdx.y;
    const CompactRow cr=p.work.compact_rows[i];
    if (cr.mode!=1) return;
    const auto& s=p.state(i);
    const bool need_topk=s.top_k>0 && s.top_k<p.dist.columns;
    const bool need_topp=s.top_p<1.f;
    float* x=p.weights(i);
    float tau=s.temperature;
    if (p.kind==Purpose::Draft && s.draft_gamma!=1.f)
        tau=fminf(FLT_MAX,fmaxf(__int_as_float(1),tau*s.draft_gamma));
    const float peak=p.dist.rows[i].best.score;
    double local=0.;
    #pragma unroll
    for (int k=0;k<lane_items;++k) {
        const int j=blockIdx.x*tile+threadIdx.x+k*threads;
        float v;
        if (need_topk) {
            const float raw=x[j];
            if (logit_key(__float_as_uint(raw),p.token(j))<cr.k_prefix) v=0.f;
            else {
                const float e=expf(__fdiv_rn(raw-peak,tau));
                v=e>=s.min_p ? e : 0.f;
            }
        } else {
            v=x[j];
        }
        if (need_topp && v>0.f && mass_key(__float_as_uint(v),p.token(j))<cr.p_cutoff) v=0.f;
        x[j]=v;
        local+=v;
    }
    const double total=sum(local,partial);
    if (!threadIdx.x) p.chunks(i)[blockIdx.x]=total;
}

// Optional top-k truncation is applied before min-p and nucleus filtering.
// Ranking raw logits avoids tie changes from exponent underflow or rounding.
__global__ void truncate_k(Plan p) {
    int row=blockIdx.x,t=threadIdx.x;
    if (p.work.compact && p.work.compact_rows && p.work.compact_rows[row].mode!=2) return;
    const auto& s=p.state(row);
    if (s.top_k<=0 || s.top_k>=p.dist.columns || s.temperature==0) return;
    __shared__ int hist[256],need;
    __shared__ uint64_t prefix;
    if (!t) {need=s.top_k;prefix=0;}
    float* x=p.weights(row);
    for (int shift=48;shift>=0;shift-=8) {
        hist[t]=0;
        __syncthreads();
        const uint64_t mask=~uint64_t{0}<<(shift+8);
        for (int k=t;k<p.dist.columns;k+=threads) {
            const auto key=logit_key(__float_as_uint(x[k]),p.token(k));
            if ((key&mask)==prefix) atomicAdd(hist+((key>>shift)&255),1);
        }
        __syncthreads();
        if (!t) {
            for (int k=255;k>=0;--k) {
                if (need<=hist[k]) {prefix|=uint64_t(k)<<shift;break;}
                need-=hist[k];
            }
        }
        __syncthreads();
    }
    // This transient marker is consumed immediately by exponentiate.
    // A finite sentinel could regain mass at extreme native temperatures.
    for (int k=t;k<p.dist.columns;k+=threads)
        if (logit_key(__float_as_uint(x[k]),p.token(k))<prefix) x[k]=-CUDART_INF_F;
}

__global__ void exponentiate(Plan p) {
    __shared__ double partial[threads/32];
    int i=blockIdx.y;
    auto& s=p.state(i);
    if (p.work.compact && p.work.compact_rows) {
        if (p.work.compact_rows[i].mode!=2) return;
        if (!(s.top_k>0 && s.top_k<p.dist.columns)) return;
    }
    if (s.temperature==0) return;
    auto* x=p.weights(i);
    // Scale once, before min-p and nucleus. Both rejection paths read
    // these very same weights and their saved FP64 normalizer. Preserve
    // finite positive temperatures even at the native API range limits.
    float tau=s.temperature;
    if (p.kind==Purpose::Draft && s.draft_gamma!=1.f)
        tau=fminf(FLT_MAX,fmaxf(__int_as_float(1),tau*s.draft_gamma));
    float peak=p.dist.rows[i].best.score;
    double local=0;
    #pragma unroll
    for (int k=0;k<lane_items;++k) {
        int j=blockIdx.x*tile+threadIdx.x+k*threads;
        float e=expf(__fdiv_rn(x[j]-peak,tau));
        e=e>=s.min_p?e:0.f;
        x[j]=e;
        local+=e;
    }
    double total=sum(local,partial);
    if (!threadIdx.x) p.chunks(i)[blockIdx.x]=total;
}

// This branch is inactive for top_p=1, the normal Mistral setting. No
// vocabulary cap. Use the 32-bit mass followed by 24 bits of inverse ID.
__global__ void nucleus(Plan p) {
    __shared__ double bins[256],need;
    __shared__ uint64_t prefix;
    int i=blockIdx.x, t=threadIdx.x;
    if (p.work.compact && p.work.compact_rows && p.work.compact_rows[i].mode!=2) return;
    const auto& s=p.state(i);
    if (s.temperature==0 || s.top_p==1) return;
    if (t==0) {
        double total=0;
        for (int k=0;k<p.tiles();++k) total+=p.chunks(i)[k];
        need=total*s.top_p;
        prefix=0;
    }
    const float* x=p.weights(i);
    for (int shift=48;shift>=0;shift-=8) {
        bins[t]=0;
        __syncthreads();
        const uint64_t mask=~uint64_t{0}<<(shift+8);
        for (int k=t;k<p.dist.columns;k+=threads) {
            float v=x[k];
            if (!(v>0)) continue;
            uint64_t key=mass_key(__float_as_uint(v),p.token(k));
            if ((key&mask)==prefix) atomicAdd(bins+((key>>shift)&255),double(v));
        }
        __syncthreads();
        if (!t) {
            int k=mass_digit(bins,need);
            if (k<0) {atomicOr(p.run.errors,ERR_SAMPLE); k=0;}
            prefix|=uint64_t(k)<<shift;
        }
        __syncthreads();
    }
    if (!t) p.dist.rows[i].cutoff=prefix;
}

__global__ void trim(Plan p) {
    __shared__ double partial[threads/32];
    int i=blockIdx.y;
    if (p.work.compact && p.work.compact_rows && p.work.compact_rows[i].mode!=2) return;
    auto& s=p.state(i);
    if (s.temperature==0 || s.top_p==1) return;
    uint64_t cutoff=p.dist.rows[i].cutoff;
    float* x=p.weights(i);
    double local=0;
    #pragma unroll
    for (int k=0;k<lane_items;++k) {
        int j=blockIdx.x*tile+threadIdx.x+k*threads;
        float v=x[j];
        if (mass_key(__float_as_uint(v),p.token(j))<cutoff) v=0;
        local+=v;
        x[j]=v;
    }
    double total=sum(local,partial);
    if (!threadIdx.x) p.chunks(i)[blockIdx.x]=total;
}

void filter_logits(Plan p,dim3 grid,int rows,cudaStream_t stream) {
    if (p.work.compact && p.work.compact_rows) {
        exp_collect<<<grid,threads,0,stream>>>(p);
        solve_compact<<<rows,threads,0,stream>>>(p);
        apply_compact<<<grid,threads,0,stream>>>(p);
    }
    truncate_k<<<rows,threads,0,stream>>>(p);
    exponentiate<<<grid,threads,0,stream>>>(p);
    nucleus<<<rows,threads,0,stream>>>(p);
    trim<<<grid,threads,0,stream>>>(p);
}

// Propose at each position with the draft distribution. On a rejection we
// subsequently draw from normalized max(p-q,0) over all 262,144 tokens.
__global__ void accept(Plan p,int rows) {
    int i=blockIdx.x*threads+threadIdx.x;
    if (i>=rows) return;
    const auto& s=p.state(i);
    auto& d=p.dist.rows[i];
    if (s.temperature!=0) {
        double mass=0;
        for (int k=0;k<p.tiles();++k) mass+=p.chunks(i)[k];
        if (!(mass>0) || !isfinite(mass)) {
            atomicOr(p.run.errors,ERR_SAMPLE);
            mass=1;
        }
        d.total=mass;
    }
    if (!p.rejection(i)) return;
    int which=p.proposal(i);
    const auto& q=p.draft.rows[which];
    int token=q.draw;
    if (unsigned(token)>=vocabulary) {atomicOr(p.run.errors,ERR_SAMPLE); return;}
    if (s.temperature==0) {
        d.accepted=(token==d.best.id);
        return;
    }
    double q_mass=p.draft_mass(which,token);
    double p_mass=p.weights(i)[token]/d.total;
    if (!(q_mass>0)) { atomicOr(p.run.errors,ERR_SAMPLE); return; }
    if (accept_token(p_mass,q_mass,sample_u01(s.seed,p.absolute_next(i),2,p.branch(i),
                                                   p.run.tree_position ? s.length : 0))) {
        d.accepted=1;
        d.draw=token;
    }
}
__global__ void residual(Plan p) {
    __shared__ double partial[threads/32];
    int i=blockIdx.y;
    if (!p.rejection(i) || p.state(i).temperature==0 || p.dist.rows[i].accepted) return;
    // exponentiate or trim has already reduced these nonnegative FP32
    // target weights into FP64. A zero sum proves all 2048 entries are
    // zero. Their residuals are identically zero. Keep the stored zero.
    if (p.chunks(i)[blockIdx.x]==0.) return;
    double local=0;
    #pragma unroll
    for (int j=0;j<lane_items;++j)
        local+=p.mass(i,blockIdx.x*tile+threadIdx.x+j*threads);
    double mass=sum(local,partial);
    if (!threadIdx.x) p.chunks(i)[blockIdx.x]=mass;
}

__global__ void categorical(Plan p) {
    __shared__ double local[threads], partial[threads/32], chunk_totals[sample_tiles], offset;
    __shared__ int chunk, lane;
    __shared__ bool fallback;
    int i=blockIdx.x,t=threadIdx.x;
    auto& s=p.state(i);
    Sample& d=p.dist.rows[i];
    if (s.temperature==0 || d.accepted) return;
    if (!t) {
        fallback=false;
        double total=0;
        const double* parts=p.chunks(i);
        for (int j=0;j<p.tiles();++j) total+=parts[j];
        int pos=s.length,domain=0;
        if (p.kind==Purpose::Draft) {pos+=1+p.step; domain=1;}
        if (p.kind==Purpose::Target) {pos=p.absolute_next(i); domain=p.rejection(i)?3:4;}
        if (p.rank_count) domain=16+int(blockIdx.y);
        offset=sample_u01(s.seed,pos,domain,p.branch(i),p.run.tree_position ? s.length : 0)*total;
        chunk=interval(parts,p.tiles(),offset);
        if (chunk<0) {
            if (p.rejection(i) && !p.rank_count) fallback=true;
            else atomicOr(p.run.errors,ERR_SAMPLE);
        }
    }
    __syncthreads();
    if (chunk<0) {
        if (!fallback) return;
        const float* w=p.weights(i);
        for (int c_idx=0;c_idx<p.tiles();++c_idx) {
            double c_local=0.;
            const int c_base=c_idx*tile+t;
            #pragma unroll
            for (int k=0;k<lane_items;++k) c_local+=double(w[c_base+k*threads]);
            const double c_sum=sum(c_local,partial);
            if (!t) chunk_totals[c_idx]=c_sum;
            __syncthreads();
        }
        if (!t) {
            double total=0.;
            for (int j=0;j<p.tiles();++j) total+=chunk_totals[j];
            offset=sample_u01(s.seed,p.absolute_next(i),4,p.branch(i),
                              p.run.tree_position ? s.length : 0)*total;
            chunk=interval(chunk_totals,p.tiles(),offset);
            if (chunk<0) atomicOr(p.run.errors,ERR_SAMPLE);
        }
        __syncthreads();
        if (chunk<0) return;
    }
    const int begin=chunk*tile+t*lane_items;
    double here=0;
    #pragma unroll
    for (int k=0;k<lane_items;++k)
        here+=fallback ? double(p.weights(i)[begin+k]) : p.mass(i,begin+k);
    local[t]=here;
    __syncthreads();
    if (!t) {
        lane=interval(local,threads,offset);
        if (lane<0) atomicOr(p.run.errors,ERR_SAMPLE);
    }
    __syncthreads();
    if (t==lane) {
        double z=offset;
        int sample=-1;
        #pragma unroll
        for (int k=0;k<lane_items;++k) {
            double m=fallback ? double(p.weights(i)[begin+k]) : p.mass(i,begin+k);
            if (!(m>0)) continue;
            sample=begin+k;
            if (z<m) break;
            z-=m;
        }
        if (sample<0) atomicOr(p.run.errors,ERR_SAMPLE);
        else if (p.rank_count) p.work.siblings[i*p.rank_count+blockIdx.y]=p.token(sample);
        else d.draw=p.token(sample);
    }
}
} // namespace

#include "frontier_sample.cuh"

// Ranked DP candidates are deterministic children of their own parent.
// Do not manufacture a stochastic q draw for them or alter their raw logits.
cudaError_t rank_tree_draft(Sampling s,Distribution dist,SampleScratch work,
                            int rows,cudaStream_t stream) {
    if (!s.errors || !work.candidates || !work.siblings || !dist.scores || !dist.ids ||
        !compact_size(dist.columns) || !s.tree_position || s.rejection_depth!=0 ||
        s.nodes!=tree_nodes || s.branches!=1 || s.batch<1 || s.batch>tree_clients ||
        (rows!=s.batch && rows!=2*s.batch)) return cudaErrorInvalidValue;
    Plan p{s,dist,{},work,Purpose::Draft,0};
    tree_ranks(p,rows,stream);
    return cudaPeekAtLastError();
}

cudaError_t sample_distributions(Sampling s,Distribution dist,SampleScratch work,
                                 Purpose purpose,int step,Distribution draft,cudaStream_t stream) {
    if (!s.slots || !s.seq || !s.errors || s.batch<=0 || s.batch>64 ||
        s.branches<=0 || s.branches>branch_limit || s.batch*s.branches>64 ||
        !work.parts || !work.candidates || !dist.scores || !dist.rows ||
        (dist.inverse && (!compact_size(dist.columns) || !dist.ids)) ||
        (draft.inverse && (!compact_size(draft.columns) || !draft.ids)) ||
        (s.nodes!=verify && s.nodes!=tree_nodes && s.nodes!=wide_nodes) ||
        (s.rejection_depth!=max_draft && ((s.nodes!=tree_nodes && s.nodes!=wide_nodes) ||
             (s.rejection_depth!=g4_steps && s.rejection_depth!=0))) ||
        (s.nodes==wide_nodes && s.rejection_depth!=0) ||
        ((s.nodes==wide_nodes || s.nodes==tree_nodes) && (s.branches!=1 || !s.tree_position || s.batch>tree_clients)) ||
        (purpose==Purpose::First && s.branches!=1) ||
        (dist.columns!=vocabulary && (purpose!=Purpose::Draft || !compact_size(dist.columns) || !dist.ids)) ||
        (purpose==Purpose::Draft && (step<0 || step>=s.rejection_depth ||
                                ((s.branches>1 || s.tree_position) && !work.siblings))) ||
        (purpose==Purpose::Target && (!draft.scores || !draft.rows ||
         (draft.columns!=vocabulary && (!compact_size(draft.columns) || !draft.ids)))))
        return cudaErrorInvalidValue;
    Plan p{s,dist,draft,work,purpose,step};
    const int rows=s.batch*s.branches*(purpose==Purpose::Target ? s.nodes:1);
    dim3 grid(dist.columns/tile,rows);
    if (purpose==Purpose::Draft && s.nodes==tree_nodes && compact_size(dist.columns)) {
        tree_ranks(p,rows,stream);
    } else {
        if (purpose==Purpose::Draft && ((step==0 && s.branches>1) || s.tree_position)) {
            maxima<true><<<dim3(grid.x,s.batch),threads,0,stream>>>(p);
            finish_max<true><<<s.batch,threads,0,stream>>>(p);
        }
        maxima<false><<<grid,threads,0,stream>>>(p);
        finish_max<false><<<rows,threads,0,stream>>>(p);
    }
    if (s.greedy_only) {
        if (purpose==Purpose::Target)
            accept<<<(rows+threads-1)/threads,threads,0,stream>>>(p,rows);
        return cudaPeekAtLastError();
    }
    filter_logits(p,grid,rows,stream);
    accept<<<(rows+threads-1)/threads,threads,0,stream>>>(p,rows);
    if (purpose==Purpose::Target && s.rejection_depth) residual<<<grid,threads,0,stream>>>(p);
    categorical<<<rows,threads,0,stream>>>(p);
    return cudaPeekAtLastError();
}
} // namespace hbm5::native
