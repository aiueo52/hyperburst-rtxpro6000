#include "detail.cuh"
#include "tree.cuh"
#include "cluster_head.h"
#include "project.h"
#include <cooperative_groups.h>
#include <cstdlib>
#include <cstring>

namespace hbm5::gdp {

struct alignas(16) Head {
    float q[K], k[R][K], v[R][V];
    float alpha, beta[R], out[V];
};

// One warp per Q, K or V vector. Keeping raw samples here allows a
// speculative token to be committed by selecting just one page index.
template<int N> struct Window {
    int channel;
    BF tap[N][4], old[N][3];

    __device__ __forceinline__ void init(const Args &a, int slot, int c) {
        channel = c;
        #pragma unroll
        for (int i=0; i<N; ++i) {
            #pragma unroll
            for (int j=0; j<4; ++j)
                tap[i][j] = static_cast<const BF *>(a.conv)[(channel+i)*4+j];
            #pragma unroll
            for (int j=0; j<3; ++j)
                old[i][j] = slot < 0 ? BF(0.f) : history(a,slot)[j*C+channel+i];
        }
    }

    __device__ __forceinline__ void step(const Args &a, int t, int dst,
                                         float *out, float scale) {
        float values[N];
        #pragma unroll
        for (int i=0; i<N; ++i) {
            const BF x = input(a,t)[channel+i];
            values[i] = conv4(tap[i], old[i][0], old[i][1], old[i][2], x);
            old[i][0] = old[i][1];
            old[i][1] = old[i][2];
            old[i][2] = x;
            if (dst >= 0) {
                #pragma unroll
                for (int j=0; j<3; ++j)
                    history(a,dst)[j*C+channel+i] = old[i][j];
            }
        }
        if constexpr (N == 4) normalize4(values, scale);
        #pragma unroll
        for (int i=0; i<N; ++i)
            out[(threadIdx.x % 32)*N+i] = values[i];
    }
};

__global__ void __launch_bounds__(256) decode(Args a, int limit) {
    __shared__ Head tile;
    const int h = blockIdx.x % H, b = blockIdx.x / H;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // A graph PDL edge comes from the fused input projection.
    // Metadata, state, filters and history are independent.
    // Stream PDL callers do not make this stronger graph-specific guarantee.
    if (a.use_pdl != 2) begin(a);
    Row row;
    if (!row.init(a,b,limit)) return;
    const int pos = (limit>16 && a.positions) ? a.positions[b] : 0;
    if (pos<0 || pos>1048576-(row.end-row.first)) {
        if (!tid) error(a,HBM5_GDP_BAD_RANGE);
        return;
    }
    if (row.slot == HBM5_GDP_PAD) {
        if (a.use_pdl==2) begin(a);
        if (tid < V)
            for (int t=row.first; t<row.end; ++t) output(a,t,h)[tid] = BF(0.f);
        return;
    }

    DecodeRow lower, upper;
    const int r = tid / 8;
    lower.load(a,row.slot,h,r);
    upper.load(a,row.slot,h,r+32);
    Window<4> qk;
    Window<2> v;
    if (warp < 4) {
        const int base = warp ? K0+(h*R+warp-1)*K : Q0+h*K;
        qk.init(a,row.slot,base+lane*4);
    } else if (warp < 7) {
        v.init(a,row.slot,V0+(h*R+warp-4)*V+lane*2);
    }

    if (a.use_pdl == 2) begin(a);
    #pragma unroll 1
    for (int t=row.first; t<row.end; ++t) {
        int dst = row.dest(a,t);
        if (limit>16 && dst>=0 && t+1!=row.end &&
            (pos+t+1-row.first)%HBM5_GDP_PAGE!=0) {
            if (!tid) error(a,HBM5_GDP_BAD_BOUNDARY);
            dst=-1;
        }
        if (warp < 4) {
            qk.step(a,t,dst,warp ? tile.k[warp-1] : tile.q,warp ? 1.f : scale_q);
        } else if (warp < 7) {
            v.step(a,t,dst,tile.v[warp-4],1.f);
        } else {
            if (lane < R) tile.beta[lane] = sigmoid(float(logits(a,t)[H+h*R+lane]));
            if (lane == R) tile.alpha = expf(decay_log(a,t,h));
        }
        __syncthreads();

        lower.scale(tile.alpha);
        upper.scale(tile.alpha);
        #pragma unroll
        for (int j=0; j<R; ++j) {
            const float x = lower.dot(tile.k[j]);
            const float y = upper.dot(tile.k[j]);
            lower.add(tile.k[j], (tile.v[j][r] - x) * tile.beta[j]);
            upper.add(tile.k[j], (tile.v[j][r+32] - y) * tile.beta[j]);
        }
        if (dst >= 0) {
            lower.store(a,dst,h,r);
            upper.store(a,dst,h,r+32);
        }
        const float x = lower.dot(tile.q);
        const float y = upper.dot(tile.q);
        if ((tid & 7) == 0) {
            tile.out[r] = x;
            tile.out[r+32] = y;
        }
        __syncthreads();
        // Next token's producers only touch q,k,v,alpha,beta before the
        // next CTA barrier, so this warp can still read tile.out safely.
        if (warp == 0)
            gate(a,t,h,tile.out[lane],tile.out[lane+32]);
    }
}


// Independent paths keep the raw convolution window by following three
// ancestor taps. Only the initial 3 samples can come from prefix storage.
__device__ __forceinline__ BF tree_sample(const Args& a,const Row& row,int node,int c) {
    if (node>=0) return input(a,row.first+node)[c];
    return row.slot<0 ? BF(0.f) : history(a,row.slot)[(node+3)*C+c];
}

template<int N>
__device__ __forceinline__ void tree_window(const Args& a,const Row& row,const TreePlan& plan,
                                             int i,int dst,int start,float* out,float scale) {
    const int lane=threadIdx.x&31;
    #pragma unroll 1
    for (int j=0;j<N;++j) {
        const int c=start+lane*N+j;
        BF x=tree_sample(a,row,i,c);
        BF b0=tree_sample(a,row,plan.taps[i][0],c);
        BF b1=tree_sample(a,row,plan.taps[i][1],c);
        BF b2=tree_sample(a,row,plan.taps[i][2],c);
        out[lane*N+j]=conv4(static_cast<const BF*>(a.conv)+4*c,b0,b1,b2,x);
        BF* h=history(a,dst)+c;
        h[0]=b1; h[C]=b2; h[2*C]=x;
    }
    if constexpr (N==4) {
        float values[4];
        #pragma unroll
        for (int j=0;j<4;++j) values[j]=out[lane*4+j];
        normalize4(values,scale);
        #pragma unroll
        for (int j=0;j<4;++j) out[lane*4+j]=values[j];
    }
}

__global__ void __launch_bounds__(512) decode_tree(Args a) {
    __shared__ Head tile;
    __shared__ TreePlan plan;
    __shared__ int ok;
    const int h=blockIdx.x%H, b=blockIdx.x/H;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, v=tid/8;
    if (a.use_pdl!=2) begin(a);
    Row row;
    if (!row.init(a,b,8)) return;
    const int8_t* parents=a.parent_idx+row.first;
    if (!tid) {
        ok=1;
        if (row.slot!=HBM5_GDP_PAD) {
            if (!plan.prepare(parents)) ok=0;
            const int* dest=a.write_slots+row.first;
            for (int j=0;ok && j<8;++j) {
                int s=dest[j];
                if (s==HBM5_GDP_SKIP) continue;
                if (unsigned(s)>=unsigned(a.slots) || s==row.slot ||
                    (j && dest[parents[j]]==HBM5_GDP_SKIP)) ok=0;
                for (int k=0;k<j;++k) if (s==dest[k]) ok=0;
            }
            if (!ok) error(a,HBM5_GDP_BAD_TREE);
        }
    }
    DecodeRow bank[4];
    bank[0].load(a,row.slot,h,v);
    if (a.use_pdl==2) begin(a);
    __syncthreads();
    if (!ok || row.slot==HBM5_GDP_PAD) {
        output(a,row.first+tid/V,h)[tid%V]=BF(0.f);
        return;
    }
    #pragma unroll 1
    for (int i=0;i<8;++i) {
        const int t=row.first+i, dst=a.write_slots[t];
        if (dst==HBM5_GDP_SKIP) {
            if (tid<V) output(a,t,h)[tid]=BF(0.f);
            continue;
        }
        if (warp<4) {
            int c=warp ? K0+(h*R+warp-1)*K : Q0+h*K;
            tree_window<4>(a,row,plan,i,dst,c,warp ? tile.k[warp-1] : tile.q,
                           warp ? 1.f : scale_q);
        } else if (warp<7) {
            int c=V0+(h*R+warp-4)*V;
            tree_window<2>(a,row,plan,i,dst,c,tile.v[warp-4],1.f);
        } else if (warp==7) {
            if (lane<R) tile.beta[lane]=sigmoid(float(logits(a,t)[H+h*R+lane]));
            if (lane==R) tile.alpha=expf(decay_log(a,t,h));
        }
        // Explicit compile-time indexing keeps each parent state in FP32
        // registers. A sibling copies its own parent, never the last child.
        int src=plan.source[i];
        DecodeRow current=bank[0];
        #pragma unroll
        for (int j=1;j<4;++j) if (src==j) current=bank[j];
        __syncthreads();
        current.scale(tile.alpha);
        #pragma unroll
        for (int j=0;j<R;++j) {
            float estimate=current.dot(tile.k[j]);
            current.add(tile.k[j],(tile.v[j][v]-estimate)*tile.beta[j]);
        }
        current.store(a,dst,h,v);
        int save=plan.save[i];
        #pragma unroll
        for (int j=0;j<4;++j) if (save==j) bank[j]=current;
        float x=current.dot(tile.q);
        if (!(tid&7)) tile.out[v]=x;
        __syncthreads();
        if (!warp) gate(a,t,h,tile.out[lane],tile.out[lane+32]);
    }
}

// One ordered head per CTA, with its eight convolution windows computed
// before recurrence. Neither a cooperative grid nor another launch is
// needed for the gate. Each lane retains the original 8-way state layout.
struct WindowParallel {};
using OriginalDecode=void (*)(Args,int);
using OriginalTree=void (*)(Args);
using ParallelDecode=void (*)(Args,WindowParallel);
inline constexpr int QK=(1+R)*K,PerHead=QK+R*V;
struct alignas(16) HeadInputs {
    BF raw[11][PerHead];   // prefix taps, then all eight candidate rows
    Head step[8];
    TreePlan plan;
    int dst[8],ok;
};
static_assert(sizeof(HeadInputs)<48*1024);
__device__ __forceinline__ int channel(int h,int c) {
    return c<K ? Q0+h*K+c:c<QK ? K0+h*R*K+c-K:V0+h*R*V+c-QK;
}
template<bool Tree>
__device__ __forceinline__ int tap(const HeadInputs& buf,int t,int j) {
    if constexpr (Tree) return 3+int(buf.plan.taps[t][j]);
    return t+j;
}
template<bool Tree>
__device__ __forceinline__ void local_conv(const Args& a,HeadInputs& buf,int t,int h,int c,
                                           int count,float* dst) {
    const int x=tap<Tree>(buf,t,0), y=tap<Tree>(buf,t,1), z=tap<Tree>(buf,t,2);
    const BF* w=static_cast<const BF*>(a.conv)+4*channel(h,c);
    #pragma unroll 4
    for (int i=0;i<count;++i)
        dst[i]=conv4(w+4*i,buf.raw[x][c+i],buf.raw[y][c+i],buf.raw[z][c+i],buf.raw[t+3][c+i]);
}
template<bool Tree>
__device__ __forceinline__ void build_heads(const Args& a,HeadInputs& buf,int h) {
    int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    // All taps are raw projected samples. Each Q/K vector uses the
    // same four chronological products, BF16 rounding and warp norm.
    #pragma unroll 1
    for (int t=warp/4;t<a.tokens;t+=4) {
        int g=warp&3;
        float x[4];
        local_conv<Tree>(a,buf,t,h,g*K+lane*4,4,x);
        normalize4(x,g ? 1.f:scale_q);
        auto& head=buf.step[t];
        float* dst=g ? head.k[g-1] : head.q;
        #pragma unroll
        for(int i=0;i<4;++i) dst[lane*4+i]=x[i];
    }
    // Sixteen lanes cover one contiguous V row. One subgroup per
    // (row,Householder index) avoids serializing the V convolution.
    int t=(tid/16)/R, g=(tid/16)%R, offset=(tid%16)*4;
    if (t<a.tokens) {
        float v[4];
        local_conv<Tree>(a,buf,t,h,QK+g*V+offset,4,v);
        #pragma unroll
        for(int i=0;i<4;++i)buf.step[t].v[g][offset+i]=v[i];
    }
    if (warp==15 && lane<4*a.tokens) {
        int i=lane/4, j=lane%4;
        if (j<R) buf.step[i].beta[j]=sigmoid(float(logits(a,i)[H+h*R+j]));
        else buf.step[i].alpha=expf(decay_log(a,i,h));
    }
    // Ordered, coalesced writes per channel also cover in-place linear
    // callers. The initial raw history was captured before any write.
    for (int c=tid;c<PerHead;c+=512) {
        const int global=channel(h,c);
        #pragma unroll 1
        for (int i=0;i<a.tokens;++i) {
            int dest=buf.dst[i];
            if (dest<0) continue;
            auto* p=history(a,dest)+global;
            p[0]=buf.raw[tap<Tree>(buf,i,1)][c];
            p[C]=buf.raw[tap<Tree>(buf,i,2)][c];
            p[2*C]=buf.raw[3+i][c];
        }
    }
}
template<bool Tree>
__device__ __forceinline__ void parallel_head(Args a,HeadInputs& buf) {
    const int h=blockIdx.x, tid=threadIdx.x, v=tid/8;
    if (a.use_pdl!=2) begin(a);
    Row row;
    if (!row.init(a,0,8)) return;
    if (!tid) {
        buf.ok=1;
        if constexpr (Tree) {
            if (row.slot!=HBM5_GDP_PAD) {
                if (!buf.plan.prepare(a.parent_idx)) buf.ok=0;
                for (int i=0;buf.ok && i<8;++i) {
                    int d=a.write_slots[i];
                    if (d==HBM5_GDP_SKIP) continue;
                    if (unsigned(d)>=unsigned(a.slots) || d==row.slot ||
                        (i && a.write_slots[a.parent_idx[i]]==HBM5_GDP_SKIP)) buf.ok=0;
                    for (int j=0;j<i;++j) if (a.write_slots[j]==d) buf.ok=0;
                }
                if (!buf.ok) error(a,HBM5_GDP_BAD_TREE);
            }
        }
    }
    if (tid<a.tokens) {
        if constexpr (Tree) buf.dst[tid]=a.write_slots[tid];
        else buf.dst[tid]=row.slot==HBM5_GDP_PAD ? -1:row.dest(a,tid);
    }
    DecodeRow bank[Tree ? 4:1];
    bank[0].load(a,row.slot,h,v);
    for (int i=tid;i<3*PerHead;i+=512)
        buf.raw[i/PerHead][i%PerHead]=row.slot<0 ? BF(0.f):
            history(a,row.slot)[(i/PerHead)*C+channel(h,i%PerHead)];
    if (a.use_pdl==2) begin(a);
    __syncthreads();
    if (!buf.ok || row.slot==HBM5_GDP_PAD) {
        if (tid<V*a.tokens) output(a,tid/V,h)[tid%V]=BF(0.f);
        return;
    }
    for (int i=tid;i<a.tokens*PerHead;i+=512)
        buf.raw[3+i/PerHead][i%PerHead]=input(a,i/PerHead)[channel(h,i%PerHead)];
    __syncthreads();
    build_heads<Tree>(a,buf,h);
    __syncthreads();
    #pragma unroll 1
    for (int i=0;i<a.tokens;++i) {
        const int dest=buf.dst[i];
        if constexpr (Tree) if (dest==HBM5_GDP_SKIP) continue;
        Head& tile=buf.step[i];
        DecodeRow current=bank[0];
        if constexpr (Tree) {
            const int src=buf.plan.source[i];
            #pragma unroll
            for (int j=1;j<4;++j) if (src==j) current=bank[j];
        }
        current.scale(tile.alpha);
        #pragma unroll
        for (int j=0;j<R;++j) {
            float estimate=current.dot(tile.k[j]);
            current.add(tile.k[j],(tile.v[j][v]-estimate)*tile.beta[j]);
        }
        if (dest>=0) current.store(a,dest,h,v);
        if constexpr (Tree) {
            const int save=buf.plan.save[i];
            #pragma unroll
            for (int j=0;j<4;++j) if (save==j) bank[j]=current;
        } else bank[0]=current;
        float val=current.dot(tile.q);
        if (!(tid&7)) tile.out[v]=val;
    }
    __syncthreads();
    const int t=tid/32, lane=tid&31;
    if (t<a.tokens) {
        if (Tree && buf.dst[t]==HBM5_GDP_SKIP) {
            auto* y=output(a,t,h);
            y[lane]=BF(0.f);
            y[lane+32]=BF(0.f);
        } else gate(a,t,h,buf.step[t].out[lane],buf.step[t].out[lane+32]);
    }
}
__global__ void __launch_bounds__(512) decode(Args a,WindowParallel) {
    __shared__ HeadInputs buf;
    parallel_head<false>(a,buf);
}
__global__ void __launch_bounds__(512) decode_tree(Args a,WindowParallel) {
    __shared__ HeadInputs buf;
    parallel_head<true>(a,buf);
}
inline cudaError_t decode_launch(Args a,cudaStream_t s,bool allow) {
    // Restrict to the measured single-request eight-row geometry. Preserve
    // the original kernels for every prefill and shorter draft path.
    if (allow && a.sequences==1 && !a.offsets && a.tokens==8) {
        auto f=a.parent_idx ? static_cast<ParallelDecode>(decode_tree):static_cast<ParallelDecode>(decode);
        return launch(f,dim3(H),512,s,a,WindowParallel{});
    }
    if (a.parent_idx)
        return launch(static_cast<OriginalTree>(decode_tree),dim3(a.sequences*H),512,s,a);
    return launch(static_cast<OriginalDecode>(decode),dim3(a.sequences*H),256,s,a,16);
}

namespace {
#include "cluster_head.cuh"
#include "wave_tree.cuh"
#include "level17.cuh"
#include "wide_tree.cuh"
} // namespace

// Each 16-byte unit belongs to exactly one original BF16 row. Keep the
// cuBLAS outputs contiguous and interleave only after all six GEMMs.
__global__ void pack_projections(const uint4* __restrict__ src,
                                 const uint4* __restrict__ beta,
                                 uint4* __restrict__ qkv,
                                 uint4* __restrict__ db,int n) {
    constexpr int Q=3072/8, KEnd=(3072+9216)/8, VEnd=16896/8, End=P/8;
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=uint32_t(n)*End) return;
    const uint32_t t=i/End, col=i%End;
    const int first=col<Q ? 0 : col<KEnd ? Q : col<VEnd ? KEnd : VEnd;
    const int width=col<Q ? Q : col<KEnd ? KEnd-Q : col<VEnd ? VEnd-KEnd : End-VEnd;
    qkv[i]=src[uint32_t(n)*first+t*width+(col-first)];
    if (i<uint32_t(n)*12) {
        const uint32_t r=i/12, j=i%12;
        db[i]=j<3 ? src[uint32_t(n)*End+r*3+j] : beta[r*9+j-3];
    }
}

cudaError_t grouped_core(const Args& a,cudaStream_t stream) {
    if (!valid(a) || a.parent_idx || !a.offsets || !a.error_bits) return cudaErrorInvalidValue;
    return launch(static_cast<OriginalDecode>(decode),dim3(a.sequences*H),256,stream,a,HBM5_GDP_PAGE);
}

}  // namespace hbm5::gdp

extern "C" cudaError_t hbm5_gdp_decode(const Hbm5GdpArgs *a, cudaStream_t stream) {
    using namespace hbm5::gdp;
    if (!a || !valid(*a) || a->tokens > 16 * a->sequences)
        return cudaErrorInvalidValue;
    if (a->parent_idx) {
        if (a->offsets || !a->error_bits || !a->write_slots) return cudaErrorInvalidValue;
        if (a->tokens==16*a->sequences && a->use_pdl==2) return wave_wide::run(*a,stream);
        if (a->tokens!=8*a->sequences) return cudaErrorInvalidValue;
    }
    return clustered_or_original(*a,stream);
}

cudaError_t hbm5::gdp::decode_fp8_tree(const Hbm5GdpArgs* a,cudaStream_t stream) {
    if (!a || !valid(*a) || !a->error_bits || !a->write_slots || !a->parent_idx ||
        a->sequences!=1 || a->tokens!=8 || a->offsets || a->use_pdl!=2)
        return cudaErrorInvalidValue;
    if (cluster_route(*a,true,std::getenv("HBM5_GDP_CLUSTER"))!=ClusterHead::tree)
        return hbm5_gdp_decode(a,stream);
    static thread_local int selected=-1,supported=0;
    int device=-1;
    if (auto e=cudaGetDevice(&device);e!=cudaSuccess) return e;
    if (device!=selected) {
        if (auto e=cudaDeviceGetAttribute(&supported,cudaDevAttrClusterLaunch,device);e!=cudaSuccess)
            return e;
        selected=device;
    }
    return supported?wave16::run(*a,stream):hbm5_gdp_decode(a,stream);
}

// A partial page has no complete Block-64 factorization to amortize.
// Preserve each requested state/history snapshot with one recurrence launch.
extern "C" cudaError_t hbm5_gdp_tail(const Hbm5GdpArgs *a,cudaStream_t stream) {
    using namespace hbm5::gdp;
    if (!a || !valid(*a) || a->parent_idx || a->tokens>=HBM5_GDP_PAGE) return cudaErrorInvalidValue;
    return launch(static_cast<OriginalDecode>(decode),dim3(a->sequences*H),256,stream,*a,HBM5_GDP_PAGE-1);
}

extern "C" cudaError_t hbm5_gdp_pack_projections(const void* src,const void* beta,
                                                  void* qkv,void* db,int n,cudaStream_t stream) {
    using namespace hbm5::gdp;
    if (n<1 || n>1048576 || !src || !beta || !qkv || !db ||
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(beta) |
          reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(db)) & 15))
        return cudaErrorInvalidValue;
    pack_projections<<<(uint32_t(n)*(P/8)+255)/256,256,0,stream>>>(
        static_cast<const uint4*>(src),static_cast<const uint4*>(beta),
        static_cast<uint4*>(qkv),static_cast<uint4*>(db),n);
    return cudaGetLastError();
}

#include "projection.cuh"

// All selected narrow producers pass Input first, including the wrapped
// packet and B32 launches. Read only the host copy of the graph argument.
bool hbm5::gdp::cluster_input(const void* data,size_t size,const Hbm5GdpArgs& a) {
    static_assert(offsetof(DecodeInput,a)==0 && offsetof(packet12::Call,d)==0 && offsetof(single_fp8::Read,a)==0);
    static_assert(std::is_trivially_copyable_v<Input>);
    if (!data || size<sizeof(Input)) return false;
    Input input;
    std::memcpy(&input,data,sizeof(input));
    return input.pdl==2 && input.n==a.tokens && input.out && input.out==a.qkv_gate &&
           input.logits && input.logits==a.decay_beta;
}

// The public hbm5_gdp_decode entry point and non-packet callers retain
// their original schedules, including both stream and graph PDL modes.
cudaError_t hbm5::gdp::decode_packet_tree(const Hbm5GdpArgs* a,cudaStream_t stream) {
    if (!a || !valid(*a) || !a->error_bits || !a->write_slots || !a->parent_idx ||
        a->sequences!=1 || a->tokens!=8 || a->offsets || a->use_pdl!=2)
        return cudaErrorInvalidValue;
    if (!narrow_enabled() || cluster_route(*a,true,std::getenv("HBM5_GDP_CLUSTER"))!=ClusterHead::tree)
        return hbm5_gdp_decode(a,stream);
    static thread_local int selected=-1,supported=0;
    int device=-1;
    if (auto e=cudaGetDevice(&device);e!=cudaSuccess) return e;
    if (device!=selected) {
        if (auto e=cudaDeviceGetAttribute(&supported,cudaDevAttrClusterLaunch,device);e!=cudaSuccess)
            return e;
        selected=device;
    }
    return supported?wave17::run<3>(*a,stream):hbm5_gdp_decode(a,stream);
}

// Native graph readback. Every ordinary and narrow single-projection
// launch starts with the same Read and Input at offset zero.
bool hbm5::gdp::single_producer(const void* data,size_t bytes,int rows,Hbm5Fp8W& operand) {
    static_assert(offsetof(single_fp8::Read,a)==0);
    static_assert(std::is_trivially_copyable_v<single_fp8::Read>);
    if (!data || bytes!=sizeof(single_fp8::Read) || rows<=0) return false;
    single_fp8::Read r;
    std::memcpy(&r,data,sizeof(r));
    const auto& a=r.a;
    if (!r.decoder || r.spans.offsets || a.pdl!=2 || a.rms_rows!=1 ||
        a.n!=rows || !a.out || !a.logits || !a.db || a.qkv.w ||
        !a.qkv.fp8.data || !a.qkv.fp8.scale) return false;
    operand=a.qkv.fp8;
    return true;
}
