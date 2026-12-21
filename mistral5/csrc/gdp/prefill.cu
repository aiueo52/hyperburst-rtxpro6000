#include "detail.cuh"
#include "prefill_plan.cuh"
#include <cuda_pipeline.h>

namespace hbm5::gdp {
namespace {
constexpr int T = 8;
constexpr int U = T*R;   // 24 ordered rank-one updates per compact WY tile
constexpr int Stripe = 8;
static_assert(HBM5_GDP_PAGE % T == 0);

struct alignas(16) Transform {
    float w[U][K], y[U][K], u[U][V];
    float gain;
};

struct alignas(16) Tile {
    float q[T][K], k[U][K], v[U][V];
    float alpha[T], beta[U];
};
struct alignas(16) Raw : Tile {
    float decay[T][T+1], coeff[U][U];
};

// A sequence may start mid-tile and end mid-tile. floor((l+14)/8)
// reserves ceil((l+7)/8) tiles, including a first partial tile. Using
// only the packed starts avoids a host prefix sum for ragged rows.
constexpr int padding = 2*(T-1);
inline int capacity(int tokens, int sequences) {
    return (tokens + padding*sequences)/T;
}
__device__ __forceinline__ int base(const Args &a, int b) {
    return (max(0,min(a.tokens,offset(a,b))) + padding*b)/T;
}

struct Piece {
    Row row;
    int b, first, last;

    __device__ __forceinline__ bool locate(const Args &a, int id) {
        int hi = a.sequences;
        b = 0;
        while (hi > b+1) {
            int mid = (b+hi)/2;
            if (base(a,mid) <= id) b = mid;
            else hi = mid;
        }
        if (!row.init(a,b,a.tokens)) return false;
        const int pos = a.positions ? a.positions[b] : 0;
        if (pos < 0 || pos > 1048576 - (row.end-row.first)) {
            if (!threadIdx.x) error(a,HBM5_GDP_BAD_RANGE);
            return false;
        }
        int s = row.first + (id - base(a,b))*T - pos%T;
        first = max(row.first,s);
        last = min(row.end,s+T);
        return first < last;
    }
};

__device__ __forceinline__ BF sample(const Args &a, const Row &row, int t, int c) {
    if (t >= row.first) return input(a,t)[c];
    if (row.slot < 0) return BF(0.f);
    return history(a,row.slot)[(3+t-row.first)*C+c];
}
__device__ __forceinline__ float filter(const Args &a, const Row &row, int t, int c) {
    return conv4(static_cast<const BF *>(a.conv)+4*c, sample(a,row,t-3,c),
                 sample(a,row,t-2,c), sample(a,row,t-1,c), input(a,t)[c]);
}

__device__ __forceinline__ void prepare_vectors(const Args &a, const Piece &p, int h, Tile &s) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = p.first + warp;
    const bool active = t < p.last;
    if (lane == 0) {
        s.alpha[warp] = active ? expf(decay_log(a,t,h)) : 1.f;
        if (active && a.write_slots) {
            int pos = a.positions ? a.positions[p.b] : 0;
            if (p.row.dest(a,t) >= 0 && t+1 != p.row.end &&
                (pos+t+1-p.row.first)%HBM5_GDP_PAGE != 0)
                error(a,HBM5_GDP_BAD_BOUNDARY);
        }
    }
    if (lane < R)
        s.beta[warp*R+lane] = active ?
            sigmoid(float(logits(a,t)[H+h*R+lane])) : 0.f;

    #pragma unroll 1
    for (int j=0; j<=R; ++j) {
        int channel = (j == R ? Q0+h*K : K0+(h*R+j)*K) + lane*4;
        float v[4];
        #pragma unroll
        for (int c=0; c<4; ++c)
            v[c] = active ? filter(a,p.row,t,channel+c) : 0.f;
        normalize4(v, j == R ? scale_q : 1.f);
        float *dst = j == R ? s.q[warp] : s.k[warp*R+j];
        #pragma unroll
        for (int c=0; c<4; ++c) dst[lane*4+c] = v[c];
        if (j != R) {
            #pragma unroll
            for (int c=0; c<2; ++c) {
                int d = V0 + (h*R+j)*V + lane*2+c;
                s.v[warp*R+j][lane*2+c] = active ? filter(a,p.row,t,d) : 0.f;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void prepare(const Args &a, const Piece &p, int h, Raw &s) {
    prepare_vectors(a,p,h,s);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // D[i,j] is the product of decays from j through i. Never divide by
    // an earlier prefix product: near-zero decays are legitimate here.
    if (lane <= warp+1) {
        float d = 1.f;
        for (int j=lane; j<=warp; ++j) d *= s.alpha[j];
        s.decay[warp][lane] = d;
    }
    __syncthreads();
}

#include "ordered.cuh"
#include "ordered_buffered.cuh"

// Ordered compact-WY lookahead. Every pair has a certified carry from
// its predecessor. A second warp group uses the first tile's WY transform
// to speculate the continuation. It can commit only after a bitwise join.
constexpr int Check = T/2;
constexpr int Group = Stripe*8;
static_assert(Group%32==0 && T==8 && R==3);

__global__ void __launch_bounds__(256) factorize(Args a, Tile *tiles, Transform *work) {
    __shared__ Raw s;
    begin(a);
    Piece p;
    const int id=blockIdx.x/H, h=blockIdx.x%H, tid=threadIdx.x;
    if (!p.locate(a,id) || p.row.slot==HBM5_GDP_PAD) return;
    prepare(a,p,h,s);
    for (int i=tid; i<int(sizeof(Tile)/16); i+=256)
        reinterpret_cast<uint4 *>(&tiles[blockIdx.x])[i] =
            reinterpret_cast<const uint4 *>(static_cast<const Tile *>(&s))[i];
    // Physical even IDs own one unique transform. A first odd tile, or
    // a final short pair without a lookahead suffix, is fully ordered.
    if ((id&1) || p.last+Check>=p.row.end) return;
    Transform &f=work[(id/2)*H+h];
    if (tid<U*8) {
        // Each group of eight lanes forms one row of the causal Gram matrix.
        int row=tid/8;
        StateRow vector;
        #pragma unroll
        for (int j=0; j<4; ++j)
            vector.z[j]=*reinterpret_cast<const float4 *>(s.k[row]+vector.col(j));
        #pragma unroll 1
        for (int j=0; j<U; ++j) {
            const float dp=vector.dot(s.k[j]);
            if ((tid&7)==0 && j<row)
                s.coeff[row][j]=-s.beta[row]*s.decay[row/R][j/R+1]*dp;
        }
    }
    if (!tid) f.gain=s.decay[T-1][0];
    for (int i=tid; i<U*K; i+=256)
        f.y[i/K][i%K]=s.k[i/K][i%K]*s.decay[T-1][(i/K)/R+1];
    __syncthreads();
    if (tid<K+V) {
        float solved[U];
        #pragma unroll
        for (int i=0; i<U; ++i) {
            float z=s.beta[i]*(tid<K ? s.decay[i/R][0]*s.k[i][tid] : s.v[i][tid-K]);
            #pragma unroll
            for (int j=0; j<i; ++j) z=fmaf(s.coeff[i][j],solved[j],z);
            solved[i]=z;
            if (tid<K) f.w[i][tid]=z;
            else f.u[i][tid-K]=z;
        }
    }
}

__device__ __forceinline__ void advance(DecodeRow &z, const Tile &s, int t, int v) {
    z.scale(s.alpha[t]);
    #pragma unroll
    for (int j=0; j<R; ++j) {
        int i=t*R+j;
        float prediction=z.dot(s.k[i]);
        z.add(s.k[i],(s.v[i][v]-prediction)*s.beta[i]);
    }
}

__device__ __forceinline__ void emit(const Args &a, DecodeRow &z, const Tile &s,
                                     int h, int v, int first, int lo, int hi) {
    #pragma unroll 1
    for (int i=lo; i<hi; ++i) {
        advance(z,s,i,v);
        float value=z.dot(s.q[i]);
        if ((threadIdx.x&7)==0) output(a,first+i,h)[v]=__float2bfloat16_rn(value);
    }
}

__device__ __forceinline__ void publish(const DecodeRow &z,float *row) {
    #pragma unroll
    for (int i=0; i<K/8; ++i) row[z.col(i)]=z.z[i];
}

__global__ void __launch_bounds__(2*Group) fold(Args a, const Tile *tiles,
                                                const Transform *work) {
    __shared__ Tile right;
    __shared__ float relay[Stripe][K];
    __shared__ BF proposed[T-Check][Stripe];
    __shared__ int take[Group/32];
    begin(a);
    const int b=blockIdx.x/H, h=blockIdx.x%H, tid=threadIdx.x;
    const int r=(tid%Group)/8, v=blockIdx.y*Stripe+r;
    const int warp=(tid%Group)/32;
    const bool ahead=tid>=Group;
    Row row;
    if (!row.init(a,b,a.tokens) || row.slot==HBM5_GDP_PAD) return;
    const int pos=a.positions ? a.positions[b] : 0;
    if (pos<0 || pos>1048576-(row.end-row.first)) {
        if (!tid) error(a,HBM5_GDP_BAD_RANGE);
        return;
    }
    DecodeRow current;
    current.load(a,row.slot,h,v);
    int id=base(a,b);
    for (int start=row.first-pos%T; start<row.end;) {
        const int first=max(row.first,start), middle=min(start+T,row.end);
        const int last=min(middle+T,row.end);
        const bool pair=!(id&1) && last-middle>Check;
        if (pair) {
            const Tile &src=tiles[(id+1)*H+h];
            for (int i=tid; i<int(sizeof(Tile)/16); i+=2*Group)
                reinterpret_cast<uint4 *>(&right)[i]=reinterpret_cast<const uint4 *>(&src)[i];
        }
        // Readers of the previous final state must finish before relay reuse.
        __syncthreads();
        if (!ahead) {
            emit(a,current,tiles[id*H+h],h,v,first,0,middle-first);
            int dst=row.dest(a,middle-1);
            if (dst>=0) current.store(a,dst,h,v);
            if (pair) emit(a,current,right,h,v,middle,0,Check);
            else publish(current,relay[r]);
        } else if (pair) {
            const Transform &f=work[(id/2)*H+h];
            DecodeRow predicted=current;
            predicted.scale(f.gain);
            #pragma unroll 1
            for (int i=0; i<U; ++i) {
                float delta=f.u[i][v]-current.dot(f.w[i]);
                predicted.add(f.y[i],delta);
            }
            current=predicted;
            // The exact group owns all prefix outputs. Only advance our state.
            #pragma unroll 1
            for (int i=0; i<Check; ++i) advance(current,right,i,v);
            publish(current,relay[r]);
            #pragma unroll 1
            for (int i=Check; i<last-middle; ++i) {
                advance(current,right,i,v);
                float value=current.dot(right.q[i]);
                if (!(tid&7)) proposed[i-Check][r]=__float2bfloat16_rn(value);
            }
        }
        if (pair) {
            __syncthreads();
            if (!ahead) {
                unsigned diff=0;
                #pragma unroll
                for (int i=0; i<K/8; ++i)
                    diff|=__float_as_uint(current.z[i]) ^ __float_as_uint(relay[r][current.col(i)]);
                // The full warp casts one vote across four complete rows.
                // Fallback is warp-uniform so all shuffle participants are live.
                int equal=__all_sync(0xffffffffu,diff==0);
                if (!(tid&31)) take[warp]=equal;
            }
            __syncthreads();
            if (ahead==bool(take[warp])) {
                if (ahead) {
                    if (!(tid&7)) {
                        for (int i=Check; i<last-middle; ++i)
                            output(a,middle+i,h)[v]=proposed[i-Check][r];
                    }
                } else {
                    emit(a,current,right,h,v,middle,Check,last-middle);
                }
                int dst=row.dest(a,last-1);
                if (dst>=0) current.store(a,dst,h,v);
                publish(current,relay[r]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i=0; i<K/8; ++i) current.z[i]=relay[r][current.col(i)];
        id+=pair?2:1;
        start+=pair?2*T:T;
    }
}

// Gating is per full head. A checkpoint is resumable only if its last
// three raw input rows accompany the exact FP32 state at the same token.
__global__ void __launch_bounds__(256) finish(Args a) {
    begin(a);
    Piece p;
    if (!p.locate(a,blockIdx.x/H)) return;
    const int h = blockIdx.x%H, tid = threadIdx.x;
    const int t = p.first+tid/32, v = tid%32;
    if (p.row.slot == HBM5_GDP_PAD) {
        if (t < p.last) {
            BF *o = output(a,t,h)+v;
            o[0] = o[32] = BF(0.f);
        }
        return;
    }
    if (t < p.last) {
        const BF *o = output(a,t,h)+v;
        gate(a,t,h,float(o[0]),float(o[32]));
    }
    const int dst = p.row.dest(a,p.last-1);
    if (dst < 0) return;
    for (int i=tid; i<K+R*(K+V); i+=256) {
        const int c = i < K ? Q0+h*K+i : i < K+R*K ?
            K0+h*R*K+(i-K) : V0+h*R*V+(i-K-R*K);
        BF x = sample(a,p.row,p.last-3,c);
        BF y = sample(a,p.row,p.last-2,c);
        BF z = sample(a,p.row,p.last-1,c);
        BF *ptr = history(a,dst)+c;
        ptr[0] = x;
        ptr[C] = y;
        ptr[2*C] = z;
    }
}
}  // namespace
}  // namespace hbm5::gdp

extern "C" size_t hbm5_gdp_prefill_workspace_bytes(int tokens, int sequences) {
    using namespace hbm5::gdp;
    if (!valid_shape(tokens,sequences)) return 0;
    const size_t pieces=capacity(tokens,sequences);
    auto wy=[](size_t n) { return H*(n*sizeof(Tile)+((n+1)/2)*sizeof(Transform)); };
    if (!candidate::direct(tokens)) return wy(pieces);
    const size_t ordered_bytes=H*pieces*sizeof(OrderedTile);
    if (candidate::direct(candidate::wy_limit)) return ordered_bytes;
    // A model reserves the maximum shape once and reuses it for shorter
    // prompts. Avoid a sizing discontinuity at the dispatch boundary.
    const size_t floor=wy(capacity(candidate::wy_limit,sequences));
    return ordered_bytes<floor ? floor : ordered_bytes;
}

extern "C" cudaError_t hbm5_gdp_prefill(const Hbm5GdpArgs *a, void *workspace,
                                         size_t bytes, cudaStream_t stream) {
    using namespace hbm5::gdp;
    if (!a || !valid(*a) || a->parent_idx || !workspace || (reinterpret_cast<uintptr_t>(workspace)&15) ||
        bytes < hbm5_gdp_prefill_workspace_bytes(a->tokens,a->sequences))
        return cudaErrorInvalidValue;
    dim3 grid(capacity(a->tokens,a->sequences)*H);
    if (candidate::direct(a->tokens)) {
        auto* ordered_tiles=static_cast<OrderedTile*>(workspace);
        auto e=launch(organize,grid,256,stream,*a,ordered_tiles);
        if (e!=cudaSuccess) return e;
        // Long, single-sequence chunks have only a few resident V
        // rows per SM. Reuse a lookahead tile across eight such rows.
        if (a->tokens>=2048 && a->sequences==1)
            e=launch(wave::transport<2,true,1>,dim3(H,V/8),64,stream,*a,ordered_tiles);
        else
            e=launch(ordered,dim3(a->sequences*H,V/4),32,stream,*a,ordered_tiles);
        if (e!=cudaSuccess) return e;
        return launch(finish,grid,256,stream,*a);
    }
    Tile *tiles=static_cast<Tile *>(workspace);
    auto *work=reinterpret_cast<Transform *>(tiles+size_t(capacity(a->tokens,a->sequences))*H);
    auto e = launch(factorize, grid, 256, stream, *a, tiles, work);
    if (e != cudaSuccess) return e;
    e = launch(fold, dim3(a->sequences*H,V/Stripe), 2*Group, stream, *a, tiles, work);
    if (e != cudaSuccess) return e;
    return launch(finish, grid, 256, stream, *a);
}
