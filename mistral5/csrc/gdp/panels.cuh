#pragma once
namespace panels {
// Each packet is a float4 across adjacent rows and a neighboring K pair.
// Preparation converts BF16 once. Eight lanes in a warp share a K16 slice.
// The two complementary channel groups consume identical activation addresses.
template<int Rows,int Team>
__device__ __forceinline__ void prepare(const Input& a,int row) {
    static_assert(Rows==4 || Rows==8);
    wide_prep<false,false,Team>(a,row);
    auto* dst=reinterpret_cast<float4*>(a.converted)+(row/Rows)*D*(Rows/4);
    const auto* src=as_bf(a.reader.normed)+row*D;
    #pragma unroll 4
    for (int i=threadIdx.x;i<D/2;i+=Team) {
        const int j=(i/8)*(4*Rows)+((row%Rows)/2)*8+(i&7);
        reinterpret_cast<float2*>(dst+j)[row&1]=bf_pair(pair_bf(src+2*i));
    }
}

template<int Rows>
struct Tile {
    float2 v[Rows][2];
    __device__ __forceinline__ void dot(uint2 f,const float4* x) {
        const float2 a=bf_pair(f.x),b=bf_pair(f.y);
        #pragma unroll
        for (int i=0;i<Rows;i+=2) {
            const float4 r=x[i*4];
            v[i][0].x=__fmaf_rn(a.x,r.x,v[i][0].x);
            v[i][0].y=__fmaf_rn(a.y,r.y,v[i][0].y);
            v[i][1].x=__fmaf_rn(b.x,r.x,v[i][1].x);
            v[i][1].y=__fmaf_rn(b.y,r.y,v[i][1].y);
            v[i+1][0].x=__fmaf_rn(a.x,r.z,v[i+1][0].x);
            v[i+1][0].y=__fmaf_rn(a.y,r.w,v[i+1][0].y);
            v[i+1][1].x=__fmaf_rn(b.x,r.z,v[i+1][1].x);
            v[i+1][1].y=__fmaf_rn(b.y,r.w,v[i+1][1].y);
        }
    }
    __device__ __forceinline__ void join(const Tile& b) {
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                v[i][j].x+=b.v[i][j].x;
                v[i][j].y+=b.v[i][j].y;
            }
        }
    }
    template<int Bit>
    __device__ __forceinline__ void exchange() {
        const bool right=threadIdx.x&Bit;
        #pragma unroll
        for (int i=0;i<Rows;++i) if (!(i&Bit)) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                auto l=v[i][j],r=v[i+Bit][j];
                auto t=right?l:r;
                t.x=__shfl_xor_sync(full,t.x,Bit,8);
                t.y=__shfl_xor_sync(full,t.y,Bit,8);
                v[i][j]=right?t:l;
                v[i+Bit][j]=right?r:t;
            }
        }
    }
    template<bool Serial>
    __device__ __forceinline__ float2 reduce() {
        exchange<1>();exchange<2>();
        if constexpr (Rows==8) exchange<4>();
        if constexpr (Serial) {
            float2 out{};
            #pragma unroll
            for (int i=0;i<8;++i) {
                auto p=v[i%Rows][0],q=v[i%Rows][1];
                if constexpr (Rows==4) if (i>=4) {
                    p.x=__shfl_xor_sync(full,p.x,4,8);p.y=__shfl_xor_sync(full,p.y,4,8);
                    q.x=__shfl_xor_sync(full,q.x,4,8);q.y=__shfl_xor_sync(full,q.y,4,8);
                }
                out.x=__fadd_rn(__fadd_rn(out.x,p.x),p.y);
                out.y=__fadd_rn(__fadd_rn(out.y,q.x),q.y);
            }
            return out;
        } else {
            if constexpr (Rows==4) {
                #pragma unroll
                for (int i=0;i<Rows;++i) {
                    #pragma unroll
                    for (int j=0;j<2;++j) {
                        v[i][j].x+=__shfl_xor_sync(full,v[i][j].x,4,8);
                        v[i][j].y+=__shfl_xor_sync(full,v[i][j].y,4,8);
                    }
                }
            }
            #pragma unroll
            for (int d=Rows/2;d;d>>=1) {
                #pragma unroll
                for (int i=0;i<d;++i) {
                    #pragma unroll
                    for (int j=0;j<2;++j) {
                        v[i][j].x+=v[i+d][j].x;
                        v[i][j].y+=v[i+d][j].y;
                    }
                }
            }
            return {v[0][0].x+v[0][0].y,v[0][1].x+v[0][1].y};
        }
    }
};
constexpr int Slice=256;
template<int Rows,int Team>
__device__ __forceinline__ void load(float4* shared,const float4* x,int block) {
    constexpr int N=Slice*Rows/4;
    #pragma unroll
    for (int i=threadIdx.x;i<N;i+=Team)
        __pipeline_memcpy_async(shared+(block&1)*N+i,x+block*N+i,sizeof(float4));
    __pipeline_commit();
}

template<int Rows,int Team,bool Stage,bool Serial,bool Single>
__device__ __forceinline__ float2 project(const BF* w,const float4* x,float4* buffer,int col) {
    constexpr int N=Slice*Rows/4;
    const int p=threadIdx.x&7;
    const auto* weights=reinterpret_cast<const uint2*>(w)+(col/16)*(D/16)*64+
                        (col&7)*8+(p&3)*2+(p>>2);
    Tile<Rows> total{},extra{};
    if constexpr (Stage) load<Rows,Team>(buffer,x,0);
    #pragma unroll 1
    for (int tile=0;tile<D/Slice;++tile) {
        if constexpr (Stage) {
            __pipeline_wait_prior(0);
            __syncthreads();
            if (tile+1<D/Slice) load<Rows,Team>(buffer,x,tile+1);
        }
        const float4* b=(Stage?buffer+(tile&1)*N:x+tile*N)+p;
        const uint2* a=weights+tile*Slice*4;
        #pragma unroll 2
        for (int k=0;k<Slice/16;k+=(Single?1:2)) {
            if constexpr (Serial) extra.dot(a[k*64],b+k*4*Rows);
            else {
                total.dot(a[k*64],b+k*4*Rows);
                if constexpr (!Single) extra.dot(a[(k+1)*64],b+(k+1)*4*Rows);
            }
        }
        if constexpr (Serial) {
            if ((tile&1) || (col>=K0 && col<V0)) {
                total.join(extra);
                extra={};
            }
        }
    }
    if constexpr (Stage) __syncthreads();
    if constexpr (!Single) total.join(extra);
    return total.template reduce<Serial>();
}

template<int Rows,int Team,bool Stage>
__global__ void __launch_bounds__(Team,1) gdp_fused_in_proj_pack_panel(DecodeInput d) {
    const auto& a=d.a;
    for (int row=blockIdx.x;row<a.n;row+=gridDim.x) prepare<Rows,Team>(a,row);
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int align=d.alignment,panels=a.n/Rows;
    constexpr int Warps=Team/32;
    static_assert((K0/8)%Warps==0 && ((V0-K0)/16)%Warps==0 && ((G0-V0)/8)%Warps==0 &&
                  ((P-G0)/8)%Warps==0 && Gates%Warps==0);
    const int channels=align==16?WideA16:P/8;
    const int jobs=(channels+Gates)/Warps;
    const int lane=threadIdx.x&31;
    __shared__ float4 buffer[Stage?2*Slice*(Rows/4):1];
    for (int item=blockIdx.x;item<jobs*panels;item+=gridDim.x) {
        const bool group=a.n>=256;
        const int t=(group?item/jobs:item%panels)*Rows;
        int id=(group?item%jobs:item/panels)*Warps+threadIdx.x/32;
        if (id>=channels) {
            ordered_gate<Rows>(a,t,id-channels);
            continue;
        }
        if (align==16 && id>=K0/8) {
            if (id<K0/8+(V0-K0)/16) {
                const int col=K0+(id-K0/8)*16;
                const auto v=partition_bf<D,true>(as_bf(a.reader.normed),a.qkv.w,a.n,t,col,a.plan.k);
                const int row=2*(lane&3);
                if (row<Rows) {
                    auto* out=a.out+size_t(t+row)*P+col+lane/4;
                    out[0]=bf16(v.x);out[P]=bf16(v.y);
                    out[8]=bf16(v.z);out[P+8]=bf16(v.w);
                }
                continue;
            }
            id+=(V0-K0)/16;
        }
        const int col=(id/2)*16+(id&1)*4+lane/8;
        const auto* x=reinterpret_cast<const float4*>(a.converted)+size_t(t)*D/4;
        const float2 v=align==2?project<Rows,Team,Stage,true,true>(a.qkv.w,x,buffer,col):
            align==16 && col>=G0?project<Rows,Team,Stage,false,true>(a.qkv.w,x,buffer,col)
                               :project<Rows,Team,Stage,false,false>(a.qkv.w,x,buffer,col);
        if ((lane&7)<Rows) {
            auto* out=a.out+size_t(t+(lane&7))*P+col;
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}
template<int Rows,int Team,bool Stage>
cudaError_t schedule(DecodeInput d,cudaStream_t s) {
    const int jobs=(d.alignment==16?WideA16:P/8)+Gates;
    return batch_launch<gdp_fused_in_proj_pack_panel<Rows,Team,Stage>,Team,independent_decode<4>>(
          d,(d.a.n/Rows)*(jobs/(Team/32)),s);
}
template<int Team,bool Stage>
cudaError_t run(DecodeInput d,cudaStream_t s) {
    return d.a.n==4 ? schedule<4,Team,Stage>(d,s):schedule<8,Team,Stage>(d,s);
}
} // namespace panels
