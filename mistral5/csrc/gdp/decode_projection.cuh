#pragma once

// One warp reads a complete packed 16x16 tile. Each quartet covers two
// output channels, and each lane holds four K positions per output. These
// are independent dot products for adjacent graph rows. A branch never
// participates in another branch's reduction.
struct DecodeInput { Input a; int alignment; };

__device__ __forceinline__ float2 bf_pair(unsigned v) {
    return {__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u)};
}

template<int Rows>
struct Stripe16 {
    float2 part[Rows][2][2];

    template<int Width>
    __device__ __forceinline__ void add_tile(const uint4* w,const BF* x,int t,int n,int k) {
        const auto a=w[k*32];
        const float2 weight[2][2]={{bf_pair(a.x),bf_pair(a.z)},{bf_pair(a.y),bf_pair(a.w)}};
        const int p=(threadIdx.x&3)*2;
        #pragma unroll
        for (int row=0;row<Rows;++row) {
            const BF* src=x+size_t(min(t+row,n-1))*Width+k*16+p;
            #pragma unroll
            for (int h=0;h<2;++h) {
                float2 v=bf_pair(pair_bf(src+h*8));
                #pragma unroll
                for (int j=0;j<2;++j) {
                    auto& s=part[row][j][h];
                    s.x=__fmaf_rn(weight[j][h].x,v.x,s.x);
                    s.y=__fmaf_rn(weight[j][h].y,v.y,s.y);
                }
            }
        }
    }

    __device__ __forceinline__ void join(const Stripe16& other) {
        #pragma unroll
        for (int row=0;row<Rows;++row) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                #pragma unroll
                for (int h=0;h<2;++h) {
                    auto& s=part[row][j][h];
                    auto u=other.part[row][j][h];
                    s.x=__fadd_rn(s.x,u.x);
                    s.y=__fadd_rn(s.y,u.y);
                }
            }
        }
    }

    template<bool Serial>
    __device__ __forceinline__ float finish(int row,int j) const {
        if constexpr (Serial) {
            float total=0.f;
            #pragma unroll
            for (int h=0;h<2;++h) {
                auto v=part[row][j][h];
                #pragma unroll
                for (int u=0;u<4;++u) {
                    total=__fadd_rn(total,__shfl_sync(full,v.x,u,4));
                    total=__fadd_rn(total,__shfl_sync(full,v.y,u,4));
                }
            }
            return total;
        } else {
            auto a=part[row][j][0], b=part[row][j][1];
            float x=__fadd_rn(a.x,b.x), y=__fadd_rn(a.y,b.y);
            #pragma unroll
            for (int shift=2;shift;shift>>=1) {
                x=__fadd_rn(x,__shfl_xor_sync(full,x,shift,4));
                y=__fadd_rn(y,__shfl_xor_sync(full,y,shift,4));
            }
            return __fadd_rn(x,y);
        }
    }
};

template<int Rows,int Width>
__device__ __forceinline__ float2 vector_tile(const BF* matrix,const BF* x,int n,int t,
                                            int col,int alignment) {
    float2 selected{};
    const auto* w=reinterpret_cast<const uint4*>(matrix)+(col/16)*(Width/16)*32+(threadIdx.x&31);
    Stripe16<Rows> total{};
    if (alignment==2) {
        // A2 folds 16 stripes in ascending order. A separate sum for each
        // 512-column tile (256 for K) keeps the original FP32 boundaries.
        const int span=(Width==D && col>=K0 && col<V0) ? 16 : 32;
        static_assert(Width%512==0);
        #pragma unroll 1
        for (int first=0;first<Width/16;first+=span) {
            Stripe16<Rows> partial{};
            #pragma unroll 1
            for (int k=first;k<first+span;++k) partial.template add_tile<Width>(w,x,t,n,k);
            total.join(partial);
        }
        #pragma unroll
        for (int row=0;row<Rows;++row) {
            const float2 v={total.template finish<true>(row,0),total.template finish<true>(row,1)};
            if ((threadIdx.x&3)==row) selected=v;
        }
    } else {
        // A16 output gates use 16 stripes. The other vector paths reduce
        // 32 stripes by distance 16,8,4,2,1 in that order.
        if (Width==D && alignment==16 && col>=G0) {
            #pragma unroll 1
            for (int k=0;k<Width/16;++k) total.template add_tile<Width>(w,x,t,n,k);
        } else {
            Stripe16<Rows> upper{};
            #pragma unroll 1
            for (int k=0;k<Width/16;k+=2) {
                total.template add_tile<Width>(w,x,t,n,k);
                upper.template add_tile<Width>(w,x,t,n,k+1);
            }
            total.join(upper);
        }
        #pragma unroll
        for (int row=0;row<Rows;++row) {
            const float2 v={total.template finish<false>(row,0),total.template finish<false>(row,1)};
            if ((threadIdx.x&3)==row) selected=v;
        }
    }
    return selected;
}

template<int Rows>
__device__ __forceinline__ void ordered_gate(Input a,int t,int c) {
    const int lane=threadIdx.x&31;
    float acc[Rows]={};
    #pragma unroll 4
    for (int k=lane;k<D;k+=32) {
        float v=f32(a.db[c*D+k]);
        #pragma unroll
        for (int j=0;j<Rows;++j)
            acc[j]=__fmaf_rn(v,f32(as_bf(a.reader.normed)[size_t(min(a.n-1,t+j))*D+k]),acc[j]);
    }
    #pragma unroll
    for (int j=0;j<Rows;++j) {
        const float v=warp_sum(acc[j]);
        if (!lane && t+j<a.n) a.logits[size_t(t+j)*Gates+c]=bf16(v);
    }
}

constexpr int DecodeTiles=P/16+Gates;
static_assert(DecodeTiles%4==0);

template<int Rows>
__device__ __forceinline__ void ordered_input_tile(DecodeInput d,int item) {
    const int t=(item/DecodeTiles)*Rows, idx=item%DecodeTiles;
    const auto& a=d.a;
    if (idx>=P/16) {
        ordered_gate<Rows>(a,t,idx-P/16);
        return;
    }
    const int lane=threadIdx.x&31, col=idx*16, c=col+lane/4;
    const BF* x=as_bf(a.reader.normed);
    if (d.alignment==16 && col>=K0 && col<V0) {
        // Naturally aligned K uses ascending m16n8k16 across its full width.
        float4 v=partition_bf<D,true>(x,a.qkv.w,a.n,t,col,a.plan.k);
        int r=t+2*(lane&3);
        if (r<min(t+Rows,a.n)) {
            BF* dst=a.out+size_t(r)*P+c;
            dst[0]=bf16(v.x);
            dst[8]=bf16(v.z);
            if (r+1<min(t+Rows,a.n)) {
                dst[P]=bf16(v.y);
                dst[P+8]=bf16(v.w);
            }
        }
        return;
    }
    const float2 v=vector_tile<Rows,D>(a.qkv.w,x,a.n,t,col,d.alignment);
    const int row=lane&3;
    if (row<Rows && t+row<a.n) {
        BF* dst=a.out+size_t(t+row)*P+c;
        dst[0]=bf16(v.x);
        dst[8]=bf16(v.y);
    }
}

struct ReadDecode { DecodeInput input; bool prepared; };
template<int Rows>
__global__ void __launch_bounds__(128,1) gdp_fused_in_proj_pack_decode(ReadDecode args) {
    const DecodeInput d=args.input;
    if (!args.prepared) {
        for (int r=blockIdx.x;r<d.a.n;r+=gridDim.x) compact_prep<false,false,128>(d.a,r);
        cooperative_groups::this_grid().sync();
    }
    if (d.a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int total=(d.a.n+Rows-1)/Rows*DecodeTiles;
    for (int i=4*blockIdx.x+threadIdx.x/32;i<total;i+=gridDim.x*4)
        ordered_input_tile<Rows>(d,i);
}

template<int Rows>
cudaError_t independent_decode(DecodeInput d,cudaStream_t stream) {
    gdp_read_input<false><<<d.a.n,Threads,0,stream>>>(d.a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    int tasks=(d.a.n+Rows-1)/Rows*(DecodeTiles/4);
    gdp_fused_in_proj_pack_decode<Rows><<<tasks,128,0,stream>>>({d,true});
    return cudaGetLastError();
}

#include "narrow.cuh"
#include "wide_ordered.cuh"
#include "ordered_write.cuh"
#include "panels.cuh"
#include "hpanel.cuh"
#include "bf16_wq_tier.cuh"
#include "bf16_wq_shared.cuh"

template<int Rows>
cudaError_t prepared_decode(ReadDecode args,cudaStream_t s) { return independent_decode<Rows>(args.input,s); }

template<int Rows>
cudaError_t ordered_input(DecodeInput d,cudaStream_t stream) {
    // Stage FP32 pairs in the existing decode scratch. Each CTA must
    // cover four or eight complete rows for the asynchronous K256 path.
    const int n=d.a.n;
    // Aligned K uses natural HMMA K16 updates. Reuse packed weight
    // fragments across four octets when the scheduled panel is complete.
    if (d.alignment==16 && d.a.plan.k.step==D/16 && !d.a.plan.k.half) {
        switch (n) {
        case 16:
            return hpanel::launch<8,1,true>(d,stream);
        case 32: case 64: case 128: case 256: case 512:
            return hpanel::launch<8,4,true>(d,stream);
        }
    }
    if (((n==4 || n==8) && narrow_enabled()) || (n>=64 && n<=512 && !(n&7)))
        return panels::run<256,true>(d,stream);
    // Beyond 512 a full octet only changes its grid traversal.
    if (n>8 && !(n&7)) return eight_input<true,true>(d,stream);
    int tasks=(d.a.n+Rows-1)/Rows*(DecodeTiles/4);
    return batch_launch<gdp_fused_in_proj_pack_decode<Rows>,128,prepared_decode<Rows>>(ReadDecode{d,false},tasks,stream);
}

template<int Rows>
__global__ void __launch_bounds__(32,1) gdp_wo_wide_write_decode(Output a,int alignment) {
    static_assert(8%Rows==0 && Rows<=4);
    const int lane=threadIdx.x;
    __shared__ WideFactors factors;
    if (lane<3) {
        factors.write[lane]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[lane]));
        factors.retain[lane]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[lane])),1.f);
        if (a.next.read_logit) factors.read[lane]=read_weight(a.next,lane);
    }
    const int t=blockIdx.x/OutTiles*Rows, col=blockIdx.x%OutTiles*16, c=col+lane/4;
    const float2 v=vector_tile<Rows,O>(a.wo.w,a.x,a.n,t,col,alignment);
    __syncwarp();
    const int row=lane&3;
    if (row<Rows && t+row<a.n) {
        write_streams(a,factors,t+row,c,v.x);
        write_streams(a,factors,t+row,c+8,v.y);
    }
    if (!a.next.read_logit) return;
    const int first=t&~7, live=min(8,a.n-first);
    const unsigned target=OutTiles*((live+Rows-1)/Rows);
    __syncwarp();
    int last=0;
    if (!lane) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
        last=done.fetch_add(1u,cuda::memory_order_acq_rel)==target-1;
    }
    if (__shfl_sync(full,last,0)) {
        #pragma unroll 1
        for (int r=first;r<first+live;++r) {
            const size_t offset=size_t(r)*D;
            const float ss=row_warp_512(a.mixed+offset,lane);
            normalize_reader(a,offset,lane,32,inverse_rms(warp_sum(ss)));
        }
    }
}

template<int Rows>
cudaError_t ordered_output(Output a,int alignment,cudaStream_t stream) {
    if (a.n>8 && !(a.n&7)) return writers::wide_panel(a,alignment,stream);
    // Complete octets above eight have already returned. The smaller
    // panel covers both narrow decode and partial final octets.
    if (a.n<=512 && narrow_enabled()) return writers::short_panel(a,alignment,stream);
    gdp_wo_wide_write_decode<Rows><<<OutTiles*((a.n+Rows-1)/Rows),32,0,stream>>>(a,alignment);
    return cudaGetLastError();
}

inline bool ordered_decode(int rows) {
    const char* limit=std::getenv("HBM5_GDP_DECODE_ROWS");
    return rows<=(limit ? std::atoi(limit) : 4096);
}
