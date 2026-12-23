#pragma once
// Eight adjacent rows share one packed BF16 weight fragment. Each octet
// of a warp covers two output channels and holds all 16 K stripes in
// ascending pairs. Four octets read the two halves of each uint4 directly.
struct DecodeOctet {
    float2 v[8][2];

    template<int Width,bool Packed>
    __device__ __forceinline__ void dot(const uint2* w,const BF* x,int k) {
        const uint2 a=w[k*4];
        const float2 low=bf_pair(a.x), high=bf_pair(a.y);
        uint4 m{},n{};
        if constexpr (Packed) {
            const uint4* b=reinterpret_cast<const uint4*>(x)+k;
            m=b[0]; n=b[1];
        }
        const unsigned r[8]={m.x,m.y,m.z,m.w,n.x,n.y,n.z,n.w};
        #pragma unroll
        for (int i=0;i<8;++i) {
            const float2 t=bf_pair(Packed ? r[i] : pair_bf(x+i*Width+k));
            v[i][0].x=__fmaf_rn(low.x,t.x,v[i][0].x);
            v[i][0].y=__fmaf_rn(low.y,t.y,v[i][0].y);
            v[i][1].x=__fmaf_rn(high.x,t.x,v[i][1].x);
            v[i][1].y=__fmaf_rn(high.y,t.y,v[i][1].y);
        }
    }
    __device__ __forceinline__ void merge(const DecodeOctet& other) {
        #pragma unroll
        for (int i=0;i<8;++i) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                v[i][j].x=__fadd_rn(v[i][j].x,other.v[i][j].x);
                v[i][j].y=__fadd_rn(v[i][j].y,other.v[i][j].y);
            }
        }
    }
    // A butterfly transpose moves the eight row vectors onto their
    // destination lanes. Serial A2 reduction then needs one sum per
    // lane. The full-precision reduction order is unchanged.
    template<int Bit>
    __device__ __forceinline__ void exchange() {
        const bool right=(threadIdx.x&Bit)!=0;
        #pragma unroll
        for (int i=0;i<8;++i) if (!(i&Bit)) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                float2 a=v[i][j],b=v[i+Bit][j];
                float2 t=right?a:b;
                t.x=__shfl_xor_sync(full,t.x,Bit,8);
                t.y=__shfl_xor_sync(full,t.y,Bit,8);
                v[i][j]=right?t:a;
                v[i+Bit][j]=right?b:t;
            }
        }
    }
    template<bool Serial>
    __device__ __forceinline__ float2 reduce() {
        exchange<1>(); exchange<2>(); exchange<4>();
        if constexpr (Serial) {
            float2 total{};
            #pragma unroll
            for (int k=0;k<8;++k) {
                total.x=__fadd_rn(total.x,v[k][0].x);
                total.x=__fadd_rn(total.x,v[k][0].y);
                total.y=__fadd_rn(total.y,v[k][1].x);
                total.y=__fadd_rn(total.y,v[k][1].y);
            }
            return total;
        } else {
            #pragma unroll
            for (int d=4;d;d>>=1) {
                #pragma unroll
                for (int k=0;k<d;++k) {
                    #pragma unroll
                    for (int j=0;j<2;++j) {
                        v[k][j].x=__fadd_rn(v[k][j].x,v[k+d][j].x);
                        v[k][j].y=__fadd_rn(v[k][j].y,v[k+d][j].y);
                    }
                }
            }
            return {__fadd_rn(v[0][0].x,v[0][0].y),__fadd_rn(v[0][1].x,v[0][1].y)};
        }
    }
};

template<int Width,bool Packed>
__device__ __forceinline__ float2 decode_eight(const BF* matrix,const BF* x,int t,int col,int alignment) {
    const int p=threadIdx.x&7;
    const auto* w=reinterpret_cast<const uint2*>(matrix)+(col/16)*(Width/16)*64+
                  (col&7)*8+(p&3)*2+(p>>2);
    const BF* b=x+size_t(t)*Width+(Packed ? 16:2)*p;
    DecodeOctet total{};
    if (alignment==2) {
        const int span=(Width==D && col>=K0 && col<V0) ? 256:512;
        #pragma unroll 1
        for (int first=0;first<Width;first+=span) {
            DecodeOctet partial{};
            #pragma unroll 2
            for (int k=first;k<first+span;k+=16) partial.dot<Width,Packed>(w,b,k);
            total.merge(partial);
        }
        return total.reduce<true>();
    }
    if (Width==D && alignment==16 && col>=G0) {
        #pragma unroll 2
        for (int k=0;k<Width;k+=16) total.dot<Width,Packed>(w,b,k);
    } else {
        DecodeOctet upper{};
        #pragma unroll 1
        for (int k=0;k<Width;k+=32) {
            total.dot<Width,Packed>(w,b,k);
            upper.dot<Width,Packed>(w,b,k+16);
        }
        total.merge(upper);
    }
    return total.reduce<false>();
}

constexpr int WideA16=K0/8+(V0-K0)/16+(P-V0)/8;
template<bool Packed>
__device__ __forceinline__ void decode_eight_tile(DecodeInput d,int t,int id,int channels) {
    const Input& a=d.a;
    const int lane=threadIdx.x&31;
    if (id>=channels) {
        ordered_gate<8>(a,t,id-channels);
        return;
    }
    const BF* x=as_bf(a.reader.normed);
    if (d.alignment==16 && id>=K0/8) {
        if (id<K0/8+(V0-K0)/16) {
            const int col=K0+(id-K0/8)*16;
            const float4 v=partition_bf<D,true>(x,a.qkv.w,a.n,t,col,a.plan.k);
            BF* out=a.out+size_t(t+2*(lane&3))*P+col+lane/4;
            out[0]=bf16(v.x);out[P]=bf16(v.y);
            out[8]=bf16(v.z);out[P+8]=bf16(v.w);
            return;
        }
        id+=(V0-K0)/16;
    }
    int col=(id/2)*16+(id&1)*4+lane/8;
    if constexpr (Packed) x=reinterpret_cast<const BF*>(a.converted);
    const float2 v=decode_eight<D,Packed>(a.qkv.w,x,t,col,d.alignment);
    BF* dst=a.out+size_t(t+(lane&7))*P+col;
    dst[0]=bf16(v.x);dst[8]=bf16(v.y);
}

// Only full octets enter this kernel. A contiguous 8x2 BF16 activation
// fragment uses 32 bytes from the existing 2*D+96 byte per-row scratch.
template<bool Packed,bool TokenMajor>
__global__ void __launch_bounds__(128,1) gdp_fused_in_proj_pack_eight(DecodeInput d) {
    const auto& a=d.a;
    for (int row=blockIdx.x;row<a.n;row+=gridDim.x) {
        wide_prep<false,false,128>(a,row);
        if constexpr (Packed) {
            auto* dst=reinterpret_cast<unsigned*>(a.converted)+size_t(row&~7)*(D/2)+(row&7);
            const auto* src=as_bf(a.reader.normed)+size_t(row)*D;
            #pragma unroll 4
            for (int i=threadIdx.x;i<D/2;i+=128) dst[i*8]=pair_bf(src+2*i);
        }
    }
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int panels=a.n/8,channels=d.alignment==16 ? WideA16 : P/8;
    const int jobs=channels+Gates;
    for (int item=blockIdx.x*4+threadIdx.x/32;item<panels*jobs;item+=4*gridDim.x) {
        const int t=TokenMajor ? item%panels:item/jobs;
        const int id=TokenMajor ? item/panels:item%jobs;
        decode_eight_tile<Packed>(d,t*8,id,channels);
    }
}
template<bool Packed,bool TokenMajor>
cudaError_t eight_input(DecodeInput d,cudaStream_t s) {
    int jobs=(d.alignment==16 ? WideA16:P/8)+Gates;
    return batch_launch<gdp_fused_in_proj_pack_eight<Packed,TokenMajor>,128,independent_decode<4>>(
        d,d.a.n/8*(jobs/4),s);
}

template<bool TokenMajor>
__global__ void __launch_bounds__(128,1) gdp_wo_wide_write_eight(Output a,int alignment) {
    const int tid=threadIdx.x, lane=tid&31;
    constexpr int blocks=D/(8*4);
    const int group=TokenMajor ? blockIdx.x%(a.n/8):blockIdx.x/blocks;
    const int tile=TokenMajor ? blockIdx.x/(a.n/8):blockIdx.x%blocks;
    const int t=group*8,id=tile*4+tid/32;
    int col=(id/2)*16+(id&1)*4+lane/8;
    __shared__ WideFactors f;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    auto v=decode_eight<O,false>(a.wo.w,a.x,t,col,alignment);
    __syncthreads();
    write_streams(a,f,t+(lane&7),col,v.x);
    write_streams(a,f,t+(lane&7),col+8,v.y);
    if (!a.next.read_logit) return;
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[group]);
        last=done.fetch_add(1u,cuda::memory_order_acq_rel)==blocks-1;
    }
    __syncthreads();
    if (last) {
        #pragma unroll 1
        for (int r=t+tid/32;r<t+8;r+=4) {
            const size_t start=size_t(r)*D;
            const float ss=row_warp_512(a.mixed+start,lane);
            normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
        }
    }
}
template<bool TokenMajor>
cudaError_t eight_output(Output a,int alignment,cudaStream_t s) {
    gdp_wo_wide_write_eight<TokenMajor><<<a.n/8*(D/32),128,0,s>>>(a,alignment);
    return cudaGetLastError();
}
