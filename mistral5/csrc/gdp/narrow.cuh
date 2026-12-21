#pragma once
// Divide a packed 16-column tile between four or eight independent warps.
// The K32 version assigns one consecutive K stripe to each lane. Sixteen
// stripes per channel leave the other half-warp free for another pair.
template<int Rows>
struct alignas(2*Rows) NarrowColumn { BF item[Rows]; };
template<int Rows,int Width,bool Half,bool Columns=false>
__device__ __forceinline__ float2 narrow(const BF* matrix,const BF* x_in,int align,int rows,int t,int tile,int sub) {
    float2 selected{};
    const int lane=threadIdx.x&31;
    const int p=Half ? lane&15 : lane;
    const int g=Half ? sub*2+lane/16 : sub;
    const int col=tile*16+g;
    const int ia=tile*(Width/16)*32+g*4+((p>>1)&3)+(p>>4)*32;
    const auto* w=reinterpret_cast<const uint4*>(matrix)+ia;
    const int span=Half && align==2 ? (Width==D && col>=K0 && col<V0 ? 256 : 512) : Width;
    float2 sums[Rows]={};
    #pragma unroll 1
    for (int start=0;start<Width;start+=span) {
        float2 acc[Rows]={};
        #pragma unroll 2
        for (int k=start;k<start+span;k+=Half ? 16:32) {
            uint4 f=w[k*2];
            unsigned lo=(p&8)?f.z:f.x,hi=(p&8)?f.w:f.y;
            float v=__uint_as_float(p&1 ? lo&0xffff0000u : lo<<16);
            float u=__uint_as_float(p&1 ? hi&0xffff0000u : hi<<16);
            NarrowColumn<Rows> activations{};
            if constexpr (Columns)
                activations=reinterpret_cast<const NarrowColumn<Rows>*>(x_in)[k+p];
            #pragma unroll
            for (int row=0;row<Rows;++row) {
                float x=Columns ? f32(activations.item[row])
                                : f32(x_in[size_t(min(rows-1,t+row))*Width+k+p]);
                acc[row].x=__fmaf_rn(x,v,acc[row].x);
                acc[row].y=__fmaf_rn(x,u,acc[row].y);
            }
        }
        #pragma unroll
        for (int row=0;row<Rows;++row) {
            sums[row].x+=acc[row].x;
            sums[row].y+=acc[row].y;
        }
    }
    #pragma unroll
    for (int row=0;row<Rows;++row) {
        auto v=sums[row];
        if (Half && align==2) {
            float2 total{};
            #pragma unroll
            for (int j=0;j<16;++j) {
                total.x+=__shfl_sync(full,v.x,j,16);
                total.y+=__shfl_sync(full,v.y,j,16);
            }
            v=total;
        } else {
            #pragma unroll
            for (int d=Half ? 8:16;d;d/=2) {
                v.x+=__shfl_xor_sync(full,v.x,d);
                v.y+=__shfl_xor_sync(full,v.y,d);
            }
        }
        if (p==row) selected=v;
    }
    return selected;
}

// A16 uses the original HMMA fragment for the K range. Adjacent bands
// have one warp per two output channels, or four when K has 16 stripes.
constexpr int NarrowA16=K0/2+(V0-K0)/16+(G0-V0)/2+(P-G0)/4;
__host__ __device__ inline int narrow_jobs(int align) {
    return (align==16 ? NarrowA16 : align==2 ? P/4 : P/2)+Gates;
}
template<int Rows,bool Columns=false>
__device__ __forceinline__ void narrow_task(DecodeInput d,int item,int jobs) {
    const auto& a=d.a;
    const int l=d.alignment, lane=threadIdx.x&31;
    if (item>=jobs-Gates) {
        ordered_gate<Rows>(a,0,item-(jobs-Gates));
        return;
    }
    int group=item;
    if (l==16) {
        constexpr int first=K0/2,last=first+(V0-K0)/16,gate=last+(G0-V0)/2;
        if (item>=first && item<last) {
            ordered_input_tile<Rows>(d,K0/16+item-first);
            return;
        }
        if (item>=gate) group=G0/4+item-gate;
        else if (item>=last) group=V0/2+item-last;
    }
    const bool half=l==2 || (l==16 && item>=NarrowA16-(P-G0)/4);
    const int tile=half ? group/4:group/8,sub=half ? group%4:group%8;
    const auto* x=Columns ? reinterpret_cast<const BF*>(a.converted):as_bf(a.reader.normed);
    auto v=half ? narrow<Rows,D,true,Columns>(a.qkv.w,x,l,a.n,0,tile,sub)
                : narrow<Rows,D,false,Columns>(a.qkv.w,x,l,a.n,0,tile,sub);
    const int row=half ? lane&15:lane;
    if (row<a.n) {
        int c=tile*16+(half ? sub*2+lane/16:sub);
        auto* out=a.out+row*P+c;
        out[0]=bf16(v.x);out[8]=bf16(v.y);
    }
}

template<int Rows,bool Coop,bool Columns=false>
__global__ void __launch_bounds__(128,1) gdp_fused_in_proj_pack_narrow(DecodeInput d) {
    if constexpr (Coop) {
        for (int r=blockIdx.x;r<d.a.n;r+=gridDim.x) {
            wide_prep<false,false,128>(d.a,r);
            if constexpr (Columns) {
                // One aligned vector of all token activations per K.
                // The same scratch is dead before recurrence.
                auto* x=as_bf(d.a.reader.normed);
                auto* out=reinterpret_cast<BF*>(d.a.converted);
                for (int k=threadIdx.x;k<D;k+=128) out[k*Rows+r]=x[r*D+k];
            }
        }
        cooperative_groups::this_grid().sync();
    }
    if (d.a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    int jobs=narrow_jobs(d.alignment);
    for (int i=4*blockIdx.x+threadIdx.x/32;i<jobs;i+=4*gridDim.x)
        narrow_task<Rows,Columns>(d,i,jobs);
}

template<int Rows>
cudaError_t independent_narrow(DecodeInput d,cudaStream_t s) {
    gdp_read_input<false><<<d.a.n,Threads,0,s>>>(d.a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    gdp_fused_in_proj_pack_narrow<Rows,false><<<narrow_jobs(d.alignment)/4,128,0,s>>>(d);
    return cudaGetLastError();
}
template<int Rows,bool Columns=false>
cudaError_t narrow_input(DecodeInput d,cudaStream_t s) {
    return batch_launch<gdp_fused_in_proj_pack_narrow<Rows,true,Columns>,128,independent_narrow<Rows>>(
             d,narrow_jobs(d.alignment)/4,s);
}
template<int Rows>
__global__ void __launch_bounds__(128,1) gdp_wo_wide_write_narrow(Output a,int align) {
    const int tid=threadIdx.x,lane=tid&31;
    const bool half=align==2;
    const int groups=half ? 4:8, blocks=OutTiles*groups/4;
    const int t=(blockIdx.x/blocks)*Rows;
    const int id=blockIdx.x%blocks*4+tid/32,tile=id/groups,sub=id%groups;
    __shared__ WideFactors f;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    auto v=half ? narrow<Rows,O,true>(a.wo.w,a.x,align,a.n,t,tile,sub)
                : narrow<Rows,O,false>(a.wo.w,a.x,align,a.n,t,tile,sub);
    __syncthreads();
    const int row=half ? lane&15:lane;
    if (row<Rows && t+row<a.n) {
        int c=tile*16+(half ? sub*2+lane/16:sub);
        write_streams(a,f,t+row,c,v.x);
        write_streams(a,f,t+row,c+8,v.y);
    }
    if (!a.next.read_logit) return;
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[0]);
        last=done.fetch_add(1u,cuda::memory_order_acq_rel)==gridDim.x-1;
    }
    __syncthreads();
    if (last) {
        for (int r=tid/32;r<a.n;r+=4) {
            const size_t start=size_t(r)*D;
            const float ss=row_warp_512(a.mixed+start,lane);
            normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
        }
    }
}
template<int Rows>
cudaError_t narrow_output(Output a,int alignment,cudaStream_t s) {
    int grid=OutTiles*(alignment==2 ? 1:2)*((a.n+Rows-1)/Rows);
    gdp_wo_wide_write_narrow<Rows><<<grid,128,0,s>>>(a,alignment);
    return cudaGetLastError();
}
inline bool narrow_enabled() {
    const char* value=std::getenv("HBM5_GDP_NARROW");
    return !value || value[0]!='0';
}
