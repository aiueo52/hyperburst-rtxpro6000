#pragma once
namespace writers {
template<int Team,int Rows,int Blocks>
__device__ __forceinline__ void finish(Output a,int t) {
    static_assert(Blocks<256 && Team%32==0);
    if (!a.next.read_logit) return;
    const unsigned tid=threadIdx.x;
    // Four disjoint completion subcounts. Rows==1 is used only for
    // n<=4, Rows==2 through Rows==8 have at most four panels per group.
    const unsigned shift=8*((t&7)/Rows);
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> ticket(a.tickets[t/8]);
        unsigned old=ticket.fetch_add(1u<<shift,cuda::memory_order_acq_rel);
        last=((old>>shift)&255u)==Blocks-1;
    }
    __syncthreads();
    if (!last) return;
    constexpr int Group=Team/Rows;
    if constexpr (Group<=32) {
        const int lane=tid&31;
        for (int r=t+tid/32;r<min(t+Rows,a.n);r+=Team/32) {
            const size_t start=size_t(r)*D;
            float ss=row_warp_512(a.mixed+start,lane);
            normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
        }
    } else {
        static_assert(Group==64 || Group==128 || Group==256);
        const int r=t+tid/Group, lane=tid%Group;
        size_t start=size_t(r)*D;
        __shared__ float partial[Team];
        float sum=0;
        if (r<a.n) {
            auto* data=reinterpret_cast<const RmsVec4*>(a.mixed+start);
            sum=row_segment_512(data,lane);
            if constexpr (Group<256) sum=__fadd_rn(sum,row_segment_512(data,lane+128));
            if constexpr (Group==64) sum=__fadd_rn(sum,__fadd_rn(row_segment_512(data,lane+64),row_segment_512(data,lane+192)));
        }
        partial[tid]=sum;
        __syncthreads();
        const float* s=partial+(tid/Group)*Group+(lane&31);
        float z[4]={};
        #pragma unroll
        for (int i=0;i<min(4,Group/32);++i) {
            z[i]=s[32*i];
            if constexpr (Group==256) z[i]=__fadd_rn(z[i],s[32*i+128]);
        }
        float ss;
        if constexpr (Group==64) ss=__fadd_rn(z[0],z[1]);
        else ss=__fadd_rn(__fadd_rn(z[0],z[2]),__fadd_rn(z[1],z[3]));
        if (r<a.n) normalize_reader(a,start,lane,Group,inverse_rms(warp_sum(ss)));
    }
}
__device__ __forceinline__ void load_factors(const Output& a,WideFactors& f) {
    int tid=threadIdx.x;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
}
template<int Rows,bool Half>
__global__ void __launch_bounds__(Half ? 128:256,1) gdp_wo_wide_write_panel(Output a,int align) {
    constexpr int Team=Half?128:256;
    const int tid=threadIdx.x,lane=tid&31;
    const int t=(blockIdx.x/OutTiles)*Rows,tile=blockIdx.x%OutTiles,sub=tid/32;
    __shared__ WideFactors f;
    __shared__ float tmp[Rows][16];
    load_factors(a,f);
    auto v=narrow<Rows,O,Half>(a.wo.w,a.x,align,a.n,t,tile,sub);
    const int i=Half ? lane&15 : lane;
    if (i<Rows) {
        const int c=Half ? sub*2+lane/16:sub;
        tmp[i][c]=v.x;
        tmp[i][c+8]=v.y;
    }
    __syncthreads();
    if (tid<Rows*16 && t+tid/16<a.n)
        write_streams(a,f,t+tid/16,tile*16+(tid&15),tmp[tid/16][tid&15]);
    finish<Team,Rows,OutTiles>(a,t);
}
template<int Rows>
cudaError_t small(Output a,int align,cudaStream_t s) {
    if constexpr (Rows==1) if (a.n>4) return cudaErrorInvalidValue;
    const int count=(a.n+Rows-1)/Rows*OutTiles;
    if (align==2) gdp_wo_wide_write_panel<Rows,true><<<count,128,0,s>>>(a,align);
    else gdp_wo_wide_write_panel<Rows,false><<<count,256,0,s>>>(a,align);
    return cudaGetLastError();
}

inline cudaError_t short_panel(Output a,int align,cudaStream_t s) {
    if (a.n<=4) return small<1>(a,align,s);
    return small<2>(a,align,s);
}
struct WArgs {Output a;int align;};
template<int Team,bool Packed>
__global__ void __launch_bounds__(Team,1) gdp_wo_wide_write_octets(WArgs w) {
    constexpr int Channels=Team/4,Blocks=D/Channels;
    const auto& a=w.a;
    const int tid=threadIdx.x,lane=tid&31;
    const BF* x=a.x;
    __shared__ WideFactors f;
    load_factors(a,f);
    if constexpr (Packed) {
        static_assert(D*2+O<P);
        // Input and output projections share the dead QKV allocation.
        // Keep the two D-wide regions for update and mixed untouched.
        BF* packed=a.update+size_t(a.n)*D*2;
        for (int row=blockIdx.x;row<a.n;row+=gridDim.x) {
            auto* dst=reinterpret_cast<unsigned*>(packed)+(row&~7)*(O/2)+(row&7);
            const auto* src=a.x+row*O;
            #pragma unroll 4
            for (int j=tid;j<O/2;j+=Team) dst[j*8]=pair_bf(src+2*j);
        }
        cooperative_groups::this_grid().sync();
        x=packed;
    }
    __shared__ float tmp[8][Channels+1];
    const int panels=a.n/8;
    for (int task=blockIdx.x;task<panels*Blocks;task+=gridDim.x) {
        int t=(task%panels)*8,base=task/panels*Channels;
        const int col=(tid/64)*16+(tid/32&1)*4+lane/8;
        auto v=decode_eight<O,Packed>(a.wo.w,x,t,base+col,w.align);
        tmp[lane&7][col]=v.x;
        tmp[lane&7][col+8]=v.y;
        __syncthreads();
        #pragma unroll
        for (int p=0;p<2;++p) {
            const int i=(p*Team+tid)/Channels,c=tid%Channels;
            write_streams(a,f,t+i,base+c,tmp[i][c]);
        }
        finish<Team,8,Blocks>(a,t);
        __syncthreads();
    }
}
inline cudaError_t fallback(WArgs w,cudaStream_t s) {
    return eight_output<true>(w.a,w.align,s);
}

inline cudaError_t wide_panel(Output a,int align,cudaStream_t s) {
    constexpr int Team=256;
    int blocks=a.n/8*(D/(Team/4));
    return batch_launch<gdp_wo_wide_write_octets<Team,true>,Team,fallback>(WArgs{a,align},blocks,s);
}
} // namespace writers
