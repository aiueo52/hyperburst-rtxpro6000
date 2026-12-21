#pragma once
namespace publish {
using namespace q4dual;
constexpr int Triplets=OutTiles/3;
static_assert(Triplets==64 && D==3072);
template<int Rows,int Strategy>
__device__ __forceinline__ void release(Output a,int t,int cluster) {
    static_assert(Rows==1 || Rows==2 || Rows==4);
    constexpr int GroupRows=Rows==1?2:Rows;
    const int begin=t&-GroupRows;
    constexpr int Count=Triplets*GroupRows/Rows;
    static_assert(Count<256);
    static_assert(Strategy==1 && (Rows==2 || Rows==4));
    if(!a.next.read_logit)return;
    constexpr int Size=256/GroupRows;
    int tid=threadIdx.x;
    // Each CTA owns three equal 16-column stripes 1024 channels apart.
    // Their squared 4-BF16 vector sums reproduce the original first two
    // reductions. Scratch occupies the dead space after mixed inputs.
    float* terms=reinterpret_cast<float*>(a.mixed+size_t(a.n)*D);
    __syncthreads();
    if(tid<Rows*4) {
        int r=t+tid/4,c=cluster*4+(tid&3);
        auto x=reinterpret_cast<const RmsVec4*>(a.mixed+r*D);
        terms[256*r+c]=live_wo::segment(x[c],x[c+256],x[c+512]);
    }
    __shared__ int last;
    __syncthreads();
    if(!tid) {
        const unsigned shift=8*((begin&7)/GroupRows);
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> ticket(a.tickets[begin/8]);
        unsigned seen=ticket.fetch_add(1u<<shift,cuda::memory_order_acq_rel);
        last=((seen>>shift)&255u)==Count-1;
    }
    __syncthreads();
    if(!last || tid>=256)return;
    int r=begin+tid/Size,lane=tid%Size;
    float level[8];
    #pragma unroll
    for(int j=0;j<8;++j)level[j]=terms[r*256+(lane&31)+32*j];
    #pragma unroll
    for(int j=0;j<4;++j)level[j]=__fadd_rn(level[j],level[j+4]);
    float ss=__fadd_rn(__fadd_rn(level[0],level[2]),__fadd_rn(level[1],level[3]));
    normalize_reader(a,r*D,lane,Size,inverse_rms(warp_sum(ss)));
}
template<int Rows,bool Half,int Strategy>
__global__ void __launch_bounds__((Half?192:128)*3,1)
gdp_wo_wide_write_triplets_d4(Output a,int align) {
    static_assert(Half && Strategy==1);
    constexpr bool Fused=true;
    constexpr int Warps=Half?6:4;
    const int lane=threadIdx.x&31,warp=(threadIdx.x/32)%Warps,part=threadIdx.x/(32*Warps);
    int t=blockIdx.x/Triplets*Rows,cluster=blockIdx.x%Triplets,c=(cluster+Triplets*part)*16;
    __shared__ WideFactors f;
    __shared__ float4 partial[3][Warps][Rows][32];
    writers::load_factors(a,f);
    {
        Operands p{q4::setup(a.wo.fp8,a.x,D*O,align),nullptr,nullptr};
        float4 sum[Rows]={};
        const int first=Half?(warp/2)*16:0,last=first+(Half?16:O/32),start=(c/16)*(O/32);
        auto value=fields(p.l4,start+first);
        #pragma unroll 1
        for(int k=first;k<last;++k) {
            auto encoded=value;
            if(k+1<last)value=fields(p.l4,start+k+1);
            const uint8_t* tail=p.l4.meta+(start+k)*16;
            if constexpr(Half) {
                int u=warp&1;
                auto w=unpack(encoded,u);
                ScalePair s{};
                if constexpr(Fused)s=scales(w,tail,u);
                #pragma unroll
                for(int row=0;row<Rows;++row) {
                    float4 x{},y{};
                    contract<O,ActivationLayout::Ordinary,Fused>(p,w,tail,t+row,k,u,x,y);
                    append<Fused>(sum[row],x,s.a);
                    append<Fused>(sum[row],y,s.b);
                }
            }
        }
        #pragma unroll
        for(int row=0;row<Rows;++row)partial[part][warp][row][lane]=sum[row];
    }
    __syncthreads();
    if(warp<Rows) {
        float4 lo=partial[part][0][warp][lane],hi=partial[part][1][warp][lane];
        mx_append(lo,partial[part][2][warp][lane]);mx_append(hi,partial[part][3][warp][lane]);
        if constexpr(Half) {
            mx_append(lo,partial[part][4][warp][lane]);mx_append(hi,partial[part][5][warp][lane]);
        }
        float2 v=q4::two_finish(lo,hi,Half);
        float low=__shfl_sync(full,v.x,(lane&7)*4),high=__shfl_sync(full,v.y,(lane&7)*4);
        if(lane<16)write_streams(a,f,t+warp,c+lane,(lane&8)?high:low);
    }
    release<Rows,Strategy>(a,t,cluster);
}
template<int Rows>
inline cudaError_t run_a2(Output x,cudaStream_t s) {
    gdp_wo_wide_write_triplets_d4<Rows,true,1><<<x.n/Rows*Triplets,576,0,s>>>(x,2);
    return cudaGetLastError();
}
} // namespace publish
