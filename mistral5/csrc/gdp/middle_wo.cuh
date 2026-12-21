#pragma once
namespace middle_wo {
struct Job {Output a;int align;};
inline cudaError_t normal_fallback(Job j,cudaStream_t stream) {
    if (j.a.n==124) return hwo::output(j.a,j.align,stream);
    return ordered_output<4>(j.a,j.align,stream);
}
template<int Team>
__global__ void __launch_bounds__(Team,1) gdp_wo_wide_write_tail(Job item) {
    constexpr int Channels=Team/4,Blocks=D/Channels;
    const auto& a=item.a;
    const int tid=threadIdx.x,lane=tid&31;
    __shared__ WideFactors f;
    writers::load_factors(a,f);
    // Keep the mixed stream and update outputs live. Only the last
    // activation may be repeated, and no padded row is ever published.
    const int panels=(a.n+7)/8;
    BF* x=a.update+size_t(a.n)*D*2;
    for(int row=blockIdx.x;row<panels*8;row+=gridDim.x) {
        auto* dst=reinterpret_cast<unsigned*>(x)+(row&~7)*(O/2)+(row&7);
        const auto* src=a.x+min(row,a.n-1)*O;
        #pragma unroll 4
        for(int j=tid;j<O/2;j+=Team)dst[j*8]=pair_bf(src+2*j);
    }
    cooperative_groups::this_grid().sync();
    __shared__ float tmp[8][Channels+1];
    for(int task=blockIdx.x;task<panels*Blocks;task+=gridDim.x) {
        int t=(task%panels)*8,base=task/panels*Channels;
        const int col=(tid/64)*16+((tid/32)&1)*4+lane/8;
        auto v=decode_eight<O,true>(a.wo.w,x,t,base+col,item.align);
        tmp[lane&7][col]=v.x;tmp[lane&7][col+8]=v.y;
        __syncthreads();
        #pragma unroll
        for(int p=0;p<2;++p) {
            const int i=(p*Team+tid)/Channels,c=tid%Channels;
            if(t+i<a.n)write_streams(a,f,t+i,base+c,tmp[i][c]);
        }
        writers::finish<Team,8,Blocks>(a,t);
        __syncthreads();
    }
}
template<int Team>
inline cudaError_t tail(Output a,int align,cudaStream_t stream) {
    int jobs=(a.n+7)/8*(D/(Team/4));
    return batch_launch<gdp_wo_wide_write_tail<Team>,Team,normal_fallback>(Job{a,align},jobs,stream);
}
} // namespace middle_wo
