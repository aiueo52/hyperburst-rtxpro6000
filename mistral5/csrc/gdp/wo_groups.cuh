#pragma once
namespace wo17 {
using live_wo::finish;
// One contiguous pair of K columns and a companion output row.
// One warp reads every packed K16 coefficient once for two token rows.
__device__ __forceinline__ void product(float4& v,uint2 pair,float2 x) {
    float2 a=bf_pair(pair.x),b=bf_pair(pair.y);
    v.x=__fmaf_rn(x.x,a.x,v.x);v.y=__fmaf_rn(x.y,a.y,v.y);
    v.z=__fmaf_rn(x.x,b.x,v.z);v.w=__fmaf_rn(x.y,b.y,v.w);
}
__device__ __forceinline__ void join(float4& a,float4 x) {
    a.x=__fadd_rn(a.x,x.x);a.y=__fadd_rn(a.y,x.y);
    a.z=__fadd_rn(a.z,x.z);a.w=__fadd_rn(a.w,x.w);
}
__device__ __forceinline__ void serial(float2& s,float4 v) {
    s.x=__fadd_rn(__fadd_rn(s.x,v.x),v.y);
    s.y=__fadd_rn(__fadd_rn(s.y,v.z),v.w);
}
// Three independent K512 subtotals per residue, then serial K16 fold.
// The two output tiles share one publication counter per row pair.
template<int Rows,int Columns,int Frags,bool Segmented,bool Direct>
__global__ void __launch_bounds__(384,1) gdp_wo_wide_write_groups(Output a) {
    static_assert((Rows==2 || Rows==4) && Columns==2 && Frags==1 && Segmented && Direct);
    constexpr int Team=384, Blocks=OutTiles/Columns, Group=8, Tile=192;
    const int tid=threadIdx.x,t=blockIdx.x/Blocks*Rows,start=(blockIdx.x%Blocks)*Columns;
    __shared__ WideFactors f;
    __shared__ float result[Columns][Rows][16];
    __shared__ float4 shared[Columns][3][Rows][64];
    writers::load_factors(a,f);
    {
        int col=tid/Tile,lane=tid%Group,g=(tid/Group)&7;
        int unit=(tid/Group/8)%3;
        int begin=unit*512;
        const auto* base=reinterpret_cast<const uint4*>(a.wo.w)+(start+col)*(O/16)*32+begin*2+g*4+(lane&3);
        float4 accum[Rows]{};
        #pragma unroll 2
        for(int j=0;j<32;++j) {
            uint2 values=reinterpret_cast<const uint2*>(base+j*32)[(lane>>2)&1];
            #pragma unroll
            for(int row=0;row<Rows;++row) {
                int k=begin+j*16+2*lane;
                auto u=bf_pair(*reinterpret_cast<const unsigned*>(a.x+(t+row)*O+k));
                product(accum[row],values,u);
            }
        }
        #pragma unroll
        for(int row=0;row<Rows;++row)
            shared[col][unit][row][lane*8+g]=accum[row];
    }
    __syncthreads();
    if(tid<Columns*Rows*8) {
        const int col=tid/(Rows*8),row=tid/8%Rows,g=tid&7;
        float2 s{};
        #pragma unroll 2
        for(int i=0;i<8;++i) {
            float4 v{};
            #pragma unroll
            for(int z=0;z<3;++z)join(v,shared[col][z][row][i*8+g]);
            serial(s,v);
        }
        result[col][row][g]=s.x;
        result[col][row][g+8]=s.y;
    }
    __syncthreads();
    if(tid<Columns*Rows*16) {
        int col=tid/(Rows*16),row=tid/16%Rows,i=tid&15;
        write_streams(a,f,t+row,(start+col)*16+i,result[col][row][i]);
    }
    finish<Team,Rows,Blocks>(a,t);
}
inline cudaError_t segments(Output a,cudaStream_t s) {
    gdp_wo_wide_write_groups<2,2,1,true,true><<<a.n/2*(OutTiles/2),384,0,s>>>(a);
    return cudaGetLastError();
}
} // namespace wo17
