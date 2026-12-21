#pragma once
// The tiled presentation changes only the order of independent outputs.
// Each warp retains the per-shape ordered groups from mx_chunk_blocks,
// including the last partial group. Joined spans use their own logical K plan.
namespace hbm5::mxfill {
using mxwide::Call;
template<int K,bool Act,int Segment,int Pack,int Unroll,bool Stripe>
__global__ void __launch_bounds__(128,1) batched(Call a) {
    constexpr int F=Act?2:1;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int id=blockIdx.x*4+threadIdx.x/32;
    const int groups=(a.rows+Pack*8-1)/(8*Pack);
    const int cols=a.cols/(F*16);
    const int unit=Stripe?id/groups:id%cols;
    const int r=8*Pack*(Stripe?id%groups:id/cols);
    const auto* data=reinterpret_cast<const uint4*>(a.w.data)+unit*F*K+lane;
    const auto* expo=reinterpret_cast<const unsigned*>(a.w.scale)+unit*F*(K/8)+2*g+(p&1);
    float4 all[Pack][F]={};
    #pragma unroll 1
    for(int base=0;base<K/32;base+=Segment) {
        float4 slice[Pack][F]={};
        #pragma unroll Unroll
        for(int j=base;j<min(base+Segment,K/32);++j){
            BFrag b[Pack];
            #pragma unroll
            for(int m=0;m<Pack;++m)b[m]=load_mx_b(a.x,K,min(r+8*m+g,a.rows-1),j);
            #pragma unroll
            for(int i=0;i<F;++i){
                const auto w=data[i*K+j*32];
                const unsigned e=expo[i*(K/8)+(j/4)*16]>>(8*(j&3));
                const AFrag q{w.x,w.y,w.z,w.w,e};
                #pragma unroll
                for(int m=0;m<Pack;++m)mx_product<false>(slice[m][i],q,b[m]);
            }
        }
        #pragma unroll
        for(int m=0;m<Pack;++m){
            #pragma unroll
            for(int i=0;i<F;++i)mx_append(all[m][i],slice[m][i]);
        }
    }
    const int col=unit*F*16;
    #pragma unroll
    for(int m=0;m<Pack;++m){
        auto lo=all[m][0],hi=all[m][F-1];
        int t=r+8*m+2*p;
        if constexpr(Act){
            emit_activation<false>(lo.x,lo.z,hi.x,hi.z,t<a.rows?t:-1,a.cols,col,
                                    static_cast<uint8_t*>(a.y),a.sy);
            emit_activation<false>(lo.y,lo.w,hi.y,hi.w,t+1<a.rows?t+1:-1,a.cols,col,
                                    static_cast<uint8_t*>(a.y),a.sy);
        }else {
            if(t<a.rows){auto* y=static_cast<bf*>(a.y)+t*a.cols+col;
                y[g]=bf16(lo.x);y[g+8]=bf16(lo.z);}
            if(t+1<a.rows){auto* y=static_cast<bf*>(a.y)+(t+1)*a.cols+col;
                y[g]=bf16(lo.y);y[g+8]=bf16(lo.w);}
        }
    }
}
template<int K,bool Act,int Segment,int Pack,int Unroll,bool Stripe>
cudaError_t large(Call a,cudaStream_t s) {
    int groups=(a.rows+8*Pack-1)/(8*Pack);
    int units=a.cols/(Act?32:16);
    batched<K,Act,Segment,Pack,Unroll,Stripe><<<groups*units/4,128,0,s>>>(a);
    return cudaGetLastError();
}
} // namespace hbm5::mxfill
