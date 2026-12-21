#pragma once
// A narrow graph has at most four rows. Down and router work have
// different row reuse and TLP requirements. Schedule all three jobs
// in the same grid, preserving each projection's arithmetic order.
namespace tiny {
using highdown::Launch;
constexpr int C=width/32;
template<int U,int R>
__device__ __forceinline__ void gate(Launch a,int index){
    const int lane=threadIdx.x&31;
    const int col=index%experts,t=index/experts*R;
    float v[R]={};
    #pragma unroll U
    for(int k=lane;k<width;k+=32){
        float w=a.gate[col*width+k];
        #pragma unroll
        for(int r=0;r<R;++r){
            float x=f32(a.shortcut[min(t+r,a.rows-1)*width+k]);
            v[r]=fmaf(w,x,v[r]);
        }
    }
    #pragma unroll
    for(int r=0;r<R;++r){
        auto q=warp_sum(v[r]);
        if(!lane&&t+r<a.rows)a.logits[(t+r)*experts+col]=q;
    }
}
template<int Unroll,int Rows,bool Pair>
__device__ __forceinline__ void down(Launch a,int job){
    const int warp=threadIdx.x/32,lane=threadIdx.x&31,u=warp%4;
    const int base=job/(latent_dim/32)*Rows;
    const int col=job%(latent_dim/32);
    const int panel=2*col+warp/4;
    auto w=moe4::weights(a.down);
    __shared__ unsigned table[256];
    __shared__ float4 stage[Rows][8][32];
    if constexpr(!Pair) {
        unsigned i=threadIdx.x;
        table[i]=moe4::activation_quartet(((i&128)<<8)|(i&127));
        __syncthreads();
    }
    float4 part[Rows]={};
    #pragma unroll Unroll
    for(int j=0;j<C;++j){
        int tile=panel*C+j;
        auto v=moe4::fetch_stripe(w,tile,u);
        #pragma unroll
        for(int r=0;r<Rows;++r){
            const auto* x=a.shortcut+min(base+r,a.rows-1)*width+j*32;
            const auto* tags=w.meta+tile*16;
            if constexpr(Pair) {
                unsigned value=reinterpret_cast<const unsigned*>(x)[4*u+(lane&3)];
                mx_append(part[r],moe4::contract_pair(v,tags,value));
            } else {
                unsigned value=__bfloat16_as_ushort(x[lane]);
                mx_append(part[r],moe4::contract_indexed(v,tags,value,u,table));
            }
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;++r)stage[r][warp][lane]=part[r];
    __syncthreads();
    if(warp<Rows) {
        float4 (*b)[32]=stage[warp];
        float2 x=moe4::stripes_sum({b[0][lane],b[1][lane],b[2][lane],b[3][lane]},false);
        float2 y=moe4::stripes_sum({b[4][lane],b[5][lane],b[6][lane],b[7][lane]},false);
        store_latent(x.x,x.y,y.x,y.y,(lane&3)?a.rows:base+warp,a.rows,col*32,a.latent,a.q,a.sq);
    }
}
template<int U,int Rows,int R,int W,int Swizzle,bool Pair=false>
__global__ void __launch_bounds__(256,1) narrow_input(Launch a) {
    int ng=(a.rows+R-1)/R*(experts/8);
    int nd=(a.rows+Rows-1)/Rows*(latent_dim/32);
    int ns=hidden_dim/32;
    int idx=blockIdx.x;
    if constexpr(Swizzle==1)idx=(idx+nd)%int(gridDim.x);
    if constexpr(Swizzle==2)idx=int(gridDim.x)-1-idx;
    if constexpr(Swizzle==3)idx=(idx%(gridDim.x/8))*8+idx/(gridDim.x/8);
    if(idx<nd){
        down<U,Rows,Pair>(a,idx);
    }else if(idx<nd+ns){
        if constexpr(W==1)shared_input_half(a.sx,a.sw,idx-nd,a.rows,a.sh,a.ssh);
        if constexpr(W==2)shared_first_two(a.sx,a.sw,idx-nd,a.rows,a.sh,a.ssh);
    }else if(idx<nd+ns+ng){
        gate<8,R>(a,(idx-nd-ns)*8+threadIdx.x/32);
    }
}
template<int Unroll,int Rows,int R,int W=1,int Swizzle=0,bool Pair=false>
inline cudaError_t run(Launch a,cudaStream_t s){
    int blocks=(a.rows+R-1)/R*(experts/8)+(a.rows+Rows-1)/Rows*(latent_dim/32)+hidden_dim/32;
    if(a.rows<1||a.rows>4)return cudaErrorInvalidValue;
    narrow_input<Unroll,Rows,R,W,Swizzle,Pair><<<blocks,256,0,s>>>(a);
    return cudaGetLastError();
}
} // namespace tiny
