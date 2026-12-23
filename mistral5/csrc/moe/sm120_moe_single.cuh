#pragma once

// Single-plane turbo projections. No secondary payload is used. One block
// spans eight source tokens and eight disjoint K ranges. Every weight tile
// participates in exactly one m16n8k32 operation for those eight rows.
namespace single16 {
struct Front {
    const bf* x;
    const float* gate;
    Hbm5Fp8W down;
    Hbm5Mx8 sx,sw;
    uint8_t *q,*sq,*sh,*ssh;
    float* logits;
    int rows,plan;
};

__device__ __forceinline__ unsigned code4(RmsVec4 x,float inv) {
    return unsigned(e4m3x2(f32(x.x[0])*inv,f32(x.x[1])*inv)) |
           (unsigned(e4m3x2(f32(x.x[2])*inv,f32(x.x[3])*inv))<<16);
}
template<int K,int N>
__device__ __forceinline__ void projection(float4 (&acc)[N],const bf* x,Hbm5Fp8W w,
                                           int base,int rows,int tile) {
    static_assert(K%256==0);
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int r=min(base+g,rows-1);
    const auto* src=reinterpret_cast<const RmsVec4*>(x+size_t(r)*K)+p;
    const auto* data=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* scales=reinterpret_cast<const __half2*>(w.scale)+tile*(K/4)+g;
    #pragma unroll 2
    for(int j=threadIdx.x/32;j<K/32;j+=8) {
        const RmsVec4 a=src[j*8],b=src[j*8+4];
        float peak=fmaxf(peak4_fp8(a),peak4_fp8(b));
        peak=fmaxf(peak,__shfl_xor_sync(full,peak,2,4));
        peak=fmaxf(peak,__shfl_xor_sync(full,peak,1,4));
        const unsigned e=ue8m0(peak);
        const float inv=inv_ue8m0(e);
        const BFrag input{code4(a,inv),code4(b,inv),e};
        #pragma unroll
        for(int h=0;h<N;++h) {
            const auto v=data[h*K+j*32];
            const auto s=__half22float2(scales[h*(K/4)+j*8]);
            float4 q{};
            mx_mma<false>(q,{v.x,v.y,v.z,v.w,127},input);
            acc[h].x=fmaf(q.x,s.x,acc[h].x);
            acc[h].y=fmaf(q.y,s.x,acc[h].y);
            acc[h].z=fmaf(q.z,s.y,acc[h].z);
            acc[h].w=fmaf(q.w,s.y,acc[h].w);
        }
    }
}

// The gate is an FP32 projection of the pre-attention shortcut. It is
// independent of the MXFP8 shared input from the post-attention streams.
__device__ __forceinline__ void gate(Front a,int t,int col) {
    const int lane=threadIdx.x&31;
    float v[8]={};
    #pragma unroll 4
    for(int j=lane;j<width;j+=32) {
        const float w=a.gate[col*width+j];
        #pragma unroll
        for(int r=0;r<8;++r)
            v[r]=fmaf(w,f32(a.x[size_t(min(t+r,a.rows-1))*width+j]),v[r]);
    }
    #pragma unroll
    for(int r=0;r<8;++r) {
        const float x=warp_sum(v[r]);
        if(!lane && t+r<a.rows)a.logits[size_t(t+r)*experts+col]=x;
    }
}

constexpr int in_stride=latent_dim/32+hidden_dim/32+experts/8;
__global__ void front(Front a) {
    const int t=blockIdx.x/in_stride*8,i=blockIdx.x%in_stride;
    if(i>=latent_dim/32+hidden_dim/32) {
        gate(a,t,(i-latent_dim/32-hidden_dim/32)*8+threadIdx.x/32);
    } else if(i>=latent_dim/32) {
        shared_first<8>(a.sx,a.sw,(i-latent_dim/32)*32,t,a.rows,a.sh,a.ssh,a.plan);
    } else {
        float4 v[2]={};
        projection<width>(v,a.x,a.down,t,a.rows,2*i);
        if(!finish_k<8>(v))return;
        const int row=t+2*(threadIdx.x&3);
        store_latent(v[0].x,v[0].z,v[1].x,v[1].z,row,a.rows,i*32,nullptr,a.q,a.sq);
        store_latent(v[0].y,v[0].w,v[1].y,v[1].w,row+1,a.rows,i*32,nullptr,a.q,a.sq);
    }
}
__global__ void back(const bf* x,Hbm5Fp8W up,Hbm5Mx8 sh,Hbm5Mx8 sw,
                      bf* dst,bf* extra,Hbm5WideWrite write,int rows,int plan) {
    const int tile=blockIdx.x%(width/16),t=blockIdx.x/(width/16)*8;
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3,a=tile*16+g;
    float4 v[2]={};
    float4 routed[1]={};
    projection<latent_dim>(routed,x,up,t,rows,tile);
    v[0]=routed[0];
    if(plan==shared_tiles) {
        float4 h[1][1]={};
        tiles::wide<hidden_dim>(h,sh,sw,t,rows,tile);
        v[1]=h[0][0];
    } else {
        float4 h[1]={};
        mx_chunked<8>(h,sh,sw,hidden_dim,min(t+g,rows-1),a,a+8,0);
        v[1]=h[0];
    }
    if(!finish_k<8>(v))return;
    const int row=t+2*p;
    if(row<rows) {
        moe_out_pair(row,a,v[0].x,v[1].x,dst,extra,write);
        moe_out_pair(row,a+8,v[0].z,v[1].z,dst,extra,write);
    }
    if(row+1<rows) {
        moe_out_pair(row+1,a,v[0].y,v[1].y,dst,extra,write);
        moe_out_pair(row+1,a+8,v[0].w,v[1].w,dst,extra,write);
    }
}

#include "sm120_moe_packets.cuh"
cudaError_t incoming(const void* x,const Hbm5MoeWeights& w,Hbm5MoeTurbo fp8,Hbm5Mx8 input,
                     const Layout& a,int rows,cudaStream_t s,bool tiled,bool decode) {
    if(tiled && decode && rows>=17 && rows<=256) {
        const Front op{static_cast<const bf*>(x),w.gate,fp8.down,input,w.shared.w1,
            a.x,a.sx,a.shared_hidden,a.shared_scales,a.logits,rows,shared_tiles};
        const int n=rows<=32?16:32,groups=(rows+n-1)/n;
        if(n==16)packets::incoming_panel<2><<<groups*in_stride,256,0,s>>>(op,groups);
        else packets::incoming_panel<4><<<groups*in_stride,256,0,s>>>(op,groups);
        return cudaGetLastError();
    }
    front<<<((rows+7)/8)*in_stride,256,0,s>>>({static_cast<const bf*>(x),w.gate,fp8.down,
        input,w.shared.w1,a.x,a.sx,a.shared_hidden,a.shared_scales,a.logits,rows,tiled?shared_tiles:0});
    return cudaGetLastError();
}
cudaError_t outgoing(const Hbm5MoeWeights& w,Hbm5MoeTurbo fp8,const Layout& a,void* routed,
                      void* shared,Hbm5WideWrite wr,int rows,cudaStream_t s,bool tiled,bool decode) {
    if(tiled && decode && rows>=17 && rows<=256) {
        const int n=rows<=32?16:32,groups=(rows+n-1)/n;
        auto go=[&]<int Pack>() {
            packets::outgoing_panel<Pack><<<groups*(width/16),256,0,s>>>(
                a.normalized,fp8.up,{a.shared_hidden,a.shared_scales},w.shared.w2,
                static_cast<bf*>(routed),static_cast<bf*>(shared),wr,rows,groups);
        };
        if(n==16)go.template operator()<2>();else go.template operator()<4>();
        return cudaGetLastError();
    }
    back<<<((rows+7)/8)*(width/16),256,0,s>>>(a.normalized,fp8.up,{a.shared_hidden,a.shared_scales},
        w.shared.w2,static_cast<bf*>(routed),static_cast<bf*>(shared),wr,rows,tiled?shared_tiles:0);
    return cudaGetLastError();
}
} // namespace single16
