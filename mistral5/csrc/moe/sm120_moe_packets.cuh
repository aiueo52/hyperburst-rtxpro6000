#pragma once
// Included in single16. Keep the narrow path's eight K chains and
// arithmetic, reusing each pair of weight fragments across live n8 tiles.
namespace packets {
template<int Pack,int K,int Count,int Slot>
__device__ __forceinline__ void shared_dot(float4 (&acc)[Pack][2],Hbm5Mx8 x,Hbm5Mx8 w,
                                           int first,int rows,int tile,int valid) {
    static_assert(Slot+Count<=2);
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane/4,p=lane&3;
    const auto* data=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* sf=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    #pragma unroll 1
    for(int j=warp;j<K/32;j+=8) {
        BFrag b[Pack];
        #pragma unroll
        for(int q=0;q<Pack;++q)
            if(q<valid)b[q]=load_mx_b(x,K,min(first+8*q+g,rows-1),j);
        #pragma unroll
        for(int f=0;f<Count;++f) {
            const auto a=data[f*K+j*32];
            const unsigned s=sf[f*(K/8)+(j/4)*16]>>(8*(warp&3));
            const AFrag w0{a.x,a.y,a.z,a.w,s};
            #pragma unroll
            for(int q=0;q<Pack;++q)
                if(q<valid)mx_product<false>(acc[q][Slot+f],w0,b[q]);
        }
    }
}

template<int Pack,int K,int Count>
__device__ __forceinline__ void latent_dot(float4 (&acc)[Pack][2],const bf* x,Hbm5Fp8W w,
                                           int first,int rows,int tile,int valid) {
    static_assert(Count<=2 && K%256==0);
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane/4,p=lane&3;
    const auto* data=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* sf=reinterpret_cast<const __half2*>(w.scale)+tile*(K/4)+g;
    #pragma unroll 1
    for(int j=warp;j<K/32;j+=8) {
        uint4 a[Count];
        float2 s[Count];
        #pragma unroll
        for(int f=0;f<Count;++f) {
            a[f]=data[f*K+j*32];
            s[f]=__half22float2(sf[f*(K/4)+j*8]);
        }
        #pragma unroll
        for(int q=0;q<Pack;++q)if(q<valid) {
            const int r=min(first+8*q+g,rows-1);
            const auto* src=reinterpret_cast<const RmsVec4*>(x+size_t(r)*K)+p+8*j;
            const RmsVec4 lo=src[0],hi=src[4];
            float peak=fmaxf(peak4_fp8(lo),peak4_fp8(hi));
            peak=fmaxf(peak,__shfl_xor_sync(full,peak,2,4));
            peak=fmaxf(peak,__shfl_xor_sync(full,peak,1,4));
            const unsigned e=ue8m0(peak);
            const float inv=inv_ue8m0(e);
            const BFrag input{code4(lo,inv),code4(hi,inv),e};
            #pragma unroll
            for(int f=0;f<Count;++f) {
                const auto w0=a[f];
                float4 y{};
                mx_mma<false>(y,{w0.x,w0.y,w0.z,w0.w,127},input);
                auto& z=acc[q][f];
                z.x=fmaf(y.x,s[f].x,z.x);
                z.y=fmaf(y.y,s[f].x,z.y);
                z.z=fmaf(y.z,s[f].y,z.z);
                z.w=fmaf(y.w,s[f].y,z.w);
            }
        }
    }
}

// One warp covers Pack adjacent gate channels and one n8 group. Each
// shortcut value feeds 2 or 4 FP32 FMAs in exactly the original K order.
template<int Pack>
__device__ __forceinline__ void route(Front a,int first,int group) {
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int t=first+8*(warp%Pack),col=group*8+(warp/Pack)*Pack;
    if(t>=a.rows)return;
    float v[Pack][8]={};
    #pragma unroll 1
    for(int j=lane;j<width;j+=32) {
        float w[Pack];
        #pragma unroll
        for(int f=0;f<Pack;++f)w[f]=a.gate[(col+f)*width+j];
        #pragma unroll
        for(int r=0;r<8;++r) {
            const float y=f32(a.x[min(t+r,a.rows-1)*width+j]);
            #pragma unroll
            for(int f=0;f<Pack;++f)v[f][r]=fmaf(w[f],y,v[f][r]);
        }
    }
    #pragma unroll
    for(int f=0;f<Pack;++f) {
        #pragma unroll
        for(int r=0;r<8;++r) {
            const float z=warp_sum(v[f][r]);
            if(!lane && t+r<a.rows)a.logits[(t+r)*experts+col+f]=z;
        }
    }
}

template<int Pack>
__device__ __forceinline__ bool finish(float4 (&out)[2],float4 (&acc)[Pack][2],int valid) {
    __shared__ float4 partial[8][Pack][2][32];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    #pragma unroll
    for(int q=0;q<Pack;++q) {
        partial[warp][q][0][lane]=acc[q][0];
        partial[warp][q][1][lane]=acc[q][1];
    }
    __syncthreads();
    if(warp>=Pack || warp>=valid)return false;
    #pragma unroll
    for(int f=0;f<2;++f) {
        out[f]=partial[0][warp][f][lane];
        #pragma unroll
        for(int i=1;i<8;++i)mx_append(out[f],partial[i][warp][f][lane]);
    }
    return true;
}

template<int Pack>
__global__ void __launch_bounds__(256,3) incoming_panel(Front a,int groups) {
    static_assert(Pack==2 || Pack==4);
    const int i=blockIdx.x/groups,first=(blockIdx.x%groups)*(Pack*8);
    if(i>=latent_dim/32+hidden_dim/32) {
        route<Pack>(a,first,i-latent_dim/32-hidden_dim/32);
        return;
    }
    const int valid=(a.rows-first+7)/8;
    const bool side=i>=latent_dim/32;
    const int col=(side?i-latent_dim/32:i)*32;
    float4 acc[Pack][2]={},y[2];
    if(side)shared_dot<Pack,width,2,0>(acc,a.sx,a.sw,first,a.rows,col/16,valid);
    else latent_dot<Pack,width,2>(acc,a.x,a.down,first,a.rows,col/16,valid);
    if(!finish(y,acc,valid))return;
    const int row=first+8*(threadIdx.x/32)+2*(threadIdx.x&3);
    if(side) {
        emit_activation<false>(y[0].x,y[0].z,y[1].x,y[1].z,row<a.rows?row:-1,hidden_dim,col,a.sh,a.ssh);
        emit_activation<false>(y[0].y,y[0].w,y[1].y,y[1].w,row+1<a.rows?row+1:-1,hidden_dim,col,a.sh,a.ssh);
    } else {
        store_latent(y[0].x,y[0].z,y[1].x,y[1].z,row,a.rows,col,nullptr,a.q,a.sq);
        store_latent(y[0].y,y[0].w,y[1].y,y[1].w,row+1,a.rows,col,nullptr,a.q,a.sq);
    }
}

template<int Pack>
__global__ void __launch_bounds__(256,3) outgoing_panel(const bf* x,Hbm5Fp8W up,Hbm5Mx8 sh,Hbm5Mx8 sw,
                    bf* dst,bf* extra,Hbm5WideWrite write,int rows,int groups) {
    const int tile=blockIdx.x/groups,first=(blockIdx.x%groups)*(Pack*8);
    const int valid=(rows-first+7)/8;
    float4 acc[Pack][2]={},y[2];
    latent_dot<Pack,latent_dim,1>(acc,x,up,first,rows,tile,valid);
    shared_dot<Pack,hidden_dim,1,1>(acc,sh,sw,first,rows,tile,valid);
    if(!finish(y,acc,valid))return;
    const int r=first+8*(threadIdx.x/32)+2*(threadIdx.x&3),a=tile*16+((threadIdx.x&31)/4);
    if(r<rows) {
        moe_out_pair(r,a,y[0].x,y[1].x,dst,extra,write);
        moe_out_pair(r,a+8,y[0].z,y[1].z,dst,extra,write);
    }
    if(r+1<rows) {
        moe_out_pair(r+1,a,y[0].y,y[1].y,dst,extra,write);
        moe_out_pair(r+1,a+8,y[0].w,y[1].w,dst,extra,write);
    }
}
} // namespace packets
