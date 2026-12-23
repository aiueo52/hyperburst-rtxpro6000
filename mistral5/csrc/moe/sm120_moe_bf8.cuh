#pragma once
// BF16 latent projections for the G4 model. The gate, shared MXFP8
// experts, packed MXFP4 expert tables and routed n8 schedules are common
// with single16. The BF16 matrices are the original row-major weights.
namespace native8 {
using single16::Front;
using single16::in_stride;
namespace panel=single16::packets;

// Partition K16 tiles over eight warps, always using the same association.
// The weight fragment is shared by all the live octets in this CTA.
template<int Pack,int K,int Count>
__device__ __forceinline__ void project(float4 (&acc)[Pack][2],const bf* x,const bf* w,
                                         int first,int rows,int tile,int valid) {
    static_assert(K%128==0 && (Count==1 || Count==2));
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int col=tile*16+g;
    #pragma unroll 1
    for(int j=(threadIdx.x/32)*16;j<K;j+=128) {
        uint4 a[Count];
        #pragma unroll
        for(int f=0;f<Count;++f) {
            const auto* r=reinterpret_cast<const unsigned*>(w+(col+16*f)*K+j+2*p);
            const auto* t=r+4*K;
            a[f]=make_uint4(r[0],t[0],r[4],t[4]);
        }
        #pragma unroll
        for(int q=0;q<Pack;++q)if(Pack==1 || q<valid) {
            const int row=min(first+8*q+g,rows-1);
            const auto* b=reinterpret_cast<const unsigned*>(x+size_t(row)*K+j+2*p);
            #pragma unroll
            for(int f=0;f<Count;++f) {
                auto& v=acc[q][f];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
                    : "r"(a[f].x), "r"(a[f].y), "r"(a[f].z), "r"(a[f].w), "r"(b[0]), "r"(b[4]));
            }
        }
    }
}

template<int Pack>
__device__ __forceinline__ bool finish(float4 (&y)[2],float4 (&v)[Pack][2],int valid) {
    if constexpr (Pack==1) {
        if (!finish_k<8>(v[0]))return false;
        y[0]=v[0][0];
        y[1]=v[0][1];
        return true;
    } else return panel::finish(y,v,valid);
}

template<int Pack>
__global__ void __launch_bounds__(256,3) front(Front a,const bf* down,int groups) {
    const int i=blockIdx.x/groups,first=(blockIdx.x%groups)*(Pack*8);
    if(i>=latent_dim/32+hidden_dim/32) {
        const int group=i-latent_dim/32-hidden_dim/32;
        if constexpr(Pack==1)single16::gate(a,first,group*8+threadIdx.x/32);
        else panel::route<Pack>(a,first,group);
        return;
    }
    const bool side=i>=latent_dim/32;
    const int col=(side?i-latent_dim/32:i)*32;
    const int valid=(a.rows-first+7)/8;
    float4 acc[Pack][2]={},v[2];
    if(side) {
        if constexpr(Pack==1) {
            shared_first<8>(a.sx,a.sw,col,first,a.rows,a.sh,a.ssh,a.plan);
            return;
        } else panel::shared_dot<Pack,width,2,0>(acc,a.sx,a.sw,first,a.rows,col/16,valid);
    } else project<Pack,width,2>(acc,a.x,down,first,a.rows,col/16,valid);
    if(!finish(v,acc,valid))return;
    const int row=first+8*(threadIdx.x/32)+2*(threadIdx.x&3);
    if(side) {
        emit_activation<false>(v[0].x,v[0].z,v[1].x,v[1].z,row<a.rows?row:-1,hidden_dim,col,a.sh,a.ssh);
        emit_activation<false>(v[0].y,v[0].w,v[1].y,v[1].w,row+1<a.rows?row+1:-1,hidden_dim,col,a.sh,a.ssh);
    } else {
        store_latent(v[0].x,v[0].z,v[1].x,v[1].z,row,a.rows,col,nullptr,a.q,a.sq);
        store_latent(v[0].y,v[0].w,v[1].y,v[1].w,row+1,a.rows,col,nullptr,a.q,a.sq);
    }
}

template<int Pack>
__global__ void __launch_bounds__(256,3) back(const bf* x,const bf* up,Hbm5Mx8 sh,Hbm5Mx8 sw,
                    bf* dst,bf* extra,Hbm5WideWrite write,int rows,int groups,int plan) {
    const int tile=blockIdx.x/groups,first=(blockIdx.x%groups)*(Pack*8);
    const int valid=(rows-first+7)/8;
    const int a=tile*16+((threadIdx.x&31)/4);
    float4 acc[Pack][2]={},v[2];
    project<Pack,latent_dim,1>(acc,x,up,first,rows,tile,valid);
    if constexpr(Pack!=1)panel::shared_dot<Pack,hidden_dim,1,1>(acc,sh,sw,first,rows,tile,valid);
    else if(plan==shared_tiles) {
        float4 h[1][1]={};
        tiles::wide<hidden_dim>(h,sh,sw,first,rows,tile);
        acc[0][1]=h[0][0];
    } else {
        float4 h[1]={};
        mx_chunked<8>(h,sh,sw,hidden_dim,min(first+int((threadIdx.x&31)/4),rows-1),a,a+8,0);
        acc[0][1]=h[0];
    }
    if(!finish(v,acc,valid))return;
    const int r=first+8*(threadIdx.x/32)+2*(threadIdx.x&3);
    if(r<rows) {
        moe_out_pair(r,a,v[0].x,v[1].x,dst,extra,write);
        moe_out_pair(r,a+8,v[0].z,v[1].z,dst,extra,write);
    }
    if(r+1<rows) {
        moe_out_pair(r+1,a,v[0].y,v[1].y,dst,extra,write);
        moe_out_pair(r+1,a+8,v[0].w,v[1].w,dst,extra,write);
    }
}

template<class Launch>
cudaError_t dispatch(int rows,bool tiled,Launch launch) {
    if(tiled && rows>=17 && rows<=256) {
        if(rows<=32)launch.template operator()<2>((rows+15)/16);
        else launch.template operator()<4>((rows+31)/32);
    } else launch.template operator()<1>((rows+7)/8);
    return cudaGetLastError();
}

cudaError_t incoming(const void* x,const Hbm5MoeWeights& w,Hbm5Mx8 input,const Layout& a,
                     int rows,cudaStream_t s,bool tiled) {
    const Front op{static_cast<const bf*>(x),w.gate,{},input,w.shared.w1,a.x,a.sx,
                   a.shared_hidden,a.shared_scales,a.logits,rows,tiled?shared_tiles:0};
    return dispatch(rows,tiled,[&]<int Pack>(int groups) {
        front<Pack><<<groups*in_stride,256,0,s>>>(op,static_cast<const bf*>(w.down),groups);
    });
}

cudaError_t outgoing(const Hbm5MoeWeights& w,const Layout& a,void* routed,void* shared,
                     Hbm5WideWrite wr,int rows,cudaStream_t s,bool tiled) {
    return dispatch(rows,tiled,[&]<int Pack>(int groups) {
        back<Pack><<<groups*(width/16),256,0,s>>>(a.normalized,static_cast<const bf*>(w.up),
            {a.shared_hidden,a.shared_scales},w.shared.w2,static_cast<bf*>(routed),static_cast<bf*>(shared),
            wr,rows,groups,tiled?shared_tiles:0);
    });
}
} // namespace native8
