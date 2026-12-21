#pragma once
// One CTA per high-fanout output slab. A single load supplies the dense
// center and the retained slab used for ordered row calculations. One
// warp reduces each consecutive K1024 range in deterministic K1024 order.
namespace c1guard {
using high17::PartialCenter;
struct Scratch {
    uint4 data[hidden_dim/2],scale[hidden_dim/32];
    PartialCenter vote[3][32];
    unsigned required;
};
__device__ __forceinline__ PartialCenter gather(Hbm5Expert e,Hbm5Mx8 x,int route,int slab,
                            const uint8_t* bitmap,Scratch& store) {
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane/4,p=lane&3;
    constexpr int k=hidden_dim,steps=k/(64*4);
    const unsigned bits=reinterpret_cast<const unsigned*>(bitmap)[lane];
    PartialCenter acc{};
    #pragma unroll 2
    for(int i=0;i<steps;++i) {
        const int j=warp*steps+i,word=route*(k/64)+j;
        const unsigned flags=__shfl_sync(full,bits,j/2)>>((j&1)*16);
        const auto a=channel_word(e,slab*(k/64)+j,flags);
        store.data[j*32+lane]=a.value;
        if(p<2)reinterpret_cast<uint16_t*>(store.scale)[j*16+2*g+p]=uint16_t(a.scales);
        const int offset=((word>>1)*8+p)*2+(j&1);
        const auto u=reinterpret_cast<const uint2*>(x.data)[offset];
        const auto v=reinterpret_cast<const uint2*>(x.data)[offset+8];
        const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[word];
        #pragma unroll
        for(int h=0;h<2;++h) {
            const auto w=h ? unpack_w4<1,k>(a):unpack_w4<0,k>(a);
            const auto y=h ? high17::retile(u.y,v.y,sx>>8):high17::retile(u.x,v.x,sx);
            float4 q{};
            mx_mma<true>(q,w,y);
            mx_append(acc.center,q);
            acc.energy.x=fmaf(q.x,q.x,acc.energy.x);
            acc.energy.y=fmaf(q.y,q.y,acc.energy.y);
            acc.energy.z=fmaf(q.z,q.z,acc.energy.z);
            acc.energy.w=fmaf(q.w,q.w,acc.energy.w);
        }
    }
    return acc;
}
__device__ __forceinline__ void centered(Hbm5Expert e,Hbm5Mx8 x,int n,int slab,const int* slots,
                             bf* out,const uint8_t* bitmap,Scratch& store,uint4* counters) {
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane/4;
    PartialCenter acc=gather(e,x,slots[g<n ? g:0],slab,bitmap,store);
    if(warp)store.vote[warp-1][lane]=acc;
    __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int t=0;t<3;++t) {
            const auto v=store.vote[t][lane];
            mx_append(acc.center,v.center);
            mx_append(acc.energy,v.energy);
        }
        constexpr float r=128.0f*0x1p-24f;
        const unsigned q=high17::write_center(acc,n,slots,slab*16,out,r*r,counters ? counters+n-1:nullptr);
        if(!lane)store.required=q;
    }
    __syncthreads();
    const unsigned flags=store.required;
    for(int k=warp;k<__popc(flags);k+=4) {
        const int bit=__fns(flags,0,k+1);
        const int slot[1]={slots[(bit&3)*2+(bit>>2)]};
        lane_dot<4,1,true,false,true>(e,x,slot,slab*16,out,store.data,store.scale);
    }
}
__host__ __device__ inline int blocks(int rows) {
    // One direct block covers four slabs. A high block covers one slab.
    // H owners with n>=3 imply at most rows*top-2H total owners.
    const int routes=rows*top;
    return (routes+routes/3)*(latent_dim/64);
}
__global__ void __launch_bounds__(128,2) paired_slab(const Hbm5Expert* table,Groups groups,
             int rows,Hbm5Mx8 x,bf* out,EarlyProjection op,const uint8_t* presence,uint4* counters) {
    constexpr int slabs=latent_dim/16,meta=hidden_dim/32;
    const int task=blockIdx.x,limit=blocks(rows),warp=threadIdx.x/32;
    if(task>=limit) {
        shared_or_route<1>(op,task*4+warp,limit*4);
        return;
    }
    const int high=groups.counts[experts+1],boundary=high*slabs;
    const bool large=task<boundary;
    const int tile=large ? task:boundary+(task-boundary)*4+warp;
    const int rank=tile/slabs,slab=tile%slabs;
    if(rank>=groups.counts[experts])return;
    const int id=groups.tiles[rank].x,n=groups.counts[id];
    const auto e=table[id];const auto* slots=groups.slots+id*rows;
    const auto* bits=presence+rank*meta;
    if(large) {
        __shared__ Scratch store;
        centered(e,x,n,slab,slots,out,bits,store,counters);
    } else if(n==2) {
        int u[2]={slots[0],slots[1]};
        stream_group<2>(e,x,u,slab*16,out,bits);
    } else {
        int u[1]={slots[0]};
        stream_group<1>(e,x,u,slab*16,out,bits);
    }
}
} // namespace c1guard
