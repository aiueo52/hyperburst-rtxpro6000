#pragma once

// Wider turbo decoding reuses the narrow tree's fixed assignment of
// K32 dots to the same four FP32 chains. The association depends on K
// only, regardless of a route's fanout, lane or position in the batch.
namespace routed_n8 {
template<int Frags,bool Shared>
__device__ __forceinline__ void fold(Hbm5Expert e,const int* slots,int count,
        int slab,Hbm5Mx8 x,bf* out,const uint8_t* mask,const uint4* data,const uint4* scales) {
    constexpr int k=hidden_dim;
    const int lane=threadIdx.x&31,p=lane&3;
    Slot s[Frags];
    #pragma unroll
    for(int h=0;h<Frags;++h)s[h]=resolve_slot(slots+h*8,count-h*8);
    const unsigned bitmap=Shared ? ~0u:reinterpret_cast<const unsigned*>(mask)[lane];
    float4 chains[Frags][4]={};
    #pragma unroll 1
    for(int i=0;i<k/128;++i) {
        const unsigned flags=Shared ? ~0u:__shfl_sync(full,bitmap,i);
        #pragma unroll
        for(int parity=0;parity<2;++parity) {
            const int j=2*i+parity;
            const auto a=Shared ? slab_word<k,false>(data,scales,0,j)
                                : channel_word(e,slab*(k/64)+j,flags>>(16*parity));
            const auto lo=unpack_w4<0,k>(a),hi=unpack_w4<1,k>(a);
            #pragma unroll
            for(int h=0;h<Frags;++h) {
                const size_t q=size_t(s[h].in)*(k/64)+j;
                const auto v=reinterpret_cast<const uint4*>(x.data)[q*4+p];
                const unsigned sf=reinterpret_cast<const uint16_t*>(x.scale)[q];
                mx_product<true>(chains[h][2*parity],lo,{v.x,v.y,sf});
                mx_product<true>(chains[h][2*parity+1],hi,{v.z,v.w,sf>>8});
            }
        }
    }
    #pragma unroll
    for(int h=0;h<Frags;++h) {
        mx_append(chains[h][0],chains[h][2]);
        mx_append(chains[h][1],chains[h][3]);
        mx_append(chains[h][0],chains[h][1]);
        expert_out<false>(chains[h],s[h],16*slab,nullptr,nullptr,out);
    }
}

// For 17 or more rows the rank list is partitioned at fanouts 16
// and 8. Direct kernels have no CTA staging area and no per-rank data
// shared across warps. Four consecutive warps process four slabs.
template<int Frags>
__global__ void __launch_bounds__(128,2) direct(const Hbm5Expert* table,Groups groups,
                     int rows,Hbm5Mx8 x,bf* out,const uint8_t* presence) {
    constexpr int slabs=latent_dim/16,packs=slabs/4;
    static_assert(slabs%4==0);
    const bool sorted=rows>group_width;
    const int first=sorted ? groups.counts[experts+(Frags==1?2:1)] : 0;
    const int end=sorted && Frags==2 ? groups.counts[experts+2] : groups.counts[experts];
    const int warp=threadIdx.x/32;
    for(int c=blockIdx.x;c<(end-first)*packs;c+=gridDim.x) {
        const int rank=first+c/packs;
        const int idx=groups.tiles[rank].x,n=groups.counts[idx];
        if(!sorted && (Frags==1 ? n>8:n<=8))continue;
        const int slab=(c%packs)*4+warp;
        fold<Frags,false>(table[idx],groups.slots+size_t(idx)*rows,n,slab,x,out,
                          presence+rank*(hidden_dim/32),nullptr,nullptr);
    }
}

// A larger fanout shares one transposed weight slab in a CTA.
// Every global weight and scale sector is copied to shared memory once.
// The warps take successive disjoint octets and reuse the shared slab.
__global__ void __launch_bounds__(128,2) grouped(const Hbm5Expert* table,Groups groups,
                                                 int rows,Hbm5Mx8 x,bf* out) {
    constexpr int slabs=latent_dim/16,words=hidden_dim/2,meta=hidden_dim/32;
    __shared__ uint4 data[words],scales[meta];
    const int end=groups.counts[experts+1]*slabs,warp=threadIdx.x/32;
    for(int job=blockIdx.x;job<end;job+=gridDim.x) {
        const int rank=job/slabs,slab=job%slabs;
        const int idx=groups.tiles[rank].x,n=groups.counts[idx];
        const auto* slots=groups.slots+size_t(idx)*rows;
        const auto e=table[idx];
        stage_columns(e,slab,data);
        scales[threadIdx.x]=stream_w4(e.s2+(slab*meta+threadIdx.x)*16);
        __syncthreads();
        for(int first=warp*8;first<n;first+=32)
            fold<1,true>(e,slots+first,n-first,slab,x,out,nullptr,data,scales);
        __syncthreads();
    }
}

cudaError_t wide(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t stream) {
    if(const auto e=merged_w1<8,true>(table,a,rows,stream);e!=cudaSuccess)return e;
    const Hbm5Mx8 x{a.hidden,a.sh};
    const auto* mask=reinterpret_cast<const uint8_t*>(a.normalized);
    const int small=std::min(rows*top,experts);
    const int pairs=rows<=group_width?small:std::min(rows*top/9,experts);
    direct<1><<<std::min(4096,small*(latent_dim/64)),128,0,stream>>>(
        table,a.groups,rows,x,a.projected,mask);
    if(const auto e=cudaGetLastError();e!=cudaSuccess)return e;
    direct<2><<<std::min(2048,pairs*(latent_dim/64)),128,0,stream>>>(
        table,a.groups,rows,x,a.projected,mask);
    if(const auto e=cudaGetLastError();e!=cudaSuccess)return e;
    if(rows<=group_width)return cudaSuccess;
    const int count=std::min(rows*top/(group_width+1),experts);
    grouped<<<std::min(1024,count*(latent_dim/16)),128,0,stream>>>(
        table,a.groups,rows,x,a.projected);
    return cudaGetLastError();
}
} // namespace routed_n8
