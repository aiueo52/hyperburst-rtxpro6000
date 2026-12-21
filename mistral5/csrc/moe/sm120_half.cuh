#pragma once
// In a selected half of a row slab there are eight output channels and
// sixteen independent stripes. Map stripes 0..7 to MMA rows 0..7,
// stripes 8..15 to rows 8..15. The two half-fragments share the same
// scale pair and consume separate K coordinates from one source word.
namespace half17 {
using high17::PartialCenter;
using high17::uncertain;
using high17::collapse;
using high17::project_b64;
using high17::project_center;
__device__ __forceinline__ unsigned write_half(PartialCenter q,int n,const int* slots,int col,
                                   bf* out,float coeff,uint4* counters,uint4* groups) {
    const int g=(threadIdx.x&31)/4,p=threadIdx.x&3;
    const auto w=q.center,r=q.energy;
    const bool lo=p*2<n,hi=p*2+1<n;
    const bool a=lo&&uncertain(w.x,r.x,coeff),b=hi&&uncertain(w.y,r.y,coeff);
    const bool c=lo&&uncertain(w.z,r.z,coeff),d=hi&&uncertain(w.w,r.w,coeff);
    const unsigned l=collapse(__ballot_sync(full,a))|(collapse(__ballot_sync(full,b))<<4);
    const unsigned h=collapse(__ballot_sync(full,c))|(collapse(__ballot_sync(full,d))<<4);
    if(lo) {
        auto* y=out+slots[p*2]*latent_dim+col+g;
        if(!(l&(1u<<p)))y[0]=bf16(w.x);
        if(!(h&(1u<<p)))y[8]=bf16(w.z);
    }
    if(hi) {
        auto* y=out+slots[p*2+1]*latent_dim+col+g;
        if(!(l&(16u<<p)))y[0]=bf16(w.y);
        if(!(h&(16u<<p)))y[8]=bf16(w.w);
    }
    if(counters) {
        const unsigned marked=__reduce_add_sync(full,unsigned(a)+unsigned(b)+unsigned(c)+unsigned(d));
        if(!(threadIdx.x&31)) {
            atomicAdd(&counters->x,unsigned(n));
            atomicAdd(&counters->y,unsigned(__popc(l|h)));
            atomicAdd(&counters->z,marked);
            atomicAdd(&counters->w,1u);
            atomicAdd(&groups->x,unsigned(__popc(l)));
            atomicAdd(&groups->y,unsigned(__popc(h)));
            atomicAdd(&groups->z,unsigned(__popc(l&h)));
            atomicAdd(&groups->w,unsigned(n));
        }
    }
    return l|(h<<8);
}
template<int Byte>
__device__ __forceinline__ void product(float4& acc,unsigned u,unsigned v,int shift,
                                        unsigned x,unsigned y,unsigned sw,unsigned sx) {
    const unsigned l=(threadIdx.x&2)?0u:0x3c3c3c3cu,h=l^0x3c3c3c3cu;
    u=__funnelshift_r(u,u,shift);
    v=__funnelshift_r(v,v,shift);
    partial_stripe<Byte>(acc,AFrag{u&l,u&h,v&l,v&h,sw},x,y,sw,sx);
}
template<int Pack>
__device__ __forceinline__ void complete(Hbm5Mx8 x,int row,int half,int col,bf* out,
                                         const uint4* data,const uint4* sf) {
    static_assert(Pack==4 || Pack==8);
    constexpr int steps=hidden_dim/64;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int shift=4*half;
    const unsigned here=(p&1)==g/4;
    const unsigned digit=here?255u<<(8*(g&3)):0u;
    const unsigned prmt=0x4444u^(here?((4u+unsigned(p>>1))<<(4*(g&3))):0u);
    float4 acc{};
    #pragma unroll 2
    for(int j=0;j<steps;++j) {
        const int at=row*steps+j;
        const auto w=data[j*32+lane];
        const unsigned sw=reinterpret_cast<const uint16_t*>(sf)[j*16+2*g+half];
        const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[at];
        if constexpr(Pack==8) {
            const auto b=reinterpret_cast<const uint4*>(x.data)[at*4+p];
            product<0>(acc,w.x,w.y,shift,b.x&digit,b.y&digit,sw,sx);
            product<1>(acc,w.z,w.w,shift,b.z&digit,b.w&digit,sw,sx);
        } else {
            const auto b=reinterpret_cast<const uint2*>(x.data)[((at>>1)*8+g)*2+(j&1)];
            product<0>(acc,w.x,w.y,shift,__byte_perm(b.x,0,prmt),
                       __byte_perm(b.x,0,prmt|0x2222u),sw,sx);
            product<1>(acc,w.z,w.w,shift,__byte_perm(b.y,0,prmt),
                       __byte_perm(b.y,0,prmt|0x2222u),sw,sx);
        }
    }
    float u=__fadd_rn(acc.x,acc.z),v=__fadd_rn(acc.y,acc.w);
    #pragma unroll
    for(int delta=2;delta;delta>>=1) {
        u=__fadd_rn(u,__shfl_xor_sync(full,u,delta,4));
        v=__fadd_rn(v,__shfl_xor_sync(full,v,delta,4));
    }
    if(!p)out[row*latent_dim+col+half*8+g]=bf16(__fadd_rn(u,v));
}
template<int Pack,int Parts>
__global__ void __launch_bounds__(256,2) guard_half(const Hbm5Expert* table,Groups groups,int rows,
                                Hbm5Mx8 x,bf* out,float coeff,uint4* counts) {
    constexpr int warps=8,columns=warps/Parts,slabs=latent_dim/16;
    static_assert(Parts==4);
    const int group=blockIdx.x/slabs,slab=blockIdx.x%slabs;
    if(group>=groups.counts[experts+2])return;
    const int id=groups.tiles[group].x,n=groups.counts[id];
    if(n<=4)return;
    const auto e=table[id];const auto* slots=groups.slots+size_t(id)*rows;
    __shared__ uint4 data[hidden_dim/2],scales[hidden_dim/32];
    __shared__ PartialCenter scratch[warps-columns][32];
    __shared__ unsigned picks[columns];
    stage_columns(e,slab,data);
    if(threadIdx.x<hidden_dim/32)
        scales[threadIdx.x]=stream_w4(e.s2+(slab*(hidden_dim/32)+threadIdx.x)*16);
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int part=warp/columns,tile=warp%columns;
    for(int base=0;base<n;base+=8*columns) {
        const int at=base+tile*8;
        const int row=at+lane/4;
        PartialCenter q{};

        if(at<n) {
            const int route=slots[row<n ? row:at];
            if constexpr(Pack==8) q=project_b64<2>(x,route,data,scales,part);
            else q=project_center<Pack,Parts>(x,route,data,scales,part);
        }
        if(part)scratch[warp-columns][lane]=q;
        __syncthreads();
        if(!part) {
            unsigned flag=0;
            if(at<n) {
                #pragma unroll
                for(int j=0;j<Parts-1;++j) {
                    const auto z=scratch[j*columns+tile][lane];
                    mx_append(q.center,z.center);
                    mx_append(q.energy,z.energy);
                }
                flag=write_half(q,min(n-at,8),slots+at,slab*16,out,coeff,
                                counts ? counts+n-1:nullptr,counts ? counts+rows+n-1:nullptr);
            }
            if(!lane)picks[tile]=flag;
        }
        __syncthreads();
        unsigned all=0;
        #pragma unroll
        for(int j=0;j<columns;++j)all|=picks[j]<<(16*j);
        for(int offset=warp;offset<__popc(all);offset+=warps) {
            const int b=__fns(all,0,offset+1);
            const int r=base+(b>>4)*8+(b&3)*2+((b>>2)&1);
            complete<Pack>(x,slots[r],(b>>3)&1,slab*16,out,data,scales);
        }
        // Reusing scratch is safe after the prior barrier. Next picks
        // cannot be published before all warps reach the next barrier.
    }
}

// Same sorted owner table and Pack2 low-fanout branch as high17.
// A Pack8 group with five or more slots receives the guarded projection.
inline cudaError_t second128(const Hbm5Expert* table,const Layout& a,cudaStream_t s) {
    constexpr int rows=128,slabs=latent_dim/16;
    constexpr int direct=experts*(slabs/2),high=(rows*top/5)*slabs;
    static_assert(experts<=rows*top && rows*top/5<=experts);
    const Hbm5Mx8 x{a.hidden,a.sh};
    lane_direct<2,true><<<direct,64,0,s>>>(table,a.groups,rows,x,a.projected,
                                          reinterpret_cast<const uint8_t*>(a.normalized));
    if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    constexpr float r=128.0f*0x1p-24f;
    guard_half<8,4><<<high,256,0,s>>>(table,a.groups,rows,x,a.projected,r*r,nullptr);
    return cudaGetLastError();
}
} // namespace half17
