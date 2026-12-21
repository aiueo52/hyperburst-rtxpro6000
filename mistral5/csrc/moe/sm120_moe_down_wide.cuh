#pragma once
namespace downpack { using moe4::L4Weight;
__global__ void pack_down_lanes(const bf* w,L4Weight dst,int k,unsigned* invalid) {
    const unsigned tile=blockIdx.x, i=threadIdx.x, row=i/32, col=i&31;
    const unsigned src=(tile/(k/32)*16+row)*k+(tile%(k/32))*32+col;
    const unsigned x=__bfloat16_as_ushort(w[src]), e=(x>>7)&255u;
    const unsigned peak=__reduce_max_sync(full,e), delta=peak-e;
    const unsigned lane=(row&7)*4+((col>>1)&3), reg=(col&1)*2+(row>>3);
    const unsigned digit=col>>3;
    const unsigned index=lane*16+reg*4+digit;
    const unsigned rank=lane*16+digit*4+reg;
    const bool tiny=delta>=14;
    if (peak<112 || peak>127 || !e || e==255 || delta>29) atomicAdd(invalid,1u);
    const unsigned f=x&127;
    const unsigned h=((x>>8)&128)|((tiny ? 0u:14-delta)<<3)|(f>>4);
    __shared__ uint16_t n[512],tail[512];
    __shared__ unsigned counts[16],code[16],bias[16];
    if (i<16) code[i]=0;
    if (!col) bias[(row&7)*2+(row>>3)]=peak-112;
    reinterpret_cast<uint8_t*>(dst.hi)[tile*512+index]=h;
    n[index]=f&15;
    tail[rank]=tiny ? delta-13 : 0;
    __syncthreads();
    if (i<256) reinterpret_cast<uint8_t*>(dst.lo)[tile*256+i]=n[i*2]|(n[i*2+1]<<4);
    const unsigned value=tail[i], valid=__ballot_sync(full,value!=0);
    if (!col) counts[row]=__popc(valid);
    __syncthreads();
    if (value) {
        unsigned j=__popc(valid&((1u<<col)-1));
        #pragma unroll
        for (unsigned a=0;a<16;++a) if (a<row) j+=counts[a];
        if (j>=16u) atomicAdd(invalid,1u);
        else code[j]=value-1;
    }
    __syncthreads();
    if (i<16) dst.meta[tile*16+i]=uint8_t(bias[i]|(code[i]<<4));
}

}

namespace highdown {
constexpr int Kdim=3072,Ndim=768;
using highup::activation;
using highup::weights;
using highup::contract;
using highup::clearance;
using highup::pack_x;
using highup::resolve;
struct Launch {
    const bf* shortcut;
    const float* gate;
    Hbm5Fp8W down;
    float* logits;
    bf* latent;
    uint8_t *q,*sq,*pack;
    int rows;
    float margin;
    Hbm5Mx8 sx,sw;
    uint8_t *sh,*ssh;
};
template<int Chains>
__device__ __forceinline__ float4 dot(Launch a,int t,int col,float4& energy) {
    static_assert(Chains==1||Chains==4);
    const int lane=threadIdx.x&31,row=min(a.rows-1,t+lane/4);
    const int base=col/16*(Kdim/32);
    auto w=moe4::weights(a.down);
    float4 sums[Chains]={};
    #pragma unroll 1
    for(int k=0;k<Kdim/32;++k) {
        auto m=highdown::weights(w,base+k);
        Fp8Pair b[1]={activation<Kdim>(a.pack,a.rows,row,k)};
        float4 part[1]={};
        contract<1,Kdim>(part,m,w.meta+(base+k)*16,b,a.shortcut,a.rows,t,k);
        auto v=part[0];
        energy.x=__fmaf_rn(v.x,v.x,energy.x);energy.y=__fmaf_rn(v.y,v.y,energy.y);
        energy.z=__fmaf_rn(v.z,v.z,energy.z);energy.w=__fmaf_rn(v.w,v.w,energy.w);
        float4 p=sums[0];
        mx_append(p,v);
        #pragma unroll
        for(int i=1;i<Chains;++i)sums[i-1]=sums[i];
        sums[Chains-1]=p;
    }
    if constexpr (Chains==4) {
        mx_append(sums[0],sums[1]);mx_append(sums[2],sums[3]);
        mx_append(sums[0],sums[2]);
    }
    return sums[0];
}

constexpr int pitch=Kdim*2+Kdim/32;
constexpr size_t bytes(int n){return n*size_t(pitch)+4*(1+size_t(n)*Ndim);}
static_assert(bytes(1)<=2*10*768 && bytes(256)<=2*10*768*256);
__host__ __device__ inline unsigned* ids(Launch a) {
    return reinterpret_cast<unsigned*>(a.pack+size_t(a.rows)*pitch);
}
__device__ __forceinline__ void emit(Launch a,int t,int col,float v,float energy) {
    int lane=threadIdx.x&31,r=t+2*(lane&3),c=col+lane/4;
    bool live=r<a.rows;
    bool select=live && (!isfinite(v) || !isfinite(energy) ||
                          clearance(v)<=a.margin*sqrtf(energy));
    if(live&&!select)a.latent[r*Ndim+c]=bf16(v);
    unsigned mask=__ballot_sync(full,select);
    if(!mask)return;
    unsigned base=0;
    auto q=ids(a);
    if(!lane)base=atomicAdd(q,__popc(mask));
    base=__shfl_sync(full,base,0);
    if(select)q[1+base+__popc(mask&((1u<<lane)-1))]=unsigned(r*Ndim+c);
}
template<int R>
__device__ __forceinline__ void router(Launch a,int job) {
    const int lane=threadIdx.x&31,first=job/(experts/2)*R,g=(job%(experts/2))*2;
    float2 acc[R]={};
    #pragma unroll 2
    for(int k=lane;k<Kdim;k+=32) {
        float p=a.gate[g*Kdim+k],q=a.gate[(g+1)*Kdim+k];
        #pragma unroll
        for(int t=0;t<R;++t) {
            float x=f32(a.shortcut[min(first+t,a.rows-1)*Kdim+k]);
            acc[t].x=fmaf(p,x,acc[t].x);
            acc[t].y=fmaf(q,x,acc[t].y);
        }
    }
    #pragma unroll
    for(int t=0;t<R;++t) {
        float l=warp_sum(acc[t].x),r=warp_sum(acc[t].y);
        if(!lane && first+t<a.rows) {
            float* dst=a.logits+(first+t)*experts+g;
            dst[0]=l;dst[1]=r;
        }
    }
}
__device__ __forceinline__ void pack_input(Launch a,int job) {
    int r=job/(Kdim/128),col=(job%(Kdim/128))*128+(threadIdx.x&31)*4;
    unsigned long long v=*reinterpret_cast<const unsigned long long*>(a.shortcut+r*Kdim+col);
    float s[4];
    #pragma unroll
    for(int i=0;i<4;++i)s[i]=__uint_as_float(unsigned(v>>(16*i))<<16);
    pack_x<Kdim>(s,a.pack,a.rows,r,col);
}
__device__ __forceinline__ void quantize(Launch a,int job) {
    int lane=threadIdx.x&31,first=job*32;
    float v=f32(a.latent[first+lane]);
    float peak=fabsf(v);
    #pragma unroll
    for(int m=16;m;m/=2)peak=fmaxf(peak,__shfl_xor_sync(full,peak,m));
    const auto e=ue8m0(peak);
    const float x=v*inv_ue8m0(e),y=__shfl_xor_sync(full,x,1);
    auto vq=e4m3x2(x,y);
    if (!(lane&1))*reinterpret_cast<uint16_t*>(a.q+first+lane)=vq;
    if(!lane)a.sq[job]=uint8_t(e);
}
// Down candidates and their ID list are bounded by bytes(n).
// One flag per 8 rows x 32 output channels follows the list inside
// projected. No projection consumer can run until this grid finishes.
constexpr int mask_stride=10240;
static_assert(bytes(1)<=mask_stride && mask_stride+hidden_dim/32<=2*top*latent_dim);
template<int Chains,int Router,int Team,int Phase>
__global__ void __launch_bounds__(Team,1) wide_input(Launch a) {
    auto grid=cooperative_groups::this_grid();
    if(!(threadIdx.x|blockIdx.x))*ids(a)=0;
    const int first=(blockIdx.x*Team+threadIdx.x)/32,step=gridDim.x*(Team/32);
    int n=a.rows;
    for(int j=first;j<n*(Kdim/128);j+=step)pack_input(a,j);
    for(int j=first;j<(n+Router-1)/Router*(experts/2);j+=step)router<Router>(a,j);
    static_assert(Phase==0);
    shared_center::Launch sh{a.sx,a.sw,a.sh,a.ssh,a.pack+size_t(n)*mask_stride,n,shared_center::radius};
    for(int j=first;j<(n+15)/16*(hidden_dim/32);j+=step)
        shared_center::center<2,4>(sh,j);
    grid.sync();
    int groups=(n+7)/8;
    for(int j=first;j<groups*(Ndim/16);j+=step) {
        int t=j%groups*8,c=j/groups*16;
        float4 s{};
        auto v=dot<Chains>(a,t,c,s);
        emit(a,t,c,v.x,s.x);emit(a,t+1,c,v.y,s.y);
        emit(a,t,c+8,v.z,s.z);emit(a,t+1,c+8,v.w,s.w);
    }
    grid.sync();
    auto w=moe4::weights(a.down);
    const auto* list=ids(a);
    unsigned count=*list;
    for(unsigned j=first;j<count;j+=step) {
        auto i=list[1+j];
        int r=i/Ndim,c=i%Ndim;
        float v=resolve<Kdim,false>(w,a.shortcut+r*Kdim,c);
        if(!(threadIdx.x&31))a.latent[i]=bf16(v);
    }
    grid.sync();
    for(int j=first;j<n*(Ndim/32);j+=step)quantize(a,j);
    for(int j=first;j<n*(hidden_dim/32);j+=step)
        shared_center::selected(sh,j);
}
template<int Chains,int Router,int Team=128,int Phase=0>
inline cudaError_t go(Launch a,cudaStream_t stream) {
    static thread_local int capacity=0,device=-1;
    int dev=0;
    if(auto e=cudaGetDevice(&dev);e!=cudaSuccess)return e;
    if(!capacity || device!=dev) {
        int sm=0,resident=0,enabled=0;
        if(auto e=cudaDeviceGetAttribute(&enabled,cudaDevAttrCooperativeLaunch,dev);e!=cudaSuccess)return e;
        if(!enabled)return cudaErrorNotSupported;
        if(auto e=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev);e!=cudaSuccess)return e;
        if(auto e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,wide_input<Chains,Router,Team,Phase>,Team,0);e!=cudaSuccess)return e;
        if(!resident)return cudaErrorNotSupported;
        capacity=sm*resident;device=dev;
    }
    int tasks=(a.rows+Router-1)/Router*(experts/2)/(Team/32);
    int grid=std::min(capacity,tasks);
    void* args[]={&a};
    return cudaLaunchCooperativeKernel(wide_input<Chains,Router,Team,Phase>,dim3(grid),dim3(Team),args,0,stream);
}
} // namespace highdown
