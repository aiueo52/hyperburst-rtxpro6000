#pragma once
// hbm5 namespace, immediately after completed_output.
#include "sm120_moe_up_digits.cuh"
namespace highup {
struct Item {unsigned base,mask;};
struct Launch {
    const bf* norm;
    Hbm5Fp8W up;
    const bf* ready;
    bf* dst;
    bf* extra;
    Hbm5WideWrite write;
    uint8_t* pack;
    int rows;
    unsigned alignment;
    float margin;
};
constexpr int RowBytes=2*Kdim+Kdim/32;
constexpr size_t bytes(int n) {
    return size_t(n)*RowBytes+4+size_t((n+7)/8)*(Ndim/16)*4*sizeof(Item);
}
static_assert(bytes(1)<=2*10*Kdim && bytes(256)<=256*2*10*Kdim);
__device__ __forceinline__ unsigned* total(Launch a){return reinterpret_cast<unsigned*>(a.pack+a.rows*RowBytes);}
__device__ __forceinline__ Item* queue(Launch a){return reinterpret_cast<Item*>(total(a)+1);}
__device__ __forceinline__ void write_pair(Launch a,int t,int c,float v){
    moe_out_pair(t,c,v,f32(a.ready[t*Ndim+c]),a.dst,a.extra,a.write);
}
template<int Chains>
__device__ __forceinline__ float4 dot(Launch a,int t,int col,float4& energy) {
    static_assert(Chains==1||Chains==4);
    const int lane=threadIdx.x&31,row=min(a.rows-1,t+lane/4);
    const int base=col/16*(Kdim/32);
    auto w=moe4::weights(a.up);
    float4 sums[Chains]={};
    #pragma unroll 1
    for(int k=0;k<Kdim/32;++k) {
        auto m=highup::weights(w,base+k);
        Fp8Pair b[1]={activation<Kdim>(a.pack,a.rows,row,k)};
        float4 part[1]={};
        contract<1,Kdim>(part,m,w.meta+(base+k)*16,b,a.norm,a.rows,t,k);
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
__device__ __forceinline__ void emit(Launch a,int t,int col,float v,float energy) {
    const int lane=threadIdx.x&31;
    const int r=t+2*(lane&3),c=col+lane/4;
    const bool active=r<a.rows;
    // Both paths use the same resident E4M3 weights and block correction.
    const bool selected=active && (!isfinite(v) || !isfinite(energy) ||
                                    clearance(v)<=a.margin*sqrtf(energy));
    if(active&&!selected) write_pair(a,r,c,v);
    const unsigned mask=__ballot_sync(full,selected);
    if(!lane && mask)queue(a)[atomicAdd(total(a),1u)]={unsigned(t*Ndim+col),mask};
}
template<int Chains>
__global__ void __launch_bounds__(128,2) up_wide_write(Launch a) {
    auto grid=cooperative_groups::this_grid();
    if(!(threadIdx.x|blockIdx.x))*total(a)=0;
    for(int r=blockIdx.x;r<a.rows;r+=gridDim.x)
        for(int col=threadIdx.x*4;col<Kdim;col+=512) {
            unsigned long long p=*reinterpret_cast<const unsigned long long*>(a.norm+r*Kdim+col);
            float vals[4];
            #pragma unroll
            for (int j=0;j<4;++j) vals[j]=__uint_as_float(unsigned((p>>(16*j))&65535u)<<16);
            pack_x<Kdim>(vals,a.pack,a.rows,r,col);
        }
    grid.sync();
    const int tid=blockIdx.x*4+threadIdx.x/32,stride=gridDim.x*4;
    const int groups=(a.rows+7)/8;
    for(int i=tid;i<groups*(Ndim/16);i+=stride) {
        const int t=i%groups*8,col=i/groups*16;
        float4 energy{};
        float4 v=dot<Chains>(a,t,col,energy);
        emit(a,t,col,v.x,energy.x);emit(a,t+1,col,v.y,energy.y);
        emit(a,t,col+8,v.z,energy.z);emit(a,t+1,col+8,v.w,energy.w);
    }
    grid.sync();
    const int count=int(*total(a));
    const auto w=moe4::weights(a.up);
    for(int i=tid;i<count;i+=stride) {
        const auto e=queue(a)[i];
        for(unsigned mask=e.mask;mask;mask&=mask-1){
            const int k=__ffs(mask)-1;
            const int offset=e.base+2*(k&3)*Ndim+k/4;
            const int r=offset/Ndim,c=offset%Ndim;
            const bf* x=a.norm+r*Kdim;
            const float v=a.alignment==2 ? resolve<Kdim,true>(w,x,c):resolve<Kdim,false>(w,x,c);
            if (!(threadIdx.x&31)) write_pair(a,r,c,v);
        }
    }
}
template<int Chains>
inline cudaError_t go(Launch a,cudaStream_t s) {
    if (a.rows<1 || a.rows>256 || !a.pack || !a.ready) return cudaErrorInvalidValue;
    static thread_local int capacity=0,cached=-1;
    int device=0;
    if(auto e=cudaGetDevice(&device);e!=cudaSuccess)return e;
    if (!capacity || cached!=device) {
        int sm=0,resident=0,enabled=0;
        if(auto e=cudaDeviceGetAttribute(&enabled,cudaDevAttrCooperativeLaunch,device);e!=cudaSuccess)return e;
        if(!enabled)return cudaErrorNotSupported;
        if(auto e=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device);e!=cudaSuccess)return e;
        if(auto e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,up_wide_write<Chains>,128,0);e!=cudaSuccess)return e;
        if(!resident)return cudaErrorNotSupported;
        capacity=sm*resident;
        cached=device;
    }
    const int jobs=(a.rows+7)/8*(Ndim/16)/4;
    int passes=(jobs+capacity-1)/capacity;
    const int grid=(jobs+passes-1)/passes;
    void* args[]={&a};
    return cudaLaunchCooperativeKernel(up_wide_write<Chains>,dim3(grid),dim3(128),args,0,s);
}
} // namespace highup
