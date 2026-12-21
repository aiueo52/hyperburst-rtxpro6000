#pragma once
namespace reuse {
using tier::Launch;
using tier::columns;
using tier::emit;
// Each A tile is decoded once. The independent octets of B share
// that exact native pair and metadata. K32, energy and BF16 decisions
// follow the original four-chain order for every active coordinate.
template<int K,int M,bool Batch>
__global__ void __launch_bounds__(128,1) panel(Launch a,float margin) {
    int groups=(a.n+8*M-1)/(8*M),warp=blockIdx.x*4+threadIdx.x/32;
    int t=(warp%groups)*8*M,col=(warp/groups)*16;
    auto p=q4::setup(a.weights,a.x,K*columns<K>,0);
    const int lane=threadIdx.x&31,g=lane/4,initial=col/16*(K/32);
    float4 acc[M][4]={},energy[M]={};
    #pragma unroll 1
    for(int k=0;k<K/32;++k) {
        auto w=paired::weights(p.l4,initial+k);
        auto tail=p.l4.meta+(initial+k)*16;
        float4 group[M]={};
        {
            static_assert(Batch && M==2);
            Fp8Pair b[M];
            #pragma unroll
            for (int i=0;i<M;++i) b[i]=paired::activation<K>(a.packed,a.n,min(a.n-1,t+i*8+g),k);
            paired::contract<M,K>(group,w,tail,b,a.x,a.n,t,k);
        }
        #pragma unroll
        for(int i=0;i<M;++i) {
            auto v=group[i];
            energy[i].x=fmaf(v.x,v.x,energy[i].x);
            energy[i].y=fmaf(v.y,v.y,energy[i].y);
            energy[i].z=fmaf(v.z,v.z,energy[i].z);
            energy[i].w=fmaf(v.w,v.w,energy[i].w);
            float4 next=acc[i][0];
            mx_append(next,v);
            #pragma unroll
            for (int j=0;j<3;++j) acc[i][j]=acc[i][j+1];
            acc[i][3]=next;
        }
    }
    #pragma unroll
    for(int i=0;i<M;++i) {
        mx_append(acc[i][0],acc[i][1]);
        mx_append(acc[i][2],acc[i][3]);
        mx_append(acc[i][0],acc[i][2]);
        auto v=acc[i][0],s=energy[i];
        int row=t+8*i;
        emit<K>(a,row,col,v.x,s.x,margin);
        emit<K>(a,row,col+8,v.z,s.z,margin);
        emit<K>(a,row+1,col,v.y,s.y,margin);
        emit<K>(a,row+1,col+8,v.w,s.w,margin);
    }
}
} // namespace reuse
