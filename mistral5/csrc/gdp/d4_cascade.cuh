#pragma once
namespace cascade {
using coupled::emit_word;using coupled::tables;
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
        {
            int r=t+8*i;
            uint4 mask{emit_word<K>(a,r,col,v.x,s.x,margin),emit_word<K>(a,r,col+8,v.z,s.z,margin),
                       emit_word<K>(a,r+1,col,v.y,s.y,margin),emit_word<K>(a,r+1,col+8,v.w,s.w,margin)};
            if(lane<8 && r+lane<a.n) {
                unsigned lo=((lane&1?mask.z:mask.x)>>(lane/2))&0x11111111u;
                unsigned hi=((lane&1?mask.w:mask.y)>>(lane/2))&0x11111111u;
                lo=(lo|(lo>>3))&0x03030303u;hi=(hi|(hi>>3))&0x03030303u;
                lo=(lo|(lo>>6))&0x000f000fu;hi=(hi|(hi>>6))&0x000f000fu;
                lo=(lo|(lo>>12))&255;hi=(hi|(hi>>12))&255;
                auto rowmask=reinterpret_cast<uint16_t*>(tables<K>(a).flags);
                rowmask[(r+lane)*(columns<K>/16)+col/16]=lo|(hi<<8);
            }
        }
    }
}
} // namespace cascade
namespace cascade {
using tier::Launch;
using tier::columns;
// One mask describes 32 ordered output channels in a single row.
// Each warp takes every Workers-th pair in sorted local channel order.
// Even the fully selected case has a bounded loop and no shared queue.
__device__ __forceinline__ int order_stat(unsigned bits,int previous,int index) {
    int lane=threadIdx.x&31,relative=index-previous;
    if(relative<0 || relative>=__popc(bits))bits=0;
    #pragma unroll 1
    while(bits && relative-- > 0)bits &= bits-1;
    int candidate=bits?lane*32+__ffs(bits)-1:-1;
    return __reduce_max_sync(full,candidate);
}
template<int K,bool Serial,int Block,int Workers,bool Prefix>
__device__ __forceinline__ void visit(Launch a,int warp) {
    constexpr int N=columns<K>;
    static_assert(N%Block==0 && K0%Block==0 && V0%Block==0 && Block<=1024 && Block%32==0);
    const int lane=threadIdx.x&31,job=warp/Workers,worker=warp%Workers;
    const int row=job/(N/Block),start=(job%(N/Block))*Block;
    if(row>=a.n)return;
    auto table=coupled::tables<K>(a);
    auto w=q4::setup(a.weights,a.x,K*N,0).l4;
    unsigned bits=lane<Block/32?table.flags[job*(Block/32)+lane]:0;
    unsigned active=__ballot_sync(full,bits!=0);
    if(!active)return;
    int total=0,before=0;
    if constexpr(Prefix) {
        int count=__popc(bits),through=count;
        #pragma unroll
        for(int d=1;d<Block/32;d<<=1) {
            int prior=__shfl_up_sync(full,through,d);
            if(lane>=d)through+=prior;
        }
        before=through-count;
        total=__shfl_sync(full,through,Block/32-1);
    } else {
        for(int j=0;j<2*worker && active;++j)coupled::pop(bits,active,lane);
    }
    for(int pos=2*worker;Prefix?pos<total:active!=0;pos+=2*Workers) {
        int first,second;
        if constexpr(Prefix) {
            first=order_stat(bits,before,pos);
            second=order_stat(bits,before,pos+1);
        } else {
            first=coupled::pop(bits,active,lane);
            second=coupled::pop(bits,active,lane);
        }
        auto y=coupled::pair_sum<K,Serial>(w,table,row,start+first,start+(second<0?first:second));
        if(!lane) {
            a.output[row*N+start+first]=bf16(y.x);
            if(second>=0)a.output[row*N+start+second]=bf16(y.y);
        }
        if constexpr(!Prefix) {
            #pragma unroll 1
            for(int j=0;j<2*(Workers-1) && active;++j)coupled::pop(bits,active,lane);
        }
    }
}
template<bool Serial,int Block,int Workers,bool Prefix>
__global__ void __launch_bounds__(128) gdp_fused_in_proj_pack_d4_cascade(Input a) {
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    int count=(a.n*(P/Block)*Workers+3)/4;
    int warp=blockIdx.x*4+threadIdx.x/32;
    if(blockIdx.x>=count) {
        int id=warp-count*4;
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    visit<D,Serial,Block,Workers,Prefix>({a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,a.n},warp);
}
template<bool Serial,int Block,int Workers,bool Prefix>
__global__ void __launch_bounds__(128) settle_wo(Launch w) {
    visit<O,Serial,Block,Workers,Prefix>(w,blockIdx.x*4+threadIdx.x/32);
}
__global__ void pack_wq(Input a) {
    wide_prep<false,false,128>(a,blockIdx.x);
    coupled::encode_rows<D,true>({a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,a.n});
}
inline bool enabled(int n) {
    return n>=128 && n<=256 && !(n&3);
}
inline cudaError_t input(Input a,int align,cudaStream_t stream) {
    Launch w{a.qkv.fp8,static_cast<const BF*>(a.reader.normed),a.converted,a.out,a.n};
    pack_wq<<<a.n,128,0,stream>>>(a);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    panel<D,2,true><<<((a.n+15)/16)*(P/64),128,0,stream>>>(w,128*0x1p-24f);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int count=a.n*(P/512)+((a.n+3)/4)*(Gates/4);
    if (align==2)gdp_fused_in_proj_pack_d4_cascade<true,512,4,true><<<count,128,0,stream>>>(a);
    else gdp_fused_in_proj_pack_d4_cascade<false,512,4,true><<<count,128,0,stream>>>(a);
    return cudaPeekAtLastError();
}
} // namespace cascade
