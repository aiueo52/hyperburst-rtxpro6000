#pragma once
// Cache only the permuted sign/7-bit mantissa and the output exponent.
// Existing QMMA B tables and the ordered phase-2 reductions are unchanged.
namespace wo_lanes {
using lane_cache::Views;
using lane_cache::expand;
using lane_cache::product;
using tier::Launch;
using tier::columns;
using coupled::Tables;
using coupled::emit_word;
using coupled::token_addr;
using coupled::tables;
__global__ void fill_wo(Hbm5Fp8W w,Views out,unsigned* failures) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    const int c=i/O,k=(i%O)/32,p=lane&3,g=lane/4;
    auto m=q4::setup(w,nullptr,D*O,0).l4;
    auto v=tier::digits(m,c/16*(O/32)+k,c&15,lane);
    const int b=p^(g>>1);
    const unsigned h=v.hi>>(8*b);
    unsigned bits=(h&128)|((h&7)<<4)|((v.lo>>(4*b))&15);
    const unsigned pair=expand(bits);
    unsigned perm=0x4400u+b*0x1111u;
    if(v.e<=0 || v.e>=255 || __byte_perm(pair,0,0x1100)!=coupled::quartet(v,perm))atomicAdd(failures,1u);
    out.half[i]=uint16_t(bits|(unsigned(v.e)<<8));

}
template<bool Serial,bool Compact,int Unroll>
__device__ __forceinline__ float2 pair_sum(Views q,Tables table,int row,int c0,int c1) {
    const int lane=threadIdx.x&31;
    const int span=Serial?(16):O/32;
    float2 all{},sub{};
    #pragma unroll Unroll
    for(int k=0;k<O/32;++k) {
        auto v=product<Compact>(q,c0*O+k*32,c1*O+k*32,table,row*O+k*32,lane);
        sub.x+=v.x;sub.y+=v.y;
        if constexpr(Serial) {
            sub.x+=__shfl_xor_sync(full,v.x,2);
            sub.y+=__shfl_xor_sync(full,v.y,2);
            if (((k+1)&(span-1))==0) {
                all.x+=sub.x;all.y+=sub.y;sub={};
            }
        }
    }
    if constexpr(Serial) {
        float2 sum{};
        #pragma unroll
        for(int i=0;i<16;++i) {
            sum.x+=__shfl_sync(full,all.x,(i&7)*4+i/8);
            sum.y+=__shfl_sync(full,all.y,(i&7)*4+i/8);
        }
        return sum;
    }else{
        #pragma unroll
        for(int shift:{2,1,16,8,4}) {
            sub.x+=__shfl_xor_sync(full,sub.x,shift);
            sub.y+=__shfl_xor_sync(full,sub.y,shift);
        }
        return sub;
    }
}
template<bool Serial,int Unroll,int Block,int Workers>
__device__ __forceinline__ void visit(Launch a,Views q,int warp) {
    constexpr int N=D;
    static_assert(N%Block==0 && Block<=1024 && Block%32==0);
    const int lane=threadIdx.x&31,job=warp/Workers,worker=warp%Workers;
    const int row=job/(N/Block),start=(job%(N/Block))*Block;
    if(row>=a.n)return;
    auto table=coupled::tables<O>(a);
    unsigned bits=lane<Block/32?table.flags[job*(Block/32)+lane]:0;
    if(!__any_sync(full,bits!=0))return;
    const int len=__popc(bits);
    int through=len;
    #pragma unroll
    for(int delta=1;delta<Block/32;delta<<=1) {
        int prior=__shfl_up_sync(full,through,delta);
        if(lane>=delta)through+=prior;
    }
    int before=through-len,total=__shfl_sync(full,through,Block/32-1);
    for(int pos=2*worker;pos<total;pos+=2*Workers) {
        int first=cascade::order_stat(bits,before,pos);
        int second=cascade::order_stat(bits,before,pos+1);
        auto y=wo_lanes::pair_sum<Serial,true,Unroll>(q,table,row,start+first,start+(second<0?first:second));
        if(!lane) {
            a.output[row*N+start+first]=bf16(y.x);
            if(second>=0)a.output[row*N+start+second]=bf16(y.y);
        }
    }
}
template<bool Serial,int Unroll,int Block,int Workers>
__global__ void __launch_bounds__(128,2) settle(Launch a,Views q) {
    visit<Serial,Unroll,Block,Workers>(a,q,blockIdx.x*4+threadIdx.x/32);
}
template<int K,int M,bool Batch>
__device__ __forceinline__ void centre(Launch a,int index,float margin) {
    int groups=(a.n+8*M-1)/(8*M),warp=index*4+threadIdx.x/32;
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
            static_assert(Batch && (M==1 || M==2 || M==4));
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
template<int M>
__global__ void __launch_bounds__(128,1) screen(Launch a,float m) {
    centre<O,M,true>(a,blockIdx.x,m);
}
template<int M,int Unroll,int Block,int Workers>
inline cudaError_t run(Output a,int align,Views q,cudaStream_t stream) {
    const int jobs=(a.n*(D/Block)*Workers+3)/4;
    Launch w{a.wo.fp8,a.x,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D),a.update,a.n};
    coupled::pack_wo<true><<<a.n,128,0,stream>>>(w);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    if constexpr(M==1)coupled::classify<O><<<((a.n+7)/8)*(D/64),128,0,stream>>>(w,128*0x1p-24f);
    else screen<M><<<((a.n+8*M-1)/(8*M))*(D/64),128,0,stream>>>(w,128*0x1p-24f);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    if(align==2)settle<true,Unroll,Block,Workers><<<jobs,128,0,stream>>>(w,q);
    else settle<false,Unroll,Block,Workers><<<jobs,128,0,stream>>>(w,q);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    tier::write_final<<<a.n,128,0,stream>>>(a);
    return cudaGetLastError();
}
} // namespace wo_lanes
