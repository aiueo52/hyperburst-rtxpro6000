#pragma once
// A lane stores the significand for its native QMMA slot and the exponent
// for its own output. Both signed E4M3 magnitudes lie in [56,64]. Write the
// two offsets as nibbles, preserving the signs. Bits 4..6 of both bytes
// carry a 6-bit exponent offset. The device marks every encoding failure.
namespace paired_codes {
using tier::Launch;
using coupled::Tables;
struct Views { uint16_t* active; };
__device__ __forceinline__ uint2 unwrap(unsigned code) {
    unsigned pair=(code&0x8f8fu)+0x3838u;
    unsigned e=64+((code>>4)&7)+((code>>9)&56);
    return {__byte_perm(pair,0,0x1100u),e};
}
template<int S>
__host__ __device__ constexpr int slot(int i) {
    return i/(S*32)*(S*32)+(i&31)*S+((i/32)%S);
}
template<int S>
__global__ void fill(Hbm5Fp8W w,Views out,unsigned* failures) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    const int c=i/D,k=(i%D)/32,p=lane&3,g=lane/4;
    auto m=q4::setup(w,nullptr,D*P,0).l4;
    auto v=tier::digits(m,c/16*(D/32)+k,c&15,lane);
    const int b=p^(g>>1);
    const unsigned native=coupled::quartet(v,0x4400u+b*0x1111u);
    unsigned pair=__byte_perm(native,0,0x4420u);
    unsigned e=v.e, packed=(pair-0x3838u)|((e&7u)<<4)|((e&56u)<<9);
    uint2 z=unwrap(packed);
    if (z.x!=native || z.y!=e || packed>65535) atomicAdd(failures,1u);
    out.active[slot<S>(i)]=uint16_t(packed);
}
template<int S>
struct Packet {
    unsigned word[(S+1)/2];
    __device__ __forceinline__ void read(const uint16_t* base) {
        if constexpr(S==1)word[0]=*base;
        if constexpr(S==2)word[0]=*reinterpret_cast<const unsigned*>(base);
        if constexpr(S==4){
            auto w=*reinterpret_cast<const uint2*>(base);
            word[0]=w.x;word[1]=w.y;
        }
        if constexpr(S==8){
            auto w=*reinterpret_cast<const uint4*>(base);
            word[0]=w.x;word[1]=w.y;word[2]=w.z;word[3]=w.w;
        }
    }
    __device__ __forceinline__ uint2 field(int j)const {
        return unwrap(word[j>>1]>>(16*(j&1)));
    }
};
__device__ __forceinline__ float2 product(uint2 a0,uint2 a1, Tables table,int at,int lane) {
    const int g=lane>>2,p=lane&3;
    unsigned pair=table.code[at+lane],e=table.exp[at+lane];
    unsigned d=pair?pair*0x00010001u+0xe0000020u:0;
    bool highB=(g&1)^int((g>>1)!=0&&(p==0||p==(g>>1)));
    BFrag b{highB?0:d,highB?d:0,127};
    bool highA=(g&1)^int(p==(g>>1));
    AFrag a{highA?0:a0.x,highA?0:a1.x,highA?a0.x:0,highA?a1.x:0,123};
    float4 val{};
    mx_mma<false>(val,a,b);
    bool odd=coupled::odd_column(g,p);
    return {coupled::scale(odd?val.y:val.x,a0.y,e),coupled::scale(odd?val.w:val.z,a1.y,e)};
}
template<bool Serial,int S,int U>
__device__ __forceinline__ float2 pair_sum(Views q,Tables table,int row,int c0,int c1) {
    const int lane=threadIdx.x&31;
    const int span=Serial?(c0>=K0&&c0<V0?8:16):D/32;
    static_assert((S==1 || S==2 || S==4 || S==8) && (D/32)%(S*U)==0);
    float2 all{},sub{};
    #pragma unroll U
    for(int k=0;k<D/32;k+=S) {
        Packet<S> a,b;
        a.read(q.active+c0*D+k*32+lane*S);
        b.read(q.active+c1*D+k*32+lane*S);
        #pragma unroll
        for(int j=0;j<S;++j) {
            auto v=product(a.field(j),b.field(j),table,row*D+(k+j)*32,lane);
            sub.x+=v.x;sub.y+=v.y;
            if constexpr(Serial) {
                sub.x+=__shfl_xor_sync(full,v.x,2);
                sub.y+=__shfl_xor_sync(full,v.y,2);
                if (((k+j+1)&(span-1))==0) {
                    all.x+=sub.x;all.y+=sub.y;sub={};
                }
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
template<bool Serial,int Spacing,int Unroll,int Block,int Workers>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_offset(Input a,Views q) {
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    constexpr int N=P;
    static_assert(N%Block==0 && K0%Block==0 && V0%Block==0 && Block<=1024 && Block%32==0);
    const int count=(a.n*(P/Block)*Workers+3)/4;
    const int warp=blockIdx.x*4+threadIdx.x/32;
    if(blockIdx.x>=count){
        int id=warp-count*4;
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    const int lane=threadIdx.x&31,job=warp/Workers,worker=warp%Workers;
    const int row=job/(N/Block),start=(job%(N/Block))*Block;
    if(row>=a.n)return;
    auto table=coupled::tables<D>({a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,a.n});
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
        auto y=pair_sum<Serial,Spacing,Unroll>(q,table,row,start+first,start+(second<0?first:second));
        if(!lane) {
            a.out[row*N+start+first]=bf16(y.x);
            if(second>=0)a.out[row*N+start+second]=bf16(y.y);
        }
    }
}
template<int Spacing,int Unroll,int Block,int Workers>
inline cudaError_t run(Input a,int align,Views q,cudaStream_t s) {
    Launch w{a.qkv.fp8,static_cast<const BF*>(a.reader.normed),a.converted,a.out,a.n};
    cascade::pack_wq<<<a.n,128,0,s>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    cascade::panel<D,2,true><<<((a.n+15)/16)*(P/64),128,0,s>>>(w,128*0x1p-24f);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int count=(a.n*(P/Block)*Workers+3)/4+((a.n+3)/4)*(Gates/4);
    if(align==2)gdp_fused_in_proj_pack_offset<true,Spacing,Unroll,Block,Workers><<<count,128,0,s>>>(a,q);
    else gdp_fused_in_proj_pack_offset<false,Spacing,Unroll,Block,Workers><<<count,128,0,s>>>(a,q);
    return cudaPeekAtLastError();
}
} // namespace paired_codes
