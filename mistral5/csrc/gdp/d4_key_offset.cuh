#pragma once
// A16 owns a distinct WK reduction. Keep the absolute envelope and the
// exact K16 finishing order for WK. Neighboring activation octets reuse
// the same two full E4M3 weight fragments before advancing by K32.
namespace aligned_pair {
using tier::Launch;
using tier::Other;
__global__ void pack_qvg(Launch w){coupled::encode_rows<D,true>(w);}
template<int M>
__global__ void __launch_bounds__(128,1) keys(Launch a,float level) {
    using namespace virtual_key;
    int groups=(a.n+8*M-1)/(8*M),warp=blockIdx.x*4+threadIdx.x/32;
    int t=(warp%groups)*8*M,panel=warp/groups,col=K0+panel*16;
    int lane=threadIdx.x&31,g=lane/4,base=col/16*Columns;
    auto p=q4::setup(a.weights,a.x,D*P,0);
    float4 acc[M][4]={},bounds[M]={};
    #pragma unroll 1
    for(int k=0;k<Columns;++k) {
        auto w=paired::weights(p.l4,base+k);
        if(!t&&w.exceptional)rank_prefix(w.mask,records(a.output,panel*Columns+k));
        Fp8Pair b[M];
        #pragma unroll
        for(int i=0;i<M;++i)b[i]=paired::activation<D>(a.packed,a.n,min(a.n-1,t+i*8+g),k);
        float4 partial[M]={};
        paired::contract<M,D>(partial,w,p.l4.meta+(base+k)*16,b,a.x,a.n,t,k);
        #pragma unroll
        for(int i=0;i<M;++i) {
            auto v=partial[i];
            auto& e=bounds[i];
            e.x+=fabsf(v.x);e.y+=fabsf(v.y);e.z+=fabsf(v.z);e.w+=fabsf(v.w);
            float4 here=acc[i][0];
            mx_append(here,v);
            acc[i][0]=acc[i][1];acc[i][1]=acc[i][2];acc[i][2]=acc[i][3];acc[i][3]=here;
        }
    }
    #pragma unroll
    for(int i=0;i<M;++i) {
        mx_append(acc[i][0],acc[i][1]);mx_append(acc[i][2],acc[i][3]);mx_append(acc[i][0],acc[i][2]);
        auto y=acc[i][0],e=bounds[i];
        int r=t+8*i,row=r+2*(lane&3),c=col+g;
        unsigned even=flag(a,row,c,y.x,y.z,e.x,e.z,level);
        unsigned odd=flag(a,row+1,c,y.y,y.w,e.y,e.w,level);
        if(lane<8 && r+lane<a.n) {
            unsigned b=((lane&1?odd:even)>>(lane>>1))&0x11111111u;
            b=(b|(b>>3))&0x03030303u;b=(b|(b>>6))&0x000f000fu;
            b=(b|(b>>12))&255;
            masks(a.output,r+lane)[panel]=uint8_t(b);
        }
    }
}
using coupled::emit_word;using coupled::tables;
using tier::Launch;
using tier::columns;
using tier::emit;
// Each A tile is decoded once. The independent octets of B share
// that exact native pair and metadata. K32, energy and BF16 decisions
// follow the original four-chain order for every active coordinate.
template<int K,int M,bool Batch>
__global__ void __launch_bounds__(128,1) paired_other(Launch a,float margin) {
    int groups=(a.n+8*M-1)/(8*M),warp=blockIdx.x*4+threadIdx.x/32;
    int t=(warp%groups)*8*M,col=(warp/groups)*16;
    if(col>=K0)col+=V0-K0;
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

} // namespace aligned_pair
namespace aligned_offset {
using tier::Launch;
using tier::Other;
using paired_codes::Views;
// G needs the first XOR exchange on each product. In Q and V it is
// applied only after finishing the native per-lane accumulation.
template<int U>
__device__ __forceinline__ float2 sum(Views q,Launch w,int row,int c0,int c1) {
    const int lane=threadIdx.x&31;
    const auto table=coupled::tables<D>(w);
    const bool gate=c0>=G0;
    float2 sub{};
    #pragma unroll U
    for(int k=0;k<D/32;k+=4) {
        paired_codes::Packet<4> a,b;
        a.read(q.active+c0*D+k*32+lane*4);
        b.read(q.active+c1*D+k*32+lane*4);
        #pragma unroll
        for(int j=0;j<4;++j){
            auto v=paired_codes::product(a.field(j),b.field(j),table,row*D+(k+j)*32,lane);
            sub.x+=v.x;sub.y+=v.y;
            if(gate){
                sub.x+=__shfl_xor_sync(full,v.x,2);
                sub.y+=__shfl_xor_sync(full,v.y,2);
            }
        }
    }
    if(!gate){
        sub.x+=__shfl_xor_sync(full,sub.x,2);
        sub.y+=__shfl_xor_sync(full,sub.y,2);
    }
    #pragma unroll
    for(int shift:{1,16,8,4}) {
        sub.x+=__shfl_xor_sync(full,sub.x,shift);
        sub.y+=__shfl_xor_sync(full,sub.y,shift);
    }
    return sub;
}

template<int U,int Workers>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_key_offset(Input a,Views q) {
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    constexpr int Block=512;
    static_assert(K0%Block==0 && V0%Block==0 && G0%Block==0 && P%Block==0);
    int warp=blockIdx.x*4+threadIdx.x/32;
    const int count=(a.n*(Other/Block)*Workers+3)/4;
    if(blockIdx.x>=count) {
        int id=warp-count*4;
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    int job=warp/Workers,worker=warp%Workers,lane=threadIdx.x&31;
    int row=job/(Other/Block),start=job%(Other/Block)*Block;
    if(start>=K0)start+=V0-K0;
    if(row>=a.n)return;
    Launch w{a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,a.n};
    auto table=coupled::tables<D>(w);
    unsigned bits=lane<Block/32?table.flags[(row*P+start)/32+lane]:0;
    if(!__any_sync(full,bits!=0))return;
    int n=__popc(bits),through=n;
    #pragma unroll
    for(int delta=1;delta<Block/32;delta<<=1) {
        int prior=__shfl_up_sync(full,through,delta);
        if(lane>=delta)through+=prior;
    }
    int before=through-n,total=__shfl_sync(full,through,Block/32-1);
    for(int pos=2*worker;pos<total;pos+=2*Workers) {
        int first=cascade::order_stat(bits,before,pos);
        int second=cascade::order_stat(bits,before,pos+1);
        auto y=sum<U>(q,w,row,start+first,start+(second<0?first:second));
        if(!lane) {
            a.out[row*P+start+first]=bf16(y.x);
            if(second>=0)a.out[row*P+start+second]=bf16(y.y);
        }
    }
}

template<int M,int U,int Workers>
inline cudaError_t run(Input a,Views q,cudaStream_t stream){
    constexpr int Panel=256;
    Launch work{a.qkv.fp8,static_cast<const BF*>(a.reader.normed),a.converted,a.out,a.n};
    tier::prepare_wq<<<a.n,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    aligned_pair::keys<M><<<((a.n+8*M-1)/(8*M))*(virtual_key::Channels/64),128,0,stream>>>(work,128*0x1p-24f);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    // Exact K16 activation digits replace the K32 classification pack.
    virtual_key::codes<<<a.n,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int groups=(virtual_key::Channels/Panel*a.n+3)/4;
    virtual_key::selected<Panel><<<groups,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int gates=((a.n+3)/4)*(Gates/4);
    aligned_pair::pack_qvg<<<a.n,128,0,stream>>>(work);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    aligned_pair::paired_other<D,2,true><<<((a.n+15)/16)*(Other/64),128,0,stream>>>(work,128*0x1p-24f);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int n=(a.n*(Other/512)*Workers+3)/4;
    gdp_fused_in_proj_pack_key_offset<U,Workers><<<n+gates,128,0,stream>>>(a,q);
    return cudaPeekAtLastError();
}
} // namespace aligned_offset
