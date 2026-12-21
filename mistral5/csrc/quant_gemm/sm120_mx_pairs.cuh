#pragma once
// A marked pair contains channels (16j+g,16j+g+8) from the same token.
// The next warp gathers eight independent marked pairs from any tiles.
// Only the operand-A addresses change. The query, stripe assignment,
// native QMMA terms and final reduction order are unchanged.
namespace hbm5::mxgather {
template<int K,int Width,int Unroll,class Call>
__device__ __forceinline__ float2 ordered(Call a,int row,int pair_index) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned mask=0xffu<<(8*(g&3));
    const unsigned lo=p==g/4 ? mask:0,hi=p==2+g/4 ? mask:0;
    int tile=pair_index>>3,from=pair_index&7;
    const auto* d=reinterpret_cast<const uint4*>(a.w.data)+tile*K+from*4+p;
    const auto* scale=reinterpret_cast<const unsigned*>(a.w.scale)+tile*(K/8)+2*from+(p&1);
    const auto* b=a.x.data+row*K;
    const auto* sx=reinterpret_cast<const unsigned*>(a.x.scale)+row*(K/128);
    float4 acc[Width/8]={};
    #pragma unroll Unroll
    for(int j=0;j<K/128;++j) {
        unsigned sa=scale[j*16],sb=sx[j];
        const auto* base=d+j*128;
        const auto* y=b+j*128;
        tiles::narrow_k<0,Width>(acc,base,y,lo,hi,sa,sb);
        tiles::narrow_k<1,Width>(acc,base,y,lo,hi,sa,sb);
        tiles::narrow_k<2,Width>(acc,base,y,lo,hi,sa,sb);
        tiles::narrow_k<3,Width>(acc,base,y,lo,hi,sa,sb);
    }
    if constexpr(Width==32){mx_append(acc[0],acc[2]);mx_append(acc[1],acc[3]);}
    mx_append(acc[0],acc[1]);
    return mx8_fold(acc[0]);
}
__device__ __forceinline__ int col(int index){return (index/8)*16+(index&7);}
template<int K,int Width,int Span,int Unroll,bool Flip,class Call>
__device__ __forceinline__ void gather(Call a,int job) {
    const int count=a.cols/2, stripes=(count+Span-1)/Span;
    if(job>=a.rows*stripes)return;
    const int row=Flip?job%a.rows:job/stripes;
    const int offset=(Flip?job/a.rows:job%stripes)*Span;
    const int lane=threadIdx.x&31,g=lane/4;
    auto* out=static_cast<bf*>(a.y)+row*a.cols;
    static_assert(Span%32==0);
    unsigned bits[Span/32];
    int total=0;
    #pragma unroll
    for(int i=0;i<Span/32;++i) {
        int ix=offset+32*i+lane;
        unsigned m=__ballot_sync(full,ix<count && __bfloat16_as_ushort(out[col(ix)])==0x7fc1);
        bits[i]=m;
        total+=__popc(m);
    }
    while(total>0) {
        int start=0,index=0;
        #pragma unroll
        for(int i=0;i<Span/32;++i){
            auto b=bits[i];int n=__popc(b);
            auto x=b;
            #pragma unroll
            for(int t=0;t<7;++t)if(t+start<g)x&=x-1;
            if(g>=start && g<start+n)index=offset+32*i+__ffs(x)-1;
            if(n+start<=8)b=0;
            else {
                #pragma unroll
                for(int t=0;t<8;++t)if(start+t<8)b&=b-1;
            }
            bits[i]=b;start+=n;
        }
        const auto pair=ordered<K,Width,Unroll>(a,row,index);
        if(g<total && !(lane&3)) {
            auto* y=out+col(index);
            y[0]=bf16(pair.x);y[8]=bf16(pair.y);
        }
        total-=8;
    }
}
} // namespace hbm5::mxgather
