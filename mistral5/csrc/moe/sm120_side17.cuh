#pragma once
// T128..256 shared W2. These entry points keep the expert projection
// unchanged. Match the per-channel marker producer to sum_packed<true>.
namespace side17 {
using shared_output::Call;
// A marked BF16 channel uses all sixteen K stripes of a native 16x8
// fragment. MMA rows g and g+8 contain the two stripe halves of one
// channel. The corresponding weight scale is identical in those rows.
template<int Byte>
__device__ __forceinline__ void step(float4& acc,const uint4* data,const uint8_t* x,
                                    bool high,unsigned mask,unsigned sw,unsigned sx) {
    const int p=threadIdx.x&3;
    const uint4 q=data[Byte*32];
    const auto a=high?q.y:q.x,b=high?q.w:q.z;
    const uint4 w{p<2?a:0u,p<2?0u:a,p<2?b:0u,p<2?0u:b};
    const unsigned u=word(x+Byte*32+p*4)&mask,v=word(x+Byte*32+p*4+16)&mask;
    // For shared W2, each FP8 term is a separate
    // K contribution. Preserve the order and FP32 addition after each.
    columns::partial<Byte>(acc,w,u,0,sw,sx);
    columns::partial<Byte>(acc,w,0,v,sw,sx);
}
__device__ __forceinline__ float precise(Call a,int row,int index) {
    constexpr int k=hidden_dim;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const bool high=index&8;
    const int tile=index/16,from=index&7;
    const auto* data=reinterpret_cast<const uint4*>(a.w.data)+tile*k+from*4+p;
    const auto* exp=reinterpret_cast<const unsigned*>(a.w.scale)+tile*(k/8)+2*from+high;
    const auto* x=a.x.data+row*k;
    const auto* sx=reinterpret_cast<const unsigned*>(a.x.scale)+row*(k/128);
    const unsigned mask=(p&1)==(g>>2)?255u<<(8*(g&3)):0u;
    float4 acc{};
    #pragma unroll 1
    for(int j=0;j<k/128;++j) {
        const unsigned ew=exp[j*16],ex=sx[j];
        const auto* w=data+j*128;
        const auto* b=x+j*128;
        step<0>(acc,w,b,high,mask,ew,ex);
        step<1>(acc,w,b,high,mask,ew,ex);
        step<2>(acc,w,b,high,mask,ew,ex);
        step<3>(acc,w,b,high,mask,ew,ex);
    }
    float u=__fadd_rn(acc.x,acc.z),v=__fadd_rn(acc.y,acc.w);
    #pragma unroll
    for(int d=2;d;d>>=1) {
        u=__fadd_rn(u,__shfl_xor_sync(full,u,d,4));
        v=__fadd_rn(v,__shfl_xor_sync(full,v,d,4));
    }
    return __fadd_rn(u,v);
}
union Reuse {float4 moments[192];uint16_t todo[6][256];};
template<bool Single>
__device__ __forceinline__ void selected(Call a,int job,uint16_t* list) {
    static_assert(Single);
    constexpr int span=256,parts=width/256;
    const int row=job/parts,offset=(job%parts)*span;
    if(row>=a.rows)return;
    auto* out=static_cast<bf*>(a.y)+row*width;
    const int lane=threadIdx.x&31,g=lane/4;
    const unsigned prior=(1u<<lane)-1u;
    int total=0;
    #pragma unroll
    for(int j=0;j<span/32;++j) {
        const int c=offset+32*j+lane;
        const int ix=c;
        const bool take=__bfloat16_as_ushort(out[ix])==0x7fc1;
        const unsigned flags=__ballot_sync(full,take);
        if(take)list[total+__popc(flags&prior)]=uint16_t(c);
        total+=__popc(flags);
    }
    __syncwarp();
    for(int k=0;k<total;k+=8) {
        const int pos=k+g,index=list[min(pos,total-1)];
        const float v=precise(a,row,index);
        if(pos<total && !(lane&3))out[index]=bf16(v);
    }
}
template<bool Single>
__global__ void sum_packed(const bf* projected,const float* weights,const bf* norm,
                             bf* normalized,bf* weighted,EarlyProjection op) {
    __shared__ Reuse store;
    const int row=blockIdx.x;
    if(row<op.rows) {
        using namespace norm17;
        constexpr int cols=latent_dim/4;
        const int t=threadIdx.x,lane=t&31;
        const RmsVec4 first=norm17::reduce(reinterpret_cast<const RmsVec4*>(projected),weights,row,t);
        if(weighted)reinterpret_cast<RmsVec4*>(weighted)[row*cols+t]=first;
        auto* q=store.moments;
        q[t]=square(first);
        __syncthreads();
        const auto x=join(q[lane],q[lane+128]),y=join(q[lane+32],q[lane+160]);
        const float lo=__fadd_rn(fold(x),fold(q[lane+64]));
        const float hi=__fadd_rn(fold(y),fold(q[lane+96]));
        const float scale=factor(__fadd_rn(lo,hi));
        reinterpret_cast<RmsVec4*>(normalized)[row*cols+t]=
            apply(first,reinterpret_cast<const RmsVec4*>(norm)[t],scale);
    } else {
        const int warp=threadIdx.x/32;
        selected<Single>(shared_output::argument(op),(row-op.rows)*6+warp,store.todo[warp]);
    }
}
inline int blocks(int rows) {
    static_assert(width%256==0);
    return rows+(rows*(width/256)+5)/6;
}
} // namespace side17
