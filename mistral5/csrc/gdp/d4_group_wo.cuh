#pragma once
namespace coupled {
using tier::Launch;
using tier::columns;
using tier::digits;
using tier::Digits;
using d4::L4Weight;
struct Tables {
    unsigned* flags;
    uint16_t* code;
    uint8_t* exp;
};
template<int K>
__host__ __device__ constexpr int mask_count(int n) {
    return n*(columns<K>/32);
}
template<int K>
__host__ __device__ inline Tables tables(Launch a) {
    auto flags=reinterpret_cast<unsigned*>(a.packed+size_t(a.n)*(2*K+K/32));
    auto code=reinterpret_cast<uint16_t*>(flags+mask_count<K>(a.n));
    auto exp=reinterpret_cast<uint8_t*>(code+size_t(a.n)*K);
    return {flags,code,exp};
}
template<int K>
constexpr bool bounded() {
    for(int n=4;n<=512;++n) {
        int bytes=n*(5*K+K/32)+mask_count<K>(n)*4;
        if(bytes>n*(K==D?6*D:2*(P-2*D))) return false;
    }
    return true;
}
static_assert(bounded<D>() && bounded<O>());
// The eight A patterns are odd 4-bit masks. Each picks one FP8 quartet
// slot per position i=0..3 (slot i or i+4). B uses the eight even masks,
// with adjacent B columns complementary. Exactly one column in each
// adjacent pair has one common slot with this A row. Its product is
// K=g+8*p, in the same lane as the direct K32 reduction. The other
// column has three common slots and is deliberately never consumed.
__device__ __forceinline__ int odd_column(int g,int p) {
    const int u=g>>1;
    return (g&1)^int(!p || !u || p==u);
}
__device__ __forceinline__ int token_addr(int pos) {
    int g=pos&7,p=(pos>>3)&3;
    return 4*(2*p+odd_column(g,p))+(p^(g>>1));
}
__device__ __forceinline__ unsigned quartet(Digits w,unsigned perm) {
    unsigned n=__byte_perm(w.lo,w.lo>>4,0x5140u)&0x0f0f0f0fu;
    auto v=d4::l4_digits<true>((w.hi&0x87878787u)|0x38383838u,n,0);
    return __byte_perm(v.x,v.y,perm);
}
__device__ __forceinline__ float scale(float v,int e,int x) {
    int y=e+x-127;
    if (y>0&&y<255) return __fmul_rn(v,__uint_as_float(unsigned(y)<<23));
    return __fmul_rn(__fmul_rn(v,__uint_as_float(unsigned(e)<<23)),__uint_as_float(unsigned(x)<<23));
}
__device__ __forceinline__ float2 jointly(L4Weight w,int ta,int tb,int r0,int r1,
                                          Tables table,int at,int lane) {
    int g=lane/4,p=lane&3;
    auto a0=digits(w,ta,r0,lane);
    auto a1=digits(w,tb,r1,lane);
    unsigned pair=table.code[at+lane],e=table.exp[at+lane];
    unsigned d=pair?pair*0x00010001u+0xe0000020u:0;
    bool highB=(g&1)^int((g>>1)!=0&&(p==0||p==(g>>1)));
    BFrag b{highB?0:d,highB?d:0,127};
    unsigned perm=0x4400u+unsigned(p^(g>>1))*0x1111u;
    bool highA=(g&1)^int(p==(g>>1));
    unsigned x=quartet(a0,perm),y=quartet(a1,perm);
    AFrag a{highA?0:x,highA?0:y,highA?x:0,highA?y:0,123};
    float4 out{};
    mx_mma<false>(out,a,b);
    bool odd=odd_column(g,p);
    return {scale(odd?out.y:out.x,a0.e,e),scale(odd?out.w:out.z,a1.e,e)};
}
template<int K,bool Serial>
__device__ __forceinline__ float2 pair_sum(L4Weight w,Tables table,int row,int c0,int c1) {
    const int lane=threadIdx.x&31;
    const int span=Serial ? (K==D && c0>=K0 && c0<V0?8:16):K/32;
    const int ta=c0/16*(K/32),tb=c1/16*(K/32);
    float2 all{},sub{};
    #pragma unroll 1
    for(int k=0;k<K/32;++k) {
        auto v=jointly(w,ta+k,tb+k,c0&15,c1&15,table,row*K+k*32,lane);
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
    } else {
        #pragma unroll
        for(int shift:{2,1,16,8,4}) {
            sub.x+=__shfl_xor_sync(full,sub.x,shift);
            sub.y+=__shfl_xor_sync(full,sub.y,shift);
        }
        return sub;
    }
}
__device__ __forceinline__ int pop(unsigned& bits,unsigned& active,int lane) {
    if(!active)return -1;
    int index=__ffs(active)-1;
    int col=index*32+__ffs(__shfl_sync(full,bits,index))-1;
    if(lane==index)bits&=bits-1;
    active=__ballot_sync(full,bits!=0);
    return col;
}
template<int K,bool Serial,int Block>
__device__ __forceinline__ void group(Launch a,int cta) {
    constexpr int N=columns<K>;
    static_assert(N%Block==0 && K0%Block==0 && V0%Block==0);
    const int lane=threadIdx.x&31,job=cta*4+threadIdx.x/32;
    const int row=job/(N/Block),start=(job%(N/Block))*Block;
    if(row>=a.n)return;
    Tables table=tables<K>(a);
    auto w=q4::setup(a.weights,a.x,K*N,0).l4;
    unsigned bits=lane<Block/32?table.flags[job*(Block/32)+lane]:0;
    unsigned active=__ballot_sync(full,bits!=0);
    while(active) {
        int first=pop(bits,active,lane),second=pop(bits,active,lane);
        auto y=pair_sum<K,Serial>(w,table,row,start+first,start+(second<0?first:second));
        if(!lane) {
            a.output[row*N+start+first]=bf16(y.x);
            if(second>=0)a.output[row*N+start+second]=bf16(y.y);
        }
    }
}
template<bool Serial,int Block>
__global__ void __launch_bounds__(128) settle_wo(Launch a) {
    group<O,Serial,Block>(a,blockIdx.x);
}

template<int K,bool Encode>
__device__ __forceinline__ void encode_rows(Launch a) {
    const int row=blockIdx.x;
    auto dst=tables<K>(a);
    #pragma unroll 1
    for(int col=4*threadIdx.x;col<K;col+=512) {
        auto raw=reinterpret_cast<const RmsVec4*>(a.x+row*K+col)[0];
        float x[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            x[j]=f32(raw.x[j]);
            if constexpr(Encode) {
                unsigned r=__bfloat16_as_ushort(raw.x[j]),e=(r>>7)&255;
                int pos=col+j,base=row*K+(pos&~31);
                // Select B[g,p] directly at the lane loading the quartet.
                // Its output exponent uses a separate g+8p permutation.
                int token=token_addr(pos);
                int source=4*(pos&7)+((pos>>3)&3);
                dst.code[base+token]=e?d4::activation(r):0;
                dst.exp[base+source]=uint8_t(e);
            }
        }
        paired::pack_x<K>(x,a.packed,a.n,row,col);
    }
}
template<bool Encode>
__global__ void pack_wo(Launch a) {
    encode_rows<O,Encode>(a);
}
template<int K>
__device__ __forceinline__ unsigned emit_word(Launch a,int t,int c,float v,float e,float margin) {
    const int lane=threadIdx.x&31;
    int r=t+2*(lane&3),col=c+lane/4;
    bool selected=r<a.n && (!isfinite(v)||!isfinite(e)||tier::clearance(v)<=margin*sqrtf(e));
    if (r<a.n&&!selected) a.output[r*columns<K>+col]=bf16(v);
    return __ballot_sync(full,selected);
}
template<int K>
__global__ void __launch_bounds__(128,2) classify(Launch a,float margin) {
    int groups=(a.n+7)/8,j=blockIdx.x*4+threadIdx.x/32;
    int t=(j%groups)*8,col=(j/groups)*16;
    float4 energy{};
    float4 v=tier::centres<K,4>(a,t,col,energy);
    uint4 mask{emit_word<K>(a,t,col,v.x,energy.x,margin),emit_word<K>(a,t,col+8,v.z,energy.z,margin),
               emit_word<K>(a,t+1,col,v.y,energy.y,margin),emit_word<K>(a,t+1,col+8,v.w,energy.w,margin)};
    int lane=threadIdx.x&31;
    if(lane<8 && t+lane<a.n) {
        unsigned lo=((lane&1?mask.z:mask.x)>>(lane/2))&0x11111111u;
        unsigned hi=((lane&1?mask.w:mask.y)>>(lane/2))&0x11111111u;
        lo=(lo|(lo>>3))&0x03030303u;hi=(hi|(hi>>3))&0x03030303u;
        lo=(lo|(lo>>6))&0x000f000fu;hi=(hi|(hi>>6))&0x000f000fu;
        lo=(lo|(lo>>12))&255;hi=(hi|(hi>>12))&255;
        auto rowmask=reinterpret_cast<uint16_t*>(tables<K>(a).flags);
        rowmask[(t+lane)*(columns<K>/16)+col/16]=lo|(hi<<8);
    }
}
} // namespace coupled
