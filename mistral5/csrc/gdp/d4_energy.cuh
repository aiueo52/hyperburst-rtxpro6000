#pragma once
namespace paired {
using q4d::L4Tile;
using q4d::weights;
using q4d::activation;
using q4d::select;
// Transpose each K32 activation onto the D4 weight order. Lanes (g,p)
// own K positions 8u + 2p and 8u + 2p+1 in their respective B words.
// Exact two-digit pairs cover all normal E4M3 exponents. The remaining
// tiny activations have zero high and low digits here. Each is consumed
// once from its original BF16 input by the masked supplemental terms.
template<int Width>
__device__ __forceinline__ void pack_x(const float* x,uint8_t* dst,int n,int t,int col) {
    float peak=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    #pragma unroll
    for (int delta=4;delta;delta>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,delta,8));
    const unsigned e=max(20u,__float_as_uint(peak)>>23);
    const unsigned off=(col/32)*n+t;
    if (!(col&31)) dst[size_t(2)*Width*n+off]=e-7;
    #pragma unroll
    for (int i=0;i<4;++i) {
        const unsigned raw=__float_as_uint(x[i])>>16;
        const unsigned d=e-((raw>>7)&255u);
        const bool tiny=d>=14;
        const unsigned m=raw&127u;
        const unsigned h=((raw>>8)&128u)|((tiny?0u:14-d)<<3)|(m>>4);
        uint2 v=d4::l4_digits<true>(h,m&15,0);
        if (tiny) v=make_uint2(0,0);
        const int c=col+i;
        const unsigned at=off*64+((c>>1)&3)*16+(c&1)*4+((c>>3)&3);
        dst[at]=v.x;
        dst[at+8]=v.y;
    }
}
template<int M>
__device__ __forceinline__ void products(float4 (&sum)[M],AFrag h,AFrag l,const Fp8Pair (&x)[M]) {
    // Keep the leading dot and three lower-order terms independent.
    // Each native product executes once. FP32 adds combine the K32
    // terms and then advance the running sum by one complete block.
    #pragma unroll
    for (int i=0;i<M;++i) {
        float4 lead{},lower{};
        mx_mma<false>(lead,h,x[i].hi);
        mx_mma<false>(lower,h,x[i].lo);
        mx_mma<false>(lower,l,x[i].hi);
        mx_mma<false>(lower,l,x[i].lo);
        mx_append(lead,lower);
        mx_append(sum[i],lead);
    }
}
template<int M>
__device__ __forceinline__ void accumulate(float4 (&sum)[M],L4Tile a,
                                           const uint8_t* tail,const Fp8Pair (&x)[M]) {
    if (!a.exceptional) {
        products(sum,a.hi,a.lo,x);
        return;
    }
    products(sum,select<true>(a.hi,a.mask),select<true>(a.lo,a.mask),x);
    unsigned local=a.mask;
    unsigned rank=0;
    #pragma unroll 1
    for (unsigned active=__ballot_sync(full,local!=0);active;active=__ballot_sync(full,local!=0)) {
        const unsigned lane=__ffs(active)-1;
        const unsigned bit=(threadIdx.x&31)==lane ? (local&-local):0;
        local^=bit;
        const unsigned record=reinterpret_cast<const uint16_t*>(tail)[rank++];
        const unsigned shift=1+(((record>>4)&15)|((record>>8)&240u));
        products(sum,select<false>(a.hi,bit,shift),select<false>(a.lo,bit,shift),x);
    }
}
// A zero high byte marks a coordinate omitted from the dense plane.
// Nonzero high digits always have an E4M3 exponent of one or greater.
// Redistribute only the omitted coordinates. At most one coordinate
// per B column is live at a time, with its own UE8M0 exponent. All
// high, cross and low products remain native E4M3 instructions.
__device__ __forceinline__ void supplement(float4& total,L4Tile a,const uint8_t* tail,
                                           Fp8Pair v,const BF* x) {
    const unsigned lane=threadIdx.x&31, part=lane&3;
    unsigned local=(d4::l4_tiny(v.hi.lo)>>7)|(d4::l4_tiny(v.hi.hi)>>6);
    #pragma unroll 1
    for (unsigned active=__ballot_sync(full,local!=0);active;active=__ballot_sync(full,local!=0)) {
        const unsigned row=active&(15u<<(lane&~3u));
        const unsigned source=row ? __ffs(row)-1:lane;
        const unsigned bit=lane==source ? (local&-local):0u;
        local^=bit;
        unsigned high=0,low=0,e=127;
        if (bit) {
            const int pos=__ffs(bit)-1;
            const unsigned raw=__bfloat16_as_ushort(x[part*2+pos]);
            const unsigned exp=(raw>>7)&255u, s=(raw>>8)&128, m=raw&127;
            if (exp) {
                e=max(12u,exp);
                const auto pair=d4::l4_digits<true>(s|((14+exp-e)<<3)|(m>>4),m&15,0);
                high=pair.x&255;low=pair.y&255;
            } else {
                // BF16 subnormals have magnitude m * 2^-133. Codes
                // 0..15 on both E4M3 planes are integer units of 2^-9.
                high=s|(m>>4);low=s|(m&15);e=14;
            }
            high<<=pos&24;low<<=pos&24;
        }
        e=__shfl_sync(full,e,source);
        const bool first=(bit&0x01010101u)!=0;
        Fp8Pair b[1]={{{first?high:0,first?0:high,e-7},
                       {first?low:0,first?0:low,e-11}}};
        float4 extra[1]={};
        accumulate(extra,a,tail,b);
        mx_append(total,extra[0]);
    }
}
template<int M,int Width>
__device__ __forceinline__ void contract(float4 (&out)[M],L4Tile a,const uint8_t* tail,
                                         const Fp8Pair (&v)[M],const BF* x,int n,int t,int k) {
    accumulate(out,a,tail,v);
    const int g=(threadIdx.x&31)/4;
    #pragma unroll
    for (int i=0;i<M;++i) {
        int row=min(n-1,t+g+i*8);
        supplement(out[i],a,tail,v[i],x+row*Width+k*32);
    }
}

} // namespace paired
