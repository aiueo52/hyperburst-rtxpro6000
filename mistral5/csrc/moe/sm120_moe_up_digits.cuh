#pragma once
// Include inside hbm5. The up-projection uses exactly the production
// 16x32 E4M3 blocks with a four-bit signed correction. Meta is a byte
// per row, with independent exponent and exceptional shift nibbles.
namespace highup {
using BF=bf;
using moe4::L4Tile;
using moe4::L4Weight;
constexpr int Kdim=768, Ndim=3072;
template<int Width>
__device__ __forceinline__ Fp8Pair activation(const uint8_t* x,int n,int t,int k) {
    const unsigned off=k*n+t;
    const uint4 v=reinterpret_cast<const uint4*>(x)[off*4+(threadIdx.x&3)];
    const unsigned e=x[size_t(2)*Width*n+off];
    return {{v.x,v.y,e},{v.z,v.w,e-4}};
}
__device__ __forceinline__ L4Tile weights(L4Weight w,int index) {
    const int lane=threadIdx.x&31;
    const uint4 h=w.hi[index*32+lane];
    const uint2 n=w.lo[index*32+lane];
    const unsigned e=(w.meta[index*16+2*(lane/4)+(lane&1)]&15)+105;
    const unsigned a=moe4::l4_tiny(h.x), b=moe4::l4_tiny(h.y), c=moe4::l4_tiny(h.z), d=moe4::l4_tiny(h.w);
    const unsigned bitmap=(a>>7)|(b>>6)|(c>>5)|(d>>4);
    const auto x=moe4::l4_digits<true>(h.x,__byte_perm(n.x,n.x>>4,0x5140)&0x0f0f0f0fu,a);
    const auto y=moe4::l4_digits<true>(h.y,__byte_perm(n.x,n.x>>4,0x7362)&0x0f0f0f0fu,b);
    const auto z=moe4::l4_digits<true>(h.z,__byte_perm(n.y,n.y>>4,0x5140)&0x0f0f0f0fu,c);
    const auto q=moe4::l4_digits<true>(h.w,__byte_perm(n.y,n.y>>4,0x7362)&0x0f0f0f0fu,d);
    return {{x.x,y.x,z.x,q.x,e},{x.y,y.y,z.y,q.y,e-4},bitmap,0,bool(__any_sync(full,bitmap!=0))};
}
// Retain the selected whole bytes of both E4M3 planes. A common
// exponent encompasses the main plane. Each exceptional weight has
// its own exponent and contributes exactly once through a masked QMMA.
template<bool Invert>
__device__ __forceinline__ AFrag select(AFrag a,unsigned mask,unsigned shift=0) {
    const unsigned v=Invert ? ~mask:mask;
    const unsigned x=(v&0x01010101u)*255u;
    const unsigned y=((v>>1)&0x01010101u)*255u;
    const unsigned z=((v>>2)&0x01010101u)*255u;
    const unsigned w=((v>>3)&0x01010101u)*255u;
    return {a.lo0&x,a.lo1&y,a.hi0&z,a.hi1&w,a.scale-shift};
}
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
        uint2 v=moe4::l4_digits<true>(h,m&15,0);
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
        const unsigned record=tail[rank++];
        const unsigned shift=1+(record>>4);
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
    unsigned local=(moe4::l4_tiny(v.hi.lo)>>7)|(moe4::l4_tiny(v.hi.hi)>>6);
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
                const auto pair=moe4::l4_digits<true>(s|((14+exp-e)<<3)|(m>>4),m&15,0);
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

// For the original 16x32 D4 block, four adjacent bytes at fixed (g,r)
// carry logical K = g+8p, p=0,1,2,3. Use this permutation throughout.
// Neither tier needs a second copy of any coefficient.
struct Digits { unsigned hi,lo; int e; };
__device__ __forceinline__ Digits digits(L4Weight m,int tile,int r,int lane) {
    const unsigned g=lane/4,p=lane&3;
    const unsigned source=(r&7)*4+(g>>1);
    const unsigned reg=(r>>3)+2*(g&1);
    const unsigned word=(tile*32+source)*4+reg;
    unsigned h=reinterpret_cast<const unsigned*>(m.hi)[word];
    unsigned n=reinterpret_cast<const uint16_t*>(m.lo)[word];
    const auto* records=m.meta+tile*16;
    unsigned e=98+(records[(r&7)*2+(r>>3)]&15);
    const unsigned exponent=(h>>(8*p+3))&15;
    if (__any_sync(full,!exponent)) {
        // The rare exponents are ranked by original tile lane, then
        // byte position, then register. Recover just this tile on demand.
        const auto v=m.hi[tile*32+lane];
        const unsigned bits=(moe4::l4_tiny(v.x)>>7)|(moe4::l4_tiny(v.y)>>6)|
                            (moe4::l4_tiny(v.z)>>5)|(moe4::l4_tiny(v.w)>>4);
        const unsigned count=__popc(bits);
        unsigned inclusive=count;
        #pragma unroll
        for (int step=1;step<32;step<<=1) {
            const unsigned prior=__shfl_up_sync(full,inclusive,step);
            if (lane>=step) inclusive+=prior;
        }
        const unsigned mask=__shfl_sync(full,bits,source);
        const unsigned prefix=__shfl_sync(full,inclusive-count,source);
        if (!exponent) {
            const unsigned bit=1u<<(p*8+reg);
            const int index=prefix+__popc(mask&(bit-1));
            const unsigned record=records[index];
            e-=record>>4;
        }
    }
    return {h,n,int(e+exponent)};
}
// B(v) and A(v) have exactly one common active quartet at each chosen
// C[g+8*(p&1),2*p+(g&1)]. One native E4M3 block-scaled instruction
// produces all 32 independent BF16-significand products in this warp.
__device__ __forceinline__ float term(L4Weight w,int tile,int row,const BF* x,int lane) {
    const int g=lane>>2,p=lane&3;
    const Digits m=digits(w,tile,row,lane);
    const unsigned raw=__bfloat16_as_ushort(x[g+8*p]),exp=(raw>>7)&255;
    unsigned d=exp ? moe4::activation_quartet(raw):0;
    d=__shfl_sync(full,d,8*p+4*(g&1)+(g>>1));
    BFrag b{g<4?d:0,g>=4?d:0,127};
    unsigned n=__byte_perm(m.lo,m.lo>>4,0x5140u)&0x0f0f0f0fu;
    auto v=moe4::l4_digits<true>((m.hi&0x87878787u)|0x38383838u,n,0);
    const bool supply=p==(g>>1);
    unsigned high=supply?v.x:0,low=supply?v.y:0;
    AFrag a{__byte_perm(high,low,0x4400u),__byte_perm(high,low,0x5511u),
            __byte_perm(high,low,0x6622u),__byte_perm(high,low,0x7733u),123};
    float4 products{};
    mx_mma<false>(products,a,b);
    float first=(g&1)?products.y:products.x,second=(g&1)?products.w:products.z;
    float result=(p&1)?second:first;
    const int e=m.e+int(exp)-127;
    if (e>0 && e<255) return __fmul_rn(result,__uint_as_float(unsigned(e)<<23));
    return __fmul_rn(__fmul_rn(result,__uint_as_float(unsigned(m.e)<<23)),__uint_as_float(exp<<23));
}
template<int K,bool Serial>
__device__ __forceinline__ float resolve(L4Weight w,const BF* x,int col) {
    const int lane=threadIdx.x&31;
    // The serial schedule folds its first 16 K32 panels, then
    // the remaining eight. Pairing adjacent octets precedes each fold.
    const int initial=col/16*(K/32);
    float sum=0.f;
    float part=0.f;
    #pragma unroll 1
    for (int k=0;k<K/32;++k) {
        float v=term(w,initial+k,col&15,x+k*32,lane);
        part+=v;
        if constexpr (Serial) {
            part+=__shfl_xor_sync(full,v,2);
            if (k==15 || k+1==K/32) {
                sum+=part;
                part=0.f;
            }
        }
    }
    if constexpr (!Serial) sum=part;
    if constexpr (Serial) {
        float t=0.f;
        #pragma unroll
        for (int j=0;j<16;++j) t+=__shfl_sync(full,sum,(j&7)*4+j/8);
        return t;
    }
    // The physical lane bits for K masks 16,8,4,2,1 are 2,1,16,8,4.
    sum+=__shfl_xor_sync(full,sum,2);
    sum+=__shfl_xor_sync(full,sum,1);
    sum+=__shfl_xor_sync(full,sum,16);
    sum+=__shfl_xor_sync(full,sum,8);
    sum+=__shfl_xor_sync(full,sum,4);
    return sum;
}
__device__ __forceinline__ float clearance(float value) {
    float x=fabsf(value);
    unsigned base=__float_as_uint(x)&0x7fff0000u;
    float up=__uint_as_float(base+32768),down=__uint_as_float(base>=32768?base-32768:0);
    return fminf(fabsf(x-up),fabsf(x-down));
}
} // namespace highup
