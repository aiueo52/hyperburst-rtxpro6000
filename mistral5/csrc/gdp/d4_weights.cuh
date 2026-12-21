#pragma once
#include "../quant_gemm/sm120_fp8.cuh"
namespace hbm5::gdp::d4 {
// Each 16x32 tile has 512 E4M3 high bytes, 256 mantissa correction bytes
// and sixteen packed exponent / exceptional shift bytes. The first and
// second half of the correction are combined at QMMA register granularity.
struct L4Weight {
    uint4* hi;
    uint2* lo;
    uint8_t* meta;
};

template<bool Exact>
__global__ void pack_l4(const bf* w,L4Weight dst,int k,unsigned* invalid) {
    const unsigned tile=blockIdx.x, i=threadIdx.x, row=i/32, col=i&31;
    const unsigned src=(tile/(k/32)*16+row)*k+(tile%(k/32))*32+col;
    const unsigned x=__bfloat16_as_ushort(w[src]), e=(x>>7)&255u;
    const unsigned peak=__reduce_max_sync(full,e), delta=peak-e;
    const unsigned lane=(row&7)*4+((col>>1)&3), reg=(col&1)*2+(row>>3);
    const unsigned digit=col>>3;
    const unsigned index=lane*16+reg*4+digit;
    const unsigned rank=lane*16+digit*4+reg;
    const bool tiny=delta>=14;
    if (peak<112 || peak>127 || !e || e==255 || delta>34) atomicAdd(invalid,1u);
    unsigned f=x&127;
    if constexpr (!Exact) if (tiny) {
        // Smallest representable unit in the paired subnormal range is
        // 1/8192 at the normalized scale. Round each source once on load.
        const float inv=__uint_as_float((274-peak)<<23);
        f=min(127u,__float2uint_rn(fabsf(f32(w[src]))*inv));
    }
    const unsigned h=((x>>8)&128)|((tiny ? 0u:14-delta)<<3)|(f>>4);
    __shared__ uint16_t n[512],tail[512];
    __shared__ unsigned counts[16],code[16],bias[16];
    if (i<16) code[i]=0;
    if (!col) bias[(row&7)*2+(row>>3)]=peak-112;
    reinterpret_cast<uint8_t*>(dst.hi)[tile*512+index]=h;
    n[index]=f&15;
    tail[rank]=tiny ? delta-13 : 0;
    __syncthreads();
    if (i<256) reinterpret_cast<uint8_t*>(dst.lo)[tile*256+i]=n[i*2]|(n[i*2+1]<<4);
    const unsigned value=tail[i], valid=__ballot_sync(full,value!=0);
    if (!col) counts[row]=__popc(valid);
    __syncthreads();
    if (value) {
        unsigned j=__popc(valid&((1u<<col)-1));
        #pragma unroll
        for (unsigned a=0;a<16;++a) if (a<row) j+=counts[a];
        if (j>=8) atomicAdd(invalid,1u);
        else code[j]=value-1;
    }
    __syncthreads();
    if (i<16) dst.meta[tile*16+i]=uint8_t(bias[i]|(code[i/2]>>((i&1)*4)&15)<<4);
}

__device__ __forceinline__ unsigned l4_tiny(unsigned h) {
    return ~((h&0x78787878u)+0x78787878u)&0x80808080u;
}

// For a normalized significand H*16+n, select H+(n<8) and the signed
// remainder n-16*(n<8). Remainders are in [-16,-9] or [8,15]. Both
// factors are normal E4M3 numbers, including carries to the next exponent.
template<bool Exact>
__device__ __forceinline__ uint2 l4_digits(unsigned h,unsigned n,unsigned tiny) {
    if constexpr (Exact) h+=tiny>>4;
    const unsigned increment=((n^0x08080808u)>>3)&0x01010101u;
    const unsigned high=h+increment;
    const unsigned low=((h&0xf8f8f8f8u)^(increment<<7))+
                       ((n^(increment*15u))&0x07070707u)+increment;
    if constexpr (Exact) return make_uint2(high,low);
    const unsigned mask=tiny|(tiny-(tiny>>7));
    return make_uint2((high&~mask)|(h&mask),(low&~mask)|(((h&0x80808080u)|n)&mask));
}

struct L4Tile {
    AFrag hi,lo;
    unsigned mask,offset;
    bool exceptional;
};
template<bool Exact>
__device__ __forceinline__ L4Tile l4_tile(L4Weight w,unsigned t) {
    const int lane=threadIdx.x&31;
    const uint4 h=w.hi[t*32+lane];
    const uint2 n=w.lo[t*32+lane];
    const unsigned e=105+(w.meta[t*16+2*(lane/4)+(lane&1)]&15);
    const unsigned a=l4_tiny(h.x), b=l4_tiny(h.y), c=l4_tiny(h.z), d=l4_tiny(h.w);
    const unsigned bitmap=(a>>7)|(b>>6)|(c>>5)|(d>>4);
    bool any=false;
    unsigned offset=0;
    if constexpr (Exact) {
        any=__any_sync(full,bitmap!=0);
        if (any) {
            const unsigned local=__popc(bitmap);
            unsigned inclusive=local;
            #pragma unroll
            for (int step=1;step<32;step*=2) {
                const unsigned prior=__shfl_up_sync(full,inclusive,step);
                if (lane>=step) inclusive+=prior;
            }
            offset=inclusive-local;
        }
    }
    const auto x=l4_digits<Exact>(h.x,__byte_perm(n.x,n.x>>4,0x5140)&0x0f0f0f0fu,a);
    const auto y=l4_digits<Exact>(h.y,__byte_perm(n.x,n.x>>4,0x7362)&0x0f0f0f0fu,b);
    const auto z=l4_digits<Exact>(h.z,__byte_perm(n.y,n.y>>4,0x5140)&0x0f0f0f0fu,c);
    const auto q=l4_digits<Exact>(h.w,__byte_perm(n.y,n.y>>4,0x7362)&0x0f0f0f0fu,d);
    return {{x.x,y.x,z.x,q.x,e},{x.y,y.y,z.y,q.y,e-4},bitmap,offset,any};
}
__device__ __forceinline__ void l4_restore(float& v,unsigned mask,unsigned bit,
                                          unsigned offset,const uint8_t* tail) {
    if (mask&bit) {
        const unsigned rank=offset+__popc(mask&(bit-1));
        const unsigned scale=126-((tail[2*rank]>>4)|(tail[2*rank+1]&240u));
        v*=__uint_as_float(scale<<23);
    }
}
__device__ __forceinline__ unsigned activation(unsigned raw) {
    const unsigned h=((raw>>8)&128)|56|((raw>>4)&7);
    const auto pair=l4_digits<true>(h,raw&15,0);
    return (pair.x&255)|((pair.y&255)<<8);
}
// A single K slot quartet carries the high, both cross and residual
// products. A is [Wh,Wh,Wl,Wl], B is [16 Xh,Xl,Xh,Xl/16] with 1/16
// incorporated in A's common exponent. One native instruction then
// generates an exact BF16-significand product for each output coordinate.
template<int U,bool Packed>
__device__ __forceinline__ float4 l4_stripe(L4Tile a,const uint8_t* tail,const bf* x,uint2 ab) {
    const unsigned lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned raw=__bfloat16_as_ushort(x[U*8+g]);
    const unsigned exp=(raw>>7)&255;
    const unsigned digits=Packed ? ((U<2 ? ab.x:ab.y)>>(16*(U&1)))&65535u : activation(raw);
    const unsigned quartet=digits*0x00010001u+0xe0000020u;
    const unsigned active=(p==(g>>1) && exp) ? quartet:0;
    const BFrag b{g&1 ? 0:active,g&1 ? active:0,exp ? exp:127};
    constexpr unsigned select=0x4400u+U*0x1111u;
    const AFrag w{__byte_perm(a.hi.lo0,a.lo.lo0,select),__byte_perm(a.hi.lo1,a.lo.lo1,select),
                  __byte_perm(a.hi.hi0,a.lo.hi0,select),__byte_perm(a.hi.hi1,a.lo.hi1,select),
                  a.hi.scale-4};
    float4 q{};
    mx_mma<false>(q,w,b);
    if (a.exceptional) {
        constexpr unsigned bit=1u<<(8*U);
        l4_restore(q.x,a.mask,bit,a.offset,tail);
        l4_restore(q.y,a.mask,bit<<2,a.offset,tail);
        l4_restore(q.z,a.mask,bit<<1,a.offset,tail);
        l4_restore(q.w,a.mask,bit<<3,a.offset,tail);
    }
    return q;
}
} // namespace hbm5::gdp::d4
