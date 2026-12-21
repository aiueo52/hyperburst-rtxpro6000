#pragma once
#include "../quant_gemm/sm120_fp8.cuh"
namespace hbm5::moe4 {
// Each 16x32 tile has 512 E4M3 high bytes, 256 mantissa correction bytes
// and sixteen packed exponent / exceptional shift bytes. The first and
// second half of the correction are combined at QMMA register granularity.
struct L4Weight {
    uint4* hi;
    uint2* lo;
    uint8_t* meta;
};

__global__ void pack_l4(const bf* w,L4Weight dst,int k,unsigned* invalid) {
    const unsigned tile=blockIdx.x, i=threadIdx.x, row=i/32, col=i&31;
    const unsigned src=(tile/(k/32)*16+row)*k+(tile%(k/32))*32+col;
    const unsigned x=__bfloat16_as_ushort(w[src]), e=(x>>7)&255u;
    const unsigned peak=__reduce_max_sync(full,e), delta=peak-e;
    const unsigned lane=(row&7)*4+((col>>1)&3), reg=(col&1)*2+(row>>3);
    const unsigned digit=col>>3;
    const bool striped=k==3072;
    const unsigned index=striped ? (digit*32+lane)*4+reg:lane*16+reg*4+digit;
    const unsigned rank=striped ? index:lane*16+digit*4+reg;
    const bool tiny=delta>=14;
    if (peak<112 || peak>127 || !e || e==255 || delta>29) atomicAdd(invalid,1u);
    const unsigned f=x&127;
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
        if (j>=(striped ? 13u:16u)) atomicAdd(invalid,1u);
        else code[j]=value-1;
    }
    __syncthreads();
    // Down panels store the three nonzero stripe prefixes explicitly.
    // At most 13 shift tags are available. Unsupported tiles fail on load.
    if (striped && i<3) {
        unsigned first=0;
        #pragma unroll
        for (int j=0;j<12;++j) if (j<4*(i+1)) first+=counts[j];
        code[13+i]=first;
    }
    __syncthreads();
    if (i<16) dst.meta[tile*16+i]=uint8_t(bias[i]|(code[i]<<4));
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
        const unsigned active=__ballot_sync(full,bitmap!=0);
        any=active!=0;
        if (active&(active-1)) {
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
        const unsigned scale=126-(tail[rank]>>4);
        v*=__uint_as_float(scale<<23);
    }
}
// Sign and fraction completely determine the quartet. The exponent
// is supplied independently by the native block scale operand.
__device__ __forceinline__ unsigned activation_quartet(unsigned raw) {
    const unsigned h=((raw>>8)&128)|56|((raw>>4)&7);
    const auto pair=l4_digits<true>(h,raw&15,0);
    const unsigned digits=(pair.x&255)|((pair.y&255)<<8);
    const unsigned quartet=digits*0x00010001u+0xe0000020u;
    return quartet;
}

// A single K slot quartet carries the high, both cross and residual
// products. A is [Wh,Wh,Wl,Wl], B is [16 Xh,Xl,Xh,Xl/16] with 1/16
// incorporated in A's common exponent. One native instruction then
// generates an exact BF16-significand product for each output coordinate.
template<int U>
__device__ __forceinline__ float4 l4_stripe(L4Tile a,const uint8_t* tail,unsigned qx,unsigned ex) {
    const unsigned lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned quartet=__shfl_sync(full,qx,U*8+g);
    const unsigned exp=__shfl_sync(full,ex,U*8+g);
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

// Exact dyadic reduction of native E4M3 two-digit QMMA products.
// A product normalizes by one iff its normalized mantissa falls below
// the activation mantissa. Subtract the latter to recover the raw
// exponent sum without unpacking or multiplying any weight again.
__device__ __forceinline__ int product_exponent(float product,unsigned activation) {
    return __float_as_int(fabsf(product))-int((activation&127u)<<16);
}
// A product has magnitude below 4 * 2^(peak-127), so multiplying it by
// 2^(152-peak) produces an exact power-of-two rescaling below 2^27.
// Native signed conversion toward zero aligns its significand to the
// common exponent with two guard bits. The first factor flushes any
// subnormal term as in the tiny-exponent path of the original fold.
__device__ __forceinline__ float mul_scale(float v,float f) {
    float y;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(v),"f"(f));
    return y;
}
__device__ __forceinline__ int scaled_term(float v,float f) {
    return __float2int_rz(mul_scale(v,f));
}
// Each quartet contributes either eight or sixteen independent products.
// Only the final addition needs a 64-bit intermediate in the K16 case.
template<bool Short>
__device__ __forceinline__ float fold_products(float initial,float x,float y,float z,float w,
                                             unsigned ab,unsigned cd) {
    int peak=max(product_exponent(x,ab),product_exponent(y,ab>>16));
    if constexpr (!Short) {
        peak=max(peak,max(product_exponent(z,cd),product_exponent(w,cd>>16)));
    }
    peak=max(peak,__float_as_int(fabsf(initial)))>>23;
    peak=max(peak,__shfl_xor_sync(full,peak,2,4));
    peak=max(peak,__shfl_xor_sync(full,peak,1,4));
    if (peak<25) {
        const auto f=__uint_as_float((152-peak)<<23);
        x=mul_scale(x,f);y=mul_scale(y,f);
        if constexpr (!Short) {z=mul_scale(z,f);w=mul_scale(w,f);}
        initial=mul_scale(initial,f);
    }
    const auto scale=__uint_as_float((279-max(peak,25))<<23);
    int s=scaled_term(x,scale)+scaled_term(y,scale);
    if constexpr (!Short) s+=scaled_term(z,scale)+scaled_term(w,scale);
    s+=__shfl_xor_sync(full,s,2,4);
    int peer=__shfl_xor_sync(full,s,1,4);
    int carry=scaled_term(initial,scale);
    float v;
    if constexpr (Short) v=__int2float_rz(s+peer+carry);
    else v=__ll2float_rz(static_cast<long long>(s)+peer+carry);
    if (peak<=25) return (v*0x1p-26f)*__uint_as_float((peak+1)<<23);
    return v*__uint_as_float((peak-25)<<23);
}

__host__ __device__ inline L4Weight bind_l4(uint8_t* data,uint16_t* meta) {
    return {reinterpret_cast<uint4*>(data),reinterpret_cast<uint2*>(data+768*3072),
            reinterpret_cast<uint8_t*>(meta)};
}

__device__ __forceinline__ L4Weight weights(Hbm5Fp8W src) {
    return bind_l4(const_cast<uint8_t*>(src.data),const_cast<uint16_t*>(src.scale));
}

struct Quad {
    float4 a,b,c,d;
};

__device__ __forceinline__ Quad products(L4Weight w,unsigned tile,unsigned raw) {
    const auto a=l4_tile<true>(w,tile);
    const auto* tail=w.meta+tile*16;
    const unsigned digits=activation_quartet(raw),e=(raw>>7)&255u;
    return {l4_stripe<0>(a,tail,digits,e),l4_stripe<1>(a,tail,digits,e),
            l4_stripe<2>(a,tail,digits,e),l4_stripe<3>(a,tail,digits,e)};
}

__device__ __forceinline__ void stripes(Quad& sum,const Quad& q,bool paired,int j) {
    if (paired && j==16) {sum.c=sum.a;sum.d=sum.b;sum.a={};sum.b={};}
    mx_append(sum.a,q.a);mx_append(sum.b,q.b);
    if (paired) { mx_append(sum.a,q.c);mx_append(sum.b,q.d); }
    else { mx_append(sum.c,q.c);mx_append(sum.d,q.d); }
}

__device__ __forceinline__ float2 stripes_sum(Quad sum,bool paired) {
    mx_append(sum.a,sum.c);mx_append(sum.b,sum.d);
    if (paired) {
        float2 out{};
        #pragma unroll
        for (int i=0;i<2;++i) {
            const float4 v=i ? sum.b:sum.a;
            #pragma unroll
            for (int j=0;j<4;++j) {
                out.x+=__shfl_sync(full,v.x,j,4);out.y+=__shfl_sync(full,v.z,j,4);
                out.x+=__shfl_sync(full,v.y,j,4);out.y+=__shfl_sync(full,v.w,j,4);
            }
        }
        return out;
    }
    auto v=sum.a;mx_append(v,sum.b);
    #pragma unroll
    for (int d=2;d;d/=2) {
        v.x+=__shfl_xor_sync(full,v.x,d,4);v.y+=__shfl_xor_sync(full,v.y,d,4);
        v.z+=__shfl_xor_sync(full,v.z,d,4);v.w+=__shfl_xor_sync(full,v.w,d,4);
    }
    return make_float2(v.x+v.y,v.z+v.w);
}

__device__ __forceinline__ unsigned activation_pair(unsigned raw,int base) {
    int col=base+2*(threadIdx.x&3);
    return __shfl_sync(full,raw,col)|(__shfl_sync(full,raw,col+1)<<16);
}

// Plain control uses FP32 pair sums with the same K8/K16 grouping. The
// second control sums the same QMMA results on a common dyadic scale.
template<bool Short>
__device__ __forceinline__ float segment_add(float initial,float x,float y,float z,float w,
                                            unsigned ab,unsigned cd,bool scaled) {
    if (scaled) return fold_products<Short>(initial,x,y,z,w,ab,cd);
    float q=x+y;
    if constexpr (!Short) q+=z+w;
    q+=__shfl_xor_sync(full,q,2,4);
    q+=__shfl_xor_sync(full,q,1,4);
    return initial+q;
}

__device__ __forceinline__ void segment_paired(float2& v,const Quad& q,unsigned a0,unsigned a1,
                                                 unsigned a2,unsigned a3,bool half,bool scaled) {
    if (half) {
        v.x=segment_add<true>(v.x,q.a.x,q.a.y,0,0,a0,0,scaled);
        v.y=segment_add<true>(v.y,q.a.z,q.a.w,0,0,a0,0,scaled);
        v.x=segment_add<true>(v.x,q.b.x,q.b.y,0,0,a1,0,scaled);
        v.y=segment_add<true>(v.y,q.b.z,q.b.w,0,0,a1,0,scaled);
        v.x=segment_add<true>(v.x,q.c.x,q.c.y,0,0,a2,0,scaled);
        v.y=segment_add<true>(v.y,q.c.z,q.c.w,0,0,a2,0,scaled);
        v.x=segment_add<true>(v.x,q.d.x,q.d.y,0,0,a3,0,scaled);
        v.y=segment_add<true>(v.y,q.d.z,q.d.w,0,0,a3,0,scaled);
    } else {
        v.x=segment_add<false>(v.x,q.a.x,q.a.y,q.b.x,q.b.y,a0,a1,scaled);
        v.y=segment_add<false>(v.y,q.a.z,q.a.w,q.b.z,q.b.w,a0,a1,scaled);
        v.x=segment_add<false>(v.x,q.c.x,q.c.y,q.d.x,q.d.y,a2,a3,scaled);
        v.y=segment_add<false>(v.y,q.c.z,q.c.w,q.d.z,q.d.w,a2,a3,scaled);
    }
}
__device__ __forceinline__ void segment(float2& v,const Quad& q,unsigned raw,bool half,bool scaled) {
    const unsigned a0=activation_pair(raw,0),a1=activation_pair(raw,8);
    const unsigned a2=activation_pair(raw,16),a3=activation_pair(raw,24);
    segment_paired(v,q,a0,a1,a2,a3,half,scaled);
}

// Each of four independent K8 stripes stores one packed word per lane.
// This form distributes a K32 panel over four warps while retaining the
// original native digit quartet and the exact same weight byte count.
struct Stripe {
    AFrag w;
    unsigned tiny,rank;
};
__device__ __forceinline__ Stripe fetch_stripe(L4Weight w,int tile,int u) {
    const unsigned lane=threadIdx.x&31;
    const unsigned index=(tile*4+u)*32+lane;
    const unsigned h=reinterpret_cast<const unsigned*>(w.hi)[index];
    const unsigned m=reinterpret_cast<const uint16_t*>(w.lo)[index];
    const unsigned bias=w.meta[tile*16+(lane/4)*2+(lane&1)]&15;
    const unsigned n=__byte_perm(m,m>>4,0x5140)&0x0f0f0f0f;
    const unsigned tiny=l4_tiny(h);
    const auto v=l4_digits<true>(h,n,tiny);
    const AFrag q{__byte_perm(v.x,v.y,0x4400),__byte_perm(v.x,v.y,0x5511),
                  __byte_perm(v.x,v.y,0x6622),__byte_perm(v.x,v.y,0x7733),
                  101+bias};
    const unsigned active=__ballot_sync(full,tiny!=0);
    unsigned rank=0;
    if (active) {
        if (u) rank=w.meta[tile*16+12+u]>>4;
        if (active&(active-1)) {
            const unsigned local=__popc(tiny);
            unsigned inclusive=local;
            #pragma unroll
            for (int step=1;step<32;step*=2) {
                const unsigned prior=__shfl_up_sync(full,inclusive,step);
                if (lane>=step) inclusive+=prior;
            }
            rank+=inclusive-local;
        }
    }
    return {q,tiny,rank};
}

__device__ __forceinline__ float4 contract_raw(Stripe a,const uint8_t* tail,unsigned raw) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned exp=(raw>>7)&255;
    const unsigned h=((raw>>8)&128)|56|((raw>>4)&7);
    const auto pair=l4_digits<true>(h,raw&15,0);
    const unsigned digits=(pair.x&255)|((pair.y&255)<<8);
    const unsigned quartet=digits*0x00010001u+0xe0000020u;
    const unsigned active=(p==(g>>1) && exp) ? quartet:0;
    const BFrag b{g&1 ? 0:active,g&1 ? active:0,exp ? exp:127};
    float4 q{};
    mx_mma<false>(q,a.w,b);
    if (a.tiny) {
        l4_restore(q.x,a.tiny,0x00000080,a.rank,tail);
        l4_restore(q.y,a.tiny,0x00800000,a.rank,tail);
        l4_restore(q.z,a.tiny,0x00008000,a.rank,tail);
        l4_restore(q.w,a.tiny,0x80000000,a.rank,tail);
    }
    return q;
}
__device__ __forceinline__ float4 contract_stripe(Stripe a,const uint8_t* tail,unsigned x,int u) {
    const int lane=threadIdx.x&31,g=lane>>2;
    const unsigned raw=__shfl_sync(full,x,u*8+g);
    return contract_raw(a,tail,raw);
}
__device__ __forceinline__ float4 contract_pair(Stripe a,const uint8_t* tail,unsigned pair) {
    const int g=(threadIdx.x&31)>>2;
    const unsigned raw=(__shfl_sync(full,pair,g>>1,4)>>(16*(g&1)))&65535u;
    return contract_raw(a,tail,raw);
}

__device__ __forceinline__ float4 contract_indexed(Stripe a,const uint8_t* tail,unsigned x,int u,const unsigned* table) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned raw=__shfl_sync(full,x,u*8+g);
    const unsigned exp=(raw>>7)&255;
    const unsigned quartet=table[((raw>>8)&128)|(raw&127)];
    const unsigned active=(p==(g>>1) && exp) ? quartet:0;
    const BFrag b{g&1 ? 0:active,g&1 ? active:0,exp ? exp:127};
    float4 q{};
    mx_mma<false>(q,a.w,b);
    if (a.tiny) {
        l4_restore(q.x,a.tiny,0x00000080,a.rank,tail);
        l4_restore(q.y,a.tiny,0x00800000,a.rank,tail);
        l4_restore(q.z,a.tiny,0x00008000,a.rank,tail);
        l4_restore(q.w,a.tiny,0x80000000,a.rank,tail);
    }
    return q;
}

__device__ __forceinline__ Quad down_products(L4Weight w,unsigned tile,unsigned raw) {
    const auto* tail=w.meta+tile*16;
    return {contract_stripe(fetch_stripe(w,tile,0),tail,raw,0),
            contract_stripe(fetch_stripe(w,tile,1),tail,raw,1),
            contract_stripe(fetch_stripe(w,tile,2),tail,raw,2),
            contract_stripe(fetch_stripe(w,tile,3),tail,raw,3)};
}

__device__ __forceinline__ float4 down_prefill(L4Weight w,const bf* x,const float* gate,
             float* logits,int slice,int rows,unsigned align,bool scaled) {
    const int lane=threadIdx.x&31;
    const bool project=slice<24,half=align==2 && rows>32;
    const bool two=align==16 || (align>=4 && rows>16 && rows<=32);
    const int count=two ? 8:align==2 || rows>32 ? 6:4;
    const int group=rows==16 ? 2:4;
    float2 v[2]={},y[2]={};
    float score=0,partial=0;
    int next=count;
    #pragma unroll 1
    for (int j=0;j<96;++j) {
        const unsigned raw=__bfloat16_as_ushort(x[j*32+lane]);
        #pragma unroll
        for (int k=0;k<32;k+=4) {
            const float4 r=lane<16 ?
                *reinterpret_cast<const float4*>(gate+(slice*16+lane)*3072+j*32+k) : float4{};
            partial=fmaf(__uint_as_float(__shfl_sync(full,raw,k)<<16),r.x,partial);
            partial=fmaf(__uint_as_float(__shfl_sync(full,raw,k+1)<<16),r.y,partial);
            partial=fmaf(__uint_as_float(__shfl_sync(full,raw,k+2)<<16),r.z,partial);
            partial=fmaf(__uint_as_float(__shfl_sync(full,raw,k+3)<<16),r.w,partial);
        }
        if (((j+1)&(group-1))==0) { score+=partial;partial=0; }
        if (project) {
            #pragma unroll
            for (int i=0;i<2;++i) {
                const auto q=down_products(w,(slice*2+i)*96+j,raw);
                segment(v[i],q,raw,half,scaled);
                if (j+1==next) {y[i].x+=v[i].x;y[i].y+=v[i].y;v[i]={};}
            }
            if (j+1==next) next+=count;
        }
    }
    if (lane<16) logits[slice*16+lane]=score;
    return {y[0].x,y[0].y,y[1].x,y[1].y};
}

template<bool Decode>
__device__ __forceinline__ float2 up_dot(L4Weight w,const bf* x,int col,int rows,
                                        unsigned align,bool scaled) {
    const int lane=threadIdx.x&31;
    const bool half=align==2;
    const int count=half ? (rows<=32 ? 2:4):24;
    Quad sum{};
    float2 v{},total{};
    int next=count;
    #pragma unroll 1
    for (int j=0;j<24;++j) {
        const unsigned raw=__bfloat16_as_ushort(x[j*32+lane]);
        const auto q=products(w,col/16*24+j,raw);
        if constexpr (Decode) stripes(sum,q,half,j);
        else {
            segment(v,q,raw,half,scaled);
            if (j+1==next) {total.x+=v.x;total.y+=v.y;v={};next+=count;}
        }
    }
    if constexpr (Decode) return stripes_sum(sum,half);
    return total;
}
// Keep one K32 weight tile live while all eight output rows consume
// it. Each lane stores its own two accumulator pairs between K blocks.
__device__ __forceinline__ float4 up_panel(L4Weight w,const bf* x,int t,int col,int rows,
                                           unsigned align,bool scaled,int logical=0) {
    const int lane=threadIdx.x&31,p=lane&3;
    const bool half=align==2;
    const int count=half ? ((logical ? logical:rows)<=32 ? 2:4):24;
    float4 v{},total{};
    int next=count;
    #pragma unroll 1
    for (int j=0;j<24;++j) {
        const int tile=col/16*24+j;
        const auto a=l4_tile<true>(w,tile);
        const auto* tail=w.meta+tile*16;
        #pragma unroll 1
        for (int i=0;i<8 && t+i<rows;++i) {
            const auto raw=__bfloat16_as_ushort(x[size_t(t+i)*768+j*32+lane]);
            const unsigned digits=activation_quartet(raw),e=(raw>>7)&255u;
            const Quad q{l4_stripe<0>(a,tail,digits,e),l4_stripe<1>(a,tail,digits,e),
                         l4_stripe<2>(a,tail,digits,e),l4_stripe<3>(a,tail,digits,e)};
            float2 value{__shfl_sync(full,i&1 ? v.y:v.x,i/2,4),
                         __shfl_sync(full,i&1 ? v.w:v.z,i/2,4)};
            segment(value,q,raw,half,scaled);
            if (2*p==i) {v.x=value.x;v.z=value.y;}
            if (2*p+1==i) {v.y=value.x;v.w=value.y;}
        }
        if (j+1==next) {
            total.x+=v.x;total.y+=v.y;total.z+=v.z;total.w+=v.w;
            v={};next+=count;
        }
    }
    return total;
}
} // namespace hbm5::moe4
