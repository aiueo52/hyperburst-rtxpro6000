#pragma once
namespace q4dual {
using namespace d4;
enum class ActivationLayout {Ordinary, Expanded, Aligned, Mixed};
template<ActivationLayout L>
inline constexpr bool expanded_rows=L==ActivationLayout::Expanded || L==ActivationLayout::Mixed;

// Two warps cooperate on each 16-channel tile. The even warp holds
// K8 stripes 0 and 2 and the odd warp holds stripes 1 and 3. Weight
// bytes and exceptional prefix positions are identical to D4.
struct DoubleFragment {
    AFrag a,b;
    unsigned mask,rank;
};
struct Encoded {
    uint4 h;
    uint2 n;
    unsigned e;
};
__device__ __forceinline__ Encoded fields(L4Weight w,int index) {
    const unsigned lane=threadIdx.x&31;
    return {w.hi[index*32+lane],w.lo[index*32+lane],
        unsigned(w.meta[index*16+2*(lane/4)+(lane&1)])};
}
__device__ __forceinline__ DoubleFragment unpack(Encoded pack,unsigned u) {
    const unsigned lane=threadIdx.x&31;
    const uint4 h=pack.h;
    const uint2 n=pack.n;
    const unsigned e=101+(pack.e&15);
    const unsigned selector=0x6420+0x1111*u;
    const unsigned ac=__byte_perm(h.x,h.z,selector);
    const unsigned bd=__byte_perm(h.y,h.w,selector);
    const unsigned ma=(__byte_perm(n.x,n.y,0x5410)>>(4*u))&0x0f0f0f0fu;
    const unsigned mb=(__byte_perm(n.x,n.y,0x7632)>>(4*u))&0x0f0f0f0fu;
    const unsigned ta=l4_tiny(ac),tb=l4_tiny(bd);
    const auto x=l4_digits<true>(ac,ma,ta),y=l4_digits<true>(bd,mb,tb);
    AFrag a{__byte_perm(x.x,x.y,0x4400u),__byte_perm(y.x,y.y,0x4400u),
            __byte_perm(x.x,x.y,0x6622u),__byte_perm(y.x,y.y,0x6622u),e};
    AFrag b{__byte_perm(x.x,x.y,0x5511u),__byte_perm(y.x,y.y,0x5511u),
            __byte_perm(x.x,x.y,0x7733u),__byte_perm(y.x,y.y,0x7733u),e};
    unsigned mask=0,rank=0;
    if (__any_sync(full,(ta|tb)!=0)) {
        mask=(l4_tiny(h.x)>>7)|(l4_tiny(h.y)>>6)|(l4_tiny(h.z)>>5)|(l4_tiny(h.w)>>4);
        unsigned active=__ballot_sync(full,mask!=0);
        if (active&(active-1)) {
            unsigned local=__popc(mask),sum=local;
            #pragma unroll
            for (int step=1;step<32;step*=2) {
                unsigned prior=__shfl_up_sync(full,sum,step);
                if (lane>=step) sum+=prior;
            }
            rank=sum-local;
        }
    }
    return {a,b,mask,rank};
}

// Aligned K uses a separate packed mantissa plane for the full
// K16 reduction, sharing E4M3 activation codes with Q, V and gate.
struct Operands : q4::Params {const uint8_t* exponents;const uint8_t* mantissa;};
// Tile the activation axis by two adjacent rows. Two four-byte native
// quartets per row and four associated scales occupy a uint4 and uint.
// The final partial pair repeats its only live row.
__device__ __forceinline__ int activation_tuple_index(int count,int pair,int k,int lane) {
    return (k*((count+1)/2)+pair)*16+lane;
}
__device__ __forceinline__ void tuple_read(Input a,int row) {
    wide_prep<false,false,128>(a,row);
    const auto* x=as_bf(a.reader.normed)+row*D;
    auto* tags=a.converted+4*size_t((a.n+1)&~1)*D;
    #pragma unroll 4
    for (int k=threadIdx.x;k<D;k+=128) {
        unsigned r=__bfloat16_as_ushort(x[k]),e=(r>>7)&255;
        unsigned q=e ? activation(r)*0x00010001u+0xe0000020u:0;
        int p=activation_tuple_index(a.n,row/2,k/32,k&15)*4+((k&16)>>4);
        int i=p+2*(row&1);
        reinterpret_cast<unsigned*>(a.converted)[i]=q;
        tags[i]=uint8_t(e?e:127);
        if ((a.n&1) && row==a.n-1) {
            reinterpret_cast<unsigned*>(a.converted)[p+2]=q;
            tags[p+2]=uint8_t(e?e:127);
        }
    }
}
template<int Byte>
__device__ __forceinline__ float4 selected(AFrag a,unsigned d,unsigned e) {
    int lane=threadIdx.x&31, g=lane/4;
    bool active=(lane&3)==(g>>1);
    unsigned lo=active && !(g&1) ? d:0,hi=active && (g&1) ? d:0;
    float4 v{};
    constexpr uint16_t zero=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%12}, {%11}, {%13,%12};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.lo0),"r"(a.lo1),"r"(a.hi0),"r"(a.hi1),
          "r"(lo),"r"(hi),"r"(a.scale),"r"(e),"h"(zero),"n"(Byte));
    return v;
}
template<bool Read=true>
__device__ __forceinline__ void aligned_read(Input a,int row) {
    if constexpr (Read) wide_prep<false,false,128>(a,row);
    const auto* x=as_bf(a.reader.normed)+row*D;
    const size_t stride=size_t(a.n)*D;
    bool valid=true;
    #pragma unroll 4
    for (int k=threadIdx.x;k<D;k+=128) {
        unsigned r=__bfloat16_as_ushort(x[k]),e=(r>>7)&255;
        // A validated D4 weight has biased exponent >= 112-34. A
        // single activation >= 75 per K16 therefore gives peak >=26
        // for every corresponding output, including the initial term.
        {
            unsigned present=__ballot_sync(full,e>=75 && e<255);
            const unsigned shift=threadIdx.x&16;
            valid &= (present&(0xffffu<<shift))!=0;
            // The two partial sums cannot carry across a packed halfword.
            // Each normalized operand contributes 128+(r&127). A K16
            // product sum is <= 2048*255*sum in the common exponent.
            // The incoming state contributes <2^26 more units. The
            // limit 16*128 + 1935 = 3983 caps their combined absolute
            // value at 2,147,190,784, within signed int32. The general
            // 64-bit path remains available to every other panel.
            const unsigned tags=__reduce_add_sync(full,(r&127u)<<shift);
            valid &= ((tags>>shift)&65535u)<=1935u;
            valid &= !e || (e>=75 && e<=224);
        }
        size_t base=size_t(row)*D+(k&~31);
        int digit=(k>>3)&3, g=k&7;
        unsigned q=e?activation(r)*0x00010001u+0xe0000020u:0;
        reinterpret_cast<unsigned*>(a.converted)[base+(digit&1)*16+g*2+(digit>>1)]=q;
        a.converted[4*stride+base+g*4+digit]=uint8_t(e?e:127);
        a.converted[5*stride+base+8*(g>>1)+digit*2+(g&1)]=uint8_t(r&127);
    }
    {
        int normal=__syncthreads_and(valid);
        // A mantissa has seven bits. The high bit of its first byte is
        // spare and the native product reader masks it out unconditionally.
        if (!threadIdx.x && normal) a.converted[5*stride+size_t(row)*D]|=128;
    }
}
template<int U>
__device__ __forceinline__ float4 aligned_product(L4Tile a,unsigned value,unsigned exp) {
    constexpr unsigned select=0x4400u+U*0x1111u;
    const AFrag w{__byte_perm(a.hi.lo0,a.lo.lo0,select),__byte_perm(a.hi.lo1,a.lo.lo1,select),
                  __byte_perm(a.hi.hi0,a.lo.hi0,select),__byte_perm(a.hi.hi1,a.lo.hi1,select),
                  a.hi.scale-4};
    return selected<U>(w,value,exp);
}
template<int U>
__device__ __forceinline__ void shift(float4& q,L4Tile a,const uint8_t* tail) {
    constexpr unsigned bit=1u<<(8*U);
    l4_restore(q.x,a.mask,bit,a.offset,tail);
    l4_restore(q.y,a.mask,bit<<2,a.offset,tail);
    l4_restore(q.z,a.mask,bit<<1,a.offset,tail);
    l4_restore(q.w,a.mask,bit<<3,a.offset,tail);
}
// The upper 16 bits of abs(product) contain every bit retained by
// subtracting (activation_mantissa << 16) before exponent extraction.
// Bias each halfword by 0x8000 so zero products stay nonnegative even
// with a nonzero mantissa and there can be no borrow across channels.
__device__ __forceinline__ unsigned biased_pair(float x,float y,unsigned f) {
    const unsigned pair=__byte_perm(__float_as_uint(x),__float_as_uint(y),0x7632);
    return (pair|0x80008000u)-(f&127u)*0x10001u;
}
__device__ __forceinline__ unsigned max_pair(unsigned a,unsigned b) {
    unsigned value;
    asm("max.u16x2 %0, %1, %2;" : "=r"(value) : "r"(a),"r"(b));
    return value;
}
template<bool Normal>
__device__ __forceinline__ float grouped_sum(int peak,float carry,float a,float b,float c,float d) {
    if constexpr (!Normal) if (peak<26) {
        const float fix=__uint_as_float((153-peak)<<23);
        carry=q4::renormalize(carry,fix);
        a=q4::renormalize(a,fix); b=q4::renormalize(b,fix);
        c=q4::renormalize(c,fix); d=q4::renormalize(d,fix);
    }
    const int unit=Normal ? peak:max(26,peak);
    const float scale=__uint_as_float((279-unit)<<23);
    int s=q4::scaled_term(a,scale)+q4::scaled_term(b,scale);
    s+=q4::scaled_term(c,scale)+q4::scaled_term(d,scale);
    s+=__shfl_xor_sync(full,s,2,4);
    const int peer=__shfl_xor_sync(full,s,1,4);
    float v;
    if constexpr (Normal) v=__int2float_rz(s+peer+q4::scaled_term(carry,scale));
    else v=__ll2float_rz(static_cast<long long>(s)+peer+q4::scaled_term(carry,scale));
    if constexpr (!Normal) if (peak<26)
        return (v*0x1p-26f)*__uint_as_float((peak+1)<<23);
    return __fmul_rn(v,__uint_as_float((peak-25)<<23));
}
template<bool Normal>
__device__ __forceinline__ float2 channel_pair(float2 initial,float4 first,float4 second,
                                               unsigned ab,unsigned cd) {
    const unsigned p=biased_pair(first.x,first.z,ab);
    const unsigned q=biased_pair(first.y,first.w,ab>>16);
    const unsigned r=biased_pair(second.x,second.z,cd);
    const unsigned s=biased_pair(second.y,second.w,cd>>16);
    const unsigned carry=biased_pair(initial.x,initial.y,0);
    unsigned peak=__vimax3_u16x2(__vimax3_u16x2(p,q,r),s,carry);
    peak=max_pair(peak,__shfl_xor_sync(full,peak,2,4));
    peak=max_pair(peak,__shfl_xor_sync(full,peak,1,4));
    return {grouped_sum<Normal>((peak>>7)&255,initial.x,first.x,first.y,second.x,second.y),
            grouped_sum<Normal>((peak>>23)&255,initial.y,first.z,first.w,second.z,second.w)};
}
__device__ __forceinline__ float coefficient(unsigned mask,unsigned bit,unsigned prefix,const uint8_t* tail);
__device__ __forceinline__ void multiply(float4& v,float4 scale) {
    v.x*=scale.x;v.y*=scale.y;v.z*=scale.z;v.w*=scale.w;
}
template<int Rows,bool Normal,bool Once>
__device__ __forceinline__ void aligned_k(Operands a,int col,int t,int n,float2 (&v)[Rows]) {
    const int lane=threadIdx.x&31;
    #pragma unroll 1
    for (int j=0;j<D/32;++j) {
        unsigned index=(col/16)*(D/32)+j;
        auto w=l4_tile<true>(a.l4,index);
        auto* tail=a.l4.meta+index*16;
        float4 correction[4];
        if constexpr (Once) if (w.mask) {
            #pragma unroll
            for (int m=0;m<4;++m) {
                const unsigned bit=1u<<(m*8);
                correction[m]={coefficient(w.mask,bit,w.offset,tail),
                               coefficient(w.mask,bit<<2,w.offset,tail),
                               coefficient(w.mask,bit<<1,w.offset,tail),
                               coefficient(w.mask,bit<<3,w.offset,tail)};
            }
        }
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            int base=min(t+i,n-1)*D+j*32;
            int g=lane/4;
            uint2 even=a.codes[base/2+g];
            uint2 odd=a.codes[base/2+8+g];
            uint2 m=reinterpret_cast<const uint2*>(a.mantissa)[base/8+(lane&3)];
            unsigned exp=reinterpret_cast<const unsigned*>(a.exponents)[base/4+g];
            float4 d0=aligned_product<0>(w,even.x,exp),d1=aligned_product<1>(w,odd.x,exp);
            float4 d2=aligned_product<2>(w,even.y,exp),d3=aligned_product<3>(w,odd.y,exp);
            if constexpr (Once) {
                if (w.mask) {
                    multiply(d0,correction[0]);multiply(d1,correction[1]);
                    multiply(d2,correction[2]);multiply(d3,correction[3]);
                }
            } else if (w.mask) {
                shift<0>(d0,w,tail);shift<1>(d1,w,tail);
                shift<2>(d2,w,tail);shift<3>(d3,w,tail);
            }
            const unsigned a0=__byte_perm(m.x,0,0x4140), a1=__byte_perm(m.x,0,0x4342);
            const unsigned a2=__byte_perm(m.y,0,0x4140), a3=__byte_perm(m.y,0,0x4342);
            v[i]=channel_pair<Normal>(v[i],d0,d1,a0,a1);
            v[i]=channel_pair<Normal>(v[i],d2,d3,a2,a3);
        }
    }
}
__device__ __forceinline__ BFrag column(unsigned pieces,unsigned exp) {
    int lane=threadIdx.x&31,g=lane/4;
    unsigned active=((lane&3)==(g>>1) && exp)?pieces:0;
    return {g&1?0:active,g&1?active:0,exp?exp:127u};
}
// A lane owns eight BF16 significands in two native K8 stripes. Their
// exceptional shifts are invariant over all activation rows of a panel.
// Calculate the scales once from the original D4 metadata.
struct ScalePair {float4 a,b;};
__device__ __forceinline__ float coefficient(unsigned mask,unsigned bit,unsigned prefix,const uint8_t* tail) {
    if (!(mask&bit)) return 1.f;
    unsigned rank=prefix+__popc(mask&(bit-1));
    unsigned info=reinterpret_cast<const uint16_t*>(tail)[rank];
    unsigned e=126u-(((info>>4)&15u)|((info>>8)&240u));
    return __uint_as_float(e<<23);
}
__device__ __forceinline__ ScalePair scales(DoubleFragment w,const uint8_t* tail,int u) {
    const unsigned mask=w.mask,prefix=w.rank;
    unsigned bit=1u<<(8*u);
    float4 a=make_float4(1.f,1.f,1.f,1.f),b=a;
    if (mask&(bit*0x000f000fu)) {
        a={coefficient(mask,bit,prefix,tail),coefficient(mask,bit<<2,prefix,tail),
           coefficient(mask,bit<<1,prefix,tail),coefficient(mask,bit<<3,prefix,tail)};
        bit<<=16;
        b={coefficient(mask,bit,prefix,tail),coefficient(mask,bit<<2,prefix,tail),
           coefficient(mask,bit<<1,prefix,tail),coefficient(mask,bit<<3,prefix,tail)};
    }
    return {a,b};
}
template<bool Fused>
__device__ __forceinline__ void append(float4& acc,float4 value,float4 factor) {
    if constexpr (!Fused) mx_append(acc,value);
    else {
        acc.x=__fmaf_rn(value.x,factor.x,acc.x);
        acc.y=__fmaf_rn(value.y,factor.y,acc.y);
        acc.z=__fmaf_rn(value.z,factor.z,acc.z);
        acc.w=__fmaf_rn(value.w,factor.w,acc.w);
    }
}
template<int Width,ActivationLayout Layout,bool Fused>
__device__ __forceinline__ void contract(Operands p,DoubleFragment w,const uint8_t* tail,
                        int row,int k,unsigned u,float4& x,float4& y) {
    int g=(threadIdx.x&31)/4;
    int start=row*Width+k*32;
    BFrag b0{},b1{};
    if constexpr (Width==D && Layout==ActivationLayout::Aligned) {
        const unsigned i=start/2+u*8+g;
        const auto d=p.codes[i];
        const unsigned e=reinterpret_cast<const unsigned*>(p.exponents)[start/4+g]>>(8*u);
        const int lane=threadIdx.x&31;
        const bool emit=(lane&3)==(g>>1);
        b0={emit&&!(g&1)?d.x:0,emit&&(g&1)?d.x:0,e&255};
        b1={emit&&!(g&1)?d.y:0,emit&&(g&1)?d.y:0,(e>>16)&255};
    } else {
        unsigned r0=__bfloat16_as_ushort(p.x[start+u*8+g]);
        unsigned r1=__bfloat16_as_ushort(p.x[start+u*8+g+16]);
        unsigned pair;
        if constexpr (Width==D) {
            uint2 v=p.codes[start/4+g];
            pair=__byte_perm(v.x,v.y,0x5410u+u*0x2222u);
        } else {
            unsigned r=r0|(r1<<16);
            unsigned h=((r>>8)&0x00800080u)|0x00380038u|((r>>4)&0x00070007u);
            auto digits=l4_digits<true>(h,r&0x000f000fu,0);
            pair=__byte_perm(digits.x,digits.y,0x6240u);
        }
        b0=column(__byte_perm(pair,pair,0x1010u)+0xe0000020u,(r0>>7)&255);
        b1=column(__byte_perm(pair,pair,0x3232u)+0xe0000020u,(r1>>7)&255);
    }
    mx_mma<false>(x,w.a,b0);
    mx_mma<false>(y,w.b,b1);
    if constexpr (!Fused) if (w.mask) {
        unsigned bit=1u<<(8*u);
        l4_restore(x.x,w.mask,bit,w.rank,tail);
        l4_restore(x.y,w.mask,bit<<2,w.rank,tail);
        l4_restore(x.z,w.mask,bit<<1,w.rank,tail);
        l4_restore(x.w,w.mask,bit<<3,w.rank,tail);
        bit<<=16;
        l4_restore(y.x,w.mask,bit,w.rank,tail);
        l4_restore(y.y,w.mask,bit<<2,w.rank,tail);
        l4_restore(y.z,w.mask,bit<<1,w.rank,tail);
        l4_restore(y.w,w.mask,bit<<3,w.rank,tail);
    }
}

template<int Width,int Rows,bool Half,ActivationLayout Layout,bool Fused>
__device__ __forceinline__ void stripes(Operands p,int col,int t,int n,float4* cache) {
    const int lane=threadIdx.x&31,u=(threadIdx.x/32)&1;
    const int span=Half && p.align==2 ? (Width==D && col>=K0 && col<V0 ? 8:16):Width/32;
    float4 total[Rows]={};
    #pragma unroll 1
    for (int first=0;first<Width/32;first+=span) {
        float4 low[Rows]={},high[Rows]={};
        // Each K32 block is consumed once. The last block of each
        // independent segment must not prefetch across its boundary.
        constexpr bool Early=Width==D && Layout==ActivationLayout::Expanded;
        const unsigned base=(col/16)*(Width/32);
        Encoded next{};
        if constexpr (Early) next=fields(p.l4,base+first);
        #pragma unroll 1
        for (int k=first;k<first+span;++k) {
            const unsigned tile=base+k;
            const uint8_t* tail=p.l4.meta+tile*16;
            Encoded current{};
            if constexpr (Early) {
                current=next;
                if (k+1<first+span) next=fields(p.l4,tile+1);
            } else current=fields(p.l4,tile);
            uint4 vectors[(Rows+1)/2];
            unsigned tags[(Rows+1)/2];
            if constexpr (Early) {
                #pragma unroll
                for (int i=0;i<Rows;i+=2) {
                    int j=activation_tuple_index(n,min((t+i)/2,(n-1)/2),k,u*8+lane/4);
                    // These values were produced by this same cooperative grid.
                    // Keep ordinary coherent global loads ahead of the decode.
                    auto ptr=reinterpret_cast<const uint4*>(p.codes)+j;
                    auto exp=reinterpret_cast<const unsigned*>(p.exponents)+j;
                    auto& r=vectors[i/2];
                    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(ptr));
                    asm volatile("ld.global.u32 %0, [%1];" : "=r"(tags[i/2]) : "l"(exp));
                }
            }
            DoubleFragment w=unpack(current,u);
            ScalePair scale{};
            if constexpr (Fused) scale=scales(w,tail,u);
            if constexpr (Width==D && Layout==ActivationLayout::Expanded) {
                static_assert(Rows%2==0);
                #pragma unroll
                for (int i=0;i<Rows;i+=2) {
                    const uint4 v=vectors[i/2];
                    const unsigned e=tags[i/2];
                    float4 a=selected<0>(w.a,v.x,e);
                    float4 b=selected<1>(w.b,v.y,e);
                    float4 c=selected<2>(w.a,v.z,e);
                    float4 d=selected<3>(w.b,v.w,e);
                    append<Fused>(low[i],a,scale.a);
                    append<Fused>(low[i+1],c,scale.a);
                    if constexpr (Half) {
                        append<Fused>(low[i],b,scale.b);
                        append<Fused>(low[i+1],d,scale.b);
                    } else {
                        append<Fused>(high[i],b,scale.b);
                        append<Fused>(high[i+1],d,scale.b);
                    }
                }
            } else {
                #pragma unroll
                for (int i=0;i<Rows;++i) {
                    float4 x{},y{};
                    contract<Width,Layout,Fused>(p,w,tail,min(t+i,n-1),k,u,x,y);
                    append<Fused>(low[i],x,scale.a);
                    if constexpr (Half) append<Fused>(low[i],y,scale.b);
                    else append<Fused>(high[i],y,scale.b);
                }
            }
        }
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            if constexpr (!Half) mx_append(low[i],high[i]);
            mx_append(total[i],low[i]);
        }
    }
    #pragma unroll
    for (int i=0;i<Rows;++i) cache[(2*i+u)*32+lane]=total[i];
}
// One member of every K8 stripe pair uses the native two-digit QMMA.
// Its companion uses the same exact D4 coefficient in a single vector
// FMA, preserving the contribution order for segmented and split chains.
struct MixedWeight {
    AFrag native;
    float4 factor;
    float4 companion;
};
__device__ __forceinline__ unsigned tail_shift(unsigned mask,unsigned bit,unsigned prefix,const uint8_t* tail) {
    if (!(mask&bit)) return 0;
    const unsigned rank=prefix+__popc(mask&(bit-1));
    const unsigned info=reinterpret_cast<const uint16_t*>(tail)[rank];
    return ((info>>4)&15u)|((info>>8)&240u);
}
__device__ __forceinline__ float2 vector_weight(unsigned h,unsigned m,unsigned bias,unsigned delta) {
    constexpr unsigned selector=0x4341;
    const unsigned head=__byte_perm(h,0,selector);
    const unsigned low=__byte_perm(m,0,selector);
    // original high exponent = 14-delta or zero followed by 8-bit tail.
    const unsigned sign=(head&0x00800080u)<<8;
    const unsigned config=((98u+bias)*0x10001u-delta)<<7;
    return bf_pair(sign|(((head&0x007f007fu)<<4)+low+config));
}
__device__ __forceinline__ MixedWeight mixed_weight(L4Weight w,int index,unsigned u,uint4 h,uint2 n,unsigned offset) {
    const unsigned lane=threadIdx.x&31;
    const unsigned e=101+((offset>>(8*(lane&1)))&15);
    const unsigned selector=0x6420+0x1111*u;
    const unsigned ac=__byte_perm(h.x,h.z,selector);
    const unsigned bd=__byte_perm(h.y,h.w,selector);
    const unsigned ma=(__byte_perm(n.x,n.y,0x5410)>>(4*u))&0x0f0f0f0fu;
    const unsigned mb=(__byte_perm(n.x,n.y,0x7632)>>(4*u))&0x0f0f0f0fu;
    const unsigned ta=l4_tiny(ac),tb=l4_tiny(bd);
    const auto x=l4_digits<true>(ac,ma,ta),y=l4_digits<true>(bd,mb,tb);
    constexpr unsigned s=0x4400;
    AFrag a{__byte_perm(x.x,x.y,s),__byte_perm(y.x,y.y,s),
            __byte_perm(x.x,x.y,s+0x2222),__byte_perm(y.x,y.y,s+0x2222),e};
    unsigned delta0=0,delta1=0;
    float4 factor{1.f,1.f,1.f,1.f};
    if (__any_sync(full,(ta|tb)!=0)) {
        const unsigned mask=(l4_tiny(h.x)>>7)|(l4_tiny(h.y)>>6)|(l4_tiny(h.z)>>5)|(l4_tiny(h.w)>>4);
        const unsigned active=__ballot_sync(full,mask!=0);
        unsigned rank=0;
        if (active&(active-1)) {
            const unsigned local=__popc(mask);
            unsigned sum=local;
            #pragma unroll
            for (int step=1;step<32;step*=2) {
                unsigned prior=__shfl_up_sync(full,sum,step);
                if (lane>=step) sum+=prior;
            }
            rank=sum-local;
        }
        const unsigned bit=1u<<(8*u);
        const unsigned alt=1u<<(8*u+16);
        const auto* tail=w.meta+index*16;
        factor={coefficient(mask,bit,rank,tail),coefficient(mask,bit<<2,rank,tail),
                coefficient(mask,bit<<1,rank,tail),coefficient(mask,bit<<3,rank,tail)};
        delta0=tail_shift(mask,alt,rank,tail)|(tail_shift(mask,alt<<2,rank,tail)<<16);
        delta1=tail_shift(mask,alt<<1,rank,tail)|(tail_shift(mask,alt<<3,rank,tail)<<16);
    }
    float2 lo=vector_weight(ac,ma,offset&15,delta0);
    float2 hi=vector_weight(bd,mb,(offset>>8)&15,delta1);
    return {a,factor,{lo.x,lo.y,hi.x,hi.y}};
}
__device__ __forceinline__ void prepare_mixed(Input a,int row) {
    wide_prep<false,false,128>(a,row);
    const auto* x=as_bf(a.reader.normed)+row*D;
    auto* tags=a.converted+4*size_t((a.n+1)&~1)*D;
    #pragma unroll 4
    for (int k=threadIdx.x;k<D;k+=128) {
        unsigned r=__bfloat16_as_ushort(x[k]),e=(r>>7)&255;
        const int i=activation_tuple_index(a.n,row/2,k/32,k&15)*4+((k&16)>>4)+2*(row&1);
        unsigned q=e ? activation(r)*0x00010001u+0xe0000020u : 0;
        if (k&16) {
            const unsigned v=pair_bf(x+(k&~1));
            // The D4 activation encoder maps biased-exponent zero to zero.
            q=(v&0x7f80u ? v&65535u : 0u)|(v&0x7f800000u ? v&0xffff0000u : 0u);
        }
        reinterpret_cast<unsigned*>(a.converted)[i]=q;
        tags[i]=uint8_t(e?e:127);
        if ((a.n&1) && row==a.n-1) {
            reinterpret_cast<unsigned*>(a.converted)[i+2]=q;
            tags[i+2]=uint8_t(e?e:127);
        }
    }
}
template<int Rows,bool Half>
__device__ __forceinline__ void mixed_stripes(Operands p,int col,int t,int n,float4* cache) {
    static_assert(Rows%2==0);
    const int lane=threadIdx.x&31,u=(threadIdx.x/32)&1;
    const int span=Half && p.align==2 ? (col>=K0 && col<V0 ? 8:16):D/32;
    const int initial=(col/16)*(D/32);
    const int g=lane/4;
    // Only lane g>>1 supplies a nonzero TC column. That lane has
    // select==g, while every lane loads the adjacent FFMA pair it owns.
    const int select=2*(lane&3)+(g&1);
    float4 total[Rows]={};
    #pragma unroll 1
    for (int first=0;first<D/32;first+=span) {
        float4 low[Rows]={},high[Rows]={};
        int pre=initial+first;
        uint4 h=p.l4.hi[pre*32+lane];
        uint2 m=p.l4.lo[pre*32+lane];
        unsigned offset=reinterpret_cast<const uint16_t*>(p.l4.meta)[pre*8+g];
        #pragma unroll 1
        for (int k=first;k<first+span;++k) {
            int tile=initial+k;
            uint4 active=h;uint2 remainder=m;unsigned bias=offset;
            const auto w=mixed_weight(p.l4,tile,u,active,remainder,bias);
            #pragma unroll
            for (int i=0;i<Rows;i+=2) {
                const int pair=min((t+i)/2,(n-1)/2);
                const int j=activation_tuple_index(n,pair,k,u*8);
                const uint4 v=reinterpret_cast<const uint4*>(p.codes)[j+select];
                const unsigned e=reinterpret_cast<const unsigned*>(p.exponents)[j+g];
                const float4 a=selected<0>(w.native,v.x,e);
                const float4 b=selected<2>(w.native,v.z,e);
                const float2 l=bf_pair(v.y);
                const float2 r=bf_pair(v.w);
                const float4 x{l.x,l.y,l.x,l.y};
                const float4 y{r.x,r.y,r.x,r.y};
                append<true>(low[i],a,w.factor);
                append<true>(low[i+1],b,w.factor);
                append<true>(Half?low[i]:high[i],w.companion,x);
                append<true>(Half?low[i+1]:high[i+1],w.companion,y);
            }
            if (k+1<first+span) {
                h=p.l4.hi[(tile+1)*32+lane];
                m=p.l4.lo[(tile+1)*32+lane];
                offset=reinterpret_cast<const uint16_t*>(p.l4.meta)[(tile+1)*8+g];
            }
        }
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            if constexpr (!Half) mx_append(low[i],high[i]);
            mx_append(total[i],low[i]);
        }
    }
    #pragma unroll
    for (int i=0;i<Rows;++i) cache[(2*i+u)*32+lane]=total[i];
}
template<int Width,int Rows,int Pairs,ActivationLayout Layout=ActivationLayout::Ordinary,bool Fused=Width==D>
__device__ __forceinline__ float2 combine(Operands p,int col,int t,int n) {
    __shared__ float4 shared[Pairs][Rows*64];
    float4* cache=shared[threadIdx.x/64];
    const int u=(threadIdx.x/32)&1,lane=threadIdx.x&31;
    const bool half=p.align==2 || (Width==D && p.align==16 && col>=G0);
    if constexpr (Layout==ActivationLayout::Mixed) {
        static_assert(Width==D && Rows==8 && Fused);
        if (half) mixed_stripes<Rows,true>(p,col,t,n,cache);
        else mixed_stripes<Rows,false>(p,col,t,n,cache);
    } else if (half) stripes<Width,Rows,true,Layout,Fused>(p,col,t,n,cache);
    else stripes<Width,Rows,false,Layout,Fused>(p,col,t,n,cache);
    __syncthreads();
    float2 out{};
    #pragma unroll
    for (int i=0;i<Rows;i+=2) {
        if (i+u<Rows) {
            const float4* src=cache+(i+u)*64+lane;
            const auto v=q4::two_finish(src[0],src[32],p.align==2);
            if ((lane&3)==i/2) out=v;
        }
    }
    __syncthreads();
    return out;
}
struct Work {Input a;int alignment,groups,aligned_k,tiles,tasks;};
inline cudaError_t fallback(Work w,cudaStream_t s) {
    return q4::ordinary({w.a,w.alignment,w.a.n*(P/16+Gates)},s);
}
template<int Rows,ActivationLayout Layout,int KRows,bool Small>
__global__ void __launch_bounds__(128,expanded_rows<Layout> ? (Rows==4?4:Small?2:3):(Rows==8?2:3)) gdp_fused_in_proj_pack_d4_dual(Work work) {
    const auto& a=work.a;
    for (int r=blockIdx.x;r<a.n;r+=gridDim.x) {
        if constexpr (Layout==ActivationLayout::Aligned) aligned_read(a,r);
        else if constexpr (Layout==ActivationLayout::Mixed) prepare_mixed(a,r);
        else if constexpr (Layout==ActivationLayout::Expanded) tuple_read(a,r);
        else wide_prep<false,false,128,true>(a,r);
    }
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const uint8_t* exponents=expanded_rows<Layout> ? a.converted+size_t((a.n+1)&~1)*D*4:nullptr;
    if constexpr (Layout==ActivationLayout::Aligned) exponents=a.converted+size_t(a.n)*D*4;
    Operands p{q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,work.alignment,a.converted),
               exponents,Layout==ActivationLayout::Aligned ? exponents+size_t(a.n)*D:nullptr};
    int warp=threadIdx.x/32,lane=threadIdx.x&31;
    for (int job=blockIdx.x;job<work.tasks;job+=gridDim.x) {
        int col,r;
        float2 v{};
        if (job>=work.tiles) {
            int id=(job-work.tiles)*4+warp;
            ordered_gate<4>(a,(id/Gates)*4,id%Gates);
            continue;
        }
        if (Layout==ActivationLayout::Aligned && job<work.aligned_k) {
            int id=job*4+warp;
            constexpr int A=KRows;
            const int groups=(a.n+A-1)/A;
            const int t=(id%groups)*A;
            col=K0+(id/groups)*16;
            float2 sum[A]={};
            bool normal=true;
            #pragma unroll
            for (int i=0;i<A;++i)
                normal &= bool(p.mantissa[min(t+i,a.n-1)*D]&128);
            if (normal) aligned_k<A,true,(A==4)>(p,col,t,a.n,sum);
            else aligned_k<A,false,(A==4)>(p,col,t,a.n,sum);
            if constexpr (A==4)
                v=(lane&2) ? ((lane&1)?sum[3]:sum[2]) : ((lane&1)?sum[1]:sum[0]);
            else v=sum[0];
            r=(lane&3)<A ? t+(lane&3):a.n;
        } else {
            int id=(job-work.aligned_k)*2+warp/2;
            col=id/work.groups*16;
            if (Layout==ActivationLayout::Aligned && work.aligned_k && col>=K0) col+=V0-K0;
            int t=(id%work.groups)*Rows;
            // The combined output code uses a contiguous 15-bit column
            // and a 9-bit row. Its warp leader publishes it before the
            // existing coupled reduction and reads it after that barrier.
            constexpr bool stage=Rows==8 && expanded_rows<Layout> && !Small;
            __shared__ unsigned address[4];
            if constexpr (stage) if (!lane) address[warp]=(col<<9)|t;
            v=combine<D,Rows,2,Layout>(p,col,t,a.n);
            if constexpr (stage) {
                unsigned coord=address[warp];
                __syncwarp(); // Protect the next publication by this warp.
                col=int(coord>>9);
                t=coord&511;
            }
            int off=(lane&3)*2+(warp&1);
            r=off<Rows ? t+off:a.n;
        }
        if (r<a.n) {
            // Bound the tile offset to the signed 32-bit decoder domain
            // before indexing. The maximum is 512*18432-1.
            BF* out=a.out+(r*P+col+lane/4);
            out[0]=bf16(v.x);out[8]=bf16(v.y);
        }
    }
}
template<int Rows,ActivationLayout Layout,int KRows=1,bool Small=false>
cudaError_t input(Input a,int align,cudaStream_t s) {
    if constexpr (Layout!=ActivationLayout::Aligned) {
        if (align==16) {
            if (a.n==4) return input<4,ActivationLayout::Aligned,4>(a,align,s);
            // The four-row K implementation bounds partial groups with
            // the same min(t+i,n-1) loads and final row mask.
            if (a.n<8) return input<4,ActivationLayout::Aligned,4>(a,align,s);
            // Four K rows share exception factors; the eight-row outer
            // panel has its best utilization on complete decoder octets.
            if (a.n==8 || (a.n>=64 && !(a.n&7)))
                return input<8,ActivationLayout::Aligned,4>(a,align,s);
            return input<4,ActivationLayout::Aligned,4>(a,align,s);
        }
    }
    int groups=(a.n+Rows-1)/Rows,k=align==16 ? (V0-K0)/16:0;
    int ordered=k*((a.n+KRows-1)/KRows)/4,tiles=ordered+groups*(P/16-k)/2;
    Work w{a,align,groups,ordered,tiles,tiles+((a.n+3)/4)*(Gates/4)};
    return batch_launch<gdp_fused_in_proj_pack_d4_dual<Rows,Layout,KRows,Small>,128,fallback>(w,w.tasks,s);
}
template<int Rows,bool Contiguous,bool Fused=false>
__global__ void __launch_bounds__(64,4) gdp_wo_wide_write_d4_dual(Output a,int align) {
    __shared__ WideFactors f;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    Operands p{q4::setup(a.wo.fp8,a.x,D*O,align),nullptr,nullptr};
    int t=(blockIdx.x/OutTiles)*Rows,col=(blockIdx.x%OutTiles)*16;
    float2 v=combine<O,Rows,1,ActivationLayout::Ordinary,Fused>(p,col,t,a.n);
    if constexpr (Contiguous) {
        // A half warp owns exactly one 32-byte output sector. Map the
        // original two 8-channel fragments onto consecutive lanes before
        // the writer, with the FP32 sums untouched.
        #pragma unroll
        for (int start=0;start<Rows;start+=4) {
            int src=(lane&7)*4+start/2+lane/16;
            float lo=__shfl_sync(full,v.x,src),hi=__shfl_sync(full,v.y,src);
            int off=start+2*(lane/16)+warp;
            if (off<Rows && t+off<a.n)
                write_streams(a,f,t+off,col+(lane&15),(lane&8)?hi:lo);
        }
    } else {
        int off=(lane&3)*2+warp,r=t+off;
        if (off<Rows && r<a.n) {
            write_streams(a,f,r,col+lane/4,v.x);
            write_streams(a,f,r,col+lane/4+8,v.y);
        }
    }
    if (!a.next.read_logit) return;
    __shared__ int last;
    // A ticket owns at most four live panels: single rows through T4,
    // groups of two through T16, groups of four at larger widths.
    // A panel publishes one count per 16 output channels. Its last
    // CTA can normalize those rows without waiting for other panels.
    static_assert(OutTiles<256 && (Rows==1 || Rows==2 || Rows==4));
    int first=t,live=min(Rows,a.n-t);
    constexpr unsigned panel=255u;
    const unsigned shift=8*((t&7)/Rows);
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
        unsigned old=done.fetch_add(1u<<shift,cuda::memory_order_acq_rel);
        last=((old>>shift)&panel)==OutTiles-1;
    }
    __syncthreads();
    if (last) {
        for(int row=first+warp;row<first+live;row+=2) {
            size_t start=size_t(row)*D;
            float ss=row_warp_512(a.mixed+start,lane);
            normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
        }
    }
}
template<int Rows,bool Contiguous,bool Fused=false>
cudaError_t output(Output a,int align,cudaStream_t s) {
    if constexpr (Rows==1) if (a.n>4) return cudaErrorInvalidValue;
    gdp_wo_wide_write_d4_dual<Rows,Contiguous,Fused><<<(a.n+Rows-1)/Rows*OutTiles,64,0,s>>>(a,align);
    return cudaGetLastError();
}
} // namespace q4dual
