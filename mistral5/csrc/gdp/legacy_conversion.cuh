#pragma once
// Historical conversion ABI only. No inference kernels.
namespace tier {
using d4::L4Weight;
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
        const unsigned bits=(d4::l4_tiny(v.x)>>7)|(d4::l4_tiny(v.y)>>6)|
                            (d4::l4_tiny(v.z)>>5)|(d4::l4_tiny(v.w)>>4);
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
            const unsigned record=reinterpret_cast<const uint16_t*>(records)[index];
            e-=((record>>4)&15)|((record>>8)&240u);
        }
    }
    return {h,n,int(e+exponent)};
}
} // namespace tier
namespace coupled {
using tier::Digits;
__device__ __forceinline__ unsigned quartet(Digits w,unsigned perm) {
    unsigned n=__byte_perm(w.lo,w.lo>>4,0x5140u)&0x0f0f0f0fu;
    auto v=d4::l4_digits<true>((w.hi&0x87878787u)|0x38383838u,n,0);
    return __byte_perm(v.x,v.y,perm);
}
} // namespace coupled
namespace lane_cache {
struct Views {uint16_t* half;};
__device__ __forceinline__ unsigned expand(unsigned tag) {
    unsigned hi=(tag&128u)|((tag>>4)&7u)|0x38;
    uint2 z=d4::l4_digits<true>(hi,tag&15u,0);
    return (z.x&255u)|((z.y&255u)<<8);
}
} // namespace lane_cache
namespace paired_codes {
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
} // namespace paired_codes
namespace wo_lanes {
using lane_cache::Views;
using lane_cache::expand;
__global__ void fill_wo(Hbm5Fp8W w,Views out,unsigned* failures) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    const int c=i/O,k=(i%O)/32,p=lane&3,g=lane/4;
    auto m=q4::setup(w,nullptr,D*O,0).l4;
    auto v=tier::digits(m,c/16*(O/32)+k,c&15,lane);
    const int b=p^(g>>1);
    const unsigned h=v.hi>>(8*b);
    unsigned bits=(h&128)|((h&7)<<4)|((v.lo>>(4*b))&15);
    const unsigned pair=expand(bits);
    unsigned perm=0x4400u+b*0x1111u;
    if(v.e<=0 || v.e>=255 || __byte_perm(pair,0,0x1100)!=coupled::quartet(v,perm))atomicAdd(failures,1u);
    out.half[i]=uint16_t(bits|(unsigned(v.e)<<8));

}
} // namespace wo_lanes
