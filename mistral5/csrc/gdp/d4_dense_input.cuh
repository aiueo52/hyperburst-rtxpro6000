#pragma once
namespace q4d {
// Transpose each K32 activation onto the D4 weight order. Lanes (g,p)
// own K positions 8u + 2p and 8u + 2p+1 in their respective B words.
// Exact two-digit pairs cover all normal E4M3 exponents. The remaining
// tiny activations round once to the nearest 1/8192 of the block scale.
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
        const unsigned m=tiny ? min(127u,__float2uint_rn(fabsf(x[i])*__uint_as_float((274-e)<<23))) : (raw&127u);
        const unsigned h=((raw>>8)&128u)|((tiny?0u:14-d)<<3)|(m>>4);
        const auto v=d4::l4_digits<false>(h,m&15,tiny ? 128:0);
        const int c=col+i;
        const unsigned at=off*64+((c>>1)&3)*16+(c&1)*4+((c>>3)&3);
        dst[at]=v.x;
        dst[at+8]=v.y;
    }
}
} // namespace q4d
