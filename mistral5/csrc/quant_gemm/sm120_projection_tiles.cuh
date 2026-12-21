#pragma once
#include "sm120_tiles.cuh"
namespace hbm5::tiles {
__global__ void to_tiles(Hbm5Mx8 w,uint4* data,uint8_t* factors,int n,int k) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const int tile=blockIdx.x*4+threadIdx.x/32,count=k/32,band=tile/count,j=tile%count;
    if (band>=n/16) return;
    const int a=band*16+g;
    auto z=load_mx_a<false>(w.data,w.scale,k,a,a+8,j);
    data[tile*32+lane]=make_uint4(z.lo0,z.lo1,z.hi0,z.hi1);
    if(p<2) factors[((band*(count/4)+j/4)*16+2*g+p)*4+(j&3)]=uint8_t(z.scale);
}

// Process all eight K partials independently within one warp. The
// single- and multi-warp kernels assign identical terms to each bin.
template<int K,int F>
__device__ __forceinline__ void local8(float4 (&out)[F],Hbm5Mx8 x,Hbm5Mx8 w,int base,int n,int tile) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const uint4* __restrict__ data=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* __restrict__ scales=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    float4 bins[8][F]={};
    #pragma unroll 1
    for(int j=0;j<K/32;j+=8) {
        #pragma unroll
        for(int z=0;z<8;++z) {
            auto b=load_mx_b(x,K,min(base+g,n-1),j+z);
            #pragma unroll
            for (int i=0;i<F;++i) {
                const auto f=data[(j+z)*32+i*K];
                const unsigned s=scales[((j+z)/4)*16+i*K/8]>>(8*(z&3));
                mx_product<false>(bins[z][i],AFrag{f.x,f.y,f.z,f.w,s},b);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<F;++i) {
        out[i]=bins[0][i];
        #pragma unroll
        for(int z=1;z<8;++z)mx_append(out[i],bins[z][i]);
    }
}
template<int K,int Width,int Iter,bool Act>
__global__ void thin(Hbm5Mx8 x,Hbm5Mx8 w,void* out,uint8_t* sy,int rows,int n) {
    constexpr int F=Act?2:1;
    int work=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(work>=rows*(n/(F*16))) return;
    const int row=work%rows,tile=work/rows*F;
    const int p=threadIdx.x&3,g=(threadIdx.x&31)>>2,a=tile*16+g;
    auto v=narrow<K,Iter,Width>(x,w,row,tile);
    if constexpr(Act) {
        auto z=narrow<K,Iter,Width>(x,w,row,tile+1);
        emit_activation<false>(v.x,v.y,z.x,z.y,p?-1:row,n,tile*16,static_cast<uint8_t*>(out),sy);
    } else if (!p) {
        put<false>(out,row*n+a,v.x);
        put<false>(out,row*n+a+8,v.y);
    }
}
// Width 32. Four warps cover the four consecutive groups of eight
// elements in a block. Offsets select the packed pair in one lane.
template<int Byte>
__device__ __forceinline__ void octet(float4& v,const unsigned* w,const uint8_t* x,
                                       unsigned mask,unsigned sw,unsigned sx) {
    const unsigned shift=16*(threadIdx.x&1);
    uint4 a{(w[Byte*128]>>shift)&65535u,(w[Byte*128+1]>>shift)&65535u,0,0};
    unsigned b=*reinterpret_cast<const unsigned short*>(x+Byte*32);
    columns::partial<Byte>(v,a,b&mask,0,sw,sx);
}
template<int K,int Iter>
__global__ void split4(Hbm5Mx8 x,Hbm5Mx8 w,bf* out,int rows,int n) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3,warp=threadIdx.x/32;
    const int row=blockIdx.x%rows,tile=blockIdx.x/rows;
    const unsigned mask=p==g/2 ? 0xffu<<(8*(g&1)):0;
    const auto* ptr=reinterpret_cast<const unsigned*>(w.data)+tile*K*4+g*16+(warp&1)*8+(p>>1)*4+(warp>>1)*2;
    const auto* scale=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    const auto* b=x.data+row*K+warp*8+p*2;
    const auto* sx=reinterpret_cast<const unsigned*>(x.scale)+row*(K/128);
    float4 acc{};
    #pragma unroll Iter
    for(int j=0;j<K/128;++j) {
        const auto* base=ptr+j*512;
        const auto* y=b+j*128;
        unsigned sa=scale[j*16],sb=sx[j];
        octet<0>(acc,base,y,mask,sa,sb);
        octet<1>(acc,base,y,mask,sa,sb);
        octet<2>(acc,base,y,mask,sa,sb);
        octet<3>(acc,base,y,mask,sa,sb);
    }
    __shared__ float4 tmp[3][32];
    if(warp)tmp[warp-1][lane]=acc;
    __syncthreads();
    if(warp) return;
    float4 second=tmp[0][lane];
    mx_append(acc,tmp[1][lane]);
    mx_append(second,tmp[2][lane]);
    mx_append(acc,second);
    auto pair=mx8_fold(acc);
    if(!p) {out[row*n+tile*16+g]=bf16(pair.x);out[row*n+tile*16+g+8]=bf16(pair.y);}
}
template<int K,int Pack,bool Act,bool Local,bool Swap>
__global__ void batch(Hbm5Mx8 x,Hbm5Mx8 w,void* out,uint8_t* sy,int rows,int n) {
    constexpr int F=Act?2:1;
    const int units=(rows+Pack*8-1)/(Pack*8);
    const int tiles=n/(F*16);
    const int work=Local?blockIdx.x*(blockDim.x/32)+threadIdx.x/32:blockIdx.x;
    if(work>=units*tiles) return;
    const int tile=(Swap?work/units:work%tiles)*F;
    const int first=(Swap?work%units:work/tiles)*Pack*8;
    const int p=threadIdx.x&3,g=(threadIdx.x&31)>>2;
    float4 z[Pack][F]={};
    if constexpr(Local) {
        static_assert(Pack==1);
        local8<K>(z[0],x,w,first,rows,tile);
    } else {
        wide<K>(z,x,w,first,rows,tile);
        if(!finish_tiles(z)) return;
    }
    #pragma unroll
    for(int i=0;i<Pack;++i) {
        int t=first+i*8+2*p;
        const auto v=z[i][0];
        if constexpr(Act) {
            const auto q=z[i][1];
            emit_activation<false>(v.x,v.z,q.x,q.z,t<rows?t:-1,n,tile*16,static_cast<uint8_t*>(out),sy);
            emit_activation<false>(v.y,v.w,q.y,q.w,t+1<rows?t+1:-1,n,tile*16,static_cast<uint8_t*>(out),sy);
        } else {
            const size_t a=t*n+tile*16+g;
            if(t<rows) {put<false>(out,a,v.x);put<false>(out,a+8,v.z);}
            if(t+1<rows) {put<false>(out,a+n,v.y);put<false>(out,a+n+8,v.w);}
        }
    }
}
} // namespace hbm5::tiles
