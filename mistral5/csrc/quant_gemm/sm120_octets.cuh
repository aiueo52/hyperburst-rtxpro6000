#pragma once
namespace hbm5::octa {
// Each K32 block has 4 octets. Each pair of adjacent input positions is
// consumed by a single lane. Pack four consecutive K32 blocks into one
// uint4 without duplicating either data or exponents.
__device__ __forceinline__ unsigned pair(Hbm5Mx8 w,int k,int tile,int j,int octet) {
    int lane=threadIdx.x&31,p=lane&3,g=lane>>2;
    const auto* ptr=reinterpret_cast<const unsigned*>(w.data)+tile*k*4+g*16+
                 (octet&1)*8+(p>>1)*4+(octet>>1)*2+j*128;
    int shift=16*(p&1);
    return ((ptr[0]>>shift)&65535u)|((ptr[1]>>shift)<<16);
}
__global__ void arrange(Hbm5Mx8 w,uint4* dst,int k) {
    int lane=threadIdx.x&31,z=blockIdx.x*4+threadIdx.x/32;
    int m=k/128,j=z%m,octet=(z/m)&3,tile=z/(4*m);
    dst[z*32+lane]=make_uint4(pair(w,k,tile,4*j,octet),pair(w,k,tile,4*j+1,octet),
                              pair(w,k,tile,4*j+2,octet),pair(w,k,tile,4*j+3,octet));
}
__global__ void check_pack(Hbm5Mx8 raw,const uint4* data,int k,unsigned* faults) {
    int i=blockIdx.x*128+threadIdx.x,lane=i&31;
    int z=i>>5,m=k/128,octet=(z/m)&3,tile=z/(4*m),r=16*tile+lane/4;
    const auto v=data[i];
    #pragma unroll
    for(int j=0;j<4;++j) {
        auto d=j==0?v.x:j==1?v.y:j==2?v.z:v.w;
        int index=(z%m)*128+32*j+octet*8+2*(lane&3);
        const auto* source=raw.data+r*k+index;
        unsigned a=source[0]|(source[1]<<8);
        unsigned b=source[8*k]|(source[8*k+1]<<8);
        if(d!=(a|(b<<16)))atomicAdd(faults,1u);
    }
}
template<int K,int I,int Rows,int F,int Split>
__device__ __forceinline__ void visit(float4 (&acc)[Rows][F],uint4 (&a)[F][4/Split],const uint8_t* x,
                    const unsigned (&sw)[F],const unsigned (&sx)[Rows],unsigned mask) {
    #pragma unroll
    for(int o=0;o<4/Split;++o) {
        unsigned val[Rows];
        #pragma unroll
        for(int m=0;m<Rows;++m)val[m]=*reinterpret_cast<const unsigned short*>(x+m*K+I*32+o*Split*8)&mask;
        #pragma unroll
        for(int i=0;i<F;++i) {
            uint4 v=a[i][o];
            unsigned d=I==0?v.x:I==1?v.y:I==2?v.z:v.w;
            uint4 frag{d&0xffffu,d>>16,0,0};
            #pragma unroll
            for(int m=0;m<Rows;++m)columns::partial<I>(acc[m][i],frag,val[m],0,sw[i],sx[m]);
        }
    }
}
template<int K,int Rows,int Width,bool Act,int Unroll,bool Packed,bool Marked=false>
__global__ void __launch_bounds__(Width*4,1) compute(Hbm5Mx8 x,Hbm5Mx8 w,void* out,uint8_t* sy,int rows,int n) {
    constexpr int F=Act?2:1,Split=Width/8;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3,warp=threadIdx.x>>5;
    const int groups=rows/Rows,first=blockIdx.x%groups*Rows,tile=blockIdx.x/groups*F;
    if constexpr(Marked) {
        static_assert(Packed && Rows==1);
        int off=first*n+tile*16;
        bool selected=false;
        if(!threadIdx.x) {
            if constexpr(Act)selected=sy[off/32]==255;
            else selected=__bfloat16_as_ushort(static_cast<bf*>(out)[off])==0x7fc1;
        }
        if(!__syncthreads_or(selected))return;
    }
    const unsigned mask=p==g/2 ? 0xffu<<(8*(g&1)):0;
    const auto* data=reinterpret_cast<const uint4*>(w.data)+tile*K+warp*(K/4)+lane;
    const auto* scale=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    const auto* b=x.data+first*K+warp*8+p*2;
    const auto* sx=reinterpret_cast<const unsigned*>(x.scale)+first*(K/128);
    float4 acc[Rows][F]={};
    #pragma unroll Unroll
    for(int j=0;j<K/128;++j) {
        unsigned sa[F],sb[Rows];
        uint4 weight[F][4/Split];
        #pragma unroll
        for(int i=0;i<F;++i) {
            sa[i]=scale[j*16+i*(K/8)];
            #pragma unroll
            for(int o=0;o<4/Split;++o) {
                if constexpr(Packed)weight[i][o]=data[j*32+i*K+o*Split*(K/4)];
                else{
                    int r=tile+i,q=warp+o*Split;
                    weight[i][o]=make_uint4(pair(w,K,r,j*4,q),pair(w,K,r,j*4+1,q),
                                              pair(w,K,r,j*4+2,q),pair(w,K,r,j*4+3,q));
                }
            }
        }
        #pragma unroll
        for(int m=0;m<Rows;++m)sb[m]=sx[j+m*(K/128)];
        const auto* at=b+j*128;
        visit<K,0,Rows,F,Split>(acc,weight,at,sa,sb,mask);
        visit<K,1,Rows,F,Split>(acc,weight,at,sa,sb,mask);
        visit<K,2,Rows,F,Split>(acc,weight,at,sa,sb,mask);
        visit<K,3,Rows,F,Split>(acc,weight,at,sa,sb,mask);
    }
    __shared__ float4 temp[Split-1][Rows][F][32];
    if(warp) {
        #pragma unroll
        for(int m=0;m<Rows;++m){
            #pragma unroll
            for(int i=0;i<F;++i)temp[warp-1][m][i][lane]=acc[m][i];
        }
    }
    __syncthreads();
    if(warp)return;
    #pragma unroll
    for(int m=0;m<Rows;++m){
        float2 z[F];
        #pragma unroll
        for(int i=0;i<F;++i) {
            auto second=temp[0][m][i][lane];
            if constexpr(Split==4){
                mx_append(acc[m][i],temp[1][m][i][lane]);
                mx_append(second,temp[2][m][i][lane]);
            }
            mx_append(acc[m][i],second);
            z[i]=mx8_fold(acc[m][i]);
        }
        if constexpr(Act)
            emit_activation<false>(z[0].x,z[0].y,z[1].x,z[1].y,p?-1:first+m,n,tile*16,
                                    static_cast<uint8_t*>(out),sy);
        else if(!p){
            auto* y=static_cast<bf*>(out)+(first+m)*n+tile*16;
            y[g]=bf16(z[0].x);y[g+8]=bf16(z[0].y);
        }
    }
}
template<int K,int Rows,int Width,bool Act,int Iter,bool Packed=true>
inline cudaError_t run(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,int m,int n,cudaStream_t s) {
    if(m%Rows)return cudaErrorInvalidValue;
    compute<K,Rows,Width,Act,Iter,Packed><<<m/Rows*(n/(Act?32:16)),Width*4,0,s>>>(x,w,y,sy,m,n);
    return cudaGetLastError();
}
} // namespace hbm5::octa
