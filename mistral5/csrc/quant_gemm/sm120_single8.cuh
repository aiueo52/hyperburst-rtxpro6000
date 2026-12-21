#pragma once
// This path accepts one hardware N tile, including partial widths.
// Every K32 weight fragment feeds all live columns in one native QMMA.
// The 8-warp split is along the reduction dimension only.
namespace hbm5::tiles::single8 {
template<int K>
__device__ __forceinline__ void output(Hbm5Mx8 x,Hbm5Mx8 w,bf* out,int rows,int n,int tile) {
    float4 acc[1][1]={};
    wide<K>(acc,x,w,0,rows,tile);
    if(!finish_k<8>(acc[0]))return;
    const int r=2*(threadIdx.x&3),c=tile*16+((threadIdx.x&31)>>2);
    const auto v=acc[0][0];
    if(r<rows) {
        out[r*n+c]=bf16(v.x);
        out[r*n+c+8]=bf16(v.z);
    }
    if(r+1<rows) {
        out[(r+1)*n+c]=bf16(v.y);
        out[(r+1)*n+c+8]=bf16(v.w);
    }
}
template<int K>
__global__ void matrix(Hbm5Mx8 x,Hbm5Mx8 w,bf* out,int rows,int n) {
    output<K>(x,w,out,rows,n,blockIdx.x);
}
__global__ void hidden(Hbm5Mx8 x,Hbm5Mx8 w,uint8_t* y,uint8_t* sy,int rows) {
    const int col=blockIdx.x*32;
    float4 a[1][2]={};
    wide<3072>(a,x,w,0,rows,2*blockIdx.x);
    if(!finish_k<8>(a[0]))return;
    const int r=2*(threadIdx.x&3);
    const auto lo=a[0][0],hi=a[0][1];
    emit_activation<false>(lo.x,lo.z,hi.x,hi.z,r<rows?r:-1,12288,col,y,sy);
    emit_activation<false>(lo.y,lo.w,hi.y,hi.w,r+1<rows?r+1:-1,12288,col,y,sy);
}
// Two 128-thread reductions per CTA for the 132 BF16 indexer outputs.
// Share each aligned BF16 weight vector across all eight live queries.
__device__ __forceinline__ void indexer(five::Args v,int pair) {
    const int group=threadIdx.x/128,tid=threadIdx.x&127,j=2*pair+group;
    const bf* w=(j<128?v.ik+j*3072:v.iw+(j-128)*3072);
    float q[8]={};
    #pragma unroll 1
    for(int k=tid;k<384;k+=128) {
        const auto f=reinterpret_cast<const B8*>(w)[k];
        #pragma unroll
        for(int r=0;r<8;++r) {
            const auto z=reinterpret_cast<const B8*>(v.x+min(r,v.a.rows-1)*3072)[k];
            #pragma unroll
            for(int i=0;i<8;++i)q[r]=fmaf(float(f.x[i]),float(z.x[i]),q[r]);
        }
    }
    __shared__ float sum[2][8][4];
    #pragma unroll
    for(int r=0;r<8;++r) {
        const float a=warp_sum(q[r]);
        if(!(tid&31))sum[group][r][tid/32]=a;
    }
    __syncthreads();
    if(tid<v.a.rows) {
        const auto* s=sum[group][tid];
        const float a=(s[0]+s[2])+(s[1]+s[3]);
        if(j<128)v.ko[tid*128+j]=bf16(a);
        else v.wo[tid*4+j-128]=bf16(a);
    }
}
__global__ void joined(five::Args v) {
    const int i=blockIdx.x;
    if(i>=288)return indexer(v,i-288);
    const auto& a=v.a;
    const bool q=i<256,k=i<272;
    output<3072>(a.input,q?a.q:k?a.k:a.v,q?a.qo:k?a.ko:a.vo,
                 a.rows,q?4096:256,q?i:i%16);
}
} // namespace hbm5::tiles::single8

extern "C" cudaError_t hbm5_mx8_single8(Hbm5Mx8 x,Hbm5Mx8 w,void* out,
                                          int m,int n,int k,cudaStream_t s) {
    using namespace hbm5::tiles;
    if(m<1 || m>8 || !out || (uintptr_t(out)&1) || !address_ok(x) ||
       !address_ok(w) || !supported(n,k)) return cudaErrorInvalidValue;
    auto launch=[&]<int K>() {
        single8::matrix<K><<<n/16,256,0,s>>>(x,w,static_cast<hbm5::bf*>(out),m,n);
    };
    if(k==3072)launch.template operator()<3072>();
    else if(k==4096)launch.template operator()<4096>();
    else if(k==6144)launch.template operator()<6144>();
    else launch.template operator()<12288>();
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_dense_single8(Hbm5Mx8 x,Hbm5FeedForward w,void* out,
                                             int m,void* scratch,size_t bytes,cudaStream_t s) {
    using namespace hbm5;
    constexpr int h=12288;
    if (m<1 || m>8 || !out || (uintptr_t(out)&1) || !tiles::address_ok(x) ||
        !tiles::address_ok(w.w1) || !tiles::address_ok(w.w2) ||
        !valid_workspace(scratch,bytes,hbm5_ffn_workspace_bytes(m,h))) return cudaErrorInvalidValue;
    auto* data=static_cast<uint8_t*>(scratch);
    auto* scale=data+size_t(m)*h;
    if(!tiles::address_ok({data,scale}))return cudaErrorInvalidValue;
    tiles::single8::hidden<<<h/32,256,0,s>>>(x,w.w1,data,scale,m);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    return hbm5_mx8_single8({data,scale},w.w2,out,m,3072,h,s);
}

extern "C" cudaError_t hbm5_dsa_five_single8(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,const void* src,const void* wk,const void* ww,
              void* key,void* weight,int n,cudaStream_t stream) {
    using namespace hbm5::tiles;
    using hbm5::bf;
    if(n<1 || n>8 || !address_ok(x) || !address_ok(q) || !address_ok(k) || !address_ok(v) ||
       !qo || !ko || !vo || !key || !weight || !src || !wk || !ww ||
       ((uintptr_t(qo)|uintptr_t(ko)|uintptr_t(vo)|uintptr_t(key)|uintptr_t(weight))&1) ||
       ((uintptr_t(src)|uintptr_t(wk)|uintptr_t(ww))&15)) return cudaErrorInvalidValue;
    void* out[5]={qo,ko,vo,key,weight};
    for(int i=0;i<5;++i)
        for(int j=0;j<i;++j)if(out[i]==out[j])return cudaErrorInvalidValue;
    five::Args args{{x,q,k,v,static_cast<bf*>(qo),static_cast<bf*>(ko),static_cast<bf*>(vo),n},
        static_cast<const bf*>(src),static_cast<const bf*>(wk),static_cast<const bf*>(ww),
        static_cast<bf*>(key),static_cast<bf*>(weight)};
    single8::joined<<<288+66,256,0,stream>>>(args);
    return cudaGetLastError();
}
