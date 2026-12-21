#pragma once
// Turbo-only decode. Each weight fragment serves two or four live n8
// groups while resident in registers. Never issue an empty n8 tile.
// Keep one accumulator for each K32 chain j mod 8, and append the
// seven additional chains in the same order as the single8 kernels.
namespace hbm5::tiles::wide8 {
struct Matrix {
    Hbm5Mx8 x,w;
    void* out;
    uint8_t* sy;
    int rows,n,k;
};

template<int Pack,bool Act>
__global__ void __launch_bounds__(256,2) panel(Matrix a,five::Args joined) {
    constexpr int F=Act?2:1;
    const int groups=(a.rows+Pack*8-1)/(Pack*8);
    const int id=blockIdx.x/groups;
    const int first=(blockIdx.x%groups)*(Pack*8);
    int tile=id*F;
    if constexpr(!Act) {
        if(joined.a.input.data) {
            if(id>=288) {
                const int task=blockIdx.x-288*groups;
                const int start=(task/66)*8;
                joined.a.rows=min(8,a.rows-start);
                joined.x+=start*3072;
                joined.ko+=start*128;
                joined.wo+=start*4;
                single8::indexer(joined,task%66);
                return;
            }
            const bool q=id<256,k=id<272;
            const auto& v=joined.a;
            a.w=q?v.q:k?v.k:v.v;
            a.out=q?v.qo:k?v.ko:v.vo;
            a.n=q?4096:256;
            tile=q?id:id%16;
        }
    }
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,p=lane&3,g=lane>>2;
    const int k=Act?3072:a.k;
    const int valid=(a.rows-first+7)/8;
    const auto* data=reinterpret_cast<const uint4*>(a.w.data)+tile*k+lane;
    const auto* sf=reinterpret_cast<const unsigned*>(a.w.scale)+tile*(k/8)+2*g+(p&1);
    float4 acc[Pack][F]={};
    #pragma unroll 1
    for(int j=warp;j<k/32;j+=8) {
        BFrag b[Pack];
        #pragma unroll
        for(int q=0;q<Pack;++q)
            if(q<valid)b[q]=load_mx_b(a.x,k,min(first+8*q+g,a.rows-1),j);
        #pragma unroll
        for(int f=0;f<F;++f) {
            const auto w=data[j*32+f*k];
            const unsigned e=sf[(j/4)*16+f*(k/8)]>>(8*(warp&3));
            const AFrag wa{w.x,w.y,w.z,w.w,e};
            #pragma unroll
            for(int q=0;q<Pack;++q)if(q<valid)mx_product<false>(acc[q][f],wa,b[q]);
        }
    }
    // Warp q reduces and writes n8 group q. No workspace allocation,
    // CTA-wide atomics, or device-wide synchronization.
    __shared__ float4 partial[8][Pack][F][32];
    #pragma unroll
    for(int q=0;q<Pack;++q) {
        #pragma unroll
        for(int f=0;f<F;++f)partial[warp][q][f][lane]=acc[q][f];
    }
    __syncthreads();
    if(warp>=Pack || warp>=valid)return;
    float4 y[F];
    #pragma unroll
    for(int f=0;f<F;++f) {
        y[f]=partial[0][warp][f][lane];
        #pragma unroll
        for(int h=1;h<8;++h)mx_append(y[f],partial[h][warp][f][lane]);
    }
    const int r=first+8*warp+2*p,c=tile*16;
    if constexpr(Act) {
        const auto l=y[0],u=y[1];
        auto* out=static_cast<uint8_t*>(a.out);
        emit_activation<false>(l.x,l.z,u.x,u.z,r<a.rows?r:-1,a.n,c,out,a.sy);
        emit_activation<false>(l.y,l.w,u.y,u.w,r+1<a.rows?r+1:-1,a.n,c,out,a.sy);
    } else {
        auto* out=static_cast<bf*>(a.out);
        if(r<a.rows) {
            out[r*a.n+c+g]=bf16(y[0].x);
            out[r*a.n+c+g+8]=bf16(y[0].z);
        }
        if(r+1<a.rows) {
            out[(r+1)*a.n+c+g]=bf16(y[0].y);
            out[(r+1)*a.n+c+g+8]=bf16(y[0].w);
        }
    }
}

template<bool Act>
cudaError_t launch(Matrix a,cudaStream_t stream,five::Args qkv={}) {
    constexpr int width=Act?32:16;
    const int slabs=qkv.a.input.data?288:a.n/width;
    const int extra=qkv.x?66*((a.rows+7)/8):0;
    if(a.rows<=16 || (!Act && !qkv.a.input.data && a.n<=512 && a.rows<=64))
        panel<2,Act><<<slabs*((a.rows+15)/16)+extra,256,0,stream>>>(a,qkv);
    else
        panel<4,Act><<<slabs*((a.rows+31)/32)+extra,256,0,stream>>>(a,qkv);
    return cudaGetLastError();
}
inline bool valid_qkv(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,void* qo,void* ko,
                      void* vo,int rows) {
    return rows>=9 && rows<=256 && address_ok(x) && address_ok(q) && address_ok(k) && address_ok(v)
         && qo && ko && vo && qo!=ko && qo!=vo && ko!=vo &&
         !((uintptr_t(qo)|uintptr_t(ko)|uintptr_t(vo))&1);
}
} // namespace hbm5::tiles::wide8

extern "C" cudaError_t hbm5_mx8_wide8(Hbm5Mx8 x,Hbm5Mx8 w,void* out,
                                         int m,int n,int k,cudaStream_t s) {
    using namespace hbm5::tiles;
    if(m<9 || m>256 || !out || (uintptr_t(out)&1) || !address_ok(x) ||
       !address_ok(w) || !supported(n,k))return cudaErrorInvalidValue;
    return wide8::launch<false>({x,w,out,nullptr,m,n,k},s);
}

extern "C" cudaError_t hbm5_dense_wide8(Hbm5Mx8 x,Hbm5FeedForward w,void* out,
                                           int m,void* scratch,size_t bytes,cudaStream_t s) {
    using namespace hbm5;
    constexpr int h=12288;
    if(m<9 || m>256 || !out || (uintptr_t(out)&1) || !tiles::address_ok(x) ||
       !tiles::address_ok(w.w1) || !tiles::address_ok(w.w2) ||
       !valid_workspace(scratch,bytes,hbm5_ffn_workspace_bytes(m,h)))return cudaErrorInvalidValue;
    auto* data=static_cast<uint8_t*>(scratch);
    auto* scale=data+size_t(m)*h;
    if(!tiles::address_ok({data,scale}))return cudaErrorInvalidValue;
    const auto e=tiles::wide8::launch<true>({x,w.w1,data,scale,m,h,3072},s);
    if(e!=cudaSuccess)return e;
    return hbm5_mx8_wide8({data,scale},w.w2,out,m,3072,h,s);
}

extern "C" cudaError_t hbm5_dsa_qkv_wide8(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,int n,cudaStream_t stream) {
    using namespace hbm5::tiles;
    using hbm5::bf;
    if(!wide8::valid_qkv(x,q,k,v,qo,ko,vo,n))return cudaErrorInvalidValue;
    five::Args args{{x,q,k,v,static_cast<bf*>(qo),static_cast<bf*>(ko),static_cast<bf*>(vo),n},
                    nullptr,nullptr,nullptr,nullptr,nullptr};
    return wide8::launch<false>({x,q,qo,nullptr,n,4096,3072},stream,args);
}

extern "C" cudaError_t hbm5_dsa_five_wide8(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,const void* src,const void* wk,const void* ww,
              void* key,void* weight,int n,cudaStream_t stream) {
    using namespace hbm5::tiles;
    using hbm5::bf;
    if(!wide8::valid_qkv(x,q,k,v,qo,ko,vo,n) || !key || !weight || !src || !wk || !ww ||
       ((uintptr_t(key)|uintptr_t(weight))&1) || ((uintptr_t(src)|uintptr_t(wk)|uintptr_t(ww))&15))
        return cudaErrorInvalidValue;
    if(key==weight || key==qo || key==ko || key==vo || weight==qo || weight==ko || weight==vo)
        return cudaErrorInvalidValue;
    five::Args args{{x,q,k,v,static_cast<bf*>(qo),static_cast<bf*>(ko),static_cast<bf*>(vo),n},
        static_cast<const bf*>(src),static_cast<const bf*>(wk),static_cast<const bf*>(ww),
        static_cast<bf*>(key),static_cast<bf*>(weight)};
    return wide8::launch<false>({x,q,qo,nullptr,n,4096,3072},stream,args);
}
