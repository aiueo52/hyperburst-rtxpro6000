#include "sm120_prefill.cuh"
#include "sm120_panel.cuh"
#include "sm120_dsa_qkv.cuh"
#include "sm120_five.cuh"
#include "m5_tiles.h"
#include "sm120_stripes.cuh"
#include "sm120_octets.cuh"
#include "sm120_fp8.cuh"
#include "sm120_wide_mx.cuh"
#include "sm120_guard8.cuh"
#include "sm120_joint8.cuh"
#include "sm120_prefix_project.cuh"
#include "sm120_long_mx.cuh"
#include "sm120_short_mx.cuh"

namespace hbm5 {
namespace {

// Legacy linear API. Size the second grid dimension to the requested
// number of rows. A warp still uses the same eight-wide FP32 dot.
__device__ __forceinline__ void store_linear(void* y,size_t i,float x,bool output_f32) {
    if(output_f32) put<true>(y,i,x);
    else put<false>(y,i,x);
}

__global__ void bf_vector_kernel(const bf* x,const bf* w,void* y,int n,int k,bool output_f32) {
    const int out=blockIdx.x*4+threadIdx.x/32;
    if (out>=n) return;
    const size_t row=blockIdx.y;
    float acc[1]={};
    bf_dot<1>(x+row*k,w+size_t(out)*k,k,acc);
    if (!(threadIdx.x&31)) store_linear(y,row*n+out,acc[0],output_f32);
}

// Underfilled tiles use K columns as independent strands of a single
// dot. Four-token tiles use successive column pairs in K order.

// One warp per output tile and query, interleaving adjacent queries
// so repeated reads of the same output rows arrive together.
namespace columns {
using hbm5::columns::direct;
using hbm5::columns::partial;
using hbm5::columns::aligned;
template<int Width,int Iter,bool Activation>
__global__ void interleaved(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,
                              int rows,int n,int k) {
    constexpr int step=Activation?32:16;
    const int work=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (work>=rows*(n/step)) return;
    const int row=work%rows;
    const int base=work/rows*step;
    const int lane=threadIdx.x&31, a=base+(lane>>2);
    const auto first=direct<Width,Iter>(x,w,row,a,k);
    if constexpr (Activation) {
        const auto second=direct<Width,Iter>(x,w,row,a+16,k);
        emit_activation<false>(first.x,first.y,second.x,second.y,
            lane%4 ? -1:row,n,base,static_cast<uint8_t*>(y),sy);
    } else if (!(lane&3)) {
        size_t offset=size_t(row)*n+a;
        put<false>(y,offset,first.x);
        put<false>(y,offset+8,first.y);
    }
}

// For narrow output grids, four warps can process disjoint eight-term
// slices in parallel and perform the same logical reduction after one barrier.
template<int Byte,int Width,int Split>
__device__ __forceinline__ void slice(float4* acc,const uint8_t* ptr,const uint8_t* x,
                                     int count,unsigned mask,unsigned sa,unsigned sb) {
    int p=threadIdx.x&3;
    #pragma unroll
    for(int i=0;i<4/Split;++i) {
        const auto* a=ptr+Byte*32+i*Split*8+p*2;
        uint4 w=make_uint4(*reinterpret_cast<const unsigned short*>(a),
                           *reinterpret_cast<const unsigned short*>(a+8*32*count),0,0);
        unsigned b=*reinterpret_cast<const unsigned short*>(x+Byte*32+i*Split*8+p*2);
        partial<Byte>(acc[Width==32?i:0],w,b&mask,0,sa,sb);
    }
}
template<int Width,int Split,int Iter,bool Swizzled>
__global__ void bands(Hbm5Mx8 x,Hbm5Mx8 weight,
                       bf* out,int m,int n,int k) {
    static_assert(Split==2 || (Width==32 && Split==4));
    int work=blockIdx.x;
    int row=Swizzled ? work%m:work/(n/16);
    int tile=Swizzled ? work/m:work%(n/16);
    int lane=threadIdx.x%32, warp=threadIdx.x/32,g=lane>>2,p=lane&3;
    int count=k/32;
    unsigned mask=p==g/2 ? 0xffu<<(8*(g&1)):0;
    const auto* d=weight.data+size_t(tile*16+g)*k+warp*8;
    const auto* w=reinterpret_cast<const unsigned*>(weight.scale+size_t(tile*16+g+8*(p&1))*count);
    const auto* b=x.data+size_t(row)*k+warp*8;
    const auto* sx=reinterpret_cast<const unsigned*>(x.scale+size_t(row)*count);
    float4 acc[Width==32?4/Split:1]={};
    #pragma unroll Iter
    for(int j=0;j<count/4;++j) {
        unsigned sa=w[j], sb=sx[j];
        const auto* base=d+j*128;
        const auto* y=b+j*128;
        slice<0,Width,Split>(acc,base,y,count,mask,sa,sb);
        slice<1,Width,Split>(acc,base,y,count,mask,sa,sb);
        slice<2,Width,Split>(acc,base,y,count,mask,sa,sb);
        slice<3,Width,Split>(acc,base,y,count,mask,sa,sb);
    }
    if constexpr (Width==32 && Split==2) mx_append(acc[0],acc[1]);
    __shared__ float4 sums[Split][32];
    if (warp) sums[warp][lane]=acc[0];
    __syncthreads();
    if (!warp) {
        float4 other=sums[1][lane];
        if constexpr(Split==4) {
            mx_append(acc[0],sums[2][lane]);
            mx_append(other,sums[3][lane]);
        }
        mx_append(acc[0],other);
        auto v=mx8_fold(acc[0]);
        if (!p) {out[size_t(row)*n+tile*16+g]=bf16(v.x); out[size_t(row)*n+tile*16+g+8]=bf16(v.y);}
    }
}

} // namespace columns

template<int Width,bool Activation>
__global__ void mx8_project(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,
                             int rows,int n,int k,int chunk) {
    constexpr int frags=Activation ? 2:1, tile_n=frags*16;
    constexpr int stride=Width==1 ? 4:1;
    const int tile=blockIdx.x*4+threadIdx.x/32,columns=n/tile_n;
    const int first=(tile/columns)*stride;
    if (first>=rows) return;
    const int col=(tile%columns)*tile_n,p=threadIdx.x&3;
    const int a=col+((threadIdx.x&31)>>2);
    float2 v[frags]={};
    if constexpr (stride==4) {
        mx8_sequences(v,x,w,k,first,rows,a,a+8,chunk);
    } else {
        #pragma unroll
        for (int i=0;i<frags;++i)
            v[i]=mx8_stripes<Width>(x,w,k,first,a+16*i,a+8+16*i);
    }
    const int token=first+p;
    const bool valid=p<stride && token<rows;
    if constexpr (Activation) {
        emit_activation<false>(v[0].x,v[0].y,v[1].x,v[1].y,
                               valid ? token:-1,n,col,static_cast<uint8_t*>(y),sy);
    } else if (valid) {
        const size_t offset=size_t(token)*n+a;
        put<false>(y,offset,v[0].x); put<false>(y,offset+8,v[0].y);
    }
}

template<bool Activation>
cudaError_t mx8_ordered_project(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,
                                int rows,int n,int k,int logical,cudaStream_t stream) {
    const int plan=mx8_plan(logical,n,k);
    const int cols=n/(Activation ? 32:16);
    const int warps=(plan>0 ? (rows+3)/4:rows)*cols;
    const int blocks=(warps+3)/4;
    if (plan<0 && columns::aligned(x,w,k)) {
        if constexpr (Activation) {
            if (plan==-16) {
                columns::interleaved<16,3,true><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k);
                return cudaGetLastError();
            }
        } else {
            if (plan==-32 && (n<=512 || rows<=2)) {
                columns::bands<32,4,2,false><<<warps,128,0,stream>>>(x,w,static_cast<bf*>(y),rows,n,k);
            } else if (plan==-32) {
                columns::interleaved<32,3,false><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k);
            } else if (rows<=4) {
                columns::interleaved<16,2,false><<<warps,32,0,stream>>>(x,w,y,sy,rows,n,k);
            } else {
                columns::interleaved<16,3,false><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k);
            }
            return cudaGetLastError();
        }
    }
    switch(plan) {
        case -16: mx8_project<16,Activation><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k,0); break;
        case -32: mx8_project<32,Activation><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k,0); break;
        case 0: mx8_project<0,Activation><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k,0); break;
        default: mx8_project<1,Activation><<<blocks,128,0,stream>>>(x,w,y,sy,rows,n,k,plan);
    }
    return cudaGetLastError();
}


template<int Split, bool Mx, bool F32, bool Activation>
__global__ void linear_kernel(const void* data_x, const uint8_t* sx,
                              const void* data_w, const uint8_t* sw,
                              void* y, uint8_t* sy, int rows, int n, int k, int chunk) {
    constexpr int frags = Activation ? 2 : 1;
    constexpr int tile_n = frags * 16;
    const int num_n = (n + tile_n - 1) / tile_n;
    const unsigned tile = tile_id<Split>();
    const int t = (tile / num_n) * 8;
    if (t >= rows) return;
    const int col = (tile % num_n) * tile_n;
    const int g = (threadIdx.x & 31) >> 2;
    const int p = threadIdx.x & 3;
    const int r = min(t + g, rows - 1);
    const int a0 = min(col + g, n - 1), a1 = min(col + g + 8, n - 1);
    float4 acc[frags] = {};
    if constexpr (Mx) {
        const Hbm5Mx8 x{static_cast<const uint8_t*>(data_x), sx};
        const auto* w = static_cast<const uint8_t*>(data_w);
        if constexpr (!F32) {
            mx_chunked<Split>(acc,x,Hbm5Mx8{w,sw},k,r,a0,a1,chunk);
        } else {
            #pragma unroll 4
            for (int block = k_start<Split>(); block < k/32; block += Split) {
                const BFrag b = load_mx_b(x, k, r, block);
                #pragma unroll
                for (int i = 0; i < frags; ++i) {
                    const AFrag a = load_mx_a<false>(w, sw, k, a0 + i*16, a1 + i*16, block);
                    mx_mma<false>(acc[i], a, b);
                }
            }
        }
    } else {
        const auto* w = as_bf(data_w);
        const auto* x = as_bf(data_x);
        #pragma unroll 4
        for (int j = k_start<Split>() * 16; j < k; j += 16 * Split)
            bf_mma(acc[0], w + size_t(a0)*k + j, w + size_t(a1)*k + j,
                   x + size_t(r)*k + j);
    }
    if (!finish_k<Split>(acc)) return;
    const int tok = t + p * 2;
    if constexpr (Activation) {
        emit_activation<false>(acc[0].x, acc[0].z, acc[1].x, acc[1].z,
                               tok < rows ? tok : -1, n, col, static_cast<uint8_t*>(y), sy);
        emit_activation<false>(acc[0].y, acc[0].w, acc[1].y, acc[1].w,
                               tok+1 < rows ? tok+1 : -1, n, col, static_cast<uint8_t*>(y), sy);
    } else {
        const int out = col + g;
        const size_t i = size_t(tok)*n + out;
        if (tok < rows && out < n) put<F32>(y, i, acc[0].x);
        if (tok+1 < rows && out < n) put<F32>(y, i+n, acc[0].y);
        if (tok < rows && out+8 < n) put<F32>(y, i+8, acc[0].z);
        if (tok+1 < rows && out+8 < n) put<F32>(y, i+n+8, acc[0].w);
    }
}

template<bool Mx, bool F32, bool Activation = false>
cudaError_t linear(const void* x, const uint8_t* sx, const void* w, const uint8_t* sw,
                   void* y, uint8_t* sy, int rows, int n, int k, cudaStream_t stream, int decode_order=0) {
    if constexpr (!Mx) {
        if (rows <= 4) {
            const auto* xb = static_cast<const bf*>(x);
            const auto* wb = static_cast<const bf*>(w);
            const int blocks = (n + 3) / 4;
            bf_vector_kernel<<<dim3(blocks,rows),128,0,stream>>>(xb,wb,y,n,k,F32);
            return cudaGetLastError();
        }
    }
    constexpr int width_n = Activation ? 32 : 16;
    const size_t tiles = size_t((rows + 7) / 8) * ((n + width_n - 1) / width_n);
    // Small decode grids lack enough output tiles to occupy the device.
    // Split K only within the CTA, and only for long dot products.
    const int logical=decode_order ? 1:rows;
    if constexpr (Mx && !F32) {
        if (!(n%width_n) && (decode_order ? rows<=8:rows<=64))
            return mx8_ordered_project<Activation>(
                Hbm5Mx8{static_cast<const uint8_t*>(x),sx},
                Hbm5Mx8{static_cast<const uint8_t*>(w),sw},y,sy,rows,n,k,logical,stream);
    }
    const int chunk=mx_chunk_blocks(logical,n,k);
    const bool split=(Mx && (decode_order || !F32)) ? (logical<=16 && k>=768):(tiles<1024 && k>=768);
    if (split) {
        linear_kernel<8,Mx,F32,Activation><<<tile_blocks<8>(tiles),tile_threads<8>(),0,stream>>>(
            x, sx, w, sw, y, sy, rows, n, k, chunk);
    } else {
        linear_kernel<1,Mx,F32,Activation><<<tile_blocks<1>(tiles),tile_threads<1>(),0,stream>>>(
            x, sx, w, sw, y, sy, rows, n, k, chunk);
    }
    return cudaGetLastError();
}

// Standalone FP8 linear API. Input and output formats are warp-uniform.
template<bool D2>
__global__ void fp8_b32_kernel(const void* x,Hbm5Fp8W w,void* y,int rows,int n,int k,
                               bool prepared,bool output_f32) {
    constexpr int nfrag=1;
    const int lane=threadIdx.x&31, g=lane>>2, p=lane&3;
    const unsigned tiles=(unsigned(n)+nfrag*16-1)/(nfrag*16);
    const unsigned tile=blockIdx.x*4+threadIdx.x/32;
    const int t=(tile/tiles)*8;
    if (t>=rows) return;
    const int col=(tile%tiles)*nfrag*16+g, r=min(t+g,rows-1);
    float4 acc[nfrag]={};
    #pragma unroll 2
    for (int block=0;block<k/32;++block) {
        Fp8Pair b;
        if (prepared) b=fp8_prepared(static_cast<const uint8_t*>(x),rows,k,r,block);
        else b=fp8_input(as_bf(x),k,r,block);
        #pragma unroll
        for (int i=0;i<nfrag;++i) {
            const int a=col+16*i;
            if constexpr (D2) fp8_d2_mma_pair(acc[i],w,b,k,min(a,n-1),min(a+8,n-1),block);
            else fp8_mma_pair(acc[i],w,b,k,min(a,n-1),min(a+8,n-1),block);
        }
    }
    const int row=t+2*p;
    #pragma unroll
    for (int i=0;i<nfrag;++i) {
        const int a=col+16*i;
        const size_t j=size_t(row)*n+a;
        if (row<rows && a<n) store_linear(y,j,acc[i].x,output_f32);
        if (row+1<rows && a<n) store_linear(y,j+n,acc[i].y,output_f32);
        if (row<rows && a+8<n) store_linear(y,j+8,acc[i].z,output_f32);
        if (row+1<rows && a+8<n) store_linear(y,j+n+8,acc[i].w,output_f32);
    }
}

template<bool Prepared,bool D2=false>
cudaError_t fp8_linear(const void* x,const Hbm5Fp8W* w,void* y,int rows,int n,int k,
                       int f32,cudaStream_t stream) {
    if (!x || !w || !w->data || !w->scale || !y || !shape(rows,k,32) || !shape(rows,n)
        || unsigned(f32)>1 || (reinterpret_cast<uintptr_t>(x)&(Prepared ? 15 : 7))
        || (reinterpret_cast<uintptr_t>(w->data)&15) || (reinterpret_cast<uintptr_t>(w->scale)&3)
        || (reinterpret_cast<uintptr_t>(y)&(f32 ? 3 : 1)))
        return cudaErrorInvalidValue;
    const size_t tiles=size_t((rows+7)/8)*((n+15)/16);
    const unsigned blocks=unsigned((tiles+3)/4);
    fp8_b32_kernel<D2><<<blocks,128,0,stream>>>(x,*w,y,rows,n,k,Prepared,f32!=0);
    return cudaGetLastError();
}

} // namespace
} // namespace hbm5

extern "C" cudaError_t hbm5_fp8_d2_linear(const void* x,const Hbm5Fp8W* w,
                                           void* y,int rows,int n,int k,int output_f32,
                                           cudaStream_t stream) {
    return hbm5::fp8_linear<false,true>(x,w,y,rows,n,k,output_f32,stream);
}

extern "C" cudaError_t hbm5_fp8_d2_prepared(const void* scratch,const Hbm5Fp8W* w,
                                             void* y,int rows,int n,int k,int output_f32,
                                             cudaStream_t stream) {
    return hbm5::fp8_linear<true,true>(scratch,w,y,rows,n,k,output_f32,stream);
}

extern "C" cudaError_t hbm5_fp8_b32_linear(const void* x,const Hbm5Fp8W* w,
                                            void* y,int rows,int n,int k,int output_f32,
                                            cudaStream_t stream) {
    return hbm5::fp8_linear<false>(x,w,y,rows,n,k,output_f32,stream);
}

extern "C" cudaError_t hbm5_fp8_b32_prepared(const void* scratch,const Hbm5Fp8W* w,
                                              void* y,int rows,int n,int k,int output_f32,
                                              cudaStream_t stream) {
    return hbm5::fp8_linear<true>(scratch,w,y,rows,n,k,output_f32,stream);
}

extern "C" cudaError_t hbm5_bf16_linear(const void* x, const void* w, void* y,
                                       int rows, int n, int k, int output_f32,
                                       cudaStream_t stream) {
    using namespace hbm5;
    if (!x || !w || !y || !shape(rows, k, 16) || !shape(rows, n)
        || unsigned(output_f32) > 1
        || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15)
        || (reinterpret_cast<uintptr_t>(y) & (output_f32 ? 3 : 1)))
        return cudaErrorInvalidValue;
    if (output_f32)
        return linear<false,true>(x, nullptr, w, nullptr, y, nullptr, rows, n, k, stream);
    return linear<false,false>(x, nullptr, w, nullptr, y, nullptr, rows, n, k, stream);
}

extern "C" cudaError_t hbm5_mxfp8_linear(const Hbm5Mx8* x, const Hbm5Mx8* w, void* y,
                                        int rows, int n, int k, int output_f32,
                                        cudaStream_t stream) {
    return hbm5_mxfp8_linear_ordered(x,w,y,rows,n,k,output_f32,stream,0);
}
extern "C" cudaError_t hbm5_mxfp8_linear_ordered(const Hbm5Mx8* x, const Hbm5Mx8* w, void* y,
                                        int rows, int n, int k, int output_f32,
                                        cudaStream_t stream, int decode_order) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    using namespace hbm5;
    if (!x || !w || !y || !valid(*x) || !valid(*w) || !shape(rows, k, 32)
        || !shape(rows, n) || unsigned(output_f32) > 1
        || ((reinterpret_cast<uintptr_t>(x->data) | reinterpret_cast<uintptr_t>(w->data)) & 15)
        || ((reinterpret_cast<uintptr_t>(x->scale) | reinterpret_cast<uintptr_t>(w->scale)) & 3)
        || (reinterpret_cast<uintptr_t>(y) & (output_f32 ? 3 : 1)))
        return cudaErrorInvalidValue;
    if (output_f32)
        return linear<true,true>(x->data, x->scale, w->data, w->scale, y, nullptr, rows, n, k, stream, decode_order);
    return linear<true,false>(x->data, x->scale, w->data, w->scale, y, nullptr, rows, n, k, stream,decode_order);
}

extern "C" size_t hbm5_ffn_workspace_bytes(int rows, int intermediate) {
    if (!hbm5::shape(rows, intermediate) || (intermediate != 12288 && intermediate != 4096))
        return 0;
    return size_t(rows) * (intermediate + intermediate / 32);
}

extern "C" cudaError_t hbm5_dense_ffn(const Hbm5Mx8* x, const Hbm5FeedForward* weights,
                                     void* y, int rows, int intermediate,
                                     void* workspace, size_t bytes, cudaStream_t stream) {
    return hbm5_dense_ffn_ordered(x,weights,y,rows,intermediate,workspace,bytes,stream,0);
}
extern "C" cudaError_t hbm5_dense_ffn_ordered(const Hbm5Mx8* x, const Hbm5FeedForward* weights,
                                     void* y, int rows, int intermediate,
                                     void* workspace, size_t bytes, cudaStream_t stream, int decode_order) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    using namespace hbm5;
    if (!x || !weights || !y || !valid(*x) || !valid(weights->w1) || !valid(weights->w2)
        || !valid_workspace(workspace, bytes, hbm5_ffn_workspace_bytes(rows, intermediate)))
        return cudaErrorInvalidValue;
    auto* h = static_cast<uint8_t*>(workspace);
    auto* s = h + size_t(rows)*intermediate;
    const auto err = linear<true,false,true>(x->data, x->scale, weights->w1.data,
        weights->w1.scale, h, s, rows, intermediate, width, stream,decode_order);
    if (err != cudaSuccess) return err;
    const Hbm5Mx8 hidden{h,s};
    return hbm5_mxfp8_linear_ordered(&hidden, &weights->w2, y, rows, width, intermediate, 0, stream,decode_order);
}

namespace hbm5::tiles {
inline bool address_ok(Hbm5Mx8 src) {
    return valid(src) && !((reinterpret_cast<uintptr_t>(src.data)|
                            reinterpret_cast<uintptr_t>(src.scale))&15);
}
inline bool supported(int n,int k) {
    return (k==3072 && (n==256 || n==512 || n==4096 || n==12288)) ||
           (n==3072 && (k==4096 || k==6144 || k==12288));
}
template<int K,int Width,bool Act>
cudaError_t project(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,int m,int n,cudaStream_t s) {
    constexpr int stride=Act ? 32:16;
    const int tiles=n/stride;
    // Each warp owns the output for one client and weight tile.
    // Keep its native FP32 accumulation invariant under continuous batching.
    const int count=m*tiles;
    if (m>=192 && n>512) {
        ordered_panel<Width,Act,4,1,true><<<(tiles*((m+3)/4)+3)/4,128,0,s>>>(x,w,y,sy,m,n,K);
    } else if (m>=112 && n>=512) {
        ordered_panel<Width,Act,2,1,true><<<(tiles*((m+1)/2)+3)/4,128,0,s>>>(x,w,y,sy,m,n,K);
    } else if (m>8 && (n>512 || m>=(n==256 ? 112:64))) {
        thin<K,Width,2,Act><<<(count+3)/4,128,0,s>>>(x,w,y,sy,m,n);
    } else if constexpr(Width==32 && !Act) {
        if (m>=7 && m<=8 && K>=6144)
            split4<K,3><<<count,128,0,s>>>(x,w,static_cast<bf*>(y),m,n);
        else
            split4<K,1><<<count,128,0,s>>>(x,w,static_cast<bf*>(y),m,n);
    } else {
        const int warps=m<=2 ? 2:4;
        thin<K,Width,Act?2:4,Act><<<(count+warps-1)/warps,warps*32,0,s>>>(x,w,y,sy,m,n);
    }
    return cudaGetLastError();
}
} // namespace hbm5::tiles

extern "C" cudaError_t hbm5_mx8_tile_weights(Hbm5Mx8 src,uint8_t* data,uint8_t* scale,
                                               int n,int k,cudaStream_t stream) {
    using namespace hbm5::tiles;
    if (!supported(n,k) || !address_ok(src) || !address_ok({data,scale}) ||
        src.data==data || src.scale==scale) return cudaErrorInvalidValue;
    to_tiles<<<n*k/2048,128,0,stream>>>(src,reinterpret_cast<uint4*>(data),scale,n,k);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_dsa_qkv_tiled(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,int n,cudaStream_t stream) {
    using namespace hbm5::tiles;
    if (n<1 || n>4096 || !address_ok(x) || !address_ok(q) || !address_ok(k) || !address_ok(v) ||
        !qo || !ko || !vo || qo==ko || qo==vo || ko==vo ||
        ((uintptr_t(qo)|uintptr_t(ko)|uintptr_t(vo))&1)) return cudaErrorInvalidValue;
    DsaQkv args{x,q,k,v,static_cast<hbm5::bf*>(qo),static_cast<hbm5::bf*>(ko),static_cast<hbm5::bf*>(vo),n};
    const auto separate=[&]() {
        cudaError_t e=hbm5_mxfp8_linear_tiled(&x,&k,ko,n,256,3072,0,stream,1);
        if (e!=cudaSuccess) return e;
        e=hbm5_mxfp8_linear_tiled(&x,&v,vo,n,256,3072,0,stream,1);
        if (e!=cudaSuccess) return e;
        return hbm5_mxfp8_linear_tiled(&x,&q,qo,n,4096,3072,0,stream,1);
    };
    if (n>=64 && n<=256)
        return hbm5::mxwide::run<3072,false,16,true,128,2>(x,q,qo,nullptr,n,4096,stream,args);
    if (n<=4) { launch_qkv<1,2,true>(args,4,stream); return cudaGetLastError(); }
    if (n<=64) { launch_qkv<1,4,false>(args,4,stream); return cudaGetLastError(); }
    if (n<=191) { launch_qkv<2,1,false>(args,4,stream); return cudaGetLastError(); }
    if (n<=256) return separate();
    if (n<=512) { launch_qkv<4,1,false>(args,4,stream); return cudaGetLastError(); }
    return separate();
}
extern "C" cudaError_t hbm5_mxfp8_linear_tiled(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                                      int m,int n,int k,int f32,cudaStream_t s,int decode) {
    using namespace hbm5::tiles;
    if (decode!=1 || f32 || m<1 || m>4096 || !x || !w || !y || (uintptr_t(y)&1) ||
        !address_ok(*x) || !address_ok(*w) || !supported(n,k)) return cudaErrorInvalidValue;
    if (k==3072 && n<=512) return project<3072,32,false>(*x,*w,y,nullptr,m,n,s);
    if (k==3072) return project<3072,16,false>(*x,*w,y,nullptr,m,n,s);
    if (k==4096 && m>=64 && m<=256)
        return hbm5::mxwide::run<4096,false,16,false,128,2>(*x,*w,y,nullptr,m,n,s);
    if (k==4096) return project<4096,16,false>(*x,*w,y,nullptr,m,n,s);
    if (k==6144) return project<6144,32,false>(*x,*w,y,nullptr,m,n,s);
    return project<12288,32,false>(*x,*w,y,nullptr,m,n,s);
}
extern "C" cudaError_t hbm5_dense_ffn_tiled(const Hbm5Mx8* x,const Hbm5FeedForward* w,void* y,
                         int m,int h,void* scratch,size_t bytes,cudaStream_t s,int decode) {
    using namespace hbm5::tiles;
    if (decode!=1 || m<1 || m>4096 || h!=12288 || !x || !w || !y || (uintptr_t(y)&1) ||
        !address_ok(*x) || !address_ok(w->w1) || !address_ok(w->w2) ||
        !hbm5::valid_workspace(scratch,bytes,hbm5_ffn_workspace_bytes(m,h))) return cudaErrorInvalidValue;
    auto* data=static_cast<uint8_t*>(scratch);
    auto* scale=data+size_t(m)*h;
    if(!address_ok({data,scale})) return cudaErrorInvalidValue;
    const auto e=(m>=32 && m<=256)
        ? hbm5::mxwide::run<3072,true,16>(*x,w->w1,data,scale,m,h,s)
        : project<3072,16,true>(*x,w->w1,data,scale,m,h,s);
    if(e!=cudaSuccess) return e;
    if (m>=64 && m<=256)
        return hbm5::mxwide::run<12288,false,32,false,256,1>({data,scale},w->w2,y,nullptr,m,3072,s);
    return project<12288,32,false>({data,scale},w->w2,y,nullptr,m,3072,s);
}


namespace hbm5::mxrows {
inline bool make_plan(collective::Plan& p,int m,const Hbm5PrefillRows* spans) {
    if(spans)return collective::validate(p,spans,m);
    if(m<17 || m>64)return false;
    p={nullptr,1,m,m};
    return true;
}
// A flag is consumed within one warp pair in a CTA. Each selected output
// keeps the K group count of its prompt, including irregular joined inputs.
template<int K,bool Act>
cudaError_t short_rows(Call a,const collective::Plan& p,cudaStream_t s) {
    if constexpr(!Act)if(a.rows<128)return run<K,false,4,16,true>(a,p,s);
    a.radius=128.f*0x1p-24f;
    return run<K,Act,2,32>(a,p,s);
}
} // namespace hbm5::mxrows

extern "C" cudaError_t hbm5_dsa_short_mx(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                              int m,int n,int k,cudaStream_t s,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan info{};
    if (!x || !w || !y || (uintptr_t(y)&1) || !tiles::address_ok(*x) ||
        !tiles::address_ok(*w) || !mxrows::make_plan(info,m,spans)) return cudaErrorInvalidValue;
    mxwide::Call a{*x,*w,y,nullptr,m,n,0.f};
    if(n==4096 && k==3072)return mxrows::short_rows<3072,false>(a,info,s);
    if(n==3072 && k==4096)return mxrows::short_rows<4096,false>(a,info,s);
    return cudaErrorInvalidValue;
}

extern "C" cudaError_t hbm5_dense_short_mx(const Hbm5Mx8* x,const Hbm5FeedForward* w,void* y,
                               int m,void* scratch,size_t bytes,cudaStream_t s,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan info{};
    constexpr int h=12288;
    if (!x || !w || !y || (uintptr_t(y)&1) || !tiles::address_ok(*x) ||
        !tiles::address_ok(w->w1) || !tiles::address_ok(w->w2) ||
        !mxrows::make_plan(info,m,spans) ||
        !valid_workspace(scratch,bytes,hbm5_ffn_workspace_bytes(m,h))) return cudaErrorInvalidValue;
    auto* data=static_cast<uint8_t*>(scratch);
    auto* scale=data+size_t(m)*h;
    mxwide::Call a{*x,w->w1,data,scale,m,h,0.f};
    auto e=mxrows::short_rows<3072,true>(a,info,s);
    if (e!=cudaSuccess)return e;
    mxwide::Call b{{data,scale},w->w2,y,nullptr,m,3072,0.f};
    return mxrows::short_rows<12288,false>(b,info,s);
}

extern "C" cudaError_t hbm5_dsa_long_mx(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                     int m,int n,int k,cudaStream_t s) {
    using namespace hbm5::tiles;
    using namespace hbm5::mxfill;
    if (m<65 || m>4096 || !x || !w || !y || (uintptr_t(y)&1) ||
        !address_ok(*x) || !address_ok(*w)) return cudaErrorInvalidValue;
    Call a{*x,*w,y,nullptr,m,n,0.f};
    if (n==4096 && k==3072)
        return m<=128 ? large<3072,false,20,2,4,true>(a,s)
                      : large<3072,false,20,4,4,false>(a,s);
    if (n==3072 && k==4096)
        return m<=256 ? large<4096,false,10,2,4,false>(a,s)
                      : large<4096,false,10,4,4,false>(a,s);
    return cudaErrorInvalidValue;
}

extern "C" cudaError_t hbm5_dense_long_mx(const Hbm5Mx8* x,const Hbm5FeedForward* w,void* y,
                     int m,void* scratch,size_t bytes,cudaStream_t s) {
    using namespace hbm5::tiles;
    using namespace hbm5::mxfill;
    constexpr int h=12288;
    if (m<65 || m>4096 || !x || !w || !y || (uintptr_t(y)&1) ||
        !address_ok(*x) || !address_ok(w->w1) || !address_ok(w->w2) ||
        !hbm5::valid_workspace(scratch,bytes,hbm5_ffn_workspace_bytes(m,h))) return cudaErrorInvalidValue;
    auto* data=static_cast<uint8_t*>(scratch);
    auto* scale=data+size_t(m)*h;
    Call a{*x,w->w1,data,scale,m,h,0.f};
    cudaError_t e=m<=128 ? large<3072,true,11,2,2,false>(a,s)
                         : large<3072,true,11,4,2,false>(a,s);
    if (e!=cudaSuccess) return e;
    Call b{{data,scale},w->w2,y,nullptr,m,3072,0.f};
    return m<=512 ? large<12288,false,17,2,4,false>(b,s)
                  : large<12288,false,17,4,4,false>(b,s);
}

namespace hbm5::collective {
// Mixed projection shapes use one Y coordinate per span. Every activation
// quartet is local to one span. All storage offsets remain global.
template<bool Activation>
__global__ void matrix(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,
                       int rows,int n,int k,Plan info) {
    constexpr int frags=Activation ? 2:1, tile_n=16*frags;
    const auto r=slice(info,rows);
    const int tile=blockIdx.x*4+threadIdx.x/32, columns=n/tile_n;
    const int first=r.begin+(tile/columns)*4;
    if (first>=r.end) return;
    const int col=(tile%columns)*tile_n,p=threadIdx.x&3,a=col+((threadIdx.x&31)>>2);
    const int token=first+p;
    float2 v[frags]={};
    mx8_sequences(v,x,w,k,first,r.end,a,a+8,mx8_plan(r.logical,n,k));
    if constexpr (Activation) {
        emit_activation<false>(v[0].x,v[0].y,v[1].x,v[1].y,
                              token<r.end ? token:-1,n,col,static_cast<uint8_t*>(y),sy);
    } else if (token<r.end) {
        const size_t offset=size_t(token)*n+a;
        put<false>(y,offset,v[0].x);
        put<false>(y,offset+8,v[0].y);
    }
}

template<bool Activation>
cudaError_t project(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* sy,int rows,int n,int k,
                    cudaStream_t stream,const Plan& info) {
    if (uniform(info,n,k))
        return mx8_ordered_project<Activation>(x,w,y,sy,rows,n,k,info.lo,stream);
    const int warps=((info.hi+3)/4)*(n/(Activation ? 32:16));
    matrix<Activation><<<dim3((warps+3)/4,info.count),128,0,stream>>>(x,w,y,sy,rows,n,k,info);
    return cudaGetLastError();
}
} // namespace hbm5::collective

extern "C" cudaError_t hbm5_mxfp8_linear_prefill(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                       int rows,int n,int k,cudaStream_t stream,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan info{};
    if (!x || !w || !valid(*x) || !valid(*w) || !y || !shape(rows,n,16) ||
        !shape(rows,k,32) || !collective::validate(info,spans,rows)) return cudaErrorInvalidValue;
    return collective::project<false>(*x,*w,y,nullptr,rows,n,k,stream,info);
}

extern "C" cudaError_t hbm5_dense_ffn_prefill(const Hbm5Mx8* x,const Hbm5FeedForward* weights,
                         void* y,int rows,int intermediate,void* workspace,size_t bytes,
                         cudaStream_t stream,const Hbm5PrefillRows* spans) {
    using namespace hbm5;
    collective::Plan info{};
    if (!x || !weights || !y || !valid(*x) || !valid(weights->w1) || !valid(weights->w2) ||
        !collective::validate(info,spans,rows) || !shape(rows,intermediate,32) ||
        !valid_workspace(workspace,bytes,hbm5_ffn_workspace_bytes(rows,intermediate)))
        return cudaErrorInvalidValue;
    auto* hidden=static_cast<uint8_t*>(workspace);
    auto* scales=hidden+size_t(rows)*intermediate;
    auto err=collective::project<true>(*x,weights->w1,hidden,scales,rows,intermediate,width,stream,info);
    if (err!=cudaSuccess) return err;
    return collective::project<false>({hidden,scales},weights->w2,y,nullptr,rows,width,intermediate,stream,info);
}

extern "C" cudaError_t hbm5_pack_mx_octet(Hbm5Mx8 raw,Hbm5Mx8 tiled,uint8_t* dst,
                                            int n,int k,uint32_t* errors,cudaStream_t s) {
    using namespace hbm5;
    if (!((n==12288 && k==3072) || (n==3072 && (k==12288 || k==4096 || k==6144))) ||
        !tiles::address_ok(raw) || !tiles::address_ok(tiled) || !dst || !errors ||
        (uintptr_t(dst)&15) || (uintptr_t(errors)&3)) return cudaErrorInvalidValue;
    const size_t bytes=size_t(n)*k;
    auto overlap=[](const void* a,size_t na,const void* b,size_t nb){
        auto x=uintptr_t(a),y=uintptr_t(b);
        return x>y ? x-y<nb : y-x<na;
    };
    auto aliases=[&](const void* p,size_t size) {
        return overlap(p,size,dst,bytes) || overlap(p,size,errors,sizeof(*errors));
    };
    if (aliases(raw.data,bytes) || aliases(raw.scale,bytes/32) ||
        aliases(tiled.data,bytes) || aliases(tiled.scale,bytes/32) ||
        overlap(dst,bytes,errors,sizeof(*errors))) return cudaErrorInvalidValue;
    auto* data=reinterpret_cast<uint4*>(dst);
    octa::arrange<<<bytes/2048,128,0,s>>>(tiled,data,k);
    const auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    // Verify each adjacent pair of bytes against its original row-major address.
    octa::check_pack<<<bytes/2048,128,0,s>>>(raw,data,k,errors);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_mtp_octet(Hbm5Mx8 x,Hbm5Mx8 w,void* y,int m,cudaStream_t s) {
    using namespace hbm5;
    if (m<1 || m>48 || (m>8 && (m&1)) || !y || (uintptr_t(y)&1) ||
        !tiles::address_ok(x) || !tiles::address_ok(w)) return cudaErrorInvalidValue;
    return m<=8 ? octa::run<6144,1,32,false,4>(x,w,y,nullptr,m,3072,s)
                : octa::run<6144,2,32,false,2>(x,w,y,nullptr,m,3072,s);
}

extern "C" cudaError_t hbm5_dsa_guarded8(Hbm5Mx8 x,Hbm5Mx8 w,Hbm5Mx8 oct,void* y,cudaStream_t s) {
    using namespace hbm5;
    if (!y || (uintptr_t(y)&1) || !tiles::address_ok(x) ||
        !tiles::address_ok(w) || !tiles::address_ok(oct))return cudaErrorInvalidValue;
    centeroct::verify_output<<<192,256,0,s>>>(x,w,static_cast<bf*>(y));
    return cudaGetLastError();
}
extern "C" cudaError_t hbm5_dsa_guarded16(Hbm5Mx8 x,Hbm5Mx8 w,void* y,cudaStream_t s) {
    using namespace hbm5;
    if(!y || (uintptr_t(y)&1) || !tiles::address_ok(x) || !tiles::address_ok(w))
        return cudaErrorInvalidValue;
    centeroct::verify_output<<<384,256,0,s>>>(x,w,static_cast<bf*>(y));
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_dsa_octet(Hbm5Mx8 x,Hbm5Mx8 w,void* y,int m,cudaStream_t s) {
    using namespace hbm5;
    if (m<1 || m>16 || (m>4 && (m&3)) || !y || (uintptr_t(y)&1) ||
        !tiles::address_ok(x) || !tiles::address_ok(w)) return cudaErrorInvalidValue;
    return m<=4 ? octa::run<4096,1,16,false,4>(x,w,y,nullptr,m,3072,s)
                : octa::run<4096,1,16,false,2>(x,w,y,nullptr,m,3072,s);
}

extern "C" cudaError_t hbm5_dense_octets(Hbm5Mx8 x,Hbm5FeedForward w,Hbm5FeedForward oct,void* y,
                                          int m,void* scratch,size_t bytes,cudaStream_t s) {
    using namespace hbm5;
    constexpr int h=12288;
    if (m<4 || m>48 || (m&3) || !y || (uintptr_t(y)&1) || !tiles::address_ok(x) ||
        !tiles::address_ok(w.w1) || !tiles::address_ok(w.w2) ||
        !tiles::address_ok(oct.w1) || !tiles::address_ok(oct.w2) ||
        oct.w1.scale!=w.w1.scale || oct.w2.scale!=w.w2.scale ||
        !valid_workspace(scratch,bytes,hbm5_ffn_workspace_bytes(m,h))) return cudaErrorInvalidValue;
    auto* data=static_cast<uint8_t*>(scratch);
    auto* scale=data+size_t(m)*h;
    if (!tiles::address_ok({data,scale})) return cudaErrorInvalidValue;
    if(m==8 || m==16) {
        auto e=centeroct::run<3072,true,16>(x,w.w1,data,scale,m,h,s);
        if(e!=cudaSuccess)return e;
        octa::compute<3072,1,16,true,2,true,true><<<m*(h/32),64,0,s>>>(x,oct.w1,data,scale,m,h);
        if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
        e=centeroct::run<12288,false,32>({data,scale},w.w2,y,nullptr,m,3072,s);
        if(e!=cudaSuccess)return e;
        octa::compute<12288,1,32,false,4,true,true><<<m*(3072/16),128,0,s>>>(
            Hbm5Mx8{data,scale},oct.w2,y,nullptr,m,3072);
        return cudaGetLastError();
    }
    const auto e=m<=8 ? octa::run<3072,1,16,true,2>(x,oct.w1,data,scale,m,h,s)
               : m>=32 ? mxwide::run<3072,true,16>(x,w.w1,data,scale,m,h,s)
                       : tiles::project<3072,16,true>(x,w.w1,data,scale,m,h,s);
    if (e!=cudaSuccess) return e;
    return m==4 ? octa::run<12288,1,32,false,4>({data,scale},oct.w2,y,nullptr,m,3072,s)
                : octa::run<12288,2,32,false,2>({data,scale},oct.w2,y,nullptr,m,3072,s);
}

extern "C" cudaError_t hbm5_dsa_five_tiled(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,const void* src,const void* wk,const void* ww,
              void* key,void* weight,int n,cudaStream_t stream) {
    using namespace hbm5::tiles;
    using hbm5::bf;
    if (n<1 || n>=64 || !address_ok(x) || !address_ok(q) || !address_ok(k) || !address_ok(v) ||
        !qo || !ko || !vo || !key || !weight || !src || !wk || !ww ||
        ((uintptr_t(qo)|uintptr_t(ko)|uintptr_t(vo)|uintptr_t(key)|uintptr_t(weight))&1) ||
        ((uintptr_t(src)|uintptr_t(wk)|uintptr_t(ww))&15)) return cudaErrorInvalidValue;
    void* out[5]={qo,ko,vo,key,weight};
    for(int i=0;i<5;++i)
        for(int j=0;j<i;++j)if(out[i]==out[j])return cudaErrorInvalidValue;
    five::Args args{{x,q,k,v,static_cast<bf*>(qo),static_cast<bf*>(ko),static_cast<bf*>(vo),n},
        static_cast<const bf*>(src),static_cast<const bf*>(wk),static_cast<const bf*>(ww),
        static_cast<bf*>(key),static_cast<bf*>(weight)};
    if (n==8 || n==16) return hbm5::centeroct::verify_qkv(args,stream);
    if (n<=32) return five::run<4,1,2,1>(args,stream);
    return five::run<4,1,2,2>(args,stream);
}

#include "sm120_single8.cuh"
#include "sm120_wide8.cuh"

#include "compact4.cuh"
namespace hbm5::compact4 {
template<bool First>
__global__ void dense8(Hbm5Mx8 x,Hbm5Mx8 w,void* y,uint8_t* scale,int rows) {
    project<First?3072:12288,First>(x,w,y,scale,rows,First?12288:3072,blockIdx.x,8*blockIdx.y);
}
}
cudaError_t p8_dense(Hbm5Mx8 x,Hbm5FeedForward w,void* y,int rows,void* tmp,size_t bytes,cudaStream_t s) {
    using namespace hbm5::compact4;
    if(rows<1 || rows>64 || !y || (uintptr_t(y)&1) || !hbm5::tiles::address_ok(x) ||
       !hbm5::tiles::address_ok(w.w1) || !hbm5::tiles::address_ok(w.w2) ||
       !hbm5::valid_workspace(tmp,bytes,size_t(rows)*12288/32*33))return cudaErrorInvalidValue;
    auto* a=static_cast<uint8_t*>(tmp);
    auto* b=a+size_t(rows)*12288;
    dense8<true><<<dim3(384,(rows+7)/8),256,0,s>>>(x,w.w1,a,b,rows);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    dense8<false><<<dim3(192,(rows+7)/8),256,0,s>>>({a,b},w.w2,y,nullptr,rows);
    return cudaGetLastError();
}

namespace hbm5::compact4 {
template<int K>
__global__ void verify_output(Hbm5Mx8 x,Hbm5Mx8 w,void* y,int rows) {
    project<K,false>(x,w,y,nullptr,rows,3072,blockIdx.x%192,8*(blockIdx.x/192));
}
}
cudaError_t p9_project(Hbm5Mx8 x,Hbm5Mx8 w,void* y,int rows,int k,cudaStream_t s) {
    using namespace hbm5::compact4;
    if(rows<1 || rows>hbm5::max_rows || !y || (uintptr_t(y)&1) ||
       !hbm5::tiles::address_ok(x) || !hbm5::tiles::address_ok(w))
        return cudaErrorInvalidValue;
    int grid=192*((rows+7)/8);
    if(k==4096)verify_output<4096><<<grid,256,0,s>>>(x,w,y,rows);
    else if(k==6144)verify_output<6144><<<grid,256,0,s>>>(x,w,y,rows);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
