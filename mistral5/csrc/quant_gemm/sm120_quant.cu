#include "sm120_fp8.cuh"

namespace hbm5 {
namespace {

// One warp owns 32 BF16 weights. Each lane scores a distinct binary16
// scale on the actual data, including the original power-of-two scale in
// lane zero. One least-squares fit per candidate recovers a finer scale.
// Retain the input scale when refitting increases its reconstruction error.
__device__ __forceinline__ float fp16_scale(float v) {
    return __half2float(__float2half_rn(fminf(fmaxf(v,0x1p-24f),65504.f)));
}

template<bool Fit>
__device__ __forceinline__ float fp8_score(float x,float scale,float& fit) {
    float sq=0.f, xy=0.f, yy=0.f;
    const float inv=__frcp_rn(scale);
    #pragma unroll 4
    for (int j=0;j<32;j+=2) {
        const float a=__shfl_sync(full,x,j), b=__shfl_sync(full,x,j+1);
        const float2 q=unpack_fp8(e4m3x2(a*inv,b*inv));
        const float e0=fmaf(q.x,scale,-a), e1=fmaf(q.y,scale,-b);
        sq=fmaf(e0,e0,fmaf(e1,e1,sq));
        if constexpr (Fit) {
            xy=fmaf(a,q.x,fmaf(b,q.y,xy));
            yy=fmaf(q.x,q.x,fmaf(q.y,q.y,yy));
        }
    }
    if constexpr (Fit) fit=yy>0.f ? fp16_scale(__fdiv_rn(xy,yy)) : scale;
    return sq;
}

__global__ void pack_fp8_b32_kernel(const bf* src,uint8_t* data,uint16_t* scales,
                                    int k) {
    const size_t i=size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    // Physical N is divisible by 16 and K by 32. No partial CTAs.
    const unsigned lane=threadIdx.x&31;
    const int r=int(i/k), c=int(i%k);
    const size_t dest=fp8_weight_index(r,k,c);
    const size_t sid=fp8_scale_index(r,k,c/32);
    const float x=f32(src[i]);
    const float peak=__uint_as_float(__reduce_max_sync(full,__float_as_uint(fabsf(x))));
    if (peak==0.f) {
        data[dest]=0;
        if (!lane) scales[sid]=0x3c00; // one
        return;
    }
    const float base=peak*(1.f/448.f);
    float scale=fp16_scale(lane ? base*(1.f+float(lane-1)*(1.f/31.f)) :
                            __uint_as_float(ue8m0(peak)<<23));
    float fit;
    float error=fp8_score<true>(x,scale,fit);
    float refined=fp8_score<false>(x,fit,fit);
    if (refined<error) { error=refined; scale=fit; }
    const unsigned best=__reduce_min_sync(full,__float_as_uint(error));
    const unsigned first=__ffs(__ballot_sync(full,__float_as_uint(error)==best))-1;
    const float s=__shfl_sync(full,scale,first);
    data[dest]=__nv_cvt_float_to_fp8(x*__frcp_rn(s),__NV_SATFINITE,__NV_E4M3);
    if (!lane) scales[sid]=__half_as_ushort(__float2half_rn(s));
}

__global__ void pack_mx32(const bf* src,uint8_t* data,uint16_t* scales,int k) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const int r=int(i/k), c=int(i%k);
    const float x=f32(src[i]);
    const float peak=__uint_as_float(__reduce_max_sync(full,__float_as_uint(fabsf(x))));
    const unsigned e=min(142u,max(103u,ue8m0(peak)));
    data[fp8_weight_index(r,k,c)]=__nv_cvt_float_to_fp8(x*inv_ue8m0(e),__NV_SATFINITE,__NV_E4M3);
    if (!(c&31)) scales[fp8_scale_index(r,k,c/32)]=__half_as_ushort(__float2half_rn(__uint_as_float(e<<23)));
}

struct D2Value {
    float merged;
    unsigned code;
};

__device__ __forceinline__ D2Value d2_value(float norm,float q,float small,float large) {
    const float error=norm-q;
    const bool up=fabsf(error)*128.f>small+large;
    const float low=copysignf(up ? large : small,error);
    return {q+low*0.015625f,((__float_as_uint(error)>>30)&2u)|unsigned(up)};
}

struct D2Pair {
    D2Value a,b;
    uint16_t main;
};

__device__ __forceinline__ D2Pair d2_quant(float a,float b) {
    const uint16_t hi=e4m3x2(fminf(240.f,fmaxf(-240.f,a)),fminf(240.f,fmaxf(-240.f,b)));
    const uint16_t exponent=hi&0x7878u;
    const float2 q=unpack_fp8(hi),small=unpack_fp8(exponent),large=unpack_fp8(exponent+0x0c0cu);
    return {d2_value(a,q.x,small.x,large.x),d2_value(b,q.y,small.y,large.y),hi};
}

__device__ __forceinline__ float d2_score(float x,float base,float& fitted) {
    const float inv=__frcp_rn(base);
    float xx=0.f,xy=0.f,yy=0.f;
    #pragma unroll 4
    for (int j=0;j<32;j+=2) {
        const float a=__shfl_sync(full,x,j),b=__shfl_sync(full,x,j+1);
        const auto pair=d2_quant(__fmul_rn(a,inv),__fmul_rn(b,inv));
        const float u=pair.a.merged,v=pair.b.merged;
        const float e=fmaf(-base,u,a),f=fmaf(-base,v,b);
        xx=fmaf(e,e,fmaf(f,f,xx));
        xy=fmaf(a,u,fmaf(b,v,xy));
        yy=fmaf(u,u,fmaf(v,v,yy));
    }
    fitted=yy>0.f ? fp16_scale(__fdiv_rn(xy,yy)):base;
    const float h=fitted-base;
    const float slope=fmaf(base,yy,-xy);
    return fmaxf(0.f,fmaf(h,fmaf(h,yy,2.f*slope),xx));
}

// One warp selects a shared binary16 scale on the actual 32 weights.
// Keep both E4M3 operand planes fixed when least-squares refitting it.
// The CTA then stores a whole 16x32 tile through aligned vector writes.
__global__ void pack_d2_kernel(const bf* src,uint8_t* data,uint16_t* scales,int k) {
    __shared__ alignas(16) uint8_t payload[512];
    __shared__ alignas(16) uint16_t sc[16];
    __shared__ unsigned masks[64];
    const unsigned lane=threadIdx.x&31, r=threadIdx.x>>5;
    const unsigned g=r&7,h=r/8,p=(lane>>2)&3;
    const size_t tile=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
    const size_t row=size_t(blockIdx.y)*16+r;
    const float x=f32(src[row*k+blockIdx.x*32+lane]);
    const float peak=__uint_as_float(__reduce_max_sync(full,__float_as_uint(fabsf(x))));
    const float factor=__fadd_rn(1.f,__fmul_rn(float(int(lane)-1),1.f/31.f));
    const float raw=__fmul_rn(peak,1.f/224.f);
    const float seed=peak==0.f ? 1.f : fp16_scale(lane ? raw*factor :
        __uint_as_float(ue8m0(peak*2.f)<<23));
    float fitted;
    const float score=d2_score(x,seed,fitted);
    const unsigned best=__reduce_min_sync(full,__float_as_uint(score));
    const unsigned leader=__ffs(__ballot_sync(full,__float_as_uint(score)==best))-1;
    const float chosen=__shfl_sync(full,seed,leader);
    const auto value=d2_quant(__fmul_rn(x,__frcp_rn(chosen)),0.f);
    const unsigned dst=(4*g+p)*16+((lane&16)>>1)+h*4+(lane&3);
    payload[dst]=uint8_t(value.main);
    unsigned bits=value.a.code<<((lane&16)+4*(lane&3));
    #pragma unroll
    for (int step=1;step<=2;step*=2) bits|=__shfl_xor_sync(full,bits,step);
    bits|=__shfl_xor_sync(full,bits,16);
    if (!(lane&19)) masks[4*r+p]=bits;
    if (lane==leader) sc[2*g+h]=__half_as_ushort(__float2half_rn(fitted));
    __syncthreads();
    if (threadIdx.x<32) {
        auto* base=data+tile*640;
        reinterpret_cast<uint4*>(base)[lane]=reinterpret_cast<const uint4*>(payload)[lane];
        reinterpret_cast<unsigned*>(base+512)[lane]=masks[lane]|(masks[lane+32]<<2);
    } else if (threadIdx.x<34) {
        reinterpret_cast<uint4*>(scales)[tile*2+lane]=reinterpret_cast<const uint4*>(sc)[lane];
    }
}

__global__ void prepare_fp8_b32_kernel(const bf* src,uint8_t* scratch,size_t count) {
    const size_t i=4*(size_t(blockIdx.x)*blockDim.x+threadIdx.x);
    const unsigned active=__ballot_sync(full,i<count);
    if (i>=count) return;
    const RmsVec4 a=*reinterpret_cast<const RmsVec4*>(src+i);
    float peak=peak4_fp8(a);
    #pragma unroll
    for (int j=4;j;j/=2) peak=fmaxf(peak,__shfl_xor_sync(active,peak,j,8));
    const unsigned e=ue8m0(peak);
    const uint2 q=split4_fp8(a,inv_ue8m0(e));
    *reinterpret_cast<unsigned*>(scratch+i)=q.x;
    *reinterpret_cast<unsigned*>(scratch+count+i)=q.y;
    if ((i&31)==0) scratch[2*count+i/32]=uint8_t(e);
}

// Every lane handles four scalars in a single scale group. No division by a
// bad scale, and an explicit device-side error channel for asynchronous loads.
__global__ void pack_kernel(const bf* src, const float* src_scale, uint8_t* dst,
                            uint8_t* scales, size_t count, uint32_t* flags) {
    const size_t i = 4 * (size_t(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const unsigned raw = __float_as_uint(src_scale[i / 32]);
    const unsigned e = (raw >> 23) & 255;
    const bool valid_scale = (raw & 0x807fffffu) == 0 && e > 0 && e < 255;
    if ((i & 31) == 0) {
        if (!valid_scale) atomicOr(flags, 1u);
        scales[i / 32] = valid_scale ? uint8_t(e) : 255;
    }
    const float s = valid_scale ? __uint_as_float(raw) : 1.0f;
    const float a = f32(src[i]), b = f32(src[i+1]);
    const float c = f32(src[i+2]), d = f32(src[i+3]);
    if (!(isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d))) atomicOr(flags, 2u);
    // Division by a power of two is exact in the checkpoint's scale range.
    const uint32_t lo = e4m3x2(__fdiv_rn(a, s), __fdiv_rn(b, s));
    const uint32_t hi = e4m3x2(__fdiv_rn(c, s), __fdiv_rn(d, s));
    *reinterpret_cast<uint32_t*>(dst + i) = lo | (hi << 16);
}

__global__ void quant_kernel(const bf* src, uint8_t* dst, uint8_t* scale,
                             size_t count) {
    const size_t i = 4 * (size_t(blockIdx.x) * blockDim.x + threadIdx.x);
    // The final warp may have fewer than four complete groups of eight lanes.
    const unsigned active = __ballot_sync(full, i < count);
    if (i >= count) return;
    quant4(f32(src[i]), f32(src[i+1]), f32(src[i+2]), f32(src[i+3]),
           dst, scale, i, active);
}

__global__ void rms_3072_kernel(const bf* src, const bf* norm, bf* dst, float eps) {
    const size_t base = size_t(blockIdx.x) * width;
    rms_3072_row(src + base, norm, dst + base, eps);
}

__global__ void rms_kernel(const bf* src, const bf* norm, bf* dst, int k, float eps) {
    __shared__ float partial[8];
    const size_t base = size_t(blockIdx.x) * k;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < k; j += 256) {
        const float x = f32(src[base+j]);
        ss = __fadd_rn(ss, __fmul_rn(x, x));
    }
    const float r = rms_scale<256>(ss, partial, k, eps);
    for (int j = threadIdx.x; j < k; j += 256)
        dst[base+j] = bf16(f32(src[base+j]) * r * f32(norm[j]));
}

// 512 lanes x 8 columns. Only the 3072 live columns enter the FP32 mean.
// All three streams stay in registers through both reads.
struct Factors {
    float write[3], retain[3], first[3], second[3];
};

__device__ __forceinline__ float read_factor(const Hbm5WideRead& read, int s) {
    const float l = f32(as_bf(read.read_logit)[s]);
    return rounded(__fdiv_rn(1.0f, 1.0f + expf(-l)));
}

__device__ __forceinline__ void finish_read(const Hbm5WideRead& read, int col,
                                           size_t base, float* x, RowMean<width>& partial, int logical_rows) {
    if (col < width) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = rounded(x[j]);
        #pragma unroll
        for (int j = 0; j < 8; j += 4) {
            reinterpret_cast<float4*>(partial.square)[(col + j) / 4] = make_float4(
                __fmul_rn(x[j], x[j]), __fmul_rn(x[j+1], x[j+1]),
                __fmul_rn(x[j+2], x[j+2]), __fmul_rn(x[j+3], x[j+3]));
        }
    }
    const float scale = partial.scale(1.0e-5f,logical_rows);
    if (col < width) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = rounded(x[j] * scale * f32(as_bf(read.norm)[col+j]));
            if (read.normed) as_bf(read.normed)[base+col+j] = bf16(x[j]);
        }
        if (read.data) {
            float peak = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(x[j]));
            peak = fmaxf(peak, __shfl_xor_sync(full, peak, 2, 4));
            peak = fmaxf(peak, __shfl_xor_sync(full, peak, 1, 4));
            const unsigned e = ue8m0(peak);
            const float inv = inv_ue8m0(e);
            if ((col & 31) == 0) read.scale[(base + col) / 32] = uint8_t(e);
            #pragma unroll
            for (int j = 0; j < 8; j += 2)
                reinterpret_cast<uint16_t*>(read.data + base + col)[j/2] =
                    e4m3x2(x[j] * inv, x[j+1] * inv);
        }
    }
}

template<int Reads>
__global__ void wide_kernel(const bf* streams, Hbm5WideWrite wr,
                            Hbm5WideRead first, Hbm5WideRead second, int logical_rows) {
    __shared__ Factors f;
    __shared__ RowMean<width> partial;
    const int tid = threadIdx.x;
    if (tid < 3) {
        if (wr.update) {
            f.write[tid] = 2.0f * sigmoid(f32(as_bf(wr.write_logit)[tid]));
            f.retain[tid] = fmaf(-0.1f, sigmoid(-f32(as_bf(wr.retention_logit)[tid])), 1.0f);
        }
        if constexpr (Reads >= 1) f.first[tid] = read_factor(first, tid);
        if constexpr (Reads == 2) f.second[tid] = read_factor(second, tid);
    }
    __syncthreads();
    const int col = tid * 8;
    const size_t base = size_t(blockIdx.x) * width;
    float a[8] = {}, b[8] = {};
    if (col < width) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t i = base + col + j;
            float u = wr.update ? f32(as_bf(wr.update)[i]) : 0.0f;
            if (wr.extra_update) u += f32(as_bf(wr.extra_update)[i]);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const size_t p = base * 3 + width * s + col + j;
                float x = f32(streams[p]);
                if (wr.update) {
                    x = rounded(fmaf(u, f.write[s], x * f.retain[s]));
                    as_bf(wr.streams_out)[p] = bf16(x);
                }
                if constexpr (Reads >= 1) a[j] = fmaf(f.first[s], x, a[j]);
                if constexpr (Reads == 2) b[j] = fmaf(f.second[s], x, b[j]);
            }
        }
    }
    if constexpr (Reads >= 1) finish_read(first, col, base, a, partial, logical_rows);
    if constexpr (Reads == 2) finish_read(second, col, base, b, partial, logical_rows);
}

#include "sm120_verify_wide.cuh"

bool valid_read(const Hbm5WideRead* read) {
    return !read || (read->read_logit && read->norm && (read->normed || read->data)
                     && bool(read->data) == bool(read->scale));
}

} // namespace
} // namespace hbm5

extern "C" cudaError_t hbm5_pack_fp8_d2(const void* src,uint8_t* data,
                                        uint16_t* scales,int n,int k,cudaStream_t stream) {
    if (!src || !data || !scales || !hbm5::shape(n,k,32) || n%16 || n/16>65535 ||
        ((reinterpret_cast<uintptr_t>(data)|reinterpret_cast<uintptr_t>(scales))&15))
        return cudaErrorInvalidValue;
    hbm5::pack_d2_kernel<<<dim3(k/32,n/16),512,0,stream>>>(
        static_cast<const hbm5::bf*>(src),data,scales,k);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_pack_fp8_mx32(const void* src,uint8_t* data,
                                          uint16_t* scales,int n,int k,cudaStream_t stream) {
    if (!src || !data || !scales || !hbm5::shape(n,k,32) || n%16 ||
        (reinterpret_cast<uintptr_t>(data)&15) || (reinterpret_cast<uintptr_t>(scales)&3))
        return cudaErrorInvalidValue;
    hbm5::pack_mx32<<<size_t(n)*k/256,256,0,stream>>>(
        static_cast<const hbm5::bf*>(src),data,scales,k);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_pack_fp8_b32(const void* src,uint8_t* data,
                                         uint16_t* scales,int n,int k,cudaStream_t stream) {
    if (!src || !data || !scales || !hbm5::shape(n,k,32) || n%16 ||
        (reinterpret_cast<uintptr_t>(data)&15) || (reinterpret_cast<uintptr_t>(scales)&3))
        return cudaErrorInvalidValue;
    const size_t count=size_t(n)*k;
    hbm5::pack_fp8_b32_kernel<<<count/256,256,0,stream>>>(
        static_cast<const hbm5::bf*>(src),data,scales,k);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_fp8_b32_prepare(const void* src,void* scratch,
                                             int rows,int k,cudaStream_t stream) {
    if (!src || !scratch || !hbm5::shape(rows,k,32) ||
        (reinterpret_cast<uintptr_t>(src)&7) || (reinterpret_cast<uintptr_t>(scratch)&15))
        return cudaErrorInvalidValue;
    const size_t count=size_t(rows)*k;
    hbm5::prepare_fp8_b32_kernel<<<(count+1023)/1024,256,0,stream>>>(
        static_cast<const hbm5::bf*>(src),static_cast<uint8_t*>(scratch),count);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_pack_mxfp8(const void* src, const float* s, uint8_t* dst,
                                      uint8_t* scale, int n, int k,
                                      uint32_t* flags, cudaStream_t stream) {
    if (!src || !s || !dst || !scale || !flags || !hbm5::shape(n, k, 32) ||
        (uintptr_t(src) & 1) || (uintptr_t(s) & 3) || (uintptr_t(dst) & 3) ||
        (uintptr_t(flags) & 3))
        return cudaErrorInvalidValue;
    const size_t count = size_t(n) * k;
    hbm5::pack_kernel<<<(count+1023)/1024, 256, 0, stream>>>(
        static_cast<const hbm5::bf*>(src), s, dst, scale, count, flags);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_quantize(const void* src, uint8_t* dst, uint8_t* scale,
                                    int rows, int k, cudaStream_t stream) {
    if (!src || !dst || !scale || !hbm5::shape(rows, k, 32) ||
        (uintptr_t(src) & 1) || (uintptr_t(dst) & 3)) return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * k;
    hbm5::quant_kernel<<<(count+1023)/1024, 256, 0, stream>>>(
        static_cast<const hbm5::bf*>(src), dst, scale, count);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_rms_norm(const void* x, const void* w, void* y,
                                    int rows, int k, float eps, cudaStream_t stream) {
    return hbm5_rms_norm_ordered(x,w,y,rows,k,eps,stream,0);
}
extern "C" cudaError_t hbm5_rms_norm_ordered(const void* x, const void* w, void* y,
                                    int rows, int k, float eps, cudaStream_t stream, int decode_order) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    using namespace hbm5;
    if (!x || !w || !y || !shape(rows, k) || !std::isfinite(eps) || eps <= 0 ||
        ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & (k == width ? 7 : 1)))
        return cudaErrorInvalidValue;
    if (k == width) {
        rms_3072_kernel<<<rows, contiguous_rms_threads(decode_order ? 1:rows), 0, stream>>>(
            static_cast<const bf*>(x), static_cast<const bf*>(w), static_cast<bf*>(y), eps);
    } else {
        rms_kernel<<<rows, 256, 0, stream>>>(static_cast<const bf*>(x), static_cast<const bf*>(w), static_cast<bf*>(y), k, eps);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_wide(const void* streams, const Hbm5WideWrite* write,
                                const Hbm5WideRead* first, const Hbm5WideRead* second,
                                int rows, cudaStream_t stream) {
    return hbm5_wide_ordered(streams,write,first,second,rows,stream,0);
}
extern "C" cudaError_t hbm5_wide_ordered(const void* streams, const Hbm5WideWrite* write,
                                const Hbm5WideRead* first, const Hbm5WideRead* second,
                                int rows, cudaStream_t stream, int decode_order) {
    if (unsigned(decode_order)>1) return cudaErrorInvalidValue;
    using namespace hbm5;
    if (!streams || !shape(rows, width) || (!write && !first) || (second && !first)
        || !valid_read(first) || !valid_read(second)
        || (write && (!write->update || !write->write_logit ||
                      !write->retention_logit || !write->streams_out)))
        return cudaErrorInvalidValue;
    const auto* src = static_cast<const bf*>(streams);
    const Hbm5WideWrite wr = write ? *write : Hbm5WideWrite{};
    const int logical_rows=decode_order ? 1:rows;
    if (second) wide_kernel<2><<<rows, 512, 0, stream>>>(src, wr, *first, *second, logical_rows);
    else if (first) wide_kernel<1><<<rows, 512, 0, stream>>>(src, wr, *first, Hbm5WideRead{}, logical_rows);
    else wide_kernel<0><<<rows, 512, 0, stream>>>(src, wr, Hbm5WideRead{}, Hbm5WideRead{}, logical_rows);
    return cudaGetLastError();
}

extern "C" cudaError_t hbm5_dsa_wide(const void* streams,const Hbm5WideWrite* write,
        const Hbm5WideRead* first,const Hbm5WideRead* second,int rows,cudaStream_t stream) {
    using namespace hbm5;
    if(!streams || !first || (rows!=4 && rows!=8 && rows!=16) ||
       !valid_read(first) || !valid_read(second) ||
       ((uintptr_t(streams)|uintptr_t(first->norm)|uintptr_t(first->normed))&7) ||
       (uintptr_t(first->data)&3))return cudaErrorInvalidValue;
    const auto* x=static_cast<const RmsVec4*>(streams);
    if(write) {
        if(second || !first->data || first->normed || !write->update || write->extra_update ||
           !write->write_logit || !write->retention_logit || !write->streams_out ||
           ((uintptr_t(write->update)|uintptr_t(write->streams_out))&7))return cudaErrorInvalidValue;
        verify_wide::residual<1,true><<<rows,256,0,stream>>>(x,*write,*first,{});
    } else if(second) {
        if(!first->data || !first->normed || !second->normed || second->data ||
           ((uintptr_t(second->norm)|uintptr_t(second->normed))&7))return cudaErrorInvalidValue;
        verify_wide::residual<2,false><<<rows,256,0,stream>>>(x,{},*first,*second);
    } else {
        if(first->data || !first->normed)return cudaErrorInvalidValue;
        verify_wide::residual<1,false><<<rows,256,0,stream>>>(x,{},*first,{});
    }
    return cudaGetLastError();
}
