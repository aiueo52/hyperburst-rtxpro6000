#pragma once
namespace joint15 {
using namespace wo_lanes;
template<int K,bool Encode>
__device__ __forceinline__ void pack(Launch a,int row) {
    auto dst=tables<K>(a);
    #pragma unroll 1
    for(int col=4*threadIdx.x;col<K;col+=512) {
        auto raw=reinterpret_cast<const RmsVec4*>(a.x+row*K+col)[0];
        float x[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            x[j]=f32(raw.x[j]);
            if constexpr(Encode) {
                unsigned r=__bfloat16_as_ushort(raw.x[j]),e=(r>>7)&255;
                int pos=col+j,base=row*K+(pos&~31);
                // Select B[g,p] directly at the lane loading the quartet.
                // Its output exponent uses a separate g+8p permutation.
                int token=token_addr(pos);
                int source=4*(pos&7)+((pos>>3)&3);
                dst.code[base+token]=e?d4::activation(r):0;
                dst.exp[base+source]=uint8_t(e);
            }
        }
        paired::pack_x<K>(x,a.packed,a.n,row,col);
    }
}

struct Task {Output a;Views q;int align;};
// Each 128-thread CTA consumes the four workers of a 512-channel strip.
// All four warps read the same initialized factors after the local barrier.
// One 4-bit field per row is incremented by its six tile owners. The
// acquire/release chain publishes all mixed columns before the RMS warp.
template<bool Serial,int Unroll>
__device__ __forceinline__ void finish(Output a,Launch w,Views q,int region,const WideFactors& f) {
    constexpr unsigned owners=D/512;
    static_assert(D==3072 && owners==6);
    int tid=threadIdx.x,row=region/owners,c0=region%owners*512;
    visit<Serial,Unroll,512,4>(w,q,region*4+tid/32);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<512;i+=128) {
        int c=c0+i+tid;
        write_streams(a,f,row,c,f32(a.update[row*D+c]));
    }
    if(!a.next.read_logit)return;
    __shared__ int last;
    __syncthreads();
    if(!tid) {
        int shift=4*(row&7);
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> ticket(a.tickets[row/8]);
        unsigned old=ticket.fetch_add(1u<<shift,cuda::memory_order_acq_rel);
        last=((old>>shift)&15u)==owners-1;
    }
    __syncthreads();
    if(last && tid<32) {
        auto start=size_t(row)*D;
        float ss=row_warp_512(a.mixed+start,tid);
        normalize_reader(a,start,tid,32,inverse_rms(warp_sum(ss)));
    }
    // Protect the per-CTA last-owner slot during persistent iteration.
    __syncthreads();
}
template<bool Serial,int Unroll>
__global__ void __launch_bounds__(128,2) commit(Task req) {
    const auto& a=req.a;
    Launch w{a.wo.fp8,a.x,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D),a.update,a.n};
    __shared__ WideFactors f;
    writers::load_factors(a,f);
    __syncthreads();
    finish<Serial,Unroll>(a,w,req.q,blockIdx.x,f);
}
template<int M,bool Serial,int Unroll,bool Joined>
__global__ void __launch_bounds__(128,2) gdp_wo_wide_write_joint(Task req) {
    const auto& a=req.a;
    Launch w{a.wo.fp8,a.x,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D),a.update,a.n};
    auto grid=cooperative_groups::this_grid();
    for(int row=blockIdx.x;row<a.n;row+=gridDim.x)pack<O,true>(w,row);
    grid.sync();
    int count=((a.n+8*M-1)/(8*M))*(D/64);
    for(int item=blockIdx.x;item<count;item+=gridDim.x)
        centre<O,M,true>(w,item,128*0x1p-24f);
    if constexpr(Joined) {
        grid.sync();
        __shared__ WideFactors f;
        writers::load_factors(a,f);
        __syncthreads();
        for(int region=blockIdx.x;region<a.n*(D/512);region+=gridDim.x)
            finish<Serial,Unroll>(a,w,req.q,region,f);
    }
}

// All short choices admit either four or eight rows in the original
// launch. Keep that path if a resident cooperative grid is unavailable.
inline cudaError_t unavailable(Task req,cudaStream_t s) {
    if(req.align==2) return middle_wo::launch<4,true,true,false>(req.a,req.align,s);
    return middle_wo::launch<8,false,true,false>(req.a,req.align,s);
}
inline cudaError_t joined(Task req,cudaStream_t s) {
    const int regions=req.a.n*(D/512);
    if(req.align==2)
        return batch_launch<gdp_wo_wide_write_joint<1,true,8,true>,128,unavailable>(req,regions,s);
    return batch_launch<gdp_wo_wide_write_joint<1,false,8,true>,128,unavailable>(req,regions,s);
}
// Retain both original wide classifier geometries. Only the final
// ordered contraction and the in-place reader/writer share a launch.
template<int M,int Unroll>
inline cudaError_t wide(Task req,cudaStream_t s) {
    const auto& a=req.a;
    Launch w{a.wo.fp8,a.x,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D),a.update,a.n};
    coupled::pack_wo<true><<<a.n,128,0,s>>>(w);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    if constexpr(M==1)coupled::classify<O><<<((a.n+7)/8)*(D/64),128,0,s>>>(w,128*0x1p-24f);
    else screen<M><<<((a.n+8*M-1)/(8*M))*(D/64),128,0,s>>>(w,128*0x1p-24f);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    const int regions=a.n*(D/512);
    if(req.align==2)commit<true,Unroll><<<regions,128,0,s>>>(req);
    else commit<false,Unroll><<<regions,128,0,s>>>(req);
    return cudaGetLastError();
}
} // namespace joint15
