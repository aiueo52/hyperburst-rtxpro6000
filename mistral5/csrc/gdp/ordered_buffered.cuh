#pragma once
namespace wave {
template<int Warps> struct alignas(16) Slice {
    float4 q[T][K/4],k[U][K/4];
    float v[U][4*Warps],alpha[T],beta[U];
};
template<int Warps>
__device__ __forceinline__ void copy(Slice<Warps>* dst,const OrderedTile* src,bool live) {
    static_assert(Warps==2);
    static_assert(sizeof(Slice<Warps>)==16384+384*Warps+128);
    // All Q and K vectors remain contiguous. Retain only the V channels
    // belonging to this CTA. Alpha and beta occupy the last eight vectors.
    #pragma unroll
    for (int j=0;j<2;++j) {
        if(live) {
            #pragma unroll
            for (int n=0;n<16/Warps;++n) {
                int idx=512*j+threadIdx.x+n*32*Warps;
                __pipeline_memcpy_async(reinterpret_cast<uint4*>(dst)+idx,
                        reinterpret_cast<const uint4*>(src)+idx,16);
            }
        }
        if (j==0)__pipeline_commit();
    }
    if(live) {
        int i=threadIdx.x;
        if (i<U*Warps) {
            int offset=(i/Warps)*(V/4)+blockIdx.y*Warps+(i%Warps);
            __pipeline_memcpy_async(reinterpret_cast<uint4*>(dst->v)+i,
                reinterpret_cast<const uint4*>(src->v)+offset,16);
        } else if(i<U*Warps+8) {
            int part=i-U*Warps;
            __pipeline_memcpy_async(reinterpret_cast<uint4*>(dst)+1024+U*Warps+part,
                reinterpret_cast<const uint4*>(src)+1024+U*(V/4)+part,16);
        }
    }
    __pipeline_commit();
}
template<class Tile>
__device__ __forceinline__ void step(DecodeRow& s,const Tile& tile,const Args& a,int t,int slot,int h,int v,int local) {
    s.scale(tile.alpha[slot]);
    #pragma unroll
    for(int j=0;j<R;++j) {
        LaneVector key;
        int k=R*slot+j;
        key.read(tile.k[k]);
        float z=key.dot(s);
        key.update(s,(tile.v[k][local]-z)*tile.beta[k]);
    }
    LaneVector query;query.read(tile.q[slot]);
    float b=query.dot(s);
    if(!(threadIdx.x&7))output(a,t,h)[v]=__float2bfloat16_rn(b);
}
template<int Warps,bool Partial,int Mode>
__global__ void __launch_bounds__(32*Warps) transport(Args a,const OrderedTile* tiles) {
    static_assert(Partial && Warps==2 && Mode==1);
    using Stage=Slice<Warps>;
    __shared__ Stage stage[2];
    begin(a);
    const int b=blockIdx.x/H,h=blockIdx.x%H;
    const int v=blockIdx.y*(4*Warps)+threadIdx.x/8;
    Row row;
    if(!row.init(a,b,a.tokens)||row.slot==HBM5_GDP_PAD)return;
    const int pos=a.positions?a.positions[b]:0;
    if(pos<0 || pos>1048576-(row.end-row.first)) {
        if(!threadIdx.x)error(a,HBM5_GDP_BAD_RANGE);
        return;
    }
    DecodeRow state;state.load(a,row.slot,h,v);
    constexpr int wait=2;
    int id=base(a,b),head=0;
    copy<Warps>(stage,tiles+id*H+h,true);
    for(int start=row.first-pos%T;start<row.end;start+=T,++id,head^=1) {
        const bool next=start+T<row.end;
        __syncthreads();
        copy<Warps>(stage+(head^1),tiles+(id+int(next))*H+h,next);
        __pipeline_wait_prior(wait);
        __syncthreads();
        const int first=max(row.first,start),last=min(row.end,start+T);
        // Each warp owns four local V channels. The two-token unroll
        // preserves all three ordered updates and a query per token.
        const int local=threadIdx.x/8;
        #pragma unroll 2
        for(int i=0;i<last-first;++i)step(state,stage[head],a,first+i,i,h,v,local);
        int dst=row.dest(a,last-1);if(dst>=0)state.store(a,dst,h,v);
    }
    __pipeline_wait_prior(0);
}
} // namespace wave
