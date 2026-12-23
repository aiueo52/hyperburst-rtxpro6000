#pragma once

// The existing route kernel stabilizes the final one- and two-row tails.
// Keep its rank slots, attach the compact base only to the private tile
// list, and use all live positions with no per-expert padding.
namespace long_route {
using physical_dense::B64;
static_assert(experts==512 && group_width==16);
__global__ void tag_tiles(Groups groups) {
    __shared__ uint32_t cursor;
    const int e=threadIdx.x;
    if(!e)cursor=0;
    __syncthreads();
    groups.prefix[e]=atomicAdd(&cursor,uint32_t(groups.counts[e]));
}
// A K64 address transposed over the live ranks of one group. The
// exclusive prefix is private to this invocation. W2 scatters back to
// the original token/rank addresses before any cross-expert reduction.
struct Band {
    size_t base;
    int size;
    __device__ __forceinline__ Band(size_t start,int n):base(start),size(n){}
    template<int K>
    __device__ __forceinline__ size_t index(size_t rank,int j) const {
        return base*(K/64-1)+rank+size_t(size)*j;
    }
    template<int K>
    __device__ __forceinline__ B64 load(Hbm5Mx8 x,size_t rank,int j) const {
        const size_t tile=index<K>(rank,j);
        return {reinterpret_cast<const uint4*>(x.data)[tile*4+(threadIdx.x&3)],
                reinterpret_cast<const uint16_t*>(x.scale)[tile]};
    }
};

struct Four { unsigned word,scale; };
__device__ __forceinline__ Four encode(float a,float b,float c,float d) {
    const int g=(threadIdx.x&31)>>2;
    a=activate<true>(a);b=activate<true>(b);c=activate<true>(c);d=activate<true>(d);
    float peak=fmaxf(fmaxf(a,b),fmaxf(c,d));
    #pragma unroll
    for (int i=16;i>=4;i>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,i));
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    const unsigned ab=e4m3x2(a*inv,b*inv),cd=e4m3x2(c*inv,d*inv);
    unsigned v=ab|(cd<<16);
    v=__byte_perm(v,__shfl_xor_sync(full,v,4),g&1 ? 0x3715 : 0x6240);
    v=__byte_perm(v,__shfl_xor_sync(full,v,8),g&2 ? 0x3276 : 0x5410);
    return {v,e};
}
template<int F,bool Odd>
__device__ __forceinline__ void store(const float4* v,int64_t rank,int col,Band band,
                                        uint8_t* hidden,uint8_t* sh) {
    constexpr int H=hidden_dim;
    const int g=(threadIdx.x&31)>>2;
    Four code[F/2];
    #pragma unroll
    for(int i=0;i<F/2;++i) {
        const auto a=v[2*i],b=v[2*i+1];
        code[i]=Odd ? encode(a.y,a.w,b.y,b.w) : encode(a.x,a.z,b.x,b.z);
    }
    const int p=2*(g&1)+(g>>2),h=(g>>1)&1;
    const size_t tile=rank>=0 ? band.template index<H>(size_t(rank),col/64) : 0;
    static_assert(F==4);
    {
        const unsigned a=__shfl_xor_sync(full,code[0].word,8),b=__shfl_xor_sync(full,code[1].word,8);
        if (rank>=0 && !h) {
            reinterpret_cast<uint4*>(hidden)[tile*4+p]=make_uint4(code[0].word,a,code[1].word,b);
            if(!g)reinterpret_cast<uint16_t*>(sh)[tile]=uint16_t(code[0].scale|(code[1].scale<<8));
        }
    }
}

template<bool Pair>
__device__ __forceinline__ void tail(Hbm5Expert e,Hbm5Mx8 x,const int* slots,Band band,
                                        size_t base,int col,bf* result) {
    constexpr int K=hidden_dim,n=Pair?2:1;
    const int a=col+((threadIdx.x&31)>>2);
    StripedW2 part[n]={};
    #pragma unroll 1
    for(int j=0;j<K/64;++j) {
        const auto w=load_w4<K>(e.w2,e.s2,a,j,true);
        const auto lo=unpack_w4<0,K>(w),hi=unpack_w4<1,K>(w);
        #pragma unroll
        for(int i=0;i<n;++i) {
            const B64 v=band.template load<K>(x,base+size_t(i),j);
            part[i].consume(lo,v.get<0>(),j*2,!Pair);
            part[i].consume(hi,v.get<1>(),j*2+1,!Pair);
        }
    }
    #pragma unroll
    for(int i=0;i<n;++i) {
        const auto y=part[i].finish(!Pair);
        if (!(threadIdx.x&3)) {
            const size_t off=size_t(slots[i])*latent_dim+a;
            result[off]=bf16(y.x);result[off+8]=bf16(y.y);
        }
    }
}
template<bool First>
__global__ void project(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,
                        uint8_t* hidden,uint8_t* sh,bf* projected) {
    constexpr int F=4;
    constexpr int N=First ? hidden_dim:latent_dim;
    constexpr int K=First ? latent_dim:hidden_dim;
    constexpr int tiles=N/(F*16);
    static_assert(N%(F*16)==0 && (!First || !(F&1)));
    const int tile=blockIdx.x*4+threadIdx.x/32;
    const int group=tile/tiles;
    if (group>=groups.counts[experts]) return;
    int slab=tile%tiles;
    const auto task=groups.tiles[group];
    const int idx=task.x,n=groups.counts[idx];
    int start=task.y;
    if (n>group_width) {
        const int count=(n+group_width-1)/group_width;
        const int pos=(start/group_width)*tiles+slab;
        slab=pos/count;
        start=(pos-slab*count)*group_width;
    }
    const int left=min(group_width,n-start);
    const size_t base=size_t(groups.prefix[idx])+size_t(start);
    const int* slots=groups.slots+size_t(idx)*rows+start;
    const Hbm5Expert e=table[idx];
    const int col=slab*(16*F);
    const Band band(base,left);
    if constexpr (!First) if(left<=2) {
        #pragma unroll 1
        for (int j=0;j<F;++j) {
            if(left==1)tail<false>(e,x,slots,band,base,col+16*j,projected);
            else tail<true>(e,x,slots,band,base,col+16*j,projected);
        }
        return;
    }
    const int lane=threadIdx.x&31,g=lane>>2,p=(lane&3)*2;
    const int64_t row0=int64_t(base)+(g<left?g:0),row1=int64_t(base)+(g+8<left?g+8:8);
    const int64_t src0=First ? int64_t(slots[g<left?g:0]/top):row0;
    const int64_t src1=left<=8 ? int64_t(-1):First ? int64_t(slots[8+g<left?g+8:8]/top):row1;
    float4 sum[2*F]={};
    #pragma unroll 2
    for (int j=0;j<K/64;++j) {
        B64 b,c{};
        if constexpr(First) {
            b=physical_dense::load<K>(x,int(src0),j);
            if(src1>=0)c=physical_dense::load<K>(x,int(src1),j);
        } else {
            b=band.template load<K>(x,size_t(src0),j);
            if(src1>=0)c=band.template load<K>(x,size_t(src1),j);
        }
        #pragma unroll
        for(int f=0;f<F;++f) {
            const int id=((col>>4)+f)*(K/64)+j;
            const auto* weight=First?e.w1:e.w2;
            const auto* scale=First?e.s1:e.s2;
            const uint8_t* src=weight+id*512+lane*16;
            const PackedA w{First ? *reinterpret_cast<const uint4*>(src)
                               : get_columns<false>(reinterpret_cast<const uint4*>(weight+id*512),lane),
                reinterpret_cast<const uint16_t*>(scale)[id*16+g*2+(lane&1)]};
            #pragma unroll
            for(int h=0;h<2;++h) {
                const auto a=h ? unpack_w4<1,K>(w):unpack_w4<0,K>(w);
                const BFrag b0=h?b.get<1>():b.get<0>();
                if constexpr(First)mx_mma<true>(sum[f],a,b0);
                else mx_product<true>(sum[f],a,b0);
                if(src1>=0) {
                    const BFrag b1=h?c.get<1>():c.get<0>();
                    if constexpr(First)mx_mma<true>(sum[f+F],a,b1);
                    else mx_product<true>(sum[f+F],a,b1);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;++i) if(!i || src1>=0) {
        const auto* v=sum+i*F;
        const int pos=p+8*i;
        if constexpr(First) {
            store<F,false>(v,pos<left ? int64_t(base)+pos:-1,col,band,hidden,sh);
            store<F,true>(v,pos+1<left ? int64_t(base)+pos+1:-1,col,band,hidden,sh);
        } else {
            const Slot token{-1,pos<left?slots[pos]:-1,pos+1<left?slots[pos+1]:-1};
            #pragma unroll
            for(int j=0;j<F;++j)expert_out<false>(v+j,token,col+16*j,nullptr,nullptr,projected);
        }
    }
}


cudaError_t execute(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    tag_tiles<<<1,experts,0,s>>>(a.groups);
    if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    // The temporary transpose dies at the end of W1, before W2 writes.
    auto* y=reinterpret_cast<uint4*>(a.projected);
    physical_dense::prepare<<<(rows*(latent_dim/16)+127)/128,128,0,s>>>(a.x,y,rows);
    if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    const int groups=group_bound(rows);
    const int w1=groups*(hidden_dim/64),w2=groups*(latent_dim/64);
    project<true><<<(w1+3)/4,128,0,s>>>(table,a.groups,rows,{reinterpret_cast<uint8_t*>(y),a.sx},
                                        a.hidden,a.sh,a.projected);
    if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    project<false><<<(w2+3)/4,128,0,s>>>(table,a.groups,rows,{a.hidden,a.sh},
                                         a.hidden,a.sh,a.projected);
    return cudaGetLastError();
}
} // namespace long_route
