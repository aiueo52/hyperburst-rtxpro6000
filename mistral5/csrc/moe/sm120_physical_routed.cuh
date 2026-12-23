#pragma once
// Physical prefill keeps the K32 sequence of the original tiled warp.
// The matching input operand holds both K32 fragments of a K64 group
// in a single aligned 128-bit vector per lane. No W1 or W2 repack.
namespace physical_dense {
__global__ void prepare(const uint8_t* x,uint4* y,int rows) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size_t(rows)*(latent_dim/16)) return;
    const unsigned* w=reinterpret_cast<const unsigned*>(x)+(i&~size_t(3))*4+(i&3);
    y[i]=make_uint4(w[0],w[4],w[8],w[12]);
}
__device__ __forceinline__ void hidden(float a,float b,float c,float d,int slot,int col,
                                         uint8_t* dst,uint8_t* scales) {
    const int g=(threadIdx.x&31)>>2;
    a=activate<true>(a);b=activate<true>(b);c=activate<true>(c);d=activate<true>(d);
    float peak=fmaxf(fmaxf(a,b),fmaxf(c,d));
    #pragma unroll
    for (int i=16;i>=4;i>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,i));
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    const unsigned ab=e4m3x2(a*inv,b*inv),cd=e4m3x2(c*inv,d*inv);
    // Each group of four g lanes owns a 4x4 E4M3 byte matrix.
    // Two butterflies route the four adjacent columns to one word.
    unsigned v=ab|(cd<<16);
    v=__byte_perm(v,__shfl_xor_sync(full,v,4),g&1 ? 0x3715 : 0x6240);
    v=__byte_perm(v,__shfl_xor_sync(full,v,8),g&2 ? 0x3276 : 0x5410);
    if(slot<0) return;
    const int j=slot*(hidden_dim/32)+col/32;
    const int p=2*(g&1)+(g>>2), h=(g>>1)&1;
    reinterpret_cast<unsigned*>(dst)[(j/2*4+p)*4+2*(j&1)+h]=v;
    if (!g) scales[j]=uint8_t(e);
}

struct B64 {
    uint4 value;
    unsigned scale;
    template<int Half>
    __device__ __forceinline__ BFrag get() const {
        if constexpr (Half) return {value.z,value.w,scale>>8};
        else return {value.x,value.y,scale};
    }
};
template<int K>
__device__ __forceinline__ B64 load(Hbm5Mx8 x,int row,int j) {
    const size_t i=size_t(row)*(K/64)+j;
    return {reinterpret_cast<const uint4*>(x.data)[4*i+(threadIdx.x&3)],
            reinterpret_cast<const uint16_t*>(x.scale)[i]};
}

// Preserve which ranks receive the short W2 association. The physical
// grouping pass has already stabilized all one- and two-slot tails.
template<bool Pair>
__device__ __forceinline__ void tail(Hbm5Expert expert,Hbm5Mx8 x,const int* slots,
                                        int col,bf* projected) {
    constexpr int k=hidden_dim,tokens=Pair ? 2:1;
    const int a=col+((threadIdx.x&31)>>2);
    StripedW2 part[tokens]={};
    #pragma unroll 1
    for(int j=0;j<k/64;++j) {
        const auto w=load_w4<k>(expert.w2,expert.s2,a,j,true);
        const auto lo=unpack_w4<0,k>(w),hi=unpack_w4<1,k>(w);
        #pragma unroll
        for(int i=0;i<tokens;++i) {
            const B64 v=load<k>(x,slots[i],j);
            part[i].consume(lo,v.get<0>(),j*2,!Pair);
            part[i].consume(hi,v.get<1>(),j*2+1,!Pair);
        }
    }
    #pragma unroll
    for(int i=0;i<tokens;++i) {
        const auto y=part[i].finish(!Pair);
        if (!(threadIdx.x&3)) {
            const size_t off=size_t(slots[i])*latent_dim+a;
            projected[off]=bf16(y.x); projected[off+8]=bf16(y.y);
        }
    }
}

template<bool First,int Frags,bool Stream>
__device__ __forceinline__ void panel(float4 (&sum)[2*Frags],Hbm5Mx8 x,int row,int next,
                                      const uint8_t* weight,const uint8_t* scale,int col,int j) {
    constexpr int K=First ? latent_dim:hidden_dim;
    const int lane=threadIdx.x&31;
    const B64 u=load<K>(x,row,j);
    B64 v{};
    if (next>=0) v=load<K>(x,next,j);
    #pragma unroll
    for(int f=0;f<Frags;++f) {
        const int tile=((col>>4)+f)*(K/64)+j;
        const auto* a=weight+tile*512+lane*16;
        const PackedA w{First ? (Stream ? stream_w4(a):*reinterpret_cast<const uint4*>(a))
                              : get_columns<Stream>(reinterpret_cast<const uint4*>(weight+tile*512),lane),
             reinterpret_cast<const uint16_t*>(scale)[tile*16+(lane>>2)*2+(lane&1)]};
        #pragma unroll
        for(int half=0;half<2;++half) {
            const AFrag reg=half ? unpack_w4<1,K>(w):unpack_w4<0,K>(w);
            const BFrag a0=half ? u.get<1>():u.get<0>();
            if constexpr (First) mx_mma<true>(sum[f],reg,a0);
            else mx_product<true>(sum[f],reg,a0);
            if (next>=0) {
                const BFrag a1=half ? v.get<1>():v.get<0>();
                if constexpr (First) mx_mma<true>(sum[f+Frags],reg,a1);
                else mx_product<true>(sum[f+Frags],reg,a1);
            }
        }
    }
}

template<bool First,int Frags,bool Stream,int Unroll>
__global__ void project(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,
                        uint8_t* output,uint8_t* sh,bf* projected) {
    constexpr int N=First ? hidden_dim:latent_dim;
    constexpr int K=First ? latent_dim:hidden_dim;
    constexpr int tiles=N/(Frags*16);
    static_assert(N%(16*Frags)==0 && (!First || !(Frags&1)));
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
    const int left=n-start;
    const int* slot=groups.slots+size_t(idx)*rows+start;
    const Hbm5Expert e=table[idx];
    const int col=slab*(16*Frags);
    if constexpr (!First) if (left<=2) {
        #pragma unroll 1
        for (int j=0;j<Frags;++j) {
            if (left==1) tail<false>(e,x,slot,col+16*j,projected);
            else tail<true>(e,x,slot,col+16*j,projected);
        }
        return;
    }
    const auto a=resolve_slot(slot,left);
    Slot b{-1,-1,-1};
    if (left>8) b=resolve_slot(slot+8,left-8);
    const int row=First ? a.in/top:a.in;
    const int next=b.in<0 ? -1 : First ? b.in/top:b.in;
    float4 sum[2*Frags]={};
    #pragma unroll Unroll
    for (int j=0;j<K/64;++j)
        panel<First,Frags,Stream>(sum,x,row,next,First?e.w1:e.w2,First?e.s1:e.s2,col,j);
    #pragma unroll
    for(int i=0;i<2;++i) if (!i || next>=0) {
        const auto token=i ? b:a;
        const auto* v=sum+Frags*i;
        #pragma unroll
        for (int j=0;j<Frags;j+=(First ? 2:1)) {
            if constexpr (First) {
                hidden(v[j].x,v[j].z,v[j+1].x,v[j+1].z,token.out0,col+16*j,output,sh);
                hidden(v[j].y,v[j].w,v[j+1].y,v[j+1].w,token.out1,col+16*j,output,sh);
            } else expert_out<false>(v+j,token,col+16*j,nullptr,nullptr,projected);
        }
    }
}
template<bool First,int Frags,bool Stream=true,int Unroll=2>
cudaError_t launch(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    Hbm5Mx8 x{a.hidden,a.sh};
    if constexpr (First) {
        auto* dst=reinterpret_cast<uint4*>(a.projected);
        prepare<<<(rows*(latent_dim/16)+127)/128,128,0,s>>>(a.x,dst,rows);
        if(const auto err=cudaGetLastError();err!=cudaSuccess) return err;
        x={reinterpret_cast<const uint8_t*>(dst),a.sx};
    }
    const int n=First ? hidden_dim:latent_dim;
    const int tiles=group_bound(rows)*(n/(Frags*16));
    project<First,Frags,Stream,Unroll><<<(tiles+3)/4,128,0,s>>>(
                          table,a.groups,rows,x,a.hidden,a.sh,a.projected);
    return cudaGetLastError();
}
} // namespace physical_dense
