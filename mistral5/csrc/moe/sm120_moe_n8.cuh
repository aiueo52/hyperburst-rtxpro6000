#pragma once
// Turbo-only, one m16n8k32 per routed projection tile. Both operands
// retain their checkpoint precisions. W2's reduction order intentionally
// differs from the sixteen-stripe normal-mode reduction.
namespace routed_n8 {

__device__ __forceinline__ Slot location(Groups groups,int rank,int idx,int rows) {
    if (rows==1) return {rank,(threadIdx.x&3)?-1:rank,-1};
    return resolve_slot(groups.slots+idx*rows,groups.counts[idx]);
}

// Store K64 in the order read by one lane's two B fragments. Each of
// lanes 4g..4g+3 holds the same channel quartet for four token pairs.
// The two register exchanges collect four consecutive K positions.
// Return untransposed bytes to build a per-expert sector mask.
__device__ __forceinline__ unsigned save(float a,float b,float c,float d,int slot,int col,
                                        uint8_t* data,uint8_t* scale) {
    const int g=(threadIdx.x&31)>>2;
    a=activate<true>(a); b=activate<true>(b); c=activate<true>(c); d=activate<true>(d);
    float peak=fmaxf(fmaxf(a,b),fmaxf(c,d));
    #pragma unroll
    for(int delta=16;delta>=4;delta/=2) peak=fmaxf(peak,__shfl_xor_sync(full,peak,delta));
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    const unsigned raw=e4m3x2(a*inv,b*inv)|(unsigned(e4m3x2(c*inv,d*inv))<<16);
    unsigned v=__byte_perm(raw,__shfl_xor_sync(full,raw,4),(g&1)?0x3715u:0x6240u);
    v=__byte_perm(v,__shfl_xor_sync(full,v,8),(g&2)?0x3276u:0x5410u);
    if(slot<0)return 0u;
    const size_t k32=size_t(slot)*(hidden_dim/32)+col/32;
    const int p=((g&1)<<1)|(g>>2);
    reinterpret_cast<unsigned*>(data)[k32/2*16+p*4+(k32&1)*2+((g>>1)&1)]=v;
    if(!g)scale[k32]=uint8_t(e);
    return raw;
}

__global__ void first(const Hbm5Expert* table,Groups groups,const int32_t* ids,int rows,
                      Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,uint8_t* presence) {
    constexpr int k=latent_dim,slabs=hidden_dim/32;
    const int lane=threadIdx.x&31,task=blockIdx.x*4+threadIdx.x/32;
    const int rank=task/slabs,slab=task%slabs;
    if(rows>1 && rank>=groups.counts[experts])return;
    const int idx=rows==1?ids[rank]:groups.tiles[rank].x;
    if(idx<0) {
        if(!lane)presence[rank*slabs+slab]=0;
        return;
    }
    const auto s=location(groups,rank,idx,rows);
    const auto e=table[idx];
    const int row=s.in/top,col=slab*32+(lane>>2);
    W4Stage<2> cur;
    float4 v[2]={};
    load_stage<k>(cur,e.w1,e.s1,col,0,true);
    #pragma unroll 2
    for(int j=1;j<k/64;++j) {
        W4Stage<2> ahead;
        load_stage<k>(ahead,e.w1,e.s1,col,j,true);
        consume_stage<k,2,false,true>(v,cur,x,row,-1,j-1);
        cur=ahead;
    }
    consume_stage<k,2,false,true>(v,cur,x,row,-1,k/64-1);
    const auto a=save(v[0].x,v[0].z,v[1].x,v[1].z,s.out0,slab*32,hidden,sh);
    const auto b=save(v[0].y,v[0].w,v[1].y,v[1].w,s.out1,slab*32,hidden,sh);
    unsigned bits=0;
    #pragma unroll
    for(int i=0;i<4;i++) {
        const unsigned pred=__ballot_sync(full,(a|b)&(255u<<(8*i)));
        bits|=(unsigned((pred&65535u)!=0)+2*unsigned((pred>>16)!=0))<<(2*i);
    }
    if(!lane)presence[rank*slabs+slab]=uint8_t(bits);
}

// A CTA owns every slot for a single expert and output slab. The two
// warps partition K64 by parity. Each K32 weight fragment is consumed by
// one m16n8 operation over all genuine routes of that expert. Empty
// sectors are exactly zero across every active post-quantization slot.
__global__ void second(const Hbm5Expert* table,Groups groups,const int32_t* ids,int rows,
                       Hbm5Mx8 x,bf* out,const uint8_t* presence) {
    constexpr int k=hidden_dim,slabs=latent_dim/16;
    const int rank=blockIdx.x/slabs,slab=blockIdx.x%slabs;
    if(rows>1 && rank>=groups.counts[experts])return;
    const int idx=rows==1?ids[rank]:groups.tiles[rank].x;
    if(idx<0)return;
    const auto s=location(groups,rank,idx,rows);
    const auto e=table[idx];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,p=lane&3;
    const auto bits=reinterpret_cast<const unsigned*>(presence+rank*(k/32))[lane];
    const auto* input=reinterpret_cast<const uint4*>(x.data)+size_t(s.in)*(k/16)+p;
    const auto* sf=reinterpret_cast<const uint16_t*>(x.scale)+size_t(s.in)*(k/64);
    float4 chains[2]={};
    #pragma unroll 4
    for(int i=0;i<k/128;++i) {
        const int j=i*2+warp;
        const auto v=input[j*4];
        const unsigned scales=sf[j];
        const unsigned flags=__shfl_sync(full,bits,i)>>(16*warp);
        const auto a=channel_word(e,slab*(k/64)+j,flags);
        mx_product<true>(chains[0],unpack_w4<0,k>(a),{v.x,v.y,scales});
        mx_product<true>(chains[1],unpack_w4<1,k>(a),{v.z,v.w,scales>>8});
    }
    if(!finish_k<2>(chains))return;
    mx_append(chains[0],chains[1]);
    expert_out<false>(chains,s,slab*16,nullptr,nullptr,out);
}

cudaError_t launch(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t stream) {
    static_assert(top*(hidden_dim/32)<=latent_dim*sizeof(bf));
    auto* bits=reinterpret_cast<uint8_t*>(a.normalized);
    first<<<rows*top*(hidden_dim/128),128,0,stream>>>(table,a.groups,a.ids,rows,
        {a.x,a.sx},a.hidden,a.sh,bits);
    if(const auto e=cudaGetLastError();e!=cudaSuccess)return e;
    second<<<rows*top*(latent_dim/16),64,0,stream>>>(table,a.groups,a.ids,rows,
        {a.hidden,a.sh},a.projected,bits);
    return cudaGetLastError();
}
} // namespace routed_n8
