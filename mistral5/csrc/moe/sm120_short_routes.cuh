#pragma once
// Each span retains its own eight-expert batch, padded row count and
// original rank addresses. This second stage changes only the order
// of independent expert slabs, then dispatches a single owner per slab.
namespace short_span {
__global__ void schedule(Groups groups,unsigned* tags,int spans) {
    const int e=threadIdx.x;
    __shared__ int bins[5];
    if (e<5) bins[e]=0;
    int routes=0,count=0,kind=-2;
    bool narrow=true;
    for (int i=0;i<spans;++i) {
        const unsigned tag=tags[i*experts+e];
        if (!tag) continue;
        const int batch=(tag>>7)&15,pad=tag&127;
        const int plan=routed_plan<false>(batch,pad);
        if (routed_plan<true>(batch,pad)>0 || plan>0 || (count && plan!=kind)) narrow=false;
        kind=plan;
        tags[(count++)*experts+e]=tag;
        routes+=(tag>>11)&127;
    }
    groups.counts[e]=routes;
    __syncthreads();
    // Bin four is a register-only candidate. A positive sequence plan
    // or inconsistent final fold across spans leaves the task cooperative.
    // Keep the dispatch cutoff independent of the cooperative bin boundaries.
    constexpr int register_limit=4;
    const int bin=routes>16?0:routes>8?1:routes>4?2:routes>register_limit || !narrow?3:4;
    const int pos=routes ? atomicAdd(&bins[bin],1):0;
    __syncthreads();
    int prefix=0;
    #pragma unroll
    for (int i=0;i<4;++i) if (i<bin) prefix+=bins[i];
    if (routes) groups.tiles[prefix+pos]=make_int2(e,count);
    if (!e) {
        groups.counts[experts+1]=bins[0]+bins[1];
        groups.counts[experts+2]=bins[0]+bins[1]+bins[2]+bins[3];
        groups.counts[experts]=bins[0]+bins[1]+bins[2]+bins[3]+bins[4];
    }
}

// All contractions retain the source-span K256 tile boundaries and its
// final fold. A sector may be suppressed only when every contributing
// E4M3 byte at the corresponding K4 is zero in every participating row.
template<int N>
__device__ __forceinline__ unsigned votes(Hbm5Mx8 x,const int (&slots)[N],int pair) {
    const int lane=threadIdx.x&31;
    unsigned any=0;
    #pragma unroll
    for(int i=0;i<N;++i)
        any|=reinterpret_cast<const unsigned*>(x.data)[slots[i]*(hidden_dim/4)+pair*32+lane];
    return __ballot_sync(full,any!=0);
}
template<int N>
__device__ __forceinline__ void gather(int (&out)[N],const int2 job,const unsigned* tags,const int* slots) {
    if constexpr (N<=2) {
        const int first=tags[job.x]>>18;
        out[0]=slots[first];
        if constexpr (N==2)out[1]=slots[job.y==1 ? first+1:int(tags[experts+job.x]>>18)];
    } else {
        // Each slot belongs to one source span. The group's tags are
        // consecutive in source order, with a stride of experts.
        int tag=tags[job.x],used=0,source=0;
        #pragma unroll
        for (int i=0;i<N;++i) {
            if (used==((tag>>11)&127)) {
                tag=tags[(++source)*experts+job.x];used=0;
            }
            out[i]=slots[(tag>>18)+used++];
        }
    }
}

template<int N,bool Direct>
__device__ __forceinline__ void warp_output(const Hbm5Expert& e,Hbm5Mx8 x,
                     const int (&slots)[N],int col,bf* result) {
    constexpr int K=hidden_dim;
    StripedW2 part[N]={};
    #pragma unroll 1
    for (int pair=0;pair<K/128;++pair) {
        const unsigned mask=votes(x,slots,pair);
        #pragma unroll
        for(int step=0;step<2;++step) {
            const int j=pair*2+step;
            const unsigned flags=mask>>(16*step);
            const auto stage=channel_word(e,(col/16)*(K/64)+j,flags);
            #pragma unroll
            for(int h=0;h<2;++h) {
                const int block=j*2+h;
                const auto a=h ? unpack_w4<1,K>(stage):unpack_w4<0,K>(stage);
                #pragma unroll
                for(int i=0;i<N;++i) {
                    const auto b=load_mx_b(x,K,slots[i],block);
                    part[i].consume(a,{b.lo,0,b.scale},block,true);
                    part[i].consume(a,{0,b.hi,b.scale},block,Direct);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        float2 q[1]={part[i].finish(Direct)};
        ordered_output<false>(q,(threadIdx.x&3) ? -1:slots[i],col,nullptr,nullptr,result);
    }
}
template<int N>
__device__ __forceinline__ void narrow(const Hbm5Expert& e,Hbm5Mx8 x,int2 job,
                      const unsigned* tags,const int* slots,int col,bf* result) {
    int pos[N];
    gather(pos,job,tags,slots);
    if ((tags[job.x]&127u)==1) warp_output<N,true>(e,x,pos,col,result);
    else warp_output<N,false>(e,x,pos,col,result);
}
__global__ void sectors(const Hbm5Expert* table,Groups groups,int rows,
                    const unsigned* tags,Hbm5Mx8 x,bf* result) {
    constexpr int slabs=latent_dim/16;
    const int task=int(blockIdx.x*2+threadIdx.x/32);
    const int ix=groups.counts[experts+2]+task/slabs,col=task%slabs*16;
    if (ix>=groups.counts[experts]) return;
    const auto job=groups.tiles[ix];
    const auto e=table[job.x];
    const auto* slots=groups.slots+size_t(job.x)*rows;
    const int n=groups.counts[job.x];
    if (n==1)narrow<1>(e,x,job,tags,slots,col,result);
    else if(n==2)narrow<2>(e,x,job,tags,slots,col,result);
    else if(n==3)narrow<3>(e,x,job,tags,slots,col,result);
    else narrow<4>(e,x,job,tags,slots,col,result);
}

template<bool W1,int Warps>
__global__ void span_kernel(const Hbm5Expert* table,Groups groups,int rows,
                    const unsigned* tags,Hbm5Mx8 x,uint8_t* hidden,uint8_t* sh,bf* result,int range,bool direct) {
    constexpr int k=W1 ? latent_dim:hidden_dim,n=W1 ? hidden_dim:latent_dim;
    constexpr int cols=W1 ? 32:16, tiles=n/cols;
    constexpr int payload=cols*(k/2)/16, meta=cols*(k/32)/16;
    const int ix=blockIdx.x/tiles+(range==2 ? groups.counts[experts+1]:0), tile=blockIdx.x%tiles,col=tile*cols;
    const int stop=range==1 ? groups.counts[experts+1]:groups.counts[experts+(direct ? 2:0)];
    if (ix>=stop) return;
    const int2 job=groups.tiles[ix];
    const auto e=table[job.x];
    const auto* sf=W1 ? e.s1:e.s2;
    __shared__ uint4 data[payload],scales[meta];
    // Keep W1 in its lane-native layout. For W2 fetch each sector once,
    // then reuse its lane words for all source spans in this group.
    if constexpr (W1) {
        for (int j=threadIdx.x;j<payload;j+=blockDim.x)
            data[j]=stream_w4(e.w1+(tile*payload+j)*16);
    } else stage_columns(e,tile,data);
    for (int j=threadIdx.x;j<meta;j+=blockDim.x)
        scales[j]=stream_w4(sf+(tile*meta+j)*16);
    __syncthreads();
    // Assign consecutive work items to consecutive warps across short
    // segments too. No product or partial sum moves between two warps.
    int next=threadIdx.x/32;
    for (int i=0;i<job.y;++i) {
        const unsigned tag=tags[i*experts+job.x];
        const int plan=routed_plan<W1>((tag>>7)&15,tag&127);
        const int count=(tag>>11)&127;
        const int* slots=groups.slots+size_t(job.x)*rows+(tag>>18);
        if (plan<=0) {
            for (;next<count;next+=Warps) {
                if constexpr (!W1) {
                    if (plan<0) {
                        routed_stripes<false,true,true>(data,scales,x,slots[next],col,hidden,sh,result);
                        continue;
                    }
                }
                routed_stripes<W1,false,!W1>(data,scales,x,slots[next],col,hidden,sh,result);
            }
            next-=count;
        } else {
            for (;4*next<count;next+=Warps)
                routed_sequences<W1,!W1>(data,scales,x,slots+4*next,count-4*next,col,plan,hidden,sh,result);
            next-=(count+3)/4;
        }
    }
}

template<bool W1>
cudaError_t run(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t stream) {
    const Hbm5Mx8 x=W1 ? Hbm5Mx8{a.x,a.sx}:Hbm5Mx8{a.hidden,a.sh};
    constexpr int tiles=W1 ? hidden_dim/32:latent_dim/16;
    const int bound=std::min(rows*top,experts);
    const unsigned* tags=reinterpret_cast<const unsigned*>(a.latent);
    // W1 reuses a cooperative slab with four warps across all ranks.
    // W2 uses eight warps on the heavier groups and a register-only
    // warp on eligible groups of one to four. Both read the same
    // source-span tags and preserve the top-ten destination addresses.
    if constexpr (W1) {
        span_kernel<true,4><<<bound*tiles,128,0,stream>>>(table,a.groups,rows,tags,x,
                                         a.hidden,a.sh,a.projected,0,false);
    } else {
        span_kernel<false,8><<<bound*tiles,256,0,stream>>>(table,a.groups,rows,tags,x,
                                         a.hidden,a.sh,a.projected,0,true);
        if (const auto err=cudaGetLastError();err!=cudaSuccess) return err;
        sectors<<<bound*tiles/2,64,0,stream>>>(table,a.groups,rows,tags,x,a.projected);
    }
    return cudaGetLastError();
}
cudaError_t execute(const Hbm5Expert* table,const Layout& a,int rows,collective::Plan spans,cudaStream_t s) {
    // Latent BF16 capture is disabled for packed execution. For each
    // source request its allocation holds tags, counters and tile ids.
    auto* scratch=reinterpret_cast<int*>(a.latent);
    together::classify<<<spans.count,experts,0,s>>>(a.ids,a.groups,rows,spans,scratch);
    if (const auto err=cudaGetLastError();err!=cudaSuccess) return err;
    schedule<<<1,experts,0,s>>>(a.groups,reinterpret_cast<unsigned*>(scratch),spans.count);
    if (const auto err=cudaGetLastError();err!=cudaSuccess) return err;
    if (const auto err=run<true>(table,a,rows,s);err!=cudaSuccess) return err;
    return run<false>(table,a,rows,s);
}
} // namespace short_span
