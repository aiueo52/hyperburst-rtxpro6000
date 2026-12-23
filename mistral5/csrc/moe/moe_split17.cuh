#pragma once
// Singleton speculative verification. The graph forks after the shortcut is
// visible. Only the shared expert waits for mixer output. The streams_out
// writer joins both branches before any next layer can reuse this scratch.
namespace hbm5 {
namespace {
namespace branch17 {

// One warp handles a gate and its two down rows. Adjacent scalar lanes
// reproduce the half-warp pair reduction by folding XOR-16 through XOR-1.
// The second K32 fragment is already resident while the first is consumed.
struct Pole {
    float gate,lo,hi;
};
__device__ __forceinline__ Pole read_pole(const float* gate,const bf* down,
                                         int slab,int row,int col) {
    const float g=gate[(slab*16+row)*width+col];
    if(slab>=latent_dim/32)return {g,0.f,0.f};
    const auto* x=down+(slab*32+row)*width+col;
    return {g,f32(x[0]),f32(x[16*width])};
}
__device__ __forceinline__ float stripe_sum(float v) {
    #pragma unroll
    for(int d=16;d;d>>=1)v=__fadd_rn(v,__shfl_xor_sync(full,v,d));
    return v;
}
template<int Rows,int Panel>
__global__ void __launch_bounds__(512,1) pole_input(const bf* shortcut,const float* gate,
            const bf* down,float* logits,uint8_t* q,uint8_t* sq) {
    static_assert(Rows%Panel==0 && (Panel==1||Panel==2||Panel==4||Panel==8));
    const int lane=threadIdx.x&31,row=threadIdx.x/32,slab=blockIdx.x/(Rows/Panel);
    const int base=blockIdx.x%(Rows/Panel)*Panel;
    const bool project=slab<latent_dim/32;
    float scores[Panel]={},lo[Panel]={},hi[Panel]={};
    #pragma unroll 2
    for(int k=lane;k<width;k+=64) {
        const auto a=read_pole(gate,down,slab,row,k);
        const auto b=read_pole(gate,down,slab,row,k+32);
        #pragma unroll
        for(int j=0;j<Panel;++j) {
            auto* x=shortcut+(base+j)*width+k;
            const auto u=f32(x[0]),v=f32(x[32]);
            scores[j]=fmaf(v,b.gate,fmaf(u,a.gate,scores[j]));
            if(project) {
                lo[j]=fmaf(v,b.lo,fmaf(u,a.lo,lo[j]));
                hi[j]=fmaf(v,b.hi,fmaf(u,a.hi,hi[j]));
            }
        }
    }
    __shared__ float2 sums[Panel][16];
    #pragma unroll
    for(int j=0;j<Panel;++j) {
        float score=stripe_sum(scores[j]);
        if(!lane)logits[(base+j)*experts+slab*16+row]=score;
        if(project) {
            const float2 y={stripe_sum(lo[j]),stripe_sum(hi[j])};
            if(!lane)sums[j][row]=y;
        }
    }
    if(!project)return;
    __syncthreads();
    if(!row) {
        const int g=lane/4,p=lane&3;
        #pragma unroll
        for(int j=0;j<Panel;j+=4) {
            const int r=j+(p%Panel);
            const auto v=sums[r][g],u=sums[r][g+8];
            store_latent(v.x,u.x,v.y,u.y,p<Panel?base+r:Rows,Rows,slab*32,nullptr,q,sq);
        }
    }
}

// Eight tokens share every weight load. 32 router tiles, 48 latent tiles,
// two disjoint K halves per tile. W1 scratch is dead until grouping.
__global__ void pole_tensor(const bf* x,const bf* gate,Hbm5Fp8W down,float4* part) {
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int tile=blockIdx.x/2,first=(blockIdx.x&1)*48+threadIdx.x/32;
    float4 acc[1]={};
    if(tile<32) {
        #pragma unroll
        for(int k=first;k<first+48;k+=8) {
            const int col=k*32+2*p;
            const auto* v=x+g*width+col;
            #pragma unroll
            for(int h=0;h<2;++h) {
                const int index=(tile*192+col/16+h)*32+lane;
                auto u=reinterpret_cast<const uint4*>(gate)[index];
                auto& f=acc[0];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(f.x),"+f"(f.y),"+f"(f.z),"+f"(f.w)
                    : "r"(u.x),"r"(u.y),"r"(u.z),"r"(u.w),
                      "r"(bf_pair(v+16*h)),"r"(bf_pair(v+16*h+8)));
            }
        }
    } else {
        #pragma unroll
        for(int k=first;k<first+48;k+=8) {
            const auto* v=reinterpret_cast<const RmsVec4*>(x+g*width+k*32+p*4);
            float peak=fmaxf(peak4_fp8(v[0]),peak4_fp8(v[4]));
            peak=fmaxf(peak,__shfl_xor_sync(full,peak,1,4));
            peak=fmaxf(peak,__shfl_xor_sync(full,peak,2,4));
            const unsigned e=ue8m0(peak);
            float inv=inv_ue8m0(e);
            int i=(tile-32)*96+k;
            auto a=reinterpret_cast<const uint4*>(down.data)[32*i+lane];
            unsigned s=__float_as_uint(__half2float(__ushort_as_half(down.scale[i*16+2*g+(p&1)])))>>23;
            mx_mma<false>(acc[0],{a.x,a.y,a.z,a.w,s},{split4_fp8(v[0],inv).x,split4_fp8(v[4],inv).x,e});
        }
    }
    if(finish_k<8>(acc))part[blockIdx.x*32+lane]=acc[0];
}
__global__ void pole_merge(const float4* part,float* logits,uint8_t* q,uint8_t* sq) {
    const int lane=threadIdx.x,g=lane/4,r=2*(lane&3),i=blockIdx.x;
    auto sum=[&](int tile) {
        auto a=part[64*tile+lane],b=part[64*tile+32+lane];
        return make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    };
    if(i<32) {
        auto a=sum(i);
        auto* o=logits+r*experts+i*16+g;
        o[0]=a.x;o[8]=a.z;o[experts]=a.y;o[experts+8]=a.w;
    } else {
        int j=i-32;
        auto a=sum(32+2*j),b=sum(33+2*j);
        store_latent(a.x,a.z,b.x,b.z,r,8,32*j,nullptr,q,sq);
        store_latent(a.y,a.w,b.y,b.w,r+1,8,32*j,nullptr,q,sq);
    }
}

// One compact, global owner list per request, even with sixteen rows.
// All routes for the same expert share a W1 and W2 operand stream.
__device__ __forceinline__ unsigned cold_scale(const uint16_t* p) {
    unsigned value;
    asm volatile("{ .reg .b64 pol;\n"
        " createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
        " ld.global.nc.L1::evict_first.L2::cache_hint.u16 %0, [%1], pol; }"
        : "=r"(value) : "l"(p));
    return value;
}
__device__ __forceinline__ W4Stage<2> read_w1(Hbm5Expert e,int slab,int j) {
    W4Stage<2> w;
    const int lane=threadIdx.x&31;
    #pragma unroll
    for(int f=0;f<2;++f) {
        int tile=(2*slab+f)*(latent_dim/64)+j;
        w.a[f].value=stream_w4(e.w1+tile*512+lane*16);
        w.a[f].scales=cold_scale(reinterpret_cast<const uint16_t*>(e.s1)+tile*16+2*(lane/4)+(lane&1));
    }
    return w;
}
template<int Rows>
__global__ void routed_w1(const Hbm5Expert* table,Groups groups,Hbm5Mx8 x,
                          uint8_t* hidden,uint8_t* scales,uint8_t* presence) {
    constexpr int S=hidden_dim/32;
    const int task=(blockIdx.x*blockDim.x+threadIdx.x)/32,slab=task%S,rank=task/S;
    if(rank>=groups.counts[experts])return;
    const int id=groups.tiles[rank].x,n=groups.counts[id];
    const auto* list=groups.slots+id*Rows;
    const auto e=table[id];
    if constexpr(Rows==16) {
        if(n>8) {
            // A single warp makes the union mask over both m16n8 panels.
            gather_tile<4,true>(e,list,n,slab,x,hidden,scales,presence+rank*S);
            return;
        }
    }
    const auto slot=resolve_slot(list,n);
    float4 sum[2]={};
    auto cur=read_w1(e,slab,0);
    #pragma unroll 2
    for(int j=1;j<latent_dim/64;++j) {
        const auto next=read_w1(e,slab,j);
        consume_stage<latent_dim,2,false,true>(sum,cur,x,slot.in/top,-1,j-1);
        cur=next;
    }
    consume_stage<latent_dim,2,false,true>(sum,cur,x,slot.in/top,-1,latent_dim/64-1);
    save_extent(sum,slot,slab*32,hidden,scales,presence+rank*S);
}

// Split the slab readers. A one- or two-token expert needs no shared
// storage. Reserving a complete 38 KiB slab for those CTAs costs residency.
template<int Rows>
__global__ void __launch_bounds__(128,4) routed_small(const Hbm5Expert* table,Groups groups,
                        Hbm5Mx8 x,bf* out,const uint8_t* presence) {
    constexpr int S=latent_dim/16;
    const int tile=blockIdx.x*4+threadIdx.x/32;
    const int owner=groups.counts[experts+1]+tile/S,slab=tile%S;
    if(owner>=groups.counts[experts])return;
    const int id=groups.tiles[owner].x,n=groups.counts[id];
    const auto e=table[id];
    const auto* slots=groups.slots+id*Rows;
    const auto* bits=presence+owner*(hidden_dim/32);
    if(n==2) {
        int u[2]={slots[0],slots[1]};
        stream_group<2>(e,x,u,slab*16,out,bits);
    } else {
        int u[1]={slots[0]};
        stream_group<1>(e,x,u,slab*16,out,bits);
    }
}

template<int Rows>
__global__ void __launch_bounds__(128,2) routed_many(const Hbm5Expert* table,Groups groups,
                        Hbm5Mx8 x,bf* out,const uint8_t* presence) {
    constexpr int S=latent_dim/16;
    const int owner=blockIdx.x/S,slab=blockIdx.x%S;
    if(owner>=groups.counts[experts+1])return;
    const int id=groups.tiles[owner].x,n=groups.counts[id];
    const auto e=table[id];
    const auto* slots=groups.slots+id*Rows;
    const auto* bits=presence+owner*(hidden_dim/32);
    __shared__ c1guard::Scratch store;
    c1guard::centered(e,x,min(8,n),slab,slots,out,bits,store,nullptr);
    if constexpr(Rows==16) {
        if(n<=8)return;
        __syncthreads();
        slots+=8;
        const int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane/4;
        auto acc=high17::project_center<4,4>(x,slots[g<n-8?g:0],store.data,store.scale,warp);
        if(warp)store.vote[warp-1][lane]=acc;
        __syncthreads();
        if(!warp) {
            #pragma unroll
            for(int t=0;t<3;++t) {
                const auto v=store.vote[t][lane];
                mx_append(acc.center,v.center);mx_append(acc.energy,v.energy);
            }
            constexpr float r=128.f*0x1p-24f;
            unsigned q=high17::write_center(acc,n-8,slots,slab*16,out,r*r,nullptr);
            if(!lane)store.required=q;
        }
        __syncthreads();
        const unsigned flags=store.required;
        for(int i=warp;i<__popc(flags);i+=4) {
            const int bit=__fns(flags,0,i+1);
            const int slot[1]={slots[(bit&3)*2+(bit>>2)]};
            lane_dot<4,1,true,false,true>(e,x,slot,slab*16,out,store.data,store.scale);
        }
    }
}

template<int Rows>
__global__ void shared_input_only(mxwide::Call a) {
    constexpr int P=Rows==4?4:8;
    const int tile=blockIdx.x%(hidden_dim/32),first=blockIdx.x/(hidden_dim/32)*P;
    a.x.data+=first*width; a.x.scale+=first*(width/32);
    a.y=static_cast<uint8_t*>(a.y)+first*hidden_dim;
    a.sy+=first*(hidden_dim/32);
    a.rows=P;
    if constexpr(Rows==8)if(a.w.scale==a.w.data+4096*3072/2) {
        compact4::project<3072,true>(a.x,a.w,a.y,a.sy,8,hidden_dim,tile,0);
        return;
    }
    centeroct::panel<width,true,16>(a,tile);
    __syncthreads();
    const int t=threadIdx.x/32;
    if(t<P)mxwide::mx_selected<width,true,16>(a,tile*P+t);
}
template<int Rows>
__global__ void shared_output_only(mxwide::Call a) {
    constexpr int P=Rows==4?4:8;
    const int tile=blockIdx.x%(width/16),first=blockIdx.x/(width/16)*P;
    a.x.data+=first*hidden_dim; a.x.scale+=first*(hidden_dim/32);
    a.y=static_cast<bf*>(a.y)+first*width;
    a.rows=P;
    short_shared::complete<8,8>(a,tile);
}

// Fuse the selection and the compact dispatch table in the original
// single router node. Both W1 and W2 consume only these live owners.
template<int Rows>
__global__ void tree_group(const float* logits,const float* bias,int* ids,float* weights,
                           Groups g,Hbm5RoutePlan plan) {
    __shared__ int chosen[Rows*top],counts[experts],active,longs,shorts;
    const int tid=threadIdx.x;
    if(tid<experts)counts[tid]=0;
    if(!tid)active=longs=shorts=0;
    route_parallel<(Rows<4?8:32/Rows),Rows,true>(logits,bias,chosen,weights,0,Rows,plan);
    __syncthreads();
    if(tid<Rows*top) {
        const int id=chosen[tid];
        ids[tid]=id;
        if(id>=0) {
            const int pos=atomicAdd(&counts[id],1);
            g.slots[id*Rows+pos]=tid;
            if(!pos)atomicAdd(&active,1);
        }
    }
    __syncthreads();
    if(tid<experts) {
        const int n=counts[tid];
        g.counts[tid]=n;
        if(n) {
            const int rank=n>2 ? atomicAdd(&longs,1) : active-1-atomicAdd(&shorts,1);
            g.tiles[rank]=make_int2(tid,0);
        }
    }
    __syncthreads();
    if(!tid) {
        g.counts[experts]=active;
        g.counts[experts+1]=longs;
    }
}

template<int Rows,bool First>
__global__ void draft_shared(Hbm5Mx8 x,Hbm5Mx8 w,void* out,uint8_t* scale) {
    compact4::project<First?3072:4096,First>(x,w,out,scale,Rows,First?4096:3072,blockIdx.x,0);
}
template<int Rows>
cudaError_t draft(const bf* shortcut,Hbm5Mx8 input,Hbm5MoeWeights w,bf* routed,bf* shared,
                  void* workspace,cudaStream_t s,unsigned align) {
    // A single token still needs the grouped expert table.
    const Layout a(workspace,Rows==1?2:Rows,{});
    auto* mask=reinterpret_cast<uint8_t*>(a.normalized);
    constexpr int bound=Rows*top;
    pole_input<Rows,Rows><<<32,512,0,s>>>(shortcut,w.gate,static_cast<const bf*>(w.down),a.logits,a.x,a.sx);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    Hbm5RoutePlan plan{};
    plan.tree_width=0;plan.k_root=top;
    tree_group<Rows><<<1,1024,0,s>>>(a.logits,w.router_bias,a.ids,a.weights,a.groups,plan);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    routed_w1<Rows><<<bound*16,256,0,s>>>(w.experts,a.groups,{a.x,a.sx},a.hidden,a.sh,mask);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    c1guard::paired_slab<<<(bound+bound/3)*12,128,0,s>>>(w.experts,a.groups,Rows,{a.hidden,a.sh},a.projected,{},mask,nullptr);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    norm17::sum_vec<192><<<Rows,192,0,s>>>(a.projected,a.weights,static_cast<const bf*>(w.latent_norm),a.normalized,nullptr);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    draft_shared<Rows,true><<<128,256,0,s>>>(input,w.shared.w1,a.shared_hidden,a.shared_scales);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    draft_shared<Rows,false><<<192,256,0,s>>>({a.shared_hidden,a.shared_scales},w.shared.w2,a.shared_early,nullptr);
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    return finish_early<false>(w,{},a,a.shared_early,routed,shared,{},Rows,align,s);
}
template<int Rows>
cudaError_t run(const bf* shortcut,Hbm5Mx8 input,const Hbm5MoeWeights& w,
                Hbm5WideWrite write,void* workspace,cudaStream_t s,unsigned align,bool small_up=false,bool up4=false,bool tensor=false) {
    static_assert(Rows==4||Rows==8||Rows==16);
    static_assert(top*(hidden_dim/32)<=latent_dim*sizeof(bf));
    constexpr int P=Rows==4?4:8,panels=Rows/P,K=Rows==8?2:P;
    const Layout a(workspace,Rows,{});
    auto* mask=reinterpret_cast<uint8_t*>(a.normalized);
    auto groups=a.groups;
    if(tensor) {
        static_assert(160*32*sizeof(float4)<=8*top*hidden_dim);
        auto* data=w.shared.w2.scale+4096*3072/32+width*latent_dim/32*34;
        auto* d=data+2*experts*width;
        auto* part=reinterpret_cast<float4*>(a.hidden);
        pole_tensor<<<160,256,0,s>>>(shortcut,reinterpret_cast<const bf*>(data),
            {d,reinterpret_cast<const uint16_t*>(d+width*latent_dim)},part);
        if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
        pole_merge<<<56,32,0,s>>>(part,a.logits,a.x,a.sx);
    } else pole_input<Rows,K><<<Rows/K*(experts/16),512,0,s>>>(
        shortcut,w.gate,static_cast<const bf*>(w.down),a.logits,a.x,a.sx);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    if(tree_routes::active(hbm5_route_plan)) {
        tree_group<Rows><<<1,1024,0,s>>>(a.logits,w.router_bias,a.ids,a.weights,groups,hbm5_route_plan);
    } else if constexpr(Rows==16) {
        group_kernel<true,false,2,false,true><<<1,1024,0,s>>>(
            a.logits,w.router_bias,a.ids,a.weights,groups,Rows);
    } else {
        short_routing::short_route<P><<<1,1024,0,s>>>(
            a.logits,w.router_bias,a.ids,a.weights,groups);
    }
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    // Each owner has at least one retained slot. Heavy W2 owners
    // have at least three. Use host constants during graph capture.
    const auto& plan=hbm5_route_plan;
    auto max_routes=[&]() {
        if(!plan.k_root) return Rows*top;
        if(plan.tree_width<0) {
            const int live=std::min(Rows,-plan.tree_width);
            return std::min(Rows*top,live>0 ? plan.k_root+(live-1)*plan.k_spec : 0);
        }
        if(plan.tree_width==0 && plan.k_root==6) return Rows*6;
        if(plan.reuse>=2) return Rows*top;
        const int spec=std::max(3,plan.k_spec);
        const int leaf=std::max(3,plan.leaf_cap ? plan.leaf_cap : plan.k_spec);
        int sum=0;
        for(int w=0;w<Rows;++w) {
            const int r=plan.tree_width>1 ? (w%plan.tree_width) : w;
            sum+=(r==0) ? plan.k_root : (r>=3 ? leaf : spec);
        }
        return std::min(Rows*top,sum);
    };
    const int bound=std::min(max_routes(),experts);
    if constexpr(Rows==4)
        marked_input<<<bound*(hidden_dim/128),128,0,s>>>(w.experts,groups,{a.x,a.sx},a.hidden,a.sh,mask);
    else if constexpr(Rows==8) {
        if (hbm5_route_plan.reuse)
            eight_bitmap<true><<<bound*(hidden_dim/256),256,0,s>>>(w.experts,groups,{a.x,a.sx},a.hidden,a.sh,{},mask);
        else
            eight_bitmap<false><<<bound*(hidden_dim/256),256,0,s>>>(w.experts,groups,{a.x,a.sx},a.hidden,a.sh,{},mask);
    } else
        routed_w1<Rows><<<bound*(hidden_dim/32)/8,256,0,s>>>(w.experts,groups,{a.x,a.sx},a.hidden,a.sh,mask);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    if constexpr(Rows<=8) {
        // One grid for both owner classes limits the number of idle CTAs.
        c1guard::paired_slab<<<(bound+bound/3)*(latent_dim/64),128,0,s>>>(
                w.experts,groups,Rows,{a.hidden,a.sh},a.projected,{},mask,nullptr);
        if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    } else {
        routed_many<Rows><<<bound/3*(latent_dim/16),128,0,s>>>(w.experts,groups,{a.hidden,a.sh},a.projected,mask);
        if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
        routed_small<Rows><<<bound*(latent_dim/64),128,0,s>>>(w.experts,groups,{a.hidden,a.sh},a.projected,mask);
        if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    }
    norm17::sum_vec<192><<<Rows,192,0,s>>>(a.projected,a.weights,
        static_cast<const bf*>(w.latent_norm),a.normalized,nullptr);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    shared_input_only<Rows><<<panels*hidden_dim/32,256,0,s>>>(
        {input,w.shared.w1,a.shared_hidden,a.shared_scales,Rows,hidden_dim,24.f*0x1p-24f});
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    if constexpr(Rows==8) {
        const EarlyProjection op{{a.shared_hidden,a.shared_scales},w.shared.w2,a.shared_early,8,true};
        eight_panel<8><<<width/16,256,0,s>>>(nullptr,{},{},nullptr,nullptr,op,nullptr);
    } else {
        shared_output_only<Rows><<<panels*width/16,256,0,s>>>(
            {{a.shared_hidden,a.shared_scales},w.shared.w2,a.shared_early,nullptr,Rows,width,24.f*0x1p-24f});
    }
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    if constexpr(Rows==8)if(w.shared.w2.scale==w.shared.w2.data+4096*3072/2 && small_up) {
        auto* data=w.shared.w2.scale+4096*3072/32;
        Hbm5Fp8W up{data,reinterpret_cast<const uint16_t*>(data+width*latent_dim/(up4?2:1))};
        completed_output<true><<<192,256,0,s>>>(a.normalized,nullptr,up,a.shared_early,nullptr,nullptr,write,plan.tree_width<0?-plan.tree_width:Rows,align);
        return cudaGetLastError();
    }
    return finish_early<false>(w,{},a,a.shared_early,nullptr,nullptr,write,Rows,align,s);
}
}
}
}
extern "C" cudaError_t hbm5_moe_fused_split17(const void* shortcut,const Hbm5Mx8* input,
          const Hbm5MoeWeights* w,const void* prepared,const Hbm5WideWrite* wr,
          int rows,void* workspace,size_t bytes,cudaStream_t s,unsigned align) {
    using namespace hbm5;
    if (!HBM5_MOE_C1_GUARD || (rows!=4 && rows!=8 && rows!=16) || !prepared || !shortcut || !input ||
        !valid(*input) || !w || !w->gate || !w->router_bias || !w->down || !w->up ||
        !w->latent_norm || !w->experts || !valid(w->shared.w1) || !valid(w->shared.w2) ||
        !wr || !wr->streams_out || !wr->write_logit || !wr->retention_logit ||
        ((uintptr_t(shortcut)|uintptr_t(w->down))&3) ||
        ((uintptr_t(w->gate)|uintptr_t(w->latent_norm))&7) ||
        ((uintptr_t(w->up)|uintptr_t(w->router_bias)|uintptr_t(prepared))&15) ||
        !(align==2 || align==4 || align==8 || align==16) ||
        !valid_workspace(workspace,bytes,hbm5_moe_workspace_bytes(rows)))
        return cudaErrorInvalidValue;
    const auto* x=static_cast<const bf*>(shortcut);
    if(rows==4)return branch17::run<4>(x,*input,*w,*wr,workspace,s,align);
    if(rows==8)return branch17::run<8>(x,*input,*w,*wr,workspace,s,align);
    return branch17::run<16>(x,*input,*w,*wr,workspace,s,align);
}

cudaError_t p9_moe(const void* x,Hbm5Mx8 input,Hbm5MoeWeights w,Hbm5WideWrite wr,
                   void* routed,void* shared,int rows,void* space,cudaStream_t s,unsigned align,bool up4,bool tensor) {
    using namespace hbm5;
    if(wr.streams_out && rows==8)
        return branch17::run<8>(static_cast<const bf*>(x),input,w,wr,space,s,align,true,up4,tensor);
    if(!wr.streams_out && routed && shared) {
        #define DRAFT(N) if(rows==N)return branch17::draft<N>(static_cast<const bf*>(x),input,w,static_cast<bf*>(routed),static_cast<bf*>(shared),space,s,align)
        DRAFT(1);DRAFT(2);DRAFT(4);DRAFT(8);
        #undef DRAFT
    }
    return cudaErrorInvalidValue;
}
