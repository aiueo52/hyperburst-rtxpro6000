#pragma once
// Only the approved fixed-width packed decode path can enter these operators.
// The high W2 guard shares the current K4 matrix format and stages each slab once.
// An empirical energy interval selects the original 16-stripe calculation.
// Each row outside that interval is rounded directly from the native projection.
#ifndef HBM5_MOE_WIDE_FAMILY
#define HBM5_MOE_WIDE_FAMILY 1
#endif
// The T128 kernel also handles the other qualified Pack2 decode groups.
// Its definition follows the shared projection primitives in sm120_half.cuh.
namespace half17 {
template<int Pack,int Parts>
__global__ void __launch_bounds__(256,2) guard_half(const Hbm5Expert*,Groups,int,
                                                   Hbm5Mx8,bf*,float,uint4*);
}
namespace high17 {
inline bool expanded(int rows) {
    return HBM5_MOE_WIDE_FAMILY && rows>=32 && rows<=256 &&
           (rows%4==0 || (rows<=128 && rows%2==0));
}
// One W2 slab of one active expert per CTA. Every K64 fragment is
// read exactly once from that expert's packed matrix. For n>4, a dense
// native K32 center supplies 8x16 estimates and their squared energies.
// Only row slabs near a BF16 midpoint use the production native stripe
// projection. No representative value is committed for selected slabs.
struct PartialCenter { float4 center,energy; };
__device__ __forceinline__ BFrag retile(unsigned a,unsigned b,unsigned scale) {
    // Lane p holds columns p and p+4, each with bytes separated by 8.
    // A butterfly on two low lane bits recovers p*4 and p*4+16 in order.
    const unsigned p=threadIdx.x&3;
    const unsigned mine=(p&1) ? b:a;
    const unsigned sibling=__shfl_xor_sync(full,(p&1)?a:b,1,4);
    const unsigned even=__byte_perm(mine,sibling,(p&1)?0x2604:0x6240);
    const unsigned odd=__byte_perm(mine,sibling,(p&1)?0x3715:0x7351);
    const unsigned pair=p&2 ? odd:even;
    const unsigned other=__shfl_xor_sync(full,p&2 ? even:odd,2,4);
    return {__byte_perm(pair,other,(p&2)?0x1054:0x5410),
            __byte_perm(pair,other,(p&2)?0x3276:0x7632),scale};
}
template<int Pack,int Parts>
__device__ __forceinline__ PartialCenter project_center(Hbm5Mx8 x,int route,
                                      const uint4* weights,const uint4* scales,int part) {
    constexpr int k=hidden_dim,steps=(k/64)/Parts;
    const int p=threadIdx.x&3;
    const int base=part*steps;
    PartialCenter acc{};
    #pragma unroll 2
    for(int i=0;i<steps;++i) {
        const int j=i+base,word=route*(k/64)+j;
        const int offset=Pack==4 ? ((word>>1)*8+p)*2+(word&1) : word*8+p;
        const auto a=reinterpret_cast<const uint2*>(x.data)[offset];
        const auto b=reinterpret_cast<const uint2*>(x.data)[offset+2*Pack];
        const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[word];
        const auto v=slab_word<k,false>(weights,scales,0,j);
        #pragma unroll
        for(int h=0;h<2;++h) {
            const auto w=h ? unpack_w4<1,k>(v):unpack_w4<0,k>(v);
            const auto y=h ? retile(a.y,b.y,sx>>8):retile(a.x,b.x,sx);
            float4 q{};
            mx_mma<true>(q,w,y);
            mx_append(acc.center,q);
            acc.energy.x=fmaf(q.x,q.x,acc.energy.x);
            acc.energy.y=fmaf(q.y,q.y,acc.energy.y);
            acc.energy.z=fmaf(q.z,q.z,acc.energy.z);
            acc.energy.w=fmaf(q.w,q.w,acc.energy.w);
        }
    }
    return acc;
}
__device__ __forceinline__ bool uncertain(float center,float energy,float coeff) {
    if(coeff<0 || !isfinite(center) || !isfinite(energy))return true;
    const float y=fabsf(center);
    const unsigned base=__float_as_uint(y)&0x7fff0000u;
    const float h=__uint_as_float(base+32768u);
    const float lo=base ? __uint_as_float(base-32768u):0.0f;
    const float gap=fminf(fabsf(y-h),fabsf(y-lo));
    return gap*gap<=energy*coeff;
}
__device__ __forceinline__ unsigned collapse(unsigned v) {
    v|=v>>16;v|=v>>8;v|=v>>4;
    return v&15;
}
__device__ __forceinline__ unsigned write_center(PartialCenter q,int n,const int* slots,
                                     int col,bf* out,float coeff,uint4* counters) {
    const int g=(threadIdx.x&31)/4,p=threadIdx.x&3;
    auto w=q.center,r=q.energy;
    const bool lo=p*2<n,hi=p*2+1<n;
    const bool a=lo&&uncertain(w.x,r.x,coeff),b=hi&&uncertain(w.y,r.y,coeff);
    const bool c=lo&&uncertain(w.z,r.z,coeff),d=hi&&uncertain(w.w,r.w,coeff);
    const unsigned even=collapse(__ballot_sync(full,a||c));
    const unsigned odd=collapse(__ballot_sync(full,b||d));
    if(lo && !(even&(1u<<p))) {
        auto* dest=out+slots[p*2]*latent_dim+col+g;
        dest[0]=bf16(w.x);dest[8]=bf16(w.z);
    }
    if(hi && !(odd&(1u<<p))) {
        auto* dest=out+slots[p*2+1]*latent_dim+col+g;
        dest[0]=bf16(w.y);dest[8]=bf16(w.w);
    }
    const unsigned flags=even|(odd<<4);
    if(counters) {
        const unsigned uncertain_count=__reduce_add_sync(full,unsigned(a)+unsigned(b)+unsigned(c)+unsigned(d));
        if(!(threadIdx.x&31)) {
            atomicAdd(&counters->x,unsigned(n));
            atomicAdd(&counters->y,unsigned(__popc(flags)));
            atomicAdd(&counters->z,uncertain_count);
            atomicAdd(&counters->w,1u);
        }
    }
    return flags;
}
template<int Byte>
__device__ __forceinline__ void append_pair(StripedW2& sum,unsigned x,unsigned y,unsigned sx,
                                            PackedA v,unsigned lo,unsigned hi) {
    const auto w=unpack_w4<Byte,hidden_dim>(v);
    partial_stripe<Byte>(sum.tile[0],w,x&lo,y&lo,v.scales,sx);
    partial_stripe<Byte>(sum.tile[1],w,x&hi,y&hi,v.scales,sx);
}
template<int N,bool Shared>
__device__ __forceinline__ void slot_slabs(Hbm5Expert e,Hbm5Mx8 x,const int (&slot)[N],
                   int col,bf* out,const uint4* data,const uint4* sf,const uint8_t* mask=nullptr) {
    constexpr int k=hidden_dim,depth=N>1?1:2;
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    const unsigned m=255u<<(8*(g&3));
    const unsigned lo=p==g/4 ? m:0,hi=p==2+g/4 ? m:0;
    const unsigned bits=Shared?0u:reinterpret_cast<const unsigned*>(mask)[lane];
    StripedW2 sum[N]={};
    #pragma unroll depth
    for(int j=0;j<k/64;++j) {
        const auto a=lane_word<Shared,true>(e,col,j,bits,data,sf);
        #pragma unroll
        for(int i=0;i<N;++i) {
            const int row=slot[i]*(k/64)+j;
            const auto v=reinterpret_cast<const uint4*>(x.data)[row*4+p];
            const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[row];
            append_pair<0>(sum[i],v.x,v.y,sx,a,lo,hi);
            append_pair<1>(sum[i],v.z,v.w,sx,a,lo,hi);
        }
    }
    #pragma unroll
    for(int i=0;i<N;++i) {
        float2 v[1]={sum[i].finish(true)};
        ordered_output<false>(v,p ? -1:slot[i],col,nullptr,nullptr,out);
    }
}
template<int Depth>
__device__ __forceinline__ PartialCenter project_b64(Hbm5Mx8 x,int route,
                                     const uint4* weights,const uint4* scales,int part) {
    constexpr int k=hidden_dim,steps=(k/64)/4;
    const int p=threadIdx.x&3;
    const int base=part*steps;
    PartialCenter acc{};
    #pragma unroll Depth
    for(int i=0;i<steps;++i) {
        const int j=i+base,word=route*(k/64)+j;
        const auto wdata=slab_word<k,false>(weights,scales,0,j);
        const auto val=reinterpret_cast<const uint4*>(x.data)[word*4+p];
        const unsigned sx=reinterpret_cast<const uint16_t*>(x.scale)[word];
        #pragma unroll
        for(int h=0;h<2;++h) {
            const auto w=h ? unpack_w4<1,k>(wdata):unpack_w4<0,k>(wdata);
            const auto y=h ? BFrag{val.z,val.w,sx>>8}:BFrag{val.x,val.y,sx};
            float4 q{};
            mx_mma<true>(q,w,y);
            mx_append(acc.center,q);
            acc.energy.x=fmaf(q.x,q.x,acc.energy.x);
            acc.energy.y=fmaf(q.y,q.y,acc.energy.y);
            acc.energy.z=fmaf(q.z,q.z,acc.energy.z);
            acc.energy.w=fmaf(q.w,q.w,acc.energy.w);
        }
    }
    return acc;
}

template<int Pack,int Parts>
__global__ void __launch_bounds__(256,2) guard_slabs(const Hbm5Expert* table,Groups groups,int rows,
                                Hbm5Mx8 x,bf* out,float coeff,uint4* counts) {
    constexpr int warps=8,columns=warps/Parts,slabs=latent_dim/16;
    static_assert(Parts==2||Parts==4);
    const int group=blockIdx.x/slabs,slab=blockIdx.x%slabs;
    if(group>=groups.counts[experts+2])return;
    const int id=groups.tiles[group].x,n=groups.counts[id];
    if(n<=4)return;
    const auto e=table[id];const auto* slots=groups.slots+size_t(id)*rows;
    __shared__ uint4 data[hidden_dim/2],scales[hidden_dim/32];
    __shared__ PartialCenter scratch[warps-columns][32];
    __shared__ unsigned picks[columns];
    stage_columns(e,slab,data);
    if(threadIdx.x<hidden_dim/32)
        scales[threadIdx.x]=stream_w4(e.s2+(slab*(hidden_dim/32)+threadIdx.x)*16);
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int part=warp/columns,tile=warp%columns;
    for(int base=0;base<n;base+=8*columns) {
        const int at=base+tile*8;
        const int row=at+lane/4;
        PartialCenter q{};

        if(at<n) {
            const int route=slots[row<n ? row:at];
            if constexpr(Pack==8) q=project_b64<2>(x,route,data,scales,part);
            else q=project_center<Pack,Parts>(x,route,data,scales,part);
        }
        if(part)scratch[warp-columns][lane]=q;
        __syncthreads();
        if(!part) {
            unsigned flag=0;
            if(at<n) {
                #pragma unroll
                for(int j=0;j<Parts-1;++j) {
                    const auto z=scratch[j*columns+tile][lane];
                    mx_append(q.center,z.center);
                    mx_append(q.energy,z.energy);
                }
                flag=write_center(q,min(n-at,8),slots+at,slab*16,out,coeff,counts ? counts+n-1:nullptr);
            }
            if(!lane)picks[tile]=flag;
        }
        __syncthreads();
        unsigned all=0;
        #pragma unroll
        for(int j=0;j<columns;++j)all|=picks[j]<<(8*j);
        for(int offset=warp;offset<__popc(all);offset+=warps) {
            const int b=__fns(all,0,offset+1);
            const int r=base+(b&~7)+(b&3)*2+((b>>2)&1);
            int z[1]={slots[r]};
            if constexpr(Pack==8)slot_slabs<1,true>(e,x,z,slab*16,out,data,scales);
            else lane_dot<Pack,1,true,false,true>(e,x,z,slab*16,out,data,scales);
        }
        // Reusing scratch is safe after the prior barrier. Next picks
        // cannot be published before all warps reach the next barrier.
    }
}
// Every W1 matrix read uses the current production layout. For n<=4
// preserve K4 sector unions. For n>=5 write each activation in the
// consumer's K64 lane order, retaining scales and byte count exactly.
// No ballots for inactive K4 masks on these high-fanout groups.
template<int Pack,bool Single=false>
__global__ void merged_high(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,
                         uint8_t* hidden,uint8_t* scale,EarlyProjection op,uint8_t* mask) {
    constexpr int slabs=hidden_dim/32;
    const int wide=groups.counts[experts+1],active=groups.counts[experts];
    const int edge=wide*slabs,work=edge+(active-wide)*(slabs/4);
    const int span=shared_cells<16>(rows)/4;
    for(int pos=blockIdx.x;pos<work+span;pos+=gridDim.x) {
        if(pos<span) {
            shared_output::center<Single>(op,4*pos+threadIdx.x/32);
            continue;
        }
        const int job=pos-span;
        const bool large=job<edge;
        const int linear=large ? job:edge+4*(job-edge)+threadIdx.x/32;
        const int rank=linear/slabs,slab=linear%slabs;
        const int id=groups.tiles[rank].x,n=groups.counts[id];
        const int* list=groups.slots+size_t(id)*rows;
        if(large) {
            merged_w1_tile<true,8>(table[id],list,n,slab,x,hidden,scale);
            __syncthreads();
        } else if(n>4) {
            merged_w1_tile<false,8>(table[id],list,n,slab,x,hidden,scale);
        } else {
            gather_tile<Pack,false>(table[id],list,n,slab,x,hidden,scale,mask+rank*slabs);
        }
    }
}

template<int Pack,int Hidden>
cudaError_t second(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    static_assert(Pack==2 || Pack==4);
    static_assert(Hidden==Pack || Hidden==8);
    constexpr int slabs=latent_dim/16;
    const Hbm5Mx8 x{a.hidden,a.sh};
    const int active=std::min(rows*top,experts);
    lane_direct<Pack,true><<<active*slabs/2,64,0,s>>>(table,a.groups,rows,x,a.projected,
                                                      reinterpret_cast<const uint8_t*>(a.normalized));
    if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    // The group table uses Cut=4 only for T64..128. For Cut=2 a
    // three-row owner may precede a five-row owner, so bound every
    // rank in the n>=3 prefix before filtering n<=4 in guard_slabs.
    const int cut=(rows>=64 && rows<=128)?4:2;
    const int blocks=std::min(rows*top/(cut+1),experts)*slabs;
    constexpr float r=128.0f*0x1p-24f;
    if constexpr (Pack==2 && Hidden==8) {
        if (expanded(rows)) {
            half17::guard_half<8,4><<<blocks,256,0,s>>>(table,a.groups,rows,x,a.projected,r*r,nullptr);
            return cudaGetLastError();
        }
    }
    guard_slabs<Hidden,4><<<blocks,256,0,s>>>(table,a.groups,rows,x,a.projected,r*r,nullptr);
    return cudaGetLastError();
}
} // namespace high17

#if HBM5_MOE_WIDE_FAMILY
namespace width17 {
// Every W1 matrix read uses the current production layout. For n<=4
// preserve K4 sector unions. For n>=5 write each activation in the
// consumer's K64 lane order, retaining scales and byte count exactly.
// No ballots for inactive K4 masks on these high-fanout groups.
template<int Pack>
__global__ void merged_high(const Hbm5Expert* table,Groups groups,int rows,Hbm5Mx8 x,
                         uint8_t* hidden,uint8_t* scale,uint8_t* mask) {
    constexpr int slabs=hidden_dim/32;
    const int wide=groups.counts[experts+1],active=groups.counts[experts];
    const int edge=wide*slabs,work=edge+(active-wide)*(slabs/4);
    for(int job=blockIdx.x;job<work;job+=gridDim.x) {
        const bool large=job<edge;
        const int linear=large ? job:edge+4*(job-edge)+threadIdx.x/32;
        const int rank=linear/slabs,slab=linear%slabs;
        const int id=groups.tiles[rank].x,n=groups.counts[id];
        const int* list=groups.slots+size_t(id)*rows;
        if(large) {
            merged_w1_tile<true,8>(table[id],list,n,slab,x,hidden,scale);
            __syncthreads();
        } else if(n>4) {
            merged_w1_tile<false,8>(table[id],list,n,slab,x,hidden,scale);
        } else {
            gather_tile<Pack,false>(table[id],list,n,slab,x,hidden,scale,mask+rank*slabs);
        }
    }
}

inline cudaError_t shorter(const Hbm5Expert* table,const Layout& a,int rows,cudaStream_t s) {
    const int active=std::min(rows*top,experts);
    const int large=std::min(rows*top/(group_width+1),experts);
    const int grid=std::min((active+3*large)*(hidden_dim/128),8192);
    auto* mask=reinterpret_cast<uint8_t*>(a.normalized);
    merged_high<2><<<grid,128,0,s>>>(table,a.groups,rows,{a.x,a.sx},a.hidden,a.sh,mask);
    if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
    return high17::second<2,8>(table,a,rows,s);
}
} // namespace width17
#endif
