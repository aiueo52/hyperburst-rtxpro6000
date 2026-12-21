#pragma once
// One FP8 byte for each weight and activation. hbm5_pack_fp8_b32
// supplies tiled E4M3 weights and one binary16 multiplier per 32.
//
// The four K stripes of WQ and eight of WO are disjoint. Narrow tiles
// split those stripes across warps. Broad tiles run the same stripes in
// sequence to preserve association while reusing A across token octets.
__device__ __forceinline__ AFrag e2m1_fragment(Hbm5Fp8W w,int idx,int lane) {
    const uint2 a=reinterpret_cast<const uint2*>(w.data)[idx*32+lane];
    constexpr unsigned mask=0x3c3c3c3c;
    return {(a.x<<2)&mask,(a.x>>2)&mask,(a.y<<2)&mask,(a.y>>2)&mask,
           reinterpret_cast<const uint8_t*>(w.scale)[idx*16+2*(lane/4)+(lane&1)]};
}
namespace single_fp8 {
// Capture serial edges and validate the branch schedule before upgrading
// edges in Graph. Direct launches use the stream serialization attribute.
template<class Kernel,class Task>
cudaError_t dependent(Kernel fn,Task task,int grid,int team,cudaStream_t s){
    cudaStreamCaptureStatus capture{};
    if(auto e=cudaStreamIsCapturing(s,&capture);e!=cudaSuccess)return e;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(grid);
    cfg.blockDim=dim3(team);
    cfg.stream=s;
    cudaLaunchAttribute attr{};
    if(capture==cudaStreamCaptureStatusNone){
        attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed=1;
        cfg.attrs=&attr;cfg.numAttrs=1;
    }
    return cudaLaunchKernelEx(&cfg,fn,task);
}
template<int K,int Split,int M,bool Four=false>
__device__ __forceinline__ void products(Hbm5Fp8W weights,const uint8_t* x,int n,int first,
                                         int tile,float4 (&result)[M]) {
    constexpr int stripes=K==D ? 4:8;
    static_assert((Split==1 || Split==stripes) && K%(32*stripes)==0);
    constexpr int span=K/(32*stripes);
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int start=threadIdx.x/32%Split;
    const auto* data=reinterpret_cast<const uint4*>(weights.data);
    const auto* scales=reinterpret_cast<const __half2*>(weights.scale);
    const auto* pairs=reinterpret_cast<const uint2*>(x);
    const auto* exp=x+size_t(n)*K;
    #pragma unroll 1
    for (int i=0;i<stripes/Split;++i) {
        float4 part[M]={};
        const int base=(start+i)*span;
        #pragma unroll 2
        for (int j=0;j<span;++j) {
            const int k=base+j,idx=tile*(K/32)+k;
            const auto w=Four?uint4{}:data[idx*32+lane];
            const AFrag a=Four?e2m1_fragment(weights,idx,lane):AFrag{w.x,w.y,w.z,w.w,127};
            const auto s=Four?float2{1,1}:__half22float2(scales[idx*8+g]);
            #pragma unroll
            for (int m=0;m<M;++m) {
                const int t=first+8*m;
                if constexpr(M>1) if(t>=n) continue;
                // Empty B columns are zeros, never another verifier row.
                const int row=t+g;
                const size_t off=size_t(k)*n+row;
                const auto v=row<n ? pairs[off*4+p]:uint2{};
                const BFrag b{v.x,v.y,row<n?unsigned(exp[off]):127u};
                float4 value{};
                mx_mma<Four>(value,a,b);
                part[m].x=__fmaf_rn(value.x,s.x,part[m].x);
                part[m].y=__fmaf_rn(value.y,s.x,part[m].y);
                part[m].z=__fmaf_rn(value.z,s.y,part[m].z);
                part[m].w=__fmaf_rn(value.w,s.y,part[m].w);
            }
        }
        #pragma unroll
        for (int m=0;m<M;++m) {
            if (i==0) result[m]=part[m];
            else mx_append(result[m],part[m]);
        }
    }
    reduce_tiles<Split>(result);
}

struct Read {
    Input a;
    grouped::Segments spans;
    int tiles,work;
    bool decoder,prepared;
};
static_assert(offsetof(Read,a)==0);

// Decode uses the identical 32-stripe BF16 gate. The contiguous short
// prefill map only affects the gate partition. RMS and FP8 rows have no
// dependence on the length or position of neighboring prompts.
__device__ __forceinline__ void gates(const Read& task,int id) {
    const auto& a=task.a;
    if (task.decoder) {
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    const bool grouped_span=task.spans.offsets!=nullptr;
    const bool short_prompt=grouped_span || (a.n>16 && a.n<=64);
    const int count=short_prompt?7:6;
    int col=(id%count)*16,t=(id/count)*8,end=a.n;
    bool paired=a.plan.pair_decay;
    if (grouped_span) {
        auto span=grouped::locate<true>(task.spans,id/count);
        if (!span.rows) return;
        t=span.first;end=span.end;
        paired=partition(span.rows,task.spans.alignment,task.spans.db_alignment).pair_decay;
    }
    const auto* x=as_bf(a.reader.normed);
    bool tail=false;
    float4 v{};
    if (short_prompt) {
        if (col>=32) col-=8;
        tail=col==16 || col==88;
        v=paired && col<24 ? gate_partition<true>(x,a.db,end,t,col,tail)
                           : gate_partition<false>(x,a.db,end,t,col,tail);
    } else v=partition_bf<D,false>(x,a.db,end,t,col,KPlan(a.n<=16?768:D));
    const int r=t+2*(threadIdx.x&3);
    if (r<end) {
        auto* out=a.logits+size_t(r)*Gates+col+(threadIdx.x&31)/4;
        out[0]=bf16(v.x);
        if (!tail) out[8]=bf16(v.z);
        if (r+1<end) {
            out[Gates]=bf16(v.y);
            if (!tail) out[Gates+8]=bf16(v.w);
        }
    }
}

template<int Split,int M>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_single(Read task) {
    const auto& a=task.a;
    if (!task.prepared) {
        for (int r=blockIdx.x;r<a.n;r+=gridDim.x) wide_prep<true,true,128>(a,r);
        cooperative_groups::this_grid().sync();
    }
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    constexpr int per=4/Split;
    const int panels=(a.n+8*M-1)/(8*M);
    for (int job=blockIdx.x;job<task.work;job+=gridDim.x) {
        if (job>=task.tiles) {
            const int gate=4*(job-task.tiles)+threadIdx.x/32;
            int count=task.decoder ? (a.n+3)/4*Gates :
                      task.spans.offsets?task.spans.groups()*7:(a.n+7)/8*(a.n>16&&a.n<=64?7:6);
            if (gate<count) gates(task,gate);
        } else {
            const int t=job%panels*(8*M),tile=job/panels*per+threadIdx.x/(32*Split);
            float4 acc[M]={};
            products<D,Split,M>(a.qkv.fp8,a.converted,a.n,t,tile,acc);
            if ((threadIdx.x/32)%Split==0) emit_batch<M,1>(acc,a.out,P,a.n,t,tile);
        }
    }
}

template<int Split,int M>
cudaError_t ordinary(Read task,cudaStream_t stream) {
    gdp_batch_read<true><<<task.a.n,Threads,0,stream>>>(task.a);
    if (auto err=cudaGetLastError();err!=cudaSuccess) return err;
    task.prepared=true;
    gdp_fused_in_proj_pack_single<Split,M><<<task.work,128,0,stream>>>(task);
    return cudaGetLastError();
}
template<int Split,int M>
cudaError_t launch(Input a,bool decoder,grouped::Segments spans,cudaStream_t s) {
    static_assert(P%(16*(4/Split))==0);
    int tiles=P/(16*(4/Split))*((a.n+8*M-1)/(8*M));
    int count=decoder ? (a.n+3)/4*Gates : spans.offsets ? spans.groups()*7 :
                (a.n+7)/8*(a.n>16 && a.n<=64 ? 7:6);
    Read task{a,spans,tiles,tiles+(count+3)/4,decoder,false};
    return batch_launch<gdp_fused_in_proj_pack_single<Split,M>,128,ordinary<Split,M>>(task,task.work,s);
}
// T4 and T8 share one hardware octet. Separate input and shortcut
// rows can normalize concurrently. The logical 512-way reduction
// is identical to read_scale(data,1) at both CTA widths.
template<int Team>
__device__ __forceinline__ float inv512(const RmsVec4 (&v)[D/(4*Team)]) {
    static_assert(Team==128 || Team==256);
    const int tid=threadIdx.x;
    constexpr int Groups=256/Team;
    float total=live_wo::segment(v[0],v[Groups],v[2*Groups]);
    if constexpr(Team==128)
        total=__fadd_rn(total,live_wo::segment(v[1],v[3],v[5]));
    __shared__ float partial[Team];
    partial[tid]=total;
    __syncthreads();
    const float* base=partial+(tid&31);
    float z[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        z[i]=base[32*i];
        if constexpr(Team==256) z[i]=__fadd_rn(z[i],base[32*i+128]);
    }
    float ss=__fadd_rn(__fadd_rn(z[0],z[2]),__fadd_rn(z[1],z[3]));
    __syncthreads();
    return inverse_rms(warp_sum(ss));
}
template<int Rows>
__device__ __forceinline__ void prepare_rows(const Input& a,int unit) {
    constexpr int Team=128;
    constexpr int Vectors=D/(4*Team);
    const int tid=threadIdx.x;
    const bool second=unit>=Rows;
    const int row=unit%Rows;
    const Hbm5WideRead r=second?a.shortcut:a.reader;
    if (!unit && !tid) a.tickets[0]=0;
    float factor[3];
    #pragma unroll
    for(int i=0;i<3;++i)factor[i]=read_weight(r,i);
    auto* streams=reinterpret_cast<const RmsVec4*>(a.streams)+row*(3*D/4);
    RmsVec4 values[Vectors];
    #pragma unroll
    for(int j=0;j<Vectors;++j) {
        int col=j*Team+tid;
        float x[4]={};
        #pragma unroll
        for(int i=0;i<3;++i) {
            RmsVec4 v=streams[i*(D/4)+col];
            #pragma unroll
            for(int c=0;c<4;++c)x[c]=__fmaf_rn(factor[i],f32(v.x[c]),x[c]);
        }
        #pragma unroll
        for(int c=0;c<4;++c)values[j].x[c]=bf16(x[c]);
    }
    float inv=inv512<Team>(values);
    #pragma unroll
    for(int j=0;j<Vectors;++j) {
        int col=j*Team+tid;
        RmsVec4 g=reinterpret_cast<const RmsVec4*>(r.norm)[col],out;
        float x[4];
        #pragma unroll
        for(int c=0;c<4;++c) {
            out.x[c]=bf16(f32(values[j].x[c])*inv*f32(g.x[c]));
            x[c]=f32(out.x[c]);
        }
        reinterpret_cast<RmsVec4*>(r.normed)[row*(D/4)+col]=out;
        if (!second) batch_fragment<true,D>(x,a.converted,Rows,row,col*4);
    }
}

// Addressing is static over one real octet. Only m16n8k32 sees padded
// positions. All K intervals, FMAs and the ordered inter-warp fold are
// identical to products<K,Split,1>.
template<int Rows,int K,int Split>
__device__ __forceinline__ void octet(Hbm5Fp8W w,const uint8_t* x,int tile,float4 (&out)[1]) {
    static_assert((Rows==4 || Rows==8) && ((K==D && Split==4) || (K==O && Split==8)));
    constexpr int Span=K/(32*Split),Unroll=K==D?4:6;
    const int lane=threadIdx.x&31,row=lane/4;
    const int begin=(threadIdx.x/32)*Span;
    const auto* src=reinterpret_cast<const uint4*>(w.data)+(tile*(K/32)+begin)*32+lane;
    const auto* scale=reinterpret_cast<const __half2*>(w.scale)+(tile*(K/32)+begin)*8+row;
    const auto* pair=reinterpret_cast<const uint2*>(x);
    const auto* e=x+Rows*K;
    float4 acc{};
    #pragma unroll Unroll
    for(int i=0;i<Span;++i) {
        const uint4 u=src[32*i];
        const float2 f=__half22float2(scale[8*i]);
        const int at=(begin+i)*Rows+row;
        const auto b=row<Rows ? pair[at*4+(lane&3)]:uint2{};
        float4 v{};
        mx_mma<false>(v,AFrag{u.x,u.y,u.z,u.w,127},BFrag{b.x,b.y,row<Rows?unsigned(e[at]):127u});
        acc.x=__fmaf_rn(v.x,f.x,acc.x);
        acc.y=__fmaf_rn(v.y,f.x,acc.y);
        acc.z=__fmaf_rn(v.z,f.y,acc.z);
        acc.w=__fmaf_rn(v.w,f.y,acc.w);
    }
    out[0]=acc;
    reduce_tiles<Split>(out);
}
inline bool aligned8(const void* p) {return p && !(reinterpret_cast<uintptr_t>(p)&7);}
inline bool separate_readers(const Input& a) {
    auto valid=[](const Hbm5WideRead& r) {
        return aligned8(r.norm) && aligned8(r.normed) && !r.data;
    };
    return aligned8(a.streams) && valid(a.reader) &&
           (!a.shortcut.read_logit || (valid(a.shortcut) && a.shortcut.normed!=a.reader.normed));
}
// The verifier never needs a prefill HMMA gate schedule. One warp
// owns each gate row and evaluates all valid branches against it.
template<int Rows>
__global__ void __launch_bounds__(128,7) gdp_fused_in_proj_pack_single_decode(Read task) {
    const auto& a=task.a;
    if (!task.prepared) {
        int units=a.shortcut.read_logit?2*Rows:Rows;
        for (int unit=blockIdx.x;unit<units;unit+=gridDim.x) prepare_rows<Rows>(a,unit);
        cooperative_groups::this_grid().sync();
    }
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    for (int job=blockIdx.x;job<P/16+Gates/4;job+=gridDim.x) {
        if (job>=P/16) {
            ordered_gate<Rows>(a,0,(job-P/16)*4+threadIdx.x/32);
        } else {
            float4 acc[1]={};
            octet<Rows,D,4>(a.qkv.fp8,a.converted,job,acc);
            if (threadIdx.x<32) emit_batch<1,1>(acc,a.out,P,a.n,0,job);
        }
    }
}
template<int Rows>
cudaError_t small_independent(Read w,cudaStream_t s) {
    gdp_batch_read<true><<<w.a.n,Threads,0,s>>>(w.a);
    if(auto e=cudaGetLastError();e!=cudaSuccess) return e;
    w.prepared=true;
    gdp_fused_in_proj_pack_single_decode<Rows><<<P/16+Gates/4,128,0,s>>>(w);
    return cudaGetLastError();
}
template<int Rows>
cudaError_t small_input(Input a,cudaStream_t s) {
    constexpr int count=P/16+Gates/4;
    Read w{a,{},P/16,count,true,false};
    return batch_launch<gdp_fused_in_proj_pack_single_decode<Rows>,128,small_independent<Rows>>(w,count,s);
}
inline cudaError_t input(Input a,bool decoder,cudaStream_t s,grouped::Segments spans={}) {
    if (decoder && a.n==4 && separate_readers(a)) return small_input<4>(a,s);
    if (decoder && a.n==8 && separate_readers(a)) return small_input<8>(a,s);
    if (a.n<=8) return launch<4,1>(a,decoder,spans,s);
    return launch<1,4>(a,decoder,spans,s);
}

__device__ __forceinline__ uint8_t* pack_location(const Output& a) {
    // QKV scratch is retired once recurrence has produced pre_wo.
    return reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D);
}
static_assert(2*P>=4*D+O+O/32);
__device__ __forceinline__ void pack_output(const Output& a) {
    for (int i=blockIdx.x*Threads+threadIdx.x;i<a.n*(O/4);i+=gridDim.x*Threads) {
        auto b=reinterpret_cast<const RmsVec4*>(a.x)[i];
        float x[4];
        #pragma unroll
        for (int j=0;j<4;++j) x[j]=f32(b.x[j]);
        batch_fragment<true,O>(x,pack_location(a),a.n,i/(O/4),i*4%O);
    }
}
struct Write {Output a;int tasks;bool prepared;};
template<int Split,int M,bool Four=false>
__global__ void __launch_bounds__(Threads,2) gdp_wo_wide_write_single(Write task) {
    const auto& a=task.a;
    if (!task.prepared) {
        pack_output(a);
        cooperative_groups::this_grid().sync();
    }
    constexpr int per=Warps/Split,tiles=OutTiles/per;
    static_assert(OutTiles%per==0);
    __shared__ WideFactors f;
    int tid=threadIdx.x;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    __syncthreads();
    if(task.prepared)cudaGridDependencySynchronize();
    const int panels=(a.n+8*M-1)/(8*M);
    for (int id=blockIdx.x;id<task.tasks;id+=gridDim.x) {
        int t=(id%panels)*(8*M),tile=(id/panels)*per+tid/(32*Split);
        float4 u[M]={};
        products<O,Split,M,Four>(a.wo.fp8,pack_location(a),a.n,t,tile,u);
        if ((tid/32)%Split==0) {
            #pragma unroll
            for(int j=0;j<M;++j){
                int r=t+8*j+2*(tid&3),c=tile*16+(tid&31)/4;
                if (r<a.n) {
                    write_streams(a,f,r,c,u[j].x);
                    write_streams(a,f,r,c+8,u[j].z);
                    if(r+1<a.n) {
                        write_streams(a,f,r+1,c,u[j].y);
                        write_streams(a,f,r+1,c+8,u[j].w);
                    }
                }
            }
        }
        if (!a.next.read_logit) continue;
        __shared__ int last;
        __syncthreads();
        if (!tid) {
            cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
            last=done.fetch_add(1,cuda::memory_order_acq_rel)==tiles-1;
        }
        __syncthreads();
        if (last) {
            #pragma unroll 1
            for(int m=0;m<M;++m) if(t+m*8<a.n) finish_reader_fast(a,t+m*8);
        }
    }
}
__global__ void prepare_output(Output a) {cudaTriggerProgrammaticLaunchCompletion();pack_output(a);}
template<int Split,int M,bool Four=false>
cudaError_t separate(Write w,cudaStream_t s) {
    prepare_output<<<w.a.n*2,Threads,0,s>>>(w.a);
    if(auto e=cudaGetLastError();e!=cudaSuccess) return e;
    w.prepared=true;
    return dependent(gdp_wo_wide_write_single<Split,M,Four>,w,w.tasks,Threads,s);
}
template<int Split,int M,bool Four=false>
cudaError_t writer(Output a,cudaStream_t s) {
    int tasks=OutTiles/(Warps/Split)*((a.n+8*M-1)/(8*M));
    return batch_launch<gdp_wo_wide_write_single<Split,M,Four>,Threads,separate<Split,M,Four>>(Write{a,tasks,false},tasks,s);
}
// The post-reader publishes one MX8 row per CTA. The grid barrier
// ensures complete residual rows are visible before any read begins.
__device__ __forceinline__ void post_reader(const Output& a,int row) {
    int tid=threadIdx.x;
    const auto* src=reinterpret_cast<const RmsVec4*>(a.mixed)+row*(D/4);
    RmsVec4 v[3];
    #pragma unroll
    for(int j=0;j<3;++j)v[j]=src[tid+j*Threads];
    const float inv=inv512<Threads>(v);
    #pragma unroll
    for(int j=0;j<3;++j) {
        int col=tid+j*Threads,idx=row*(D/4)+col;
        RmsVec4 g=reinterpret_cast<const RmsVec4*>(a.next.norm)[col],out;
        float x[4];
        #pragma unroll
        for(int c=0;c<4;++c) {
            out.x[c]=bf16(f32(v[j].x[c])*inv*f32(g.x[c]));
            x[c]=f32(out.x[c]);
        }
        if(a.next.normed)reinterpret_cast<RmsVec4*>(a.next.normed)[idx]=out;
        if(a.next.data)quant4(x[0],x[1],x[2],x[3],a.next.data,a.next.scale,idx*4);
    }
}
template<int Rows>
__global__ void __launch_bounds__(Threads,2) gdp_wo_wide_write_single_decode(Write task) {
    const auto& a=task.a;
    pack_output(a);
    cooperative_groups::this_grid().sync();
    __shared__ WideFactors f;
    __shared__ float update[Rows][16];
    int tid=threadIdx.x;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    for(int tile=blockIdx.x;tile<OutTiles;tile+=gridDim.x) {
        float4 u[1]={};
        octet<Rows,O,8>(a.wo.fp8,pack_location(a),tile,u);
        if (tid<32) {
            int r=2*(tid&3),c=tid/4;
            if(r<Rows) {
                update[r][c]=u[0].x; update[r][c+8]=u[0].z;
                update[r+1][c]=u[0].y; update[r+1][c+8]=u[0].w;
            }
        }
        __syncthreads();
        if (tid<Rows*16)
            write_streams(a,f,tid/16,tile*16+(tid&15),update[tid/16][tid&15]);
        // The next octet's block reduction synchronizes all readers
        // before any update element can be reused.
    }
    if (a.next.read_logit) {
        cooperative_groups::this_grid().sync();
        for(int row=blockIdx.x;row<Rows;row+=gridDim.x)post_reader(a,row);
    }
}
template<int Rows>
inline cudaError_t post_launch(Output a,cudaStream_t s) {
    return batch_launch<gdp_wo_wide_write_single_decode<Rows>,Threads,separate<8,1>>(Write{a,OutTiles,false},OutTiles,s);
}
// The last-block ticket path serializes the final RMS over one warp per row.
// Spread two residual tiles across 256 lanes, then launch one CTA per row.
template<bool Four>
__global__ void gdp_wo_wide_write_single_oct(Write task) {
    const auto& a=task.a;
    __shared__ WideFactors f;
    __shared__ float update[8][8][32];
    const int tid=threadIdx.x,tile=2*blockIdx.x;
    if(tid<3){
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if(a.next.read_logit)f.read[tid]=read_weight(a.next,tid);
    }
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    // M in products indexes token panels. Here both tiles use panel zero.
    float4 u[2]={};
    const int lane=tid&31,g=lane/4;
    const auto w=a.wo.fp8;
    const auto* x=pack_location(a);
    constexpr int span=O/(32*8);
    #pragma unroll 2
    for(int k=tid/32*span;k<(tid/32+1)*span;++k) {
        const int row=k*8+g;
        auto b=reinterpret_cast<const uint2*>(x)[4*row+(lane&3)];
        BFrag act{b.x,b.y,unsigned(x[8*O+row])};
        #pragma unroll
        for(int h=0;h<2;++h) {
            int idx=(tile+h)*(O/32)+k;
            float4 v{};
            float2 scale{1.f,1.f};
            if constexpr(Four)mx_mma<true>(v,e2m1_fragment(w,idx,lane),act);
            else {
                auto y=reinterpret_cast<const uint4*>(w.data)[idx*32+lane];
                scale=__half22float2(reinterpret_cast<const __half2*>(w.scale)[idx*8+g]);
                mx_mma<false>(v,AFrag{y.x,y.y,y.z,y.w,127},act);
            }
            u[h].x=__fmaf_rn(v.x,scale.x,u[h].x);
            u[h].y=__fmaf_rn(v.y,scale.x,u[h].y);
            u[h].z=__fmaf_rn(v.z,scale.y,u[h].z);
            u[h].w=__fmaf_rn(v.w,scale.y,u[h].w);
        }
    }
    // Swizzle columns so each warp stores and reduces without bank conflicts.
    const int warp=tid/32;
    #pragma unroll
    for(int h=0;h<2;++h) {
        const int r=2*(lane&3),c=16*h+g+4*r;
        update[warp][r][c&31]=u[h].x;
        update[warp][r+1][c&31]=u[h].y;
        update[warp][r][(c+8)&31]=u[h].z;
        update[warp][r+1][(c+8)&31]=u[h].w;
    }
    __syncthreads();
    const int index=(lane+8*(warp/2))&31;
    float value=update[0][warp][index];
    #pragma unroll
    for(int w=1;w<8;++w)value+=update[w][warp][index];
    write_streams(a,f,warp,tile*16+lane,value);
}
__global__ void gdp_wo_wide_write_norm(Output a){
    cudaGridDependencySynchronize();
    post_reader(a,blockIdx.x);
}
inline cudaError_t output(Output a,cudaStream_t s,bool mx=false) {
    if(mx && a.n==8){
        prepare_output<<<16,Threads,0,s>>>(a);
        if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
        const bool four=reinterpret_cast<const uint8_t*>(a.wo.fp8.scale)==a.wo.fp8.data+D*O/2;
        auto fn=four?gdp_wo_wide_write_single_oct<true>:gdp_wo_wide_write_single_oct<false>;
        auto e=dependent(fn,Write{a,OutTiles/2,true},OutTiles/2,Threads,s);
        if(e!=cudaSuccess || !a.next.read_logit)return e;
        return dependent(gdp_wo_wide_write_norm,a,8,Threads,s);
    }
    if(mx && a.n<=16){
        const Write task{a,OutTiles*((a.n+7)/8),true};
        if(reinterpret_cast<const uint8_t*>(a.wo.fp8.scale)==a.wo.fp8.data+D*O/2)
            return separate<8,1,true>(task,s);
        return separate<8,1,false>(task,s);
    }
    if(reinterpret_cast<const uint8_t*>(a.wo.fp8.scale)==a.wo.fp8.data+D*O/2)
        return writer<8,1,true>(a,s);
    if (a.rms_rows==1 && (!a.next.read_logit || (aligned8(a.next.norm) &&
            (!a.next.normed || aligned8(a.next.normed))))) {
        if (a.n==4) return post_launch<4>(a,s);
        if (a.n==8) return post_launch<8>(a,s);
    }
    if (a.n<=32) return writer<8,1>(a,s);
    return writer<1,4>(a,s);
}
} // namespace single_fp8
