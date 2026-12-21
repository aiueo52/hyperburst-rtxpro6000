// Included inside hbm5::gdp's private projection namespace. The BF16
// permutation and tiled FP8 layout are shared with the ordinary kernels.
// M counts token octets and N counts adjacent groups of 16 output columns.
// Use the token group as the fastest grid coordinate to reuse each weight
// stripe. WQ and WO retain their respective serial and two-way K orders.
template<bool Turbo>
__global__ void gdp_batch_read(Input a) { wide_prep<Turbo,true>(a,blockIdx.x); }

template<bool Turbo,int Width,int Split,int M,int N,bool Packed>
__device__ __forceinline__ void batch_tile(const Matrix& w,const BF* x,const uint8_t* converted,
                                           int rows,int t,int first,float4 (&acc)[M*N]) {
    constexpr int steps=Width/(Turbo ? 32 : 16), span=steps/Split;
    int lane=threadIdx.x&31, g=lane/4, p=lane&3;
    int begin=(threadIdx.x/32%Split)*span;
    const auto* values=Turbo ? reinterpret_cast<const uint4*>(w.fp8.data)
                             : reinterpret_cast<const uint4*>(w.w);
    const auto* factors=reinterpret_cast<const __half2*>(w.fp8.scale);
    #pragma unroll 1
    for (int i=0;i<span;++i) {
        int k=i+begin;
        uint4 a[N];
        __half2 s[N];
        #pragma unroll
        for (int j=0;j<N;++j) {
            int tile=(first+j)*steps+k;
            a[j]=values[tile*32+lane];
            if constexpr (Turbo) s[j]=factors[tile*8+g];
        }
        #pragma unroll
        for (int m=0;m<M;++m) {
            int row=min(rows-1,t+g+m*8);
            if constexpr (Turbo) {
                Fp8Pair b;
                if constexpr (Packed) {
                    int off=k*rows+row;
                    const uint4 u=reinterpret_cast<const uint4*>(converted)[off*4+p];
                    const unsigned e=converted[2*Width*rows+off];
                    b={{u.x,u.y,e},{u.z,u.w,e}};
                } else if constexpr (Width==D) {
                    b=fp8_prepared(converted,rows,Width,row,k);
                } else {
                    b=fp8_input(x,Width,row,k);
                }
                #pragma unroll
                for (int j=0;j<N;++j) {
                    AFrag frag{a[j].x,a[j].y,a[j].z,a[j].w,127};
                    float2 scale=__half22float2(s[j]);
                    float4 hi{},lo{};
                    mx_mma<false>(hi,frag,b.hi);
                    mx_mma<false>(lo,frag,b.lo);
                    auto& u=acc[m*N+j];
                    u.x=fmaf(hi.x+lo.x*0.0625f,scale.x,u.x);
                    u.y=fmaf(hi.y+lo.y*0.0625f,scale.x,u.y);
                    u.z=fmaf(hi.z+lo.z*0.0625f,scale.y,u.z);
                    u.w=fmaf(hi.w+lo.w*0.0625f,scale.y,u.w);
                }
            } else {
                uint2 b;
                if constexpr (Packed) b=reinterpret_cast<const uint2*>(converted)[(k*rows+row)*4+p];
                else {
                    const BF* src=x+row*Width+k*16+p*2;
                    b=make_uint2(pair_bf(src),pair_bf(src+8));
                }
                #pragma unroll
                for (int j=0;j<N;++j) {
                    auto& u=acc[m*N+j];
                    asm volatile(
                      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                      : "+f"(u.x), "+f"(u.y), "+f"(u.z), "+f"(u.w)
                      : "r"(a[j].x), "r"(a[j].y), "r"(a[j].z), "r"(a[j].w), "r"(b.x), "r"(b.y));
                }
            }
        }
    }
}

template<int M,int N>
__device__ __forceinline__ void emit_batch(float4 (&acc)[M*N],BF* out,int stride,int rows,int t,int first) {
    int lane=threadIdx.x&31;
    #pragma unroll
    for (int m=0;m<M;++m) {
        int r=t+m*8+(lane&3)*2;
        if (r>=rows) continue;
        #pragma unroll
        for (int j=0;j<N;++j) {
            int col=(first+j)*16+lane/4;
            BF* dst=out+size_t(r)*stride+col;
            auto a=acc[m*N+j];
            dst[0]=bf16(a.x); dst[8]=bf16(a.z);
            if (r+1<rows) { dst[stride]=bf16(a.y); dst[stride+8]=bf16(a.w); }
        }
    }
}

// Keep gate coverage independent of the large-tile activation reuse. Each
// raw BF16 gate warp computes one octet only, limiting the register peak.
template<bool Turbo,int M,int N,bool Packed>
__device__ __forceinline__ void batch_warp(Input a,int wx,int wy) {
    constexpr int blocks=P/(64*N);
    int warp=threadIdx.x/32%4,t=wx*(8*M);
    const auto* x=as_bf(a.reader.normed);
    if (wy<blocks) {
        int first=(wy*4+warp)*N;
        float4 acc[M*N]={};
        batch_tile<Turbo,D,1,M,N,Packed>(a.qkv,x,a.converted,a.n,t,first,acc);
        emit_batch<M,N>(acc,a.out,P,a.n,t,first);
    } else {
        int tile=(wy-blocks)*4+warp, first=tile%(Gates/16);
        int row=t+tile/(Gates/16)*8;
        if (tile>=M*(Gates/16) || row>=a.n) return;
        float4 acc[1]={};
        project_bf<D,1,1,false>(x,{a.db,{},false},a.n,row,16*first,acc);
        emit_batch<1,1>(acc,a.logits,Gates,a.n,row,first);
    }
}

template<bool Turbo,int M,int N,bool Packed>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_batch(Input a) {
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    batch_warp<Turbo,M,N,Packed>(a,blockIdx.x,blockIdx.y);
}

template<bool Turbo,int M,int N>
__global__ void __launch_bounds__(Threads,1) gdp_fused_in_proj_pack_coop(Input a) {
    for (int row=blockIdx.x;row<a.n;row+=gridDim.x) wide_prep<Turbo,true>(a,row);
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    constexpr int height=P/(64*N)+(M*6+3)/4;
    const int width=(a.n+8*M-1)/(8*M);
    for (int tile=2*blockIdx.x+threadIdx.x/128;tile<width*height;tile+=2*gridDim.x)
        batch_warp<Turbo,M,N,true>(a,tile%width,tile/width);
}

template<bool Turbo,int M,int N>
__global__ void __launch_bounds__(128,1) gdp_fused_in_proj_pack_coop128(Input a) {
    for (int row=blockIdx.x;row<a.n;row+=gridDim.x) wide_prep<Turbo,true,128>(a,row);
    cooperative_groups::this_grid().sync();
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    constexpr int height=P/(64*N)+(M*6+3)/4;
    const int width=(a.n+8*M-1)/(8*M);
    for (int tile=blockIdx.x;tile<width*height;tile+=gridDim.x)
        batch_warp<Turbo,M,N,true>(a,tile%width,tile/width);
}

template<bool Turbo,int M,int N,bool Packed,bool Warp=false>
__global__ void __launch_bounds__(Threads,1) gdp_wo_wide_write_batch(Output a,const uint8_t* packed) {
    constexpr int groups=Warps/2,tiles=D/(16*N*groups);
    static_assert(D%(16*N*groups)==0);
    __shared__ WideFactors factors;
    int tid=threadIdx.x;
    if (tid<3) {
        factors.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        factors.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) factors.read[tid]=read_weight(a.next,tid);
    }
    int t=blockIdx.x*(8*M), first=(blockIdx.y*groups+tid/64)*N;
    float4 acc[M*N]={};
    batch_tile<Turbo,O,2,M,N,Packed>(a.wo,a.x,packed,a.n,t,first,acc);
    reduce_tiles<2>(acc);
    if (!(tid&32)) {
        #pragma unroll
        for (int m=0;m<M;++m) {
            int r=t+8*m+(tid&3)*2;
            if (r>=a.n) continue;
            #pragma unroll
            for (int j=0;j<N;++j) {
                int c=(first+j)*16+(tid&31)/4;
                auto v=acc[m*N+j];
                write_streams(a,factors,r,c,v.x);
                write_streams(a,factors,r,c+8,v.z);
                if (r+1<a.n) {
                    write_streams(a,factors,r+1,c,v.y);
                    write_streams(a,factors,r+1,c+8,v.w);
                }
            }
        }
    }
    if (!a.next.read_logit) return;
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
        last=done.fetch_add(1u,cuda::memory_order_acq_rel)==tiles-1;
    }
    __syncthreads();
    if (last) {
        #pragma unroll 1
        for (int m=0;m<M;++m) {
            if constexpr (Warp) finish_reader_fast(a,t+m*8);
            else finish_reader(a,t+m*8);
        }
    }
}

template<bool Turbo,int M,int N,bool Warp=false>
__global__ void __launch_bounds__(Threads,1) gdp_wo_wide_write_coop(Output a) {
    auto* packed=reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D);
    for (int i=blockIdx.x*Threads+threadIdx.x;i<a.n*(O/4);i+=gridDim.x*Threads) {
        RmsVec4 v=reinterpret_cast<const RmsVec4*>(a.x)[i];
        float values[4];
        #pragma unroll
        for(int j=0;j<4;++j) values[j]=f32(v.x[j]);
        batch_fragment<Turbo,O>(values,packed,a.n,i/(O/4),i*4%O);
    }
    cooperative_groups::this_grid().sync();
    constexpr int groups=Warps/2,tiles=D/(16*N*groups);
    static_assert(D%(16*N*groups)==0);
    __shared__ WideFactors factors;
    int tid=threadIdx.x;
    if (tid<3) {
        factors.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        factors.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) factors.read[tid]=read_weight(a.next,tid);
    }
    const int width=(a.n+8*M-1)/(8*M);
    for (int tile=blockIdx.x;tile<width*tiles;tile+=gridDim.x) {
        int t=(tile%width)*(8*M), first=((tile/width)*groups+tid/64)*N;
        float4 acc[M*N]={};
        batch_tile<Turbo,O,2,M,N,true>(a.wo,a.x,packed,a.n,t,first,acc);
        reduce_tiles<2>(acc);
        if (!(tid&32)) {
            #pragma unroll
            for (int m=0;m<M;++m) {
                int r=t+8*m+(tid&3)*2;
                if (r>=a.n) continue;
                #pragma unroll
                for (int j=0;j<N;++j) {
                    int c=(first+j)*16+(tid&31)/4;
                    auto v=acc[m*N+j];
                    write_streams(a,factors,r,c,v.x);
                    write_streams(a,factors,r,c+8,v.z);
                    if (r+1<a.n) {
                        write_streams(a,factors,r+1,c,v.y);
                        write_streams(a,factors,r+1,c+8,v.w);
                    }
                }
            }
        }
        if (!a.next.read_logit) continue;
        __shared__ int last;
        __syncthreads();
        if (!tid) {
            cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
            last=done.fetch_add(1u,cuda::memory_order_acq_rel)==tiles-1;
        }
        __syncthreads();
        if (last) {
            #pragma unroll 1
            for (int m=0;m<M;++m) {
                if constexpr (Warp) finish_reader_fast(a,t+m*8);
                else finish_reader(a,t+m*8);
            }
        }
        __syncthreads();
    }
}

// The alignment-calibrated schedules own 17..64. The activation-major
// tiles consume the same packed weights as the regular GEMMs. A raw BF16
// component fixture continues to use that original unrestricted path.
inline bool batch_enabled(int n) {
    if (n<=64 || n>4096) return false;
    static const bool enabled=[] {
        const char* v=std::getenv("HBM5_GDP_BATCH");
        return !v || *v!='0';
    }();
    return enabled;
}

// A cooperative launch must fit in one resident grid. Cache the exact
// kernel occupancy per device on this thread, including the unsupported
// case. In a graph the original launch plan is captured once.
template<auto Kernel,int Team,auto Fallback,class A>
cudaError_t batch_launch(A a,int tasks,cudaStream_t stream) {
    static thread_local int device=-1,capacity=0;
    int current=-1;
    if (auto e=cudaGetDevice(&current);e!=cudaSuccess) return e;
    if (device!=current) {
        int support=0,sm=0,blocks=0;
        const char* v=std::getenv("HBM5_GDP_COOPERATIVE");
        if (!v || *v!='0') {
            if (auto e=cudaDeviceGetAttribute(&support,cudaDevAttrCooperativeLaunch,current);
                e!=cudaSuccess) return e;
        }
        if (support) {
            if (auto e=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,current);
                e!=cudaSuccess) return e;
            if (auto e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,Kernel,Team,0);
                e!=cudaSuccess) return e;
        }
        capacity=blocks*sm;
        device=current;
    }
    if (!capacity) return Fallback(a,stream);
    const int passes=(tasks+capacity-1)/capacity;
    const int blocks=(tasks+passes-1)/passes;
    void* params[]={&a};
    return cudaLaunchCooperativeKernel(Kernel,dim3(blocks),dim3(Team),params,0,stream);
}

// The ordinary launch variant reads rows first, then runs the same tiled
// dot products. It also permits running on non-cooperative configurations.
template<bool Turbo,int M,int N>
cudaError_t independent_input(Input a,cudaStream_t stream) {
    static_assert(P%(64*N)==0);
    gdp_batch_read<Turbo><<<a.n,Threads,0,stream>>>(a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    dim3 grid((a.n+8*M-1)/(8*M),P/(64*N)+(M*6+3)/4);
    gdp_fused_in_proj_pack_batch<Turbo,M,N,true><<<grid,128,0,stream>>>(a);
    return cudaGetLastError();
}

template<bool Turbo,int M,int N,int BackupM,int BackupN>
cudaError_t batch_input(Input a,cudaStream_t stream) {
    constexpr int height=P/(64*N)+(M*6+3)/4;
    const int tiles=(a.n+8*M-1)/(8*M)*height;
    constexpr auto fallback=independent_input<Turbo,BackupM,BackupN>;
    if constexpr (Turbo)
        return batch_launch<gdp_fused_in_proj_pack_coop128<Turbo,M,N>,128,fallback>(a,tiles,stream);
    else
        return batch_launch<gdp_fused_in_proj_pack_coop<Turbo,M,N>,Threads,fallback>(a,(tiles+1)/2,stream);
}

template<bool Turbo>
cudaError_t dispatch_input(Input a,cudaStream_t stream) {
    if constexpr (!Turbo) {
        if (a.n<=128) return batch_input<false,2,4,4,1>(a,stream);
    }
    return batch_input<Turbo,4,4,8,2>(a,stream);
}

// The ordinary writer above 64 rows already uses two contiguous halves
// and a BF16, or paired E4M3, tile. Use that same split on the
// cooperative-launch opt-out. This also bounds partial final octets.
template<bool Turbo>
cudaError_t output_launch(Output a,cudaStream_t stream);

template<bool Turbo,int M,int N,bool Warp>
cudaError_t batch_output(Output a,cudaStream_t stream) {
    constexpr int height=D/(16*N*(Warps/2));
    const int width=(a.n+8*M-1)/(8*M);
    constexpr auto fallback=output_launch<Turbo>;
    constexpr auto kernel=gdp_wo_wide_write_coop<Turbo,M,N,Warp>;
    return batch_launch<kernel,Threads,fallback>(a,height*width,stream);
}

template<bool Turbo>
cudaError_t dispatch_output(Output a,cudaStream_t stream) {
    if (a.n>1024) return batch_output<Turbo,Turbo?2:4,1,false>(a,stream);
    return batch_output<Turbo,1,2,true>(a,stream);
}
