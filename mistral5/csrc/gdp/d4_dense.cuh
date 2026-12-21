#pragma once
namespace q4d {
using d4::L4Weight;
using d4::L4Tile;

template<int Width>
__device__ __forceinline__ Fp8Pair activation(const uint8_t* x,int n,int t,int k) {
    const unsigned off=k*n+t;
    const uint4 v=reinterpret_cast<const uint4*>(x)[off*4+(threadIdx.x&3)];
    const unsigned e=x[size_t(2)*Width*n+off];
    return {{v.x,v.y,e},{v.z,v.w,e-4}};
}
__device__ __forceinline__ L4Tile weights(L4Weight w,int index) {
    const int lane=threadIdx.x&31;
    const uint4 h=w.hi[index*32+lane];
    const uint2 n=w.lo[index*32+lane];
    const unsigned e=(w.meta[index*16+2*(lane/4)+(lane&1)]&15)+105;
    const unsigned a=d4::l4_tiny(h.x), b=d4::l4_tiny(h.y), c=d4::l4_tiny(h.z), d=d4::l4_tiny(h.w);
    const unsigned bitmap=(a>>7)|(b>>6)|(c>>5)|(d>>4);
    const auto x=d4::l4_digits<true>(h.x,__byte_perm(n.x,n.x>>4,0x5140)&0x0f0f0f0fu,a);
    const auto y=d4::l4_digits<true>(h.y,__byte_perm(n.x,n.x>>4,0x7362)&0x0f0f0f0fu,b);
    const auto z=d4::l4_digits<true>(h.z,__byte_perm(n.y,n.y>>4,0x5140)&0x0f0f0f0fu,c);
    const auto q=d4::l4_digits<true>(h.w,__byte_perm(n.y,n.y>>4,0x7362)&0x0f0f0f0fu,d);
    return {{x.x,y.x,z.x,q.x,e},{x.y,y.y,z.y,q.y,e-4},bitmap,0,bool(__any_sync(full,bitmap!=0))};
}
// Retain the selected whole bytes of both E4M3 planes. A common
// exponent encompasses the main plane. Each exceptional weight has
// its own exponent and contributes exactly once through a masked QMMA.
template<bool Invert>
__device__ __forceinline__ AFrag select(AFrag a,unsigned mask,unsigned shift=0) {
    const unsigned v=Invert ? ~mask:mask;
    const unsigned x=(v&0x01010101u)*255u;
    const unsigned y=((v>>1)&0x01010101u)*255u;
    const unsigned z=((v>>2)&0x01010101u)*255u;
    const unsigned w=((v>>3)&0x01010101u)*255u;
    return {a.lo0&x,a.lo1&y,a.hi0&z,a.hi1&w,a.scale-shift};
}
template<int M>
__device__ __forceinline__ void products(float4 (&sum)[M],AFrag h,AFrag l,const Fp8Pair (&x)[M]) {
    #pragma unroll
    for (int i=0;i<M;++i) mx_mma<false>(sum[i],h,x[i].hi);
    #pragma unroll
    for (int i=0;i<M;++i) mx_mma<false>(sum[i],h,x[i].lo);
    #pragma unroll
    for (int i=0;i<M;++i) mx_mma<false>(sum[i],l,x[i].hi);
    #pragma unroll
    for (int i=0;i<M;++i) mx_mma<false>(sum[i],l,x[i].lo);
}
template<int M>
__device__ __forceinline__ void accumulate(float4 (&sum)[M],L4Tile a,
                                           const uint8_t* tail,const Fp8Pair (&x)[M]) {
    if (!a.exceptional) {
        products(sum,a.hi,a.lo,x);
        return;
    }
    products(sum,select<true>(a.hi,a.mask),select<true>(a.lo,a.mask),x);
    unsigned local=a.mask;
    unsigned rank=0;
    #pragma unroll 1
    for (unsigned active=__ballot_sync(full,local!=0);active;active=__ballot_sync(full,local!=0)) {
        const unsigned lane=__ffs(active)-1;
        const unsigned bit=(threadIdx.x&31)==lane ? (local&-local):0;
        local^=bit;
        const unsigned record=reinterpret_cast<const uint16_t*>(tail)[rank++];
        const unsigned shift=1+(((record>>4)&15)|((record>>8)&240u));
        products(sum,select<false>(a.hi,bit,shift),select<false>(a.lo,bit,shift),x);
    }
}
template<int Width,int M>
__device__ __forceinline__ void multiply(float4 (&out)[M],q4::Params p,const uint8_t* x,
                                          int n,int t,int col,KPlan plan) {
    constexpr int K=Width/32;
    const int group=(threadIdx.x&31)/4;
    const int first=col/16*K;
    // Wider WQ panels are only dispatched for T > 64. They have
    // exactly one K3072 segment, so no second accumulator is needed.
    if constexpr (Width==D && M>1) {
        #pragma unroll 1
        for (int k=0;k<K;++k) {
            auto v=weights(p.l4,first+k);
            Fp8Pair q[M];
            #pragma unroll
            for (int m=0;m<M;++m)
                q[m]=activation<Width>(x,n,min(n-1,t+group+m*8),k);
            accumulate(out,v,p.l4.meta+(first+k)*16,q);
        }
        return;
    }
    const int step=plan.step/2;
    #pragma unroll 1
    for (int b=0;b<K;b+=step) {
        float4 sum[M]={};
        const int end=min(K,b+step);
        #pragma unroll 1
        for (int k=b;k<end;++k) {
            auto v=weights(p.l4,first+k);
            Fp8Pair q[M];
            #pragma unroll
            for (int m=0;m<M;++m)
                q[m]=activation<Width>(x,n,min(n-1,t+group+m*8),k);
            accumulate(sum,v,p.l4.meta+(first+k)*16,q);
        }
        #pragma unroll
        for (int m=0;m<M;++m) mx_append(out[m],sum[m]);
    }
}

struct Launch {Input a;int work;};
template<int M,bool Coop>
__global__ void __launch_bounds__(128,4) gdp_fused_in_proj_pack_d4_dense(Launch args) {
    const auto& a=args.a;
    if constexpr (Coop) {
        for (int r=blockIdx.x;r<a.n;r+=gridDim.x) wide_prep<false,false,128,false,true>(a,r);
        cooperative_groups::this_grid().sync();
    }
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const auto p=q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,0);
    const int groups=(a.n+8*M-1)/(8*M), tiles=groups*(P/16);
    for (int task=blockIdx.x*4+threadIdx.x/32;task<args.work;task+=gridDim.x*4) {
        if (task>=tiles) {
            const int g=task-tiles;
            if (a.rms_rows==1) ordered_gate<4>(a,4*(g/Gates),g%Gates);
            else q4::gates(a,g);
            continue;
        }
        const int t=task%groups*(8*M),col=task/groups*16;
        const auto plan=col<K0 ? a.plan.q:col<V0 ? a.plan.k:col<G0 ? a.plan.v:a.plan.gate;
        float4 sum[M]={};
        multiply<D,M>(sum,p,a.converted,a.n,t,col,plan);
        emit_batch<M,1>(sum,a.out,P,a.n,t,col/16);
    }
}
__global__ void read_dense(Input a) {wide_prep<false,false,256,false,true>(a,blockIdx.x);}
template<int M>
cudaError_t independent_input(Launch args,cudaStream_t stream) {
    read_dense<<<args.a.n,256,0,stream>>>(args.a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    gdp_fused_in_proj_pack_d4_dense<M,false><<<(args.work+3)/4,128,0,stream>>>(args);
    return cudaGetLastError();
}
template<int M>
cudaError_t launch_input(Input a,int gates,cudaStream_t stream) {
    const int groups=(a.n+8*M-1)/(8*M);
    Launch args{a,groups*(P/16)+gates};
    return batch_launch<gdp_fused_in_proj_pack_d4_dense<M,true>,128,independent_input<M>>(
            args,(args.work+3)/4,stream);
}
cudaError_t input(Input a,cudaStream_t stream) {
    // Only !decode_rms && batch_enabled selects this internal route.
    // Every row has one K3072 segment and six gate tiles per octet.
    const KPlan plan(D);
    a.plan={plan,plan,plan,plan,false};
    return launch_input<8>(a,((a.n+7)/8)*6,stream);
}
__device__ __forceinline__ void prepare_wo(Output a,uint8_t* packed) {
    for (int i=blockIdx.x*128+threadIdx.x;i<a.n*(O/4);i+=gridDim.x*128) {
        const auto v=reinterpret_cast<const RmsVec4*>(a.x)[i];
        float x[4];
        #pragma unroll
        for (int j=0;j<4;++j) x[j]=f32(v.x[j]);
        pack_x<O>(x,packed,a.n,i/(O/4),i*4%O);
    }
}
__global__ void read_wo(Output a) {
    prepare_wo(a,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D));
}
template<int M,bool Coop>
__global__ void __launch_bounds__(128,M==1?5:(M>2?3:4)) gdp_wo_wide_write_d4_dense(Output a) {
    constexpr int tiles=OutTiles/4;
    auto* packed=reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D);
    if constexpr (Coop) {
        prepare_wo(a,packed);
        cooperative_groups::this_grid().sync();
    }
    const int tid=threadIdx.x,lane=tid&31;
    __shared__ WideFactors f;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    const auto p=q4::setup(a.wo.fp8,a.x,D*O,0);
    const int groups=(a.n+8*M-1)/(8*M);
    __shared__ int last;
    for (int job=blockIdx.x;job<groups*tiles;job+=gridDim.x) {
        const int t=job%groups*(8*M), col=(job/groups*4+tid/32)*16;
        float4 sum[M]={};
        multiply<O,M>(sum,p,packed,a.n,t,col,a.plan);
        __syncthreads();
        #pragma unroll
        for (int m=0;m<M;++m) {
            const int r=t+8*m+2*(tid&3),c=col+lane/4;
            if (r<a.n) {
                write_streams(a,f,r,c,sum[m].x);
                write_streams(a,f,r,c+8,sum[m].z);
                if (r+1<a.n) {
                    write_streams(a,f,r+1,c,sum[m].y);
                    write_streams(a,f,r+1,c+8,sum[m].w);
                }
            }
        }
        if (!a.next.read_logit) continue;
        __syncthreads();
        if (!tid) {
            cuda::atomic_ref<unsigned,cuda::thread_scope_device> done(a.tickets[t/8]);
            last=done.fetch_add(1u,cuda::memory_order_acq_rel)==tiles-1;
        }
        __syncthreads();
        if (last) {
            if (a.rms_rows==1 || a.rms_rows>=16) {
                for (int row=t+tid/32;row<min(a.n,t+8*M);row+=4) {
                    const size_t start=size_t(row)*D;
                    float ss=a.rms_rows==1 ? row_warp_512(a.mixed+start,lane)
                                           : mean_segment<false>(a.mixed+start,lane,32);
                    normalize_reader(a,start,lane,32,inverse_rms(warp_sum(ss)));
                }
            } else {
                for (int row=t;row<min(a.n,t+8*M);++row) {
                    const size_t start=size_t(row)*D;
                    float inv=read_scale<false,128>(a.mixed+start,a.rms_rows);
                    normalize_reader(a,start,tid,128,inv);
                }
            }
        }
        __syncthreads();
    }
}
template<int M>
cudaError_t independent_output(Output a,cudaStream_t stream) {
    const int work=a.n*(O/4);
    read_wo<<<(work+127)/128,128,0,stream>>>(a);
    if (auto e=cudaGetLastError();e!=cudaSuccess) return e;
    gdp_wo_wide_write_d4_dense<M,false><<<(a.n+8*M-1)/(8*M)*(OutTiles/4),128,0,stream>>>(a);
    return cudaGetLastError();
}
template<int M>
cudaError_t launch_output(Output a,cudaStream_t stream) {
    return batch_launch<gdp_wo_wide_write_d4_dense<M,true>,128,independent_output<2>>(
            a,(a.n+8*M-1)/(8*M)*(OutTiles/4),stream);
}
cudaError_t output(Output a,cudaStream_t stream) {
    if (a.rms_rows==1 || a.n<=16 || a.n>64)
        a.plan=KPlan(a.rms_rows!=1 && a.n<=16 ? 192:768);
    if (a.n>=4096) return launch_output<4>(a,stream);
    return launch_output<2>(a,stream);
}
} // namespace q4d
