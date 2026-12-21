// Local completion for disjoint value-row partitions of one recurrent head.
namespace local15 {
template<bool Pack>
__device__ __forceinline__ void set(float* dst,int i,float v) {
    int q=Pack ? ((i/32)*32+(i&7)*4+((i/8)&3)):i;
    dst[q]=v;
}
template<bool Pack>
__device__ __forceinline__ float dot(DecodeRow& z,const float* k) {
    if constexpr(!Pack) return z.dot(k);
    float x=0.f;
    #pragma unroll
    for(int i=0;i<4;++i) {
        float4 v=*reinterpret_cast<const float4*>(k+i*32+(threadIdx.x&7)*4);
        x=fmaf(z.z[i*4],v.x,x);
        x=fmaf(z.z[i*4+1],v.y,x);
        x=fmaf(z.z[i*4+2],v.z,x);
        x=fmaf(z.z[i*4+3],v.w,x);
    }
    return sum<8>(x);
}
template<bool Pack>
__device__ __forceinline__ void add(DecodeRow& z,const float* k,float d) {
    if constexpr (!Pack) z.add(k,d);
    else {
        #pragma unroll
        for(int i=0;i<4;++i) {
            float4 v=*reinterpret_cast<const float4*>(k+i*32+(threadIdx.x&7)*4);
            z.z[i*4]=fmaf(d,v.x,z.z[i*4]);
            z.z[i*4+1]=fmaf(d,v.y,z.z[i*4+1]);
            z.z[i*4+2]=fmaf(d,v.z,z.z[i*4+2]);
            z.z[i*4+3]=fmaf(d,v.w,z.z[i*4+3]);
        }
    }
}
template<int Parts,int Team,bool Packed,bool Tree>
__global__ void __launch_bounds__(Team,1) decode_local(Args a) {
    static_assert(Parts==2 || Parts==4);
    constexpr int Values=V/Parts,Active=Values*8;
    static_assert(Team>=Active && Team%32==0);
    __shared__ HeadInputs b;
    const int part=blockIdx.x%Parts,h=blockIdx.x/Parts%H,seq=blockIdx.x/(Parts*H);
    const int tid=threadIdx.x,warp=tid/32,lane=tid&31;
    const int v=part*Values+tid/8;
    if (a.use_pdl!=2) begin(a);
    Row row;
    if (!row.init(a,seq,8)) return;
    const int start=row.first,n=row.end-start;
    if (!tid) {
        b.ok=1;
        if constexpr(Tree) {
            if (row.slot!=HBM5_GDP_PAD) {
                if (!b.plan.prepare(a.parent_idx+start)) b.ok=0;
                for (int i=0;b.ok && i<8;++i) {
                    int d=a.write_slots[start+i];
                    if (d==HBM5_GDP_SKIP) continue;
                    if (unsigned(d)>=unsigned(a.slots) || d==row.slot ||
                        (i && a.write_slots[start+a.parent_idx[start+i]]==HBM5_GDP_SKIP)) b.ok=0;
                    for (int j=0;j<i;++j) if(a.write_slots[start+j]==d)b.ok=0;
                }
                if(!b.ok)error(a,HBM5_GDP_BAD_TREE);
            }
        }
    }
    if(tid<n) {
        if constexpr(Tree) b.dst[tid]=a.write_slots[start+tid];
        else b.dst[tid]=row.slot==HBM5_GDP_PAD?-1:row.dest(a,start+tid);
    }
    DecodeRow bank[Tree?4:1];
    if(tid<Active) bank[0].load(a,row.slot,h,v);
    for(int i=tid;i<3*PerHead;i+=Team)
        b.raw[i/PerHead][i%PerHead]=row.slot<0?BF(0.f):history(a,row.slot)[(i/PerHead)*C+channel(h,i%PerHead)];
    if(a.use_pdl==2)begin(a);
    __syncthreads();
    if(!b.ok || row.slot==HBM5_GDP_PAD) {
        if(tid<n*Values)output(a,start+tid/Values,h)[part*Values+tid%Values]=BF(0.f);
        return;
    }
    for(int i=tid;i<n*PerHead;i+=Team)
        b.raw[3+i/PerHead][i%PerHead]=input(a,start+i/PerHead)[channel(h,i%PerHead)];
    __syncthreads();
    // Each warp computes one normalized Q/K vector. Value columns are disjoint.
    #pragma unroll 1
    for(int z=warp;z<n*4;z+=Team/32) {
        int t=z/4,q=z&3;
        float x[4];local_conv<Tree>(a,b,t,h,q*K+lane*4,4,x);
        normalize4(x,q?1.f:scale_q);
        float* dst=q ? b.step[t].k[q-1] : b.step[t].q;
        #pragma unroll
        for(int i=0;i<4;++i)set<Packed>(dst,lane*4+i,x[i]);
    }
    for(int z=tid;z<n*R*(Values/4);z+=Team) {
        const int t=z/(R*(Values/4)),g=(z/(Values/4))%R,c=part*Values+(z%(Values/4))*4;
        float x[4];local_conv<Tree>(a,b,t,h,QK+g*V+c,4,x);
        #pragma unroll
        for(int i=0;i<4;++i)b.step[t].v[g][c+i]=x[i];
    }
    if(tid<4*n) {
        int t=tid/4,j=tid&3;
        if(j<R)b.step[t].beta[j]=sigmoid(float(logits(a,start+t)[H+h*R+j]));
        else b.step[t].alpha=expf(decay_log(a,start+t,h));
    }
    __syncthreads();
    if(tid<Active) {
        #pragma unroll 1
        for(int i=0;i<n;++i) {
            int dst=b.dst[i];
            if constexpr(Tree) {
                if(dst==HBM5_GDP_SKIP) {
                    if(!(tid&7))output(a,start+i,h)[v]=BF(0.f);
                    continue;
                }
            }
            Head& tile=b.step[i];
            DecodeRow current=bank[0];
            if constexpr(Tree) {
                const int src=b.plan.source[i];
                #pragma unroll
                for(int j=1;j<4;++j)if(src==j)current=bank[j];
            }
            current.scale(tile.alpha);
            #pragma unroll
            for(int j=0;j<R;++j) {
                float prior=dot<Packed>(current,tile.k[j]);
                add<Packed>(current,tile.k[j],(tile.v[j][v]-prior)*tile.beta[j]);
            }
            if(dst>=0)current.store(a,dst,h,v);
            if constexpr(Tree) {
                const int save=b.plan.save[i];
                #pragma unroll
                for(int j=0;j<4;++j)if(save==j)bank[j]=current;
            } else bank[0]=current;
            float val=dot<Packed>(current,tile.q);
            if(!(tid&7))output(a,start+i,h)[v]=__float2bfloat16_rn(val);
        }
    }
    // All old history reads in this head and all pre-gate BF16 pairs are now
    // visible to every participating block. No dependency on neighboring heads.
    cooperative_groups::this_cluster().sync();
    // Assign complete channels to one lane. Keep token stores chronological,
    // including write slots aliasing the source or an earlier destination.
    for(int c=part*Team+tid;c<PerHead;c+=Team*Parts) {
        int global=channel(h,c);
        #pragma unroll 1
        for(int i=0;i<n;++i) {
            int dst=b.dst[i];if(dst<0)continue;
            BF* p=history(a,dst)+global;
            p[0]=b.raw[tap<Tree>(b,i,1)][c];
            p[C]=b.raw[tap<Tree>(b,i,2)][c];
            p[2*C]=b.raw[3+i][c];
        }
    }
    const int t=part+warp*Parts;
    if(t<n && !(Tree && b.dst[t]==HBM5_GDP_SKIP)) {
        const BF* data=output(a,start+t,h)+lane;
        gate(a,start+t,h,float(data[0]),float(data[32]));
    }
}
template<int Parts,int Team,bool Packed,bool Tree>
inline cudaError_t run(const Args& a,cudaStream_t s) {
    cudaLaunchConfig_t cfg{};cfg.stream=s;cfg.gridDim=dim3(a.sequences*H*Parts);cfg.blockDim=dim3(Team);
    cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x=Parts;attr.val.clusterDim.y=attr.val.clusterDim.z=1;
    cfg.attrs=&attr;cfg.numAttrs=1;
    auto kernel=decode_local<Parts,Team,Packed,Tree>;
    return cudaLaunchKernelEx(&cfg,kernel,a);
}

} // namespace local15
inline cudaError_t clustered_or_original(Args a,cudaStream_t s) {
    using enum ClusterHead;
    const auto shape=cluster_route(a,true,std::getenv("HBM5_GDP_CLUSTER"));
    if (shape==none) return decode_launch(a,s,true);
    static thread_local int selected=-1,supported=0;
    int device=-1;
    if (auto e=cudaGetDevice(&device);e!=cudaSuccess) return e;
    if (device!=selected) {
        if (auto e=cudaDeviceGetAttribute(&supported,cudaDevAttrClusterLaunch,device);e!=cudaSuccess) return e;
        selected=device;
    }
    if (!supported) return decode_launch(a,s,true);
    if (shape==two) return local15::run<4,256,true,false>(a,s);
    if (shape==tree) return local15::run<4,512,false,true>(a,s);
    return local15::run<4,512,false,false>(a,s);
}
