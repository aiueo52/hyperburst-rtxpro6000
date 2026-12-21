#pragma once
// One cluster per sequence and head. Each CTA advances sixteen value rows
// for up to eight same-depth siblings, reusing the exact FP32 parent.
namespace wave_wide {
constexpr int Parts=4,Team=1024,Workers=8,Group=Team/Workers,Values=V/Parts;
static_assert(Group==8*Values && K==128 && R==3 && H==24);
struct alignas(16) Step {
    float q[K], k[R][K], v[R][Values];
    float alpha,beta[R];
};
struct alignas(16) Batch {
    struct Inputs { BF raw[19][PerHead]; BF coeff[QK+R*Values][4]; };
    union {
        Inputs inputs;
        // Every non-root nonleaf in one level needs one additional child.
        // Seven such parents plus their children and root fit in 16 rows.
        float4 fork[7][4][Group];
    };
    Step step[16];
    int cmd[16][Workers],taps[16][3],dst[16],ok,waves;
};
static_assert(sizeof(Batch)<96*1024);
constexpr unsigned Mask=0xffffffffu;
__device__ __forceinline__ int peer(int x,int lane) {
    return __shfl_sync(Mask,x,max(lane,0),16);
}
__device__ __forceinline__ void schedule(Batch& b,const Args& a,const Row& row) {
    int tid=threadIdx.x,i=tid&15;
    int p=a.parent_idx[row.first+i],dst=a.write_slots[row.first+i];
    bool real=dst!=HBM5_GDP_SKIP;
    bool invalid=i ? unsigned(p)>=unsigned(i) : p!=-1;
    int parent=invalid ? -1:p;
    int pdst=peer(dst,parent);
    unsigned same=__match_any_sync(Mask,dst)&65535u;
    if(real)invalid|=unsigned(dst)>=unsigned(a.slots) || dst==row.slot ||
                     __popc(same)!=1 || (i && pdst==HBM5_GDP_SKIP);
    if(__any_sync(Mask,invalid)) {
        if(!tid) {b.ok=0;error(a,HBM5_GDP_BAD_TREE);}
        return;
    }
    int grand=peer(parent,parent),great=peer(parent,grand);
    int d=parent>=0,next=parent;
    #pragma unroll
    for(int k=0;k<4;++k) {
        d+=peer(d,next);
        next=peer(next,next);
    }
    unsigned active=__ballot_sync(Mask,real)&65535u;
    unsigned parents=__reduce_or_sync(Mask,real && i ? 1u<<unsigned(max(parent,0)):0u);
    unsigned peers=__match_any_sync(Mask,d)&active;
    unsigned before=(1u<<i)-1;
    const int width=__popc(peers);
    int rank=__popc(peers&parents&before);
    if(!(parents&(1u<<i)))rank=__popc(peers&parents)+__popc(peers&~parents&before);
    int source=peer(rank,parent);
    // At most one level can exceed eight rows. Run its excess leaves
    // first, then its parents. Reload all states at that split level.
    int wide=__reduce_max_sync(Mask,width>8?d+1:0);
    int wave=d+(wide && d+1>=wide)-(rank>=8);
    bool exchange=real && i && (width>8 || source!=rank);
    unsigned publish=__reduce_or_sync(Mask,exchange ? 1u<<unsigned(max(parent,0)):0u);
    int waves=__reduce_max_sync(Mask,real?wave+1:0);
    #pragma unroll
    for(int j=tid;j<16*Workers;j+=32)b.cmd[j/Workers][j%Workers]=0;
    __syncwarp();
    if(!tid) {b.ok=1;b.waves=waves;}
    if(tid<16) {
        b.taps[i][2]=parent+3;
        b.taps[i][1]=i?grand+3:1;
        b.taps[i][0]=!i?0:grand<0?1:great+3;
        b.dst[i]=dst;
        if(real)b.cmd[wave][rank&7]=(i+1)|((source&7)<<5)|(int(exchange)<<8)|
                                    (int((publish>>i)&1)<<9);
    }
}
__device__ __forceinline__ void conv(Batch& b,int i,int c,int filter,float (&v)[4]) {
    const int x=b.taps[i][0],y=b.taps[i][1],z=b.taps[i][2];
    #pragma unroll
    for(int j=0;j<4;++j)
        v[j]=conv4(b.inputs.coeff[filter+j],b.inputs.raw[x][c+j],b.inputs.raw[y][c+j],b.inputs.raw[z][c+j],b.inputs.raw[i+3][c+j]);
}
__global__ void __launch_bounds__(Team,1) decode_wide(Args a) {
    constexpr bool Packed=true;
    extern __shared__ __align__(16) unsigned char wide_storage[];
    Batch& b=*reinterpret_cast<Batch*>(wide_storage);
    const int part=blockIdx.x%Parts,h=(blockIdx.x/Parts)%H,tid=threadIdx.x;
    const int worker=tid/Group,local=tid%Group,warp=tid/32,lane=tid&31;
    const int v=part*Values+local/8;
    Row row;
    if(!row.init(a,blockIdx.x/(Parts*H),16))return;
    DecodeRow current{};
    if(row.slot!=HBM5_GDP_PAD) {
        if(warp==0)schedule(b,a,row);
        for(int c=tid;c<PerHead;c+=Team) {
            const int global=channel(h,c);
            if(c<QK+R*Values) {
                int ix=c<QK?c:QK+(c-QK)/Values*V+part*Values+(c-QK)%Values;
                int filter=channel(h,ix);
                #pragma unroll
                for(int k=0;k<4;++k)b.inputs.coeff[c][k]=static_cast<const BF*>(a.conv)[4*filter+k];
            }
            #pragma unroll
            for(int k=0;k<3;++k)b.inputs.raw[k][c]=row.slot<0?BF(0.f):history(a,row.slot)[k*C+global];
        }
    }
    // Explicit graph PDL only. Every QKV or gate read follows acquire.
    begin(a);
    __syncthreads();
    if(row.slot==HBM5_GDP_PAD || !b.ok || !b.waves) {
        if(tid<16*Values)output(a,row.first+tid/Values,h)[part*Values+tid%Values]=BF(0.f);
        return;
    }
    for(int i=tid;i<16*PerHead;i+=Team)
        b.inputs.raw[3+i/PerHead][i%PerHead]=input(a,row.first+i/PerHead)[channel(h,i%PerHead)];
    __syncthreads();
    #pragma unroll 1
    for(int z=warp;z<64;z+=Team/32) {
        int t=z/4,q=z&3;
        if(b.dst[t]==HBM5_GDP_SKIP)continue;
        float x[4];conv(b,t,q*K+lane*4,q*K+lane*4,x);
        normalize4(x,q?1.f:scale_q);
        float* dest=q?b.step[t].k[q-1]:b.step[t].q;
        #pragma unroll
        for(int i=0;i<4;++i)local15::set<Packed>(dest,lane*4+i,x[i]);
    }
    if(tid<16*R*(Values/4)) {
        int t=tid/(R*(Values/4)),j=tid/(Values/4)%R,c=(tid%(Values/4))*4;
        if(b.dst[t]!=HBM5_GDP_SKIP) {
            float x[4];conv(b,t,QK+j*V+part*Values+c,QK+j*Values+c,x);
            #pragma unroll
            for(int i=0;i<4;++i)b.step[t].v[j][c+i]=x[i];
        }
    }
    if(tid<64) {
        int t=tid/4,j=tid&3;
        if(b.dst[t]!=HBM5_GDP_SKIP) {
            if(j<R)b.step[t].beta[j]=sigmoid(float(logits(a,row.first+t)[H+h*R+j]));
            else b.step[t].alpha=expf(decay_log(a,row.first+t,h));
        }
    }
    if(tid<16*Values && b.dst[tid/Values]==HBM5_GDP_SKIP)
        output(a,row.first+tid/Values,h)[part*Values+tid%Values]=BF(0.f);
    // Valid tree destinations are unique and never overlap the prefix.
    // This lets each block publish its own channels before recurrence.
    if(tid<PerHead/Parts) {
        int c=part*(PerHead/Parts)+tid,global=channel(h,c);
        #pragma unroll 1
        for(int i=0;i<16;++i) {
            int dst=b.dst[i];
            if(dst<0)continue;
            BF* p=history(a,dst)+global;
            p[0]=b.inputs.raw[b.taps[i][1]][c];
            p[C]=b.inputs.raw[b.taps[i][2]][c];
            p[2*C]=b.inputs.raw[3+i][c];
        }
    }
    __syncthreads();
    if(!worker)current.load(a,row.slot,h,v);
    #pragma unroll 1
    for(int wave=0;wave<b.waves;++wave) {
        int cmd=b.cmd[wave][worker];
        if(cmd&256) {
            int source=(cmd>>5)&7;
            #pragma unroll
            for(int j=0;j<4;++j) {
                float4 u=b.fork[source][j][local];
                current.z[4*j]=u.x;current.z[4*j+1]=u.y;
                current.z[4*j+2]=u.z;current.z[4*j+3]=u.w;
            }
        }
        // Pending parent reads must all complete before the next
        // generation reuses a fork slot, including split leaf waves.
        __syncthreads();
        if(cmd) {
            int t=(cmd&31)-1;
            const auto& step=b.step[t];
            current.scale(step.alpha);
            #pragma unroll 1
            for(int j=0;j<R;++j) {
                float prior=local15::dot<Packed>(current,step.k[j]);
                local15::add<Packed>(current,step.k[j],(step.v[j][local/8]-prior)*step.beta[j]);
            }
            current.store(a,b.dst[t],h,v);
            if(cmd&512) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    b.fork[worker][j][local]=make_float4(current.z[4*j],current.z[4*j+1],
                                                         current.z[4*j+2],current.z[4*j+3]);
            }
            float value=local15::dot<Packed>(current,step.q);
            if(!(tid&7)) {
                BF x=__float2bfloat16_rn(value);
                output(a,row.first+t,h)[v]=x;
            }
        }
        __syncthreads();
    }
    cooperative_groups::this_cluster().sync();
    int gate_row=part+warp*Parts;
    bool valid=gate_row<16 && b.dst[gate_row]!=HBM5_GDP_SKIP;
    wave17::Channel ch{};
    if(valid)ch.load(a,row.first+gate_row,h,lane);
    if (valid) {
        const int t=row.first+gate_row;
        const BF* ptr=output(a,t,h)+lane;
        ch.store(a,t,h,lane,float(ptr[0]),float(ptr[32]));
    }
}

inline cudaError_t run(const Args& a,cudaStream_t stream) {
    auto fn=decode_wide;
    if (auto e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Batch));e!=cudaSuccess)
        return e;
    cudaLaunchConfig_t cfg{};
    cfg.stream=stream;
    cfg.gridDim=dim3(a.sequences*H*Parts);
    cfg.blockDim=dim3(Team);
    cfg.dynamicSmemBytes=sizeof(Batch);
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim={Parts,1,1};
    cfg.attrs=&attr;
    cfg.numAttrs=1;
    return cudaLaunchKernelEx(&cfg,fn,a);
}
} // namespace wave_wide
