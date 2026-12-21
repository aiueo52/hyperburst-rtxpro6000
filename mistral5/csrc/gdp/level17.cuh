#pragma once
// Four groups advance independent siblings of an eight-node tree.
// A single-child chain keeps its 16 FP32 values in the same registers.
namespace wave17 {
constexpr int Parts=4,Team=512,Workers=4,Group=Team/Workers,Values=V/Parts;
static_assert(Group==8*Values && K==128 && R==3 && H==24);
struct alignas(16) Step {
    float q[K], k[R][K], v[R][Values];
    float alpha,beta[R];
};
struct alignas(16) Batch {
    // The pre-convolution window retires before any fork is published.
    // Three parents with live children already consume six of eight
    // nodes. Four such parents at one depth would also require a root.
    union {
        BF raw[11][PerHead];
        float4 fork[3][4][Group];
    };
    Step step[8];
    BF coeff[QK+R*Values][4];
    int cmd[8][Workers],taps[8][3],dst[8],ok,waves,reuse;
    uint16_t gated[8][Values];
};
static_assert(sizeof(Batch)+1024<48*1024);
constexpr unsigned Mask=0xffffffffu;
__device__ __forceinline__ int peer(int value,int lane) {
    return __shfl_sync(Mask,value,max(lane,0),8);
}
// A warp computes each node's depth, oldest-first four-tap window
// and group. Place non-leaf parents first within a level. If a level
// has over four nodes, process the excess leaves in an earlier wave.
__device__ __forceinline__ void schedule(Batch& b,const Args& a,int slot) {
    int tid=threadIdx.x,i=tid&7;
    int p=a.parent_idx[i],dst=a.write_slots[i];
    bool real=dst!=HBM5_GDP_SKIP;
    bool invalid=i ? unsigned(p)>=unsigned(i) : p!=-1;
    int parent=invalid ? -1:p;
    int pdst=peer(dst,parent);
    unsigned same=__match_any_sync(Mask,dst)&255u;
    if(real)invalid|=unsigned(dst)>=unsigned(a.slots) || dst==slot ||
                     __popc(same)!=1 || (i && pdst==HBM5_GDP_SKIP);
    if(__any_sync(Mask,invalid)) {
        if(!tid) {b.ok=0;error(a,HBM5_GDP_BAD_TREE);}
        return;
    }
    int grand=peer(parent,parent),great=peer(parent,grand);
    int d=parent>=0,next=parent;
    #pragma unroll
    for(int k=0;k<3;++k) {
        d+=peer(d,next);
        next=peer(next,next);
    }
    unsigned active=__ballot_sync(Mask,real)&255u;
    unsigned parents=__reduce_or_sync(Mask,real && i ? 1u<<unsigned(max(parent,0)):0u);
    unsigned peers=__match_any_sync(Mask,d)&active;
    unsigned before=(1u<<i)-1;
    const int width=__popc(peers);
    int rank=__popc(peers&parents&before);
    if(!(parents&(1u<<i)))rank=__popc(peers&parents)+__popc(peers&~parents&before);
    int source=peer(rank,parent);
    int wide=__reduce_max_sync(Mask,width>4?d+1:0);
    int wave=d+(wide && d+1>=wide)-(rank>=4);
    bool exchange=real && i && (width>4 || source!=rank);
    unsigned publish=__reduce_or_sync(Mask,exchange ? 1u<<unsigned(max(parent,0)):0u);
    // Up to three publishing parents can each own a private bank for
    // the whole tree. More publishers recycle banks only after a full
    // read barrier. The parent remains in registers for local successors.
    int reuse=__popc(publish)>3;
    int writer=reuse?rank:__popc(publish&before);
    int reader=peer(writer,parent);
    int waves=__reduce_max_sync(Mask,real?wave+1:0);
    b.cmd[tid/4][tid%4]=0;
    __syncwarp();
    if(!tid) {b.ok=1;b.waves=waves;b.reuse=reuse;}
    if(tid<8) {
        b.taps[i][2]=parent+3;
        b.taps[i][1]=i?grand+3:1;
        b.taps[i][0]=!i?0:grand<0?1:great+3;
        b.dst[i]=dst;
        if(real)b.cmd[wave][rank&3]=(i+1)|((reader&3)<<4)|(int(exchange)<<6)|
                                   (int((publish>>i)&1)<<7)|((writer&3)<<8);
    }
}
__device__ __forceinline__ void conv(Batch& b,int i,int c,int filter,float (&v)[4]) {
    const int x=b.taps[i][0],y=b.taps[i][1],z=b.taps[i][2];
    #pragma unroll
    for(int j=0;j<4;++j)
        v[j]=conv4(b.coeff[filter+j],b.raw[x][c+j],b.raw[y][c+j],b.raw[z][c+j],b.raw[i+3][c+j]);
}
// Gate reader and reduction order strictly follow detail.cuh::gate.
// The final value is rounded to BF16 before multiplication by SiLU.
struct Channel {
    float sx,sy,wx,wy;
    __device__ __forceinline__ void load(const Args& a,int t,int h,int lane) {
        const BF* g=input(a,t)+G0+h*V+lane;
        const BF* w=static_cast<const BF*>(a.o_norm)+h*V+lane;
        float u=float(g[0]),v=float(g[32]);
        sx=__fdiv_rn(u,1.f+expf(-u));
        sy=__fdiv_rn(v,1.f+expf(-v));
        wx=float(w[0]);wy=float(w[32]);
    }
    __device__ __forceinline__ void store(const Args& a,int t,int h,int lane,float x,float y) const {
        x*=sx;y*=sy;
        const float ss=__fadd_rn(__fmul_rn(x,x),__fmul_rn(y,y));
        const float inv=rsqrtf(sum<32>(ss)/float(V)+1.e-5f);
        BF* dst=output(a,t,h)+lane;
        dst[0]=__float2bfloat16_rn(x*inv*wx);
        dst[32]=__float2bfloat16_rn(y*inv*wy);
    }
};
template<int Policy>
__global__ void __launch_bounds__(Team,1) decode_level(Args a) {
    constexpr bool Early=(Policy!=0),Remote=(Policy==2),Packed=(Policy==3);
    __shared__ Batch b;
    const int part=blockIdx.x%Parts,h=blockIdx.x/Parts,tid=threadIdx.x;
    const int worker=tid/Group,local=tid%Group,warp=tid/32,lane=tid&31;
    const int v=part*Values+local/8;
    Row row;
    if(!row.init(a,0,8))return;
    DecodeRow current{};
    if(row.slot!=HBM5_GDP_PAD) {
        if(warp==0)schedule(b,a,row.slot);
        if(!worker)current.load(a,row.slot,h,v);
        for(int c=tid;c<PerHead;c+=Team) {
            const int global=channel(h,c);
            if(c<QK+R*Values) {
                int ix=c<QK?c:QK+(c-QK)/Values*V+part*Values+(c-QK)%Values;
                int filter=channel(h,ix);
                #pragma unroll
                for(int k=0;k<4;++k)b.coeff[c][k]=static_cast<const BF*>(a.conv)[4*filter+k];
            }
            #pragma unroll
            for(int k=0;k<3;++k)b.raw[k][c]=row.slot<0?BF(0.f):history(a,row.slot)[k*C+global];
        }
    }
    // Explicit graph PDL only. Every QKV or gate read follows acquire.
    begin(a);
    __syncthreads();
    if(row.slot==HBM5_GDP_PAD || !b.ok || !b.waves) {
        if(tid<8*Values)output(a,tid/Values,h)[part*Values+tid%Values]=BF(0.f);
        return;
    }
    for(int i=tid;i<8*PerHead;i+=Team)
        b.raw[3+i/PerHead][i%PerHead]=input(a,i/PerHead)[channel(h,i%PerHead)];
    __syncthreads();
    #pragma unroll 1
    for(int z=warp;z<32;z+=Team/32) {
        int t=z/4,q=z&3;
        if(b.dst[t]==HBM5_GDP_SKIP)continue;
        float x[4];conv(b,t,q*K+lane*4,q*K+lane*4,x);
        normalize4(x,q?1.f:scale_q);
        float* dest=q?b.step[t].k[q-1]:b.step[t].q;
        #pragma unroll
        for(int i=0;i<4;++i)local15::set<Packed>(dest,lane*4+i,x[i]);
    }
    if(tid<8*R*(Values/4)) {
        int t=tid/(R*(Values/4)),j=tid/(Values/4)%R,c=(tid%(Values/4))*4;
        if(b.dst[t]!=HBM5_GDP_SKIP) {
            float x[4];conv(b,t,QK+j*V+part*Values+c,QK+j*Values+c,x);
            #pragma unroll
            for(int i=0;i<4;++i)b.step[t].v[j][c+i]=x[i];
        }
    }
    if(tid<32) {
        int t=tid/4,j=tid&3;
        if(b.dst[t]!=HBM5_GDP_SKIP) {
            if(j<R)b.step[t].beta[j]=sigmoid(float(logits(a,t)[H+h*R+j]));
            else b.step[t].alpha=expf(decay_log(a,t,h));
        }
    }
    if(tid<8*Values && b.dst[tid/Values]==HBM5_GDP_SKIP)
        output(a,tid/Values,h)[part*Values+tid%Values]=BF(0.f);
    int gate_row=part+warp*Parts;
    bool valid=gate_row<8 && b.dst[gate_row]!=HBM5_GDP_SKIP;
    Channel ch{};
    if constexpr(Early) if(valid)ch.load(a,gate_row,h,lane);
    // Valid tree destinations are unique and never overlap the prefix.
    // This lets each block publish its own channels before recurrence.
    if(tid<PerHead/Parts) {
        int c=part*(PerHead/Parts)+tid,global=channel(h,c);
        #pragma unroll 1
        for(int i=0;i<8;++i) {
            int dst=b.dst[i];
            if(dst<0)continue;
            BF* p=history(a,dst)+global;
            p[0]=b.raw[b.taps[i][1]][c];
            p[C]=b.raw[b.taps[i][2]][c];
            p[2*C]=b.raw[3+i][c];
        }
    }
    __syncthreads();
    #pragma unroll 1
    for(int wave=0;wave<b.waves;++wave) {
        int cmd=b.cmd[wave][worker];
        if(cmd&64) {
            int source=(cmd>>4)&3;
            #pragma unroll
            for(int j=0;j<4;++j) {
                float4 u=b.fork[source][j][local];
                current.z[4*j]=u.x;current.z[4*j+1]=u.y;
                current.z[4*j+2]=u.z;current.z[4*j+3]=u.w;
            }
        }
        // Pending parent reads must all complete before the next
        // generation reuses a fork slot, including split leaf waves.
        if(b.reuse)__syncthreads();
        if(cmd) {
            int t=(cmd&15)-1;
            const auto& step=b.step[t];
            current.scale(step.alpha);
            #pragma unroll
            for(int j=0;j<R;++j) {
                float prior=local15::dot<Packed>(current,step.k[j]);
                local15::add<Packed>(current,step.k[j],(step.v[j][local/8]-prior)*step.beta[j]);
            }
            current.store(a,b.dst[t],h,v);
            if(cmd&128) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    b.fork[(cmd>>8)&3][j][local]=make_float4(current.z[4*j],current.z[4*j+1],
                                                         current.z[4*j+2],current.z[4*j+3]);
            }
            float value=local15::dot<Packed>(current,step.q);
            if(!(tid&7)) {
                BF x=__float2bfloat16_rn(value);
                if constexpr(Remote)b.gated[t][local/8]=__bfloat16_as_ushort(x);
                else output(a,t,h)[v]=x;
            }
        }
        __syncthreads();
    }
    auto group=cooperative_groups::this_cluster();
    group.sync();
    float x=0.f,y=0.f;
    if(valid) {
        if constexpr(Remote) {
            // Four consecutive blocks share a head. Match the exact
            // 0:32 pairing in gate(). All readers finish before exit.
            uint16_t* p=b.gated[gate_row]+(lane&15);
            x=float(__ushort_as_bfloat16(*group.map_shared_rank(p,lane/16)));
            y=float(__ushort_as_bfloat16(*group.map_shared_rank(p,lane/16+2)));
        } else {
            const BF* ptr=output(a,gate_row,h)+lane;
            x=float(ptr[0]);y=float(ptr[32]);
        }
    }
    if constexpr(Remote)group.sync();
    if(valid) {
        if constexpr(Early) ch.store(a,gate_row,h,lane,x,y);
        else gate(a,gate_row,h,x,y);
    }
}
template<int Policy>
inline cudaError_t run(const Args& a,cudaStream_t s) {
    cudaLaunchConfig_t cfg{};cfg.stream=s;cfg.gridDim=dim3(H*Parts);cfg.blockDim=dim3(Team);
    cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x=Parts;attr.val.clusterDim.y=attr.val.clusterDim.z=1;
    cfg.attrs=&attr;cfg.numAttrs=1;
    return cudaLaunchKernelEx(&cfg,decode_level<Policy>,a);
}
} // namespace wave17
