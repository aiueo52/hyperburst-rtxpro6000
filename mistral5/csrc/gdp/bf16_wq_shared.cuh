#pragma once
// Cooperative tiled HMMA. Interleave two global->shared stages. Each stage
// holds one copy of a BF16 rectangle, irrespective of how many warps use it.
namespace reuse {
using namespace bcompact;

template<bool Squares,int Team=Threads>
__device__ __forceinline__ float tile_scale(const void* data,int rows,float* cols) {

    int tid=threadIdx.x, lanes=mean_lanes(rows);
    static_assert(Team==128 || Team==Threads);
    #pragma unroll
    for (int i=0;i<Threads;i+=Team) {
        int lane=tid+i;
        if (lane<lanes) {
            float sum=mean_segment<Squares>(data,lane,lanes);
            if (lanes>Threads)
                sum=__fadd_rn(sum,mean_segment<Squares>(data,lane+Threads,lanes));
            cols[lane]=sum;
        }
    }
    __syncthreads();
    for (int delta=min(lanes,Threads)/2;delta>=32;delta>>=1) {
        if (tid<delta) cols[tid]=__fadd_rn(cols[tid],cols[tid+delta]);
        __syncthreads();
    }
    float v=inverse_rms(warp_sum(cols[tid&31]));
    __syncthreads();
    return v;
}

template<bool Turbo,bool PackedX=false,int Team=Threads,bool D4X=false,bool DenseX=false>
__device__ __forceinline__ void tile_prep(const Input& a,int row,uint4* scratch) {
    constexpr int vectors=D/(4*Team);
    static_assert(vectors*4*Team==D);
    const int tid=threadIdx.x;
    const size_t base=size_t(row)*D;
    if (!(row&7) && !tid) a.tickets[row/8]=0;
    for (int pass=0;pass<(a.shortcut.read_logit ? 2 : 1);++pass) {
        const Hbm5WideRead r=pass ? a.shortcut : a.reader;
        float factor[3];
        #pragma unroll
        for (int i=0;i<3;++i) factor[i]=read_weight(r,i);
        float vals[vectors][4];
        auto* squares=reinterpret_cast<float4*>(scratch);
        #pragma unroll
        for (int v=0;v<vectors;++v) {
            int col=(v*Team+tid)*4;
            #pragma unroll
            for (int j=0;j<4;++j) {
                float x=0;
                #pragma unroll
                for (int i=0;i<3;++i)
                    x=fmaf(factor[i],f32(a.streams[base*3+i*D+col+j]),x);
                vals[v][j]=rounded(x);
            }
            squares[col/4]=make_float4(__fmul_rn(vals[v][0],vals[v][0]),__fmul_rn(vals[v][1],vals[v][1]),
                                        __fmul_rn(vals[v][2],vals[v][2]),__fmul_rn(vals[v][3],vals[v][3]));
        }
        __syncthreads();
        float inv=tile_scale<true,Team>(squares,a.rms_rows,reinterpret_cast<float*>(scratch)+D);
        #pragma unroll
        for (int v=0;v<vectors;++v) {
            int col=(v*Team+tid)*4;
            size_t idx=base+col;
            float x[4];
            #pragma unroll
            for (int j=0;j<4;++j) {
                x[j]=rounded(vals[v][j]*inv*f32(as_bf(r.norm)[col+j]));
                if (r.normed) as_bf(r.normed)[idx+j]=bf16(x[j]);
            }
            if (r.data) quant4(x[0],x[1],x[2],x[3],r.data,r.scale,idx);
            if (!pass) {
                if constexpr (DenseX) q4d::pack_x<D>(x,a.converted,a.n,row,col);
                else if constexpr (D4X) {
                    // Each warp loads the four K8 digits for its activation
                    // column with one aligned uint2. Raw BF16 remains intact
                    // for the gates, the exponent and the ordered reduction.
                    auto* dst=reinterpret_cast<uint16_t*>(a.converted)+base+(col&~31);
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        dst[4*((col+j)&7)+(col&31)/8]=d4::activation(__bfloat16_as_ushort(bf16(x[j])));
                } else if constexpr (PackedX) batch_fragment<Turbo,D>(x,a.converted,a.n,row,col);
                else if constexpr (Turbo) quant_pair(x,a.converted,a.n,idx);
            }
        }
        __syncthreads();
    }
}

template<int Team>
__device__ __forceinline__ void tile_pack(const Input& a,int t,int padded,uint4* scratch) {
    tile_prep<false,false,Team>(a,t,scratch);
    const auto* x=as_bf(a.reader.normed)+size_t(t)*D;
    auto* dst=reinterpret_cast<uint2*>(a.converted);
    #pragma unroll 2
    for(int i=threadIdx.x;i<D/4;i+=Team) {
        auto* p=x+(i>>2)*16+2*(i&3);
        uint2 v{pair_bf(p),pair_bf(p+8)};
        const int pos=(i>>2)*32+(i&3);
        dst[(t/8)*(D/16)*32+(t&7)*4+pos]=v;
        // Initialize unused MMA columns in scratch. The store and
        // selection masks suppress every padded column unconditionally.
        if (t+a.n<padded) {
            const int spare=t+a.n;
            dst[(spare/8)*(D/16)*32+(spare&7)*4+pos]={};
        }
    }
}


template<int G,int H,int Steps,int Team>
__device__ __forceinline__ void fetch(const Input& a,uint4* shared,int u,int v,int step) {
    // u in weight tiles of 16, v in activation tiles of 8.
    auto* w=reinterpret_cast<const uint4*>(a.qkv.w)+u*(D/16)*32+step*Steps*32;
    auto* x=reinterpret_cast<const uint4*>(a.converted)+v*(D/16)*16+step*Steps*16;
    constexpr int A=G*Steps*32,B=H*Steps*16;
    static_assert(A%Team==0 && B%Team==0);
    #pragma unroll
    for (int i=0;i<A;i+=Team) {
        const int z=i+threadIdx.x;
        __pipeline_memcpy_async(shared+z,w+(z/(Steps*32))*(D/16)*32+z%(Steps*32),16);
    }
    #pragma unroll
    for (int i=0;i<B;i+=Team) {
        const int z=i+threadIdx.x;
        __pipeline_memcpy_async(shared+A+z,x+(z/(Steps*16))*(D/16)*16+z%(Steps*16),16);
    }
    __pipeline_commit();
}

template<int G,int H,int Steps,int N,int M,int Segment,int Depth,bool Direct>
__device__ __forceinline__ void cta(Config cfg,int u,int v,uint4* shared) {
    constexpr int Size=(G*32+H*16)*Steps, inner=D/16/Steps;
    constexpr int Team=32*(G/N)*(H/M);
    static_assert(Segment%Steps==0 && (D/16)%Segment==0 && G%N==0 && H%M==0);
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int sub=(warp/(H/M))*N, panel=(warp%(H/M))*M;
    auto& a=cfg.d.a;
    float4 acc[N*M]={}, energy[N*M]={}, delta[N*M]={};
    static_assert(Depth>=2 && Depth<=4);
    #pragma unroll
    for(int j=0;j<Depth-1;++j)
        fetch<G,H,Steps,Team>(a,shared+j*Size,u,v,j);
    #pragma unroll 1
    for(int k=0;k<inner;++k) {
        // Wait for this stage on every thread. The CTA barrier also
        // completes all consumer reads before that stage can be reused.
        if constexpr(Depth==2)__pipeline_wait_prior(0);
        else if(k<=inner-(Depth-1))__pipeline_wait_prior(Depth-2);
        else __pipeline_wait_prior(0);
        __syncthreads();
        auto* cur=shared+(k%Depth)*Size;
        int lookahead=k+Depth-1;
        if(lookahead<inner)
            fetch<G,H,Steps,Team>(a,shared+(lookahead%Depth)*Size,u,v,lookahead);
        auto* b=reinterpret_cast<const uint2*>(cur+G*Steps*32);
        #pragma unroll
        for(int j=0;j<Steps;++j) {
            uint4 w[N];
            uint2 x[M];
            #pragma unroll
            for(int q=0;q<N;++q)w[q]=cur[((sub+q)*Steps+j)*32+lane];
            #pragma unroll
            for(int z=0;z<M;++z)x[z]=b[((panel+z)*Steps+j)*32+lane];
            #pragma unroll
            for(int q=0;q<N;++q) {
                #pragma unroll
                for(int z=0;z<M;++z) {
                    if constexpr (Direct)hpanel::mul(acc[q*M+z],w[q],x[z]);
                    else hpanel::mul(delta[q*M+z],w[q],x[z]);
                }
            }
        }
        if constexpr (!Direct) {
            if((k+1)%(Segment/Steps)==0) {
                #pragma unroll
                for(int i=0;i<M*N;++i) {
                    append(acc[i],energy[i],delta[i]);
                    delta[i]={};
                }
            }
        }
    }
    // The next job may overwrite either stage.
    __syncthreads();
    #pragma unroll
    for(int q=0;q<N;++q) {
        const int tile=u+sub+q;
        #pragma unroll
        for(int z=0;z<M;++z) {
            const int t8=v+panel+z;
            const int row=t8*8+2*(lane&3);
            const bool live=row<a.n;
            BF* dest=a.out+(live?row:0)*P+tile*16+lane/4;
            uint4 vote{};
            const int i=q*M+z;
            if constexpr (Direct) {
                if(live) {
                    dest[0]=bf16(acc[i].x);dest[P]=bf16(acc[i].y);
                    dest[8]=bf16(acc[i].z);dest[P+8]=bf16(acc[i].w);
                }
            } else {
                vote.x=emit(dest,live,acc[i].x,energy[i].x,cfg.scale);
                vote.y=emit(dest+P,live,acc[i].y,energy[i].y,cfg.scale);
                vote.z=emit(dest+8,live,acc[i].z,energy[i].z,cfg.scale);
                vote.w=emit(dest+8+P,live,acc[i].w,energy[i].w,cfg.scale);
                enqueue(a,tile,t8,vote,cfg.padded);
            }
            if(!lane)masks(a,cfg.padded)[tile*(cfg.padded/8)+t8]=vote;
        }
    }
}

template<int G,int H,int Steps,int N,int M,int Segment,int Depth,int Team>
__global__ void __launch_bounds__(Team,1) gdp_fused_in_proj_pack_reuse(Config cfg) {
    static_assert(Team==32*(G/N)*(H/M) && !(P%(16*G)) && !(K0%(16*G)) && !(V0%(16*G)));
    const auto& d=cfg.d;
    const auto& a=d.a;
    __shared__ uint4 cache[Depth*(G*32+H*16)*Steps];
    auto grid=cooperative_groups::this_grid();
    if (!(blockIdx.x|threadIdx.x)) *list(a,cfg.padded)=0;
    for(int row=blockIdx.x;row<a.n;row+=gridDim.x) {
        if constexpr (Depth==3 && G==4 && H==8 && Steps==4 && N==2 && M==2) {
            static_assert(sizeof(cache)>=(D+Threads)*sizeof(float) && sizeof(cache)<=49152);
            tile_pack<Team>(a,row,cfg.padded,cache);
        } else pack<Team>(a,row,cfg.padded);
    }
    grid.sync();
    if (a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    const int strips=cfg.padded/(H*8);
    for(int block=blockIdx.x;block<(P/(16*G))*strips;block+=gridDim.x) {
        const int u=(block/strips)*G, v=(block%strips)*H;
        if(d.alignment==16 && u>=K0/16 && u<V0/16)
            cta<G,H,Steps,N,M,Segment,Depth,true>(cfg,u,v,cache);
        else cta<G,H,Steps,N,M,Segment,Depth,false>(cfg,u,v,cache);
    }
    const int w=(blockIdx.x*Team+threadIdx.x)/32,step=gridDim.x*(Team/32);
    for(int j=w;j<(a.n/4)*Gates;j+=step)ordered_gate<4>(a,(j/Gates)*4,j%Gates);
    grid.sync();
    int count=int(*list(a,cfg.padded));
    if(count<=capacity(a,cfg.padded)) {
        for(int j=w;j<count;j+=step){
            int idx=list(a,cfg.padded)[1+j];
            float y=coordinate(a,d.alignment,idx/P,idx%P);
            if(!(threadIdx.x&31)) a.out[idx]=bf16(y);
        }
    } else {
        for(int j=w;j<(cfg.padded/8)*(P/16);j+=step)commit(d,j,cfg.padded);
    }
}

template<int G,int H,int Steps,int N,int M,int Segment,int Depth>
cudaError_t run(DecodeInput d,int margin,cudaStream_t s) {
    constexpr int Team=32*(G/N)*(H/M);
    static_assert(Team==128 || Team==256);
    int n=d.a.n,groups=(n+8*H-1)/(8*H),padded=groups*8*H;
    if(n<32 || n>256 || n%4 || padded>2*n || d.a.rms_rows!=1 || margin<=0 ||
        (d.alignment!=2 && d.alignment!=4 && d.alignment!=8 && d.alignment!=16) ||
        (d.alignment==16 && (d.a.plan.k.step!=D/16 || d.a.plan.k.half))) return cudaErrorInvalidValue;
    constexpr auto k=gdp_fused_in_proj_pack_reuse<G,H,Steps,N,M,Segment,Depth,Team>;
    return batch_launch<k,Team,bcompact::fallback>(Config{d,float(margin)*0x1p-24f,padded},groups*(P/(16*G)),s);
}
} // namespace reuse
