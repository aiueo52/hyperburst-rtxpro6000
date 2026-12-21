#pragma once
// Fused A2 decoder projection. The auxiliary reader is inside the one
// cooperative launch. It publishes both BF16 and the exact D4 input.
namespace teams {
using namespace q4dual;
__device__ __forceinline__ void emit(Input a,int row,int k,unsigned r) {
    const unsigned e=(r>>7)&255;
    const unsigned q=e?activation(r)*0x00010001u+0xe0000020u:0;
    const int i=activation_tuple_index(a.n,row/2,k/32,k&15)*4+((k&16)>>4)+2*(row&1);
    reinterpret_cast<unsigned*>(a.converted)[i]=q;
    a.converted[4*size_t(a.n)*D+i]=uint8_t(e?e:127);
}
template<int Team>
__device__ __forceinline__ float scale(const void* data,int rows) {
    __shared__ float cols[Threads];
    int tid=threadIdx.x, lanes=mean_lanes(rows);
    static_assert(Team==128 || Team==192 || Team==256 || Team==384);
    #pragma unroll
    for (int i=0;i<Threads;i+=Team) {
        int lane=tid+i;
        if (lane<Threads && lane<lanes) {
            float sum=mean_segment<true>(data,lane,lanes);
            if (lanes>Threads)
                sum=__fadd_rn(sum,mean_segment<true>(data,lane+Threads,lanes));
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

template<int Team,bool Direct>
__device__ __forceinline__ void read(const Input& a,int row,float4* squares) {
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
        float inv=scale<Team>(squares,a.rms_rows);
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
            if constexpr(Direct) if(!pass) {
                #pragma unroll
                for(int j=0;j<4;++j)
                    emit(a,row,col+j,__bfloat16_as_ushort(bf16(x[j])));
            }
        }
        __syncthreads();
    }
    if constexpr(!Direct) {
        const auto* x=as_bf(a.reader.normed)+row*D;
        #pragma unroll 4
        for(int k=tid;k<D;k+=Team)emit(a,row,k,__bfloat16_as_ushort(x[k]));
    }
}

template<int Workers,bool Early,bool Ahead>
__device__ __forceinline__ void task(Input a,int job,float4 (*partial)[8][32]) {
    constexpr int Warps=Workers*2;
    const int w=threadIdx.x/32,pair=w/2,u=w&1,lane=threadIdx.x&31;
    int groups=a.n/4;
    const int t=job%groups*4,col=job/groups*16;
    if(col>=P) {
        int gate=(job-groups*(P/16))*Warps+w;
        if(gate<groups*Gates)ordered_gate<4>(a,gate/Gates*4,gate%Gates);
        return;
    }
    auto* tags0=a.converted+size_t(a.n)*D*4;
    Operands p{q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,2,a.converted),tags0,nullptr};
    const bool key=col>=K0 && col<V0;
    const int span=key?8:16,count=key?12:6;
    const unsigned base=col/16*(D/32);
    float4 lo{},hi{};
    #pragma unroll 1
    for(int epoch=0;epoch<count;epoch+=Workers) {
        int segment=epoch+pair;
        if(Workers!=4 || segment<count) {
            float4 s[4]={};
            int first=span*segment;
            Encoded next{};
            if constexpr(Early)next=fields(p.l4,base+first);
            #pragma unroll 1
            for(int k=first;k<first+span;++k) {
                unsigned tile=base+k;
                auto* tail=p.l4.meta+tile*16;
                Encoded current{};
                if constexpr(Early) {
                    current=next;
                    if(k+1<first+span)next=fields(p.l4,tile+1);
                } else current=fields(p.l4,tile);
                uint4 vectors[2];unsigned tags[2];
                if constexpr(Ahead) {
                    #pragma unroll
                    for(int i=0;i<2;++i) {
                        int j=activation_tuple_index(a.n,t/2+i,k,u*8+lane/4);
                        vectors[i]=reinterpret_cast<const uint4*>(p.codes)[j];
                        tags[i]=reinterpret_cast<const unsigned*>(p.exponents)[j];
                    }
                }
                auto frag=unpack(current,u);
                auto scales0=scales(frag,tail,u);
                #pragma unroll
                for(int i=0;i<2;++i) {
                    if constexpr(!Ahead) {
                        int j=activation_tuple_index(a.n,t/2+i,k,u*8+lane/4);
                        vectors[i]=reinterpret_cast<const uint4*>(p.codes)[j];
                        tags[i]=reinterpret_cast<const unsigned*>(p.exponents)[j];
                    }
                    const uint4 v=vectors[i];
                    const unsigned e=tags[i];
                    auto l=selected<0>(frag.a,v.x,e),m=selected<1>(frag.b,v.y,e);
                    auto n=selected<2>(frag.a,v.z,e),o=selected<3>(frag.b,v.w,e);
                    append<true>(s[2*i],l,scales0.a);append<true>(s[2*i],m,scales0.b);
                    append<true>(s[2*i+1],n,scales0.a);append<true>(s[2*i+1],o,scales0.b);
                }
            }
            #pragma unroll
            for(int r=0;r<4;++r)partial[pair][r*2+u][lane]=s[r];
        }
        __syncthreads();
        if(w<4) {
            #pragma unroll
            for(int i=0;i<Workers;++i) {
                if(Workers!=4 || epoch+i<count) {
                    mx_append(lo,partial[i][w*2][lane]);
                    mx_append(hi,partial[i][w*2+1][lane]);
                }
            }
        }
        __syncthreads();
    }
    if(w<4) {
        float2 y=q4::two_finish(lo,hi,true);
        if(!(lane&3)) {
            BF* dst=a.out+(t+w)*P+col+lane/4;
            dst[0]=bf16(y.x);dst[8]=bf16(y.y);
        }
    }
}
template<int Workers,bool Early,bool Direct>
__global__ void __launch_bounds__(Workers*64) gdp_fused_in_proj_pack_teams(Input a) {
    static_assert(Workers==2 || Workers==3 || Workers==4 || Workers==6);
    constexpr int Warps=Workers*2;
    // Until the grid barrier, one CTA owns the RMS squares for one row.
    // After the barrier every CTA owns its independent K-segment subtotal.
    __shared__ float4 stage[Workers<3?D/4:Workers*8*32];
    for(int row=blockIdx.x;row<a.n;row+=gridDim.x)
        read<Workers*64,Direct>(a,row,stage);
    cooperative_groups::this_grid().sync();
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    int tasks=(a.n/4)*(P/16+Gates/Warps);
    for(int job=blockIdx.x;job<tasks;job+=gridDim.x)
        task<Workers,Early,true>(a,job,reinterpret_cast<float4 (*)[8][32]>(stage));
}
inline cudaError_t ordinary(Input a,cudaStream_t s) {
    if (a.n==4) return q4dual::input<4,ActivationLayout::Expanded>(a,2,s);
    if (a.n==8) return q4dual::input<8,ActivationLayout::Expanded,1,true>(a,2,s);
    if (a.n==16) return q4dual::input<8,ActivationLayout::Mixed>(a,2,s);
    return q4dual::input<8,ActivationLayout::Expanded>(a,2,s);
}
template<int Workers,bool Early,bool Direct>
cudaError_t run(Input a,cudaStream_t s) {
    constexpr auto kernel=gdp_fused_in_proj_pack_teams<Workers,Early,Direct>;
    static_assert(Gates%(Workers*2)==0);
    const int jobs=(a.n/4)*(P/16+Gates/(Workers*2));
    if(a.n<4 || a.n>28 || (a.n&3))return cudaErrorInvalidValue;
    return batch_launch<kernel,Workers*64,ordinary>(a,jobs,s);
}
} // namespace teams
