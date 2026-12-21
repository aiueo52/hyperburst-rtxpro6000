#pragma once
namespace live_wo {
// Match the direct 512-lane RMS tree. The last publisher for each row
// reads each BF16 vector once, retains it in registers during reduction,
// and performs one coalesced store per four normalized channels.
__device__ __forceinline__ float sq(float x){return __fmul_rn(x,x);}
__device__ __forceinline__ float segment(RmsVec4 x,RmsVec4 y,RmsVec4 z) {
    float p[4],q[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        p[i]=__fadd_rn(sq(f32(x.x[i])),sq(f32(z.x[i])));
        q[i]=sq(f32(y.x[i]));
    }
    return __fadd_rn(channel_total(make_float4(p[0],p[1],p[2],p[3])),
                     channel_total(make_float4(q[0],q[1],q[2],q[3])));
}
template<int Team,int Rows,int Blocks>
__device__ __forceinline__ void finish(Output a,int t) {
    constexpr int Active=Team==384?256:Team,Group=Active/Rows;
    static_assert((Group==64||Group==128||Group==256)&&Blocks>0&&Blocks<256);
    if(!a.next.read_logit)return;
    __shared__ int last;
    const int tid=threadIdx.x;
    __syncthreads();
    if(!tid) {
        unsigned shift=8*((t&7)/Rows);
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> ticket(a.tickets[t/8]);
        unsigned seen=ticket.fetch_add(1u<<shift,cuda::memory_order_acq_rel);
        last=((seen>>shift)&255u)==Blocks-1;
    }
    __syncthreads();
    if(!last)return;
    constexpr int Parts=256/Group;
    int row=t+tid/Group,lane=tid%Group;
    RmsVec4 input[3*Parts];
    __shared__ float partial[Active];
    if(tid<Active) {
        auto* src=reinterpret_cast<const RmsVec4*>(a.mixed+row*D);
        #pragma unroll
        for(int j=0;j<3*Parts;++j)input[j]=src[lane+j*Group];
        float term[Parts];
        #pragma unroll
        for(int p=0;p<Parts;++p)term[p]=segment(input[p],input[p+Parts],input[p+2*Parts]);
        float ss;
        if constexpr(Parts==1)ss=term[0];
        if constexpr(Parts==2)ss=__fadd_rn(term[0],term[1]);
        if constexpr(Parts==4)ss=__fadd_rn(__fadd_rn(term[0],term[2]),__fadd_rn(term[1],term[3]));
        partial[tid]=ss;
    }
    __syncthreads();
    if(tid>=Active)return;
    auto* base=partial+tid/Group*Group+(lane&31);
    float z[Group/32];
    #pragma unroll
    for(int i=0;i<Group/32;++i)z[i]=base[32*i];
    if constexpr(Group==256) {
        #pragma unroll
        for(int i=0;i<4;++i)z[i]=__fadd_rn(z[i],z[i+4]);
    }
    float ss;
    if constexpr(Group==64)ss=__fadd_rn(z[0],z[1]);
    else ss=__fadd_rn(__fadd_rn(z[0],z[2]),__fadd_rn(z[1],z[3]));
    const float inv=inverse_rms(warp_sum(ss));
    #pragma unroll
    for(int j=0;j<3*Parts;++j) {
        int col=lane+j*Group,idx=row*(D/4)+col;
        RmsVec4 x=input[j],g=reinterpret_cast<const RmsVec4*>(a.next.norm)[col],b;
        float v[4];
        #pragma unroll
        for(int i=0;i<4;++i) {
            b.x[i]=bf16(f32(x.x[i])*inv*f32(g.x[i]));v[i]=f32(b.x[i]);
        }
        if(a.next.normed)reinterpret_cast<RmsVec4*>(a.next.normed)[idx]=b;
        if(a.next.data)quant4(v[0],v[1],v[2],v[3],a.next.data,a.next.scale,idx*4);
    }
}
template<int Rows,bool Half,int Columns,bool Cache>
__global__ void __launch_bounds__((Half?128:256)*Columns,1)
gdp_wo_wide_write_tiled(Output a,int align) {
    constexpr int Threads=Half?128:256,Team=Threads*Columns,Blocks=OutTiles/Columns;
    int id=threadIdx.x,lane=id&31,part=id/Threads,warp=id%Threads/32;
    int t=blockIdx.x/Blocks*Rows,tile=blockIdx.x%Blocks*Columns+part;
    __shared__ WideFactors f;
    __shared__ float result[Columns][Rows][16];
    writers::load_factors(a,f);
    auto v=narrow<Rows,O,Half>(a.wo.w,a.x,align,a.n,t,tile,warp);
    int r=Half?lane&15:lane;
    if(r<Rows) {
        int c=Half?warp*2+lane/16:warp;
        result[part][r][c]=v.x;result[part][r][c+8]=v.y;
    }
    __syncthreads();
    if(id%Threads<Rows*16) {
        int row=id%Threads/16;
        write_streams(a,f,t+row,tile*16+(id&15),result[part][row][id&15]);
    }
    if constexpr(Cache)finish<Team,Rows,Blocks>(a,t);
    else writers::finish<Team,Rows,Blocks>(a,t);
}
template<int Rows>
__global__ void __launch_bounds__(384,1) gdp_wo_wide_write_segments(Output a) {
    int tid=threadIdx.x,t=blockIdx.x/OutTiles*Rows,tile=blockIdx.x%OutTiles;
    int unit=tid/128,sub=tid%128,lane=tid&31,p=lane&15,g=(sub/32)*2+lane/16;
    const int ia=tile*(O/16)*32+g*4+((p>>1)&3);
    auto* matrix=reinterpret_cast<const uint4*>(a.wo.w)+ia;
    __shared__ WideFactors f;
    __shared__ float2 partial[3][Rows][128];
    __shared__ float tmp[Rows][16];
    writers::load_factors(a,f);
    float2 accum[Rows]={};
    #pragma unroll 2
    for(int k=unit*512;k<(unit+1)*512;k+=16) {
        uint4 x=matrix[k*2];
        unsigned lo=p&8?x.z:x.x,hi=p&8?x.w:x.y;
        float v=__uint_as_float(p&1?lo&0xffff0000u:lo<<16);
        float u=__uint_as_float(p&1?hi&0xffff0000u:hi<<16);
        #pragma unroll
        for(int i=0;i<Rows;++i) {
            float y=f32(a.x[(t+i)*O+k+p]);
            accum[i].x=__fmaf_rn(y,v,accum[i].x);
            accum[i].y=__fmaf_rn(y,u,accum[i].y);
        }
    }
    #pragma unroll
    for(int i=0;i<Rows;++i)partial[unit][i][sub]=accum[i];
    __syncthreads();
    #pragma unroll
    for(int i=unit;i<Rows;i+=3) {
        float2 v{};
        #pragma unroll
        for(int j=0;j<3;++j) {
            v.x+=partial[j][i][sub].x;
            v.y+=partial[j][i][sub].y;
        }
        float2 z{};
        #pragma unroll
        for(int j=0;j<16;++j) {
            z.x+=__shfl_sync(full,v.x,j,16);z.y+=__shfl_sync(full,v.y,j,16);
        }
        if(!p){tmp[i][g]=z.x;tmp[i][g+8]=z.y;}
    }
    __syncthreads();
    if(tid<Rows*16)write_streams(a,f,t+tid/16,tile*16+(tid&15),tmp[tid/16][tid&15]);
    finish<384,Rows,OutTiles>(a,t);
}
template<int Rows,bool Half,int Columns,bool Cache=true>
void normal(Output a,int align,cudaStream_t s) {
    gdp_wo_wide_write_tiled<Rows,Half,Columns,Cache><<<a.n/Rows*(OutTiles/Columns),(Half?128:256)*Columns,0,s>>>(a,align);
}
template<int Rows>
void segments(Output a,cudaStream_t s) {
    gdp_wo_wide_write_segments<Rows><<<a.n/Rows*OutTiles,384,0,s>>>(a);
}

// The vectorized final reader requires an aligned 4-BF16 group. Use the
// old narrow writer unchanged for external callers with shifted views.
inline bool eligible(const Output& a) {
    if (reinterpret_cast<uintptr_t>(a.wo.w)&15u) return false;
    if (!a.next.read_logit) return true;
    return !((reinterpret_cast<uintptr_t>(a.mixed)|reinterpret_cast<uintptr_t>(a.next.norm)|
              reinterpret_cast<uintptr_t>(a.next.normed))&7u);
}
inline cudaError_t run(Output a,int alignment,cudaStream_t s) {
    if (alignment==2) {
        if (a.n==4) segments<2>(a,s);
        else segments<4>(a,s);
    } else normal<2,false,2>(a,alignment,s);
    return cudaGetLastError();
}
} // namespace live_wo
