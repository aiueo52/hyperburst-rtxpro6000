#pragma once
// A decode CTA covers 3*256 vectors. Keep the original 512-lane mean:
// vectors t and t+512 first add component-wise, then fold, then meet t+256.
namespace verify_wide {
__device__ __forceinline__ float squares(const RmsVec4& a,const RmsVec4* b) {
    float s[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        float x=f32(a.x[i]);
        float y=b?f32(b->x[i]):0;
        s[i]=__fadd_rn(__fmul_rn(x,x),__fmul_rn(y,y));
    }
    return __fadd_rn(__fadd_rn(__fadd_rn(s[0],s[1]),s[2]),s[3]);
}
__device__ __forceinline__ float inverse(const float* partial) {
    const int lane=threadIdx.x&31;
    float x[4];
    #pragma unroll
    for(int j=0;j<4;++j)x[j]=__fadd_rn(partial[32*j+lane],partial[32*j+lane+128]);
    float s=__fadd_rn(__fadd_rn(x[0],x[2]),__fadd_rn(x[1],x[3]));
    return rsqrtf(__fadd_rn(__fmul_rn(warp_sum(s),1.f/float(width)),1e-5f));
}
template<bool Save,bool Quant>
__device__ __forceinline__ void output(Hbm5WideRead dest,const RmsVec4 (&v)[3],float scale) {
    #pragma unroll
    for(int j=0;j<3;++j) {
        int col=j*256+threadIdx.x,idx=blockIdx.x*(width/4)+col;
        RmsVec4 w=static_cast<const RmsVec4*>(dest.norm)[col],result;
        #pragma unroll
        for(int t=0;t<4;++t)result.x[t]=bf16(f32(v[j].x[t])*scale*f32(w.x[t]));
        if constexpr(Save)static_cast<RmsVec4*>(dest.normed)[idx]=result;
        if constexpr(Quant)quant4(f32(result.x[0]),f32(result.x[1]),f32(result.x[2]),
                                 f32(result.x[3]),dest.data,dest.scale,4*idx);
    }
}
template<int Reads,bool Write>
__global__ void __launch_bounds__(256,2) residual(const RmsVec4* streams,Hbm5WideWrite wr,
                                                  Hbm5WideRead first,Hbm5WideRead second) {
    static_assert((Reads==1 || Reads==2) && (!Write || Reads==1));
    const int tid=threadIdx.x,lane=tid&31;
    const int side=lane%3;
    float write=0,retain=0,extra=0;
    if constexpr(Write) {
        write=2.f*sigmoid(f32(as_bf(wr.write_logit)[side]));
        retain=fmaf(-0.1f,sigmoid(-f32(as_bf(wr.retention_logit)[side])),1.f);
    }
    float weight=read_factor(first,side);
    if constexpr(Reads==2)extra=read_factor(second,side);
    RmsVec4 a[3],b[3];
    #pragma unroll
    for(int j=0;j<3;++j) {
        int col=j*256+tid;
        RmsVec4 u;
        if constexpr(Write)u=static_cast<const RmsVec4*>(wr.update)[blockIdx.x*(width/4)+col];
        float x[4]={},y[4]={};
        #pragma unroll
        for(int s=0;s<3;++s) {
            int index=(blockIdx.x*3+s)*(width/4)+col;
            RmsVec4 v=streams[index];
            const auto f=__shfl_sync(full,weight,s);
            const auto h=__shfl_sync(full,extra,s);
            const auto w=__shfl_sync(full,write,s);
            const auto r=__shfl_sync(full,retain,s);
            #pragma unroll
            for(int p=0;p<4;++p) {
                if constexpr(Write)v.x[p]=bf16(fmaf(f32(u.x[p]),w,f32(v.x[p])*r));
                x[p]=fmaf(f,f32(v.x[p]),x[p]);
                if constexpr(Reads==2)y[p]=fmaf(h,f32(v.x[p]),y[p]);
            }
            if constexpr(Write)static_cast<RmsVec4*>(wr.streams_out)[index]=v;
        }
        #pragma unroll
        for(int p=0;p<4;++p) {
            a[j].x[p]=bf16(x[p]);
            if constexpr(Reads==2)b[j].x[p]=bf16(y[p]);
        }
    }
    __shared__ float partial[Reads][256];
    partial[0][tid]=__fadd_rn(squares(a[0],a+2),squares(a[1],nullptr));
    if constexpr(Reads==2)partial[1][tid]=__fadd_rn(squares(b[0],b+2),squares(b[1],nullptr));
    __syncthreads();
    output<!Write,Write||Reads==2>(first,a,inverse(partial[0]));
    if constexpr(Reads==2)output<true,false>(second,b,inverse(partial[1]));
}
} // namespace verify_wide
