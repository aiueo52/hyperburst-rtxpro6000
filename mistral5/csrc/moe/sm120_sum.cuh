#pragma once
// T1 order K=768. Columns i and i+128 are combined componentwise
// before the four-term serial sum. The resulting 128 lanes fold as
// (0+64)+(32+96) before the existing warp reduction and RMS scaling.
namespace norm17 {
__device__ __forceinline__ float4 square(RmsVec4 a) {
    const float x=f32(a.x[0]),y=f32(a.x[1]),z=f32(a.x[2]),w=f32(a.x[3]);
    return {__fmul_rn(x,x),__fmul_rn(y,y),__fmul_rn(z,z),__fmul_rn(w,w)};
}
__device__ __forceinline__ float4 join(float4 a,float4 b) {
    return {__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w)};
}
__device__ __forceinline__ float fold(float4 v) {
    return __fadd_rn(__fadd_rn(__fadd_rn(v.x,v.y),v.z),v.w);
}
__device__ __forceinline__ float factor(float y) {
    return rsqrtf(__fadd_rn(__fmul_rn(warp_sum(y),1.0f/float(latent_dim)),1.0e-5f));
}
__device__ __forceinline__ RmsVec4 reduce(const RmsVec4* projected,const float* weights,
                                          int row,int col) {
    constexpr int width4=latent_dim/4;
    float v[4]={};
    #pragma unroll
    for(int j=0;j<top;++j) {
        const int index=row*top+j;
        const float w=weights[index];
        if(w==0.f)continue; // the corresponding W2 output was never written
        const auto x=projected[index*width4+col];
        #pragma unroll
        for(int t=0;t<4;++t)v[t]=fmaf(w,f32(x.x[t]),v[t]);
    }
    RmsVec4 y;
    #pragma unroll
    for(int t=0;t<4;++t)y.x[t]=bf16(v[t]);
    return y;
}
__device__ __forceinline__ RmsVec4 apply(RmsVec4 x,RmsVec4 w,float scale) {
    RmsVec4 y;
    #pragma unroll
    for(int i=0;i<4;++i)y.x[i]=bf16(f32(x.x[i])*scale*f32(w.x[i]));
    return y;
}
template<int Threads>
__global__ void sum_vec(const bf* projected,const float* weights,const bf* norm,
                         bf* normalized,bf* weighted) {
    static_assert(Threads==192 && Threads==latent_dim/4 && sizeof(RmsVec4)==8);
    constexpr int cols=latent_dim/4;
    const auto* in=reinterpret_cast<const RmsVec4*>(projected);
    auto* out=reinterpret_cast<RmsVec4*>(normalized);
    auto* debug=reinterpret_cast<RmsVec4*>(weighted);
    const auto* nv=reinterpret_cast<const RmsVec4*>(norm);
    const int t=threadIdx.x,lane=t&31,row=blockIdx.x,base=row*cols;
    const RmsVec4 first=reduce(in,weights,row,t);
    if(weighted)debug[base+t]=first;
    float scale;
    {
        __shared__ float4 groups[192];
        groups[t]=square(first);
        __syncthreads();
        const auto x=join(groups[lane],groups[lane+128]);
        const auto y=join(groups[lane+32],groups[lane+160]);
        const float lo=__fadd_rn(fold(x),fold(groups[lane+64]));
        const float hi=__fadd_rn(fold(y),fold(groups[lane+96]));
        scale=factor(__fadd_rn(lo,hi));
    }
    out[base+t]=apply(first,nv[t],scale);
}
} // namespace norm17
