#pragma once
// Shared W2. A marker is private scratch until the sum/norm grid
// completes. A lane can mark a pair or its two channels independently.
namespace shared_output {
struct Call {
    Hbm5Mx8 x,w;
    void* y;
    int rows,cols;
    float radius;
};
__device__ __forceinline__ void merge(float4& y,float4& e,float4 v) {
    mx_append(y,v);
    e.x=__fmaf_rn(v.x,v.x,e.x);e.y=__fmaf_rn(v.y,v.y,e.y);
    e.z=__fmaf_rn(v.z,v.z,e.z);e.w=__fmaf_rn(v.w,v.w,e.w);
}
template<bool Act>
__device__ __forceinline__ bool edge(float x,float energy,float radius) {
    if(!isfinite(x) || !isfinite(energy))return true;
    const float s=sqrtf(energy)*radius;
    x=fabsf(x);
    const unsigned base=__float_as_uint(x)&0xffff0000u;
    float low=__uint_as_float(base?base-0x8000:0);
    float high=__uint_as_float(base+0x8000);
    return fminf(fabsf(x-low),fabsf(x-high))<=s;
}
template<bool Act>
__device__ __forceinline__ void send(Call a,int t,int c,float4 z,float4 energy) {
    const int lane=threadIdx.x&31,g=lane>>2;
    bool live=t<a.rows;
    bool guard=edge<Act>(z.x,energy.x,a.radius)||edge<Act>(z.y,energy.y,a.radius);
    static_assert(!Act);
    if(live) {
        auto* y=static_cast<bf*>(a.y)+t*a.cols+c;
        if(guard)y[g]=__ushort_as_bfloat16(0x7fc1);
        else {y[g]=bf16(z.x);y[g+8]=bf16(z.y);}
    }
}
template<bool Act>
__device__ __forceinline__ void send_single(Call a,int t,int c,float4 z,float4 energy) {
    const int g=(threadIdx.x&31)/4;
    static_assert(!Act);
    if(t<a.rows) {
        auto* y=static_cast<bf*>(a.y)+t*a.cols+c+g;
        y[0]=edge<false>(z.x,energy.x,a.radius)?__ushort_as_bfloat16(0x7fc1):bf16(z.x);
        y[8]=edge<false>(z.y,energy.y,a.radius)?__ushort_as_bfloat16(0x7fc1):bf16(z.y);
    }
}
template<int K,bool Act,int Pack,int Seg,bool Single=false>
__device__ __forceinline__ void mx_center(Call a,int job) {
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    constexpr int F=Act?2:1;
    const int panels=(a.rows+7)/8,groups=(panels+Pack-1)/Pack;
    const int unit=job/groups,t8=(job%groups)*Pack;
    const auto* weights=reinterpret_cast<const uint4*>(a.w.data)+F*unit*K+lane;
    const auto* exponents=reinterpret_cast<const unsigned*>(a.w.scale)+F*unit*(K/8)+2*g+(p&1);
    float4 center[Pack][F]={},energy[Pack][F]={};
    static_assert(!(K%(32*Seg)));
    #pragma unroll 1
    for(int j=0;j<K/32;j+=Seg) {
        float4 v[Pack][F]={};
        #pragma unroll
        for(int step=0;step<Seg;++step) {
            const int k=j+step;
            BFrag b[Pack];
            #pragma unroll
            for(int m=0;m<Pack;++m)b[m]=load_mx_b(a.x,K,min((t8+m)*8+g,a.rows-1),k);
            #pragma unroll
            for(int i=0;i<F;++i) {
                uint4 w=weights[i*K+k*32];
                unsigned e=exponents[i*(K/8)+(k/4)*16]>>(8*(k&3));
                const AFrag frag{w.x,w.y,w.z,w.w,e};
                #pragma unroll
                for(int m=0;m<Pack;++m)mx_mma<false>(v[m][i],frag,b[m]);
            }
        }
        #pragma unroll
        for(int m=0;m<Pack;++m) {
            #pragma unroll
            for(int i=0;i<F;++i)merge(center[m][i],energy[m][i],v[m][i]);
        }
    }
    #pragma unroll
    for(int m=0;m<Pack;++m)if(t8+m<panels){
        auto lo=center[m][0],hi=center[m][F-1],el=energy[m][0],eh=energy[m][F-1];
        int r=(t8+m)*8+2*p,c=unit*F*16;
        if constexpr (Single) {
            send_single<Act>(a,r,c,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
            send_single<Act>(a,r+1,c,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        } else {
            send<Act>(a,r,c,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
            send<Act>(a,r+1,c,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        }
    }
}
constexpr int pair_span=128;
inline int blocks(int rows) {
    const int stripes=(width/2+pair_span-1)/pair_span;
    return (rows*stripes+7)/8;
}
__device__ __forceinline__ Call argument(EarlyProjection op) {
    return {op.input,op.weight,op.dst,op.rows,width,128.f*0x1p-24f};
}
template<bool Single=false>
__device__ __forceinline__ void center(EarlyProjection op,int job) {
    mx_center<hidden_dim,false,2,4,Single>(argument(op),job);
}
__device__ __forceinline__ void selected(EarlyProjection op,int job) {
    mxgather::gather<hidden_dim,16,pair_span,1,false>(argument(op),job);
}
} // namespace shared_output
