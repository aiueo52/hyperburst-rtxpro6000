#pragma once
#include <cooperative_groups.h>
// Native FP8 instructions in both reductions. One 32-element block
// owns the nonlinear scale. Linear outputs use tagged pairs in 16-element tiles.
namespace hbm5::mxwide {
struct Call {
    Hbm5Mx8 x,w;
    void* y;
    uint8_t* sy;
    int rows,cols;
    float radius;
};
__device__ __forceinline__ void merge(float4& y,float4& e,float4 v) {
    mx_append(y,v);
    e.x=__fmaf_rn(v.x,v.x,e.x);e.y=__fmaf_rn(v.y,v.y,e.y);
    e.z=__fmaf_rn(v.z,v.z,e.z);e.w=__fmaf_rn(v.w,v.w,e.w);
}
struct Interval {float lo,hi;};
__device__ __forceinline__ Interval bounds(float x,float e,float radius) {
    const float r=__fmul_ru(__fsqrt_ru(e),fabsf(radius));
    return {__fsub_rd(x,r),__fadd_ru(x,r)};
}
struct Block {unsigned code,scale;};
__device__ __forceinline__ Block activation(float a,float b,float c,float d) {
    a=activate<false>(a);b=activate<false>(b);
    c=activate<false>(c);d=activate<false>(d);
    float peak=fmaxf(fmaxf(a,b),fmaxf(c,d));
    #pragma unroll
    for(int i=16;i>=4;i>>=1)peak=fmaxf(peak,__shfl_xor_sync(full,peak,i));
    const unsigned e=ue8m0(peak);
    const float inv=inv_ue8m0(e);
    return {unsigned(e4m3x2(a*inv,b*inv))|(unsigned(e4m3x2(c*inv,d*inv))<<16),e};
}
__device__ __forceinline__ bool unclear(float x,float e) {return !isfinite(x)||!isfinite(e);}
// Endpoint equality is checked after the actual activation, BF16 round,
// UE8M0 scale choice and E4M3 byte conversion of a complete 32-channel block.
__device__ __forceinline__ void check_block(Call a,int row,int col,float4 z,float4 energy) {
    const int p=threadIdx.x&3,g=(threadIdx.x&31)/4;
    auto x=bounds(z.x,energy.x,a.radius),y=bounds(z.y,energy.y,a.radius);
    auto u=bounds(z.z,energy.z,a.radius),v=bounds(z.w,energy.w,a.radius);
    Block lo=activation(x.lo,y.lo,u.lo,v.lo);
    Block hi=activation(x.hi,y.hi,u.hi,v.hi);
    bool bad=unclear(z.x,energy.x)||unclear(z.y,energy.y)||unclear(z.z,energy.z)||unclear(z.w,energy.w)||
             lo.scale!=hi.scale||lo.code!=hi.code;
    bool live=row<a.rows;
    unsigned vote=__ballot_sync(full,live && (a.radius<0.f || bad));
    if(!live)return;
    int i=row*a.cols+col+g;
    if(vote&(0x11111111u<<p)){
        if(!g)a.sy[i/32]=255;
    }else{
        auto* d=static_cast<uint8_t*>(a.y)+i;
        d[0]=uint8_t(lo.code);d[8]=uint8_t(lo.code>>8);
        d[16]=uint8_t(lo.code>>16);d[24]=uint8_t(lo.code>>24);
        if(!g)a.sy[i/32]=uint8_t(lo.scale);
    }
}

template<bool Act>
__device__ __forceinline__ bool edge(float x,float energy,float radius) {
    if(!isfinite(x) || !isfinite(energy))return true;
    const float s=sqrtf(energy)*radius;
    if constexpr(Act)if(x<=0.f)return x+s>0.f;
    x=fabsf(x);
    const unsigned base=__float_as_uint(x)&0xffff0000u;
    float low=__uint_as_float(base?base-0x8000:0);
    float high=__uint_as_float(base+0x8000);
    return fminf(fabsf(x-low),fabsf(x-high))<=s;
}
template<bool Act,bool Pairs>
__device__ __forceinline__ void send(Call a,int t,int c,float4 z,float4 energy) {
    const int lane=threadIdx.x&31,g=lane>>2,p=lane&3;
    bool live=t<a.rows;
    bool guard=edge<Act>(z.x,energy.x,a.radius)||edge<Act>(z.y,energy.y,a.radius);
    if constexpr(Act) guard=guard||edge<true>(z.z,energy.z,a.radius)||edge<true>(z.w,energy.w,a.radius);
    unsigned votes=__ballot_sync(full,live && guard);
    bool selected=bool(votes&(0x11111111u<<p));
    if constexpr(Act) {
        emit_activation<false>(z.x,z.y,z.z,z.w,live&&!selected?t:-1,a.cols,c,
                               static_cast<uint8_t*>(a.y),a.sy);
        // UE8M0 uses codes 0..254 for every finite input.
        if(live&&selected&&!g)a.sy[(t*a.cols+c)/32]=255;
    } else if(live) {
        auto* y=static_cast<bf*>(a.y)+t*a.cols+c;
        if constexpr(Pairs) {
            if(guard)y[g]=__ushort_as_bfloat16(0x7fc1);
            else {y[g]=bf16(z.x);y[g+8]=bf16(z.y);}
        } else if(!selected) {
            y[g]=bf16(z.x);y[g+8]=bf16(z.y);
        } else if(!g)y[0]=__ushort_as_bfloat16(0x7fc1);
    }
}
template<int K,bool Act,int Pack,int Seg,bool Pairs=false,bool Endpoints=false>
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
        if constexpr(Endpoints) {
            static_assert(Act && !Pairs);
            check_block(a,r,c,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
            check_block(a,r+1,c,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        } else {
            send<Act,Pairs>(a,r,c,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
            send<Act,Pairs>(a,r+1,c,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        }
    }
}
template<int K,bool Act,int Width>
__device__ __forceinline__ void mx_selected(Call a,int j) {
    const int row=j%a.rows,unit=j/a.rows;
    const int lane=threadIdx.x&31,g=lane/4;
    constexpr int F=Act?2:1;
    int first=row*a.cols+unit*F*16;
    if constexpr(Act) {
        if(a.sy[first/32]!=255)return;
    }else if(__bfloat16_as_ushort(static_cast<bf*>(a.y)[first])!=0x7fc1)return;
    auto u=tiles::narrow<K,1,Width>(a.x,a.w,row,F*unit);
    if constexpr(Act){
        auto v=tiles::narrow<K,1,Width>(a.x,a.w,row,2*unit+1);
        emit_activation<false>(u.x,u.y,v.x,v.y,(lane&3)?-1:row,a.cols,unit*32,
                               static_cast<uint8_t*>(a.y),a.sy);
    } else if(!(lane&3)){
        auto* y=static_cast<bf*>(a.y)+first;
        y[g]=bf16(u.x);y[g+8]=bf16(u.y);
    }
}

} // namespace hbm5::mxwide
