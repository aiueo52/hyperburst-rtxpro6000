#pragma once
// The two evaluations below use only native E4M3 x E4M3 QMMA for the
// contraction. The sparse variant keeps independent columns of each K32.
// A whole positive-activation block uses one final scale and one writer.
namespace shared_center {
constexpr int W=3072,C=4096;
struct Launch {
    Hbm5Mx8 x,w;
    uint8_t *sh,*ss,*mask;
    int n;
    float radius;
};
__device__ __forceinline__ void merge(float4& y,float4& e,float4 v) {
    mx_append(y,v);
    e.x=__fmaf_rn(v.x,v.x,e.x);e.y=__fmaf_rn(v.y,v.y,e.y);
    e.z=__fmaf_rn(v.z,v.z,e.z);e.w=__fmaf_rn(v.w,v.w,e.w);
}
__device__ __forceinline__ bool ambiguous(float x,float energy,float radius) {
    if(!isfinite(x) || !isfinite(energy))return true;
    const float r=sqrtf(energy)*radius;
    // Negative activated outputs are zero. Zero remains ambiguous if
    // its interval crosses zero and reaches a positive value.
    if (x<=0.f)return x+r>0.f;
    const unsigned base=__float_as_uint(x)&0xffff0000u;
    const float lo=__uint_as_float(base?base-0x8000:0);
    const float hi=__uint_as_float(base+0x8000);
    return fminf(fabsf(x-lo),fabsf(x-hi))<=r;
}
__device__ __forceinline__ unsigned send(Launch a,int t,int col,float4 z,float4 e) {
    const int p=threadIdx.x&3;
    const bool live=t<a.n;
    bool vote=ambiguous(z.x,e.x,a.radius) || ambiguous(z.y,e.y,a.radius)
        || ambiguous(z.z,e.z,a.radius) || ambiguous(z.w,e.w,a.radius);
    unsigned b=__ballot_sync(full,live && vote);
    b|=b>>16;b|=b>>8;b|=b>>4;b&=15;
    emit_activation<false>(z.x,z.y,z.z,z.w,live && !(b&(1u<<p))?t:-1,C,col,a.sh,a.ss);
    return b;
}
template<int Pack,int Segment>
__device__ __forceinline__ void center(Launch a,int job) {
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int panels=(a.n+7)/8,groups=(panels+Pack-1)/Pack;
    const int unit=job/groups,t8=(job%groups)*Pack;
    const auto* weights=reinterpret_cast<const uint4*>(a.w.data)+2*unit*W+lane;
    const auto* exponents=reinterpret_cast<const unsigned*>(a.w.scale)+2*unit*(W/8)+2*g+(p&1);
    float4 center[Pack][2]={},energy[Pack][2]={};
    static_assert(!(W%(32*Segment)));
    #pragma unroll 1
    for(int j=0;j<W/32;j+=Segment) {
        float4 dot[Pack][2]={};
        #pragma unroll
        for(int step=0;step<Segment;++step) {
            const int k=j+step;
            BFrag b[Pack];
            #pragma unroll
            for(int m=0;m<Pack;++m)
                b[m]=load_mx_b(a.x,W,min((t8+m)*8+g,a.n-1),k);
            #pragma unroll
            for(int i=0;i<2;++i) {
                uint4 value=weights[i*W+k*32];
                unsigned scale=exponents[i*(W/8)+(k/4)*16]>>(8*(k&3));
                const AFrag frag{value.x,value.y,value.z,value.w,scale};
                #pragma unroll
                for(int m=0;m<Pack;++m)mx_mma<false>(dot[m][i],frag,b[m]);
            }
        }
        #pragma unroll
        for(int m=0;m<Pack;++m) {
            #pragma unroll
            for(int i=0;i<2;++i)merge(center[m][i],energy[m][i],dot[m][i]);
        }
    }
    #pragma unroll
    for(int m=0;m<Pack;++m)if(t8+m<panels){
        auto lo=center[m][0],hi=center[m][1],el=energy[m][0],eh=energy[m][1];
        int row=(t8+m)*8+2*p;
        unsigned even=send(a,row,unit*32,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
        unsigned odd=send(a,row+1,unit*32,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        if(!lane)a.mask[unit*panels+t8+m]=uint8_t(even|(odd<<4));
    }
}
__device__ __forceinline__ void selected(Launch a,int j) {
    const int row=j%a.n,unit=j/a.n;
    unsigned m=a.mask[unit*((a.n+7)/8)+row/8];
    if(!(m&(1u<<((row%8)/2+(row&1)*4))))return;
    auto u=tiles::narrow<W,1,16>(a.x,a.w,row,2*unit);
    auto v=tiles::narrow<W,1,16>(a.x,a.w,row,2*unit+1);
    emit_activation<false>(u.x,u.y,v.x,v.y,(threadIdx.x&3)?-1:row,C,unit*32,a.sh,a.ss);
}

// In a wide BF16 graph, the first grid owns the router/down projection
// and shared W1 candidates. The next grid resolves only marked activation
// groups alongside top-10 selection. Grouping still waits for both.
constexpr float radius=128.f*0x1p-24f;
static_assert(W==width && C==hidden_dim && C%256==0 && C/32<=2*width);
// Instantiate the comparison kernel only for callers of normal().
template<int Panel>
__global__ void incoming(const bf* shortcut,const float* gate,const bf* down,
        float* logits,bf* latent,uint8_t* q,uint8_t* sq,const void* prepared,Launch a) {
    const int inputs=(a.n+7)/8*(experts/16),tile=blockIdx.x;
    if(tile<inputs){
        static_assert(Panel==8);
        bf_panel<Panel,true>(shortcut,gate,down,tile%(experts/16),tile/(experts/16)*8,
                         a.n,logits,latent,q,sq,prepared);
        return;
    }
    center<2,4>(a,(tile-inputs)*8+threadIdx.x/32);
}
__global__ void choose(const float* logits,const float* bias,int32_t* ids,float* weights,Launch a) {
    const int block=blockIdx.x;
    if(block<a.n){
        route_parallel<8,1>(logits,bias,ids,weights,block,1);
        return;
    }
    selected(a,(block-a.n)*8+threadIdx.x/32);
}
inline Launch args(const Hbm5MoeWeights& w,Hbm5Mx8 x,const Layout& a,int rows) {
    // Mask lifetime ends before shared_early is used for W2.
    return {x,w.shared.w1,a.shared_hidden,a.shared_scales,
            reinterpret_cast<uint8_t*>(a.shared_early),rows,radius};
}
template<int Panel=8>
inline cudaError_t normal(const void* shortcut,const Hbm5MoeWeights& w,Hbm5Mx8 x,
        const Layout& a,bool capture,int rows,const void* prepared,cudaStream_t s) {
    const int blocks=(rows+7)/8*(experts/16)+(rows+15)/16*(C/32)/8;
    incoming<Panel><<<blocks,256,0,s>>>(static_cast<const bf*>(shortcut),w.gate,static_cast<const bf*>(w.down),
            a.logits,capture?a.latent:nullptr,a.x,a.sx,prepared,args(w,x,a,rows));
    if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    choose<<<rows+rows*(C/32)/8,256,0,s>>>(a.logits,w.router_bias,a.ids,a.weights,args(w,x,a,rows));
    return cudaGetLastError();
}
} // namespace shared_center
