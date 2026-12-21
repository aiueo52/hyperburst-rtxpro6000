#pragma once
// Gather several independently flagged rows from one 16/32-column panel.
// The selected K groups for a logical prompt never straddle another prompt.
namespace hbm5::mxrows {
using mxwide::Call;
template<int K,bool Act,int Workers,int Span,bool Direct>
__global__ void __launch_bounds__(128,2) panels(Call a,collective::Plan z) {
    static_assert(Workers==1 || Workers==2 || Workers==4);
    static_assert(Span==16 || Span==32);
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    constexpr int F=Act?2:1;
    const int units=a.cols/(16*F);
    const int wid=blockIdx.x*4+threadIdx.x/32;
    const int job=wid/Workers, worker=wid%Workers;
    const int unit=job%units,slot=job/units;
    const int base=z.offsets?z.offsets[blockIdx.y]:0;
    const int limit=z.offsets?z.offsets[blockIdx.y+1]:a.rows;
    const int beg=base+slot*Span;
    const int row=beg+lane;
    bool mark=row<limit && lane<Span;
    if constexpr(!Direct)if(mark){
        const int il=row*a.cols+unit*F*16;
        if constexpr(Act)mark=a.sy[il/32]==255;
        else mark=__bfloat16_as_ushort(static_cast<bf*>(a.y)[il])==0x7fc1;
    }
    unsigned bits=__ballot_sync(full,mark);
    if constexpr(Workers>1 && !Direct)__syncthreads();
    if(!bits)return;
    const int block=mx8_plan(limit-base,a.cols,K);
    const auto* data=reinterpret_cast<const uint4*>(a.w.data)+unit*F*K+lane;
    const auto* expo=reinterpret_cast<const unsigned*>(a.w.scale)+unit*F*(K/8)+2*g+(p&1);
    const unsigned mask=0xffu<<(8*(g&1));
    // Each warp owns four of the next 4*Workers active rows.
    #pragma unroll
    for(int i=0;i<4*(Workers-1);++i)if(i<4*worker)bits&=bits-1;
    while(bits) {
        int src=-1,dst=-1;
        #pragma unroll
        for(int i=0;i<4;++i) {
            const int r=__ffs(bits)-1;
            if(i==g/2)src=r;
            if(i==p)dst=r;
            bits&=bits-1;
        }
        src=beg+max(0,src);
        if(dst>=0)dst+=beg;
        float2 all[F]={};
        #pragma unroll 1
        for(int first=0;first<K/32;first+=block) {
            const int end=min(K/32,first+block);
            float2 local[F]={};
            #pragma unroll 1
            for(int j=first;j<end;++j) {
                AFrag w[F];
                #pragma unroll
                for(int i=0;i<F;++i) {
                    auto v=data[i*K+j*32];
                    unsigned e=expo[i*(K/8)+(j/4)*16]>>(8*(j&3));
                    w[i]={v.x,v.y,v.z,v.w,e};
                }
                const auto b=load_mx_b(a.x,K,src,j);
                #pragma unroll
                for(int u=0;u<16;++u){
                    const bool active=(u&7)/2==p;
                    const unsigned pick=mask<<((u&1)*16);
                    const BFrag v{active && u<8 ? b.lo&pick:0,active && u>=8 ? b.hi&pick:0,b.scale};
                    #pragma unroll
                    for(int i=0;i<F;++i) {
                        float4 f{};
                        mx_mma<false>(f,w[i],v);
                        local[i].x+=f.x;local[i].y+=f.z;
                        local[i].x+=f.y;local[i].y+=f.w;
                    }
                }
            }
            #pragma unroll
            for(int i=0;i<F;++i){all[i].x+=local[i].x;all[i].y+=local[i].y;}
        }
        if constexpr(Act)emit_activation<false>(all[0].x,all[0].y,all[1].x,all[1].y,dst,a.cols,unit*32,
                                            static_cast<uint8_t*>(a.y),a.sy);
        else if(dst>=0){
            auto* y=static_cast<bf*>(a.y)+dst*a.cols+unit*16;
            y[g]=bf16(all[0].x);y[g+8]=bf16(all[0].y);
        }
        #pragma unroll
        for(int i=0;i<4*(Workers-1);++i)bits&=bits-1;
    }
}
template<int K,bool Act>
__global__ void __launch_bounds__(128,1) centers(Call a) {
    mxwide::mx_center<K,Act,2,4>(a,blockIdx.x*4+threadIdx.x/32);
}
template<int K,bool Act,int Workers,int Span,bool Direct=false>
cudaError_t run(Call a,collective::Plan z,cudaStream_t s) {
    int units=a.cols/(Act?32:16);
    if constexpr(!Direct) {
        const int slabs=(a.rows+15)/16;
        centers<K,Act><<<slabs*units/4,128,0,s>>>(a);
        if(auto status=cudaGetLastError();status!=cudaSuccess)return status;
    }
    dim3 grid(((z.hi+Span-1)/Span)*units*Workers/4,z.count);
    panels<K,Act,Workers,Span,Direct><<<grid,128,0,s>>>(a,z);
    return cudaGetLastError();
}
} // namespace hbm5::mxrows
