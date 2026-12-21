#pragma once
// Tiled MX8 shared-expert prefill. Preserve the physical K32 association
// including the tails of 16 for W1 and 8 for W2. Each load contributes
// to Pack independent sets of eight tokens before the next K fragment.
namespace physical_panels {
template<int K,int Pack,int F>
__global__ void shared_panel(Hbm5Mx8 x,Hbm5Mx8 w,uint8_t* hidden,uint8_t* scales,bf* ready,int rows) {
    static_assert((K==width && F==2) || (K==hidden_dim && (F==2 || F==4)));
    constexpr int chunk=K==width ? 20:10, blocks=K/32;
    constexpr int N=K==width ? hidden_dim:width;
    const int task=blockIdx.x*4+threadIdx.x/32,groups=(rows+8*Pack-1)/(8*Pack);
    const int tile=(task/groups)*F,base=task%groups*8*Pack;
    if(tile>=N/16)return;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const uint4* data=reinterpret_cast<const uint4*>(w.data)+tile*K+lane;
    const auto* sx=reinterpret_cast<const unsigned*>(w.scale)+tile*(K/8)+2*g+(p&1);
    float4 total[Pack][F]={};
    #pragma unroll 1
    for(int first=0;first<blocks;first+=chunk) {
        float4 local[Pack][F]={};
        const int stop=min(blocks,first+chunk);
        #pragma unroll 2
        for(int k=first;k<stop;++k) {
            BFrag b[Pack];
            #pragma unroll
            for(int q=0;q<Pack;++q) b[q]=load_mx_b(x,K,min(base+8*q+g,rows-1),k);
            #pragma unroll
            for(int i=0;i<F;++i) {
                const auto f=data[k*32+i*K];
                const unsigned sa=sx[(k/4)*16+i*(K/8)]>>(8*(k&3));
                const AFrag a{f.x,f.y,f.z,f.w,sa};
                #pragma unroll
                for(int q=0;q<Pack;++q)mx_product<false>(local[q][i],a,b[q]);
            }
        }
        #pragma unroll
        for(int q=0;q<Pack;++q) {
            #pragma unroll
            for(int i=0;i<F;++i)mx_append(total[q][i],local[q][i]);
        }
    }
    #pragma unroll
    for(int q=0;q<Pack;++q) {
        const int r=base+8*q+2*p;
        if constexpr (K==width) {
            const float4 lo=total[q][0],hi=total[q][1];
            emit_activation<false>(lo.x,lo.z,hi.x,hi.z,r<rows?r:-1,N,tile*16,hidden,scales);
            emit_activation<false>(lo.y,lo.w,hi.y,hi.w,r+1<rows?r+1:-1,N,tile*16,hidden,scales);
        } else {
            #pragma unroll
            for(int i=0;i<F;++i) {
                const int c=(tile+i)*16+g;
                const auto v=total[q][i];
                if(r<rows) {ready[r*N+c]=bf16(v.x);ready[r*N+c+8]=bf16(v.z);}
                if(r+1<rows) {ready[(r+1)*N+c]=bf16(v.y);ready[(r+1)*N+c+8]=bf16(v.w);}
            }
        }
    }
}
template<int Pack>
cudaError_t first(Hbm5Mx8 input,Hbm5Mx8 w,const Layout& a,int rows,cudaStream_t s) {
    const int groups=(rows+8*Pack-1)/(8*Pack);
    shared_panel<width,Pack,2><<<groups*(hidden_dim/32)/4,128,0,s>>>(
        input,w,a.shared_hidden,a.shared_scales,nullptr,rows);
    return cudaGetLastError();
}
template<int Pack,int F>
cudaError_t second(Hbm5Mx8 w,const Layout& a,int rows,bf* ready,cudaStream_t s) {
    const int groups=(rows+8*Pack-1)/(8*Pack);
    shared_panel<hidden_dim,Pack,F><<<groups*(width/(16*F))/4,128,0,s>>>(
        {a.shared_hidden,a.shared_scales},w,nullptr,nullptr,ready,rows);
    return cudaGetLastError();
}
struct Output {
    const bf* ready;
    bf* routed;
    bf* shared;
    Hbm5WideWrite write;
};
__device__ __forceinline__ void write(Output dst,int r,int c,float val) {
    moe_out_pair(r,c,val,f32(dst.ready[r*width+c]),dst.routed,dst.shared,dst.write);
}
__device__ __forceinline__ void write4(Output dst,int r,int c,int rows,float4 val) {
    if(r<rows){write(dst,r,c,val.x);write(dst,r,c+8,val.z);}
    if(r+1<rows){write(dst,r+1,c,val.y);write(dst,r+1,c+8,val.w);}
}
} // namespace physical_panels
// Each physical router tile sums one independently rounded HMMA result
// per K16. The projection preserves the original K192 or K256 splits.
namespace physical_panels {
template<int Pack,bool Down>
__global__ void gate_down(const bf* x,const float* gate,const bf* down,float* logits,
                          bf* latent,uint8_t* data,uint8_t* scale,int rows,unsigned align) {
    const int task=blockIdx.x*4+threadIdx.x/32,groups=(rows+8*Pack-1)/(8*Pack);
    const int slice=task/groups,base=task%groups*(8*Pack);
    if(slice>=experts/16)return;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3,a=slice*16+g,b=slice*32+g;
    const bool active=Down && slice<latent_dim/32;
    const int chunk=align==16 ? 256:192;
    float4 scores[Pack]={},total[Pack][2]={};
    #pragma unroll 1
    for(int start=0;start<width;start+=chunk) {
        float4 part[Pack][2]={};
        #pragma unroll 2
        for(int j=start;j<start+chunk;j+=16) {
            const int col=j+2*p;
            #pragma unroll
            for(int q=0;q<Pack;++q) {
                const auto* v=x+min(rows-1,base+8*q+g)*width+col;
                const unsigned x0=bf_pair(v),x1=bf_pair(v+8);
                float4 y{};
                hmma_b<width>(y,gate,a,col,x0,x1);
                mx_append(scores[q],y);
                if (active) {
                    if(align==2) {
                        hmma_k8<width>(part[q][0],down,b,col,x0);
                        hmma_k8<width>(part[q][1],down,b+16,col,x0);
                        hmma_k8<width>(part[q][0],down,b,col+8,x1);
                        hmma_k8<width>(part[q][1],down,b+16,col+8,x1);
                    } else {
                        hmma_b<width>(part[q][0],down,b,col,x0,x1);
                        hmma_b<width>(part[q][1],down,b+16,col,x0,x1);
                    }
                }
            }
        }
        #pragma unroll
        for(int q=0;q<Pack;++q) {
            mx_append(total[q][0],part[q][0]);mx_append(total[q][1],part[q][1]);
        }
    }
    #pragma unroll
    for(int q=0;q<Pack;++q) {
        const int r=base+q*8+2*p,j=r*experts+a;
        const auto v=scores[q];
        if(r<rows){logits[j]=v.x;logits[j+8]=v.z;}
        if(r+1<rows){logits[j+experts]=v.y;logits[j+experts+8]=v.w;}
        if(active) {
            const auto lo=total[q][0],hi=total[q][1];
            store_latent(lo.x,lo.z,hi.x,hi.z,r,rows,slice*32,latent,data,scale);
            store_latent(lo.y,lo.w,hi.y,hi.w,r+1,rows,slice*32,latent,data,scale);
        }
    }
}
template<int Pack,bool Down>
cudaError_t router(const bf* x,const Hbm5MoeWeights& w,const Layout& a,int rows,
                   unsigned align,bool capture,cudaStream_t s) {
    const int groups=(rows+8*Pack-1)/(8*Pack);
    gate_down<Pack,Down><<<groups*(experts/16)/4,128,0,s>>>(
        x,w.gate,static_cast<const bf*>(w.down),a.logits,capture?a.latent:nullptr,a.x,a.sx,rows,align);
    return cudaGetLastError();
}
template<int Pack,bool Turbo>
__global__ void expand(const bf* x,const bf* up,Hbm5Fp8W l4,Output out,int rows,unsigned align) {
    const int task=blockIdx.x*4+threadIdx.x/32,groups=(rows+8*Pack-1)/(8*Pack);
    const int slice=task/groups,base=task%groups*(8*Pack);
    if(slice>=width/16)return;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3,col=slice*16+g;
    float4 total[Pack]={};
    static_assert(!Turbo);
    if(align==2) {
        #pragma unroll 1
        for(int start=0;start<latent_dim;start+=128) {
            float4 part[Pack]={};
            #pragma unroll 4
            for(int j=0;j<128;j+=8) {
                const int k=start+j+2*p;
                #pragma unroll
                for(int q=0;q<Pack;++q) {
                    const auto* r=x+min(rows-1,base+8*q+g)*latent_dim+k;
                    hmma_k8<latent_dim>(part[q],up,col,k,bf_pair(r));
                }
            }
            #pragma unroll
            for(int q=0;q<Pack;++q)mx_append(total[q],part[q]);
        }
    } else {
        #pragma unroll 4
        for(int j=0;j<latent_dim;j+=16) {
            const int k=j+2*p;
            #pragma unroll
            for(int q=0;q<Pack;++q) {
                const auto* r=x+min(rows-1,base+8*q+g)*latent_dim+k;
                hmma_b<latent_dim>(total[q],up,col,k,bf_pair(r),bf_pair(r+8));
            }
        }
    }
    #pragma unroll
    for(int q=0;q<Pack;++q)write4(out,base+8*q+2*p,col,rows,total[q]);
}
template<int Pack,bool Turbo>
cudaError_t outgoing(const Hbm5MoeWeights& w,Hbm5Fp8W up,const Layout& a,Output out,int rows,
                     unsigned align,cudaStream_t s) {
    const int groups=(rows+8*Pack-1)/(8*Pack);
    expand<Pack,Turbo><<<groups*(width/16)/4,128,0,s>>>(a.normalized,static_cast<const bf*>(w.up),up,out,rows,align);
    return cudaGetLastError();
}
} // namespace physical_panels
namespace physical_panels {
// Keep the existing short BF16 prefill bitmap offsets and capacity checks.
template<int K> constexpr int channels=K==width ? latent_dim:width;
template<int K> constexpr int pitch=2*K+K/32;
template<int K> constexpr size_t bytes(int n) {
    return size_t(n)*pitch<K>+size_t(4)*(1+size_t(n)*channels<K>);
}
static_assert(bytes<width>(1)<=2*top*latent_dim && bytes<latent_dim>(1)<=2*top*latent_dim);
static_assert(bytes<width>(4096)<=4096*2*top*latent_dim && bytes<latent_dim>(4096)<=4096*2*top*latent_dim);
// Physical BF16 prefill with tiled shared projections.
inline cudaError_t incoming(const bf* shortcut,Hbm5Mx8 shared,const Hbm5MoeWeights& w,
                            const Layout& a,int rows,unsigned align,cudaStream_t s) {
    if(auto e=router<2,true>(shortcut,w,a,rows,align,false,s);e!=cudaSuccess)return e;
    return first<2>(shared,w.shared.w1,a,rows,s);
}
// Once normalization completes, the W1 buffer can hold the shared result.
inline cudaError_t complete(const Hbm5MoeWeights& w,const Layout& a,
                            void* routed,void* shared,Hbm5WideWrite write,int rows,
                            unsigned align,cudaStream_t s) {
    static_assert(hidden_dim*top>=2*width);
    auto* ready=reinterpret_cast<bf*>(a.hidden);
    const Output out{ready,static_cast<bf*>(routed),static_cast<bf*>(shared),write};
    if(rows<1024) {
        if(auto e=second<2,2>(w.shared.w2,a,rows,ready,s);e!=cudaSuccess)return e;
        return outgoing<2,false>(w,{},a,out,rows,align,s);
    }
    if(auto e=second<2,4>(w.shared.w2,a,rows,ready,s);e!=cudaSuccess)return e;
    return outgoing<4,false>(w,{},a,out,rows,align,s);
}
} // namespace physical_panels
