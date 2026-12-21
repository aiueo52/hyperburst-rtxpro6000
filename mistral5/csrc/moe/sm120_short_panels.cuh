#pragma once
// Shared-expert physical prefill. Every row retains its original span's
// reduction plan, even where adjacent input rows have different plans.
namespace short_mx {
using collective::Plan;
struct Call {
    Hbm5Mx8 x,w;
    uint8_t* data;
    uint8_t* scale;
    bf* ready;
    uint8_t* mask;
    int rows;
    float radius;
};
struct Interval {float lo,hi;};
__device__ __forceinline__ Interval bounds(float x,float e,float radius) {
    const float r=__fmul_ru(sqrtf(e),fabsf(radius));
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
template<bool First>
__device__ __forceinline__ unsigned store(Call a,int row,int col,float4 z,float4 energy) {
    const int p=threadIdx.x&3,g=(threadIdx.x&31)/4;
    const auto x=bounds(z.x,energy.x,a.radius),y=bounds(z.y,energy.y,a.radius);
    bool bad=unclear(z.x,energy.x)||unclear(z.y,energy.y);
    Block lo{};
    if constexpr(First) {
        const auto u=bounds(z.z,energy.z,a.radius),v=bounds(z.w,energy.w,a.radius);
        lo=activation(x.lo,y.lo,u.lo,v.lo);
        const auto hi=activation(x.hi,y.hi,u.hi,v.hi);
        bad|=unclear(z.z,energy.z)||unclear(z.w,energy.w)||lo.scale!=hi.scale||lo.code!=hi.code;
    } else {
        bad|=__bfloat16_as_ushort(bf16(x.lo))!=__bfloat16_as_ushort(bf16(x.hi)) ||
             __bfloat16_as_ushort(bf16(y.lo))!=__bfloat16_as_ushort(bf16(y.hi));
    }
    // A positive radius selects uncertain blocks. Negative radius forces
    // all blocks through the source-order queue for a standalone control.
    const bool live=row<a.rows;
    unsigned vote=__ballot_sync(full,live && (a.radius<0.f || bad));
    vote|=vote>>16;vote|=vote>>8;vote|=vote>>4;vote&=15;
    if(live && !(vote&(1u<<p))) {
        if constexpr(First) {
            const int i=row*hidden_dim+col+g;
            a.data[i]=uint8_t(lo.code);a.data[i+8]=uint8_t(lo.code>>8);
            a.data[i+16]=uint8_t(lo.code>>16);a.data[i+24]=uint8_t(lo.code>>24);
            if(!g)a.scale[i/32]=uint8_t(lo.scale);
        } else {
            bf* q=a.ready+row*width+col+g;
            q[0]=bf16(z.x);q[8]=bf16(z.y);
        }
    }
    return vote;
}

// One fresh K32 contraction per scale block. Retain each block's
// contribution to the quadratic estimate used for the uncertainty test.
template<bool First,int Pack>
__global__ void estimate(Call a) {
    constexpr int K=First?width:hidden_dim,F=First?2:1,N=First?hidden_dim:width;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int panels=(a.rows+7)/8,groups=(panels+Pack-1)/Pack;
    const int work=4*blockIdx.x+threadIdx.x/32,unit=work/groups,tile=unit*F;
    if(tile>=N/16)return;
    const int base=(work%groups)*Pack;
    const auto* data=reinterpret_cast<const uint4*>(a.w.data)+tile*K+lane;
    const auto* scales=reinterpret_cast<const unsigned*>(a.w.scale)+tile*(K/8)+2*g+(p&1);
    float4 total[Pack][F]={},energy[Pack][F]={};
    #pragma unroll 2
    for(int j=0;j<K/32;++j) {
        BFrag b[Pack];
        #pragma unroll
        for(int q=0;q<Pack;++q)
            b[q]=load_mx_b(a.x,K,min((base+q)*8+g,a.rows-1),j);
        #pragma unroll
        for(int f=0;f<F;++f) {
            const uint4 v=data[j*32+f*K];
            const unsigned s=scales[(j/4)*16+f*(K/8)]>>(8*(j&3));
            const AFrag frag{v.x,v.y,v.z,v.w,s};
            #pragma unroll
            for(int q=0;q<Pack;++q) {
                float4 dot{};
                mx_mma<false>(dot,frag,b[q]);
                shared_center::merge(total[q][f],energy[q][f],dot);
            }
        }
    }
    #pragma unroll
    for(int q=0;q<Pack;++q)if(base+q<panels) {
        const int row=8*(base+q)+2*p;
        const auto u=total[q][0],v=total[q][F-1],r=energy[q][0],s=energy[q][F-1];
        const unsigned even=store<First>(a,row,tile*16,{u.x,u.z,v.x,v.z},{r.x,r.z,s.x,s.z});
        const unsigned odd=store<First>(a,row+1,tile*16,{u.y,u.w,v.y,v.w},{r.y,r.w,s.y,s.w});
        if(!lane)a.mask[unit*panels+base+q]=uint8_t(even|(odd<<4));
    }
}

// Each group of 32 rows compacts independent work in registers. The
// four rows sharing a warp have identical arithmetic policy and column.
// Each nonzero product in a selected row is issued exactly once.
template<bool First,bool All>
__global__ void source_order(Call a,Plan info) {
    constexpr int K=First?width:hidden_dim,F=First?2:1,N=First?hidden_dim:width;
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const auto span=collective::slice(info,a.rows);
    const int groups=((info.offsets?info.hi:a.rows)+3)/4;
    const int work=4*blockIdx.x+threadIdx.x/32,unit=work/groups,tile=unit*F;
    const int index=work%groups;
    if(tile>=N/16 || span.begin+index*4>=span.end)return;
    int src=span.begin+index*4+g/2,dst=span.begin+index*4+p;
    if constexpr(!All) {
        const int first=span.begin+(index/8)*32,test=first+lane;
        const bool active=test<span.end && (a.mask[unit*((a.rows+7)/8)+test/8] &
                                (1u<<((test%8)/2+4*(test&1))));
        const unsigned selected=__ballot_sync(full,active);
        const int count=__popc(selected),off=(index&7)*4;
        if(off>=count)return;
        src=first+int(__fns(selected,0,1+off+g/2));
        dst=first+int(__fns(selected,0,1+off+p));
        if(off+g/2>=count)src=first;
        if(off+p>=count)dst=span.end;
    }
    src=min(src,span.end-1);
    const unsigned mask=0xffu<<(8*(g&1));
    const auto* data=reinterpret_cast<const uint4*>(a.w.data)+tile*K+lane;
    const auto* scales=reinterpret_cast<const unsigned*>(a.w.scale)+tile*(K/8)+2*g+(p&1);
    const int step=mx8_plan(span.logical,N,K);
    float2 total[F]={};
    #pragma unroll 1
    for(int base=0;base<K/32;base+=step) {
        float2 local[F]={};
        const int stop=min(K/32,base+step);
        #pragma unroll 1
        for(int j=base;j<stop;++j) {
            AFrag w[F];
            #pragma unroll
            for(int f=0;f<F;++f) {
                const auto v=data[j*32+f*K];
                const unsigned sc=scales[(j/4)*16+f*(K/8)]>>(8*(j&3));
                w[f]=AFrag{v.x,v.y,v.z,v.w,sc};
            }
            const auto b=load_mx_b(a.x,K,src,j);
            #pragma unroll
            for(int u=0;u<16;++u) {
                const bool own=(u&7)/2==p;
                const unsigned bit=mask<<((u&1)*16);
                const BFrag z{(own && u<8)?(b.lo&bit):0,(own && u>=8)?(b.hi&bit):0,b.scale};
                #pragma unroll
                for(int f=0;f<F;++f) {
                    float4 v{};
                    mx_mma<false>(v,w[f],z);
                    local[f].x+=v.x;local[f].y+=v.z;
                    local[f].x+=v.y;local[f].y+=v.w;
                }
            }
        }
        #pragma unroll
        for(int f=0;f<F;++f){total[f].x+=local[f].x;total[f].y+=local[f].y;}
    }
    if constexpr(First) {
        emit_activation<false>(total[0].x,total[0].y,total[1].x,total[1].y,
                          dst<span.end?dst:-1,N,tile*16,a.data,a.scale);
    } else if(dst<span.end) {
        bf* out=a.ready+dst*N+tile*16+g;
        out[0]=bf16(total[0].x);out[8]=bf16(total[0].y);
    }
}
template<bool First>
cudaError_t compute(Call a,Plan info,cudaStream_t s,bool all) {
    constexpr int K=First?width:hidden_dim,N=First?hidden_dim:width;
    constexpr int units=First?hidden_dim/32:width/16;
    if(!all) {
        constexpr int Pack=1;
        const int jobs=((a.rows+8*Pack-1)/(8*Pack))*units;
        estimate<First,Pack><<<(jobs+3)/4,128,0,s>>>(a);
        if(auto e=cudaGetLastError();e!=cudaSuccess)return e;
    }
    if(collective::uniform(info,N,K))info={nullptr,1,info.lo,info.hi};
    const int groups=((info.offsets?info.hi:a.rows)+3)/4;
    const dim3 grid((groups*units+3)/4,info.count);
    if(all)source_order<First,true><<<grid,128,0,s>>>(a,info);
    else source_order<First,false><<<grid,128,0,s>>>(a,info);
    return cudaGetLastError();
}
} // namespace short_mx
// K128 chunks are independent. The inner 128 products of every
// router entry always use the checkpoint's original FP32 FMA order.
// No packed gate is required in either precision mode.
namespace short_gate {
using collective::Plan;
using physical_panels::Output;
template<int R>
__global__ void gate_rows(const bf* x,const float* gate,float* logits,int rows) {
    constexpr int Segments=width/128,Stride=(R|1)*8;
    static_assert(Segments==24 && (R==1||R==2||R==4||R==8));
    const int tid=threadIdx.x,id=tid&7,part=tid/8;
    const int first=blockIdx.y*R,col=blockIdx.x*8+id;
    float dot[R]={};
    #pragma unroll 4
    for(int base=0;base<128;base+=8) {
        const int u=part*128+base;
        const auto* w=reinterpret_cast<const float4*>(gate+col*width+u);
        const auto a=w[0],b=w[1];
        #pragma unroll
        for(int i=0;i<R;++i) {
            const auto v=*reinterpret_cast<const uint4*>(x+min(first+i,rows-1)*width+u);
            float q=dot[i];
            q=__fmaf_rn(__uint_as_float(v.x<<16),a.x,q);
            q=__fmaf_rn(__uint_as_float(v.x&0xffff0000u),a.y,q);
            q=__fmaf_rn(__uint_as_float(v.y<<16),a.z,q);
            q=__fmaf_rn(__uint_as_float(v.y&0xffff0000u),a.w,q);
            q=__fmaf_rn(__uint_as_float(v.z<<16),b.x,q);
            q=__fmaf_rn(__uint_as_float(v.z&0xffff0000u),b.y,q);
            q=__fmaf_rn(__uint_as_float(v.w<<16),b.z,q);
            dot[i]=__fmaf_rn(__uint_as_float(v.w&0xffff0000u),b.w,q);
        }
    }
    __shared__ float acc[Segments][Stride];
    #pragma unroll
    for(int i=0;i<R;++i) acc[part][i*8+id]=dot[i];
    __syncthreads();
    if(tid<R*8 && first+part<rows) {
        float y=0.f;
        #pragma unroll
        for(int j=0;j<Segments;++j)y=__fadd_rn(y,acc[j][tid]);
        logits[(first+part)*experts+col]=y;
    }
}

template<int Pack>
__global__ void latent(const bf* x,const bf* w,uint8_t* out,uint8_t* scales,int rows,
                       unsigned alignment,Plan info) {
    const auto span=collective::slice(info,rows);
    const int groups=((info.offsets?info.hi:rows)+8*Pack-1)/(8*Pack);
    const int task=blockIdx.x*4+threadIdx.x/32;
    const int col=task/groups*32,first=span.begin+(task%groups)*8*Pack;
    if(col>=latent_dim||first>=span.end)return;
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3;
    const bool half=alignment==2 && span.logical>32;
    const int chunk=alignment==16 || (alignment>=4 && span.logical<=32)?256:192;
    float4 total[Pack][2]={};
    #pragma unroll 1
    for(int j=0;j<width;j+=chunk) {
        float4 part[Pack][2]={};
        #pragma unroll 2
        for(int i=0;i<chunk;i+=16) {
            const int k=j+i+p*2;
            #pragma unroll
            for(int r=0;r<Pack;++r) {
                const auto* row=x+min(first+8*r+g,span.end-1)*width+k;
                const unsigned lo=bf_pair(row),hi=bf_pair(row+8);
                #pragma unroll
                for(int f=0;f<2;++f) {
                    const int c=col+g+16*f;
                    if(half) {
                        hmma_k8<width>(part[r][f],w,c,k,lo);
                        hmma_k8<width>(part[r][f],w,c,k+8,hi);
                    } else hmma_b<width>(part[r][f],w,c,k,lo,hi);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<Pack;++r) {
            mx_append(total[r][0],part[r][0]);mx_append(total[r][1],part[r][1]);
        }
    }
    #pragma unroll
    for(int r=0;r<Pack;++r) {
        const int t=first+8*r+2*p;
        const auto a=total[r][0],b=total[r][1];
        store_latent(a.x,a.z,b.x,b.z,t,span.end,col,nullptr,out,scales);
        store_latent(a.y,a.w,b.y,b.w,t+1,span.end,col,nullptr,out,scales);
    }
}

template<int Pack>
__global__ void up_bf(const bf* x,const bf* w,Output out,int rows,unsigned alignment,Plan info) {
    const auto span=collective::slice(info,rows);
    const int groups=((info.offsets?info.hi:rows)+8*Pack-1)/(8*Pack);
    const int task=blockIdx.x*4+threadIdx.x/32;
    const int col=task/groups*16,first=span.begin+(task%groups)*8*Pack;
    if(col>=width||first>=span.end)return;
    const int g=(threadIdx.x&31)>>2,p=threadIdx.x&3;
    float4 total[Pack]={};
    if(alignment==2) {
        const int chunk=span.logical<=32 ? 64:128;
        #pragma unroll 1
        for(int j=0;j<latent_dim;j+=chunk) {
            float4 part[Pack]={};
            #pragma unroll 4
            for(int i=0;i<chunk;i+=8) {
                const int k=j+i+p*2;
                #pragma unroll
                for(int r=0;r<Pack;++r) {
                    const auto* row=x+min(first+8*r+g,span.end-1)*latent_dim+k;
                    hmma_k8<latent_dim>(part[r],w,col+g,k,bf_pair(row));
                }
            }
            #pragma unroll
            for(int r=0;r<Pack;++r)mx_append(total[r],part[r]);
        }
    } else {
        #pragma unroll 4
        for(int j=0;j<latent_dim;j+=16) {
            const int k=j+p*2;
            #pragma unroll
            for(int r=0;r<Pack;++r) {
                const auto* row=x+min(first+8*r+g,span.end-1)*latent_dim+k;
                hmma_b<latent_dim>(total[r],w,col+g,k,bf_pair(row),bf_pair(row+8));
            }
        }
    }
    #pragma unroll
    for(int r=0;r<Pack;++r)
        physical_panels::write4(out,first+8*r+2*p,col+g,span.end,total[r]);
}

template<bool Down>
inline Plan split(Plan p,unsigned align) {
    const bool uniform=p.lo>32 || p.hi<=32 || (Down ? align==16 : align!=2);
    if(uniform)return {nullptr,1,p.lo,p.hi};
    return p;
}
template<int R>
cudaError_t gate(const bf* x,const Hbm5MoeWeights& w,const Layout& a,int rows,cudaStream_t s) {
    gate_rows<R><<<dim3(experts/8,(rows+R-1)/R),192,0,s>>>(x,w.gate,a.logits,rows);
    return cudaGetLastError();
}
template<int Pack,bool L4>
cudaError_t down(const bf* x,const Hbm5MoeWeights& w,Hbm5Fp8W lane,const Layout& a,int rows,
                 unsigned align,Plan info,cudaStream_t s,float radius) {
    const auto first=split<true>(info,align);
    static_assert(!L4);
    {
        const int groups=((first.offsets?first.hi:rows)+8*Pack-1)/(8*Pack);
        latent<Pack><<<dim3(groups*(latent_dim/32)/4,first.count),128,0,s>>>(
            x,static_cast<const bf*>(w.down),a.x,a.sx,rows,align,first);
    }
    return cudaGetLastError();
}
template<int Pack,bool L4>
cudaError_t up(const Hbm5MoeWeights& w,Hbm5Fp8W mat,const Layout& a,Output out,int rows,
               unsigned align,Plan info,cudaStream_t s,float radius) {
    const auto last=split<false>(info,align);
    static_assert(!L4);
    {
        const int groups=((last.offsets?last.hi:rows)+8*Pack-1)/(8*Pack);
        up_bf<Pack><<<dim3(groups*(width/16)/4,last.count),128,0,s>>>(
            a.normalized,static_cast<const bf*>(w.up),out,rows,align,last);
        return cudaGetLastError();
    }
}
} // namespace short_gate

namespace short_panels {
using collective::Plan;
using physical_panels::Output;
static_assert(physical_panels::bytes<width>(1)+hidden_dim/32<=2*top*latent_dim);
static_assert(physical_panels::bytes<latent_dim>(1)+width/16<=2*top*latent_dim);
static_assert(2*width<=top*hidden_dim);

// Before routed execution the projected buffer can hold the complete
// short projection scratch and its shared-selection bitmap. The same
// region is available again after sum_norm. The BF16 shared result uses
// the expired W1 activation region until the final wide-stream update.
template<bool L4>
cudaError_t run(const bf* x,Hbm5Mx8 input,const Hbm5MoeWeights& w,Hbm5MoeTurbo turbo,
                Hbm5Fp8W lane,Hbm5Mx8 original_w1,Hbm5WideWrite wr,int rows,unsigned align,Plan info,
                void* workspace,cudaStream_t s) {
    const Layout a(workspace,rows,{});
    auto* ready=reinterpret_cast<bf*>(a.hidden);
    auto* mask=reinterpret_cast<uint8_t*>(a.projected);
    constexpr float tolerance=128.f*0x1p-24f;
    constexpr float digit=128.f*0x1p-24f;
    cudaError_t err;
    if (!L4 && rows<128) {
        // Keep the fused normal input for short source windows. It consumes
        // original row-major shared W1, while the output reads tiled W2.
        if (info.count==1) {
            auto source=w;
            source.shared.w1=original_w1;
            err=prologue<1,L4,L4>(x,source,turbo,input,a,false,rows,s,align,false,L4?2:0,false);
        } else {
            Plan first=info;
            if ((info.lo>32 || info.hi<=32 || align==16) && collective::uniform(info,hidden_dim,width))
                first={nullptr,1,info.lo,info.hi};
            const int height=first.offsets ? first.hi:rows;
            const int tiles=(L4 ? height:(height+7)/8)*(experts/16)+((height+7)/8)*(hidden_dim/32);
            together::inputs<L4><<<dim3(tile_blocks<1>(tiles),first.count),tile_threads<1>(),0,s>>>(
                x,w.gate,static_cast<const bf*>(w.down),turbo.down,a.logits,a.x,a.sx,
                input,original_w1,a.shared_hidden,a.shared_scales,rows,align,first);
            err=cudaGetLastError();
        }
        if(err!=cudaSuccess)return err;
    } else {
        err=short_gate::gate<8>(x,w,a,rows,s);
        if(err!=cudaSuccess)return err;
        err=short_gate::down<1,L4>(x,w,lane,a,rows,align,info,s,digit);
        if(err!=cudaSuccess)return err;
        err=short_mx::compute<true>({input,w.shared.w1,a.shared_hidden,a.shared_scales,nullptr,
            mask+physical_panels::bytes<width>(rows),rows,tolerance},info,s,false);
        if(err!=cudaSuccess)return err;
    }
    err=target_routes(a,w.router_bias,rows,s);
    if(err!=cudaSuccess)return err;
    err=short_span::execute(w.experts,a,rows,info,s);
    if(err!=cudaSuccess)return err;
    sum_norm_kernel<<<rows,256,0,s>>>(a.projected,a.weights,static_cast<const bf*>(w.latent_norm),
                                     a.normalized,nullptr,rows);
    if ((err=cudaGetLastError())!=cudaSuccess)return err;
    err=short_mx::compute<false>({{a.shared_hidden,a.shared_scales},w.shared.w2,nullptr,nullptr,
        ready,mask+physical_panels::bytes<latent_dim>(rows),rows,tolerance},info,s,false);
    if(err!=cudaSuccess)return err;
    const Output out{ready,nullptr,nullptr,wr};
    return short_gate::up<1,L4>(w,turbo.up,a,out,rows,align,info,s,digit);
}
} // namespace short_panels
