// LiteTree v2. Only confirmed, unshifted target rows enter this ring.
// No speculative hidden, router or MoE operand is used by a light step.
namespace g4 {
constexpr int L=1024, lags=32, heads=8, head=L/heads;
__global__ void __launch_bounds__(256) fuse_target(const int* ids,const bf* table,
        const bf* hidden,const bf* fuse,bf* dest,Images images,int* errors) {
    const int row=blockIdx.x,tid=threadIdx.x;
    DecodeRms a,e;
    a.load(hidden+row*K);
    e.load(input_embedding(row,ids,table,images,errors));
    __shared__ float sums[2][256];
    sums[0][tid]=a.lanes();
    sums[1][tid]=e.lanes();
    __syncthreads();
    float x=DecodeRms::scale(sums[0]),y=DecodeRms::scale(sums[1]);
    #pragma unroll
    for (int j=0;j<3;++j) {
        int i=tid+j*256;
        auto ax=reinterpret_cast<const RmsVec4*>(fuse)[i];
        auto ex=reinterpret_cast<const RmsVec4*>(fuse+K)[i];
        RmsVec4 m;
        #pragma unroll
        for (int k=0;k<4;++k) {
            float u=__fmul_rn(f32(a.v[j].x[k])*x,f32(ax.x[k]));
            float v=__fmul_rn(f32(e.v[j].x[k])*y,f32(ex.x[k]));
            m.x[k]=bf16(__fadd_rn(u,v));
        }
        reinterpret_cast<RmsVec4*>(dest+row*K)[i]=m;
    }
}
__global__ void publish_ring(const int* slots,const int* pos,const bf* features,bf* ring) {
    int i=blockIdx.x,p=pos[i];
    if (p<0) return;
    const int dst=slots[i]*lags+(p&31);
    reinterpret_cast<uint4*>(ring+dst*L)[threadIdx.x]=
        reinterpret_cast<const uint4*>(features+i*L)[threadIdx.x];
}
__global__ void causal_conv(const int* slots,const Sequence* seq,const bf* ring,
                            const bf* filter,bf* conv) {
    const int b=blockIdx.x,slot=slots[b],end=seq[slot].length;
    const bf* h=ring+slot*lags*L;
    for (int i=threadIdx.x;i<L;i+=blockDim.x) {
        float z=0;
        const auto a=reinterpret_cast<const RmsVec4*>(filter)[i];
        #pragma unroll
        for (int k=0;k<4;++k) {
            int p=end-4+k;
            if (p>=0) z=__fadd_rn(z,__fmul_rn(f32(h[(p&31)*L+i]),f32(a.x[k])));
        }
        conv[b*L+i]=bf16(z);
    }
}
__global__ void local_attend(const int* slots,const Sequence* seq,const bf* ring,
        const bf* conv,const bf* query,const bf* bias,bf* output) {
    const int b=blockIdx.y,slot=slots[b],end=seq[slot].length;
    const int h=blockIdx.x,t=threadIdx.x,warp=t>>5,lane=t&31;
    const bf* history=ring+slot*lags*L+h*head;
    __shared__ float scores[lags];
    #pragma unroll
    for (int j=0;j<4;++j) {
        int lag=j*8+warp;
        float dot=0.f;
        if (lag<end) {
            auto k=reinterpret_cast<const RmsVec4*>(history+((end-1-lag)&31)*L)[lane];
            auto q=reinterpret_cast<const RmsVec4*>(query+b*L+h*head)[lane];
            #pragma unroll
            for (int v=0;v<4;++v) dot=fmaf(f32(k.x[v]),f32(q.x[v]),dot);
            dot=warp_sum(dot);
        }
        if (!lane) scores[lag]=lag<end ? dot*0.08838834764831844f+f32(bias[h*32+lag]):-CUDART_INF_F;
    }
    __syncthreads();
    if (!warp) {
        float peak=scores[lane];
        #pragma unroll
        for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
        float r=expf(scores[lane]-peak);
        scores[lane]=r/warp_sum(r);
    }
    __syncthreads();
    if (t<head) {
        float value=0.f;
        for (int j=0;j<min(end,lags);++j)
            value=fmaf(scores[j],f32(history[((end-1-j)&31)*L+t]),value);
        const int i=b*L+h*head+t;
        output[i]=bf16(__fadd_rn(f32(conv[i]),value));
    }
}
__global__ void __launch_bounds__(256) mix_five(const int* ids,const bf* table,const bf* anchor,
        const bf* z0,const bf* context,const bf* parent,const bf* mix,bf* out,
        float* residual,int fan,int* errors) {
    const int row=blockIdx.x,off=row*K,t=threadIdx.x;
    DecodeRms x[5];
    x[0].load(anchor+off);
    x[1].load(z0+off);
    x[2].load(context+row/fan*K);
    x[3].load(parent+off);
    x[4].load(input_embedding(row,ids,table,{},errors));
    __shared__ float sums[5][256];
    #pragma unroll
    for (int j=0;j<5;++j) sums[j][t]=x[j].lanes();
    __syncthreads();
    float scales[5];
    #pragma unroll
    for (int j=0;j<5;++j) scales[j]=DecodeRms::scale(sums[j]);
    #pragma unroll
    for (int j=0;j<3;++j) {
        const int i=t+256*j;
        float acc[4]={};
        #pragma unroll
        for (int u=0;u<5;++u) {
            auto m=reinterpret_cast<const RmsVec4*>(mix+u*K)[i];
            #pragma unroll
            for (int k=0;k<4;++k) {
                float v=__fmul_rn(f32(x[u].v[j].x[k]),scales[u]);
                acc[k]=__fadd_rn(acc[k],__fmul_rn(v,f32(m.x[k])));
                if (u==3) residual[off+i*4+k]=v;
            }
        }
        RmsVec4 r;
        #pragma unroll
        for (int k=0;k<4;++k) r.x[k]=bf16(acc[k]);
        reinterpret_cast<RmsVec4*>(out+off)[i]=r;
    }
}
} // namespace g4

cudaError_t lite_write(const int* ids,const uint16_t* embedding,const uint16_t* hidden,
        const uint16_t* fuse,const uint16_t* in,const int* slots,const int* pos,
        uint16_t* mixed,uint16_t* features,uint16_t* ring,int rows,Images images,int* errors,cudaStream_t s) {
    if (!ids || !embedding || !hidden || !fuse || !in || !slots || !pos ||
        !mixed || !features || !ring || !errors || rows<1) return cudaErrorInvalidValue;
    g4::fuse_target<<<rows,256,0,s>>>(ids,ptr_bf(embedding),ptr_bf(hidden),ptr_bf(fuse),
                                      ptr_bf(mixed),images,errors);
    auto e=g4::linear<K,g4::L,8,g4::Finish::linear>(mixed,in,features,rows,s);
    if (e!=cudaSuccess) return e;
    g4::publish_ring<<<rows,g4::L/8,0,s>>>(slots,pos,ptr_bf(features),ptr_bf(ring));
    return cudaPeekAtLastError();
}

cudaError_t lite_context(const int* slots,const Sequence* seq,const uint16_t* ring,
        const uint16_t* filter,const uint16_t* weight,const uint16_t* bias,const uint16_t* out,
        uint16_t* conv,uint16_t* query,uint16_t* value,uint16_t* context,int batch,cudaStream_t s) {
    if (batch<1 || !slots || !seq || !ring || !filter || !weight || !bias ||
        !out || !conv || !query || !value || !context) return cudaErrorInvalidValue;
    g4::causal_conv<<<batch,256,0,s>>>(slots,seq,ptr_bf(ring),ptr_bf(filter),ptr_bf(conv));
    auto e=g4::linear<g4::L,g4::L,8,g4::Finish::linear>(conv,weight,query,batch,s);
    if (e!=cudaSuccess) return e;
    g4::local_attend<<<dim3(8,batch),256,0,s>>>(slots,seq,ptr_bf(ring),ptr_bf(conv),ptr_bf(query),
                                               ptr_bf(bias),ptr_bf(value));
    return g4::linear<g4::L,K,4,g4::Finish::linear>(value,out,context,batch,s);
}

cudaError_t lite_v2(const int* ids,const uint16_t* embedding,const uint16_t* anchor,
        const uint16_t* z0,const uint16_t* context,const uint16_t* parent,const uint16_t* mix,
        const uint16_t* const* down,const uint16_t* const* up,const uint16_t* gate,
        const uint16_t* norm,uint16_t* mixed,uint16_t* bottle,float* residual,uint16_t* out,
        int rows,int fan,int* errors,cudaStream_t s) {
    if (rows<1 || fan<1 || rows%fan || !context || !residual || !out || !errors || !ids ||
        !g4::pointers<8>(embedding,anchor,z0,parent,mix,gate,norm,mixed,bottle) ||
        !down || !up || !g4::pointers<8>(down[0],down[1],up[0],up[1])) return cudaErrorInvalidValue;
    g4::mix_five<<<rows,256,0,s>>>(ids,ptr_bf(embedding),ptr_bf(anchor),ptr_bf(z0),ptr_bf(context),
                        ptr_bf(parent),ptr_bf(mix),ptr_bf(mixed),residual,fan,errors);
    for (int i=0;i<2;++i) {
        auto e=g4::linear<K,1536,8,g4::Finish::relu2>(mixed,down[i],bottle,rows,s);
        if (e!=cudaSuccess) return e;
        e=g4::linear<1536,K,4,g4::Finish::linear>(bottle,up[i],mixed,rows,s);
        if (e!=cudaSuccess) return e;
        if (!i) g4::finish<true><<<rows,256,0,s>>>(residual,ptr_bf(mixed),ptr_bf(gate),nullptr,ptr_bf(mixed));
        else g4::finish<false><<<rows,256,0,s>>>(residual,ptr_bf(mixed),ptr_bf(gate+K),ptr_bf(norm),ptr_bf(out));
    }
    return cudaPeekAtLastError();
}
