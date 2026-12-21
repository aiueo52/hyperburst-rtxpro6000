#pragma once
// Ordered short decode attention. Every tile carries the cumulative
// maximum from earlier 64-key splits. Only the transient logits and
// slot metadata may be overwritten as the outputs become ready.
namespace focus {
struct Data {
    int phys[64];
    float4 scale[64];
    float logits[64],weights[64];
    float mass,ratio;
};
template<bool Draft>
__device__ __forceinline__ float4 scales(Pages p,int ix) {
    if constexpr(Draft)return make_float4(1,1,1,1);
    return ix<0?make_float4(0,0,0,0):*reinterpret_cast<const float4*>(p.kv+size_t(ix)*528+512);
}
template<bool Draft>
__device__ __forceinline__ void locate(Pages p,int row,int n,int active,int base,const int* ids,Data& d) {
    int k=threadIdx.x;
    if(k<64) {
        int ix=-1;
        if(k<active) {
            int id=ids[size_t(row)*topk+base+k];
            if(unsigned(id)<unsigned(n))ix=slot<Draft>(p,row,id);
            else atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
        }
        d.phys[k]=ix;d.scale[k]=scales<Draft>(p,ix);
    }
}
template<bool Draft,int Roles>
__device__ __forceinline__ void scores(Pages p,const bf* query,int row,int head,
                                      bool single,Data& d) {
    static_assert(Roles==2||Roles==4||Roles==8);
    const bf* q=query+size_t(row)*4096+head*256;
    const int tid=threadIdx.x,k=tid/Roles,lane=tid%Roles;
    if(single){
        if(tid<64)d.logits[tid]=-CUDART_INF_F;
        __syncthreads();
        if(tid<32 && d.phys[0]>=0) {
            float x=0;
            #pragma unroll
            for(int j=0;j<16;j+=2){
                int c=(tid%16)*16+j;
                unsigned a=pair(q+c),b=read_pair<Draft>(p.kv,d.phys[0],c,d.scale[0]);
                x=__fmaf_rn(low_bf(a),low_bf(b),x);
                x=__fmaf_rn(high_bf(a),high_bf(b),x);
            }
            #pragma unroll
            for(int j=8;j;j/=2)x=__fadd_rn(x,__shfl_xor_sync(mask,x,j,16));
            if(!tid)d.logits[0]=__fmul_rn(x,0.09016844005556021f);
        }
        return;
    }
    constexpr int span=16/Roles;
    float sums[span]={};
    const int ix=d.phys[k];
    if(ix>=0) {
        const auto scale=d.scale[k];
        #pragma unroll 2
        for(int j=0;j<256;j+=16){
            #pragma unroll
            for(int b=0;b<span;b+=2){
                int i=j+lane*span+b;
                unsigned a=pair(q+i),v=read_pair<Draft>(p.kv,ix,i,scale);
                sums[b]=__fmaf_rn(low_bf(a),low_bf(v),sums[b]);
                sums[b+1]=__fmaf_rn(high_bf(a),high_bf(v),sums[b+1]);
            }
        }
    }
    float x=0;
    #pragma unroll
    for(int u=0;u<Roles;++u){
        #pragma unroll
        for(int i=0;i<span;++i)x=__fadd_rn(x,__shfl_sync(mask,sums[i],u,Roles));
    }
    if(!lane)d.logits[k]=ix<0?-CUDART_INF_F:__fmul_rn(x,0.09016844005556021f);
}
__device__ __forceinline__ float peak(float x) {
    #pragma unroll
    for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_xor_sync(mask,x,d));
    return x;
}
__device__ __forceinline__ float soft(Data& d,float running) {
    int lane=threadIdx.x;
    float x=d.logits[lane],y=d.logits[lane+32];
    float next=fmaxf(running,peak(fmaxf(x,y)));
    float a=x==-CUDART_INF_F?0.f:exp2f(x-next);
    float b=y==-CUDART_INF_F?0.f:exp2f(y-next);
    d.weights[lane]=__bfloat162float(__float2bfloat16_rn(a));
    d.weights[lane+32]=__bfloat162float(__float2bfloat16_rn(b));
    float mass=warp_sum(__fadd_rn(a,b));
    if(!lane){
        d.mass=mass;
        d.ratio=running==-CUDART_INF_F?0.f:exp2f(running-next);
    }
    return next;
}
template<bool Draft,int Vec>
__device__ __forceinline__ float2 values(Pages p,Data& d,int active) {
    const int stride=active>=63?16:(active+1)/2;
    float2 total{};
    #pragma unroll 1
    for(int j=0;j<active;j+=stride){
        float2 sub{};
        int stop=min(j+stride,active);
        #pragma unroll Vec
        for(int i=j;i<stop;++i) {
            unsigned z=read_pair<Draft>(p.kv,d.phys[i],256+2*threadIdx.x,d.scale[i]);
            float w=d.weights[i];
            sub.x=__fmaf_rn(w,low_bf(z),sub.x);
            sub.y=__fmaf_rn(w,high_bf(z),sub.y);
        }
        total.x=__fadd_rn(total.x,sub.x);
        total.y=__fadd_rn(total.y,sub.y);
    }
    return total;
}
template<bool Draft,int Roles>
__global__ void __launch_bounds__(Roles*64) scan(Pages p,const bf* query,const int* ids,float* partial,int splits) {
    int tid=threadIdx.x,row=blockIdx.y,head=blockIdx.z;
    int n=length(p,row),start=blockIdx.x*tile,active=min(tile,min(n,topk)-start);
    if(active<=0)return;
    __shared__ Data data;
    locate<Draft>(p,row,n,active,start,ids,data);
    __syncthreads();
    scores<Draft,Roles>(p,query,row,head,active==1&&start>0,data);
    __syncthreads();
    float* page=partial+(size_t(row)*splits+blockIdx.x)*split_width;
    float* tmp=page+head*256;
    if(tid<64){
        tmp[tid]=data.logits[tid];
        tmp[64+tid]=__int_as_float(data.phys[tid]);
        if constexpr(!Draft){tmp[128+tid]=data.scale[tid].z;tmp[192+tid]=data.scale[tid].w;}
    }
    if(tid<32){
        float v=peak(fmaxf(data.logits[tid],data.logits[tid+32]));
        if(!tid)page[peak_start+head]=v;
    }
}
template<bool Draft>
__device__ __forceinline__ void restore(const float* tmp,Data& data){
    int k=threadIdx.x;
    if(k<64){
        data.logits[k]=tmp[k];
        data.phys[k]=__float_as_int(tmp[k+64]);
        if constexpr(!Draft)data.scale[k]={0,0,tmp[k+128],tmp[k+192]};
        else data.scale[k]={1,1,1,1};
    }
}
template<bool Draft,int Roles,bool Joined,int Vec>
__global__ void __launch_bounds__(Roles*64) stream(Pages p,const bf* query,const int* ids,
                               float* partial,bf* result,int stride) {
    int tid=threadIdx.x,row=blockIdx.y,head=blockIdx.x;
    int n=length(p,row),count=min(n,topk);
    __shared__ Data data;
    float running=-CUDART_INF_F,den=0;
    float2 val{};
    #pragma unroll 1
    for(int j=0;j<count;j+=64){
        int active=min(tile,count-j);
        if constexpr(Joined){
            locate<Draft>(p,row,n,active,j,ids,data);
            __syncthreads();
            scores<Draft,Roles>(p,query,row,head,active==1&&j>0,data);
        }else{
            const float* page=partial+(size_t(row)*stride+j/64)*split_width;
            restore<Draft>(page+head*256,data);
        }
        __syncthreads();
        if(tid<32)running=soft(data,running);
        __syncthreads();
        if(tid<128){
            float2 v=values<Draft,Vec>(p,data,active);
            den=__fadd_rn(__fmul_rn(den,data.ratio),data.mass);
            val.x=__fadd_rn(__fmul_rn(val.x,data.ratio),v.x);
            val.y=__fadd_rn(__fmul_rn(val.y,data.ratio),v.y);
        }
        __syncthreads();
    }
    if(tid<128){
        if(n&&(!isfinite(den)||!isfinite(val.x)||!isfinite(val.y)||den<=0))
            atomicOr(p.errors,HBM5_DSA_NONFINITE);
        auto* out=result+size_t(row)*4096+head*256+2*tid;
        out[0]=__float2bfloat16_rn(den>0?val.x/den:0.f);
        out[1]=__float2bfloat16_rn(den>0?val.y/den:0.f);
    }
}
template<bool Draft>
__global__ void pv(Pages p,float* partial,int stride){
    int tid=threadIdx.x,row=blockIdx.y,head=blockIdx.z;
    int n=length(p,row),start=blockIdx.x*tile,active=min(tile,min(n,topk)-start);
    if(active<=0)return;
    float* base=partial+size_t(row)*stride*split_width;
    float* page=base+blockIdx.x*split_width;
    float* tmp=page+head*256;
    __shared__ Data data;
    restore<Draft>(tmp,data);
    __syncthreads();
    if(tid<32){
        float prior=tid<int(blockIdx.x)?base[tid*split_width+peak_start+head]:-CUDART_INF_F;
        soft(data,peak(prior));
    }
    __syncthreads();
    float2 v=values<Draft,4>(p,data,active);
    if(!tid)page[mass_start+head]=data.mass;
    tmp[2*tid]=v.x;tmp[2*tid+1]=v.y;
}
template<bool Draft,int Passes,int Roles,int Vec>
inline cudaError_t run(Pages p,const bf* query,const int* ids,float* partial,bf* result,cudaStream_t s) {
    const int stride=splits(p.max_context);
    const dim3 grid(stride,p.tokens,16);
    if constexpr(Passes>=2){
        scan<Draft,Roles><<<grid,Roles*64,0,s>>>(p,query,ids,partial,stride);
        if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    }
    if constexpr(Passes==3){
        pv<Draft><<<grid,128,0,s>>>(p,partial,stride);
        if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
        combine<<<dim3(16,p.tokens),256,0,s>>>(p,partial,stride,result);
    }else{
        constexpr int threads=Passes==1?Roles:2;
        stream<Draft,threads,Passes==1,Vec><<<dim3(16,p.tokens),threads*64,0,s>>>(p,query,ids,partial,result,stride);
    }
    return cudaPeekAtLastError();
}
} // namespace focus
