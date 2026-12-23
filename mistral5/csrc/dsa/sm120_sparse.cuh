#pragma once
// Each row may select and rank a different subset of the prefix. Invert
// only the selector's unique IDs. Zero denotes absence and i+1 denotes
// rank i. Slots for the private suffix are resolved after the path test.
namespace prefix {
__global__ void invert(Pages p,const int* ids,uint16_t* rank) {
    const int row=blockIdx.x,tid=threadIdx.x,n=length(p,row);
    auto* map=rank+row*p.max_context;
    for(int i=tid;i<p.max_context;i+=blockDim.x)map[i]=0;
    __syncthreads();
    for(int i=tid;i<min(n,topk);i+=blockDim.x) {
        const int id=ids[row*topk+i];
        if(unsigned(id)<unsigned(n))map[id]=uint16_t(i+1);
        else atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
    }
}
// V is gathered in row-specific rank order, then broadcast to all sixteen
// heads. This retains every FP32 addition in the original order even when
// two logical positions exchange rank between adjacent queries.
__global__ void __launch_bounds__(512,2) selected_pv(Pages p,const int* ids,const float* logits,
                                                     float* partial) {
    constexpr int D=channels/2;
    const int t=threadIdx.x,lane=t&31,head=t>>5,c=lane%D,row=blockIdx.z;
    const int col=blockIdx.x*channels,start=blockIdx.y*64,n=depth(p,row,length(p,0)-1);
    const int count=min(64,min(n,topk)-start);
    if(count<=0)return;
    __shared__ int phys[64];
    __shared__ float4 scale[64];
    __shared__ float2 v[64][D];
    __shared__ float w[16][64];
    const float* a=logits+(row*32+int(blockIdx.y))*logit_stride+head*64;
    if(t<64) {
        int ix=-1;
        if(t<count) {
            const int id=ids[row*topk+start+t];
            if(unsigned(id)<unsigned(n))ix=slot<false>(p,row,id);
            else atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);
        }
        phys[t]=ix;scale[t]=focus::scales<false>(p,ix);
    }
    w[head][lane]=a[lane];w[head][lane+32]=a[lane+32];
    __syncthreads();
    #pragma unroll
    for(int i=t;i<64*D;i+=512) {
        const int k=i/D;
        const auto z=read_pair<false>(p.kv,phys[k],256+col+2*c,scale[k]);
        v[k][c]=make_float2(low_bf(z),high_bf(z));
    }
    __syncthreads();
    const int part=lane/16;
    float2 first{},second{};
    if(count>=63) {
        #pragma unroll
        for(int k=0;k<16;++k) {
            const int j=part*16+k;
            append(first,w[head][j],v[j][c]);
            if(j+32<count)append(second,w[head][j+32],v[j+32][c]);
        }
    } else {
        const int span=(count+1)/2;
        #pragma unroll 4
        for(int k=part*span;k<min(count,part*span+span);++k)
            append(first,w[head][k],v[k][c]);
    }
    first.x=__fadd_rn(first.x,__shfl_xor_sync(mask,first.x,16));
    first.y=__fadd_rn(first.y,__shfl_xor_sync(mask,first.y,16));
    if(count>=63) {
        const auto b=make_float2(__shfl_xor_sync(mask,second.x,16),__shfl_xor_sync(mask,second.y,16));
        first.x=__fadd_rn(__fadd_rn(first.x,second.x),b.x);
        first.y=__fadd_rn(__fadd_rn(first.y,second.y),b.y);
    }
    if(lane<16) {
        float* dst=partial+(row*32+int(blockIdx.y))*split_width;
        reinterpret_cast<float2*>(dst+head*256+col)[c]=first;
    }
}
template<int R>
inline cudaError_t sparse(Pages p,const bf* q,const int* ids,bf* out,float* partial,cudaStream_t stream) {
    auto* logits=partial+R*32*split_width;
    auto* rank=reinterpret_cast<uint16_t*>(logits+R*32*logit_stride);
    invert<<<R,256,0,stream>>>(p,ids,rank);
    if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
    qk<R,true><<<dim3((p.max_context+R+7)/8,16),R*keys*4,0,stream>>>(p,q,logits,32,rank);
    if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
    normalize<<<dim3(16,R),1024,0,stream>>>(p,logits,partial,32);
    if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
    selected_pv<<<dim3(256/channels,32,R),512,0,stream>>>(p,ids,logits,partial);
    if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
    combine<true><<<dim3(16,R),256,0,stream>>>(p,partial,32,out);
    return cudaPeekAtLastError();
}
} // namespace prefix
