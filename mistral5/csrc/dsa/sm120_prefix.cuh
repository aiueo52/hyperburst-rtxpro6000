#pragma once
// Shared-KV decode for a single target request. Physical suffix slots
// appear only in the last tiles. Causal visibility there comes from the
// inclusive tree path, while all earlier keys are broadcast unconditionally.
namespace prefix {
constexpr int keys=8,channels=32,logit_stride=16*64;
static_assert(tile==64 && topk==2048 && split_width>=logit_stride);
__device__ __forceinline__ int depth(Pages p,int row,int base) {
    const int n=length(p,row);
    if(n && (base<0 || n<=base || n-base>p.tokens ||
         (p.sequence && p.sequence[row]!=p.sequence[0]))) {
        atomicOr(p.errors,HBM5_DSA_BAD_ROW);
        return 0;
    }
    return n;
}

__device__ __forceinline__ float dot(const bf* q,const unsigned* a,int lane,bool tail) {
    const auto* x=reinterpret_cast<const uint2*>(q);
    const auto* y=reinterpret_cast<const uint2*>(a);
    float sums[4]={},special=0;
    if(__any_sync(mask,tail)) {
        // Only a final page of one key uses the reference's contiguous
        // groups. Four lanes retain the four disjoint XOR-4 partitions.
        #pragma unroll
        for(int u=0;u<4;++u) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                int i=4*(lane+4*u)+j;
                uint2 s=x[i],t=y[i];
                sums[u]=__fmaf_rn(low_bf(s.x),low_bf(t.x),sums[u]);
                sums[u]=__fmaf_rn(high_bf(s.x),high_bf(t.x),sums[u]);
                sums[u]=__fmaf_rn(low_bf(s.y),low_bf(t.y),sums[u]);
                sums[u]=__fmaf_rn(high_bf(s.y),high_bf(t.y),sums[u]);
            }
        }
        float v=__fadd_rn(__fadd_rn(sums[0],sums[2]),__fadd_rn(sums[1],sums[3]));
        v=__fadd_rn(v,__shfl_xor_sync(mask,v,2,4));
        v=__fadd_rn(v,__shfl_xor_sync(mask,v,1,4));
        special=v;
        #pragma unroll
        for(int i=0;i<4;++i)sums[i]=0;
    }
    #pragma unroll 4
    for(int j=0;j<64;j+=4) {
        uint2 s=x[j+lane],t=y[j+lane];
        sums[0]=__fmaf_rn(low_bf(s.x),low_bf(t.x),sums[0]);
        sums[1]=__fmaf_rn(high_bf(s.x),high_bf(t.x),sums[1]);
        sums[2]=__fmaf_rn(low_bf(s.y),low_bf(t.y),sums[2]);
        sums[3]=__fmaf_rn(high_bf(s.y),high_bf(t.y),sums[3]);
    }
    float z=0;
    #pragma unroll
    for(int r=0;r<4;++r) {
        #pragma unroll
        for(int i=0;i<4;++i)z=__fadd_rn(z,__shfl_sync(mask,sums[i],r,4));
    }
    return __fmul_rn(tail?special:z,0.09016844005556021f);
}

template<int R,bool Selected=false>
__global__ void __launch_bounds__(R*keys*4,2) qk(Pages p,const bf* query,float* logits,int stride,
                                                               const uint16_t* rank=nullptr) {
    const int base=length(p,0)-1,first=blockIdx.y*keys,head=blockIdx.x;
    if(base<0 || first>=base+R)return;
    const int t=threadIdx.x;
    __shared__ __align__(16) unsigned decoded[keys][130];
    __shared__ int phys[keys];
    __shared__ float4 scale[keys];
    if(t<keys) {
        int j=first+t,ix=-1;
        if(j<base)ix=slot<false>(p,0,j);
        else if(j-base<R && p.position[j-base]>=base)
            ix=slot<false>(p,j-base,p.position[j-base]);
        phys[t]=ix;
        scale[t]=focus::scales<false>(p,ix);
    }
    __syncthreads();
    #pragma unroll
    for(int i=t;i<keys*128;i+=R*keys*4) {
        const int k=i/128;
        decoded[k][i%128]=read_pair<false>(p.kv,phys[k],2*(i%128),scale[k]);
    }
    __syncthreads();
    const int k=t/(R*4),row=t/4%R,lane=t&3;
    const int n=depth(p,row,base),offset=first+k-base;
    int key=first+k;
    bool visible=key<n;
    if(offset>=0) {
        visible=offset<=row && (!p.tree_ancestors ||
               (tree_path(p,row)&(1u<<offset))!=0);
        key=visible?p.position[offset]:-1;
        visible=visible && key>=base && key<n;
    }
    if constexpr(Selected) {
        key=visible?int(rank[row*p.max_context+key])-1:-1;
        visible=key>=0;
    }
    const bool tail=n<=topk && n>1 && (n&63)==1 && key==n-1;
    const float q=dot(query+row*4096+head*256,decoded[k],lane,tail);
    if(!lane && visible)
        logits[(row*stride+key/64)*logit_stride+head*64+key%64]=phys[k]<0?-CUDART_INF_F:q;
}

__global__ void normalize(Pages p,float* logits,float* partial,int stride) {
    const int head=blockIdx.x,row=blockIdx.y,lane=threadIdx.x&31,split=threadIdx.x/32;
    const int n=depth(p,row,length(p,0)-1),count=n-split*64;
    __shared__ float peaks[32];
    float* a=logits+(row*stride+split)*logit_stride+head*64;
    float x=lane<count?a[lane]:-CUDART_INF_F;
    float y=lane+32<count?a[lane+32]:-CUDART_INF_F;
    float local=focus::peak(fmaxf(x,y));
    if(!lane)peaks[split]=local;
    __syncthreads();
    if(count<=0)return;
    float peak=focus::peak(lane<=split?peaks[lane]:-CUDART_INF_F);
    x=x==-CUDART_INF_F?0.f:exp2f(x-peak);
    y=y==-CUDART_INF_F?0.f:exp2f(y-peak);
    a[lane]=__bfloat162float(__float2bfloat16_rn(x));
    a[lane+32]=__bfloat162float(__float2bfloat16_rn(y));
    float mass=warp_sum(__fadd_rn(x,y));
    if(!lane) {
        float* page=partial+(row*stride+split)*split_width;
        page[peak_start+head]=local;
        page[mass_start+head]=mass;
    }
}

__device__ __forceinline__ void append(float2& x,float w,float2 y) {
    x.x=__fmaf_rn(w,y.x,x.x);
    x.y=__fmaf_rn(w,y.y,x.y);
}
template<int R,bool Inline,bool Single>
__global__ void __launch_bounds__(32*R,2) pv(Pages p,const float* logits,float* partial,int stride,bf* out) {
    constexpr int chunk=channels/2;
    const int t=threadIdx.x,lane=t%32,row=t/32,c=t%chunk;
    const int head=blockIdx.x/(256/channels),start=blockIdx.y*64;
    const int col=blockIdx.x%(256/channels)*channels;
    const int base=length(p,0)-1;
    if(base<0 || start>=base+R)return;
    const int prefix=min(64,max(0,base-start));
    const int count=min(64,depth(p,row,base)-start);
    __shared__ float2 v[64+R][chunk];
    __shared__ int indices[R][64];
    __shared__ float w[R][64];
    // One physical value tile is shared by R warps. A child in the
    // following page never reads a sibling on the previous one.
    for(int i=t;i<(64+R)*chunk;i+=32*R) {
        const int k=i/chunk;
        int ix=-1;
        if(k<prefix)ix=slot<false>(p,0,start+k);
        if(prefix<64 && k>=64) {
            int node=k-64,position=p.position[node];
            if(position>=start && position<start+64)
                ix=slot<false>(p,node,position);
        }
        unsigned z=read_pair<false>(p.kv,ix,256+col+2*c,focus::scales<false>(p,ix));
        v[k][c]=make_float2(low_bf(z),high_bf(z));
    }
    float* dst=partial+(row*stride+int(blockIdx.y))*split_width;
    float mass=0;
    if(count>0) {
        const float* a=logits+(row*stride+int(blockIdx.y))*logit_stride+head*64;
        float x=lane<count?a[lane]:-CUDART_INF_F;
        float y=lane+32<count?a[lane+32]:-CUDART_INF_F;
        if constexpr(Inline) {
            const float local=focus::peak(fmaxf(x,y));
            float peak=local;
            if constexpr(!Single) {
                for(int j=1;j<=int(blockIdx.y);++j) {
                    const float* b=a-j*logit_stride;
                    peak=fmaxf(peak,fmaxf(b[lane],b[lane+32]));
                }
                peak=focus::peak(peak);
            }
            x=x==-CUDART_INF_F?0.f:exp2f(x-peak);
            y=y==-CUDART_INF_F?0.f:exp2f(y-peak);
            mass=warp_sum(__fadd_rn(x,y));
            x=__bfloat162float(__float2bfloat16_rn(x));
            y=__bfloat162float(__float2bfloat16_rn(y));
            if constexpr(!Single)if(!lane && !col) {
                dst[peak_start+head]=local;
                dst[mass_start+head]=mass;
            }
        }
        w[row][lane]=x;
        w[row][lane+32]=y;
        if(prefix<64) {
            #pragma unroll
            for(int k=lane;k<64;k+=32) {
                int idx=k;
                if(k>=prefix && k<count) {
                    const int level=start+k-base;
                    int node=p.tree_ancestors?ancestor_at(tree_path(p,row),level):level;
                    if(unsigned(node)>=R) {atomicOr(p.errors,HBM5_DSA_BAD_SELECTION);node=0;}
                    idx=64+node;
                }
                indices[row][k]=idx;
            }
        }
    }
    __syncthreads();
    if(count<=0) {
        if constexpr(Single)if(lane<16) {
            bf* y=out+row*4096+head*256+col+2*c;
            y[0]=y[1]=__float2bfloat16_rn(0);
        }
        return;
    }
    const int part=lane/16;
    // Two half-warps form sections 0/1 and 2/3. Channels are independent.
    float2 first{},second{};
    if(prefix==64) {
        #pragma unroll
        for(int k=0;k<16;++k) {
            int i=part*16+k;
            append(first,w[row][i],v[i][c]);
            append(second,w[row][32+i],v[32+i][c]);
        }
    } else {
        const int span=count>=63?16:(count+1)/2;
        #pragma unroll 4
        for(int k=part*span;k<min(count,part*span+span);++k)
            append(first,w[row][k],v[indices[row][k]][c]);
        if(count>=63) {
            #pragma unroll 4
            for(int k=(part+2)*16;k<min(count,(part+3)*16);++k)
                append(second,w[row][k],v[indices[row][k]][c]);
        }
    }
    first.x=__fadd_rn(first.x,__shfl_xor_sync(mask,first.x,16));
    first.y=__fadd_rn(first.y,__shfl_xor_sync(mask,first.y,16));
    if(count>=63) {
        const auto b=make_float2(__shfl_xor_sync(mask,second.x,16),__shfl_xor_sync(mask,second.y,16));
        first.x=__fadd_rn(__fadd_rn(first.x,second.x),b.x);
        first.y=__fadd_rn(__fadd_rn(first.y,second.y),b.y);
    }
    if(lane<16) {
        if constexpr(Single) {
            if(!isfinite(mass) || mass<=0 || !isfinite(first.x) || !isfinite(first.y))
                atomicOr(p.errors,HBM5_DSA_NONFINITE);
            auto* y=out+row*4096+head*256+col+2*c;
            y[0]=__float2bfloat16_rn(mass>0?first.x/mass:0.f);
            y[1]=__float2bfloat16_rn(mass>0?first.y/mass:0.f);
        } else reinterpret_cast<float2*>(dst+head*256+col)[c]=first;
    }
}

template<int R>
inline cudaError_t run(Pages p,const bf* q,bf* out,float* partial,cudaStream_t stream) {
    const int stride=splits(p.max_context);
    auto* logits=partial+R*stride*split_width;
    qk<R><<<dim3(16,8*stride+(R+7)/8),R*keys*4,0,stream>>>(p,q,logits,stride);
    if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
    const dim3 grid(16*(256/channels),stride);
    if(stride==1) {
        pv<R,true,true><<<grid,32*R,0,stream>>>(p,logits,partial,stride,out);
        return cudaPeekAtLastError();
    }
    if(stride<=4)
        pv<R,true,false><<<grid,32*R,0,stream>>>(p,logits,partial,stride,out);
    else {
        normalize<<<dim3(16,R),32*stride,0,stream>>>(p,logits,partial,stride);
        if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
        pv<R,false,false><<<grid,32*R,0,stream>>>(p,logits,partial,stride,out);
    }
    if(auto rc=cudaPeekAtLastError();rc!=cudaSuccess)return rc;
    combine<<<dim3(16,R),256,0,stream>>>(p,partial,stride,out);
    return cudaPeekAtLastError();
}
} // namespace prefix
