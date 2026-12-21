#pragma once
namespace hwo {
struct Workspace {unsigned* b; uint4* mask;};
__host__ __device__ inline Workspace workspace(Output a) {
    auto start=reinterpret_cast<unsigned*>(a.mixed+size_t(a.n)*D);
    int rows=(a.n+7)&~7;
    return {start,reinterpret_cast<uint4*>(start+rows*(O/2))};
}
static_assert((O*2+D/8)*72<(P-2*D)*2*64);
__global__ void pack_activations(Output a) {
    int row=blockIdx.x;
    const BF* x=a.x+min(row,a.n-1)*O;
    auto b=workspace(a).b;
    #pragma unroll 3
    for(int i=threadIdx.x;i<O/2;i+=128) {
        int f=((row/8)*(O/16)+i/8)*64+(row&7)*8+(i&3)*2+((i&7)>>2);
        b[f]=pair_bf(x+2*i);
    }
}
__device__ __forceinline__ unsigned emit(Output a,int t,int c,float v,float energy,float margin) {
    float x=fabsf(v);
    unsigned base=__float_as_uint(x)&0x7fff0000u;
    float up=__uint_as_float(base+32768),down=__uint_as_float(base>=32768?base-32768:0);
    float gap=fminf(fabsf(x-up),fabsf(x-down));
    bool needs=t<a.n && (!isfinite(v)||!isfinite(energy)||gap<=margin*sqrtf(energy));
    if(t<a.n && !needs) a.update[t*D+c]=bf16(v);
    return __ballot_sync(full,needs);
}
// Columns for adjacent octets reuse the same HMMA weight fragment.
// Every Group K16 instructions form one independent energy term.
template<int M,int Group>
__global__ void __launch_bounds__(128,2) classify(Output a,float margin) {
    static_assert(O%(16*Group*2)==0);
    const int panels=(a.n+7)/8,batches=(panels+M-1)/M;
    const int lane=threadIdx.x&31,warp=blockIdx.x*4+threadIdx.x/32;
    const int t0=(warp%batches)*M,c0=warp/batches;
    const auto work=workspace(a);
    const uint4* matrix=reinterpret_cast<const uint4*>(a.wo.w)+(c0*(O/16))*32+lane;
    const uint2* column=reinterpret_cast<const uint2*>(work.b)+lane;
    float4 lo[M]={},hi[M]={},ss[M]={};
    #pragma unroll 1
    for(int k=0;k<O/16;k+=2*Group) {
        #pragma unroll
        for(int chain=0;chain<2;++chain) {
            float4 y[M]={};
            #pragma unroll
            for(int j=0;j<Group;++j) {
                int off=k+chain*Group+j;
                uint4 A=matrix[off*32];
                #pragma unroll
                for(int m=0;m<M;++m) {
                    int g=min(t0+m,panels-1);
                    auto B=column[(g*(O/16)+off)*32];
                    hpanel::mul(y[m],A,B);
                }
            }
            #pragma unroll
            for(int m=0;m<M;++m) {
                auto v=y[m];
                mx_append(chain?hi[m]:lo[m],v);
                ss[m].x=fmaf(v.x,v.x,ss[m].x);ss[m].y=fmaf(v.y,v.y,ss[m].y);
                ss[m].z=fmaf(v.z,v.z,ss[m].z);ss[m].w=fmaf(v.w,v.w,ss[m].w);
            }
        }
    }
    #pragma unroll
    for(int m=0;m<M;++m) if(t0+m<panels) {
        int r=(t0+m)*8+2*(lane&3),c=c0*16+lane/4;
        mx_append(lo[m],hi[m]);
        const auto v=lo[m],s=ss[m];
        uint4 mask{emit(a,r,c,v.x,s.x,margin),emit(a,r,c+8,v.z,s.z,margin),
                   emit(a,r+1,c,v.y,s.y,margin),emit(a,r+1,c+8,v.w,s.w,margin)};
        if (!lane) work.mask[c0*panels+t0+m]=mask;
    }
}
template<bool Serial>
__device__ __forceinline__ float vector_dot(const BF* w,const BF* x,int c) {
    const int lane=threadIdx.x&31;
    const int r=c&15;
    const BF* src=w+(c/16)*16*O+((r&7)*4+((lane>>1)&3))*8+(lane>=16)*256+(lane&1)+
                     ((r>>3)*2)+((lane&8)>>1);
    float sum=0.f,partial=0.f;
    #pragma unroll 4
    for(int k=0;k<O;k+=32) {
        float m=f32(src[k*16]),v=f32(x[k+lane]);
        if constexpr (Serial) {
            float p=m*v;
            partial+=p;
            partial+=__shfl_xor_sync(full,p,16);
            if ((k&511)==480) {sum+=partial;partial=0.f;}
        } else sum=__fmaf_rn(m,v,sum);
    }
    if constexpr (Serial) {
        float out=0.f;
        #pragma unroll
        for (int j=0;j<16;++j) out+=__shfl_sync(full,sum,j);
        return out;
    } else {
        #pragma unroll
        for(int mask=16;mask;mask>>=1) sum+=__shfl_xor_sync(full,sum,mask);
        return sum;
    }
}
template<bool Serial,bool All>
__global__ void __launch_bounds__(128) selected(Output a) {
    const int panels=(a.n+7)/8,warp=blockIdx.x*4+threadIdx.x/32;
    const int t=(warp%panels)*8,c=(warp/panels)*16;
    auto work=workspace(a);
    uint4 v=All?make_uint4(~0u,~0u,~0u,~0u):work.mask[warp];
    #pragma unroll 1
    for (int q=0;q<4;++q) {
        unsigned bits=q==0?v.x:q==1?v.y:q==2?v.z:v.w;
        for (unsigned pending=bits;pending;pending&=pending-1) {
            int slot=__ffs(pending)-1;
            int row=t+(q>>1)+2*(slot&3),col=c+8*(q&1)+slot/4;
            if (All && row>=a.n) continue;
            float y=vector_dot<Serial>(a.wo.w,a.x+row*O,col);
            if (!(threadIdx.x&31)) a.update[row*D+col]=bf16(y);
        }
    }
}
__global__ void write_final(Output a) {
    __shared__ WideFactors f;
    const int tid=threadIdx.x,row=blockIdx.x;
    if (tid<3) {
        f.write[tid]=2.f*hbm5::sigmoid(f32(as_bf(a.writer.write_logit)[tid]));
        f.retain[tid]=fmaf(-0.1f,hbm5::sigmoid(-f32(as_bf(a.writer.retention_logit)[tid])),1.f);
        if (a.next.read_logit) f.read[tid]=read_weight(a.next,tid);
    }
    __syncthreads();
    for (int col=tid;col<D;col+=blockDim.x)
        write_streams(a,f,row,col,f32(a.update[row*D+col]));
    if (!a.next.read_logit) return;
    __syncthreads();
    if (tid<32) {
        size_t start=size_t(row)*D;
        float ss=row_warp_512(a.mixed+start,tid);
        normalize_reader(a,start,tid,32,inverse_rms(warp_sum(ss)));
    }
}
template<int M,int Group>
inline cudaError_t start(Output a,int level,cudaStream_t s) {
    int panels=(a.n+7)/8;
    pack_activations<<<panels*8,128,0,s>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    classify<M,Group><<<((panels+M-1)/M)*(D/64),128,0,s>>>(a,level*0x1p-24f);
    return cudaPeekAtLastError();
}
template<bool All>
inline cudaError_t finish(Output a,int align,cudaStream_t s) {
    int grid=((a.n+7)/8)*(D/64);
    if (align==2) selected<true,All><<<grid,128,0,s>>>(a);
    else selected<false,All><<<grid,128,0,s>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    write_final<<<a.n,128,0,s>>>(a);
    return cudaPeekAtLastError();
}
// Enabled for wide decode after caller-side shape and representation checks.
// Every active coordinate is finalized once, either from its native tensor
// value or via the ordered vector reduction for near-boundary coordinates.
inline cudaError_t output(Output a,int align,cudaStream_t stream) {
    if (auto e=start<4,1>(a,128,stream);e!=cudaSuccess) return e;
    return finish<false>(a,align,stream);
}
} // namespace hwo
