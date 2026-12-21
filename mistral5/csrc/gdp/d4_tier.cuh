#pragma once
namespace tier {
using d4::L4Weight;
// For the original 16x32 D4 block, four adjacent bytes at fixed (g,r)
// carry logical K = g+8p, p=0,1,2,3. Use this permutation throughout.
// Neither tier needs a second copy of any coefficient.
struct Digits { unsigned hi,lo; int e; };
__device__ __forceinline__ Digits digits(L4Weight m,int tile,int r,int lane) {
    const unsigned g=lane/4,p=lane&3;
    const unsigned source=(r&7)*4+(g>>1);
    const unsigned reg=(r>>3)+2*(g&1);
    const unsigned word=(tile*32+source)*4+reg;
    unsigned h=reinterpret_cast<const unsigned*>(m.hi)[word];
    unsigned n=reinterpret_cast<const uint16_t*>(m.lo)[word];
    const auto* records=m.meta+tile*16;
    unsigned e=98+(records[(r&7)*2+(r>>3)]&15);
    const unsigned exponent=(h>>(8*p+3))&15;
    if (__any_sync(full,!exponent)) {
        // The rare exponents are ranked by original tile lane, then
        // byte position, then register. Recover just this tile on demand.
        const auto v=m.hi[tile*32+lane];
        const unsigned bits=(d4::l4_tiny(v.x)>>7)|(d4::l4_tiny(v.y)>>6)|
                            (d4::l4_tiny(v.z)>>5)|(d4::l4_tiny(v.w)>>4);
        const unsigned count=__popc(bits);
        unsigned inclusive=count;
        #pragma unroll
        for (int step=1;step<32;step<<=1) {
            const unsigned prior=__shfl_up_sync(full,inclusive,step);
            if (lane>=step) inclusive+=prior;
        }
        const unsigned mask=__shfl_sync(full,bits,source);
        const unsigned prefix=__shfl_sync(full,inclusive-count,source);
        if (!exponent) {
            const unsigned bit=1u<<(p*8+reg);
            const int index=prefix+__popc(mask&(bit-1));
            const unsigned record=reinterpret_cast<const uint16_t*>(records)[index];
            e-=((record>>4)&15)|((record>>8)&240u);
        }
    }
    return {h,n,int(e+exponent)};
}
// B(v) and A(v) have exactly one common active quartet at each chosen
// C[g+8*(p&1),2*p+(g&1)]. One native E4M3 block-scaled instruction
// produces all 32 independent BF16-significand products in this warp.
__device__ __forceinline__ float term(L4Weight w,int tile,int row,const BF* x,int lane) {
    const int g=lane>>2,p=lane&3;
    const Digits m=digits(w,tile,row,lane);
    const unsigned raw=__bfloat16_as_ushort(x[g+8*p]),exp=(raw>>7)&255;
    unsigned d=exp ? d4::activation(raw)*0x00010001u+0xe0000020u:0;
    d=__shfl_sync(full,d,8*p+4*(g&1)+(g>>1));
    BFrag b{g<4?d:0,g>=4?d:0,127};
    unsigned n=__byte_perm(m.lo,m.lo>>4,0x5140u)&0x0f0f0f0fu;
    auto v=d4::l4_digits<true>((m.hi&0x87878787u)|0x38383838u,n,0);
    const bool supply=p==(g>>1);
    unsigned high=supply?v.x:0,low=supply?v.y:0;
    AFrag a{__byte_perm(high,low,0x4400u),__byte_perm(high,low,0x5511u),
            __byte_perm(high,low,0x6622u),__byte_perm(high,low,0x7733u),123};
    float4 products{};
    mx_mma<false>(products,a,b);
    float first=(g&1)?products.y:products.x,second=(g&1)?products.w:products.z;
    float result=(p&1)?second:first;
    const int e=m.e+int(exp)-127;
    if (e>0 && e<255) return __fmul_rn(result,__uint_as_float(unsigned(e)<<23));
    return __fmul_rn(__fmul_rn(result,__uint_as_float(unsigned(m.e)<<23)),__uint_as_float(exp<<23));
}
template<int K,bool Serial>
__device__ __forceinline__ float resolve(L4Weight w,const BF* x,int col) {
    const int lane=threadIdx.x&31;
    // A2 WK contracts 256-column tiles, the other A2 projections use
    // 512-column tiles. All other enabled alignments use the K32 tree.
    const int span=Serial ? (K==D && col>=K0 && col<V0?8:16):K/32;
    const int initial=col/16*(K/32);
    float sum=0.f;
    float part=0.f;
    #pragma unroll 1
    for (int k=0;k<K/32;++k) {
        float v=term(w,initial+k,col&15,x+k*32,lane);
        part+=v;
        if constexpr (Serial) {
            part+=__shfl_xor_sync(full,v,2);
            if (((k+1)&(span-1))==0) {
                sum+=part;
                part=0.f;
            }
        }
    }
    if constexpr (!Serial) sum=part;
    if constexpr (Serial) {
        float t=0.f;
        #pragma unroll
        for (int j=0;j<16;++j) t+=__shfl_sync(full,sum,(j&7)*4+j/8);
        return t;
    }
    // The physical lane bits for K masks 16,8,4,2,1 are 2,1,16,8,4.
    sum+=__shfl_xor_sync(full,sum,2);
    sum+=__shfl_xor_sync(full,sum,1);
    sum+=__shfl_xor_sync(full,sum,16);
    sum+=__shfl_xor_sync(full,sum,8);
    sum+=__shfl_xor_sync(full,sum,4);
    return sum;
}
// No A16 key contribution enters this projection. Its query and value
// regions use the ordinary K32 tree. WO_gate uses one K16 stripe per
// full width, reduced with a K16 tree rather than the A2 serial fold.
__device__ __forceinline__ float nonkey_dot(L4Weight w,const BF* x,int col) {
    const int lane=threadIdx.x&31,initial=col/16*(D/32);
    const bool gate=col>=G0;
    float sum=0.f;
    #pragma unroll 1
    for (int k=0;k<D/32;++k) {
        const float v=term(w,initial+k,col&15,x+k*32,lane);
        sum+=v;
        if (gate) sum+=__shfl_xor_sync(full,v,2);
    }
    if (!gate) sum+=__shfl_xor_sync(full,sum,2);
    sum+=__shfl_xor_sync(full,sum,1);
    sum+=__shfl_xor_sync(full,sum,16);
    sum+=__shfl_xor_sync(full,sum,8);
    sum+=__shfl_xor_sync(full,sum,4);
    // Lane zero consumed the low K16 before its upper peer throughout.
    return sum;
}
struct Record {unsigned base,lanes;};
struct Tasks {
    unsigned* size;
    Record* items;
};
template<int K>
__host__ __device__ inline Tasks tasks(uint8_t* packed,int n) {
    auto start=reinterpret_cast<unsigned*>(packed+size_t(n)*(2*K+K/32));
    return {start,reinterpret_cast<Record*>(start+1)};
}
template<int K>
constexpr int columns=K==D?P:D;
template<int K>
constexpr int highwater(int n) {
    return n*(2*K+K/32)+4+((n+7)/8)*(columns<K>/16)*4*int(sizeof(Record));
}
constexpr bool fits_scratch() {
    for (int n=12;n<=512;n+=4)
        if (highwater<D>(n)>n*D*6 || highwater<O>(n)>n*(P-2*D)*2) return false;
    return true;
}
static_assert(fits_scratch());
struct Launch {
    Hbm5Fp8W weights;
    const BF* x;
    uint8_t* packed;
    BF* output;
    int n;
};
template<int K,bool Serial,bool Aligned=false>
__device__ __forceinline__ void finish_sparse(Launch a,int cta,int blocks) {
    constexpr int N=columns<K>;
    auto q=tasks<K>(a.packed,a.n);
    auto w=q4::setup(a.weights,a.x,K*N,0).l4;
    int size=int(*q.size);
    for (int i=cta*4+threadIdx.x/32;i<size;i+=blocks*4) {
        Record work=q.items[i];
        for(unsigned mask=work.lanes;mask;mask&=mask-1) {
            const int slot=__ffs(mask)-1;
            const int id=int(work.base)+2*(slot&3)*N+slot/4;
            int row=id/N,col=id-row*N;
            float v;
            if constexpr (Aligned) v=nonkey_dot(w,a.x+row*K,col);
            else v=resolve<K,Serial>(w,a.x+row*K,col);
            if (!(threadIdx.x&31)) a.output[id]=bf16(v);
        }
    }
}
} // namespace tier

namespace tier {
template<int K>
__device__ __forceinline__ void prepare(const BF* x,uint8_t* packed,int n,int row) {
    if (!row && !threadIdx.x) *tasks<K>(packed,n).size=0;
    #pragma unroll
    for (int col=threadIdx.x*4;col<K;col+=512) {
        auto v=reinterpret_cast<const RmsVec4*>(x+row*K+col)[0];
        float y[4];
        #pragma unroll
        for(int j=0;j<4;++j) y[j]=f32(v.x[j]);
        paired::pack_x<K>(y,packed,n,row,col);
    }
}
__global__ void prepare_wq(Input a) {
    const int row=blockIdx.x;
    wide_prep<false,false,128>(a,row);
    prepare<D>(as_bf(a.reader.normed),a.converted,a.n,row);
}
// WK has consumed all original six bytes per activation by this kernel.
// The same allocation now holds two-digit Q/V/Gate codes and masks.
__global__ void prepare_other(Launch a) {
    prepare<D>(a.x,a.packed,a.n,blockIdx.x);
}
// Data-only scale estimate from independent K32-block signs. Its
// expectation is sum of squared magnitudes. The margin is empirical.
template<int K,int Chains>
__device__ __forceinline__ float4 centres(Launch a,int t,int col,float4& energy) {
    static_assert(Chains==1 || Chains==4);
    auto p=q4::setup(a.weights,a.x,K*columns<K>,0);
    const int g=(threadIdx.x&31)/4,initial=col/16*(K/32);
    float4 acc[Chains]={};
    #pragma unroll 1
    for (int k=0;k<K/32;++k) {
        auto w=paired::weights(p.l4,initial+k);
        Fp8Pair b[1]={paired::activation<K>(a.packed,a.n,min(a.n-1,t+g),k)};
        float4 partial[1]={};
        paired::contract<1,K>(partial,w,p.l4.meta+(initial+k)*16,b,a.x,a.n,t,k);
        auto v=partial[0];
        energy.x=fmaf(v.x,v.x,energy.x);energy.y=fmaf(v.y,v.y,energy.y);
        energy.z=fmaf(v.z,v.z,energy.z);energy.w=fmaf(v.w,v.w,energy.w);
        float4 current=acc[0];
        mx_append(current,v);
        #pragma unroll
        for (int i=1;i<Chains;++i) acc[i-1]=acc[i];
        acc[Chains-1]=current;
    }
    if constexpr (Chains==4) {
        mx_append(acc[0],acc[1]);
        mx_append(acc[2],acc[3]);
        mx_append(acc[0],acc[2]);
    }
    return acc[0];
}
__device__ __forceinline__ float clearance(float value) {
    float x=fabsf(value);
    unsigned base=__float_as_uint(x)&0x7fff0000u;
    float up=__uint_as_float(base+32768),down=__uint_as_float(base>=32768?base-32768:0);
    return fminf(fabsf(x-up),fabsf(x-down));
}
template<int K>
__device__ __forceinline__ void emit(Launch a,int t,int col,float v,float energy,float margin) {
    constexpr int N=columns<K>;
    const int lane=threadIdx.x&31,row=t+2*(lane&3),c=col+lane/4;
    bool active=row<a.n;
    bool flagged=active && (!isfinite(v)||!isfinite(energy)||clearance(v)<=margin*sqrtf(energy));
    if (active && !flagged) a.output[row*N+c]=bf16(v);
    unsigned mask=__ballot_sync(full,flagged);
    if (!lane && mask) {
        auto q=tasks<K>(a.packed,a.n);
        q.items[atomicAdd(q.size,1u)]={unsigned(t*N+col),mask};
    }
}
template<int K,int Chains,bool SkipKeys=false>
__global__ void __launch_bounds__(128,2) classify(Launch a,float margin) {
    int groups=(a.n+7)/8,j=blockIdx.x*4+threadIdx.x/32;
    int t=(j%groups)*8,col=(j/groups)*16;
    if constexpr (SkipKeys) if (col>=K0) col+=V0-K0;
    float4 energy{};
    float4 v=centres<K,Chains>(a,t,col,energy);
    emit<K>(a,t,col,v.x,energy.x,margin);
    emit<K>(a,t,col+8,v.z,energy.z,margin);
    emit<K>(a,t+1,col,v.y,energy.y,margin);
    emit<K>(a,t+1,col+8,v.w,energy.w,margin);
}
constexpr int Other=P+K0-V0;
__global__ void __launch_bounds__(128) gdp_fused_in_proj_pack_d4_aligned_tier(Input a) {
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    if (blockIdx.x>=2048) {
        int id=(blockIdx.x-2048)*4+threadIdx.x/32;
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    Launch work{a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,a.n};
    finish_sparse<D,false,true>(work,blockIdx.x,2048);
}
} // namespace tier
#include "d4_key_slice.cuh"
namespace tier {
template<int Panel>
inline cudaError_t aligned_input(Input a,int level,cudaStream_t stream) {
    Launch work{a.qkv.fp8,static_cast<const BF*>(a.reader.normed),a.converted,a.out,a.n};
    prepare_wq<<<a.n,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    virtual_key::classify<<<((a.n+7)/8)*(virtual_key::Channels/64),128,0,stream>>>(work,level*0x1p-24f);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    virtual_key::codes<<<a.n,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    const int groups=(virtual_key::Channels/Panel*a.n+3)/4;
    virtual_key::selected<Panel><<<groups,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    prepare_other<<<a.n,128,0,stream>>>(work);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    int ct=((a.n+7)/8)*(Other/64);
    classify<D,4,true><<<ct,128,0,stream>>>(work,128*0x1p-24f);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    int gates=((a.n+3)/4)*(Gates/4);
    gdp_fused_in_proj_pack_d4_aligned_tier<<<2048+gates,128,0,stream>>>(a);
    return cudaPeekAtLastError();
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
// This is the final producer for the GDP recurrence. All independent
// output values and masks were committed by the previous launch. Gates
// and selected WQ coordinates now occupy disjoint CTAs. Decode may start
// loading its own state as soon as these CTAs signal launch completion.
template<bool Serial>
__global__ void __launch_bounds__(128) gdp_fused_in_proj_pack_d4_tier(Input a) {
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    if (blockIdx.x>=2048) {
        int id=(blockIdx.x-2048)*4+threadIdx.x/32;
        ordered_gate<4>(a,id/Gates*4,id%Gates);
        return;
    }
    Launch work{a.qkv.fp8,as_bf(a.reader.normed),a.converted,a.out,a.n};
    finish_sparse<D,Serial>(work,blockIdx.x,2048);
}
} // namespace tier
#include "d4_two_octets.cuh"
#include "d4_group_wo.cuh"
#include "d4_cascade.cuh"
namespace tier {
inline cudaError_t input(Input a,int align,cudaStream_t stream) {
    if (cascade::enabled(a.n))return cascade::input(a,align,stream);
    Launch work{a.qkv.fp8,static_cast<const BF*>(a.reader.normed),a.converted,a.out,a.n};
    prepare_wq<<<a.n,128,0,stream>>>(a);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    if (a.n>=128)
        reuse::panel<D,2,true><<<((a.n+15)/16)*(P/64),128,0,stream>>>(work,128*0x1p-24f);
    else classify<D,4><<<((a.n+7)/8)*(P/64),128,0,stream>>>(work,128*0x1p-24f);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    int gates=((a.n+3)/4)*(Gates/4);
    if (align==2) gdp_fused_in_proj_pack_d4_tier<true><<<2048+gates,128,0,stream>>>(a);
    else gdp_fused_in_proj_pack_d4_tier<false><<<2048+gates,128,0,stream>>>(a);
    return cudaPeekAtLastError();
}
} // namespace tier
namespace tier {
inline cudaError_t output(Output a,int align,cudaStream_t stream) {
    Launch work{a.wo.fp8,a.x,reinterpret_cast<uint8_t*>(a.mixed+size_t(a.n)*D),a.update,a.n};
    coupled::pack_wo<true><<<a.n,128,0,stream>>>(work);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    coupled::classify<O><<<((a.n+7)/8)*(D/64),128,0,stream>>>(work,128*0x1p-24f);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    const int count=(a.n*(D/128)+3)/4;
    if (cascade::enabled(a.n)) {
        if (align==2)cascade::settle_wo<true,512,4,false><<<count,128,0,stream>>>(work);
        else cascade::settle_wo<false,512,4,false><<<count,128,0,stream>>>(work);
    }
    else if (align==2) coupled::settle_wo<true,128><<<count,128,0,stream>>>(work);
    else coupled::settle_wo<false,128><<<count,128,0,stream>>>(work);
    if (auto e=cudaPeekAtLastError();e!=cudaSuccess) return e;
    write_final<<<a.n,128,0,stream>>>(a);
    return cudaPeekAtLastError();
}
} // namespace tier
