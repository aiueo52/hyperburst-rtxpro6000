#pragma once
namespace oct_wq {
using namespace q4dual;
// A worker pair loads a single weight tile for eight rows. The two
// four-row halves reuse the same partial plane after a CTA barrier.
template<int Workers,bool Early,bool Ahead>
__device__ __forceinline__ void task(Input a,int job,float4 (*partial)[8][32]) {
    constexpr int Warps=Workers*2;
    const int w=threadIdx.x/32,pair=w/2,u=w&1,lane=threadIdx.x&31;
    int groups=(a.n+7)/8;
    const int t=job%groups*8,col=job/groups*16;
    if(col>=P) {
        int gate=(job-groups*(P/16))*Warps+w;
        if(gate<(a.n/4)*Gates)ordered_gate<4>(a,gate/Gates*4,gate%Gates);
        return;
    }
    auto* tags0=a.converted+size_t(a.n)*D*4;
    Operands p{q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,2,a.converted),tags0,nullptr};
    const bool key=col>=K0 && col<V0;
    const int span=key?8:16,count=key?12:6;
    const unsigned base=col/16*(D/32);
    float4 lo[2]={},hi[2]={};
    #pragma unroll 1
    for(int epoch=0;epoch<count;epoch+=Workers) {
        int segment=epoch+pair;
        float4 s[8]={};
        if(Workers!=4 || segment<count) {
            int first=span*segment;
            Encoded next{};
            if constexpr(Early)next=fields(p.l4,base+first);
            #pragma unroll 1
            for(int k=first;k<first+span;++k) {
                unsigned tile=base+k;
                auto* tail=p.l4.meta+tile*16;
                Encoded current{};
                if constexpr(Early) {
                    current=next;
                    if(k+1<first+span)next=fields(p.l4,tile+1);
                } else current=fields(p.l4,tile);
                uint4 vectors[4];unsigned tags[4];
                if constexpr(Ahead) {
                    #pragma unroll
                    for(int i=0;i<4;++i) {
                        int j=activation_tuple_index(a.n,min(t/2+i,a.n/2-1),k,u*8+lane/4);
                        vectors[i]=reinterpret_cast<const uint4*>(p.codes)[j];
                        tags[i]=reinterpret_cast<const unsigned*>(p.exponents)[j];
                    }
                }
                auto frag=unpack(current,u);
                auto scales0=scales(frag,tail,u);
                #pragma unroll
                for(int i=0;i<4;++i) {
                    if constexpr(!Ahead) {
                        int j=activation_tuple_index(a.n,min(t/2+i,a.n/2-1),k,u*8+lane/4);
                        vectors[i]=reinterpret_cast<const uint4*>(p.codes)[j];
                        tags[i]=reinterpret_cast<const unsigned*>(p.exponents)[j];
                    }
                    const uint4 v=vectors[i];
                    const unsigned e=tags[i];
                    auto l=selected<0>(frag.a,v.x,e),m=selected<1>(frag.b,v.y,e);
                    auto n=selected<2>(frag.a,v.z,e),o=selected<3>(frag.b,v.w,e);
                    append<true>(s[2*i],l,scales0.a);append<true>(s[2*i],m,scales0.b);
                    append<true>(s[2*i+1],n,scales0.a);append<true>(s[2*i+1],o,scales0.b);
                }
            }
        }
        #pragma unroll
        for(int half=0;half<2;++half) {
            if(Workers!=4 || segment<count) {
                #pragma unroll
                for(int r=0;r<4;++r)partial[pair][r*2+u][lane]=s[r+4*half];
            }
            __syncthreads();
            if(w<4) {
                #pragma unroll
                for(int i=0;i<Workers;++i) {
                    if(Workers!=4 || epoch+i<count) {
                        mx_append(lo[half],partial[i][w*2][lane]);
                        mx_append(hi[half],partial[i][w*2+1][lane]);
                    }
                }
            }
            __syncthreads();
        }
    }
    if(w<4) {
        #pragma unroll
        for(int half=0;half<2;++half) {
            float2 y=q4::two_finish(lo[half],hi[half],true);
            int row=t+w+half*4;
            if(!(lane&3) && row<a.n) {
                BF* dst=a.out+row*P+col+lane/4;
                dst[0]=bf16(y.x);dst[8]=bf16(y.y);
            }
        }
    }
}
template<int Workers,bool Ahead>
__global__ void __launch_bounds__(Workers*64) gdp_fused_in_proj_pack_octet(Input a) {
    static_assert(Workers==3 || Workers==4 || Workers==6);
    constexpr int Warps=Workers*2;
    __shared__ float4 stage[Workers*8*32];
    for(int row=blockIdx.x;row<a.n;row+=gridDim.x)
        teams::read<Workers*64,true>(a,row,stage);
    cooperative_groups::this_grid().sync();
    if(a.pdl)cudaTriggerProgrammaticLaunchCompletion();
    int jobs=((a.n+7)/8)*(P/16)+(a.n/4)*(Gates/Warps);
    for(int job=blockIdx.x;job<jobs;job+=gridDim.x)
        task<Workers,false,Ahead>(a,job,reinterpret_cast<float4 (*)[8][32]>(stage));
}
template<int Workers,bool Ahead>
cudaError_t run(Input a,cudaStream_t s) {
    constexpr auto kernel=gdp_fused_in_proj_pack_octet<Workers,Ahead>;
    static_assert(Gates%(Workers*2)==0);
    const int jobs=((a.n+7)/8)*(P/16)+(a.n/4)*(Gates/(Workers*2));
    if(a.n<12 || a.n>28 || (a.n&3))return cudaErrorInvalidValue;
    return batch_launch<kernel,Workers*64,teams::ordinary>(a,jobs,s);
}
} // namespace oct_wq
