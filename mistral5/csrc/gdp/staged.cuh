// Included within projection.cuh's anonymous namespace. The 18432 large
// outputs make exactly 144 eight-warp CTAs. A separate trailing CTA
// computes just the six unpacked BF16 gate tiles for the same 32 rows.
constexpr int StagedColumns=Warps*16;
constexpr int StagedBlocks=P/StagedColumns+1;
static_assert(P%StagedColumns==0 && Gates==96 && Warps==8 && Threads==256);

__device__ __forceinline__ unsigned shared_address(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template<int Bytes>
__device__ __forceinline__ void async_copy(void* dst,const void* src) {
    if constexpr (Bytes==16) {
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                     :: "r"(shared_address(dst)),"l"(src) : "memory");
    } else {
        static_assert(Bytes==4);
        asm volatile("cp.async.ca.shared.global [%0],[%1],4;"
                     :: "r"(shared_address(dst)),"l"(src) : "memory");
    }
}

template<bool Turbo> struct alignas(16) Stage {
    uint4 data[Turbo ? 2 : 1][32*8];
    unsigned scale[Turbo ? 32 : 1];
};

// One lane copies one 16-byte vector per plane. All 32 rows of a CTA
// have the same K slice. Tail input rows clamp to the final live token,
// exactly as in project_tiles, and stores still mask padded outputs.
template<bool Turbo>
__device__ __forceinline__ void fetch(Stage<Turbo>& shared,const Input& a,int start,int chunk) {
    const int tid=threadIdx.x, row=tid/8, vec=tid%8;
    const int tok=min(a.n-1,start+row);
    const int loc=candidate::stage_vector(row,vec);
    if constexpr (Turbo) {
        const uint8_t* high=a.converted;
        const size_t count=size_t(a.n)*D;
        const size_t src=size_t(tok)*D+chunk*128+vec*16;
        async_copy<16>(shared.data[0]+loc,high+src);
        async_copy<16>(shared.data[1]+loc,high+count+src);
        if (tid<32) {
            const size_t off=size_t(min(a.n-1,start+tid))*(D/32)+chunk*4;
            async_copy<4>(shared.scale+tid,high+2*count+off);
        }
    } else {
        const auto* x=as_bf(a.reader.normed);
        async_copy<16>(shared.data[0]+loc,x+size_t(tok)*D+chunk*64+vec*8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint4 matrix_x4(const uint4* src,int pair,int k) {
    const int idx=candidate::matrix_vector(threadIdx.x&31,pair,k);
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w)
                 : "r"(shared_address(src+idx)) : "memory");
    return x;
}

__device__ __forceinline__ void hmma_bf(float4& a,uint4 m,unsigned lo,unsigned hi) {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
      : "r"(m.x), "r"(m.y), "r"(m.z), "r"(m.w), "r"(lo), "r"(hi));
}

template<bool Turbo>
__device__ __forceinline__ void staged_project(const Input& a,int start,int col,float4 (&acc)[4]) {
    __shared__ Stage<Turbo> buffers[2];
    constexpr int chunks=D/(Turbo ? 128 : 64);
    const int lane=threadIdx.x&31, g=lane/4;
    const auto* weights=reinterpret_cast<const uint4*>(a.qkv.w);
    const int base=(col/16)*(D/16);
    fetch<Turbo>(buffers[0],a,start,0);
    #pragma unroll 1
    for (int i=0;i<chunks;++i) {
        // This barrier is both acquire for the new tile and release for
        // anyone reading the previous tile before reusing that buffer.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (i+1<chunks) fetch<Turbo>(buffers[(i+1)&1],a,start,i+1);
        const auto& s=buffers[i&1];
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int k=4*i+j;
            if constexpr (Turbo) {
                #pragma unroll
                for (int f=0;f<2;++f) {
                    auto hi=matrix_x4(s.data[0],f,j);
                    auto lo=matrix_x4(s.data[1],f,j);
                    unsigned e0=(s.scale[16*f+g]>>(8*j))&255;
                    unsigned e1=(s.scale[16*f+g+8]>>(8*j))&255;
                    Fp8Pair x{{hi.x,hi.y,e0},{lo.x,lo.y,e0}};
                    Fp8Pair y{{hi.z,hi.w,e1},{lo.z,lo.w,e1}};
                    fp8_mma_pair(acc[2*f],a.qkv.fp8,x,D,col+g,col+g+8,k);
                    fp8_mma_pair(acc[2*f+1],a.qkv.fp8,y,D,col+g,col+g+8,k);
                }
            } else {
                auto w=weights[(base+k)*32+lane];
                #pragma unroll
                for (int f=0;f<2;++f) {
                    uint4 b=matrix_x4(s.data[0],f,j);
                    hmma_bf(acc[2*f],w,b.x,b.y);
                    hmma_bf(acc[2*f+1],w,b.z,b.w);
                }
            }
        }
    }
}

template<bool Turbo>
__global__ void __launch_bounds__(Threads) gdp_fused_in_proj_pack_staged(Input a) {
    if (a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    const int t=blockIdx.x/StagedBlocks*32;
    const int warp=threadIdx.x/32, lane=threadIdx.x&31;
    const int block=blockIdx.x%StagedBlocks;
    const bool gates=block==StagedBlocks-1;
    const int col=gates ? warp*16 : block*StagedColumns+warp*16;
    float4 acc[4]={};
    if (gates) {
        if (col>=Gates) return;
        project_bf<D,1,4,false>(as_bf(a.reader.normed),{a.db,{},false},a.n,t,col,acc);
    } else {
        staged_project<Turbo>(a,t,col,acc);
    }
    BF* out=gates ? a.logits : a.out;
    int stride=gates ? Gates : P;
    #pragma unroll
    for (int f=0;f<4;++f) {
        int r=t+f*8+(lane&3)*2;
        if (r>=a.n) continue;
        BF* dst=out+size_t(r)*stride+col+lane/4;
        dst[0]=bf16(acc[f].x);
        dst[8]=bf16(acc[f].z);
        if (r+1<a.n) {
            dst[stride]=bf16(acc[f].y);
            dst[stride+8]=bf16(acc[f].w);
        }
    }
}
