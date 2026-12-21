// Included in projection.cuh's anonymous namespace. The public [T,D]
// normalized BF16 reader is preserved, including for the decay/beta gate.
// Input scratch already holds T*(2*D+D/32) bytes in either precision.
__device__ __forceinline__ void prepare_bf4(const float* x,uint8_t* scratch,int n,
                                            int row,int col) {
    unsigned a=unsigned(__bfloat16_as_ushort(bf16(x[0]))) |
              (unsigned(__bfloat16_as_ushort(bf16(x[1])))<<16);
    unsigned b=unsigned(__bfloat16_as_ushort(bf16(x[2]))) |
              (unsigned(__bfloat16_as_ushort(bf16(x[3])))<<16);
    unsigned c=__shfl_xor_sync(0xffffffffu,a,2,4);
    unsigned d=__shfl_xor_sync(0xffffffffu,b,2,4);
    if (!(col&8)) {
        int vec=operand::vector_id(n,row,col/16,(col&4)>>1);
        reinterpret_cast<uint4*>(scratch)[vec/2]=make_uint4(a,c,b,d);
    }
}

__device__ __forceinline__ void prepare_pair4(unsigned hi,unsigned lo,unsigned scale,
                                               uint8_t* scratch,int n,int row,int col) {
    unsigned hi2=__shfl_xor_sync(0xffffffffu,hi,4,8);
    unsigned lo2=__shfl_xor_sync(0xffffffffu,lo,4,8);
    if (!(col&16)) {
        int vec=operand::vector_id(n,row,col/32,(col&15)/4);
        reinterpret_cast<uint4*>(scratch)[vec]=make_uint4(hi,hi2,lo,lo2);
    }
    unsigned bytes=scale<<((col/32%4)*8);
    bytes|=__shfl_xor_sync(0xffffffffu,bytes,8);
    bytes|=__shfl_xor_sync(0xffffffffu,bytes,16);
    if (!(col&127)) {
        int word=operand::scale_id(n,row,col/32)/4;
        reinterpret_cast<unsigned*>(scratch+2*n*D)[word]=bytes;
    }
}

// Each warp handles exactly the original contiguous K interval. Keep
// all HMMA/QMMA op ordering, FP32 reductions, and BF16 rounding points.
template<bool Turbo>
__device__ __forceinline__ void packed_project(const Input& a,int t,int col,float4& acc) {
    const int lane=threadIdx.x&31, g=lane/4;
    const int tok=min(a.n-1,t+g);
    const int split=(threadIdx.x/32)&3;
    if constexpr (Turbo) {
        constexpr int span=D/(32*4);
        const uint4* src=reinterpret_cast<const uint4*>(a.converted);
        const unsigned* sc=reinterpret_cast<const unsigned*>(a.converted+2*a.n*D);
        #pragma unroll 1
        for (int j=0;j<span;j+=4) {
            int k=split*span+j;
            const uint4* base=src+operand::vector_id(a.n,tok,k,lane&3);
            unsigned bytes=sc[operand::scale_id(a.n,tok,k)/4];
            #pragma unroll
            for (int step=0;step<4;++step) {
                uint4 q=base[4*step];
                unsigned e=(bytes>>(8*step))&255;
                Fp8Pair b{{q.x,q.y,e},{q.z,q.w,e}};
                fp8_mma_pair(acc,a.qkv.fp8,b,D,col+g,col+g+8,k+step);
            }
        }
    } else {
        constexpr int span=D/(16*4);
        const uint2* src=reinterpret_cast<const uint2*>(a.converted);
        const uint4* w=reinterpret_cast<const uint4*>(a.qkv.w)+(col/16)*(D/16)*32;
        #pragma unroll 1
        for (int j=0;j<span;j+=4) {
            int k=split*span+j;
            const uint2* base=src+operand::vector_id(a.n,tok,k,lane&3);
            #pragma unroll
            for (int step=0;step<4;++step) {
                uint4 m=w[(k+step)*32+lane];
                uint2 b=base[4*step];
                asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                  : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
                  : "r"(m.x), "r"(m.y), "r"(m.z), "r"(m.w), "r"(b.x), "r"(b.y));
            }
        }
    }
}
