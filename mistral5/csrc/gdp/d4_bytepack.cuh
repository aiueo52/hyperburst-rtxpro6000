#pragma once
// A separate carrier for eight consecutive block scales per B group,
// never a substitute for the original activation metadata.
namespace bytepack {
using namespace expanded;
__host__ __device__ inline uint8_t* tags(Input a) {
    return reinterpret_cast<uint8_t*>(storage(a).meta+TileCount);
}
__host__ __device__ inline int index(int n,int row,int k) {
    return ((k*((n+63)/64)+row/64)*8+(row&7))*8+((row>>3)&7);
}
__global__ void __launch_bounds__(128) producer(Input a) {
    int row=blockIdx.x;
    if(row>=a.n) {
        const int id=(row-a.n)*4+threadIdx.x/32;
        auto p=q4::setup(a.qkv.fp8,as_bf(a.reader.normed),P*D,0);
        decode(p.l4,storage(a),id);return;
    }
    wide_prep<false,false,128,false,true>(a,row);
    __syncthreads();
    int k=threadIdx.x;
    if(k<D/32) {
        int until=row==a.n-1?((a.n+63)&~63):row+1;
        uint8_t v=a.converted[size_t(2)*D*a.n+size_t(k)*a.n+row];
        for(int t=row;t<until;++t) tags(a)[index(a.n,t,k)]=v;
    }
}
template<int Byte>
__device__ __forceinline__ void dot(float4& v,AFrag a,unsigned b,unsigned c,unsigned e) {
    constexpr uint16_t zero=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%12,%12}, {%11}, {%13,%12};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.lo0),"r"(a.lo1),"r"(a.hi0),"r"(a.hi1),
          "r"(b),"r"(c),"r"(a.scale),"r"(e),"h"(zero),"n"(Byte));
}
template<int J,bool Lower>
__device__ __forceinline__ void amp(float4* v,AFrag a,const uint4* b,uint2 q) {
    unsigned e=J<4?q.x:q.y;
    if constexpr(Lower) dot<J%4>(v[J],a,b[J].z,b[J].w,e);
    else dot<J%4>(v[J],a,b[J].x,b[J].y,e);
}
template<bool Lower>
__device__ __forceinline__ void oct(float4* v,AFrag a,const uint4* b,uint2 q) {
    amp<0,Lower>(v,a,b,q);amp<1,Lower>(v,a,b,q);
    amp<2,Lower>(v,a,b,q);amp<3,Lower>(v,a,b,q);
    amp<4,Lower>(v,a,b,q);amp<5,Lower>(v,a,b,q);
    amp<6,Lower>(v,a,b,q);amp<7,Lower>(v,a,b,q);
}
template<bool Packed>
__device__ __forceinline__ void products(float4 (&sum)[8],AFrag a,AFrag c,const uint4* b,uint2 q) {
    if constexpr(Packed) {
        // The producer stores max(20,peak)-7 so the lowest scale byte
        // is 13. Subtraction by 4 cannot borrow between byte lanes.
        uint2 r=make_uint2(q.x-0x04040404u,q.y-0x04040404u);
        oct<false>(sum,a,b,q);oct<true>(sum,a,b,r);
        oct<false>(sum,c,b,q);oct<true>(sum,c,b,r);
    } else {
        Fp8Pair x[8];
        #pragma unroll
        for(int i=0;i<8;++i) {
            unsigned e=((i<4?q.x:q.y)>>(8*(i%4)))&255u;
            x[i]={{b[i].x,b[i].y,e},{b[i].z,b[i].w,e-4}};
        }
        q4d::products(sum,a,c,x);
    }
}
template<bool Packed>
__device__ __forceinline__ void rare(float4 (&sum)[8],const uint4* b,uint2 q,const Metadata* meta,unsigned e) {
    unsigned rank=0;
    #pragma unroll 1
    while(true) {
        uint2 r=meta->extra[rank++];
        unsigned code=(r.x>>21)==(threadIdx.x&31)?r.x:0;
        unsigned exp=e-(r.y&511);
        products<Packed>(sum,one(code,r.x>>16,exp),one(code>>8,r.x>>16,exp-4),b,q);
        if(!(r.y&512)) break;
    }
}
template<bool Packed,bool Whole,bool Byte,bool Order>
__global__ void __launch_bounds__(128,2) gdp_fused_in_proj_pack_d4_byte(Input a) {
    if(a.pdl) cudaTriggerProgrammaticLaunchCompletion();
    int id=blockIdx.x*4+threadIdx.x/32;
    int groups=(a.n+63)/64,tiles=groups*(P/32);
    if(id>=tiles) {
        if(id-tiles<((a.n+7)/8)*6)q4::gates(a,id-tiles);
        return;
    }
    int t=(id/4)%groups*64;
    int col=(id/(4*groups)*4+(id&3))*2;
    if constexpr(!Order){t=(id%groups)*64; col=id/groups*2;}
    auto s=storage(a);
    const int lane=threadIdx.x&31,g=lane/4,off=col*(D/32);
    float4 sum[2][8]={};
    #pragma unroll 1
    for(int k=0;k<D/32;++k) {
        uint4 b[8];uint2 q{};
        if constexpr(Byte)q=*reinterpret_cast<const uint2*>(tags(a)+index(a.n,t+g,k));
        #pragma unroll
        for(int j=0;j<8;++j) {
            int u=Whole?t+8*j+g:min(a.n-1,t+8*j+g);
            b[j]=reinterpret_cast<const uint4*>(a.converted)[(k*a.n+u)*4+(lane&3)];
            if constexpr(!Byte) {
                unsigned e=a.converted[size_t(2)*D*a.n+k*a.n+u];
                if(j<4)q.x|=e<<(8*(j%4));else q.y|=e<<(8*(j%4));
            }
        }
        #pragma unroll
        for(int i=0;i<2;++i) {
            auto v=s.data+off+k+i*(D/32);auto meta=s.meta+off+k+i*(D/32);
            uint4 x=v->hi[lane],y=v->lo[lane];
            unsigned tag=meta->exp[(lane/4)*2+(lane&1)],e=tag&127;
            products<Packed>(sum[i],{x.x,x.y,x.z,x.w,e},{y.x,y.y,y.z,y.w,e-4},b,q);
            if(tag&128)rare<Packed>(sum[i],b,q,meta,e);
        }
    }
    #pragma unroll
    for(int i=0;i<2;++i)emit_batch<8,1>(sum[i],a.out,P,a.n,t,col+i);
}
template<bool Packed,bool Whole,bool Byte,bool Order>
cudaError_t launch(Input a,cudaStream_t stream) {
    if(a.n<2048 || a.n>4096 || a.rms_rows!=a.n)return cudaErrorInvalidValue;
    if(Whole && (a.n&63))return expanded::launch<8,2,2,2>(a,stream);
    KPlan k(D);a.plan={k,k,k,k,false};
    if constexpr(Byte) producer<<<a.n+TileCount/4,128,0,stream>>>(a);
    else expanded::prepare<<<a.n+TileCount/4,128,0,stream>>>(a);
    if(auto e=cudaPeekAtLastError();e!=cudaSuccess)return e;
    int groups=(a.n+63)/64,gates=((a.n+7)/8)*6;
    gdp_fused_in_proj_pack_d4_byte<Packed,Whole,Byte,Order><<<groups*(P/128)+(gates+3)/4,128,0,stream>>>(a);
    return cudaPeekAtLastError();
}

// Match the two measured prompt chunks. Keep padded widths or callers
// with less scratch on the original producer and the original read order.
inline cudaError_t select(Input a,const unsigned* tickets,cudaStream_t s) {
    if (a.n==2048 || a.n==4096) {
        const uintptr_t first=reinterpret_cast<uintptr_t>(a.converted);
        const uintptr_t last=reinterpret_cast<uintptr_t>(tickets);
        constexpr size_t expanded_bytes=size_t(TileCount)*(sizeof(Planes)+sizeof(Metadata));
        const size_t needed=activation_bytes(a.n)+expanded_bytes+size_t(a.n)*(D/32);
        if (first && !(first&127) && last>=first && last-first>=needed)
            return bytepack::launch<true,true,true,true>(a,s);
    }
    return expanded::launch<8,2,2,2>(a,s);
}
} // namespace bytepack
