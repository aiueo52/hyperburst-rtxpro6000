#pragma once
// Shared verification panels. Do the BF16 boundary check and the narrow
// source-order repair in the producing CTA while its operand is still hot.
namespace hbm5::centeroct {
template<int K,int Width>
__device__ __forceinline__ void verify(Call a,int tile) {
    __shared__ unsigned votes[2];
    panel<K,false,Width,true>(a,tile,0,votes);
    __syncthreads();
    const int row=threadIdx.x/32;
    if(!(votes[row&1]&(0x11111111u<<(row>>1))))return;
    const auto z=tiles::narrow<K,1,Width>(a.x,a.w,row,tile);
    if(!(threadIdx.x&3)) {
        auto* dst=static_cast<bf*>(a.y)+row*a.cols+16*tile+(threadIdx.x&31)/4;
        dst[0]=bf16(z.x);dst[8]=bf16(z.y);
    }
}

template<int Rows>
__global__ void __launch_bounds__(256,2) verify_five(Args v) {
    static_assert(Rows==8||Rows==16);
    const int t=blockIdx.x/(Rows/8),first=(blockIdx.x%(Rows/8))*8;
    if(t>=288) {
        v.x+=first*3072;
        v.ko+=first*128;v.wo+=first*4;v.a.rows=8;
        return index8(v,t-288);
    }
    auto a=v.a;
    a.input.data+=first*3072;a.input.scale+=first*96;
    constexpr float r=24.f*0x1p-24f;
    if(t<256)
        verify<3072,16>({a.input,a.q,a.qo+first*4096,nullptr,8,4096,r},t);
    else
        verify<3072,32>({a.input,t<272?a.k:a.v,(t<272?a.ko:a.vo)+first*256,
                         nullptr,8,256,r},t&15);
}
inline cudaError_t verify_qkv(Args v,cudaStream_t s) {
    if(v.a.rows==8)verify_five<8><<<420,256,0,s>>>(v);
    else if(v.a.rows==16)verify_five<16><<<840,256,0,s>>>(v);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
__global__ void __launch_bounds__(256,2) verify_output(Hbm5Mx8 x,Hbm5Mx8 w,bf* y) {
    const int panels=gridDim.x/192;
    const int first=panels==1?0:(blockIdx.x&1)*8;
    x.data+=first*4096;x.scale+=first*128;
    verify<4096,16>({x,w,y+first*3072,nullptr,8,3072,24.f*0x1p-24f},panels==1?blockIdx.x:(blockIdx.x>>1));
}
} // namespace hbm5::centeroct
