#pragma once
#include <cuda_fp16.h>

// Each half pair corresponds to rows g and g+8 of an m16n8k32 tile.
// Lanes 4g and 4g+1 supply the two hardware UE8M0 exponents. Every
// lane needs both mantissas for its four FP32 output coordinates.
namespace hbm5 {
__device__ __forceinline__ unsigned fine_k32_scale(__half2 stored,int lane,float2& mantissa) {
    // The producer clamps the least-squares fit to [2^-24, 65504].
    // Converting to float first also normalizes all positive FP16
    // subnormals. No extra exponent stream or logarithm is necessary.
    const float2 value=__half22float2(stored);
    const unsigned x=__float_as_uint(value.x), y=__float_as_uint(value.y);
    mantissa.x=__uint_as_float((x&0x007fffffu)|0x3f800000u);
    mantissa.y=__uint_as_float((y&0x007fffffu)|0x3f800000u);
    return ((lane&1)?y:x)>>23;
}
} // namespace hbm5
