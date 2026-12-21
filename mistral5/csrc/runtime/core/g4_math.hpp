#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include "ops.hpp"
#include "sampling.hpp"

namespace hbm5::native {
// Emit the BF16 normalized [embedding,hidden] pair and its MXFP8 copy
// from the same rounded values. This call uses the T=1 decode RMS order.
cudaError_t g4_pair_mx(const int32_t* ids,const uint16_t* table,const uint16_t* hidden,
                       const uint16_t* norm_e,const uint16_t* norm_h,uint16_t* pair,
                       uint8_t* codes,uint8_t* scales,int rows,int32_t* errors,cudaStream_t stream,
                       const uint8_t* flag=nullptr,const float* bias=nullptr,float* selected=nullptr);

// Low is [rows,192 or 256] scratch. Residual contains the already rounded base
// projection [rows,3072] on entry. Pair is [rows,6144], before quantization.
cudaError_t g4_lora(const uint16_t* pair,const uint16_t* a,const uint16_t* b,
                    uint16_t* low,uint16_t* residual,int rows,cudaStream_t stream);
cudaError_t g4_lora_rank(const uint16_t* pair,const uint16_t* a,const uint16_t* b,
                    uint16_t* low,uint16_t* residual,int rows,cudaStream_t stream,int rank,const uint8_t* flag=nullptr);

// Inputs contain one contiguous row per sibling. Mixed, bottle and unit_parent
// are disjoint scratch [rows,3072], [rows,1344], [rows,3072], respectively.
// The output may alias parent. All weights are original BF16 row-major arrays.
cudaError_t g4_lite(const int32_t* ids,const uint16_t* embedding,const uint16_t* anchor,
                    const uint16_t* z0,const uint16_t* parent,const uint16_t* mix,
                    const uint16_t* trunk,const uint16_t* up,const uint16_t* gate,
                    const uint16_t* norm,uint16_t* mixed,uint16_t* bottle,float* unit_parent,
                    uint16_t* out,int rows,int32_t* errors,cudaStream_t stream);
cudaError_t lite_write(const int* ids,const uint16_t* embedding,const uint16_t* hidden,
    const uint16_t* fuse,const uint16_t* in,const int* slots,const int* pos,
    uint16_t* mixed,uint16_t* features,uint16_t* ring,int rows,Images images,int* errors,cudaStream_t);
cudaError_t lite_context(const int* slots,const Sequence* seq,const uint16_t* ring,
    const uint16_t* filter,const uint16_t* weight,const uint16_t* bias,const uint16_t* out,
    uint16_t* conv,uint16_t* query,uint16_t* value,uint16_t* context,int batch,cudaStream_t);
cudaError_t lite_v2(const int* ids,const uint16_t* embedding,const uint16_t* anchor,
    const uint16_t* z0,const uint16_t* context,const uint16_t* parent,const uint16_t* mix,
    const uint16_t* const* down,const uint16_t* const* up,const uint16_t* gate,
    const uint16_t* norm,uint16_t* mixed,uint16_t* bottle,float* residual,uint16_t* out,
    int rows,int fan,int* errors,cudaStream_t);
} // namespace hbm5::native
