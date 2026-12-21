#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstddef>

namespace hbm5::native {
// Optional Pixtral output rows, keyed by the absolute token's image ordinal.
// The caller slices the map along with IDs, including the MTP lookahead shift.
struct Images {
    const int32_t* map{};
    const uint16_t* features{};
    int count{};
};
cudaError_t embed_target(const int32_t*, const uint16_t*, uint16_t*, int,
                         Images, int32_t*, cudaStream_t);
cudaError_t embed_mtp(const int32_t*, const uint16_t*, const uint16_t*,
                      const uint16_t*, const uint16_t*, uint16_t*, int, Images,
                      int32_t*, cudaStream_t, bool decode_order=false);
cudaError_t gather_mtp_tail(const int*,const uint16_t*,const uint16_t*,uint16_t*,uint16_t*,
                            int,int,int*,cudaStream_t);
cudaError_t residual_add(const uint16_t*, const uint16_t*, const uint16_t*,
                         uint16_t*, int, cudaStream_t);
// Decode uses the T=1 reduction order at every physical width. Only the
// attention reader needs both normalized BF16 values and their MXFP8 copy.
cudaError_t mtp_pair_mx(const int32_t*,const uint16_t*,const uint16_t*,const uint16_t*,
                        const uint16_t*,uint8_t*,uint8_t*,int,int32_t*,cudaStream_t);
cudaError_t mtp_norm_mx(const uint16_t*,const uint16_t*,uint16_t*,uint8_t*,uint8_t*,int,cudaStream_t);
cudaError_t mtp_ffn_mx(const int*,const uint16_t*,const uint16_t*,const uint16_t*,const uint16_t*,
                       uint16_t*,uint16_t*,uint8_t*,uint8_t*,int,int,int32_t*,cudaStream_t);
cudaError_t mtp_final_rms(const uint16_t*,const uint16_t*,const uint16_t*,const uint16_t*,
                          uint16_t*,int,cudaStream_t,const uint8_t* = nullptr);
} // namespace hbm5::native

namespace hbm5::native {
// One per input row, in floats. Partial sums, the rank vector, and three RMS factors.
constexpr int loop_chunks=12;
constexpr size_t bridge_floats(int rank) { return size_t(loop_chunks+1)*rank+3; }
cudaError_t loop_bridge(const uint16_t* entry,uint16_t* end,const uint16_t* norm,
                        const uint16_t* a,const uint16_t* b,const float* gate,
                        int rank,float* scratch,int rows,int32_t* errors,cudaStream_t);
cudaError_t loop_scale(const uint16_t* before,uint16_t* after,const float* scale,
                       int rows,int32_t* errors,cudaStream_t);
} // namespace hbm5::native
