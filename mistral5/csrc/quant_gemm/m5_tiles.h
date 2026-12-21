#pragma once
#include "../moe/m5_moe.h"

// Packed 16x32 lane order for shared, dense and DSA weights.
// The row-major input and the tiled output have the same byte count.
// All tiled entry points use caller-owned storage and an explicit stream.
#ifdef __cplusplus
extern "C" {
#endif
cudaError_t hbm5_mx8_tile_weights(Hbm5Mx8 src,uint8_t* data,uint8_t* scale,
                                   int n,int k,cudaStream_t stream);
// Same-scale MXFP8 data rearranged by K octet. The caller retains both
// the original tiles and the new data. No coefficients are requantized.
cudaError_t hbm5_pack_mx_octet(Hbm5Mx8 raw,Hbm5Mx8 tiled,uint8_t* dst,
                                int n,int k,uint32_t* errors,cudaStream_t stream);
cudaError_t hbm5_mtp_octet(Hbm5Mx8 x,Hbm5Mx8 w,void* y,int m,cudaStream_t s);
cudaError_t hbm5_dsa_guarded8(Hbm5Mx8 x,Hbm5Mx8 w,Hbm5Mx8 oct,void* y,cudaStream_t stream);
cudaError_t hbm5_dsa_octet(Hbm5Mx8 x,Hbm5Mx8 w,void* y,int m,cudaStream_t stream);
cudaError_t hbm5_dense_octets(Hbm5Mx8 x,Hbm5FeedForward w,Hbm5FeedForward oct,void* y,
                               int m,void* scratch,size_t bytes,cudaStream_t stream);
// One token-column tile for 1..8 live rows. These entry points consume
// hbm5_mx8_tile_weights, never the octet layout.
cudaError_t hbm5_mx8_single8(Hbm5Mx8 x,Hbm5Mx8 w,void* out,
                                          int m,int n,int k,cudaStream_t s);
cudaError_t hbm5_dense_single8(Hbm5Mx8 x,Hbm5FeedForward w,void* out,
                                             int m,void* scratch,size_t bytes,cudaStream_t s);
cudaError_t hbm5_dsa_five_single8(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,const void* src,const void* wk,const void* ww,
              void* key,void* weight,int n,cudaStream_t stream);
// Turbo decode, 9..256 rows. The same tiled MXFP8 weight descriptors
// as single8 are shared across multiple adjacent n8 groups.
cudaError_t hbm5_mx8_wide8(Hbm5Mx8 x,Hbm5Mx8 w,void* out,
                                         int m,int n,int k,cudaStream_t s);
cudaError_t hbm5_dense_wide8(Hbm5Mx8 x,Hbm5FeedForward w,void* out,
                                           int m,void* scratch,size_t bytes,cudaStream_t s);
cudaError_t hbm5_dsa_qkv_wide8(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,int n,cudaStream_t stream);
cudaError_t hbm5_dsa_five_wide8(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,const void* src,const void* wk,const void* ww,
              void* key,void* weight,int n,cudaStream_t stream);
// Decode only. Five separate outputs. Both indexer weights and the
// normalized activation are BF16 with 16-byte physical alignment.
cudaError_t hbm5_dsa_five_tiled(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,const void* src,const void* wk,const void* ww,
              void* key,void* weight,int n,cudaStream_t stream);
// Project [N,3072] into three distinct caller-provided BF16 arrays
// [N,4096], [N,256], [N,256] with exactly the decode reduction order.
cudaError_t hbm5_dsa_qkv_tiled(Hbm5Mx8 x,Hbm5Mx8 q,Hbm5Mx8 k,Hbm5Mx8 v,
              void* qo,void* ko,void* vo,int n,cudaStream_t stream);
cudaError_t hbm5_mxfp8_linear_tiled(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                                   int rows,int n,int k,int f32,cudaStream_t stream,int decode);
cudaError_t hbm5_dense_ffn_tiled(const Hbm5Mx8* x,const Hbm5FeedForward* w,void* y,
                                  int rows,int intermediate,void* scratch,size_t bytes,
                                  cudaStream_t stream,int decode);
cudaError_t hbm5_dsa_short_mx(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                             int m,int n,int k,cudaStream_t s,const Hbm5PrefillRows* spans);
cudaError_t hbm5_dense_short_mx(const Hbm5Mx8* x,const Hbm5FeedForward* w,void* y,
                               int m,void* scratch,size_t bytes,cudaStream_t s,const Hbm5PrefillRows* spans);
// Unjoined prefill with 65..4096 physical rows and the original K groups.
// These two functions take the same weight tiles as ordered decode.
cudaError_t hbm5_dsa_long_mx(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                             int rows,int n,int k,cudaStream_t stream);
cudaError_t hbm5_dense_long_mx(const Hbm5Mx8* x,const Hbm5FeedForward* w,void* y,
                               int rows,void* scratch,size_t bytes,cudaStream_t stream);
// Only w->shared is tiled here. A non-null turbo descriptor requests
// retired L4 (cudaErrorNotSupported). Use hbm5_moe_fused_single for B32.
cudaError_t hbm5_moe_fused_tiled(const void* shortcut,const Hbm5Mx8* input,
                         const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                         void* routed,void* shared,const Hbm5WideWrite* write,
                         int rows,void* workspace,size_t bytes,cudaStream_t stream,
                         int decode,unsigned alignment,const void* prepared);
#ifdef __cplusplus
}
#endif
