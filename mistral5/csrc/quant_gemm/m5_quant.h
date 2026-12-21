#pragma once

// C ABI. All tensors are contiguous, row-major device arrays. Descriptors are
// read on the host at enqueue time. Launches never allocate, copy or synchronize.
// Use a caller-owned CUDA stream and 16-byte aligned storage (4 bytes for flags).
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Hbm5Mx8 {
    const uint8_t* data;   // E4M3FN [rows, K]
    const uint8_t* scale;  // UE8M0 [rows, K / 32], unswizzled
} Hbm5Mx8;

// Phase 2 block-scaled FP8. This format stores the actual FP16 dequant
// multiplier per block. Each physical tile has 16 output rows and 32
// input columns. Payload and scales are in the MMA lane order below.
// Supply a physical N divisible by 16 to the packer. Linear kernels may
// consume any positive prefix of a packed matrix, including partial tiles.
typedef struct Hbm5Fp8W {
    const uint8_t* data;    // E4M3FN [N/16,K/32,8,4,2,2,4]
    const uint16_t* scale;  // IEEE binary16 [N/16,K/32,8,2]
} Hbm5Fp8W;

// Turbo D2 weights use the same descriptor ABI. Allocate 5*N*K/4 data
// bytes and N*K/32 half scales. Within each tile, the 512 E4M3 bytes
// are followed by 128 packed correction bytes, one uint32 per MMA lane.
// Use only the d2 entry points on this storage. Normal vocab scans use
// uncorrected b32 weights. Both variants consume the same activation pair.
cudaError_t hbm5_pack_fp8_d2(const void* w_bf16,uint8_t* data,uint16_t* scales,
                             int n,int k,cudaStream_t stream);
cudaError_t hbm5_fp8_d2_linear(const void* x_bf16,const Hbm5Fp8W* w,void* y,
                               int rows,int n,int k,int output_f32,cudaStream_t stream);
cudaError_t hbm5_fp8_d2_prepared(const void* scratch,const Hbm5Fp8W* w,void* y,
                                 int rows,int n,int k,int output_f32,cudaStream_t stream);

// Power-of-two B32 scales, stored as exact half values for WO compatibility.
cudaError_t hbm5_pack_fp8_mx32(const void* w_bf16, uint8_t* data, uint16_t* scale,
                               int n,int k,cudaStream_t stream);
cudaError_t hbm5_pack_fp8_b32(const void* w_bf16, uint8_t* data,
                              uint16_t* scale, int n, int k,
                              cudaStream_t stream);
// Scratch contains contiguous E4M3 hi [T,K], E4M3 lo [T,K], UE8M0 [T,K/32].
// The decoded activation is (hi+lo/16)*scale. Scratch must be 16-byte
// aligned and hold at least T*(2*K+K/32) bytes. No implicit allocations.
cudaError_t hbm5_fp8_b32_prepare(const void* x_bf16, void* scratch, int rows,
                                 int k, cudaStream_t stream);
cudaError_t hbm5_fp8_b32_prepared(const void* scratch, const Hbm5Fp8W* w, void* y,
                                  int rows, int out_dim, int in_dim,
                                  int output_f32, cudaStream_t stream);
cudaError_t hbm5_fp8_b32_linear(const void* x_bf16, const Hbm5Fp8W* w, void* y,
                                int rows, int out_dim, int in_dim,
                                int output_f32, cudaStream_t stream);

// W = BF16 [N,K], S = F32 [N,K/32], K divisible by 32. Produces the vendor's
// exact clamp(W / S, -448, 448) -> E4M3FN RNE and IEEE exponent byte.
// The original BF16 values need not lie on the E4M3 lattice. Keep the source.
// error_flags is a required zero-initialized device uint32. OR bits 1=invalid
// scale, 2=non-finite weight. Check at the normal load boundary before serving.
cudaError_t hbm5_pack_mxfp8(const void* w_bf16, const float* s_f32,
                            uint8_t* data, uint8_t* scale, int n, int k,
                            uint32_t* error_flags, cudaStream_t stream);

// Dynamic E4M3FN + UE8M0 [rows,K/32] quantization. K divisible by 32.
cudaError_t hbm5_quantize(const void* x_bf16, uint8_t* data, uint8_t* scale,
                         int rows, int k, cudaStream_t stream);

// y[rows,N] = x[rows,K] @ w[N,K]^T. output_f32: 0=BF16, 1=F32.
// BF16 K must be divisible by 16. MXFP8 K must be divisible by 32.
// Both support arbitrary N, including 4, 24, 72, 96, 18432 and 262144.
cudaError_t hbm5_bf16_linear(const void* x_bf16, const void* w_bf16,
                            void* y, int rows, int out_dim, int in_dim,
                            int output_f32, cudaStream_t stream);
cudaError_t hbm5_mxfp8_linear(const Hbm5Mx8* x, const Hbm5Mx8* w,
                             void* y, int rows, int out_dim, int in_dim,
                             int output_f32, cudaStream_t stream);
// decode_order=1 uses single-token reduction association for each physical row.
// Zero retains the physical-row policy. Other values are invalid.
cudaError_t hbm5_mxfp8_linear_ordered(const Hbm5Mx8* x, const Hbm5Mx8* w,
                             void* y, int rows, int out_dim, int in_dim,
                             int output_f32, cudaStream_t stream, int decode_order);

// BF16 RMSNorm: weight[K], x and y [rows,K]. In-place y=x is allowed.
cudaError_t hbm5_rms_norm(const void* x, const void* weight, void* y,
                         int rows, int k, float eps, cudaStream_t stream);
// decode_order=1 uses single-token reduction association for each physical row.
// Zero retains the physical-row policy. Other values are invalid.
cudaError_t hbm5_rms_norm_ordered(const void* x, const void* weight, void* y,
                         int rows, int k, float eps, cudaStream_t stream, int decode_order);

typedef struct Hbm5WideWrite {
    const void* update;           // BF16 [T,3072]
    const void* extra_update;     // optional BF16 [T,3072], added in F32
    const void* write_logit;      // BF16 [3] from checkpoint
    const void* retention_logit;  // BF16 [3] from checkpoint
    void* streams_out;            // BF16 [T,3,3072], may alias streams_in
} Hbm5WideWrite;

typedef struct Hbm5WideRead {
    const void* read_logit;  // BF16 [3] from checkpoint
    const void* norm;        // BF16 [3072]
    void* normed;            // optional BF16 [T,3072]
    uint8_t* data;           // optional E4M3FN [T,3072], requires scale
    uint8_t* scale;          // optional UE8M0 [T,96], requires data
} Hbm5WideRead;

// Optional write followed by 0, 1 or 2 reads of BF16 streams [rows,3,3072].
// At least one write/read. second requires first. max_forget=.1, eps=1e-5.
// For shortcut_moe_pos1: read shortcut on PRE-attention streams using second.
// After attention, write + read shared FFN input; keep shortcut intact.
cudaError_t hbm5_wide(const void* streams_in, const Hbm5WideWrite* write,
                     const Hbm5WideRead* first, const Hbm5WideRead* second,
                     int rows, cudaStream_t stream);
// decode_order=1 uses single-token reduction association for each physical row.
// Zero retains the physical-row policy. Other values are invalid.
cudaError_t hbm5_wide_ordered(const void* streams_in, const Hbm5WideWrite* write,
                     const Hbm5WideRead* first, const Hbm5WideRead* second,
                     int rows, cudaStream_t stream, int decode_order);

typedef struct Hbm5FeedForward {
    Hbm5Mx8 w1;  // [intermediate,3072]
    Hbm5Mx8 w2;  // [3072,intermediate]
} Hbm5FeedForward;

// Dense (intermediate=12288) or shared (4096) clamped squared ReLU.
// Input is MXFP8 [rows,3072] from hbm5_wide or hbm5_quantize.
// Output BF16 [rows,3072]. Workspace 16-byte aligned, not shared concurrently.
size_t hbm5_ffn_workspace_bytes(int rows, int intermediate);
cudaError_t hbm5_dense_ffn(const Hbm5Mx8* x, const Hbm5FeedForward* weights,
                          void* y, int rows, int intermediate,
                          void* workspace, size_t bytes, cudaStream_t stream);
// decode_order=1 uses single-token reduction association for each physical row.
// Zero retains the physical-row policy. Other values are invalid.
cudaError_t hbm5_dense_ffn_ordered(const Hbm5Mx8* x, const Hbm5FeedForward* weights,
                          void* y, int rows, int intermediate,
                          void* workspace, size_t bytes, cudaStream_t stream, int decode_order);

// The host and device arrays must contain the same count+1 offsets into a
// contiguous row panel. The arrays begin at zero and end at rows. Each span
// must contain 17..64 rows. Host offsets are consumed at launch, device offsets
// stay live on stream. The caller keeps larger and smaller requests separate.
typedef struct Hbm5PrefillRows {
    const int32_t* host_offsets;
    const int32_t* device_offsets;
    int count;
} Hbm5PrefillRows;

cudaError_t hbm5_mxfp8_linear_prefill(const Hbm5Mx8* x,const Hbm5Mx8* w,void* y,
                                     int rows,int n,int k,cudaStream_t stream,
                                     const Hbm5PrefillRows* spans);
cudaError_t hbm5_dense_ffn_prefill(const Hbm5Mx8* x,const Hbm5FeedForward* weights,
                                  void* y,int rows,int intermediate,void* workspace,
                                  size_t bytes,cudaStream_t stream,const Hbm5PrefillRows* spans);

#ifdef __cplusplus
}
#endif
