#pragma once

#include "../quant_gemm/m5_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// Exactly 512 descriptors in expert-id order on the device. The four arrays
// in each entry are raw U8 checkpoint tensors. Low nibble = even K element.
// Tables may point into separate shards. No CuTe scale swizzle.
typedef struct Hbm5Expert {
    const uint8_t* w1;  // E2M1 [4096,384]   packed
    const uint8_t* s1;  // UE8M0 [4096,24]
    const uint8_t* w2;  // E2M1 [768,2048]   packed
    const uint8_t* s2;  // UE8M0 [768,128]
} Hbm5Expert;

// Legacy C entry points for existing clients. Native kernels need no handle.
typedef struct Hbm5GdpProjection Hbm5GdpProjection;
cudaError_t hbm5_moe_blas_create(Hbm5GdpProjection** out);
cudaError_t hbm5_moe_blas_destroy(Hbm5GdpProjection* projection);

typedef struct Hbm5MoeWeights {
    const float* gate;         // F32 [512,3072] expanded from BF16 on load
    const float* router_bias;  // F32 [512]
    const void* down;          // BF16 [768,3072]
    const void* latent_norm;   // BF16 [768] on weighted expert sum
    const void* up;            // BF16 [3072,768]
    const Hbm5Expert* experts; // device table [512]
    Hbm5FeedForward shared;    // intermediate=4096
    Hbm5GdpProjection* projection; // optional compatibility handle, ignored
} Hbm5MoeWeights;

typedef struct Hbm5MoeTurbo {
    Hbm5Fp8W down; // [768,3072]
    Hbm5Fp8W up;   // [3072,768]
} Hbm5MoeTurbo;

// One-time transformation of the GPU-resident W1 and W2 copies. Weights and
// UE8M0 scales are permuted in place. Both arrays must be writable, aligned
// to 16 bytes and disjoint for every expert. Call once per table before
// hbm5_moe_fused. The legacy routed/forward entry points use original layout.
cudaError_t hbm5_moe_pack_experts(const Hbm5Expert* table, cudaStream_t stream);

// Phase 2 target uses write != NULL with in-place streams_out [T,3,3072].
// update and extra_update are supplied by the fused kernel. For MTP pass
// write=NULL with two distinct BF16 [T,3072] outputs. A null or all-zero
// turbo descriptor selects BF16 down/up. Mixed precisions are rejected.
cudaError_t hbm5_moe_fused(const void* shortcut, const Hbm5Mx8* shared_input,
                          const Hbm5MoeWeights* weights, const Hbm5MoeTurbo* turbo,
                          void* routed, void* shared, const Hbm5WideWrite* write,
                          int rows, void* workspace, size_t bytes,
                          cudaStream_t stream);
// decode_order=1 uses single-token reduction association for each physical row.
// Zero retains the physical-row policy. Other values are invalid.
// source_alignment is the original checkpoint alignment in bytes, capped at 16.
cudaError_t hbm5_moe_fused_ordered(const void* shortcut, const Hbm5Mx8* shared_input,
                          const Hbm5MoeWeights* weights, const Hbm5MoeTurbo* turbo,
                          void* routed, void* shared, const Hbm5WideWrite* write,
                          int rows, void* workspace, size_t bytes,
                          cudaStream_t stream, int decode_order, unsigned source_alignment);

// Single-plane turbo. Both projections use hbm5_pack_fp8_b32. Pass tiled
// shared weights on decode, original shared weights on physical prefill.
// Neither the checkpoint BF16 down/up matrices nor any residual is consumed.
cudaError_t hbm5_moe_fused_single(const void* shortcut,const Hbm5Mx8* input,
                                     const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                                     void* routed,void* shared,const Hbm5WideWrite* write,
                                     int rows,void* workspace,size_t bytes,cudaStream_t stream, int decode_order,unsigned source_alignment);

// Original BF16 bottleneck projections on n8 HMMA, with the same grouped
// experts and shared-matrix layout contract as hbm5_moe_fused_single.
// Down and up must be at least 4-byte aligned. No packed gate is consumed.
cudaError_t hbm5_moe_fused_bf8(const void* shortcut,const Hbm5Mx8* input,
                      const Hbm5MoeWeights* w,void* routed,void* shared,const Hbm5WideWrite* write,
                      int rows,void* workspace,size_t bytes,cudaStream_t stream,
                      int decode_order,unsigned source_alignment);

// Collective target prefill, using tiled shared matrices for 17..64-row spans.
cudaError_t hbm5_moe_fused_short_bf8(const void* shortcut,const Hbm5Mx8* input,
                      const Hbm5MoeWeights* tiled,const Hbm5WideWrite* write,int rows,
                      void* workspace,size_t bytes,cudaStream_t stream,
                      unsigned alignment,const Hbm5PrefillRows* spans);

// Optional normal-mode input slab. Storage must be 16-byte aligned and
// have at least hbm5_moe_input_bytes() bytes. The caller starts errors
// at zero and checks the count after completing all asynchronous packs.
size_t hbm5_moe_input_bytes(void);
cudaError_t hbm5_pack_moe_input(const Hbm5MoeWeights* weights,void* storage,size_t bytes,
                                uint32_t* errors,cudaStream_t stream);
cudaError_t hbm5_moe_fused_prepared(const void* shortcut,const Hbm5Mx8* shared_input,
                            const Hbm5MoeWeights* weights,const void* prepared,
                            void* routed,void* shared,const Hbm5WideWrite* write,
                            int rows,void* workspace,size_t bytes,cudaStream_t stream,
                            int decode_order,unsigned source_alignment);

// The normal graph slab starts with the complete hbm5_pack_moe_input
// prefix. The extended layout is required only by the guarded entry point.
// Both BF16 source projections are valid and at least four-byte aligned.
size_t hbm5_moe_guarded_bytes(void);
cudaError_t hbm5_pack_moe_guarded(const Hbm5MoeWeights* weights,void* storage,size_t bytes,
                                uint32_t* errors,cudaStream_t stream);
cudaError_t hbm5_moe_fused_guarded(const void* shortcut,const Hbm5Mx8* shared_input,
                            const Hbm5MoeWeights* weights,const void* prepared,
                            void* routed,void* shared,const Hbm5WideWrite* write,
                            int rows,void* workspace,size_t bytes,cudaStream_t stream,
                            unsigned source_alignment);

// The L4 packers remain available for historical conversion tools.
// L4 inference is retired. Valid L4 calls return cudaErrorNotSupported
// without launching a kernel. Invalid calls retain cudaErrorInvalidValue.
// Distinct L4 descriptor layout. data points to 3*N*K/2 bytes (high then
// residual digits), scale to N*K/32 bytes of exponent and shift metadata.
// Caller supplies a device error counter initialized to zero before packing.
// Inspect the counter after stream completion and reject unsupported data.

// A second physical layout of the same corrected FP8 768x3072 matrix.
// The lane-major buffer is distinct from the stripe-major input descriptor.
cudaError_t hbm5_pack_moe_lanes(const void* weights,uint8_t* data,uint16_t* metadata,
                               int n,int k,uint32_t* errors,cudaStream_t stream);
cudaError_t hbm5_moe_fused_lanes(const void* shortcut,const Hbm5Mx8* input,
                          const Hbm5MoeWeights* w,const Hbm5MoeTurbo* turbo,
                          Hbm5Fp8W lanes,void* routed,void* shared,const Hbm5WideWrite* write,
                          int rows,void* workspace,size_t bytes,cudaStream_t stream,unsigned alignment);

cudaError_t hbm5_pack_moe_l4(const void* weights,uint8_t* data,uint16_t* metadata,
                             int n,int k,uint32_t* errors,cudaStream_t stream);
// Historical stripe-major projection symbols. Complete L4 descriptors
// return cudaErrorNotSupported, as with hbm5_moe_fused_lanes above.
cudaError_t hbm5_moe_fused_l4(const void* shortcut, const Hbm5Mx8* shared_input,
                          const Hbm5MoeWeights* weights, const Hbm5MoeTurbo* turbo,
                          void* routed, void* shared, const Hbm5WideWrite* write,
                          int rows, void* workspace, size_t bytes,
                          cudaStream_t stream, int decode_order, unsigned source_alignment);
cudaError_t hbm5_moe_fused_l4_float(const void* shortcut, const Hbm5Mx8* shared_input,
                          const Hbm5MoeWeights* weights, const Hbm5MoeTurbo* turbo,
                          void* routed, void* shared, const Hbm5WideWrite* write,
                          int rows, void* workspace, size_t bytes,
                          cudaStream_t stream, int decode_order, unsigned source_alignment);


// Optional host descriptor for unit tests. Each non-null pointer must be an
// independent device allocation of the indicated shape. No host readback.
typedef struct Hbm5MoeDiagnostics {
    float* router_logits;   // [rows,512]
    int32_t* expert_ids;    // [rows,10]
    float* expert_weights;  // [rows,10]
    void* latent;           // BF16 [rows,768], before quantization
    void* weighted_sum;     // BF16 [rows,768], before RMSNorm
} Hbm5MoeDiagnostics;

// Scores = sigmoid(logits), sorted by scores + bias (ties: lower id first).
// Return unbiased scores normalized over the selected 10 and scaled by 3.16.
cudaError_t hbm5_route_top10(const float* logits, const float* router_bias,
                            int32_t* ids, float* weights, int rows,
                            cudaStream_t stream);

// Workspace is 16-byte aligned and private to this invocation. Same size query
// for routed-only and full MoE. Other ABI / stream rules are in m5_quant.h.
size_t hbm5_moe_workspace_bytes(int rows);

// shortcut is the PRE-attention BF16 normalized shortcut [rows,3072].
// routed and shared are distinct BF16 [rows,3072] outputs. Use them directly
// as update/extra_update in hbm5_wide so their sum is formed in F32.
// For MTP the shortcut is norm(shortcut_in) without the three-stream read.
// Concurrent streams require separate workspace.
cudaError_t hbm5_routed_moe(const void* shortcut, const Hbm5MoeWeights* weights,
                           void* routed, int rows, void* workspace, size_t bytes,
                           const Hbm5MoeDiagnostics* diagnostics,
                           cudaStream_t stream);
cudaError_t hbm5_moe_forward(const void* shortcut, const Hbm5Mx8* shared_input,
                            const Hbm5MoeWeights* weights, void* routed,
                            void* shared, int rows, void* workspace, size_t bytes,
                            const Hbm5MoeDiagnostics* diagnostics,
                            cudaStream_t stream);

// Internal short target-prefill path. Tiled MX8 shared matrices, originals
// for the remaining FP32/BF16 matrices. Each source length is 17..64.
// A null spans pointer denotes one complete unpadded request.
// Single-digit turbo requires empty lane_down. The retired L4 layout
// with a lane-major down buffer returns cudaErrorNotSupported.
cudaError_t hbm5_moe_fused_short(const void* shortcut,const Hbm5Mx8* input,
                            const Hbm5MoeWeights* tiled,const Hbm5MoeTurbo* turbo,
                            Hbm5Fp8W lane_down,Hbm5Mx8 original_w1,const Hbm5WideWrite* write,int rows,
                            void* workspace,size_t bytes,cudaStream_t stream,
                            unsigned alignment,const Hbm5PrefillRows* spans);

// Internal T257..4096 physical BF16 prefill with tiled shared MX8 pairs.
// A non-null turbo descriptor requests retired L4 (cudaErrorNotSupported).
// Use hbm5_moe_fused_single for single-digit turbo prefill.
cudaError_t hbm5_moe_fused_panels(const void* shortcut,const Hbm5Mx8* input,
                         const Hbm5MoeWeights* tiled,const Hbm5MoeTurbo* turbo,Hbm5Fp8W down_lanes,
                         void* routed,void* shared,const Hbm5WideWrite* write,
                         int rows,void* workspace,size_t bytes,cudaStream_t stream,
                         unsigned source_alignment);

// Packed experts, row-major shared matrices, BF16 down/up. A non-null
// turbo descriptor requests retired L4 (cudaErrorNotSupported).
// No additional storage beyond hbm5_moe_workspace_bytes(rows) is required.
cudaError_t hbm5_moe_fused_prefill(const void* shortcut,const Hbm5Mx8* input,
                               const Hbm5MoeWeights* weights,const Hbm5MoeTurbo* turbo,
                               void* routed,void* shared,const Hbm5WideWrite* write,
                               int rows,void* workspace,size_t bytes,cudaStream_t stream,
                               unsigned source_alignment,const Hbm5PrefillRows* spans);

cudaError_t hbm5_moe_fused_split17(const void* shortcut,const Hbm5Mx8* input,
          const Hbm5MoeWeights* w,const void* prepared,const Hbm5WideWrite* wr,
          int rows,void* workspace,size_t bytes,cudaStream_t s,unsigned align);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
// Host-only launch context. The device sees a value argument captured in
// the graph. Keep the public C weight descriptor and its callers ABI-stable.
struct Hbm5RoutePlan {
    int tree_width; // contiguous rows per sequence, 1 for physical prefill
    int k_root, k_spec;
    float mass, tau_cold;
    const float* bias_delta; // optional [512] additive selection bias
    int* reuse_ids;         // [rows,10], private per tail layer
    int reuse;              // 0 off, 1 save, 2 auto, 3 force
    const int32_t* positions{}; // negative marks unused verification rows
    int leaf_cap=0;
    float beta=1.f;         // exponent for compensating dropped mass
};
inline thread_local Hbm5RoutePlan hbm5_route_plan{};
class Hbm5RouteScope {
    const Hbm5RoutePlan previous;
public:
    explicit Hbm5RouteScope(Hbm5RoutePlan plan) : previous(hbm5_route_plan) {
        hbm5_route_plan=plan;
    }
    ~Hbm5RouteScope() { hbm5_route_plan=previous; }
    Hbm5RouteScope(const Hbm5RouteScope&)=delete;
    Hbm5RouteScope& operator=(const Hbm5RouteScope&)=delete;
};
#endif
