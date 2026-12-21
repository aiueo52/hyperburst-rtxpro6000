#pragma once
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    HBM5_GDP_HEADS = 24,
    HBM5_GDP_CHANNELS = 16896,
    HBM5_GDP_PROJECTED = 18432,
    HBM5_GDP_LOGITS = 96,
    HBM5_GDP_OUTPUT = 1536,
    HBM5_GDP_STATE_FLOATS = 24 * 64 * 128,
    HBM5_GDP_HISTORY_BF16 = 3 * 16896,
    HBM5_GDP_PAGE = 64,
    HBM5_GDP_FRESH = -1,
    HBM5_GDP_PAD = -2,
    HBM5_GDP_SKIP = -1,
    HBM5_GDP_BAD_RANGE = 1,
    HBM5_GDP_BAD_SLOT = 2,
    HBM5_GDP_BAD_BOUNDARY = 4,
    HBM5_GDP_BAD_TREE = 128,
};

// Host descriptor. Every pointer inside it is a device address. Packed rows,
// contiguous last dimension, BF16 where no scalar type is specified.
typedef struct Hbm5GdpArgs {
    const void *qkv_gate;   // [T,18432] Q[24,128] K[24,3,128] V[24,3,64] gate[24,64]
    const void *decay_beta; // [T,96] decay[24], beta logits[24,3]
    const void *conv;       // [16896,4] filters in Q,K,V order, oldest first
    const float *a_log;     // [24] converted from BF16 on load
    const float *dt_bias;   // [24] converted from BF16 on load
    const void *o_norm;     // [24,64]
    void *pre_wo;           // [T,1536] SiLU-gated then per-head RMS-normalized
    float *state;           // [slots,24,64,128], FP32
    void *history;          // [slots,3,16896], raw projected Q,K,V, oldest first
    const int32_t *offsets; // [B+1], 0 ... T. Null for T/B equal-length rows.
    const int32_t *read_slots;  // [B], -1 for zero, -2 for padding. Null = 0..B-1.
    const int32_t *write_slots; // [T], -1 skip. Null = final in place.
    const int32_t *positions;   // [B] absolute start position, null = page aligned
    int32_t *error_bits;    // caller-zeroed device int, required for device index maps
    int32_t tokens;         // T in [1,1048576]
    int32_t sequences;      // B in [1,64]
    int32_t slots;          // capacity in each pool
    int32_t use_pdl;        // 0 serial, 1 stream PDL, 2 explicit graph PDL edge
    int64_t state_stride;   // floats per slot, 0 = contiguous
    int64_t history_stride; // BF16 elements per slot, 0 = contiguous
    // Optional device [B,8] or captured [B,16], root -1 and local parent < current node.
    // All states read from one prefix. Each node may name a private snapshot.
#ifdef __cplusplus
    const int8_t *parent_idx = nullptr;
#else
    const int8_t *parent_idx;
#endif
} Hbm5GdpArgs;

// One-time lossless BF16 permutation for the QKV/gate and WO matrices.
// Scratch holds n*k BF16s. The result replaces the original device copy.
cudaError_t hbm5_gdp_pack_bf16(void *w, int n, int k, void *scratch,
                                size_t bytes, cudaStream_t stream);

// Optional on-load two-digit E4M3 format for QKV/gate and WO.
// Data holds n*k high bytes followed by n*k/2 residual bytes. Metadata
// contains n*k/32 bytes, allocated as n*k/64 uint16_t words.
// The caller zeroes invalid before enqueue and checks it before use.
cudaError_t hbm5_gdp_pack_d4(const void* src,uint8_t* data,uint16_t* metadata,
                              int n,int k,uint32_t* invalid,cudaStream_t stream);

// Six contiguous original BF16 outputs to two token-major matrices.
cudaError_t hbm5_gdp_pack_projections(const void* src,const void* beta,
                                      void* qkv,void* db,int n,cudaStream_t stream);

// No allocation or synchronization. Width per sequence 0..16. Explicit write
// maps allow each accepted prefix to resume from both S and the raw history.
// Never share a writable slot between sequences. Shared immutable reads are OK.
cudaError_t hbm5_gdp_tail(const Hbm5GdpArgs *args, cudaStream_t stream);
cudaError_t hbm5_gdp_decode(const Hbm5GdpArgs *args, cudaStream_t stream);

// Workspace in bytes, aligned to 16 bytes. A zero return indicates bad inputs.
size_t hbm5_gdp_prefill_workspace_bytes(int tokens, int sequences);

// Chunk-parallel compact WY. Nonnegative writes must be on an absolute
// multiple of 64 tokens (or the final token of a sequence). No read slot may
// alias a write slot except a sequence's own final write.
cudaError_t hbm5_gdp_prefill(const Hbm5GdpArgs *args, void *workspace,
                             size_t workspace_bytes, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
