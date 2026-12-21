#pragma once
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    HBM5_DSA_K = 2048,
    HBM5_DSA_PAGE = 64,
    HBM5_DSA_KV_BYTES = 528,       // K + V + four FP32 scales
    HBM5_DSA_DRAFT_BYTES = 1024,   // MTP uses unquantized BF16 K,V
    HBM5_DSA_INDEX_BYTES = 132,    // K e4m3 + FP32 scale
    HBM5_DSA_BAD_ROW = 8,
    HBM5_DSA_BAD_PAGE = 16,
    HBM5_DSA_NONFINITE = 32,
    HBM5_DSA_BAD_SELECTION = 64
};

// Host descriptors. Pointers refer to device memory. Token rows are packed by
// the scheduler. No RoPE. Physical pages may be shared for immutable prefixes.
// Distinct layers own distinct K/V projections. A "shared" DSA layer reuses
// logical top-k *indices*, never someone else's attention keys or values.
typedef struct Hbm5DsaPages {
    const int32_t* table;       // [sequences, pages_per_sequence], -1 = unmapped
    const int32_t* sequence;    // [tokens], null if sequences == 1
    const int32_t* position;    // [tokens], absolute, -1 = padding
    uint8_t* kv;                // [physical_pages,64,528] or [physical_pages,64,1024]
    uint8_t* index;             // [physical_pages,64*128 + 64*4], K first, scales last
    int32_t* errors;            // sticky status bits, initially zero
    int32_t tokens, sequences, pages_per_sequence, physical_pages;
    int32_t max_context;        // upper bound including current queries (1..1048576)
    int32_t draft;              // 0 = target; 1 = BF16 MTP
    // Optional [tokens] inclusive ancestor masks. Target packs eight nodes
    // per sequence in topological order, with one private page per octet.
    // Shifted D6 draft packs two siblings per sequence in one depth launch.
    // Depth one uses masks 1,2 and depth two uses 5,10. Bit 2*(d-1)+lane
    // selects a private KV/index row in the pair's page. The depth-zero
    // root is already in committed history. Position -1 disables a row.
#ifdef __cplusplus
    const uint8_t* tree_ancestors = nullptr;
    int32_t tree_page_base = 0;
    // Zero retains the legacy byte-mask ABI. A nonzero stride is the
    // row count per request, with low/high mask planes of tokens bytes.
    int32_t tree_stride = 0;
#else
    const uint8_t* tree_ancestors;
    int32_t tree_page_base;
    int32_t tree_stride;
#endif
} Hbm5DsaPages;

typedef struct Hbm5DsaInput {
    const void* query;       // BF16 [T,16,256]
    const void* key;         // BF16 [T,256]
    const void* value;       // BF16 [T,256]
    const void* index_q;     // BF16 [T,4,128], from wq_b after LayerNorm
    const void* index_k;     // BF16 [T,128], from wk before LayerNorm
    const void* k_norm_w;    // BF16 [128]
    const void* k_norm_b;    // BF16 [128]
    const void* weights;     // BF16 [T,4], from weights_proj
    int32_t* indices;        // [T,2048] logical positions, -1 padding
    void* output;            // BF16 [T,16,256] before wo
    uint8_t* quant_q;        // optional diagnostics [T,4,128] e4m3
    float* scaled_weights;   // optional diagnostics [T,4] FP32
    int32_t reuse_indices;   // 1 only for an index-sharing consumer
} Hbm5DsaInput;

// BF16 X[T,3072] times Wk[128,3072] and Ww[4,3072] in one launch.
// For cache-only updates out_w may be null, leaving only K to project.
cudaError_t hbm5_dsa_index_proj(const void* x, const void* wk, const void* ww,
                                void* out_k, void* out_w, int tokens, cudaStream_t stream);
// As above, with the checkpoint key's original byte alignment prior to upload.
cudaError_t hbm5_dsa_index_proj_aligned(const void* x, const void* wk, const void* ww,
                                       void* out_k, void* out_w, int tokens,
                                       uint8_t wk_alignment, cudaStream_t stream);
// Decode preserves the same per-client contraction at every batch size.
cudaError_t hbm5_dsa_index_proj_ordered(const void* x, const void* wk, const void* ww,
                                       void* out_k, void* out_w, int tokens,
                                       uint8_t wk_alignment, cudaStream_t stream,int decode);
// Cohort of 17..64-row initial prompts. Keep the small prefill HMMA reduction.
cudaError_t hbm5_dsa_index_proj_short(const void* x,const void* wk,const void* ww,
                                     void* out_k,void* out_w,int n,uint8_t wk_alignment,cudaStream_t stream);
cudaError_t hbm5_dsa_q_norm(const void* x, const void* w, const void* b,
                            void* out, int tokens, cudaStream_t stream);
size_t hbm5_dsa_workspace_bytes(int tokens, int max_context);
// Workspace, KV, index cache, query and quant_q must be 16-byte aligned.
// All remaining pointers need natural scalar alignment. No allocations,
// scalar readbacks or synchronizations. Valid selected sets use logical order.
cudaError_t hbm5_dsa_forward(const Hbm5DsaPages* pages, const Hbm5DsaInput* input,
                             void* workspace, size_t bytes, cudaStream_t stream);
// Decode rows use their own live key widths, including during tree verification.
cudaError_t hbm5_dsa_forward_ordered(const Hbm5DsaPages* pages, const Hbm5DsaInput* input,
                             void* workspace, size_t bytes, cudaStream_t stream, int decode_order);
// Refresh K/V and the normalized FP8 index key only. Used by shifted draft
// prefill and post-verify cache repair. Only key, value, index_k, k_norm_w,
// and k_norm_b are read from input. All other fields may be null/zero.
cudaError_t hbm5_dsa_cache_write(const Hbm5DsaPages* pages, const Hbm5DsaInput* input,
                                cudaStream_t stream);

// Diagnostic entrypoints for isolating the selector from the attention kernel.
cudaError_t hbm5_dsa_select(const Hbm5DsaPages* pages, const uint8_t* quant_q,
                            const float* scaled_weights, int32_t* indices,
                            void* workspace, size_t bytes, cudaStream_t stream);
cudaError_t hbm5_dsa_attend(const Hbm5DsaPages* pages, const void* query,
                            const int32_t* indices, void* output, void* workspace,
                            size_t bytes, cudaStream_t stream);
// Decode rows use their own live key widths, including during tree verification.
cudaError_t hbm5_dsa_attend_ordered(const Hbm5DsaPages* pages, const void* query,
                            const int32_t* indices, void* output, void* workspace,
                            size_t bytes, cudaStream_t stream, int decode_order);

// Initial 17..64-row prompts. host_offsets are consumed at launch.
// first is the global starting row of this at-most-128-row slice.
cudaError_t hbm5_dsa_attend_short(const Hbm5DsaPages* pages,const void* query,
                                  const int32_t* indices,void* output,void* workspace,
                                  size_t bytes,cudaStream_t stream,
                                  const int32_t* host_offsets,int count,int first);

#ifdef __cplusplus
}
#endif
