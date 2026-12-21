#pragma once
#include "gdp.h"
#include "../quant_gemm/m5_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// Compatibility handle for the M1 runner. Native projections use only caller
// storage and do not require this handle or a BLAS library.
typedef struct Hbm5GdpProjection Hbm5GdpProjection;
cudaError_t hbm5_gdp_blas_create(Hbm5GdpProjection** out);
cudaError_t hbm5_gdp_blas_destroy(Hbm5GdpProjection* projection);
size_t hbm5_gdp_blas_workspace_bytes(void);

typedef struct Hbm5GdpLayer {
    const void *streams_in;     // BF16 [T,3,3072]
    const void *w_qkv_gate;     // BF16 [18432,3072], concat Q,K,V,wo_gate
    const void *w_decay_beta;   // BF16 [96,3072], concat decay,beta
    const void *w_o;            // BF16 [3072,1536]
    Hbm5WideRead reader;        // required BF16 normed output [T,3072]
    const Hbm5WideRead *shortcut; // optional SECOND read from streams_in
    Hbm5WideWrite writer;       // update supplied by layer, no extra_update
    const Hbm5WideRead *next;   // optional simultaneous post-write FFN read
    Hbm5GdpArgs core;           // qkv_gate, decay_beta and pre_wo supplied by layer
    Hbm5GdpProjection *projection; // optional, ignored by the layer
    // packed_bf16 selects storage without changing the layer ABI.
    // 0 uses raw BF16 or standard tiled FP8, 1 uses permuted BF16.
    // Legacy two-digit storage (2) is unsupported. Turbo uses only the tiled B32 layout.
#ifdef __cplusplus
    Hbm5Fp8W qkv_fp8{}, wo_fp8{};
    int32_t packed_bf16 = 0;
    // Natural byte alignment of each original BF16 tensor group before the
    // lossless packed permutation. The fields fit the previous trailing pad.
    uint8_t qkv_alignment=16, db_alignment=16, wo_alignment=16;
    uint8_t decode_rms=0;  // Use a single logical row for independent decode branches.
#else
    Hbm5Fp8W qkv_fp8, wo_fp8;
    int32_t packed_bf16;
    uint8_t qkv_alignment, db_alignment, wo_alignment, decode_rms;
#endif
} Hbm5GdpLayer;


// Optional second layout of the permuted normal BF16 projection for
// four or eight decode rows. Each group either expands all BF16 bits or
// reads the original group. Exponents need no floating point rounding.
enum { HBM5_GDP_PACKET_BYTES = HBM5_GDP_PROJECTED*3072/4*6+HBM5_GDP_PROJECTED*3072/2048*2 };
cudaError_t hbm5_gdp_pack_packet(const void* source,void* packet,size_t bytes,void* tmp,
                                 size_t scratch,unsigned* errors,cudaStream_t s);
cudaError_t hbm5_gdp_layer_packet(const Hbm5GdpLayer* layer,void* packet,void* workspace,
                                  size_t bytes,cudaStream_t stream);

// On turbo devices, a second layout of the paired FP8 digits for
// selected wide-decode coordinates occupies the retired upload buffer.
enum { HBM5_GDP_LANE_BYTES=HBM5_GDP_PROJECTED*3072*2 };
cudaError_t hbm5_gdp_pack_lanes(Hbm5Fp8W source,void* lanes,size_t bytes,
                                 uint32_t* errors,cudaStream_t stream);
cudaError_t hbm5_gdp_layer_lanes(const Hbm5GdpLayer* layer,void* lanes,void* workspace,
                                  size_t bytes,cudaStream_t stream);

// Optional turbo WO layout occupies a separate caller-owned allocation.
enum { HBM5_GDP_WO_LANE_BYTES=HBM5_GDP_OUTPUT*3072*2 };
cudaError_t hbm5_gdp_pack_wo_lanes(Hbm5Fp8W source,void* lanes,size_t bytes,
                                    uint32_t* errors,cudaStream_t stream);
cudaError_t hbm5_gdp_layer_cached(const Hbm5GdpLayer* layer,void* packet,void* wo_lanes,
                                   void* workspace,size_t bytes,cudaStream_t stream);

// prefill=0: fused decode/verify. prefill=1: compact WY. Workspace is
// caller-owned, 16-byte aligned, and may be reused after this stream finishes.
size_t hbm5_gdp_layer_workspace_bytes(int tokens, int sequences, int prefill);
cudaError_t hbm5_gdp_layer(const Hbm5GdpLayer *layer, int prefill,
                           void *workspace, size_t bytes, cudaStream_t stream);
// Contiguous short-prompt prefill. The host validates each span has
// 17..64 rows and supplies offsets for at least two sequences. Reuse
// hbm5_gdp_layer_workspace_bytes(tokens,sequences,1).
cudaError_t hbm5_gdp_layer_grouped(const Hbm5GdpLayer *layer,void *workspace,
                                   size_t bytes,cudaStream_t stream);

#ifdef __cplusplus
}

namespace hbm5::gdp {
// Decoder-only composite storage with a single B32 WQ and permuted
// BF16 WO. No WQ BF16 pointer may accompany a selected dispatch.
inline constexpr int decode_b32=4, decode_mx32=5;
bool single_producer(const void* data,size_t bytes,int rows,Hbm5Fp8W& operand);
inline constexpr bool has_wq_lanes(int n,int alignment) {
    return n>=(alignment==16 ? 64:128) && n<=256 && !(n&3);
}
enum class WoRoute { original, joined, wide };
inline constexpr WoRoute wo_route(int n,bool prefill,bool turbo,const void* lanes) {
    if (prefill || !turbo || !lanes) return WoRoute::original;
    if (n>=128 && n<=256 && !(n&3)) return WoRoute::wide;
    switch(n) {
    case 48: case 56: case 64: case 80: case 96: case 112: case 124:
        return WoRoute::joined;
    default: return WoRoute::original;
    }
}
// Only model-owned A16 layouts have the palette descriptors. Public
// packet calls keep their original format and validation. The legacy
// T8 reader uses only the low 48 flag bits in each header.
inline bool model_palette(int alignment,const void* packet) {
    return alignment==16 && packet && !(reinterpret_cast<uintptr_t>(packet)&31u);
}
cudaError_t pack_model_packet(int alignment,const void* source,void* packet,size_t bytes,
                              void* tmp,size_t scratch,unsigned* errors,cudaStream_t stream);
cudaError_t layer_model_packet(const Hbm5GdpLayer* layer,void* packet,void* workspace,
                               size_t bytes,cudaStream_t stream,bool turbo=false);
} // namespace hbm5::gdp
#endif
