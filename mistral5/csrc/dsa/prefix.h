#pragma once
#include "dsa.h"
#include "../quant_gemm/m5_quant.h"

// Target-only chronological attention for a single speculative request.
// The scheduler has already written every key. Row zero starts the common
// suffix, and all live rows have depth <= tokens-1 in this branch.
extern "C" cudaError_t hbm5_dsa_attend_prefix(const Hbm5DsaPages* pages,
        const void* query,void* output,void* workspace,size_t bytes,cudaStream_t stream);

extern "C" cudaError_t hbm5_dsa_guarded16(Hbm5Mx8 x,Hbm5Mx8 w,void* y,cudaStream_t s);
inline size_t hbm5_dsa_prefix_workspace_bytes(int rows,int context) {
    return size_t(rows)*((context+63)/64)*(16*258+16*64)*sizeof(float);
}

extern "C" cudaError_t hbm5_dsa_wide(const void* streams,const Hbm5WideWrite* write,
        const Hbm5WideRead* first,const Hbm5WideRead* second,int rows,cudaStream_t stream);

// Unique score-ordered selector IDs for one speculative target request.
inline size_t hbm5_dsa_selected_workspace_bytes(int rows,int context) {
    return hbm5_dsa_prefix_workspace_bytes(rows,2048)+size_t(rows)*context*sizeof(uint16_t);
}
extern "C" cudaError_t hbm5_dsa_attend_selected(const Hbm5DsaPages* pages,
        const void* query,const int* ids,void* output,void* workspace,size_t bytes,cudaStream_t stream);

// Selector and attention share scratch except the sorted permutation.
extern "C" cudaError_t hbm5_dsa_forward_selected(const Hbm5DsaPages* pages,
        const Hbm5DsaInput* input,void* workspace,size_t bytes,cudaStream_t stream,int decode_order);
