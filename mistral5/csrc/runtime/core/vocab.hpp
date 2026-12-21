#pragma once
#include "sampling.hpp"
#include "../../quant_gemm/m5_quant.h"

namespace hbm5::native {
struct VocabNorm {
    float original, delta;
};
struct VocabWeights {
    const uint16_t* bf16;
    Hbm5Fp8W target;
    Hbm5Mx8 draft; // 16x32 E4M3 (packed4 uses E2M1) with E8M0 scales
    const int32_t* ids;
    const VocabNorm* norm;
    const DraftLookup* inverse{};
    int columns=shortlist;
    bool packed4=false;
};
struct VocabStats {
    unsigned long long rows, extra_rows, extra_tokens, full_rows;
};
// FP8 weights are fixed for the lifetime of the network. The IDs and upper
// bounds are prepared once on the upload stream before the first prompt.
cudaError_t prepare_vocabulary(const VocabWeights&,int32_t* ids,VocabNorm*,cudaStream_t);
cudaError_t project_draft(Hbm5Mx8 x,Hbm5Mx8 tiled_draft,float* scores,int rows,cudaStream_t);
cudaError_t project_draft_columns(Hbm5Mx8 x,Hbm5Mx8 tiled_draft,float* scores,int rows,cudaStream_t,int columns,bool packed4=false);
size_t vocabulary_workspace_bytes(int rows,bool turbo);
cudaError_t project_vocabulary(const VocabWeights&,const uint16_t* hidden,int rows,float* scores,
                               void* tmp,size_t bytes,const Sampling* sampling,int stride,
                               VocabStats* counts,cudaStream_t);
} // namespace hbm5::native
