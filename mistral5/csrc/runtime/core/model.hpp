#pragma once
#include "backend.hpp"
#include "weights.hpp"
#include "ops.hpp"
#include "decode_kernels.hpp"
#include "gdp_route.hpp"
#include "../../gdp/layer.h"

namespace hbm5::native {
inline constexpr size_t state_elements = size_t(gdp_layers)*HBM5_GDP_STATE_FLOATS;
inline constexpr size_t history_elements = size_t(gdp_layers)*HBM5_GDP_HISTORY_BF16;
inline constexpr size_t snapshot_bytes = state_elements*sizeof(float)+history_elements*sizeof(BF);
inline constexpr size_t kv_bytes = dsa_layers*HBM5_DSA_KV_BYTES + HBM5_DSA_DRAFT_BYTES +
                                   (dsa_layers+1)*HBM5_DSA_INDEX_BYTES;
inline constexpr size_t page_bytes = page*kv_bytes;
inline constexpr int page_columns = max_length/page;
static_assert(snapshot_bytes==28409856 && kv_bytes==6436);

// All arrays are device-resident. Sequence IDs address physical page-table
// rows, not necessarily contiguous active batch ordinals. GDP reads and writes
// are explicit slot IDs in a separate FP32 state + raw history pool.
struct Batch {
    int tokens, sequences, context;
    const int32_t *sequence, *position, *read, *write, *start, *offset;
    bool prefill;
    const int32_t* branch_table{};
    int branch_rows{};
    bool explicit_pdl{};
    const int8_t* parent_idx{};
    const uint8_t* tree_ancestors{};
    int tree_page_base{};
    // Non-null only for a common initial prefill turn of 17..64-row spans.
    // The host offsets live through all dispatch calls. Kernel parameters
    // receive only the corresponding device offsets.
    const Hbm5PrefillRows* short_spans{};
    // Only a singleton decode target may borrow its currently dead p scores.
    void* routed_workspace{};
    int tree_stride{};
};

struct CacheView {
    int table_rows, pages, slots;
    int32_t *table, *errors;
    std::array<uint8_t*,dsa_layers+1> kv,index;
    float* state;
    BF* history;
    Hbm5DsaPages layer(int ordinal, const Batch&, int begin, int count) const;
};

class Cache {
    DeviceBuffer store;
public:
    CacheView device{};
    Cache(int table_rows,int pages,int slots,cudaStream_t);
    size_t size() const { return store.size(); }
};

// Diagnostic buffers are entirely optional and never read by generation.
// Logical layout [72,n,3,3072] for target, [n,3072] per MTP field.
struct MtpTrace {
    BF *norm_pair{}, *linear{}, *attention{}, *post{}, *routed{}, *shared{};
    BF *attention_input{}, *q{}, *k{}, *v{}, *pre_wo{}, *shortcut{}, *input{};
    struct Packed { uint8_t *values{}, *scales{}; };
    Packed embed_mx{}, attention_mx{}, wo_mx{}, input_mx{};
};

struct PrefillMap;
struct PrefillPlan;
class Network {
    int limit_, context_;
    DecodeKernels kernels_;
    Weights w_;
    gdp_route::Counts gdp_counts_{};
    CacheView pool_;
    DeviceBuffer compute_,scratch_,vocab_counts_;
    // Distinct immutable IDs. A long-context selection can overwrite ids_.
    DeviceBuffer causal_ids_,step_bias_;
    Options options_;
    struct TailScratch {
        DeviceBuffer storage;
        BF *entry{}, *shortcut{};
        uint8_t *data{}, *scale{};
        float* work{};
        int *skip{}, *reuse{};
    } tail_;
    BF *streams_,*x_,*pair_,*residual_,*routed_,*shared_,*shortcut_;
    uint8_t *data_, *scale_;
    BF *q_,*k_,*v_,*index_q_,*index_k_,*index_w_,*index_in_,*pre_wo_;
    int32_t* ids_;
    void validate(const Batch&,bool target) const;
    Hbm5Mx8 quant(const BF*,int n,int k,cudaStream_t);
    void attention(const DSA&,int,const Batch&,bool,Hbm5Mx8,cudaStream_t);
public:
    Network(int max_rows,int max_context,CacheView cache,bool turbo=false,bool model_draft=false,
            int drafter_overlay=0,const std::string& drafter_path={},DecodeKernels kernels={},bool draft_fp4=false,
            const Options& options={});
    bool extended_decode() const { return kernels_.complete(); }
    const Weights& weights() const { return w_; }
    const gdp_route::Counts& gdp_counts() const { return gdp_counts_; }
    void completed_gdp_graph(int planes,int rows,int rounds) {
        gdp_counts_.graph(w_.turbo,planes,rows,rounds);
    }
    size_t workspace_bytes() const { return compute_.size()+scratch_.size()+vocab_counts_.size()+causal_ids_.size()+tail_.storage.size(); }
    const VocabStats* vocab_counts() const { return vocab_counts_.data<VocabStats>(); }
    // Host queues a fixed DAG. There is no dynamic routing, readback, Python
    // dispatch, stream creation or allocation in any of these calls.
    // One prefill turn with shared metadata. Optional target traces are
    // grouped by invocation, then [layer, rows in that invocation, streams, width].
    int prefill(const PrefillPlan&,const PrefillMap& host,const PrefillMap& dev,
                BF* hidden,cudaStream_t,BF* span_traces=nullptr);
    void target(const Batch&,const int32_t* ids,BF* hidden,cudaStream_t,
                Images images={}, BF* trace=nullptr);
    // Null output materializes the shifted MTP KV/index history only.
    // Used for known target prefix transitions, never to replace a draft.
    void mtp(const Batch&,const int32_t* ids,const BF* input,BF* output,cudaStream_t,
             Images images={}, const MtpTrace* trace=nullptr,const int* last_rows=nullptr,int depth=0,const uint8_t* use_think_step=nullptr);
    void lite(const int32_t* ids,const BF* anchor,const BF* z0,const BF* parent,BF* out,
              int rows,int depth,cudaStream_t,const BF* context=nullptr,int fan=1);
    void remember(const int* ids,const BF* h,const int* slots,const int* positions,
                  BF* ring,int rows,cudaStream_t,Images images={});
    void lite_anchor(const int* slots,const Sequence*,const BF* ring,BF* context,int batch,cudaStream_t);
    // Full diagnostic logits, or the exact filtered support needed for sampling.
    // The mapped draft never participates in full teacher-forced comparisons.
    void draft_logits(const BF* hidden,int rows,float* out,cudaStream_t);
    void target_logits(const BF* hidden,int rows,float* out,Sampling sampling,int stride,cudaStream_t);
    void logits(const BF* hidden,int rows,float* logits,cudaStream_t);
};
} // namespace hbm5::native
