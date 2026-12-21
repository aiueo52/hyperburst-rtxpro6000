#pragma once
#include "cycle.hpp"
#include "model.hpp"
#include "policy.hpp"
#include <memory>
#include <map>
#include <tuple>

namespace hbm5::native {
inline int max_decoders(const Options& o) {
    return std::min(o.capacity,max_batch/o.tree_width);
}
inline int max_paths(const Options& o) {return max_decoders(o)*o.tree_width;}
inline int tree_slots(const Options& o) {
    return o.spec_mode!="linear3" ? std::min(o.capacity,tree_clients):0;
}
inline int tree_extent(const Options& o) {return o.spec_mode=="tree16"?wide_nodes:tree_nodes;}
inline bool extended_verifier(const Options& o) {
    return o.spec_mode=="tree16" || o.spec_mode=="linear6" ||
           (o.spec_mode=="tree8" && (o.drafter_dp || o.drafter_overlay>=3 || o.draft_min_gap>0));
}
inline int max_target_rows(const Options& o) {
    return std::max(verify*max_paths(o),tree_extent(o)*tree_slots(o));
}
// Non-leaves at one depth need one descendant each plus the root.
// Seven simultaneous expansions therefore suffice for a 16-row verifier.
inline int draft_rows(const Options& o) {
    return std::max(max_paths(o),extended_verifier(o) ? 7*tree_slots(o):0);
}
inline int draft_distributions(const Options& o) {
    if (extended_verifier(o)) return std::max(max_draft*max_paths(o),tree_extent(o)*tree_slots(o));
    return std::max(max_draft*max_paths(o),o.drafter_overlay && !o.drafter_dp ?
                    g4_steps*tree_slots(o):0);
}
inline int physical_pages(const Options& o) {
    return o.page_count+(o.tree_width>1?2*max_paths(o):tree_slots(o));
}
inline int snapshot_base(const Options& o) {
    return (o.tree_width>1 ? o.capacity:0)+verify*max_paths(o)+tree_extent(o)*tree_slots(o);
}
inline int live_slot(const Options& o,int slot) {
    return o.tree_width>1 ? slot:verify*slot;
}

struct LoopStorage {
    DeviceBuffer buffer;
    Cycle view{};
    LoopStorage(const Options&,const CacheView&,const int32_t* shortlist_ids=nullptr);
    size_t size() const {return buffer.size();}
};

class DecodeGraph {
    std::array<Hbm5Fp8W,gdp_layers> split_operands_{};
    int target_rows_{}, repeat_gdp_{};
    std::map<const Hbm5Expert*,uint8_t*> tail_windows_;
    void* draft_head_{};
    cudaGraph_t graph_{};
    cudaGraphExec_t exec_{};
    void configure(cudaGraph_t body,const Persist&,const Weights&);
    void expand_levels(Network&,Cycle,Batch,const g4::Frontier&,cudaStream_t);
    std::vector<cudaGraph_t> draft_bodies_;
    std::unique_ptr<Stream> draft_capture_;
    void populate(Network&,Cycle,int,cudaGraphConditionalHandle,cudaStream_t);
public:
    size_t loop_hint_bytes=0;
    uint64_t last_launch=0;
    size_t nodes=0,pdl_edges=0,window_nodes=0,split_nodes=0;
    size_t draft_hint_bytes=0,draft_hint_nodes=0;
    float non_head_ratio=0.f;
    DecodeGraph(Network&,Cycle,int context,const Persist&,cudaStream_t);
    ~DecodeGraph();
    DecodeGraph(const DecodeGraph&)=delete;
    DecodeGraph& operator=(const DecodeGraph&)=delete;
    void launch(cudaStream_t);
};

class Graphs {
    std::map<std::tuple<int,int,bool,bool,int,bool>,std::unique_ptr<DecodeGraph>> cache_;
public:
    uint64_t launches=0, captures=0, nodes=0, pdl_edges=0, window_nodes=0,split_nodes=0;
    size_t draft_hint_bytes=0,draft_hint_nodes=0;
    float non_head_ratio=0.f;
    size_t loop_hint_bytes=0;
    int last_split_nodes=0;
    void run(Network&,Cycle,int context,const Persist&,cudaStream_t);
};
} // namespace hbm5::native
