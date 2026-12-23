#pragma once

#include "history_policy.hpp"
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hbm5::native {
// All API methods including construction and destruction run on one native
// scheduler thread. No Python object, callback or GIL enters the backend.
struct Options {
    int capacity = 8;            // 1..64 live requests
    int page_count = 16384;      // total physical pages, 64 tokens each
    int prefix_snapshots = 64;   // number of complete FP32+history checkpoints
    int prefill_chunk = 256;     // multiple of 64, <= 4096
    int rounds = 4;              // 1..16 on-device cycles per scheduler turn
    int tree_width = 1;          // 1 for linear depth-3 or 4..12
    bool trace_verification = false; // one client, ordinary linear3 or a history policy
    std::string precision = "normal";
    std::string spec_mode = "linear3";
    std::string draft_shortlist = "model";
    HistoryPolicy history_policy = HistoryPolicy::Off;
    // The stock path never reads external files. Overlay modes use G4 IDs.
    int drafter_overlay = 0;    // 0 stock, 1 D6, 2 LiteTree, 3 D8, 4 LiteTree-v2
    bool drafter_dp = false;    // true selects the released rank tree
    std::string drafter_path{};
    float draft_min_gap=0.f;
    float draft_gamma=1.f;
    bool draft_fp4=false;
    bool drafter_hybrid=false;
    int submoe_k_root=6, submoe_k_spec=4;
    float submoe_mass=0.86f, submoe_tau_cold=0.1f;
    int loop_steps=1, loop_tail=8;
    std::string loop_overlay{}, loop_reuse_experts="auto";
    // Zero early layers restores uniform routing. Early roots keep all ten.
    int submoe_early_layers=0, submoe_early_spec=8;
    float submoe_beta=1.f;
    int gdp_fp8_layers=1, draft_min_depth=0;
    int hyper_l2_mib=80;
    bool span_hybrid=false;
    float draft_think_gap=1.5f;
    bool valid_execution() const {
        return draft_think_gap>=0 && draft_think_gap<=1e6f && (precision=="normal" || precision=="turbo" || precision=="hyper") &&
            (!span_hybrid || (drafter_hybrid && precision=="hyper" &&
                (spec_mode=="tree8" || spec_mode=="tree16"))) &&
            (!drafter_hybrid || (drafter_dp && drafter_overlay==3 &&
                (draft_min_gap==0 || (precision=="hyper" && draft_min_depth>0)))) &&
            (draft_min_depth==0 || (precision=="hyper" && drafter_overlay==3 &&
                (spec_mode=="tree8" || spec_mode=="tree16") && draft_min_gap>0 &&
                draft_min_depth>=2 && draft_min_depth<=(spec_mode=="tree8"?7:8))) &&
            hyper_l2_mib>=1 && hyper_l2_mib<=80 &&
            submoe_beta>=0 && submoe_beta<=1 && submoe_early_layers>=0 && submoe_early_layers<=28 &&
            submoe_early_spec>=3 && submoe_early_spec<=10 && gdp_fp8_layers>=1 && gdp_fp8_layers<=32 &&
            submoe_k_root>=4 && submoe_k_root<=10 && submoe_k_spec>=3 && submoe_k_spec<=10 &&
            submoe_mass>0 && submoe_mass<=1 && submoe_tau_cold>=0 && submoe_tau_cold<=1 &&
            (loop_steps==2 || (loop_steps==1 && loop_overlay.empty())) &&
            loop_tail>=1 && loop_tail<=72 && loop_overlay.find('\0')==std::string::npos &&
            (loop_reuse_experts=="auto" || loop_reuse_experts=="on" || loop_reuse_experts=="off");
    }
    bool valid_verifier() const {
        return spec_mode=="linear3" || (tree_width==1 &&
            (spec_mode=="tree8" || spec_mode=="tree16" || spec_mode=="linear6"));
    }
    static std::string resolve_default_drafter_path() {
        if (const char* env = std::getenv("HBM5_OVERLAY_DIR"); env && *env)
            return (std::filesystem::path(env) / "mtp_dual_d8").string();
        return "overlays/mtp_dual_d8";
    }

    bool valid_drafter() const {
        if (!(draft_gamma>=0.25f && draft_gamma<=4.f) ||
            ((draft_fp4 || draft_gamma!=1.f) && drafter_overlay!=3)) return false;
        if (!(draft_min_gap>=0.f && draft_min_gap<=1e6f) ||
            (draft_min_gap>0.f && (spec_mode=="linear3" || history_policy!=HistoryPolicy::Off))) return false;
        if (!drafter_overlay) return !drafter_dp && drafter_path.empty();
        if (drafter_overlay>=3 && !std::filesystem::is_regular_file(
                std::filesystem::path(drafter_path)/"m5_d8_step_adapters.safetensors")) return false;
        return (drafter_overlay>=1 && drafter_overlay<=4) && !drafter_path.empty() &&
               drafter_path.find('\0')==std::string::npos && tree_width==1 &&
               history_policy==HistoryPolicy::Off && draft_shortlist=="model" &&
               !trace_verification && (!drafter_dp || spec_mode=="tree8" || spec_mode=="tree16");
    }

    bool valid_history_policy() const {
        if (history_policy==HistoryPolicy::Off) return true;
        return tree_width==1 &&
               ((history_policy==HistoryPolicy::Vote4 && spec_mode=="linear3") ||
                (history_policy==HistoryPolicy::Switch8 && spec_mode=="tree8"));
    }
};
struct HistoryCounts {
    uint64_t valid_proposals{}, source_rounds{}, source_displaced{}, source_votes{};
    uint64_t source_accepted{}, source_deferred{}, source_checked{};
    uint64_t source_offmap{}, source_offmap_hits{};

    HistoryCounts& operator+=(const HistoryCounts& other) {
        valid_proposals+=other.valid_proposals;
        source_rounds+=other.source_rounds;
        source_displaced+=other.source_displaced;
        source_votes+=other.source_votes;
        source_accepted+=other.source_accepted;
        source_deferred+=other.source_deferred;
        source_checked+=other.source_checked;
        source_offmap+=other.source_offmap;
        source_offmap_hits+=other.source_offmap_hits;
        return *this;
    }
    std::map<std::string,uint64_t> values() const {
        return {{"valid_proposals",valid_proposals},{"source_rounds",source_rounds},
                {"source_displaced",source_displaced},{"source_votes",source_votes},
                {"source_accepted",source_accepted},{"source_deferred",source_deferred},
                {"source_checked",source_checked},{"source_offmap",source_offmap},
                {"source_offmap_hits",source_offmap_hits}};
    }
};
struct Request {
    std::vector<int32_t> prompt;
    std::vector<int32_t> image_positions;
    std::vector<uint16_t> image_bf16;  // optional [num_image_tokens,3072]
    int max_new_tokens = 256;
    int eos_token = 2;
    uint64_t seed = 0;
    float temperature = 1.f;
    float top_p = 1.f;
    float min_p = 0.005f;
    int top_k = 0;  // zero keeps the full eligible support
};
struct Delta {
    std::vector<int32_t> tokens;       // emitted token IDs, including EOS
    bool finished = false;
    int rounds = 0;
    int proposed = 0;
    int accepted = 0;
    std::vector<int32_t> verification{}; // 10, 20 or 36 fields per round depending on policy
    int tree_hits = 0, ngram_hits = 0, ngram_proposals = 0, tree8_rounds = 0;
    HistoryPolicy history_policy = HistoryPolicy::Off;
    HistoryCounts history{};
    int tree16_rounds=0,linear6_rounds=0,draft_stops=0;
    // Single-victim preemption signal: at most one blocked slot per advance() step.
    bool out_of_pages=false;
};

using Stats = std::map<std::string,double>;
class Backend {
public:
    virtual ~Backend() = default;
    virtual void admit(int slot, const Request& request) = 0;
    // Return exactly one delta per input slot, in the input order.
    virtual std::vector<Delta> advance(std::span<const int> slots) = 0;
    virtual void release(int slot) noexcept = 0;
    virtual int leased_pages(int slot) const noexcept { (void)slot; return -1; }
    virtual Stats stats() const = 0;
};
std::unique_ptr<Backend> make_backend(const Options& options);
} // namespace hbm5::native
