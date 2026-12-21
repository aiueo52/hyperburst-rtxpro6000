#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace hbm5::native {
constexpr int vocabulary=262144, branch_limit=12, max_draft=3, verify=4;
constexpr int shortlist=32768, tree_nodes=8, tree_clients=4;
constexpr int g4_steps=6, wide_steps=8, wide_nodes=16, wide_shortlist=65536;
constexpr bool compact_size(int n) {return n==shortlist || n==wide_shortlist;}
constexpr int draft_columns(int mode) {return mode>=3 ? wide_shortlist:shortlist;}
constexpr int max_rounds=16, turns_capacity=max_rounds*wide_nodes, sample_tiles=128;
enum : int { ERR_LOGITS=256, ERR_SAMPLE=512, ERR_CONTROL=1024, ERR_TREE=2048 };

struct alignas(16) Sequence {
    int length;       // committed target rows, including the prompt
    int remaining;    // max new tokens minus tokens already delivered
    int eos;
    int pending;      // sampled from the last committed target row
    int state;        // GDP state at exactly 'length'
    float temperature, top_p, min_p;
    uint64_t seed;
    int top_k{};
    float draft_gamma=1.f; // D8 only. Uses the last four bytes of the aligned sequence.

};
struct alignas(16) Report {
    int tokens[turns_capacity];
    int count, finished, rounds, proposed, accepted, tree_hits, valid_proposals;
    int tree8_rounds, ngram_proposals, ngram_hits;
    int tree16_rounds,linear6_rounds,draft_stops;
    uint8_t source_rounds,source_displaced,source_votes,source_accepted;
    uint8_t source_deferred,source_checked,source_offmap,source_offmap_hits;
    uint8_t hybrid_matches,hybrid_no_slots;
    // Existing report transfer carries D8 round boundaries. The host can split
    // a round across spans without changing token delivery or parsing on GPU.
    // Low five bits hold 1..16 IDs. For span_hybrid greedy trees,
    // bits 5 and 6 mark an exact match and any history-installed row.
    uint8_t round_sizes[max_rounds];
    uint16_t think_plan; // bit per round, checked independently on delivery
};
static_assert(sizeof(Report)==1104 && offsetof(Report,source_rounds)==1076);
static_assert(max_rounds*max_draft<=255);
struct Pick { float score; int id; };
struct alignas(16) Sample {
    double total;
    uint64_t cutoff;
    Pick best;
    int draw, accepted;
};
// The first 4,096 IDs are identical in both lists. Each later group
// stores its inclusion mask and first compact column. This occupies
// 64,512 bytes, with one shared lookup for a warp of adjacent target IDs.
inline constexpr int draft_common=4096;
inline constexpr int draft_groups=(vocabulary-draft_common)/32;
struct alignas(8) DraftLookup { uint32_t mask; int32_t base; };
static_assert(draft_groups*sizeof(DraftLookup)==64512);
struct Distribution {
    float* scores;       // contiguous [rows,columns], logits become unnormalized mass
    Sample* rows;
    int columns=vocabulary;
    const int32_t* ids=nullptr; // compact column to Tekken ID
    const DraftLookup* inverse=nullptr; // null for a contiguous rank prefix
};
inline constexpr int compact_cap=2048;
struct alignas(16) CompactItem {
    uint32_t raw_bits;
    float mass;
    int32_t col;
    int32_t token;
};
struct alignas(16) CompactRow {
    int count, mode;
    uint64_t k_prefix, p_cutoff;
};
struct SampleScratch {
    Pick *candidates;    // [max(rows, B*W),128] argmax and top-W candidates
    double *parts;       // [rows,128] unnormalized chunk masses
    int *siblings;       // [B,W] at the first legacy step, [B,3] per tree step
    float *scores{};     // same shape, used for entropy ordering
    CompactItem *compact{};
    CompactRow *compact_rows{};
};
enum class Purpose : int { First, Draft, Target };
struct Sampling {
    const int *slots;       // [B]
    const Sequence *seq;    // [capacity]
    int *errors;            // sticky flags
    int batch, branches;    // B, W
    int nodes=verify;
    const int* tree_position=nullptr;
    bool greedy_only=false;
    // Zero is the rank-only Tree8 law. The normal chain uses three,
    // and the G4 sampled chain six full proposal distributions.
    int rejection_depth=max_draft;
};
cudaError_t rank_tree_draft(Sampling, Distribution, SampleScratch, int rows, cudaStream_t);
cudaError_t sample_distributions(Sampling, Distribution, SampleScratch, Purpose, int step,
                                 Distribution draft, cudaStream_t);

#ifdef __CUDACC__
#define HBM5_BOTH __host__ __device__ inline
#else
#define HBM5_BOTH inline
#endif

HBM5_BOTH int draft_column(int token,int columns,const DraftLookup* inverse) {
    if (!inverse || unsigned(token)<draft_common)
        return unsigned(token)<unsigned(columns) ? token:-1;
    if (unsigned(token)>=vocabulary) return -1;
    const auto entry=inverse[(token-draft_common)>>5];
    const unsigned bit=1u<<(token&31);
    if (!(entry.mask&bit)) return -1;
#ifdef __CUDA_ARCH__
    const int below=__popc(entry.mask&(bit-1u));
#else
    const int below=__builtin_popcount(entry.mask&(bit-1u));
#endif
    return entry.base+below;
}
// An adaptive tree can use a deeper draft to choose a sibling, then retry
// that absolute position in a later round. Key each tree round by its initial
// committed prefix so a revealed draw is never reused. The position and
// prefix fit in 24 bits each, with 8 bits per domain and branch. An epoch
// of zero preserves the existing linear and standalone sampler streams.
HBM5_BOTH uint64_t sample_counter(int position,int domain,int branch,int epoch=0) {
    return (uint64_t(uint32_t(epoch))<<40) | (uint64_t(uint32_t(position))<<16) |
           (uint64_t(uint32_t(domain))<<8) | uint32_t(branch);
}
HBM5_BOTH double sample_u01(uint64_t seed,int position,int domain,int branch,int epoch=0) {
    uint64_t counter=sample_counter(position,domain,branch,epoch);
    uint64_t z=seed+0x9e3779b97f4a7c15ull*(counter+1);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
    z=(z^(z>>27))*0x94d049bb133111ebull;
    z^=z>>31;
    return (double(z>>12)+0.5)*0x1.0p-52;
}
HBM5_BOTH bool better(Pick a,Pick b) {
    return a.score>b.score || (a.score==b.score && a.id<b.id);
}
// Lexicographic (descending score, ascending token). Canonicalize both zeros.
HBM5_BOTH uint64_t logit_key(uint32_t bits,int id) {
    if (!(bits&0x7fffffffU)) bits=0;
    const uint32_t ordered=bits^((bits>>31)?0xffffffffU:0x80000000U);
    return (uint64_t(ordered)<<24) | uint32_t(vocabulary-1-id);
}
HBM5_BOTH uint64_t mass_key(uint32_t positive_float_bits,int id) {
    return (uint64_t(positive_float_bits)<<24) | uint32_t(vocabulary-1-id);
}
HBM5_BOTH double residual_mass(double p,double q) {
    return p>q ? p-q : 0.;
}
HBM5_BOTH bool accept_token(double p,double q,double coin) {
    return q>0 && coin*q<p;
}
// For a candidate nucleus let need be the target mass still unfilled
// immediately before its last token. If T, the sum of all outside masses,
// is below both limits, no outside token can displace the last one and
// top_p * T still fits in that same token. This also holds for top_k >=
// the candidate count: the top-k mass is at least the candidate mass and
// at most the full mass. A near-boundary sum always requests exact work.
HBM5_BOTH double nucleus_room(double need,double boundary,double total,double top_p) {
    const double margin=0x1p-17*total;
    if (!(need>margin && boundary>need+margin)) return 0.;
    const double room=(boundary-need-margin)/top_p;
    return room<boundary ? room : boundary;
}
// Descend the weighted radix tree in decreasing mass order, resolving exact
// ties by increasing ID. The boundary token belongs to the retained nucleus.
HBM5_BOTH int mass_digit(const double* hist,double& need) {
    int last=-1;
    for (int i=255;i>=0;--i) {
        if (!(hist[i]>0)) continue;
        if (need<=hist[i]) return i;
        last=i;
        need-=hist[i];
    }
    if (last>=0) need=hist[last]; // a last-bit difference in the sum order
    return last;
}
// Select a nonempty interval with the original fraction left inside it.
HBM5_BOTH int interval(const double* parts,int n,double& offset) {
    int last=-1;
    for (int i=0;i<n;++i) {
        if (!(parts[i]>0)) continue;
        if (offset<parts[i]) return i;
        last=i;
        offset-=parts[i];
    }
    if (last>=0) offset=parts[last];
    return last;
}
HBM5_BOTH int alternate(const int* ranked,int branch,int primary) {
    int at=branch-1;
    for (int i=0;i<branch;++i)
        if (ranked[i]==primary) { ++at; break; }
    return ranked[at];
}
#undef HBM5_BOTH
} // namespace hbm5::native
