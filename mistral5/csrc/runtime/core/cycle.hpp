#pragma once
#include "frontier.hpp"
#include "../../gdp/gdp.h"
#include "../../dsa/dsa.h"
namespace hbm5::native {
struct TokenBatch {
    int *ids,*seq,*position;
    uint16_t *hidden;
};
struct BranchArena {
    int *main,*forks;
    int page_count,physical,capacity;
    uint8_t* base;
    float* states;
    uint16_t* histories;
};
struct Decision {
    int winner, count, start;
    uint16_t path{};
};
inline constexpr int verify_fields=2+2*verify, placement_fields=20;
struct Cycle {
    int *slots, *errors;
    int batch, branches, rounds;
    Sequence* seq;
    Report* reports;
    Decision* decisions;
    uint16_t* hidden;
    TokenBatch draft,target,refresh;
    int *read,*write,*start;
    BranchArena arena;
    SampleScratch work;
    Distribution q,p;
    int* verification{};
    int* tail{};
    SharedTree tree{};
    bool tree_active{},greedy_only{};
    g4::State g4{};
#ifdef __CUDACC__
    __host__ __device__
#endif
    int sampled_depth() const {
        if (tree_active && g4.extended) return 0;
        return tree_active && g4.overlay ? (g4.dp ? 0:g4_steps):max_draft;
    }
    int rows() const { return batch*branches; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    int nodes() const { return tree_active ? g4.nodes:verify; }
    Sampling sampling() const {
        return {slots,seq,errors,batch,branches,nodes(),tree_active?target.position:nullptr,greedy_only,sampled_depth()};
    }
    Distribution draft_step(int i) const {
        int begin=rows()*i;
        return {q.scores+size_t(begin)*q.columns,q.rows+begin,q.columns,q.ids,q.inverse};
    }
};

#ifdef __CUDACC__
#define HBM5_INLINE __host__ __device__ inline
#else
#define HBM5_INLINE inline
#endif
// A singleton stream can return its first committed prefix early. A negative
// turn starts that prefix, a positive turn completes the original group, and
// zero uses the full configured number of rounds. At least two IDs allow an
// initial control token to be followed by text. The parser still decides
// which real text is ready, including partial UTF-8 and tool arguments.
HBM5_INLINE bool continue_turn(int turn,int rounds,const Report& report) {
    if (turn<0 && report.count>=2) return false;
    return report.rounds<(turn>0 ? turn:rounds);
}
HBM5_INLINE int delivery_turn(int batch,int emitted,int rounds,int resume) {
    return batch!=1 || rounds==1 ? 0:emitted ? resume:-1;
}
HBM5_INLINE int delivery_remainder(int turn,int rounds,const Report& report) {
    return turn<0 && !report.finished ? rounds-report.rounds:0;
}
// A rejected primary first samples the exact target residual. Only then may
// a sibling matching that already sampled token provide further proposals.
// No maximum over independent sequences, score bonus or "best leaf" selection.
HBM5_INLINE bool choose_branch(Sequence& s,Report& out,Decision& choice,
                                int slot,int base,int w,const int* verify_ids,
                                const Sample* target) {
    choice={base,0,s.length};
    if (!s.remaining) return true;
    if (s.remaining<0 || out.count<0 || out.count>turns_capacity-verify ||
        out.rounds>=max_rounds || unsigned(s.pending)>=vocabulary ||
        verify_ids[base*verify]!=s.pending) return false;
    int winner=base;
    ++out.rounds;
    out.proposed+=w*max_draft; // physical candidate rows, including padding
    out.valid_proposals+=w*(s.remaining>max_draft ? max_draft : s.remaining-1);
    int token=s.pending;
    for (int i=0;i<verify;++i) {
        if (unsigned(token)>=vocabulary) return false;
        out.tokens[out.count++]=token;
        ++choice.count;
        ++s.length;
        --s.remaining;
        if (s.remaining==0 || token==s.eos) {
            out.finished=1;
            s.remaining=0;
            break;
        }
        const Sample& check=target[winner*verify+i];
        token=check.draw;
        if (unsigned(token)>=vocabulary) return false;
        if (i==max_draft) {s.pending=token; break;}
        if (!check.accepted) {
            int match=-1;
            if (i==0) {
                for (int j=1;j<w;++j)
                    if (verify_ids[(base+j)*verify+1]==token) {match=base+j; break;}
            }
            if (match<0) {s.pending=token; break;}
            winner=match;
            ++out.tree_hits;
        } else {
            if (verify_ids[winner*verify+i+1]!=token) return false;
            ++out.accepted;
        }
    }
    choice.winner=winner;
    s.state=w==1 ? slot*verify+(choice.count-1) : slot;
    return true;
}
// Target rejection is computed only on sampled primary MTP edges.
// An alternate or suffix edge can be traversed only after the target has
// independently drawn the identical token. Off-chain rows draw from p.
HBM5_INLINE bool choose_tree(Sequence& s,Report& out,Decision& d,int slot,int base,
                             const TreeRows& tree,uint16_t suffix,const Sample* target,
                             int sampled=max_draft,int ranked=0,int nodes=tree_nodes,
                             bool linear6=false,const int* picked=nullptr) {
    d={base,0,s.length};
    if (!s.remaining) return true;
    if (s.remaining<0 || out.count<0 || out.count>turns_capacity-nodes ||
        out.rounds>=max_rounds || unsigned(s.pending)>=vocabulary ||
        tree.ids[0]!=s.pending || tree.parent[0]!=-1) return false;
    ++out.rounds;
    if (linear6) ++out.linear6_rounds;
    else if (nodes==wide_nodes) ++out.tree16_rounds;
    else ++out.tree8_rounds;
    out.proposed+=nodes-1;
    for (int j=1;j<nodes;++j) {
        out.valid_proposals+=tree.position[j]>=0;
        out.ngram_proposals+=int((suffix>>j)&1);
    }
    int node=0;
    for (int depth=0;depth<nodes;++depth) {
        int token=tree.ids[node];
        if (unsigned(token)>=vocabulary || tree.position[node]!=s.length) return false;
        out.tokens[out.count++]=token;
        ++d.count;
        ++s.length;
        d.winner=base+node;
        d.path=uint16_t(tree.path(node));
        if (--s.remaining==0 || token==s.eos) {
            out.finished=1;
            s.remaining=0;
            break;
        }
        const auto& distribution=target[base+node];
        token=distribution.draw;
        if (unsigned(token)>=vocabulary) return false;
        int child=picked && picked[node]>=0 ? picked[node]:tree.child(node,token,nodes);
        if (child>=0 && (child<=node || child>=nodes || tree.parent[child]!=node ||
            tree.position[child]<0 || tree.ids[child]!=token)) return false;
        if (child<0) {
            if (distribution.accepted) return false;
            s.pending=token;
            break;
        }
        if (picked && picked[node]>=0) {
            ++out.accepted;
        } else if (distribution.accepted) {
            if (node>=sampled || child!=node+1) return false;
            ++out.accepted;
        } else if (node<ranked && child==node+1 && !(suffix&(1u<<child))) {
            // The primary rank-zero path is deterministic. It matches
            // exactly when the independent full-target draw selects it.
            ++out.accepted;
        } else {
            ++out.tree_hits;
            out.ngram_hits+=int((suffix>>child)&1);
        }
        node=child;
    }
    s.state=slot*verify;
    return true;
}
// In a four-row history round, a true sampled proposal is always
// checked against p at its parent, even when a different child was staged.
// Only a matching target draw allows an advance. An absent draw is pending.
HBM5_INLINE bool choose_placement(Sequence& s,Report& out,Decision& d,int slot,int b,
                                  const int* path,uint8_t mask,const Sample* target,
                                  const Sample* draft,int stride,const DraftLookup* inverse) {
    d={b,0,s.length};
    if (!s.remaining) return true;
    if (s.remaining<0 || out.count<0 || out.count>turns_capacity-verify ||
        out.rounds>=max_rounds || unsigned(s.pending)>=vocabulary || path[0]!=s.pending ||
        (mask&0x88u) || (mask&(mask>>4)) || stride<=0) return false;
    const unsigned source=(mask|(mask>>4))&7u;
    ++out.rounds;
    out.proposed+=max_draft;
    out.valid_proposals+=s.remaining>max_draft ? max_draft:s.remaining-1;
    out.source_rounds+=source!=0;
    for (int j=0;j<max_draft;++j) {
        if (j+1>=s.remaining) {
            if ((source>>j)&1u) return false;
            continue;
        }
        int raw=draft[stride*j].draw,placed=path[j+1];
        if (unsigned(placed)>=vocabulary || unsigned(raw)>=vocabulary) return false;
        if ((source>>j)&1u) {
            ++out.ngram_proposals;
            out.source_votes+=int((mask>>(j+4))&1u);
            out.source_offmap+=draft_column(placed,shortlist,inverse)<0;
            out.source_displaced+=raw!=placed;
        } else if (placed!=raw) return false;
    }
    for (int j=0;j<verify;++j) {
        const int id=path[j];
        out.tokens[out.count++]=id;
        ++d.count;
        ++s.length;
        if (--s.remaining==0 || id==s.eos) {
            out.finished=1;
            s.remaining=0;
            break;
        }
        const auto& p=target[j];
        if (unsigned(p.draw)>=vocabulary) return false;
        if (j==max_draft) {
            if (p.accepted) return false;
            s.pending=p.draw;
            break;
        }
        const int raw=draft[stride*j].draw;
        const bool copied=(source>>j)&1u;
        if (p.accepted!=(raw==p.draw)) return false;
        out.source_checked+=copied;
        if (p.draw!=path[j+1]) {
            s.pending=p.draw;
            out.source_deferred+=p.accepted!=0;
            break;
        }
        if (p.accepted) {
            ++out.accepted;
            out.source_accepted+=copied;
        } else {
            if (!copied) return false;
            ++out.tree_hits; // aggregate alias for secondary-path recoveries
            ++out.ngram_hits;
            out.source_offmap_hits+=draft_column(p.draw,shortlist,inverse)<0;
        }
    }
    s.state=slot*verify+(d.count-1);
    return true;
}

inline constexpr int switch_fields=36;
static_assert(max_rounds*(tree_nodes-1)<=255);
HBM5_INLINE bool choose_span(Sequence& s,Report& out,Decision& d,int slot,
                            const TreeRows& tree,uint8_t mask,const Sample* target,
                            const Sample* draft,const DraftLookup* inverse) {
    d={0,0,s.length};
    if (s.remaining<5 || s.pending==s.eos || out.count<0 ||
        out.count>turns_capacity-tree_nodes || out.rounds>=max_rounds ||
        tree.ids[0]!=s.pending || !mask || (mask&128u)) return false;
    ++out.rounds;
    ++out.tree8_rounds;
    ++out.source_rounds;
    out.proposed+=tree_nodes-1;
    bool active=true;
    for (int j=0;j<tree_nodes;++j) {
        active=active && j<s.remaining;
        int id=tree.ids[j];
        if (tree.parent[j]!=j-1 || tree.ancestors[j]!=uint8_t((2u<<j)-1u) ||
            tree.position[j]!=(active?s.length+j:-1) ||
            (active ? unsigned(id)>=vocabulary : id!=0)) return false;
        if (j && (bool((mask>>(j-1))&1u)!=active)) return false;
        if (active && j) {
            ++out.valid_proposals;
            ++out.ngram_proposals;
            out.source_offmap+=draft_column(id,shortlist,inverse)<0;
            if (j<=max_draft) {
                const int raw=draft[j-1].draw;
                if (unsigned(raw)>=vocabulary) return false;
                out.source_displaced+=raw!=id;
            }
        }
        active=active && id!=s.eos;
    }
    for (int j=0;j<tree_nodes;++j) {
        const int id=tree.ids[j];
        if (tree.position[j]!=s.length) return false;
        out.tokens[out.count++]=id;
        ++d.count;
        ++s.length;
        d.winner=j;
        d.path=tree.ancestors[j];
        if (--s.remaining==0 || id==s.eos) {
            out.finished=1;
            s.remaining=0;
            break;
        }
        const auto& p=target[j];
        if (unsigned(p.draw)>=vocabulary ||
            p.accepted!=int(j<max_draft && p.draw==draft[j].draw)) return false;
        if (j+1==tree_nodes) {
            s.pending=p.draw;
            break;
        }
        ++out.source_checked;
        if (tree.ids[j+1]!=p.draw) {
            s.pending=p.draw;
            out.source_deferred+=p.accepted;
            break;
        }
        if (p.accepted) {
            ++out.accepted;
            ++out.source_accepted;
        } else {
            ++out.tree_hits;
            ++out.ngram_hits;
            out.source_offmap_hits+=draft_column(p.draw,shortlist,inverse)<0;
        }
    }
    s.state=slot*verify;
    return true;
}

#undef HBM5_INLINE

cudaError_t frontier_inputs(Cycle,g4::Frontier,int,cudaStream_t);
cudaError_t frontier_step(Cycle,g4::Frontier,int,cudaStream_t);
cudaError_t frontier_draws(Cycle,g4::Frontier,int,Distribution,cudaStream_t);
cudaError_t frontier_test(Cycle,int,cudaGraphConditionalHandle,cudaStream_t);
cudaError_t frontier_finish(Cycle,g4::Frontier,cudaStream_t);
cudaError_t frontier_reject(Cycle,g4::Frontier,cudaStream_t);
cudaError_t seed_draft(Cycle,const int* slots,int rows,cudaStream_t,const uint16_t* anchor=nullptr);
cudaError_t g4_rank_proposal(Cycle,g4::Schedule,int step,cudaStream_t);
cudaError_t save_draft(Cycle,const int* slots,int rows,cudaStream_t);
cudaError_t begin_round(Cycle,cudaStream_t);
cudaError_t set_proposal(Cycle,int,cudaStream_t);
cudaError_t decide_round(Cycle,cudaStream_t);
cudaError_t continue_round(Cycle,cudaGraphConditionalHandle,cudaStream_t);
} // namespace hbm5::native
