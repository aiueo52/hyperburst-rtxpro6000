#pragma once
#include "tree.hpp"
#include <array>
#include <stdexcept>

namespace hbm5::native::g4 {
#ifdef __CUDACC__
#define HBM5_G4_HD __host__ __device__ __forceinline__
#else
#define HBM5_G4_HD inline
#endif

// Persistent anchor is indexed by the scheduler slot. Replicated inputs
// and the two shifted-KV masks instead follow the current packed batch.
struct State {
    uint16_t *anchor{}, *packed_anchor{}, *z0{};
    uint8_t *mask{};
    int overlay{}, primary{};
    bool dp{},hybrid{}; // D8 release DP with greedy post-expansion suffix grafts
    int nodes=tree_nodes;
    bool linear6{},extended{};
    float min_gap{},think_gap{};
    uint8_t* use_think_step{};
    int min_depth{};
    uint16_t *suffix{},*parents{},*ring{},*context{};
    int *thinking{},*match{}; // persistent scheduler slots and packed round offsets
    int *limit{},*picked{},*committed{};
    // Root and anchor are indexed by packed request here. A separate
    // scratch vector at each node retains sibling-specific draft state.
    uint16_t* states{};
};

// The release tables are depth-first. At each non-root level, both active
// parents run as a single two-lane batch in increasing node order.
struct Schedule {
    int8_t parent[tree_nodes]{},depth[tree_nodes]{},rank[tree_nodes]{},lane[tree_nodes]{};
    int8_t expansion[3][2]{};
    int levels{};
};
inline Schedule schedule(const std::array<std::array<int,3>,tree_nodes>& nodes,int overlay) {
    auto check=[](bool ok) { if (!ok) throw std::invalid_argument("invalid G4 Tree8 topology"); };
    check(overlay==1 || overlay==2);
    Schedule out{};
    out.levels=overlay==1 ? 3:2;
    int children[tree_nodes]{},width[3]{};
    for (int i=0;i<tree_nodes;++i) {
        auto [parent,depth,rank]=nodes[i];
        if (!i) {
            check(parent==-1 && depth==0 && rank==-1);
        } else {
            check(parent>=0 && parent<i && depth==int(out.depth[parent])+1 && depth<=out.levels);
            check(rank==children[parent]++ && rank>=0 && rank<3);
            int ancestor=i-1;
            while (ancestor>parent) ancestor=out.parent[ancestor];
            check(ancestor==parent);
            if (i<=out.levels) check(parent==i-1 && rank==0);
        }
        out.parent[i]=int8_t(parent);
        out.depth[i]=int8_t(depth);
        out.rank[i]=int8_t(rank);
    }
    for (int i=0;i<tree_nodes;++i) {
        if (!children[i]) continue;
        const int level=out.depth[i];
        check(level>=0 && level<out.levels && width[level]<2);
        const int lane=width[level]++;
        out.expansion[level][lane]=int8_t(i);
        // A live D6 lane at depth two must extend its own depth-one
        // parent, so attention cannot read its sibling's shifted history.
        if (level>1) check(out.parent[i]==out.expansion[level-1][lane]);
    }
    for (int level=0;level<out.levels;++level) check(width[level]==(level?2:1));
    for (int i=1;i<tree_nodes;++i) {
        const int level=out.depth[i]-1;
        const int lane=out.parent[i]==out.expansion[level][0]?0:1;
        check(lane<width[level] && out.parent[i]==out.expansion[level][lane]);
        out.lane[i]=int8_t(lane);
    }
    return out;
}

HBM5_G4_HD void put(const TreeRows& t,int node,int parent,int token,int eos) {
    t.set(node,parent,token);
    if (parent>=0 && t.ids[parent]==eos) {
        t.ids[node]=0;
        t.position[node]=-1;
    }
}

HBM5_G4_HD uint8_t shifted_mask(int depth,int lane) {
    // Physical offsets 0/1 belong to depth one, 2/3 to depth two.
    return uint8_t((depth==1 ? 1u:5u)<<lane);
}

HBM5_G4_HD void ranked(const Schedule& plan,const TreeRows& t,int step,const int* top,int eos) {
    for (int i=1;i<tree_nodes;++i) {
        if (plan.depth[i]!=step+1) continue;
        const int token=top[int(plan.lane[i])*3+int(plan.rank[i])];
        put(t,i,plan.parent[i],token,eos);
    }
}

// The eighth row is a real historical continuation if any verified match
// diverges from (or extends) the sampled chain. Never insert duplicates or
// call an alternate an n-gram. The lookup stops before the current root.
HBM5_G4_HD uint8_t extra(const TreeRows& t,const int* h,const int* index,
                         const int* alt,const float* gap,int eos) {
    constexpr int last=g4_steps+1;
    static_assert(last==tree_nodes-1);
    int from=-1,token=0,best=-1;
    for (int i=0;i<=g4_steps && i+1<t.remaining;++i) {
        if (t.position[i]<0 || t.ids[i]==eos) break;
        for (int k=4;k>=2;k-=2) {
            int pos=t.observed(h,index,i,k);
            if (pos<0) continue;
            int match=k;
            while (match<16 && match<pos && match<t.length+i+1) {
                const int p=t.length+i-match;
                if (h[pos-match-1]!=(p<t.length?h[p]:t.ids[p-t.length])) break;
                ++match;
            }
            int at=i;
            while (at<g4_steps && pos<t.length && t.position[at+1]>=0 &&
                   h[pos]==t.ids[at+1]) {
                ++at;
                ++pos;
                ++match;
                if (t.ids[at]==eos) break;
            }
            if (pos>=t.length || at+1>=t.remaining || t.ids[at]==eos ||
                t.child(at,h[pos],last)>=0 || match<=best) continue;
            from=at;
            token=h[pos];
            best=match;
        }
    }
    const bool used_history=from>=0;
    if (!used_history) {
        for (int j=0;j<g4_steps && j+1<t.remaining;++j) {
            if (t.position[j]<0 || t.ids[j]==eos) break;
            if ((from<0 || gap[j]<gap[from]) && t.child(j,alt[j],last)<0) {
                from=j;
                token=alt[j];
            }
        }
    }
    put(t,last,from<0?0:from,token,eos);
    if (from<0) t.position[last]=-1;
    return used_history ? uint8_t(1u<<last):0;
}
#undef HBM5_G4_HD
} // namespace hbm5::native::g4
