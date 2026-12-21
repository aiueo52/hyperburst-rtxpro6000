#pragma once
#include "g4_tree.hpp"
#include <algorithm>

// Packed by level for draft dispatch. Target IDs retain the original
// topological order. An expansion index is never a target node ID.
namespace hbm5::native::g4 {
struct Layout {
    int8_t parent[wide_nodes]{},depth[wide_nodes]{},rank[wide_nodes]{};
    int8_t expand[wide_nodes]{},slot[wide_nodes]{};
};
struct Frontier : Layout {
    Layout think{};
    float think_gap{};
    int nodes{},levels{},primary{},used{};
    int8_t start[wide_steps+1]{},ranks[wide_steps]{};
    bool hybrid{},linear{};
    int rows(int d) const {return start[d+1]-start[d];}
};
inline Frontier frontier(int n,int overlay,bool dp,bool linear,
              const std::array<std::array<int,3>,8>& small,
              const std::array<std::array<int,3>,16>& wide) {
    Frontier f{};
    auto check=[](bool ok){if (!ok) throw std::invalid_argument("invalid G4 expansion plan");};
    check((n==8 || n==16) && !(linear && (dp || n!=8)) && (!dp || overlay));
    f.nodes=n;
    f.hybrid=!dp && !linear;
    f.linear=linear;
    int depth=linear?6:overlay>=3?8:overlay?6:3;
    int children[wide_nodes]{};
    f.parent[0]=f.rank[0]=-1;
    std::fill_n(f.slot,wide_nodes,int8_t(-1));
    f.used=linear ? 7:n;
    for (int i=1;i<f.used;++i) {
        // The hybrid reserves a contiguous primary chain, then adds
        // real alternate children. Three terminal slots may be reused
        // by distinct, hash-verified continuations at execution time.
        int parent=i-1;
        if (dp) {
            const auto& row=n==8?small[i]:wide[i];
            parent=row[0];
            check(parent>=0 && parent<i && row[1]==f.depth[parent]+1 && row[2]==children[parent]);
        } else if (i>depth) parent=(i-1-depth)%depth;
        int d=f.depth[parent]+1;
        check(d<=depth);
        f.parent[i]=int8_t(parent);
        f.rank[i]=int8_t(children[parent]++);
        f.depth[i]=int8_t(d);
        if (parent==i-1 && i==f.primary+1 && !f.rank[i]) f.primary=i;
        f.levels=std::max(f.levels,d);
        f.ranks[d-1]=int8_t(std::max(int(f.ranks[d-1]),children[parent]));
    }
    int total=0;
    for (int d=0;d<f.levels;++d) {
        f.start[d]=int8_t(total);
        for (int i=0;i<f.used;++i) if (f.depth[i]==d && children[i]) {
            f.expand[total]=int8_t(i);
            f.slot[i]=int8_t(total++);
        }
        check(total>f.start[d] && total-f.start[d]<=7 && f.ranks[d]<=15);
    }
    f.start[f.levels]=int8_t(total);
    return f;
}
#ifdef __CUDACC__
#define M5_FRONT __host__ __device__ __forceinline__
#else
#define M5_FRONT inline
#endif

// In greedy mode a verified six-token recurrence can use more than three
// side slots. Keep alternate children for the first three parents, and all
// active primary nodes. Stochastic attempts keep a fixed proposal count.
M5_FRONT int suffix_first(const TreeRows& t,const Frontier& f,const int* h,
                         const int* index,int eos,bool greedy) {
    if (f.nodes!=16) return f.nodes-1;
    if (!greedy || !f.hybrid || t.remaining<5) return 13;
    for (int j=0;j<=f.primary && j+4<t.remaining;++j) {
        if (t.position[j]<0 || t.ids[j]==eos) break;
        const int pos=t.observed(h,index,j,4),end=t.length+j+1;
        if (pos<6 || end<6 || pos+3>=t.length) continue;
        bool same=true;
        for (int k=5;k<=6;++k) {
            const int u=end-k;
            same&=h[pos-k]==(u<t.length?h[u]:t.ids[u-t.length]);
        }
        if (same) return f.primary+4;
    }
    return 13;
}

// Detect an exact match ending at a primary parent. A two-token index
// hit needs a verified predecessor to qualify. Only inspect available IDs.
M5_FRONT bool recurring(const TreeRows& t,const int* h,const int* index,int last,int eos) {
    for (int j=0;j<=last && j+1<t.remaining;++j) {
        if (t.position[j]<0 || t.ids[j]==eos) break;
        if (t.observed(h,index,j,4)>=0) return true;
        const int pos=t.observed(h,index,j,2),i=t.length+j-2;
        if (pos>=3 && i>=0 && h[pos-3]==(i<t.length?h[i]:t.ids[i-t.length])) return true;
    }
    return false;
}

// Ordered chain IDs are valid only to 'primary'. Matches never read an
// uncommitted history entry, even when the matched text overlaps the root.
// Prefer long matches and extend a matching edge rather than duplicate it.
M5_FRONT uint16_t hybrid_suffix(const TreeRows& t,const Frontier& f,
                                const int* history,const int* index,int eos,bool greedy=false,int reserve=0) {
    if (!f.hybrid || f.nodes<=f.primary+1 || t.remaining<2) return 0;
    const int first=reserve ? f.nodes-reserve:suffix_first(t,f,history,index,eos,greedy);
    uint16_t mask=0;
    for (int dst=first;dst<f.nodes;++dst) {
        int best=-1,from=-1,token=0;
        for (int j=0;j<=f.primary && j+1<t.remaining;++j) {
            if (t.position[j]<0 || t.ids[j]==eos) break;
            for (int k=4;k>=2;k-=2) {
                int pos=t.observed(history,index,j,k);
                if (pos<0) continue;
                int match=k,end=t.length+j+1;
                while (match<32 && match<pos && match<end) {
                    int i=end-1-match;
                    if (history[pos-1-match]!=(i<t.length?history[i]:t.ids[i-t.length])) break;
                    ++match;
                }
                int parent=j;
                while (pos<t.length && t.ids[parent]!=eos) {
                    int child=t.child(parent,history[pos],dst);
                    if (child<0) break;
                    parent=child;
                    ++match;
                    ++pos;
                }
                if (pos>=t.length || t.ids[parent]==eos ||
                    t.position[parent]+1>=t.length+t.remaining || match<=best) continue;
                best=match;
                from=parent;
                token=history[pos];
            }
        }
        if (from<0) break;
        put(t,dst,from,token,eos);
        mask|=uint16_t(1u<<dst);
    }
    // A replaced leaf can coincide with a not-yet-considered fallback
    // alternate. Only the history copy owns that proposal.
    if (mask) for (int i=first;i<f.nodes;++i)
        if (!(mask&(1u<<i)) && t.position[i]>=0 && t.child(t.parent[i],t.ids[i],i)>=0)
            t.position[i]=-1;
    return mask;
}
// D8 DP tables store their primary chain first. Protect its entire live
// prefix, including EOS. Removing a contiguous suffix from the end is a
// sequence of leaf removals in reverse release order. No surviving edge
// can refer to a removed node. A full R8 chain has no replaceable leaf.
M5_FRONT uint16_t dp_suffix(const TreeRows& t,const Frontier& f,const int* h,
                            int pos,int eos,Report& out) {
    if (pos<3 || pos>=t.length || t.remaining<2 || t.ids[0]==eos) return 0;
    ++out.hybrid_matches;
    int keep=f.primary;
    while (keep>0 && t.position[keep]<0) --keep;
    if (keep+1==f.nodes) { ++out.hybrid_no_slots; return 0; }
    int parent=0;
    while (pos<t.length && t.ids[parent]!=eos) {
        int next=t.child(parent,h[pos],f.nodes);
        if (next<0) break;
        parent=next;
        ++pos;
    }
    if (pos>=t.length || t.ids[parent]==eos || t.position[parent]+1>=t.length+t.remaining)
        return 0;
    if (parent>keep) keep=parent;
    if (keep+1==f.nodes) { ++out.hybrid_no_slots; return 0; }
    const int budget=f.nodes==tree_nodes ? 2:4;
    int n=0;
    while (n<budget && keep+1+n<f.nodes && pos+n<t.length &&
           t.position[parent]+1+n<t.length+t.remaining) {
        ++n;
        if (h[pos+n-1]==eos) break;
    }
    uint16_t mask=0;
    for (int i=0;i<n;++i) {
        const int dst=f.nodes-n+i;
        put(t,dst,parent,h[pos+i],eos);
        mask|=uint16_t(1u<<dst);
        parent=dst;
    }
    return mask;
}
#undef M5_FRONT
} // namespace hbm5::native::g4
