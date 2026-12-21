#pragma once
#include "history_policy.hpp"
#include "sampling.hpp"

namespace hbm5::native {
#ifdef __CUDACC__
#define HBM5_TREE __host__ __device__ __forceinline__
#else
#define HBM5_TREE inline
#endif

// A slot owns its prompt and committed output, independent of page sharing.
// Entries identify the token *following* an observed 2-gram or 4-gram.
// Zero is unambiguous because every such token starts at offset two or later.
inline constexpr int ngram_bins=65536, ngram_entries=2*ngram_bins;
HBM5_TREE unsigned suffix_key(const int* end,int k) {
    unsigned h=0x811c9dc5u;
    for (int j=k;j;--j) h=(h^unsigned(end[-j]))*0x01000193u;
    return ((h^(h>>16))&(ngram_bins-1))+(k==4?ngram_bins:0);
}
HBM5_TREE void index_token(const int* history,int* table,int pos) {
    if (pos>=2) table[suffix_key(history+pos,2)]=pos;
    if (pos>=4) table[suffix_key(history+pos,4)]=pos;
}
HBM5_TREE int match_suffix(const int* history,const int* table,int end,int k) {
    if (end<=k) return -1;
    int pos=table[suffix_key(history+end,k)];
    if (pos<k || pos>=end) return -1;
    for (int j=1;j<=k;++j) if (history[pos-j]!=history[end-j]) return -1;
    return pos;
}
struct SharedTree {
    int8_t* parent{};
    uint8_t *ancestors{}, *suffix{};
    int* alternates{};       // [batch,3,2] distinct from the draft draw
    float* gaps{};           // [batch,3] unfiltered top-1 minus top-2
    int *history{}, *index{};
    int horizon{};
    HistoryPolicy policy{};
};
struct TreeRows {
    int *ids,*position;
    int8_t* parent;
    uint8_t* ancestors;
    int length,remaining;
    uint8_t* high{};
    HBM5_TREE unsigned path(int node) const {
        return unsigned(ancestors[node]) | (high ? unsigned(high[node])<<8:0u);
    }
    HBM5_TREE int child(int root,int token,int size) const {
        for (int j=root+1;j<size;++j)
            if (parent[j]==root && ids[j]==token && position[j]>=0) return j;
        return -1;
    }
    HBM5_TREE void set(int row,int from,int token) const {
        int pos=from<0 ? length : (position[from]>=0?position[from]+1:-1);
        bool active=pos>=0 && pos-length<remaining;
        ids[row]=active?token:0;
        position[row]=active?pos:-1;
        parent[row]=int8_t(from);
        const unsigned bits=(from>=0?path(from):0u)|(1u<<row);
        ancestors[row]=uint8_t(bits);
        if (high) high[row]=uint8_t(bits>>8);
    }
    // Query the same committed two-bank index at each actual primary
    // parent. Never treat the table hash alone as a verified occurrence.
    HBM5_TREE int observed(const int* h,const int* table,int j,int k) const {
        const int end=length+j+1;
        if (end<k) return -1;
        unsigned key=0x811c9dc5u;
        for (int i=end-k;i<end;++i)
            key=(key^unsigned(i<length?h[i]:ids[i-length]))*0x01000193u;
        const int pos=table[((key^(key>>16))&(ngram_bins-1))+(k==4?ngram_bins:0)];
        if (pos<k || pos>=length) return -1;
        for (int d=1;d<=k;++d) {
            const int i=end-d;
            if (h[pos-d]!=(i<length?h[i]:ids[i-length])) return -1;
        }
        return pos;
    }
    // Each nibble records the exact match length minus one (2..16).
    // Four primary parents each have at most two distinct prior matches.
    // The two existing banks are immutable for the duration of this call.
    HBM5_TREE uint8_t sources(int& count,const int* h,const int* table,
                             const int* alt,int eos) const {
        unsigned candidates=0;
        for (int j=0;j<verify && j+1<remaining;++j) {
            if (ids[j]==eos) break;
            int previous=-1;
            for (int bank=0;bank<2;++bank) {
                const int k=4-2*bank;
                const int pos=observed(h,table,j,k);
                if (pos<0 || pos==previous) continue;
                previous=pos;
                const int end=length+j+1;
                int matched=k;
                while (matched<16 && matched<pos && matched<end) {
                    const int i=end-1-matched;
                    if (h[pos-1-matched]!=(i<length?h[i]:ids[i-length])) break;
                    ++matched;
                }
                candidates|=unsigned(matched-1)<<(8*j+4*bank);
            }
        }
        uint8_t mask=0;
        while (candidates && count<tree_nodes) {
            // Longest match first. Stable ties favor earlier primary parents.
            int pick=0,best=0;
            for (int i=0;i<8;++i) {
                const int score=int((candidates>>(4*i))&15u);
                if (score>best) {pick=i;best=score;}
            }
            candidates&=~(15u<<(4*pick));
            int from=pick/2;
            int start=observed(h,table,from,4-2*(pick&1));
            if (start<0) continue;
            while (from<max_draft && from+1<remaining && start<length &&
                   ids[from+1]==h[start]) {
                ++from;
                ++start;
                if (ids[from]==eos) break;
            }
            if (start>=length || from+1>=remaining || ids[from]==eos) continue;
            // A weak continuation gets a second node only with independent
            // support from the first distinct MTP alternative at this parent.
            const bool agrees=from<max_draft && h[start]==alt[2*from];
            int budget=best>=7 ? 4 : (best>=3 || agrees) ? 2 : 1;
            while (budget && count<tree_nodes && start<length &&
                   position[from]+1<length+remaining) {
                const int token=h[start++];
                const int prior=child(from,token,count);
                if (prior>=0) {
                    from=prior;
                } else {
                    set(count,from,token);
                    mask|=uint8_t(1u<<count);
                    from=count++;
                    --budget;
                }
                if (token==eos) break;
            }
        }
        return mask;
    }
    HBM5_TREE uint8_t fill(int* history,const int* table,const int* alt,
                            const float* gaps,int eos) const {
        // Rows 0..3 contain the sampled token and the three genuine MTP draws.
        for (int j=0;j<verify;++j) set(j,j-1,ids[j]);
        int count=verify;
        uint8_t source=0;
        if (remaining>1) {
            source=sources(count,history,table,alt,eos);
            // Add siblings first at the least decisive MTP positions.
            for (int rank=0;rank<2 && count<tree_nodes;++rank) {
                unsigned used=0;
                for (int turn=0;turn<max_draft && count<tree_nodes;++turn) {
                    int pick=-1;
                    for (int step=0;step<max_draft;++step)
                        if (!(used&(1u<<step)) && (pick<0 || gaps[step]<gaps[pick])) pick=step;
                    if (pick<0) break;
                    used|=1u<<pick;
                    if (pick+1>=remaining) continue;
                    const int token=alt[2*pick+rank];
                    if (child(pick,token,count)<0) {
                        set(count,pick,token);
                        ++count;
                    }
                }
            }
        }
        // Near a generation cap some rows cannot represent a legal successor.
        for (;count<tree_nodes;++count) {
            set(count,0,0);
            position[count]=-1;
        }
        return source;
    }
};

HBM5_TREE int path_node(unsigned mask,int depth) {
    for (int i=0;i<wide_nodes;++i)
        if ((mask&(1u<<i)) && depth--==0) return i;
    return -1;
}
static_assert(sizeof(SharedTree)==64 && offsetof(SharedTree,policy)==60);
// Each table stores only its own request’s prompt tokens and IDs
// already committed to this exact session. An entry is the position of a
// follower. Zero denotes the absence of an entry in all three banks.
namespace placement {
inline constexpr int entries=3*ngram_bins;
HBM5_TREE unsigned bank(unsigned h) {
    return (h^(h>>16))&(ngram_bins-1);
}
HBM5_TREE unsigned hash(const int* h,const int* path,int length,int end,int k) {
    unsigned key=0x811c9dc5u;
    for (int j=end-k;j<end;++j)
        key=(key^unsigned(j<length ? h[j]:path[j-length]))*0x01000193u;
    return bank(key);
}
HBM5_TREE void append(const int* h,int* index,int pos) {
    if (pos>=8)
        index[hash(h,nullptr,pos,pos,8)]=pos;
    if (pos>=4) {
        unsigned j=hash(h,nullptr,pos,pos,4);
        index[j+2*ngram_bins]=index[j+ngram_bins];
        index[j+ngram_bins]=pos;
    }
}
HBM5_TREE bool match(const int* h,const int* path,int length,int end,int k,int pos) {
    if (pos<k || pos>=length || end<k) return false;
    for (int d=1;d<=k;++d) {
        int j=end-d;
        if (h[pos-d]!=(j<length?h[j]:path[j-length])) return false;
    }
    return true;
}
// Return bit j for an eight-token match and bit j+4 for a pair of
// agreeing four-token matches. The query for edge j ends at node j.
// Hidden future proposals cannot influence installation of this edge.
HBM5_TREE uint8_t install(const int* h,const int* index,int* path,int length,
                          int remaining,int eos) {
    constexpr int steps=max_draft;
    uint8_t mask=0;
    for (int j=0;j<steps && j+1<remaining && path[j]!=eos;++j) {
        const int end=length+1+j;
        if (end>=8) {
            int pos=index[hash(h,path,length,end,8)];
            if (match(h,path,length,end,8,pos)) {
                const int period=length+1-pos;
                int at=pos;
                for (int k=j;k<steps && k+1<remaining && path[k]!=eos;++k) {
                    path[k+1]=at==length?path[0]:h[at];
                    mask|=uint8_t(1u<<k);
                    if (++at>length) at-=period;
                }
                break;
            }
        }
        if (end>=4) {
            const unsigned key=hash(h,path,length,end,4);
            const int a=index[ngram_bins+key],b=index[2*ngram_bins+key];
            if (a>b && match(h,path,length,end,4,a) &&
                match(h,path,length,end,4,b) && h[a]==h[b]) {
                path[j+1]=h[a];
                mask|=uint8_t(1u<<(j+4));
            }
        }
    }
    return mask;
}
} // namespace placement

// The root is irrevocably pending. The source must end strictly within
// the committed prefix, before the pending root. No q or target buffer
// participates in this lookup.
namespace placement {
HBM5_TREE int span(const int* h,const int* index,const Sequence& s) {
    if (s.remaining<5 || s.length<15 || s.pending==s.eos ||
        unsigned(s.pending)>=vocabulary) return -1;
    const int pos=index[hash(h,&s.pending,s.length,s.length+1,8)];
    if (pos<8 || pos>s.length-(tree_nodes-1)) return -1;
    return match(h,&s.pending,s.length,s.length+1,8,pos) ? pos:-1;
}
// A width-eight source has exactly one child per row. The mask uses
// bit j for the edge leading from row j to row j+1.
HBM5_TREE uint8_t stage_span(const int* h,int pos,const Sequence& s,const TreeRows& rows) {
    uint8_t edges=0;
    bool active=pos>=8 && pos<=s.length-(tree_nodes-1) && s.remaining>=5 && s.pending!=s.eos;
    for (int j=0;j<tree_nodes;++j) {
        active=active && j<s.remaining;
        const int id=active?(j?h[pos+j-1]:s.pending):0;
        rows.ids[j]=id;
        rows.position[j]=active?s.length+j:-1;
        rows.parent[j]=int8_t(j-1);
        rows.ancestors[j]=uint8_t((2u<<j)-1u);
        if (j && active) edges|=uint8_t(1u<<(j-1));
        active=active && id!=s.eos;
    }
    return edges;
}
} // namespace placement

#undef HBM5_TREE
} // namespace hbm5::native
