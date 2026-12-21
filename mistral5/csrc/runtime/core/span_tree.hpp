#pragma once
#include "frontier.hpp"

namespace hbm5::native::g4 {
// Both plans share the same captured launch geometry. Empty lanes use
// position -1. Saved states and q rows use the padded per-depth strides.
inline void span_plan(Frontier& answer,bool deep=false) {
    constexpr int parents8[]={-1,0,0,1,1,2,3,6};
    constexpr int deep8[]={-1,0,0,1,1,3,5,6};
    constexpr int parents16[]={-1,0,0,0,1,1,2,2,3,4,4,6,9,11,12,5};
    const int n=answer.nodes;
    const int* parents=n==8?(deep?deep8:parents8):parents16;
    std::array<std::array<int,3>,8> small{};
    std::array<std::array<int,3>,16> wide{};
    int depth[16]{},rank[16]{};
    for (int i=1;i<n;++i) {
        const int p=parents[i];
        depth[i]=depth[p]+1;
        const std::array<int,3> edge{p,depth[i],rank[p]++};
        if (n==8) small[i]=edge; else wide[i]=edge;
    }
    auto think=frontier(n,3,true,false,small,wide);
    const auto original=answer;
    if (think.levels>answer.levels) throw std::invalid_argument("short D8 release plan");
    int base=0;
    auto pack=[&](Layout& dst,const Frontier& src,int d,int fan) {
        for (int lane=0;lane<fan;++lane) {
            const int node=d<src.levels && lane<src.rows(d)?src.expand[src.start[d]+lane]:-1;
            dst.expand[base+lane]=int8_t(node);
            if (node>=0) dst.slot[node]=int8_t(base+lane);
        }
    };
    answer.think=think;
    for (int d=0;d<answer.levels;++d) {
        int fan=std::max(original.rows(d),d<think.levels?think.rows(d):0);
        if (base+fan>n) throw std::invalid_argument("D8 span scratch overflow");
        answer.start[d]=int8_t(base);
        answer.ranks[d]=std::max<int8_t>(3,original.ranks[d]);
        pack(answer,original,d,fan);
        pack(answer.think,think,d,fan);
        base+=fan;
    }
    answer.start[answer.levels]=int8_t(base);
}

#ifdef __CUDACC__
#define M5_SPAN __host__ __device__ __forceinline__
#else
#define M5_SPAN inline
#endif
// Compare only committed continuations. Break ties by the latest offset.
M5_SPAN int match_length(const TreeRows& t,const int* h,int pos) {
    if (h[pos-1]!=t.ids[0] || h[pos-2]!=h[t.length-1] || h[pos-3]!=h[t.length-2]) return 0;
    int n=3;
    while (n<pos && h[pos-n-1]==h[t.length-n]) ++n;
    return n;
}
M5_SPAN int append_edge(const TreeRows& t,int& next,int parent,int token,int eos) {
    if (parent<0 || t.position[parent]<0 || t.ids[parent]==eos ||
        t.position[parent]+1>=t.length+t.remaining) return -1;
    int child=t.child(parent,token,next);
    if (child>=0) return child;
    if (next>=8) return -1;
    put(t,next,parent,token,eos);
    return next++;
}
// Repack after the final neural step. Root draws and the mismatch
// prefix retain neural attribution. Count only newly appended edges.
M5_SPAN uint16_t priority8(const TreeRows& t,const int* h,int pos,int eos,bool deep=false) {
    if (pos+1==t.length && t.child(0,h[pos],3)>=0) return 0;
    const bool agree=h[pos]==t.ids[1];
    const int p2=t.ids[2],a=t.position[3]>=0?t.ids[3]:-1,
              b=t.position[4]>=0?t.ids[4]:-1,c=t.position[deep?5:6]>=0?t.ids[deep?5:6]:-1,
              side=!deep && t.position[5]>=0?t.ids[5]:-1;
    int next=3;
    uint16_t mask=0;
    if (!agree && a>=0) {
        int u=append_edge(t,next,1,a,eos);
        if (c>=0) append_edge(t,next,u,c,eos);
    }
    int parent=agree?1:0;

    // Keep both neural alternatives if history takes neither at depth two.
    const bool distinct=agree && pos+1<t.length && a>=0 && b>=0 &&
                        h[pos+1]!=a && h[pos+1]!=b;
    const int count=agree?(distinct?4:5):3;
    for (int i=agree;i<count && pos+i<t.length;++i) {
        int before=next;
        parent=append_edge(t,next,parent,h[pos+i],eos);
        if (parent<0) break;
        if (next>before) mask|=uint16_t(1u<<parent);
    }
    if (a>=0) {
        int u=append_edge(t,next,1,a,eos);
        if (b>=0) append_edge(t,next,1,b,eos);
        if (c>=0) append_edge(t,next,u,c,eos);
    }
    if (side>=0 && p2!=eos) append_edge(t,next,2,side,eos);
    for (int i=next;i<8;++i) t.position[i]=-1;
    return mask;
}
// Keep the complete live prefix through node 11. At most four trailing
// rows can be reassigned. A shared edge in that region must not prevent
// us from adding later history tokens, even when it was node 15.
M5_SPAN uint16_t priority16(const TreeRows& t,const int* h,int pos,int eos) {
    int parent=0;
    while (pos<t.length && t.ids[parent]!=eos) {
        int node=t.child(parent,h[pos],12);
        if (node<0) break;
        parent=node;
        ++pos;
    }
    if (t.ids[parent]==eos) return 0;
    int n=0;
    while (n<4 && pos+n<t.length && t.position[parent]+1+n<t.length+t.remaining) {
        if (h[pos+n++]==eos) break;
    }
    // Omit neural edges already kept in the shrinking suffix. Once an
    // edge is missing, the rest of the chain occupies the last free rows.
    for (int j=0;j<n;++j) {
        int node=t.child(parent,h[pos+j],16-n+j);
        if (node<0) {
            uint16_t mask=0;
            for (;j<n;++j) {
                const int row=16-n+j;
                put(t,row,parent,h[pos+j],eos);
                mask|=uint16_t(1u<<row);
                parent=row;
            }
            return mask;
        }
        parent=node;
    }
    return 0;
}
#undef M5_SPAN
} // namespace hbm5::native::g4
