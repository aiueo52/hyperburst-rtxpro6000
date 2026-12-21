#include "span_control.cuh"
// Included in control.cu. One node owns its own parent hidden and its own
// shifted private KV address. No state from a preceding sibling is visible.
__global__ void gather_parents(Cycle c,const __grid_constant__ g4::Frontier f,int d) {
    const int fan=f.start[d+1]-f.start[d],row=blockIdx.x,b=row/fan;
    const int slot=c.slots[b];
    const auto& s=c.seq[slot];
    const auto t=tree_rows(c,b,s);
    const g4::Layout& layout=thinking_plan(c,slot)?f.think:static_cast<const g4::Layout&>(f);
    const int lane=layout.expand[f.start[d]+row%fan];
    const int node=max(lane,0);
    const int parent=lane<0?0:layout.parent[node];
    const int previous=f.start[d-1]*c.batch+b*(f.start[d]-f.start[d-1])+
                       layout.slot[parent]-f.start[d-1];
    const bool active=lane>=0 && c.g4.limit[b]>d && t.position[node]>=0 && t.ids[node]!=s.eos;
    if (!threadIdx.x) {
        c.draft.seq[row]=slot;
        c.draft.ids[row]=active?t.ids[node]:0;
        c.draft.position[row]=active?t.position[node]-1:-1;
        unsigned path=t.path(node)&~1u;
        c.g4.mask[row]=uint8_t(path);
        c.g4.mask[c.batch*fan+row]=uint8_t(path>>8);
    }
    const uint16_t* hidden=d==1 ? c.hidden+slot*channels:c.g4.states+max(0,previous)*channels;
    hidden_copy(c.g4.parents+row*channels,hidden,active);
    if (c.g4.packed_anchor) {
        hidden_copy(c.g4.packed_anchor+row*channels,c.g4.anchor+slot*channels,active);
        hidden_copy(c.g4.z0+row*channels,c.hidden+slot*channels,active);
    }
}

// One warp per parent. Reduce the 32 raw tile winners using the global
// token tie break, then place its sole child directly into the DP table.
// No proposal distribution is read by the greedy extended verifier.
__global__ void install_single_rank(Cycle c,const __grid_constant__ g4::Frontier f,int d) {
    const int fan=f.start[d+1]-f.start[d],row=blockIdx.x,b=row/fan;
    if (c.g4.limit[b]<=d) return;
    const auto& s=c.seq[c.slots[b]];
    const auto t=tree_rows(c,b,s);
    const int parent=f.expand[f.start[d]+row%fan];
    if (t.position[parent]<0 || t.ids[parent]==s.eos) return;
    const Pick p=c.work.candidates[row*32+threadIdx.x];
    unsigned bits=__float_as_uint(p.score);
    if (!(bits&0x7fffffffu)) bits=0;
    const unsigned key=bits^((bits>>31)?0xffffffffu:0x80000000u);
    const unsigned peak=__reduce_max_sync(0xffffffffu,key);
    const int id=__reduce_min_sync(0xffffffffu,key==peak ? p.id:vocabulary);
    if (threadIdx.x) return;
    if (unsigned(id)>=vocabulary) { atomicOr(c.errors,ERR_LOGITS); return; }
    for (int i=parent+1;i<f.used;++i)
        if (f.parent[i]==parent) { g4::put(t,i,parent,id,s.eos); break; }
}

__global__ void install_level(Cycle c,const __grid_constant__ g4::Frontier f,int d) {
    const int b=threadIdx.x;
    if (b>=c.batch || c.g4.limit[b]<=d) return;
    const auto& s=c.seq[c.slots[b]];
    auto t=tree_rows(c,b,s);
    const int fan=f.start[d+1]-f.start[d],ranks=max(3,int(f.ranks[d]));
    const bool think=thinking_plan(c,c.slots[b]);
    const g4::Layout& layout=think?f.think:static_cast<const g4::Layout&>(f);
    bool live=false;
    float gap=-1.f;
    for (int i=1;i<f.used;++i) {
        if (layout.depth[i]!=d+1) continue;
        const int parent=layout.parent[i];
        const int k=(b*fan+layout.slot[parent]-f.start[d])*ranks;
        if (t.position[parent]<0 || t.ids[parent]==s.eos) continue;
        g4::put(t,i,parent,c.work.siblings[k+layout.rank[i]],s.eos);
        if (layout.slot[i]>=0 && t.position[i]>=0 && t.ids[i]!=s.eos) {
            live=true;
            gap=fmaxf(gap,c.work.scores[k]-c.work.scores[k+1]);
        }
    }
    if (think) {
        if (d==0) {
            int cap=f.nodes==8 && c.g4.min_depth!=4 ? 4:5;
            const int pos=c.g4.match[b];
            if (f.nodes==8 && pos>=0) {
                const int* h=c.tree.history+c.slots[b]*c.tree.horizon;
                if (h[pos]==t.ids[1] && t.length-pos>=4) cap=2;
                else if (t.length-pos>1 || t.child(0,h[pos],3)<0) cap=3;
            }
            c.g4.limit[b]=min(c.g4.limit[b],cap);
        }
        // A history reservation takes precedence. A skipped fourth draw
        // leaves node 7 free for the second child of node 3.
        if (f.nodes==8 && c.g4.min_depth!=4 && d==2 && live &&
            c.g4.limit[b]>3 && gap<f.think_gap) {
            const int k=(b*fan+layout.slot[3]-f.start[d])*ranks;
            g4::put(t,7,3,c.work.siblings[k+1],s.eos);
            c.g4.limit[b]=3;
            ++c.reports[b].draft_stops;
        }
        if (f.nodes==8 && c.g4.min_depth==4 && d==3 && live &&
            c.g4.limit[b]>4 && gap<c.g4.min_gap) {
            c.g4.limit[b]=4;
            ++c.reports[b].draft_stops;
        }
        if (!live) c.g4.limit[b]=min(c.g4.limit[b],d+1);
        return;
    }
    // One secondary draw is already available for each chain parent.
    // Retain it separately while the next depth reuses the sampling scratch.
    if (f.hybrid && c.g4.overlay==3 && f.nodes==8 && f.primary==7 && c.g4.min_gap>0 && d<6) {
        c.tree.alternates[6*b+d]=c.work.siblings[3*b+1];
        c.tree.gaps[6*b+d]=gap;
    }
    // Reserve suffix slots after at least two draws when a three-token recurrence is
    // confirmed. Gap zero still runs the complete original chain.
    const int slot=c.slots[b];
    const bool repeat=f.hybrid && c.g4.overlay==3 && c.g4.min_gap>0 && d>=1 && d+1>=c.g4.min_depth && d<6 &&
        g4::recurring(t,c.tree.history+slot*c.tree.horizon,c.tree.index+slot*ngram_entries,d+1,s.eos);
    if (d+1<f.levels && d+1<c.g4.limit[b] && (!live || repeat || (d+1>=(c.g4.min_depth ? c.g4.min_depth:3) && gap<c.g4.min_gap))) {
        c.g4.limit[b]=d+1;
        if (live) ++c.reports[b].draft_stops;
    }
}

// This node stays in the outer WHILE body. Always reset every IF handle,
// including the levels following a skip in this or any earlier round.
__global__ void test_level(Cycle c,int depth,cudaGraphConditionalHandle handle) {
    int run=0;
    for (int b=0;b<c.batch;++b) run|=c.g4.limit[b]>depth;
    cudaGraphSetConditional(handle,run);
}

// Prefer the latest committed continuation of (h[-2], h[-1], root).
// If the two-ID table was displaced by another prefix or a hash collision,
// search older history cooperatively. Even overlapping matches must have
// a real following token strictly before the pending root.
__device__ __forceinline__ int root_match(const TreeRows& t,const int* h,
                                         const int* index,int eos) {
    if (t.length<4 || t.remaining<2 || t.ids[0]==eos) return -1;
    const int prev=h[t.length-2],last=h[t.length-1],token=t.ids[0];
    const int pos=t.observed(h,index,0,2);
    if (pos>=3 && h[pos-3]==prev) return pos;
    for (int hi=pos<0 ? t.length-1:pos-1;hi>=3;hi-=32) {
        const int i=hi-int(threadIdx.x);
        const unsigned bits=__ballot_sync(0xffffffffu,
            i>=3 && h[i-1]==token && h[i-2]==last && h[i-3]==prev);
        if (bits) return hi-(__ffs(bits)-1);
    }
    return -1;
}

__global__ void finish_levels(Cycle c,const __grid_constant__ g4::Frontier f) {
    const int b=blockIdx.x;
    const int slot=c.slots[b];
    const auto& s=c.seq[slot];
    auto t=tree_rows(c,b,s);
    const bool ranked=c.greedy_only || c.g4.dp;
    const bool graft=c.g4.hybrid && (s.temperature==0.f || c.g4.dp);
    const int pos=c.g4.thinking && ranked ? c.g4.match[b] : graft ? root_match(t,c.tree.history+slot*c.tree.horizon,
                                      c.tree.index+slot*ngram_entries,s.eos):-1;
    if (threadIdx.x) return;
    auto plan=f;
    const int limit=c.g4.limit[b];
    // Retain the chain and at least one backup on early repeats.
    // The DP schedule and gap-zero chains keep their original topology.
    const bool spare=plan.hybrid && c.g4.overlay==3 && plan.nodes==8 && plan.primary==7 &&
                     c.g4.min_gap>0 && limit>=2 && limit<7 && limit+1<s.remaining &&
                     t.position[limit]>=0 && t.ids[limit]!=s.eos;
    const auto* h=c.tree.history+slot*c.tree.horizon;
    const auto* index=c.tree.index+slot*ngram_entries;
    const bool recurring=spare && g4::recurring(t,h,index,limit,s.eos);
    int reserve=recurring ? min(4,7-limit):0;
    // On a short R16 hybrid, move the existing second draws just behind
    // the chain before reusing vacant rows. Never overwrite a q parent.
    // Rows following this prefix either carry a history bit or are inactive.
    if (plan.hybrid && c.g4.overlay==3 && plan.nodes==16 && plan.primary==8 &&
        c.g4.min_gap>0 && limit>=2 && limit<=5 && limit+1<s.remaining &&
        t.position[limit]>=0 && t.ids[limit]!=s.eos && g4::recurring(t,h,index,limit,s.eos)) {
        plan.primary=limit;
        const int n=min(4,limit);
        for (int j=0;j<n;++j)
            g4::put(t,limit+1+j,j,t.ids[9+j],s.eos);
        for (int j=limit+1+n;j<16;++j) t.position[j]=-1;
        reserve=16-limit-1-n;
    }
    if (spare) {
        plan.primary=limit;
        unsigned used=0;
        for (int dst=limit+1;dst<(reserve?8-reserve:7);++dst) {
            int best=-1;
            for (int j=0;j<limit;++j)
                if (!(used&(1u<<j)) && (best<0 || c.tree.gaps[6*b+j]<c.tree.gaps[6*b+best]))
                    best=j;
            if (best<0) break;
            used|=1u<<best;
            g4::put(t,dst,best,c.tree.alternates[6*b+best],s.eos);
        }
    }
    if (thinking_plan(c,slot) && f.nodes==8 && pos>=0) {
        ++c.reports[b].hybrid_matches;
        c.g4.suffix[b]=g4::priority8(t,h,pos,s.eos,c.g4.min_depth==4);
    } else if (c.g4.thinking && ranked && f.nodes==16 && pos>=0) {
        ++c.reports[b].hybrid_matches;
        c.g4.suffix[b]=g4::priority16(t,h,pos,s.eos);
    } else c.g4.suffix[b]=graft && !f.hybrid ? g4::dp_suffix(t,plan,h,pos,s.eos,c.reports[b]) :
        g4::hybrid_suffix(t,plan,h,index,s.eos,s.temperature==0.f || c.g4.dp,reserve);
    for (int i=0;i<f.nodes;++i) {
        int row=b*f.nodes+i;
        c.write[row]=t.position[i]>=0 ? c.arena.capacity*verify+row:-1;
    }
}
