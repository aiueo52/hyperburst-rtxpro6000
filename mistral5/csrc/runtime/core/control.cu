#include "span_tree.hpp"
#include "cycle.hpp"
#include <cuda_runtime.h>

namespace hbm5::native {
namespace {
constexpr int channels=3072, width_vectors=channels/8, block=64, page_columns=16384;
constexpr int gdp_count=32, target_count=8;
constexpr size_t state_size=gdp_count*HBM5_GDP_STATE_FLOATS;
constexpr size_t hist_size=gdp_count*HBM5_GDP_HISTORY_BF16;

__global__ void seed_token(Cycle c,const int* slots,int rows) {
    int r=threadIdx.x;
    if (r>=rows) return;
    const int slot=slots[r];
    auto& seq=c.seq[slot];
    seq.pending=c.p.rows[r].draw;
    if (rows==1 && c.g4.use_think_step)
        *c.g4.use_think_step=c.g4.thinking[slot] || seq.pending==34;
    c.draft.ids[r]=seq.pending;
    c.draft.seq[r]=slot;
    c.draft.position[r]=seq.length-1;
}
__device__ __forceinline__ void hidden_copy(uint16_t* dst,const uint16_t* src,bool active) {
    for (int i=threadIdx.x;i<width_vectors;i+=blockDim.x) {
        uint4 x=active ? reinterpret_cast<const uint4*>(src)[i] : make_uint4(0,0,0,0);
        reinterpret_cast<uint4*>(dst)[i]=x;
    }
}
// Persist A from a real prefill target row. The pending token has already
// been selected, but neither it nor its predicted hidden is an anchor.
__global__ void g4_seed_anchor(Cycle c,const int* slots,const uint16_t* anchor) {
    const int b=blockIdx.x;
    hidden_copy(c.g4.anchor+slots[b]*channels,anchor+b*channels,true);
}

// c.hidden holds the ready-to-score depth-zero draft between rounds,
// including between separate graph invocations and scheduler reordering.
__global__ void persist_first(Cycle c,const int* slots) {
    const int r=blockIdx.x,slot=slots[r];
    if (c.seq[slot].remaining)
        hidden_copy(c.hidden+slot*channels,c.draft.hidden+r*channels,true);
}

__device__ __forceinline__ TreeRows tree_rows(Cycle c,int b,const Sequence& s) {
    const int base=b*c.nodes();
    return {c.target.ids+base,c.target.position+base,c.tree.parent+base,
            c.tree.ancestors+base,s.length,s.remaining,
            c.nodes()==wide_nodes?c.tree.ancestors+base+c.batch*wide_nodes:nullptr};
}

__global__ void prepare(Cycle c) {
    int r=blockIdx.x,slot=c.slots[r/c.branches];
    const auto& s=c.seq[slot];
    const bool active=s.remaining>0;
    const bool tree=c.branches>1;
    int table=tree?r:slot;
    if (threadIdx.x==0) {
        c.read[r]=active?s.state:HBM5_GDP_PAD;
        c.start[r]=active?s.length:0;
        c.draft.ids[r]=active?s.pending:0;
        c.draft.seq[r]=table;
        c.draft.position[r]=active?s.length-1:-1;
        const int nodes=c.nodes();
        for (int i=0;i<nodes;++i) {
            int row=r*nodes+i;
            c.target.ids[row]=active && !i?s.pending:0;
            c.target.seq[row]=table;
            c.target.position[row]=i<s.remaining?s.length+i:-1;
            c.write[row]=i<s.remaining?(tree?c.arena.capacity+row:slot*verify+i):-1;
        }
    }
    if (!threadIdx.x && c.tree_active && c.g4.extended) {
        auto t=tree_rows(c,r,s);
        t.set(0,-1,s.pending);
        c.g4.limit[r]=active && s.pending!=s.eos ? min(wide_steps,s.remaining-1):0;
        for (int i=0;i<c.nodes();++i) {
            if (i) {
                t.set(i,0,0);
                t.position[i]=-1;
            }
            c.g4.picked[r*c.nodes()+i]=-1;
        }
    }
    hidden_copy(c.draft.hidden+r*channels,c.hidden+slot*channels,active);
    if (c.g4.z0 && !(c.tree_active && c.g4.extended) &&
        (c.tree_active || c.g4.overlay==2 || c.g4.overlay==4)) {
        // Batch/slot order may change between graph launches. Both
        // DP lanes start from this same exact committed prefix.
        const int fan=c.tree_active && c.g4.dp ? 2:1;
        for (int lane=0;lane<fan;++lane) {
            const int dest=fan*r+lane;
            hidden_copy(c.g4.z0+dest*channels,c.hidden+slot*channels,active);
            if (c.g4.packed_anchor)
                hidden_copy(c.g4.packed_anchor+dest*channels,c.g4.anchor+slot*channels,active);
        }
    }
    if (tree && active) {
        int first=(s.length-1)/block;
        int last=(s.length+min(s.remaining,verify)-1)/block;
        for (int k=threadIdx.x;k<=last;k+=blockDim.x) {
            int mapping=c.arena.main[slot*page_columns+k];
            if (unsigned(mapping)>=unsigned(c.arena.page_count)) {
                atomicOr(c.errors,ERR_TREE);
                mapping=0;
            }
            c.arena.forks[r*page_columns+k]=k<first ? mapping :
                c.arena.page_count+2*r+(k-first);
        }
    }
}

// Each tree path privately owns the last one or two pages. All older pages
// are immutable aliases. A page's index bytes precede its 64 FP32 scales.
__device__ inline void copy_rows(BranchArena a,int layer,int dst_page,int src_page,
                                 int offset,int count,int* errors) {
    if (!count) return;
    if (unsigned(src_page)>=unsigned(a.physical) || unsigned(dst_page)>=unsigned(a.physical) ||
        count<0 || offset<0 || offset+count>block) {
        atomicOr(errors,ERR_TREE);
        return;
    }
    const int kv=layer<target_count ? HBM5_DSA_KV_BYTES : HBM5_DSA_DRAFT_BYTES;
    auto* bytes=a.base+size_t(layer)*a.physical*block*(HBM5_DSA_KV_BYTES+HBM5_DSA_INDEX_BYTES);
    auto* index=bytes+size_t(a.physical)*block*kv;
    auto from=reinterpret_cast<const uint4*>(bytes+(size_t(src_page)*block+offset)*kv);
    auto to=reinterpret_cast<uint4*>(bytes+(size_t(dst_page)*block+offset)*kv);
    for (int j=threadIdx.x;j<count*(kv/16);j+=blockDim.x) to[j]=from[j];
    auto* is=index+size_t(src_page)*block*HBM5_DSA_INDEX_BYTES;
    auto* id=index+size_t(dst_page)*block*HBM5_DSA_INDEX_BYTES;
    for (int j=threadIdx.x;j<count*8;j+=blockDim.x)
        reinterpret_cast<uint4*>(id)[offset*8+j]=reinterpret_cast<const uint4*>(is)[offset*8+j];
    if (int(threadIdx.x)<count) {
        int i=block*32+offset+threadIdx.x;
        reinterpret_cast<uint32_t*>(id)[i]=reinterpret_cast<const uint32_t*>(is)[i];
    }
}

__global__ void clone_tail(Cycle c) {
    int row=blockIdx.y,slot=c.slots[row/c.branches],layer=blockIdx.x;
    const Sequence& s=c.seq[slot];
    if (!s.remaining) return;
    int pos=s.length-1;
    // Both the target and the folded d=0 draft have committed this row.
    int n=pos%block+1;
    int src=c.arena.main[slot*page_columns+pos/block];
    copy_rows(c.arena,layer,c.arena.page_count+row*2,src,0,n,c.errors);
}

__global__ void proposal(Cycle c,int step) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r>=c.batch*c.branches) return;
    int b=r/c.branches,j=r%c.branches;
    const Sequence& s=c.seq[c.slots[b]];
    Sample* rows=c.q.rows+c.batch*c.branches*step;
    int token=rows[r].draw;
    if (j && !step)
        token=alternate(c.work.siblings+b*c.branches,j,rows[b*c.branches].draw);
    bool active=s.remaining>step+1;
    int nodes=c.tree_active?tree_nodes:verify;
    c.target.ids[nodes*r+1+step]=active?token:0;
    c.draft.ids[r]=active?token:0;
    c.draft.position[r]=active?s.length+step:-1;
    if (c.tree_active) {
        const int rank=b*max_draft+step;
        const int* best=c.work.siblings+3*b;
        c.tree.alternates[2*rank]=alternate(best,1,token);
        c.tree.alternates[2*rank+1]=alternate(best,2,token);
        c.tree.gaps[rank]=c.work.scores[3*b]-c.work.scores[3*b+1];
        if (step==max_draft-1) {
            const int slot=c.slots[b];
            auto tree=tree_rows(c,b,s);
            c.tree.suffix[b]=tree.fill(c.tree.history+slot*c.tree.horizon,
                 c.tree.index+slot*ngram_entries,c.tree.alternates+2*b*max_draft,
                 c.tree.gaps+b*max_draft,s.eos);
            #pragma unroll
            for (int i=0;i<tree_nodes;++i) {
                int row=b*tree_nodes+i;
                c.write[row]=tree.position[i]>=0 ? c.arena.capacity*verify+row:-1;
            }
        }
    }
}

__device__ __forceinline__ void g4_finish(Cycle c,int b,const TreeRows& t,uint8_t suffix) {
    c.tree.suffix[b]=suffix;
    #pragma unroll
    for (int i=0;i<tree_nodes;++i) {
        const int row=b*tree_nodes+i;
        c.write[row]=t.position[i]>=0 ? c.arena.capacity*verify+row:-1;
    }
}

// Six independently sampled q laws occupy nodes 1..6. The final spare
// row is a matched suffix or a distinct low-confidence alternate.
__global__ void g4_chain(Cycle c,int step) {
    const int b=threadIdx.x;
    if (b>=c.batch) return;
    const int slot=c.slots[b];
    const auto& s=c.seq[slot];
    auto tree=tree_rows(c,b,s);
    if (!step) tree.set(0,-1,s.pending);
    const int token=c.q.rows[c.batch*step+b].draw;
    g4::put(tree,step+1,step,token,s.eos);
    const bool live=tree.position[step+1]>=0 && token!=s.eos;
    c.draft.ids[b]=live?token:0;
    c.draft.position[b]=live?s.length+step:-1;
    int* alt=c.tree.alternates+b*g4_steps;
    float* gap=c.tree.gaps+b*g4_steps;
    alt[step]=alternate(c.work.siblings+3*b,1,token);
    gap[step]=c.work.scores[3*b]-c.work.scores[3*b+1];
    if (step==g4_steps-1) {
        const auto source=g4::extra(tree,c.tree.history+slot*c.tree.horizon,
            c.tree.index+slot*ngram_entries,alt,gap,s.eos);
        g4_finish(c,b,tree,source);
    }
}

// Select each child from its own parent's *unfiltered* mapped logits.
// The d1 and d2 D6 keys live in disjoint lanes of the draft scratch page.
// A padded ancestor cannot acquire a descendant, including after EOS.
__global__ void g4_ranked(Cycle c,const __grid_constant__ g4::Schedule plan,int step) {
    const int b=threadIdx.x;
    if (b>=c.batch) return;
    const int slot=c.slots[b];
    const auto& s=c.seq[slot];
    auto tree=tree_rows(c,b,s);
    if (!step) tree.set(0,-1,s.pending);
    const int rows=step==0?1:2;
    g4::ranked(plan,tree,step,c.work.siblings+3*rows*b,s.eos);
    const int depth=step+1;
    if (depth==plan.levels) {
        g4_finish(c,b,tree,0);
        return;
    }
    #pragma unroll
    for (int lane=0;lane<2;++lane) {
        const int i=2*b+lane,node=plan.expansion[depth][lane];
        const bool active=tree.position[node]>=0 && tree.ids[node]!=s.eos;
        c.draft.ids[i]=active?tree.ids[node]:0;
        c.draft.seq[i]=slot;
        c.draft.position[i]=active?tree.position[node]-1:-1;
        if (c.g4.mask) c.g4.mask[i]=g4::shifted_mask(depth,lane);
    }
}

#include "frontier_control.cuh"

__global__ void choose(Cycle c) {
    int b=threadIdx.x;
    if (b>=c.batch) return;
    int slot=c.slots[b];
    auto& s=c.seq[slot];
    auto& out=c.reports[b];
    auto& d=c.decisions[b];
    const bool ok=c.tree_active ?
        choose_tree(s,out,d,slot,b*c.nodes(),tree_rows(c,b,s),
                    c.g4.extended?c.g4.suffix[b]:c.tree.suffix[b],c.p.rows,
                    c.sampled_depth(),c.g4.primary,c.nodes(),c.g4.linear6,
                    c.g4.extended?c.g4.picked+b*c.nodes():nullptr) :
        choose_branch(s,out,d,slot,b*c.branches,c.branches,c.target.ids,c.p.rows);
    if (!ok) {
        atomicOr(c.errors,ERR_CONTROL);
        d.count=0;
        return;
    }
    if (c.g4.overlay==3 && d.count) {
        unsigned flags=0;
        if (c.g4.thinking && c.tree_active && (c.greedy_only || c.g4.dp))
            flags=(c.g4.match[b]>=0 ? 32u:0u) | (c.g4.suffix[b] ? 64u:0u);
        out.round_sizes[out.rounds-1]=uint8_t(d.count|flags);
    }
    if (c.tree.history && d.count) {
        // Also advance history while a tree8 engine is using linear3 for
        // larger batches. The next low-concurrency prefix stays complete.
        int* history=c.tree.history+slot*c.tree.horizon;
        int* index=c.tree.index+slot*ngram_entries;
        for (int j=0;j<d.count;++j) {
            history[d.start+j]=out.tokens[out.count-d.count+j];
            const int id=history[d.start+j];
            if (c.g4.thinking && (id==34 || id==35)) c.g4.thinking[slot]=id==34;
            index_token(history,index,d.start+j);
        }
    }
    // Choose folded d0 after the committed markers have updated the slot.
    if (c.batch==1 && c.g4.use_think_step)
        *c.g4.use_think_step=c.g4.thinking[slot] || s.pending==34;
    // A diagnostic record can only observe an already committed decision.
    // No reads from this buffer influence the loop or its sampling policy.
    if (c.verification && !b && c.decisions[0].count) {
        auto* out=c.verification+verify_fields*(c.reports[0].rounds-1);
        out[0]=c.decisions[0].start;
        out[1]=c.decisions[0].count;
        #pragma unroll
        for (int j=0;j<verify;++j) {
            out[2+j]=c.target.ids[j];
            out[2+verify+j]=c.p.rows[j].best.id;
        }
    }
}

// These launches replace only the ordinary proposal and choose kernels
// for explicit history policies. Four-row storage, true q draws,
// target execution, rejection and folded K/V refresh are unchanged.
__global__ void placement_proposal(Cycle c,int step) {
    const int b=threadIdx.x;
    if (b>=c.batch) return;
    const int slot=c.slots[b];
    const Sequence& s=c.seq[slot];
    int* path=c.target.ids+b*verify;
    const bool active=s.remaining>step+1;
    const int token=active?c.q.rows[c.batch*step+b].draw:0;
    path[step+1]=token;
    // Complete all three genuine draws before placing the source
    // path. Each deeper MTP input uses the sampled draft token.
    if (step==max_draft-1)
        c.tree.suffix[b]=placement::install(c.tree.history+slot*c.tree.horizon,
            c.tree.index+slot*placement::entries,path,s.length,s.remaining,s.eos);
    c.draft.ids[b]=token;
    c.draft.position[b]=active?s.length+step:-1;
}
__global__ void placement_choose(Cycle c) {
    const int b=threadIdx.x;
    if (b>=c.batch) return;
    const int slot=c.slots[b];
    auto& s=c.seq[slot];
    auto& out=c.reports[b];
    auto& d=c.decisions[b];
    const auto mask=c.tree.suffix[b];
    const auto* path=c.target.ids+b*verify;
    const auto* target=c.p.rows+b*verify;
    if (!choose_placement(s,out,d,slot,b,path,mask,target,c.q.rows+b,c.batch,c.q.inverse)) {
        atomicOr(c.errors,ERR_CONTROL);
        d.count=0;
        return;
    }
    if (!d.count) return;
    int* h=c.tree.history+slot*c.tree.horizon;
    int* table=c.tree.index+slot*placement::entries;
    for (int j=0;j<d.count;++j) {
        h[d.start+j]=out.tokens[out.count-d.count+j];
        placement::append(h,table,d.start+j);
    }
    if (c.verification && !b) {
        // Keep the original ten fields first. The ten trailing diagnostics
        // record every latent proposal and full target draw and the masks.
        auto* v=c.verification+placement_fields*(out.rounds-1);
        v[0]=d.start;
        v[1]=d.count;
        int accepted=0;
        #pragma unroll
        for (int j=0;j<verify;++j) {
            v[2+j]=path[j];
            v[6+j]=target[j].best.id;
            if (j<max_draft) v[10+j]=c.q.rows[j*c.batch].draw;
            v[13+j]=target[j].draw;
            accepted|=target[j].accepted<<j;
        }
        v[17]=accepted;
        v[18]=mask;
        v[19]=s.remaining?s.pending:-1;
    }
}

__device__ __forceinline__ int span_pos(Cycle c,int slot,const Sequence& s) {
    return placement::span(c.tree.history+slot*c.tree.horizon,
                           c.tree.index+slot*placement::entries,s);
}
__global__ void switch_seed(Cycle c,const int* slots,int rows) {
    int i=threadIdx.x;
    if (i>=rows) return;
    int slot=slots[i];
    c.tree.suffix[i]=uint8_t(span_pos(c,slot,c.seq[slot])>=0);
}
__global__ void span_proposal(Cycle c,int step) {
    // Singleton only. Feed the genuine q samples to the two deeper
    // MTP passes. The source path does not replace these distributions.
    const int slot=c.slots[0];
    const Sequence& s=c.seq[slot];
    c.draft.ids[0]=c.q.rows[step].draw;
    c.draft.position[0]=s.length+step;
    if (step==max_draft-1) {
        const int pos=span_pos(c,slot,s);
        auto rows=tree_rows(c,0,s);
        if (c.batch!=1 || pos<0) atomicOr(c.errors,ERR_CONTROL);
        c.tree.suffix[0]=placement::stage_span(c.tree.history+slot*c.tree.horizon,pos,s,rows);
        #pragma unroll
        for (int i=0;i<tree_nodes;++i)
            c.write[i]=rows.position[i]>=0 ? c.arena.capacity*verify+i:-1;
    }
}
template<bool Wide>
__global__ void switch_choose(Cycle c) {
    constexpr int n=Wide?tree_nodes:verify;
    const int b=threadIdx.x;
    if (b>=c.batch) return;
    const int slot=c.slots[b];
    auto& s=c.seq[slot];
    auto& out=c.reports[b];
    auto& d=c.decisions[b];
    const auto mask=c.tree.suffix[b];
    const auto* path=c.target.ids+b*n;
    const auto* target=c.p.rows+b*n;
    bool ok;
    if constexpr (Wide)
        ok=c.batch==1 && choose_span(s,out,d,slot,tree_rows(c,b,s),mask,target,c.q.rows,c.q.inverse);
    else
        ok=choose_placement(s,out,d,slot,b,path,mask,target,c.q.rows+b,c.batch,c.q.inverse);
    if (!ok) {
        atomicOr(c.errors,ERR_CONTROL);
        d.count=0;
    }
    c.tree.suffix[b]=0;
    if (!d.count) return;
    int* h=c.tree.history+slot*c.tree.horizon;
    int* index=c.tree.index+slot*placement::entries;
    for (int j=0;j<d.count;++j) {
        h[d.start+j]=out.tokens[out.count-d.count+j];
        placement::append(h,index,d.start+j);
    }
    // The suffix workspace is dead after the committed decision. Its
    // next byte now records only the next committed context's predicate.
    int pos=placement::span(h,index,s);
    c.tree.suffix[b]=uint8_t(pos>=0);
    if (c.verification && !b) {
        auto* v=c.verification+switch_fields*(out.rounds-1);
        v[0]=d.start;
        v[1]=d.count;
        v[2]=n;
        int accepted=0;
        #pragma unroll
        for (int j=0;j<tree_nodes;++j) {
            v[3+j]=j<n?path[j]:-1;
            v[11+j]=j<n?target[j].best.id:-1;
            if (j<max_draft) v[19+j]=c.q.rows[j*c.batch].draw;
            v[22+j]=j<n?target[j].draw:-1;
            if (j<n) accepted|=target[j].accepted<<j;
        }
        v[30]=accepted;
        v[31]=mask;
        v[32]=s.remaining?s.pending:-1;
        v[33]=pos;
        v[34]=c.slots[1];
        v[35]=out.rounds;
    }
}
__global__ void switch_again(Cycle c,cudaGraphConditionalHandle handle) {
    int keep=0;
    if (!*c.errors) {
        const int turn=c.batch==1 ? c.slots[1]:0;
        for (int i=0;i<c.batch;++i)
            keep|=(c.seq[c.slots[i]].remaining>0 && continue_turn(turn,c.rounds,c.reports[i]));
        if (c.batch==1 && bool(c.tree.suffix[0])!=c.tree_active) keep=0;
    }
    cudaGraphSetConditional(handle,unsigned(keep));
}

__global__ void commit_tail(Cycle c) {
    int b=blockIdx.y,slot=c.slots[b],layer=blockIdx.x;
    const Decision d=c.decisions[b];
    if (!d.count) return;
    const int* main=c.arena.main+slot*page_columns;
    const int* branch=c.arena.forks+d.winner*page_columns;
    int pos=layer<target_count ? d.start : d.start-1;
    int count=layer<target_count ? d.count : 1;
    int first=pos/block;
    int n=min(count,block-pos%block);
    copy_rows(c.arena,layer,main[first],branch[first],pos%block,n,c.errors);
    if (n<count) copy_rows(c.arena,layer,main[first+1],branch[first+1],0,count-n,c.errors);
}

// In-flight tree K/V occupies one private scratch page. Each copy has
// a distinct destination in the original slot, even across a page boundary.
__global__ void commit_tree(Cycle c) {
    const int layer=blockIdx.x,b=blockIdx.y,depth=blockIdx.z;
    const auto d=c.decisions[b];
    if (depth>=d.count) return;
    int node=path_node(d.path,depth);
    const int pos=d.start+depth,slot=c.slots[b];
    const int page=c.arena.main[slot*page_columns+pos/block];
    if (node<0 || unsigned(page)>=unsigned(c.arena.page_count)) {
        if (!threadIdx.x) atomicOr(c.errors,ERR_TREE);
        return;
    }
    const int src=c.arena.page_count+b;
    const int offset=pos%block;
    constexpr int row_bytes=HBM5_DSA_KV_BYTES;
    auto* kv=c.arena.base+size_t(layer)*c.arena.physical*block*(row_bytes+HBM5_DSA_INDEX_BYTES);
    auto* index=kv+size_t(c.arena.physical)*block*row_bytes;
    const auto* from=reinterpret_cast<const uint4*>(kv+(size_t(src)*block+node)*row_bytes);
    auto* to=reinterpret_cast<uint4*>(kv+(size_t(page)*block+offset)*row_bytes);
    const int i=threadIdx.x;
    if (i<row_bytes/16) to[i]=from[i];
    auto* src_index=index+size_t(src)*block*HBM5_DSA_INDEX_BYTES;
    auto* dst_index=index+size_t(page)*block*HBM5_DSA_INDEX_BYTES;
    if (i<8) reinterpret_cast<uint4*>(dst_index)[offset*8+i]=
                 reinterpret_cast<const uint4*>(src_index)[node*8+i];
    if (!i) reinterpret_cast<uint32_t*>(dst_index)[block*32+offset]=
                reinterpret_cast<const uint32_t*>(src_index)[block*32+node];
}

template<class T>
__device__ __forceinline__ void commit_array(T* ptr,size_t n,int from,int to) {
    auto* src=reinterpret_cast<const uint4*>(ptr+size_t(from)*n);
    auto* dst=reinterpret_cast<uint4*>(ptr+size_t(to)*n);
    for (size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n*sizeof(T)/sizeof(uint4);
         j+=blockDim.x*gridDim.x) dst[j]=src[j];
}

__global__ void commit_state(Cycle c) {
    int b=blockIdx.y,slot=c.slots[b];
    Decision d=c.decisions[b];
    if (!d.count) return;
    int from=c.write[c.tree_active?d.winner:d.winner*verify+d.count-1];
    if (from<0) {atomicOr(c.errors,ERR_CONTROL); return;}
    int to=c.seq[slot].state;
    commit_array(c.arena.states,state_size,from,to);
    commit_array(c.arena.histories,hist_size,from,to);
}
__global__ void gather_verified(Cycle c) {
    int b=blockIdx.x,slot=c.slots[b],j=blockIdx.y;
    const auto& s=c.seq[slot];
    const auto d=c.decisions[b];
    const int nodes=c.nodes();
    const int dst=b*nodes+j;
    const bool valid=j<d.count && (j+1<d.count || s.remaining);
    int src=0,next=0;
    if (valid) {
        src=c.tree_active ? b*nodes+path_node(d.path,j) : d.winner*verify+j;
        if (j+1<d.count)
            next=c.tree_active?b*nodes+path_node(d.path,j+1):src+1;
    }
    if (!threadIdx.x) {
        // Refresh uses true target hidden[j] and the next committed token.
        // The final pair uses the sampled pending bonus instead. Its output
        // becomes ready-to-score d=0, in the very same MTP invocation.
        c.refresh.ids[dst]=valid?(j+1<d.count?c.target.ids[next]:s.pending):0;
        c.refresh.seq[dst]=slot;
        if (c.g4.committed) c.g4.committed[dst]=valid?c.target.ids[src]:0;
        c.refresh.position[dst]=valid?d.start+j:-1;
        if (!j) c.tail[b]=b*nodes+max(0,d.count-1);
    }
    hidden_copy(c.refresh.hidden+dst*channels,c.target.hidden+src*channels,valid);
    // The new LiteTree anchor is the true hidden at the last committed
    // token, selected from the verified path before the d0 refresh.
    if (c.g4.anchor && valid && j+1==d.count)
        hidden_copy(c.g4.anchor+slot*channels,c.target.hidden+src*channels,true);
}

__global__ void again(Cycle c,cudaGraphConditionalHandle handle) {
    int keep=0;
    if (!*c.errors) {
        const int turn=c.batch==1 ? c.slots[1]:0;
        for (int i=0;i<c.batch;++i)
            keep|=(c.seq[c.slots[i]].remaining>0 && continue_turn(turn,c.rounds,c.reports[i]));
    }
    cudaGraphSetConditional(handle,unsigned(keep));
}
} // namespace

cudaError_t seed_draft(Cycle c,const int* slots,int rows,cudaStream_t s,const uint16_t* anchor) {
    if (c.g4.anchor) {
        if (!anchor) return cudaErrorInvalidValue;
        g4_seed_anchor<<<rows,256,0,s>>>(c,slots,anchor);
    }
    seed_token<<<1,64,0,s>>>(c,slots,rows);
    if (c.tree.policy==HistoryPolicy::Switch8) switch_seed<<<1,64,0,s>>>(c,slots,rows);
    return cudaPeekAtLastError();
}
cudaError_t save_draft(Cycle c,const int* slots,int rows,cudaStream_t s) {
    persist_first<<<rows,256,0,s>>>(c,slots);
    return cudaPeekAtLastError();
}
cudaError_t begin_round(Cycle c,cudaStream_t s) {
    prepare<<<c.rows(),256,0,s>>>(c);
    if (c.branches>1) clone_tail<<<dim3(target_count+1,c.rows()),256,0,s>>>(c);
    return cudaPeekAtLastError();
}
cudaError_t frontier_inputs(Cycle c,g4::Frontier plan,int d,cudaStream_t stream) {
    gather_parents<<<c.batch*plan.rows(d),256,0,stream>>>(c,plan,d);
    return cudaPeekAtLastError();
}
cudaError_t frontier_step(Cycle c,g4::Frontier plan,int d,cudaStream_t stream) {
    const bool ranked=c.greedy_only || c.g4.dp;
    if (!d && c.g4.thinking && ranked)
        lookup_span<<<c.batch,32,0,stream>>>(c);
    if (ranked && c.g4.hybrid && c.g4.min_gap==0 && plan.ranks[d]==1)
        install_single_rank<<<c.batch*plan.rows(d),32,0,stream>>>(c,plan,d);
    else install_level<<<1,32,0,stream>>>(c,plan,d);
    return cudaPeekAtLastError();
}
cudaError_t frontier_test(Cycle c,int d,cudaGraphConditionalHandle handle,cudaStream_t stream) {
    test_level<<<1,1,0,stream>>>(c,d,handle);
    return cudaPeekAtLastError();
}
cudaError_t frontier_finish(Cycle c,g4::Frontier plan,cudaStream_t stream) {
    finish_levels<<<c.batch,32,0,stream>>>(c,plan);
    return cudaPeekAtLastError();
}
cudaError_t g4_rank_proposal(Cycle c,g4::Schedule plan,int step,cudaStream_t s) {
    if (!c.g4.dp || !c.tree_active || !c.g4.overlay || step<0 || step>=plan.levels)
        return cudaErrorInvalidValue;
    g4_ranked<<<1,32,0,s>>>(c,plan,step);
    return cudaPeekAtLastError();
}
cudaError_t set_proposal(Cycle c,int step,cudaStream_t s) {
    if (step<0 || step>=c.sampled_depth()) return cudaErrorInvalidValue;
    if (c.g4.overlay && c.tree_active) g4_chain<<<1,32,0,s>>>(c,step);
    else if (c.tree.policy==HistoryPolicy::Switch8 && c.tree_active) span_proposal<<<1,1,0,s>>>(c,step);
    else if (c.tree.policy!=HistoryPolicy::Off) placement_proposal<<<1,64,0,s>>>(c,step);
    else proposal<<<1,64,0,s>>>(c,step);
    return cudaPeekAtLastError();
}
cudaError_t decide_round(Cycle c,cudaStream_t s) {
    if (c.tree.policy==HistoryPolicy::Switch8) {
        if (c.tree_active) switch_choose<true><<<1,1,0,s>>>(c);
        else switch_choose<false><<<1,64,0,s>>>(c);
    } else if (c.tree.policy!=HistoryPolicy::Off) placement_choose<<<1,64,0,s>>>(c);
    else choose<<<1,64,0,s>>>(c);
    if (c.tree_active || c.branches>1) {
        if (c.tree_active)
            commit_tree<<<dim3(target_count,c.batch,c.nodes()),64,0,s>>>(c);
        else commit_tail<<<dim3(target_count+1,c.batch),256,0,s>>>(c);
        commit_state<<<dim3(512,c.batch),256,0,s>>>(c);
    }
    gather_verified<<<dim3(c.batch,c.nodes()),256,0,s>>>(c);
    return cudaPeekAtLastError();
}
cudaError_t continue_round(Cycle c,cudaGraphConditionalHandle handle,cudaStream_t s) {
    if (c.tree.policy==HistoryPolicy::Switch8) switch_again<<<1,1,0,s>>>(c,handle);
    else again<<<1,1,0,s>>>(c,handle);
    return cudaPeekAtLastError();
}
} // namespace hbm5::native
