// Released DP topologies select deterministic top-ranked children at all
// temperatures (verified against independent target draws). Explicit chain
// mode retains stochastic q proposals for sibling rejection verification.
cudaError_t frontier_draws(Cycle c,g4::Frontier f,int d,Distribution q,cudaStream_t stream) {
    const int fan=f.rows(d),rows=c.batch*fan,ranks=std::max(3,int(f.ranks[d]));
    if (fan<1 || fan>7 || ranks>15 || !compact_size(q.columns) || !q.ids ||
        !c.work.scores || !c.work.siblings || !q.scores || !q.rows) return cudaErrorInvalidValue;
    Plan p{c.sampling(),q,{},c.work,Purpose::Draft,d,ranks};
    p.run.rejection_depth=1; // save top-1 in each q row before filtering
    dim3 grid(q.columns/tile,rows);
    const bool ranked=c.greedy_only || c.g4.dp;
    if (ranked && c.g4.hybrid && c.g4.min_gap==0 && f.ranks[d]==1) {
        // One child per expanded parent, no gap threshold or stochastic q.
        // Leave the final warp reduction to the level installation kernel.
        static_assert(wide_shortlist==32*tile);
        maxima<false><<<grid,threads,0,stream>>>(p);
    } else if (ranks==3) tree_ranks(p,rows,stream);
    else {
        maxima<true><<<grid,threads,0,stream>>>(p);
        finish_max<true><<<rows,threads,0,stream>>>(p);
        maxima<false><<<grid,threads,0,stream>>>(p);
        finish_max<false><<<rows,threads,0,stream>>>(p);
    }
    if (!ranked) {
        p.run.branches=fan;
        filter_logits(p,grid,rows,stream);
        accept<<<(rows+threads-1)/threads,threads,0,stream>>>(p,rows);
        categorical<<<dim3(rows,ranks),threads,0,stream>>>(p);
    }
    return cudaPeekAtLastError();
}

namespace {
// At attempt j the unnormalized residual is [p - alpha*q]+. After a
// rejection alpha increases by the surviving mass. This eliminates a
// mutable residual vector and preserves all off-shortlist probability.
__global__ void verify_siblings(Cycle c,const __grid_constant__ g4::Frontier f) {
    const int b=blockIdx.y,node=blockIdx.x,base=b*f.nodes,i=base+node;
    const int d=f.depth[node],tid=threadIdx.x;
    const Sequence& s=c.seq[c.slots[b]];
    if (s.temperature==0.f || f.slot[node]<0 || d>=c.g4.limit[b] ||
        c.target.position[i]<0 || c.target.ids[i]==s.eos) return;
    const int start=f.start[d];
    const int qrow=c.batch*start+b*(f.start[d+1]-start)+f.slot[node]-start;
    const int pos=c.target.position[i]+1;
    const auto* q=c.q.scores+size_t(qrow)*c.q.columns;
    const auto* p=c.p.scores+size_t(i)*vocabulary;
    auto& target=c.p.rows[i];
    const double scale=c.q.rows[qrow].total;
    double alpha=0.,mass=1.;
    __shared__ double partial[threads/32],local[threads],offset;
    __shared__ int selected;
    const int attempts=f.used;
    // The eighth row after a short chain is history only, or inactive.
    // A sampled secondary is a fresh iid draw from this parent's q.
    for (int j=node+1;j<attempts;++j) {
        if (c.tree.parent[base+j]!=node || c.target.position[base+j]<0 ||
            (c.g4.suffix[b]&(1u<<j))) continue;
        const int token=c.target.ids[base+j];
        const int col=draft_column(token,c.q.columns,c.q.inverse);
        if (!(mass>0.)) return;
        if (col<0 || col>=c.q.columns || c.q.ids[col]!=token || !(q[col]>0) || !(scale>0.)) {
            if (!tid) atomicOr(c.errors,ERR_SAMPLE);
            return;
        }
        const double proposal=q[col]/scale;
        const double remain=residual_mass(p[token]/target.total,alpha*proposal);
        if (accept_token(remain,mass*proposal,sample_u01(s.seed,pos,48+j,node,s.length))) {
            if (!tid) {
                target.draw=token;
                c.g4.picked[i]=j;
            }
            return;
        }
        double consumed=0.;
        for (int k=tid;k<c.q.columns;k+=threads) {
            if (!(q[k]>0)) continue;
            const double u=q[k]/scale;
            const double available=residual_mass(p[c.q.ids[k]]/target.total,alpha*u);
            consumed+=fmin(available,mass*u);
        }
        alpha+=mass;
        mass-=sum(consumed,partial);
    }
    // With no valid q edges keep the original full-vocabulary draw.
    if (alpha==0.) return;
    // Every lane owns a contiguous interval of the full target. A fresh
    // sampler domain keeps residual draws independent of the proposals.
    constexpr int count=vocabulary/threads;
    double total=0.;
    for (int token=tid*count;token<(tid+1)*count;++token) {
        if (!(p[token]>0)) continue;
        int col=draft_column(token,c.q.columns,c.q.inverse);
        total+=residual_mass(p[token]/target.total,col<0?0.:alpha*(q[col]/scale));
    }
    local[tid]=total;
    __syncthreads();
    if (!tid) {
        double value=0.;
        for (int k=0;k<threads;++k) value+=local[k];
        if (value>0.) {
            offset=sample_u01(s.seed,pos,64,node,s.length)*value;
            selected=interval(local,threads,offset);
            if (selected<0) atomicOr(c.errors,ERR_SAMPLE);
        } else {
            selected=-1;
        }
    }
    __syncthreads();
    if (selected<0 || tid!=selected) return;
    double u=offset;
    int last=-1;
    for (int token=tid*count;token<(tid+1)*count;++token) {
        if (!(p[token]>0)) continue;
        int col=draft_column(token,c.q.columns,c.q.inverse);
        const double rem=residual_mass(p[token]/target.total,col<0?0.:alpha*(q[col]/scale));
        if (rem>0.) {
            last=token;
            u-=rem;
            if (u<0.) break;
        }
    }
    if (last>=0) target.draw=last;
}
} // namespace
cudaError_t frontier_reject(Cycle c,g4::Frontier f,cudaStream_t stream) {
    if (!c.greedy_only && !c.g4.dp)
        verify_siblings<<<dim3(f.nodes,c.batch),threads,0,stream>>>(c,f);
    return cudaPeekAtLastError();
}
