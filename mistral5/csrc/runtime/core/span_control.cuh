// The pending root is guaranteed to be the next emitted ID. A close
// marker belongs to the span it terminates, including at a round boundary.
__device__ __forceinline__ bool thinking_plan(Cycle c,int slot) {
    return c.g4.thinking && (c.greedy_only || c.g4.dp) &&
           (c.g4.thinking[slot] || c.seq[slot].pending==34);
}
__global__ void lookup_span(Cycle c) {
    const int b=blockIdx.x,slot=c.slots[b];
    const auto& s=c.seq[slot];
    const auto t=tree_rows(c,b,s);
    const int* h=c.tree.history+slot*c.tree.horizon;
    int best=0,pos=-1;
    if (s.remaining>1 && s.pending!=s.eos) {
        for (int end=t.length-1;end>=3 && end>best;end-=32) {
            int i=end-int(threadIdx.x);
            const int n=i>=3?g4::match_length(t,h,i):0;
            const int longest=__reduce_max_sync(0xffffffffu,n);
            if (longest>best) {
                best=longest;
                pos=__reduce_max_sync(0xffffffffu,n==best?i:-1);
            }
        }
    }
    if (!threadIdx.x) {
        c.g4.match[b]=pos;
        if (c.batch==1) *c.g4.use_think_step=thinking_plan(c,slot);
        if (s.remaining>0 && thinking_plan(c,slot))
            c.reports[b].think_plan|=uint16_t(1u<<c.reports[b].rounds);
    }
}
