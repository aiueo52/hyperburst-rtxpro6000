// Captured into the existing device-controlled WHILE, never replayed by
// the host. A level keeps one saved distribution and hidden per parent.
// The common stream covers all mandatory levels. A separate capture
// stream records IF bodies only and is released before instantiation.
void DecodeGraph::expand_levels(Network& net,Cycle c,Batch draft,
                                const g4::Frontier& f,cudaStream_t s) {
    auto emit=[&](int d,cudaStream_t stream) {
        const int fan=f.rows(d), rows=c.batch*fan, first=f.start[d]*c.batch;
        Distribution q{c.q.scores+size_t(first)*c.q.columns,c.q.rows+first,
                       c.q.columns,c.q.ids,c.q.inverse};
        BF* out=d ? c.g4.states+size_t(first)*width:c.draft.hidden;
        if (d) {
            check(frontier_inputs(c,f,d,stream),"gather draft parents");
            if (c.g4.overlay==2 || c.g4.overlay==4)
                net.lite(c.draft.ids,c.g4.packed_anchor,c.g4.z0,c.g4.parents,out,
                         rows,d,stream,c.g4.context,fan);
            else {
                draft.tokens=rows;
                draft.tree_stride=fan;
                draft.tree_ancestors=c.g4.mask;
                draft.tree_page_base=c.arena.page_count;
                net.mtp(draft,c.draft.ids,c.g4.parents,out,stream,{},nullptr,nullptr,c.g4.overlay?d:0,
                        c.batch==1 && (c.greedy_only || c.g4.dp) ? c.g4.use_think_step:nullptr);
            }
        }
        net.draft_logits(out,rows,q.scores,stream);
        check(frontier_draws(c,f,d,q,stream),"draw frontier proposals");
        check(frontier_step(c,f,d,stream),"install frontier proposals");
    };
    // Gap-zero greedy DP hybrid has no confidence exits. Fixed depth avoids an IF
    // graph and predicate kernel per level. The ordinary position/limit
    // masks still exclude rows beyond EOS or remaining request capacity.
    const bool ranked=c.greedy_only || c.g4.dp;
    const int mandatory=c.g4.thinking && ranked ? 2 : c.g4.hybrid && ranked && c.g4.min_gap==0 ? f.levels :
                        c.g4.min_depth ? c.g4.min_depth :
                        f.hybrid && c.g4.overlay==3 && c.g4.min_gap>0 ? 2:3;
    for (int d=0;d<f.levels;++d) {
        if (d<mandatory) {emit(d,s); continue;}
        cudaGraphConditionalHandle test{};
        check(cudaGraphConditionalHandleCreate(&test,graph_,0,cudaGraphCondAssignDefault),
              "initialize draft depth condition");
        check(frontier_test(c,d,test,s),"set draft depth condition");
        cudaStreamCaptureStatus status{};
        cudaGraph_t outer{};
        const cudaGraphNode_t* deps=nullptr;
        const cudaGraphEdgeData* edges=nullptr;
        size_t count=0;
        check(cudaStreamGetCaptureInfo(s,&status,nullptr,&outer,&deps,&edges,&count),
              "inspect current draft capture");
        if (status!=cudaStreamCaptureStatusActive || !outer || !count)
            throw std::logic_error("draft outside device loop");
        cudaGraphNodeParams gate{};
        gate.type=cudaGraphNodeTypeConditional;
        gate.conditional.handle=test;
        gate.conditional.type=cudaGraphCondTypeIf;
        gate.conditional.size=1;
        cudaGraphNode_t node{};
        check(cudaGraphAddNode(&node,outer,deps,edges,count,&gate),"add draft IF node");
        check(cudaStreamUpdateCaptureDependencies(s,&node,nullptr,1,cudaStreamSetCaptureDependencies),
              "join draft IF node");
        auto child=gate.conditional.phGraph_out[0];
        cudaStream_t branch=*draft_capture_;
        check(cudaStreamBeginCaptureToGraph(branch,child,nullptr,nullptr,0,
                                           cudaStreamCaptureModeThreadLocal),"begin draft IF");
        cudaGraph_t captured{};
        try {emit(d,branch);}
        catch (...) {cudaStreamEndCapture(branch,&captured); throw;}
        check(cudaStreamEndCapture(branch,&captured),"end draft IF");
        if (captured!=child) throw std::logic_error("wrong draft IF graph");
        draft_bodies_.push_back(child);
    }
    check(frontier_finish(c,f,s),"merge history continuations");
}
