#pragma once
#include "moe_schedule17.hpp"
#include <unordered_map>
#include <unordered_set>

namespace hbm5::native::branch17 {
inline constexpr bool weave=true;
inline bool enabled(const Network& net,const Cycle& c) {
    return c.batch==1 && c.branches==1 && !c.arena.forks &&
           (c.nodes()==4 || c.nodes()==8 || c.nodes()==16) && !net.weights().fast_moe;
}
inline void* scratch(const Cycle& c) {
    const auto start=uintptr_t(c.p.scores),end=uintptr_t(c.p.rows);
    const auto q=uintptr_t(c.q.rows);
    const size_t bytes=size_t(c.nodes())*vocabulary*sizeof(float);
    const auto need=hbm5_moe_workspace_bytes(c.nodes());
    // Builder stores the full target scores after all draft distributions.
    // Only scores, never Sample metadata or q, are dead before target_logits.
    ensure(c.p.columns==vocabulary && !c.p.ids && start && !(start&15) &&
           c.q.scores && q && uintptr_t(c.q.scores)<q && q<start && start<end &&
           bytes<=end-start && need>0 && need<=bytes,"target scratch lifetime");
    // Builder::take uses 16-byte granularity. Leave p.scores and its complete
    // span untouched. Only the borrowed subrange starts on a 256-byte boundary.
    const auto offset=(uintptr_t(0)-start)&uintptr_t(255);
    ensure(offset<bytes && need<=bytes-offset && !((start+offset)&255),
           "aligned target workspace does not fit");
    return c.p.scores+offset/sizeof(float);
}
struct Link {cudaGraphNode_t from,to;bool programmatic;};
inline std::vector<Link> links(cudaGraph_t graph) {
    size_t n=0;
    check(cudaGraphGetEdges(graph,nullptr,nullptr,nullptr,&n),"count c1 edges");
    ensure(n>0,"no graph edges");
    std::vector<cudaGraphNode_t> from(n),to(n);
    std::vector<cudaGraphEdgeData> info(n);
    check(cudaGraphGetEdges(graph,from.data(),to.data(),info.data(),&n),"read c1 edges");
    ensure(n==info.size(),"changed graph");
    std::vector<Link> result;
    result.reserve(n);
    for (size_t i=0;i<n;++i) {
        const auto& d=info[i];
        const bool p=d.type==cudaGraphDependencyTypeProgrammatic;
        ensure((p || d.type==cudaGraphDependencyTypeDefault) && !d.to_port &&
               d.from_port==(p?cudaGraphKernelNodePortLaunchCompletion:0),"unknown graph edge");
        result.push_back({from[i],to[i],p});
    }
    return result;
}
template<class Name>
void apply(cudaGraph_t graph,int rows,Name name,int repeated=0,std::string_view mixers={},int cap=0,bool ffn_entry=false,
                     unsigned early=0,unsigned early_bound=0,bool scaled=false) {
    const auto old=links(graph);
    size_t count=0;
    check(cudaGraphGetNodes(graph,nullptr,&count),"count c1 nodes");
    ensure(count==old.size()+1,"expected a serial capture");
    cudaGraphNode_t root{};
    size_t roots=1;
    check(cudaGraphGetRootNodes(graph,&root,&roots),"c1 root node");
    ensure(root && roots==1,"missing c1 root");
    std::unordered_map<cudaGraphNode_t,cudaGraphNode_t> next;
    for (auto e:old) ensure(next.emplace(e.from,e.to).second,"existing fork");
    std::vector<cudaGraphNode_t> order;
    std::unordered_map<cudaGraphNode_t,Index> index;
    std::vector<Node> nodes;
    for (cudaGraphNode_t k=root;k;) {
        ensure(index.emplace(k,order.size()).second,"graph cycle");
        order.push_back(k);
        cudaGraphNodeType kind;
        check(cudaGraphNodeGetType(k,&kind),"c1 node type");
        Node v{};
        if (kind==cudaGraphNodeTypeKernel) {
            v.symbol=name(k);
            CUDA_KERNEL_NODE_PARAMS a{};
            check(cuGraphKernelNodeGetParams(k,&a)==CUDA_SUCCESS?cudaSuccess:cudaErrorInvalidValue,
                  "c1 launch geometry");
            if (a.gridDimY==1 && a.gridDimZ==1 && a.blockDimY==1 && a.blockDimZ==1) {
                v.grid=a.gridDimX;
                v.block=a.blockDimX;
            }
        }
        v.copy=kind==cudaGraphNodeTypeMemcpy;
        v.event=kind==cudaGraphNodeTypeEventRecord;
        nodes.push_back(v);
        const auto found=next.find(k);
        k=found==next.end()?nullptr:found->second;
    }
    ensure(order.size()==count,"disconnected capture");
    auto describe=[&](const auto& all) {
        Edges edges;
        for (const auto& e:all)
            ensure(edges.emplace(Edge{index.at(e.from),index.at(e.to)},e.programmatic).second,
                   "duplicate graph edge");
        return edges;
    };
    const auto before=describe(old);
    const Plan plan=schedule(nodes,before,rows,repeated,mixers,cap,ffn_entry,early,early_bound,scaled);
    if (weave) {
        auto edit=[&](const Edges& edges,bool add) {
            std::vector<cudaGraphNode_t> a,b;
            std::vector<cudaGraphEdgeData> d(edges.size());
            for (const auto& [edge,pdl]:edges) {
                ensure(!pdl,"cannot modify PDL");
                a.push_back(order.at(edge.first));
                b.push_back(order.at(edge.second));
            }
            check(add ? cudaGraphAddDependencies(graph,a.data(),b.data(),d.data(),d.size())
                      : cudaGraphRemoveDependencies(graph,a.data(),b.data(),d.data(),d.size()),
                      add?"add c1 dependencies":"remove c1 dependencies");
        };
        edit(plan.add,true);
        edit(plan.drop,false);
    }
    ensure(describe(links(graph))==(weave ? plan.want:before),"c1 dependency readback");
}
} // namespace hbm5::native::branch17
