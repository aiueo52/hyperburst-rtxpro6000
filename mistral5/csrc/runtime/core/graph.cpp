#include "span_tree.hpp"
#include "p8.hpp"
#include "graph.hpp"
#include "../../gdp/cluster_head.h"
#include <cstring>
#include <algorithm>
#include <cuda.h>
#include <type_traits>
#include <string_view>
#include "moe_graph17.hpp"

namespace hbm5::native {
namespace {
struct Builder {
    uint8_t* base=nullptr;
    size_t used=0;
    template<class T> T* take(size_t count) {
        T* value=base?reinterpret_cast<T*>(base+used):nullptr;
        used+=aligned(count*sizeof(T));
        return value;
    }
    TokenBatch tokens(int n) {
        return {take<int>(n),take<int>(n),take<int>(n),take<BF>(n*width)};
    }
    Distribution scores(int n,const int* shortlist_ids=nullptr,int columns=shortlist) {
        const int cols=shortlist_ids ? columns:vocabulary;
        return {take<float>(size_t(n)*cols),take<Sample>(n),cols,shortlist_ids};
    }
    Cycle bind(const Options& o,const CacheView& cache,const int* shortlist_ids) {
        int b=max_decoders(o),r=max_paths(o),t=max_target_rows(o);
        if (o.drafter_overlay<0 || o.drafter_overlay>4 ||
            (o.drafter_overlay && (o.tree_width!=1 || o.history_policy!=HistoryPolicy::Off)) ||
            (o.drafter_dp && (!o.drafter_overlay || !tree_slots(o))))
            throw std::invalid_argument("unsupported G4 graph mode");
        Cycle c{};
        c.g4.overlay=o.drafter_overlay;
        c.g4.dp=o.drafter_dp;
        c.g4.hybrid=o.drafter_hybrid;
        if (o.span_hybrid) {
            c.g4.thinking=take<int>(o.capacity);
            c.g4.think_gap=o.draft_think_gap;
            c.g4.use_think_step=take<uint8_t>(o.capacity);
            c.g4.match=take<int>(tree_slots(o));
        }
        c.g4.nodes=tree_extent(o);
        c.g4.linear6=o.spec_mode=="linear6";
        c.g4.extended=extended_verifier(o);
        c.g4.min_gap=o.draft_min_gap;
        c.g4.min_depth=o.draft_min_depth;
        // The second word is a turn limit only when batch == 1. The
        // minimum allocation remains within the original alignment block.
        c.slots=take<int>(std::max(2,b));
        c.errors=cache.errors;
        c.batch=b;
        c.branches=o.tree_width;
        c.rounds=o.rounds;
        c.seq=take<Sequence>(o.capacity);
        c.reports=take<Report>(b);
        c.decisions=take<Decision>(b);
        c.hidden=take<BF>(o.capacity*width);
        const int draft_capacity=std::max(draft_rows(o),o.capacity);
        c.draft=tokens(draft_capacity);
        if (c.g4.overlay==4) {
            c.g4.ring=take<BF>(size_t(cache.slots)*32*1024);
            c.g4.context=take<BF>(o.capacity*width);
            c.g4.committed=take<int>(t);
        }
        if (c.g4.overlay==2 || c.g4.overlay==4) {
            c.g4.anchor=take<BF>(o.capacity*width);
            c.g4.packed_anchor=take<BF>(draft_capacity*width);
        }
        if (c.g4.dp || c.g4.overlay==2 || c.g4.overlay==4) c.g4.z0=take<BF>(draft_capacity*width);
        if (c.g4.extended) {
            c.g4.suffix=take<uint16_t>(tree_slots(o));
            c.g4.limit=take<int>(tree_slots(o));
            c.g4.picked=take<int>(t);
            c.g4.mask=take<uint8_t>(2*draft_capacity);
            c.g4.states=take<BF>(t*width);
            c.g4.parents=take<BF>(draft_capacity*width);
        }
        c.target=tokens(t);
        c.refresh=tokens(std::max(verify*b,c.g4.nodes*tree_slots(o)));
        c.tail=take<int>(b);
        if (tree_slots(o) && o.history_policy==HistoryPolicy::Off) {
            int active=tree_slots(o),n=active*c.g4.nodes;
            int gaps=c.g4.overlay ? g4_steps:max_draft;
            int horizon=std::min(max_length,o.page_count*page);
            c.tree={take<int8_t>(n),take<uint8_t>(n*(c.g4.nodes==16?2:1)),take<uint8_t>(active),
                    take<int>(active*max_draft*2),take<float>(active*gaps),
                    take<int>(o.capacity*horizon),take<int>(o.capacity*ngram_entries),horizon};
        }
        if (o.history_policy!=HistoryPolicy::Off) {
            c.tree.horizon=std::min(max_length,o.page_count*page);
            c.tree.policy=o.history_policy;
            c.tree.history=take<int>(o.capacity*c.tree.horizon);
            c.tree.index=take<int>(o.capacity*placement::entries);
            c.tree.suffix=take<uint8_t>(std::max(b,o.capacity));
            if (o.history_policy==HistoryPolicy::Switch8) {
                c.tree.parent=take<int8_t>(tree_nodes);
                c.tree.ancestors=take<uint8_t>(tree_nodes);
            }
        }
        c.read=take<int>(r);
        c.write=take<int>(t);
        c.start=take<int>(r);
        int* forks=o.tree_width>1?take<int>(r*page_columns):nullptr;
        c.arena={cache.table,forks,o.page_count,cache.pages,o.capacity,
                 cache.kv[0],cache.state,cache.history};
        const int ranks=std::max(r,c.g4.extended ? 15*draft_capacity:3*tree_slots(o));
        c.work={take<Pick>(std::max(t*sample_tiles,c.g4.extended?15*draft_capacity*32:0)),take<double>(t*sample_tiles),take<int>(ranks),
                take<float>(ranks),take<CompactItem>(size_t(t)*compact_cap),take<CompactRow>(t)};
        c.q=scores(draft_distributions(o),shortlist_ids,draft_columns(c.g4.overlay));
        c.p=scores(t);
        if (o.trace_verification) {
            if (o.capacity!=1 || o.tree_width!=1 || (tree_slots(o) && o.history_policy!=HistoryPolicy::Switch8))
                throw std::invalid_argument("verification capture requires one linear or history client");
            c.verification=take<int>(max_rounds*(o.history_policy==HistoryPolicy::Switch8?switch_fields:o.history_policy!=HistoryPolicy::Off?placement_fields:verify_fields));
        }
        return c;
    }
};
static_assert(std::is_same_v<cudaGraphNode_t,CUgraphNode>);
void driver_check(CUresult rc,const char* where) {
    if (rc==CUDA_SUCCESS) return;
    const char *name=nullptr,*detail=nullptr;
    std::string message=std::string(where)+" failed ("+std::to_string(int(rc))+")";
    if (cuGetErrorName(rc,&name)==CUDA_SUCCESS && name) message+=" "+std::string(name);
    if (cuGetErrorString(rc,&detail)==CUDA_SUCCESS && detail) message+=": "+std::string(detail);
    throw std::runtime_error(message);
}
std::string_view name(cudaGraphNode_t node) {
    cudaGraphNodeType type;
    check(cudaGraphNodeGetType(node,&type),"captured node type");
    if (type!=cudaGraphNodeTypeKernel) return {};
    // Driver-launched kernels (including cuBLAS) need not have a registered
    // runtime host stub. Both APIs use the same opaque graph node handle.
    CUDA_KERNEL_NODE_PARAMS params{};
    driver_check(cuGraphKernelNodeGetParams(node,&params),"cuGraphKernelNodeGetParams");
    const char* symbol=nullptr;
    if (params.func) driver_check(cuFuncGetName(&symbol,params.func),"cuFuncGetName");
    else if (params.kern) driver_check(cuKernelGetName(&symbol,params.kern),"cuKernelGetName");
    else throw std::runtime_error("captured CUDA kernel has no function or library kernel");
    if (!symbol || !*symbol) throw std::runtime_error("unnamed CUDA graph kernel");
    return symbol;
}
struct FirstArg { const void* ptr; size_t bytes; };
FirstArg first_argument(const CUDA_KERNEL_NODE_PARAMS& p) {
    size_t offset=0,size=0;
    driver_check(p.func ? cuFuncGetParamInfo(p.func,0,&offset,&size) :
                          cuKernelGetParamInfo(p.kern,0,&offset,&size),"GDP kernel first parameter");
    if (p.kernelParams && p.kernelParams[0]) return {p.kernelParams[0],size};
    if (p.extra) {
        const uint8_t* buf=nullptr;
        size_t bytes=0;
        for (auto it=p.extra;*it!=CU_LAUNCH_PARAM_END;it+=2) {
            if (*it==CU_LAUNCH_PARAM_BUFFER_POINTER) buf=static_cast<const uint8_t*>(it[1]);
            if (*it==CU_LAUNCH_PARAM_BUFFER_SIZE && it[1]) std::memcpy(&bytes,it[1],sizeof(bytes));
        }
        if (buf && offset<=bytes && size<=bytes-offset) return {buf+offset,size};
    }
    throw std::logic_error("missing GDP kernel argument");
}
void check_cluster_pair(cudaGraphNode_t from,cudaGraphNode_t node,gdp::ClusterHead shape) {
    CUDA_KERNEL_NODE_PARAMS p{},q{};
    driver_check(cuGraphKernelNodeGetParams(node,&p),"GDP cluster parameters");
    driver_check(cuGraphKernelNodeGetParams(from,&q),"GDP producer parameters");
    CUkernelNodeAttrValue v{};
    driver_check(cuGraphKernelNodeGetAttribute(node,CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION,&v),
                 "GDP cluster dimensions");
    const auto dst=first_argument(p),src=first_argument(q);
    Hbm5GdpArgs a{};
    if (dst.bytes!=sizeof(a)) throw std::logic_error("invalid GDP cluster argument size");
    std::memcpy(&a,dst.ptr,sizeof(a));
    if (p.gridDimY!=1 || p.gridDimZ!=1 || p.blockDimY!=1 || p.blockDimZ!=1 ||
        v.clusterDim.y!=1 || v.clusterDim.z!=1 ||
        !gdp::cluster_shape(shape,a,p.gridDimX,p.blockDimX,v.clusterDim.x) ||
        !gdp::cluster_input(src.ptr,src.bytes,a))
        throw std::logic_error("unpaired GDP cluster input or launch");
}
void bind_window(cudaGraphNode_t node,const cudaAccessPolicyWindow& w) {
    CUkernelNodeAttrValue requested{},observed{};
    auto& a=requested.accessPolicyWindow;
    a={w.base_ptr,w.num_bytes,w.hitRatio,static_cast<CUaccessProperty>(w.hitProp),
       static_cast<CUaccessProperty>(w.missProp)};
    constexpr auto attr=CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW;
    driver_check(cuGraphKernelNodeSetAttribute(node,attr,&requested),"cuGraphKernelNodeSetAttribute L2");
    driver_check(cuGraphKernelNodeGetAttribute(node,attr,&observed),"cuGraphKernelNodeGetAttribute L2");
    const auto& b=observed.accessPolicyWindow;
    if (a.base_ptr!=b.base_ptr || a.num_bytes!=b.num_bytes || a.hitRatio!=b.hitRatio ||
        a.hitProp!=b.hitProp || a.missProp!=b.missProp)
        throw std::runtime_error("captured graph L2 window readback mismatch");
}
} // namespace

LoopStorage::LoopStorage(const Options& o,const CacheView& cache,const int32_t* shortlist_ids) {
    Builder plan;
    plan.bind(o,cache,shortlist_ids);
    buffer=DeviceBuffer(plan.used);
    Builder actual{buffer.data()};
    view=actual.bind(o,cache,shortlist_ids);
    if (actual.used!=buffer.size()) throw std::logic_error("loop storage mismatch");
}

void DecodeGraph::configure(cudaGraph_t body,const Persist& l2,const Weights& weights) {
    auto bind=[&](cudaGraphNode_t node,std::string_view symbol) {
        auto window=l2.window;
        if (draft_head_) {
            if (symbol.find("draft_mx8_tiled")!=symbol.npos) {
                window.base_ptr=draft_head_;
                window.num_bytes=draft_hint_bytes;
                window.hitRatio=1.f;
                ++draft_hint_nodes;
            } else window.hitRatio=non_head_ratio;
        }
        // The expert table is argument zero for both routed projections.
        // Divide the reservation between distinct tail layers. Address hints
        // refer to packed weights, not the device array of pointers.
        if (loop_hint_bytes && (symbol.find("marked_input")!=symbol.npos ||
            symbol.find("eight_bitmap")!=symbol.npos || symbol.find("paired_slab")!=symbol.npos ||
            symbol.find("routed_w1")!=symbol.npos || symbol.find("routed_many")!=symbol.npos ||
            symbol.find("routed_small")!=symbol.npos)) {
            CUDA_KERNEL_NODE_PARAMS params{};
            driver_check(cuGraphKernelNodeGetParams(node,&params),"routed expert parameters");
            auto arg=first_argument(params);
            const Hbm5Expert* key{};
            if (arg.bytes==sizeof(key)) {
                std::memcpy(&key,arg.ptr,sizeof(key));
                auto it=tail_windows_.find(key);
                if (it!=tail_windows_.end()) {
                    window.base_ptr=it->second;
                    window.num_bytes=loop_hint_bytes/tail_windows_.size();
                    window.hitRatio=1.f;
                }
            }
        }
        bind_window(node,window);
    };
    std::array<int,gdp_layers> seen{},replayed{};
    check(cudaGraphGetNodes(body,nullptr,&nodes),"count graph nodes");
    if (nodes==0) throw std::runtime_error("empty graph body");
    std::vector<cudaGraphNode_t> list(nodes);
    check(cudaGraphGetNodes(body,list.data(),&nodes),"inspect graph nodes");
    for (size_t i=0;i<nodes;++i) {
        auto node=list[i];
        std::string_view symbol;
        try {
            symbol=name(node);
            if (symbol.empty()) continue;
            bind(node,symbol);
        } catch (const std::exception& e) {
            throw std::runtime_error("graph node "+std::to_string(i)+"/"+std::to_string(nodes)+
                                     " "+std::string(symbol)+": "+e.what());
        }
        ++window_nodes;
        if (symbol.find("cublas")!=symbol.npos || symbol.find("cuBLAS")!=symbol.npos)
            throw std::runtime_error("cuBLAS in native decode graph");
        const auto cluster=gdp::cluster_symbol(symbol);
        if (cluster==gdp::ClusterHead::none && symbol.find("3gdp6decodeE11Hbm5GdpArgs")==symbol.npos &&
            symbol.find("3gdp11decode_treeE11Hbm5GdpArgs")==symbol.npos) continue;
        // The packing kernel is the only producer. Its launch-completion
        // edge lets GDP load state before acquiring both packed matrices.
        size_t count=0;
        check(cudaGraphNodeGetDependencies(node,nullptr,nullptr,&count),"GDP predecessor count");
        if (count!=1) throw std::logic_error("expected one GDP predecessor");
        cudaGraphNode_t from{};
        cudaGraphEdgeData before{};
        check(cudaGraphNodeGetDependencies(node,&from,&before,&count),"GDP predecessor");
        auto previous=name(from);
        if (count!=1 || previous.find("gdp_fused_in_proj_pack")==previous.npos ||
            before.type!=cudaGraphDependencyTypeDefault)
            throw std::logic_error("GDP dependency must be the fused input projection");
        if (previous.find("gdp_fused_in_proj_pack_single")!=previous.npos) {
            CUDA_KERNEL_NODE_PARAMS p{};
            driver_check(cuGraphKernelNodeGetParams(from,&p),"GDP single projection parameters");
            const auto src=first_argument(p);
            Hbm5Fp8W arg{};
            if (!gdp::single_producer(src.ptr,src.bytes,target_rows_,arg))
                throw std::logic_error("invalid one-pass GDP graph producer");
            auto found=std::find_if(split_operands_.begin(),split_operands_.end(),[&](Hbm5Fp8W w) {
                return w.data==arg.data && w.scale==arg.scale;
            });
            if(found==split_operands_.end()) {
                for(auto& b:weights.blocks) if(b.layer.mixer=='M' && b.gdp.wo_lanes &&
                        arg.data==b.gdp.wo_lanes && reinterpret_cast<const uint8_t*>(arg.scale)==arg.data+3072*HBM5_GDP_PROJECTED) {
                    if(b.layer.index<weights.loop_start)throw std::logic_error("unexpected replay operand");
                    ++replayed[b.layer.cache];
                    found=split_operands_.begin()+b.layer.cache;
                    break;
                }
            }
            if (found==split_operands_.end() || seen[found-split_operands_.begin()]>=1+(repeat_gdp_>0))
                throw std::logic_error("unexpected or repeated GDP WQ in graph");
            ++seen[found-split_operands_.begin()];
            ++split_nodes;
        }
        if (cluster!=gdp::ClusterHead::none) check_cluster_pair(from,node,cluster);
        check(cudaGraphRemoveDependencies(body,&from,&node,&before,1),"replace serial GDP edge");
        cudaGraphEdgeData edge{};
        edge.from_port=cudaGraphKernelNodePortLaunchCompletion;
        edge.type=cudaGraphDependencyTypeProgrammatic;
        check(cudaGraphAddDependencies(body,&from,&node,&edge,1),"add graph PDL edge");
        cudaGraphNode_t confirmed{};
        cudaGraphEdgeData actual{};
        check(cudaGraphNodeGetDependencies(node,&confirmed,&actual,&count),"read back PDL edge");
        if (count!=1 || confirmed!=from || actual.type!=edge.type ||
            actual.from_port!=edge.from_port || actual.to_port!=edge.to_port)
            throw std::runtime_error("graph PDL verification failed");
        ++pdl_edges;
    }
    for(auto& b:weights.blocks)if(b.layer.mixer=='M' && replayed[b.layer.cache]!=int(bool(b.gdp.wo_lanes)))
        throw std::logic_error("GDP replay plane coverage");
    for (int i=0;i<gdp_layers;++i)
        if (seen[i]!=int(bool(split_operands_[i].data))*(1+(i>=gdp_layers-repeat_gdp_)))
            throw std::logic_error("missing GDP WQ graph operand");
    for (auto child:draft_bodies_) {
        size_t count=0;
        check(cudaGraphGetNodes(child,nullptr,&count),"count conditional draft nodes");
        if (!count) throw std::logic_error("empty draft branch");
        std::vector<cudaGraphNode_t> branch(count);
        check(cudaGraphGetNodes(child,branch.data(),&count),"inspect conditional draft");
        nodes+=count;
        for (auto node:branch) {
            auto symbol=name(node);
            if (symbol.empty()) continue;
            if (symbol.find("cublas")!=symbol.npos || symbol.find("cuBLAS")!=symbol.npos)
                throw std::runtime_error("cuBLAS in conditional draft");
            bind(node,symbol);
            ++window_nodes;
        }
    }
    if (pdl_edges!=size_t(gdp_layers+repeat_gdp_) || window_nodes<pdl_edges)
        throw std::runtime_error("incomplete GDP graph dependency coverage");
}

#include "frontier_graph.inc"

void DecodeGraph::populate(Network& net,Cycle c,int context,cudaGraphConditionalHandle condition,
                           cudaStream_t s) {
    const int paths=c.rows(),nodes=c.nodes();
    const int* table=c.arena.forks;
    Batch draft{paths,paths,context,c.draft.seq,c.draft.position,nullptr,nullptr,nullptr,
                nullptr,false,table,table?paths:0};
    Batch target{nodes*paths,paths,context,c.target.seq,c.target.position,c.read,c.write,
                 c.start,nullptr,false,table,table?paths:0,true,
                 c.tree_active?c.tree.parent:nullptr,c.tree_active?c.tree.ancestors:nullptr,
                 c.tree_active?c.arena.page_count:0};
    Batch refresh{nodes*c.batch,c.batch,context,c.refresh.seq,c.refresh.position,
                  nullptr,nullptr,nullptr,nullptr,false};
    if (c.g4.ring) net.lite_anchor(c.slots,c.seq,c.g4.ring,c.g4.context,c.batch,s);
    const bool extended=c.tree_active && c.g4.extended;
    g4::Frontier level{};
    if (extended) {
        const auto& v=net.weights().overlay;
        // A positive-gap depth-three DP hybrid uses its spare slots
        // for low-margin alternatives and committed history on early exit.
        const bool ranked_dp=c.greedy_only || c.g4.dp;
        const bool burst=ranked_dp && nodes==8 && c.g4.hybrid && !c.g4.thinking &&
                         c.g4.min_depth==3 && c.g4.min_gap>0;
        level=g4::frontier(nodes,c.g4.overlay,c.g4.dp && !burst,c.g4.linear6,v.nodes,v.wide);
        c.g4.primary=level.primary;
        if (c.g4.thinking && ranked_dp) g4::span_plan(level,c.g4.min_depth==4);
        if (c.g4.thinking && ranked_dp && nodes==8 && c.g4.min_gap>0)
            level.think_gap=c.g4.think_gap;
        if (nodes==wide_nodes) target.tree_stride=nodes;
    }
    const bool ranked=!extended && c.tree_active && c.g4.dp;
    g4::Schedule topology{};
    if (ranked) {
        topology=g4::schedule(net.weights().overlay.nodes,c.g4.overlay);
        c.g4.primary=topology.levels;
        draft.tokens=2*c.batch;
        if (c.g4.overlay==1) {
            draft.tree_ancestors=c.g4.mask;
            draft.tree_page_base=c.arena.page_count;
        }
    }
    check(begin_round(c,s),"prepare MTP round");
    if (extended) {
        expand_levels(net,c,draft,level,s);
    } else {
    const int steps=ranked ? topology.levels:c.sampled_depth();
    for (int d=0;d<steps;++d) {
        // A ranked tree consumes all children of the selected parent,
        // then reuses the logits workspace. Sampled q rows survive through
        // target verification for the exact rejection and residual law.
        auto q=ranked ? c.q:c.draft_step(d);
        const int rows=d && ranked ? draft.tokens:paths;
        if (d) {
            const BF* parent=ranked && d==1 ? c.g4.z0:c.draft.hidden;
            if (c.g4.overlay==2 || c.g4.overlay==4)
                net.lite(c.draft.ids,c.g4.packed_anchor,c.g4.z0,parent,c.draft.hidden,rows,d,s,c.g4.context);
            else
                net.mtp(draft,c.draft.ids,parent,c.draft.hidden,s,{},nullptr,nullptr,
                        c.g4.overlay ? d:0);
        }
        net.draft_logits(c.draft.hidden,rows,q.scores,s);
        if (ranked) {
            check(rank_tree_draft(c.sampling(),q,c.work,rows,s),"rank G4 siblings");
            check(g4_rank_proposal(c,topology,d,s),"install G4 rank tree");
        } else {
            check(sample_distributions(c.sampling(),q,c.work,Purpose::Draft,d,{},s),"draft distribution");
            check(set_proposal(c,d,s),"install proposal");
        }
    }
    }
    if (branch17::enabled(net,c)) target.routed_workspace=branch17::scratch(c);
    net.target(target,c.target.ids,c.target.hidden,s);
    net.target_logits(c.target.hidden,nodes*paths,c.p.scores,c.sampling(),nodes,s);
    check(sample_distributions(c.sampling(),c.p,c.work,Purpose::Target,0,c.q,s),"target rejection");
    if (extended) check(frontier_reject(c,level,s),"ranked sibling rejection");
    check(decide_round(c,s),"commit verified prefix");
    if (c.g4.ring)
        net.remember(c.g4.committed,c.refresh.hidden,c.refresh.seq,c.refresh.position,
                     c.g4.ring,nodes*c.batch,s);
    net.mtp(refresh,c.refresh.ids,c.refresh.hidden,c.draft.hidden,s,{},nullptr,c.tail,0,c.batch==1 && (c.greedy_only || c.g4.dp) ? c.g4.use_think_step:nullptr);
    check(save_draft(c,c.slots,c.batch,s),"retain next depth-zero proposals");
    check(continue_round(c,condition,s),"set graph loop condition");
}

DecodeGraph::DecodeGraph(Network& net,Cycle c,int context,const Persist& persist,cudaStream_t s) {
    if (!net.extended_decode()) throw std::logic_error("CUDA graph requires the native decode kernels");
    target_rows_=c.nodes()*c.rows();
    const auto& weights=net.weights();
    repeat_gdp_=weights.repeat_gdp;
    std::string repeated_mixers;
    for (const auto& block:weights.blocks) {
        if (block.layer.ffn!='E' || block.layer.index+1<weights.loop_start) continue;
        tail_windows_.emplace(block.moe.tiled.experts,weights.tail_moe.at(repeated_mixers.size()));
        repeated_mixers+=block.layer.mixer=='M'?'G':'D';
    }
    if (!tail_windows_.empty() && branch17::enabled(net,c))
        loop_hint_bytes=std::min({persist.reserved(),persist.window.num_bytes,size_t(80)*MiB});
    // D8 uses 192 MiB (96 MiB with draft_fp4) plus scales. Its leading rows are
    // read at every depth. Only single-request D8 tree graphs use this
    // alternative L2 policy. Keep prompt and other graphs unchanged.
    if (c.g4.overlay==3 && c.tree_active && c.g4.extended && c.rows()==1) {
        const auto& w=net.weights();
        const auto& head=w.vocabulary_head;
        const auto addr=uintptr_t(head.draft.data),base=uintptr_t(w.packed.data());
        constexpr size_t plane=size_t(wide_shortlist)*width;
        if (head.columns!=wide_shortlist || addr<base || w.packed.size()<plane ||
            addr-base>w.packed.size()-plane || addr+plane!=uintptr_t(head.draft.scale))
            throw std::logic_error("invalid D8 draft head plane");
        draft_head_=const_cast<uint8_t*>(head.draft.data);
        draft_hint_bytes=std::min({persist.reserved(),persist.window.num_bytes,size_t(80)*MiB});
        non_head_ratio=std::min(persist.window.hitRatio,
            float(persist.reserved()-draft_hint_bytes)/float(persist.window.num_bytes));
    }
    for (const auto& block:net.weights().blocks) if (block.layer.mixer=='M') {
        const int i=block.layer.cache;
        if (i>=gdp_layers-weights.decode_planes) {
            if (!block.gdp.qkv_fp8.data || !block.gdp.qkv_fp8.scale || block.gdp.packet)
                throw std::logic_error("missing one-pass GDP plane");
            split_operands_[i]=block.gdp.qkv_fp8;
        }
    }
    if (c.tree_active && c.g4.extended) draft_capture_=std::make_unique<Stream>();
    check(cudaGraphCreate(&graph_,0),"create decode graph");
    bool capturing=false;
    try {
        cudaGraphConditionalHandle condition{};
        check(cudaGraphConditionalHandleCreate(&condition,graph_,1,cudaGraphCondAssignDefault),
              "initialize device-controlled while loop");
        cudaGraphNodeParams params{};
        params.type=cudaGraphNodeTypeConditional;
        params.conditional.handle=condition;
        params.conditional.type=cudaGraphCondTypeWhile;
        params.conditional.size=1;
        cudaGraphNode_t node{};
        check(cudaGraphAddNode(&node,graph_,nullptr,nullptr,0,&params),"add device while node");
        auto body=params.conditional.phGraph_out[0];
        check(cudaStreamBeginCaptureToGraph(s,body,nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal),
              "begin speculative capture");
        capturing=true;
        populate(net,c,context,condition,s);
        cudaGraph_t captured{};
        auto rc=cudaStreamEndCapture(s,&captured);
        capturing=false;
        check(rc,"end speculative capture");
        if (captured!=body) throw std::runtime_error("unexpected graph body");
        draft_capture_.reset();
        configure(body,persist,weights);
        if (draft_head_ && !draft_hint_nodes) throw std::logic_error("missing D8 head window");
        if (split_nodes!=size_t(weights.decode_planes+std::min(weights.decode_planes,repeat_gdp_)))
            throw std::logic_error("GDP graph operand count mismatch");
        // The shared branch rewrite requires an immediately preceding mixer.
        const bool mixer_start=weights.loop_start==72 || pattern[weights.loop_start]=='M' ||
                               pattern[weights.loop_start]=='*';
        if (branch17::enabled(net,c) && (!weights.loop.scale || weights.loop_start==64)) {
            const bool first_ffn=!mixer_start && pattern[weights.loop_start]=='E';
            if (first_ffn) repeated_mixers.erase(0,1);
            const int bound=weights.root_limit+(c.nodes()-1)*weights.spec_limit;
            branch17::apply(body,c.nodes(),name,repeat_gdp_,repeated_mixers,bound,first_ffn,
                            weights.early_layers,10+(c.nodes()-1)*weights.early_spec,bool(weights.loop.scale));
        }
        // Extra PDL edges run only on the split MX decode path. Upgrade
        // complete, verified pairs after the routed/shared fork rewrite.
        if(weights.decode_planes>1 && target_rows_<=16) {
            const auto edges=branch17::links(body);
            int pairs=0;
            for(auto e:edges) {
                if(e.programmatic)continue;
                auto f=name(e.from),t=name(e.to);
                auto has=[](std::string_view s,const char* token){return s.find(token)!=s.npos;};
                if((has(f,"prepare_input") && has(t,"gdp_fused_in_proj_pack_single_fine")) ||
                   (has(f,"prepare_output") && has(t,"gdp_wo_wide_write_single"))) ++pairs;
                else if(!(has(f,"completed_output") && has(t,"fine32") && has(t,"prepare_input")) &&
                        !(has(f,"gdp_wo_wide_write_single_oct") && has(t,"gdp_wo_wide_write_norm")))continue;
                cudaGraphEdgeData data{};
                check(cudaGraphRemoveDependencies(body,&e.from,&e.to,&data,1),"remove split edge");
                data.type=cudaGraphDependencyTypeProgrammatic;
                data.from_port=cudaGraphKernelNodePortLaunchCompletion;
                check(cudaGraphAddDependencies(body,&e.from,&e.to,&data,1),"enable split PDL");
                size_t n=1;
                cudaGraphNode_t readback{};
                cudaGraphEdgeData seen{};
                check(cudaGraphNodeGetDependencies(e.to,&readback,&seen,&n),"verify split PDL");
                if(n!=1 || readback!=e.from || seen.type!=data.type || seen.from_port!=data.from_port)
                    throw std::logic_error("bad split PDL edge");
            }
            if(pairs!=2*int(split_nodes))throw std::logic_error("partial split coverage");
        }
        check(cudaGraphInstantiate(&exec_,graph_,0),"instantiate device loop");
    } catch (...) {
        if (capturing) {cudaGraph_t abandoned{}; cudaStreamEndCapture(s,&abandoned);}
        if (exec_) cudaGraphExecDestroy(exec_);
        cudaGraphDestroy(graph_);
        throw;
    }
}
DecodeGraph::~DecodeGraph() {
    if (exec_) cudaGraphExecDestroy(exec_);
    if (graph_) cudaGraphDestroy(graph_);
}
void DecodeGraph::launch(cudaStream_t stream) {
    check(cudaGraphLaunch(exec_,stream),"launch device speculative loop");
}
void Graphs::run(Network& network,Cycle c,int context,const Persist& persist,cudaStream_t s) {
    auto key=std::make_tuple(c.batch,context,c.tree_active,c.greedy_only,c.g4.overlay,c.g4.dp);
    auto it=cache_.find(key);
    if (it==cache_.end()) {
        if (cache_.size()>=8) {
            auto lru=std::min_element(cache_.begin(),cache_.end(),[](const auto& a,const auto& b){
                return a.second->last_launch<b.second->last_launch;
            });
            cache_.erase(lru);
        }
        auto graph=std::make_unique<DecodeGraph>(network,c,context,persist,s);
        ++captures;
        loop_hint_bytes=std::max(loop_hint_bytes,graph->loop_hint_bytes);
        nodes+=graph->nodes;
        pdl_edges+=graph->pdl_edges;
        window_nodes+=graph->window_nodes;
        if (graph->draft_hint_nodes) {
            draft_hint_bytes=graph->draft_hint_bytes;
            draft_hint_nodes+=graph->draft_hint_nodes;
            non_head_ratio=graph->non_head_ratio;
        }
        split_nodes+=graph->split_nodes;
        it=cache_.emplace(key,std::move(graph)).first;
    }
    it->second->launch(s);
    last_split_nodes=int(it->second->split_nodes);
    it->second->last_launch=++launches;
}
} // namespace hbm5::native
