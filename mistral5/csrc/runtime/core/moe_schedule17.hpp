#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hbm5::native::branch17 {
using Index=std::size_t;
struct Node {
    std::string_view symbol;
    unsigned grid{},block{};
    bool event{},copy{};
    bool has(std::string_view piece) const {
        return !event && symbol.find(piece)!=std::string_view::npos;
    }
};
using Edge=std::pair<Index,Index>;
// true only for a GDP producer -> state launch-completion dependency.
using Edges=std::map<Edge,bool>;
struct Fork {
    Index start, ready, gate, norm, shared, join;
    bool gdp;
};
struct Plan {
    std::vector<Fork> fork;
    Edges add,drop,want;
};
inline void ensure(bool ok,const char* msg) {
    if (!ok) throw std::logic_error(std::string("c1 graph: ")+msg);
}
inline Plan schedule(const std::vector<Node>& node,const Edges& original,int rows,int repeated=0,std::string_view mixers={},int cap=0,bool ffn_entry=false,
                     unsigned early=0,unsigned early_bound=0,bool scaled=false) {
    const unsigned late_bound=cap ? cap : rows*10;
    ensure(early<=28 && (!early || (early_bound>=unsigned(3*rows) &&
           early_bound<=unsigned(10*rows))),"early routed launch bound");
    ensure(late_bound>=unsigned(3*rows) && late_bound<=unsigned(10*rows),"routed launch bound");
    ensure(rows==4 || rows==8 || rows==16,"unexpected verification width");
    const unsigned panels=rows==16?2:1;
    const unsigned chunk=rows==8?2:rows==4?4:8;
    const unsigned panel=rows==4?4:8;
    ensure(node.size()>32 && original.size()+1==node.size(),"expected a single queue");
    int programmatic=0;
    for (auto [link,pdl]:original) {
        const auto [a,b]=link;
        ensure(b==a+1 && b<node.size(),"input order");
        if (pdl) {
            ensure(node[a].has("gdp_fused_in_proj_pack") && node[b].has("11Hbm5GdpArgs"),
                   "unknown programmatic dependency");
            ++programmatic;
        }
    }
    ensure(programmatic==32+repeated,"GDP coverage");
    Plan p{};
    p.want=original;
    const auto add=[&](Index a,Index b) {
        ensure(a<b && !p.want.count({a,b}),"invalid fork edge");
        p.add.emplace(Edge{a,b},false);
        p.want.emplace(Edge{a,b},false);
    };
    const auto drop=[&](Index a,Index b) {
        ensure(a+1==b && p.want.count({a,b}) && !p.want.at({a,b}),"unsafe edge removal");
        p.drop.emplace(Edge{a,b},false);
        p.want.erase({a,b});
    };
    const auto match=[&](Index i,std::string_view op,unsigned grid,unsigned block) {
        ensure(i<node.size() && node[i].has(op) && node[i].grid==grid &&
               node[i].block==block,"unexpected target MoE schedule");
    };
    // The expected order is a property of the 72-layer architecture. Refuse
    // any unrecognized producer, changed launch width or missing MoE block.
    std::string expected="DGGDGGGDGGGDGGGDGGGDGGGDGGDG";
    expected+=mixers;
    // At an FFN boundary, pass one inserts a residual/shortcut save
    // between the mixer and router. Pass two restores that input. Leave
    // both corresponding branches serial. Every other fork stays checked.
    constexpr size_t base_count=28;
    const size_t entry=base_count-1-mixers.size();
    if (ffn_entry) {
        ensure(mixers.size()<base_count,"invalid repeated MoE count");
        expected.erase(entry,1);
    }
    size_t ordinal=0;
    for (Index s=0;s<node.size();++s) if (node[s].has("shared_input_only")) {
        const size_t current=ordinal++;
        if (ffn_entry && (current==entry || current==base_count)) continue;
        ensure(s>=10 && s+2<node.size(),"missing branch boundary");
        const Index gate=s-(rows==16?6:5),norm=s-1,join=s+2;
        const bool tensor=rows==8 && node[gate].has("pole_merge");
        const Index first=gate-Index(tensor),ready=first-1;
        // Repeated branches have the same ordinal as their first pass.
        const auto layer=current<base_count ? current : current-mixers.size()-size_t(ffn_entry);
        const unsigned bound=layer<early ? early_bound : late_bound;
        const auto width="ILi"+std::to_string(rows)+"E";
        if(tensor) {
            match(first,"pole_tensor",160,256);
            match(gate,"pole_merge",56,32);
        } else match(gate,"pole_input"+width+"Li"+std::to_string(chunk)+"EE",32*rows/chunk,512);
        if (node[gate+1].has("tree_group")) match(gate+1,"tree_group"+width,1,1024);
        else if (rows==16) match(gate+1,"group_kernelILb1ELb0ELi2ELb0ELb1ELi2E",1,1024);
        else match(gate+1,"short_routeILi"+std::to_string(panel)+"E",1,1024);
        if(rows==4) match(gate+2,"12marked_input",bound*32,128);
        else if(rows==8) match(gate+2,"12eight_bitmap",bound*16,256);
        else match(gate+2,"routed_w1"+width,bound*16,256);
        if(rows==16) {
            match(gate+3,"routed_many"+width,(bound/3)*48,128);
            match(gate+4,"routed_small"+width,bound*12,128);
        } else match(gate+3,"7c1guard11paired_slab",(bound+bound/3)*12,128);
        match(norm,"6norm177sum_vecILi192E",rows,192);
        match(s,"shared_input_only"+width,panels*128,256);
        if(rows==8) match(s+1,"11eight_panelILi8E",192,256);
        else match(s+1,"shared_output_only"+width,panels*192,256);
        if(rows==8 && node[join].has("16completed_outputILb1E"))match(join,"16completed_outputILb1E",192,256);
        else match(join,"16completed_outputILb0E",panels*192,256);
        // A single optional outer event is retained as part of the mixer.
        // Never schedule a diagnostic between a PDL producer and its consumer.
        Index tail=ready-Index(node[ready].event);
        if(scaled && current>=base_count) {
            ensure(tail>=3 && node[tail].copy,"scaled residual snapshot");
            tail-=Index(node[tail-1].event);
            match(tail-1,"wide_kernelILi1E",rows,512);
            match(tail-2,"loop_scale_residual",rows*36,256);
            match(join+1,"loop_scale_residual",rows*36,256);
            tail-=3;
        }
        const bool gdp=node[tail].has("gdp_wo_wide_write_");
        Index start=tail;
        if (gdp) {
            ensure(tail>=2,"GDP writer without state");
            const Index writer=tail-Index(node[tail].has("gdp_wo_wide_write_norm"));
            const Index state=writer-1-Index(node[writer-1].has("prepare_output"));
            ensure(state && original.at({state-1,state}),"GDP missing state edge");
            start=state-1;
        } else {
            match(tail,"11verify_wide8residualILi1ELb1EE",rows,256);
            while (start>0 && !node[--start].has("11verify_wide8residualILi2ELb0EE")) {
                ensure(!node[start].symbol.empty() && !node[start].has("wide_kernel") && !node[start].has("11verify_wide") &&
                       !node[start].has("completed_output") && !node[start].has("gdp_") &&
                       !node[start].has("shared_input_only"),"unmatched DSA reader");
            }
            match(start,"11verify_wide8residualILi2ELb0EE",rows,256);
            ensure(start+3<tail,"empty DSA");
        }
        ensure(p.fork.empty() || p.fork.back().join<start,"overlapping layer lifetime");
        ensure(p.fork.size()<expected.size() && expected[p.fork.size()]==(gdp?'G':'D'),
               "wrong mixer order");
        // A single-panel QKV at R4 leaves headroom for the router. At
        // R8/R16 both projections use the full bandwidth, so reserve it
        // through WO and overlap the first pole with the residual writer.
        if(!gdp) {
            ensure(node[start+1].has("verify_five") || node[start+1].has("joined"),
                   "unknown DSA producer");
            ++start;
            if(rows>=8 && node[start].has("verify_five")) {
                if(node[tail-1].has("compact413verify_outputILi4096EE"))
                    match(tail-1,"compact413verify_outputILi4096EE",panels*192,256);
                else match(tail-1,"centeroct13verify_outputE",panels*192,256);
                start=tail-1;
            }
        }
        add(start,first);
        add(ready,s);
        add(norm,join);
        // Owner domains are disjoint. Each W2 reads only W1 output. Norm
        // overwrites the bitmap, so it must explicitly await both kernels.
        if(rows==16) {
            add(gate+2,gate+4);
            add(gate+3,norm);
            drop(gate+3,gate+4);
        }
        drop(ready,first);
        drop(norm,s);
        p.fork.push_back({start,ready,first,norm,s,join,gdp});
    }
    ensure(ordinal==expected.size()+2*size_t(ffn_entry),"wrong routed FFN count");
    ensure(p.fork.size()==expected.size() && p.want.size()==original.size()+(rows==16?2:1)*expected.size(),
           "missing singleton MoE block");
    return p;
}
} // namespace hbm5::native::branch17
