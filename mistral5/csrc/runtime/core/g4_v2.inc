// Included only by checkpoint.cpp. Both adapter depths share the same tensor
// names, so parse distinct namespaces before selecting one for the upload.
namespace {
using OverlaySet=std::unordered_map<std::string,Tensor>;
Tensor checked_overlay_tensor(const OverlaySet& src,const std::string& key,
                                     std::vector<size_t> shape,DType type=DType::BF16) {
    const auto& t=src.at(key);
    require(t.shape==shape && t.type==type,"G4 v2 shape or dtype: "+key);
    if (type==DType::BF16) {
        for (size_t i=0;i<t.bytes;i+=2) {
            uint16_t u;
            std::memcpy(&u,t.data+i,2);
            if ((u&0x7f80)==0x7f80) throw std::runtime_error("nonfinite BF16 "+key);
        }
    } else if (type==DType::F32) {
        for (size_t i=0;i<t.bytes;i+=4) {
            float f;
            std::memcpy(&f,t.data+i,4);
            if (!std::isfinite(f)) throw std::runtime_error("nonfinite FP32 "+key);
        }
    }
    return t;
}
void check_adapter(const OverlaySet& a,int depth,size_t rank) {
    require(a.size()==size_t(6*depth),"G4 step count");
    for (int i=0;i<depth;++i) {
        auto p="mtp_step."+std::to_string(i)+".";
        for (auto k:{"norm_e.weight","norm_h.weight","norm_out.weight"})
            checked_overlay_tensor(a,p+k,{width});
        checked_overlay_tensor(a,p+"linear_lora_a",{rank,width*2});
        checked_overlay_tensor(a,p+"linear_lora_b",{width,rank});
        checked_overlay_tensor(a,p+"router_bias_delta",{expert_count},DType::F32);
    }
}
void check_lite(const OverlaySet& a) {
    require(a.size()==31,"LiteTree-v2 tensor count");
    checked_overlay_tensor(a,"lite_fuse",{2,width});
    checked_overlay_tensor(a,"lite_in",{1024,width});
    checked_overlay_tensor(a,"lite_conv",{1024,4});
    checked_overlay_tensor(a,"lite_query",{1024,1024});
    checked_overlay_tensor(a,"lite_bias",{8,32});
    checked_overlay_tensor(a,"lite_out",{width,1024});
    for (int i=0;i<2;++i) {
        auto p="lite_block."+std::to_string(i)+".";
        checked_overlay_tensor(a,p+"down",{1536,width});
        checked_overlay_tensor(a,p+"up",{width,1536});
    }
    // The released step zero is the D8 MTP, not a LiteTree residual.
    for (int i=1;i<8;++i) {
        auto p="lite_step."+std::to_string(i)+".";
        checked_overlay_tensor(a,p+"mix",{5,width});
        checked_overlay_tensor(a,p+"gate",{2,width});
        checked_overlay_tensor(a,p+"norm",{width});
    }
}
void check_replacements(const OverlaySet& a) {
    require(a.size()==17,"G4 replacement count");
    auto mx=[&](std::string p,size_t n,size_t k) {
        const auto& w=checked_overlay_tensor(a,p+".weight",{n,k},DType::E4M3);
        const auto& s=checked_overlay_tensor(a,p+".qscale_weight",{n,k/32},DType::U8);
        for (size_t j=0;j<s.bytes;++j) {
            const int e=s.data[j];
            if (e==255) throw std::runtime_error("invalid UE8M0 "+p);
            for (int l=0;l<32;++l) {
                int v=w.data[32*j+l]&127;
                if (v==127 || (!e && v)) throw std::runtime_error("invalid E4M3 group "+p);
                // Normal FP8 significands are exactly representable in BF16.
                if (v && e>=246) {
                    int power=v>=8 ? (v>>3)-7 : (v>=4?-7:v>=2?-8:-9);
                    if (e+power>254) throw std::runtime_error("overflow in reconstructed "+p);
                }
            }
        }
    };
    const std::string m="mtp_layers.0.";
    mx("mtp_linear",width,2*width);
    mx(m+"attention.wq",4096,width);
    mx(m+"attention.wk",256,width);
    mx(m+"attention.wv",256,width);
    mx(m+"attention.wo",width,4096);
    mx(m+"shared_experts.w1",4096,width);
    mx(m+"shared_experts.w2",width,4096);
    checked_overlay_tensor(a,m+"gate.weight",{512,width});
    checked_overlay_tensor(a,m+"routed_expert_down_proj.weight",{768,width});
    checked_overlay_tensor(a,m+"routed_expert_up_proj.weight",{width,768});
}
} // namespace

void G4Release::load_v2(const Path& dir,const Path& model,int mode) {
    require(mode!=2,"v1 LiteTree cannot load v2 tensors");
    const auto info=strict(read_text(dir/"manifest.json"));
    const auto& cfg=info.at("settings");
    const auto& hashes=info.at("sha256");
    require(hashes.is_object(),"unsupported G4 v2 release");
    const size_t think_count=size_t(hashes.contains("m5_d8_think_step_adapters.safetensors"));
    const bool full_reports=hashes.size()==11+think_count;
    require(natural(cfg.at("version"))==2 && cfg.at("tiny")==false &&
            cfg.at("config").at("sizes")==Json::array({shortlist,wide_shortlist}) &&
            cfg.at("seed")=="11bc4a87c383d2158c48d0ebc262c2b42d2d9d064252bbbfaedd85e8c00fa5f9" &&
            info.at("refined").is_boolean() &&
            (info.at("split")=="held" || info.at("split")=="validation") &&
            (hashes.size()==7+think_count || full_reports),"unsupported G4 v2 release");
    for (const char* name:{"consolidated.safetensors.index.json","params.json","tekken.json"})
        g4_checked(model/name,cfg.at("model").at(name).get<std::string>(),64*MiB);
    const auto get=[&](const char* name,size_t cap) {
        return g4_checked(dir/name,hashes.at(name).get<std::string>(),cap);
    };
    files[0]=get("m5_d6_step_adapters.safetensors",22*MiB);
    files[1]=get("m5_d8_step_adapters.safetensors",38*MiB);
    files[2]=get("m5_litetree_v2_drafter.safetensors",53*MiB);
    files[3]=get("m5_mtp_base_nonexpert_delta.safetensors",83*MiB);
    files[4]=get("m5_shortlist_32k.safetensors",MiB);
    files[5]=get("m5_shortlist_64k.safetensors",MiB);
    const auto trees=g4_json(get("m5_tree_topologies.json",MiB));
    size_t optional_checked=0;
    if (hashes.contains("eval_acceptance_report.json")) {
        const auto report=g4_json(get("eval_acceptance_report.json",32*MiB));
        require(report.at("refined")==info.at("refined") && report.at("split")==info.at("split"),
                "G4 v2 selection disagrees with evaluation");
        ++optional_checked;
    }
    for (const auto& [opt_name,opt_cap]:std::array<std::pair<const char*,size_t>,3>{{
            {"stage1_summary.json",32*MiB},
            {"wave_progress_report.json",32*MiB},
            {"INTEGRATION_SPEC_V2.md",MiB}}}) {
        if (hashes.contains(opt_name)) {
            get(opt_name,opt_cap);
            ++optional_checked;
        }
    }
    require(optional_checked==(full_reports?size_t(4):size_t(0)),"unexpected G4 v2 manifest entries");
    v2=true;
    refined=mode>=3 && info.at("refined").get<bool>();
    const std::string family=mode==1?"d6":mode==3?"d8":"lite";
    for (const char* name:{"stock","v1","d6","d8","lite"}) {
        int depth=std::string_view(name)=="stock"?3:
            (std::string_view(name)=="v1" || std::string_view(name)=="d6")?6:8;
        const auto& plan=trees.at(name);
        g4_tree(plan.at("tree8"),8,name==family?&small:nullptr,nullptr,depth);
        g4_tree(plan.at("tree16"),16,nullptr,name==family?&wide:nullptr,depth);
        if (std::string_view(name)!="v1") g4_tree(plan.at("tree24"),24,nullptr,nullptr,depth);
    }
    OverlaySet d6,d8,lite;
    parse_safetensors(files[0],0,d6);
    parse_safetensors(files[1],1,d8);
    parse_safetensors(files[2],2,lite);
    parse_safetensors(files[3],3,base,false,true);
    check_adapter(d6,6,192);
    check_adapter(d8,8,256);
    if (hashes.contains("m5_d8_think_step_adapters.safetensors")) {
        files[6]=get("m5_d8_think_step_adapters.safetensors",38*MiB);
        parse_safetensors(files[6],6,d8_think);
        check_adapter(d8_think,8,256);
        has_think_adapters=mode==3;
    }
    check_lite(lite);
    check_replacements(base);
    std::vector<int32_t> ids[2];
    std::vector<DraftLookup> lookup(draft_groups);
    Tensor selected;
    for (int k=0;k<2;++k) {
        columns=k?wide_shortlist:shortlist;
        tensors.clear();
        parse_safetensors(files[4+k],4+k,tensors,true);
        require(tensors.size()==1,"unexpected shortlist payload");
        const auto& t=checked_overlay_tensor(tensors,"shortlist_ids",{size_t(columns)},DType::I32);
        ids[k].resize(columns);
        shortlist_map(ids[k].data(),lookup.data());
        if (columns==draft_columns(mode)) selected=t;
    }
    require(std::includes(ids[1].begin(),ids[1].end(),ids[0].begin(),ids[0].end()),
            "G4 64k list omits 32k IDs");
    columns=draft_columns(mode);
    tensors=mode==1?std::move(d6):std::move(d8);
    if (mode==4) tensors.merge(lite);
    tensors.emplace("shortlist_ids",selected);
}

// The ten replacements target existing destinations. Remove exactly seven
// conversion jobs and feed already packed pairs directly to the DMA lanes.
// The base is selected once, before any derived tiled/guarded copies.
void G4Release::replace_base(Layout& layout) const {
    if (!refined) return;
    size_t plain=0,pairs=0;
    for (const auto& [key,t]:base) {
        const auto dst=layout.at(key);
        if (t.type==DType::BF16) {
            auto op=std::find_if(layout.copies.begin(),layout.copies.end(),
                [dst](const Copy& c){return c.destination+c.shift==dst;});
            require(op!=layout.copies.end() && op->tensor->shape==t.shape &&
                    op->tensor->bytes==t.bytes,"missing base projection "+key);
            op->tensor=&t;
            ++plain;
        } else {
            if (t.type==DType::E4M3) {
                auto op=std::find_if(layout.packs.begin(),layout.packs.end(),
                    [dst](const Pack& p){return p.weight_offset==dst;});
                require(op!=layout.packs.end() && op->weight->shape==t.shape &&
                        op->scale_offset==layout.at(key.substr(0,key.size()-6)+"qscale_weight"),
                        "missing packed pair "+key);
                layout.packs.erase(op);
                ++pairs;
            }
            layout.copies.push_back({&t,dst,t.bytes,Conversion::Raw});
        }
    }
    require(plain==3 && pairs==7,"incomplete G4 base override");
    std::sort(layout.copies.begin(),layout.copies.end(),
              [](const Copy& x,const Copy& y){return x.destination<y.destination;});
}
