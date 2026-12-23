// Included by checkpoint.cpp in hbm5::native. Use the same strict JSON and
// contiguous tensor range checks as the checkpoint. Verify the actual buffers
// before parsing a single overlay tensor, even in native-only entry points.
namespace {
std::string g4_hash(std::span<const uint8_t> data) {
    using Sha256=unsigned char*(*)(const unsigned char*,size_t,unsigned char*);
    static const auto sha=[] {
        // Resolve the system OpenSSL provider lazily. Stock execution never
        // needs to load this dependency. The provider lives for the process.
        void* lib=dlopen("libcrypto.so.3",RTLD_LOCAL|RTLD_NOW);
        require(lib!=nullptr,"G4 validation requires libcrypto.so.3 (on Debian/Ubuntu: apt install libssl3)");
        auto f=reinterpret_cast<Sha256>(dlsym(lib,"SHA256"));
        require(f!=nullptr,"G4 SHA-256 provider missing");
        return f;
    }();
    uint8_t raw[32];
    require(sha(data.data(),data.size(),raw)==raw,"G4 checksum failed");
    static constexpr char digits[]="0123456789abcdef";
    std::string hex;
    for (auto x:raw) { hex+=digits[x>>4]; hex+=digits[x&15]; }
    return hex;
}
Json g4_json(const std::vector<uint8_t>& bytes) {
    return strict({reinterpret_cast<const char*>(bytes.data()),bytes.size()});
}
std::vector<uint8_t> g4_checked(const Path& path,const std::string& h,size_t max_size) {
    Mapping m(path);
    const auto raw=m.bytes();
    require(!raw.empty() && raw.size()<=max_size,"invalid overlay file size "+path.string());
    std::vector<uint8_t> bytes(raw.begin(),raw.end());
    require(g4_hash(bytes)==h,"G4 SHA-256 mismatch for "+path.filename().string());
    return bytes;
}
void g4_tree(const Json& table,int count,G4Release::Tree* out,G4Release::WideTree* wide=nullptr,int limit=6) {
    require(table.is_array() && int(table.size())==count && (count==8 || count==16 || count==24),"G4 tree length");
    std::array<int,24> depths{},next{};
    std::array<unsigned,24> paths{};
    for (int i=0;i<count;++i) {
        const auto& row=table.at(i);
        require(row.is_array() && row.size()==3 && row[0].is_number_integer() &&
                row[1].is_number_integer() && row[2].is_number_integer(),"invalid G4 tree node");
        for (auto& v:row) require(v>=-1 && v<=count,"G4 node index out of range");
        const int p=row.at(0),d=row.at(1),r=row.at(2);
        if (!i) {
            require(p==-1 && d==0 && r==-1,"invalid G4 tree root");
            paths[0]=1;
        } else {
            require(p>=0 && p<i && d==depths[p]+1 && d<=limit && r>=0 && r<count-1 && r==next[p]++,
                    "invalid G4 parent, depth or rank");
            require((paths[i-1]&(1u<<p))!=0,"G4 tree is not depth first");
            depths[i]=d;
            paths[i]=paths[p]|(1u<<i);
        }
        if (out) out->at(i)={p,d,r};
        if (wide) wide->at(i)={p,d,r};
    }
}
} // namespace

#include "g4_v2.inc"

G4Release::G4Release(const Path& dir,const Path& model,int mode) {
    require(mode>=1 && mode<=4,"unsupported G4 mode");
    if (std::filesystem::exists(dir/"m5_d8_step_adapters.safetensors") || mode>=3) {
        load_v2(dir,model,mode);
        return;
    }
    constexpr auto release="5d23cef62d61c8b1e6652a8172d23c104da6e55914d44b67fd07e6b821940d61";
    const auto manifest=g4_json(g4_checked(dir/"manifest.json",release,64*1024));
    const auto& settings=manifest.at("settings");
    const auto& hashes=manifest.at("sha256");
    require(hashes.is_object() && hashes.size()==7 &&
            natural(settings.at("shortlist"))==shortlist,"unsupported G4 manifest");
    g4_checked(model/"consolidated.safetensors.index.json",settings.at("model_index").get<std::string>(),32*MiB);
    g4_checked(model/"params.json",settings.at("params").get<std::string>(),MiB);
    const auto verify=[&](const char* file,size_t bytes) {
        return g4_checked(dir/file,hashes.at(file).get<std::string>(),bytes);
    };
    files[0]=verify("m5_d6_step_adapters.safetensors",adapter_bytes+MiB);
    files[1]=verify("m5_litetree_drafter.safetensors",lite_bytes+MiB);
    files[2]=verify("m5_shortlist_32k.safetensors",MiB);
    require(natural(manifest.at("weight_bytes"))==files[0].size()+files[1].size()+files[2].size(),
            "G4 serialized weight bytes");
    auto topo=verify("m5_tree_topologies.json",MiB);
    verify("eval_acceptance_report.json",MiB);
    verify("stage1_summary.json",MiB);
    verify("INTEGRATION_SPEC.md",MiB);
    const auto trees=g4_json(topo);
    for (const auto& [k,which]:std::array<std::pair<const char*,int>,3>{{{"d6",0},{"lite",1},{"stock",-1}}}) {
        g4_tree(trees.at(k).at("tree8"),8,which<0?nullptr:&plans[which]);
        g4_tree(trees.at(k).at("tree16"),16,nullptr,which<0?nullptr:&wide_plans[which]);
        if (which==mode-1) {small=plans[which];wide=wide_plans[which];}
    }
    for (int i=0;i<3;++i) parse_safetensors(files[i],i,tensors,i==2);
    require(tensors.size()==58,"G4 tensor count");
    std::array<size_t,3> bytes{};
    const auto check_tensor=[&](int file,const std::string& name,std::vector<size_t> shape,DType type=DType::BF16) {
        const Tensor& t=tensors.at(name);
        require(t.shard==file && t.type==type && t.shape==shape,"invalid G4 tensor "+name);
        bytes.at(file)+=t.bytes;
        if (type==DType::BF16) {
            for (size_t i=0;i<t.bytes;i+=2) {
                uint16_t v;
                std::memcpy(&v,t.data+i,2);
                if ((v&0x7f80u)==0x7f80u) throw std::runtime_error("nonfinite BF16 adapter");
            }
        } else if (type==DType::F32) {
            for (size_t i=0;i<t.bytes;i+=4) {
                float v;
                std::memcpy(&v,t.data+i,4);
                require(std::isfinite(v),"nonfinite router delta");
            }
        }
    };
    for (int d=0;d<6;++d) {
        std::string p="mtp_step."+std::to_string(d)+".";
        for (auto n:{"norm_e.weight","norm_h.weight","norm_out.weight"}) check_tensor(0,p+n,{width});
        check_tensor(0,p+"linear_lora_a",{192,2*width});
        check_tensor(0,p+"linear_lora_b",{width,192});
        check_tensor(0,p+"router_bias_delta",{expert_count},DType::F32);
    }
    check_tensor(1,"lite_trunk",{1344,width});
    for (int d=1;d<6;++d) {
        std::string p="lite_step."+std::to_string(d)+".";
        check_tensor(1,p+"mix",{4,width});
        check_tensor(1,p+"up",{width,1344});
        for (auto n:{"gate","norm"}) check_tensor(1,p+n,{width});
    }
    check_tensor(2,"shortlist_ids",{shortlist},DType::I32);
    require(bytes==std::array<size_t,3>{adapter_bytes,lite_bytes,shortlist*sizeof(int32_t)},
            "G4 payload size");
    std::vector<int32_t> ids(shortlist);
    std::vector<DraftLookup> inverse(draft_groups);
    shortlist_map(ids.data(),inverse.data());
}

void G4Release::shortlist_map(int32_t* forward,DraftLookup* inverse) const {
    const int shortlist=columns;
    require(forward && inverse,"missing G4 shortlist buffers");
    const auto& t=tensors.at("shortlist_ids");
    require(t.type==DType::I32 && t.bytes==shortlist*sizeof(int32_t),"shortlist shape");
    std::memcpy(forward,t.data,t.bytes);
    for (int i=0;i<shortlist;++i)
        require(unsigned(forward[i])<unsigned(vocabulary) && (!i || forward[i]>forward[i-1]) &&
                (i>=draft_common || forward[i]==i),"bad G4 shortlist ID");
    int count=draft_common;
    for (int j=0;j<draft_groups;++j) {
        DraftLookup v{0,count};
        const int start=draft_common+32*j;
        while (count<shortlist && forward[count]<start+32) {
            v.mask|=1u<<unsigned(forward[count]-start);
            ++count;
        }
        inverse[j]=v;
    }
    require(count==shortlist,"short G4 inverse");
    count=0;
    for (int i=0;i<vocabulary;++i) {
        const int expected=count<shortlist && i==forward[count]?count++:-1;
        require(draft_column(i,shortlist,inverse)==expected,"G4 inverse map round trip");
    }
    require(count==shortlist,"incomplete G4 map");
}
