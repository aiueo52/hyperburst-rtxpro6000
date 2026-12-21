#include "checkpoint.hpp"
#include "g4_release.hpp"
#include <dlfcn.h>
#include "tekken_shortlist.hpp"
#include <numeric>
#include <cmath>

#include <algorithm>
#include <bit>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace hbm5::native {
namespace {
using Json = nlohmann::json;
using Path = std::filesystem::path;
static_assert(std::endian::native == std::endian::little);
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

Json strict(std::string_view doc) {
    // Reject ambiguous duplicate keys before the JSON object can overwrite one.
    std::vector<std::unordered_set<std::string>> keys;
    return Json::parse(doc.begin(),doc.end(),[&](int depth, Json::parse_event_t event, Json& value) {
        using Kind = Json::parse_event_t;
        require(depth <= 32, "excessive JSON nesting");
        if (event == Kind::object_start) keys.emplace_back();
        if (event == Kind::object_end) keys.pop_back();
        if (event == Kind::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("duplicate JSON key " + value.get<std::string>());
        return true;
    });
}

std::string read_text(const Path& f) {
    auto size = std::filesystem::file_size(f);
    require(size && size <= 32*MiB, "unexpected metadata length " + f.string());
    std::string text(size,0);
    std::ifstream in(f, std::ios::binary);
    if (!in.read(text.data(),text.size())) throw std::runtime_error("cannot read " + f.string());
    return text;
}

size_t natural(const Json& n) {
    if (!n.is_number_unsigned()) throw std::runtime_error("expected unsigned integer");
    return n.get<size_t>();
}

std::string shard_name(int i) {
    return "consolidated-0000" + std::to_string(i+1) + "-of-00004.safetensors";
}

void check_dsa(const Json& d, bool draft) {
    require(d.at("topk")==2048 && d.at("n_heads")==4 && d.at("head_dim")==128 &&
            d.at("norm_eps")==1.e-6 && d.at("fp8_indexer")==true &&
            d.at("fp8_kv_cache")==!draft && d.at("rope_head_dim")==0 &&
            d.at("match_nope")==true && d.at("ssmax_scaling")==false, "invalid sparse MQA");
}
} // namespace

#include "tekken_select.inc"

void check_config(std::string_view text) {
    const auto p = strict(text);
    require(p.at("hybrid_layer_pattern")==std::string(pattern) && p.at("n_layers")==72 &&
            p.at("max_position_embeddings")==max_length && p.at("dim")==width &&
            p.at("vocab_size")==vocab && p.at("n_heads")==16 && p.at("n_kv_heads")==1 &&
            p.at("head_dim")==256 && p.at("hidden_dim")==12288 && p.at("norm_eps")==1.e-5 &&
            p.at("ffn_type")=="squared_relu" && p.at("squared_relu_tanh_clamp_scale")==16. &&
            p.at("nope")=="nope" && p.at("tied_embeddings")==false && p.at("kv_sharing").is_null() &&
            p.at("unemb_logits_in_fp32")==true && p.at("softmax_tanh_gating").is_null(),
            "incompatible target configuration");
    const auto& r = p.at("residual").at("wide_residual");
    require(r.at("num_residuals")==streams && r.at("retention").at("max_forget")==.1 &&
            r.at("wide_embedding")==false, "invalid wide residual");
    const auto& g = p.at("gdp");
    require(g.at("n_qk_heads")==24 && g.at("n_v_heads")==24 &&
            g.at("qk_head_dim")==128 && g.at("v_head_dim")==64 && g.at("conv_kernel_size")==4 &&
            g.at("num_householder")==3 && g.at("output_gate")=="mamba2" &&
            g.at("decay").at("activation")=="softplus" && g.at("decay").at("lower_bound").is_null(),
            "invalid GDP shape or recurrence");
    const auto& m = p.at("moe");
    require(m.at("num_experts")==expert_count && m.at("num_experts_per_tok")==active_experts &&
            m.at("num_shared_experts")==1 && m.at("routed_scale")==3.16 &&
            m.at("renorm_strategy")=="NORMALIZED_SIGMOID" && m.at("shortcut_moe_pos1")==true &&
            m.at("expert_latent_dim")==768 && m.at("expert_hidden_dim")==4096 &&
            m.at("experts_fake_quant")=="mxfp4" && m.at("router_bias_space")=="score" &&
            m.at("use_load_balancing_bias")==true && m.at("expert_latent_rms_norm")==true &&
            m.at("num_expert_groups")==1 && m.at("num_expert_groups_per_tok")==1, "invalid latent MoE");
    const auto& draft = p.at("mtp");
    require(draft.at("depth")==depth && draft.at("n_layers")==1 && draft.at("is_moe")==true &&
            draft.at("shortcut_moe")==true && draft.at("target_activation_layers")=="-1" &&
            draft.at("norm_strategy")=="megatron" && draft.at("nope")=="nope" &&
            draft.at("dsa").at("sharing").is_null(), "invalid MTP");
    const auto& q = p.at("quantization");
    require(q.at("qscheme_weight")=="BLOCK" && q.at("qscheme_act")=="BLOCK" &&
            q.at("block_size_in")==32 && q.at("block_size_out")==1 &&
            q.at("qformat_weight")=="fp8_e4m3" && q.at("qformat_act")=="fp8_e4m3" &&
            q.at("qdynamic_act")==true && q.at("use_ue8m0_for_qscales")==true &&
            p.at("converted").at("PackMxfp4RoutedExperts")==true, "invalid block quantization");
    check_dsa(p.at("dsa"),false);
    check_dsa(draft.at("dsa"),true);
    std::string sharing;
    for (char c : pattern) {
        if (!sharing.empty()) sharing += ',';
        sharing += c == '*' ? "full" : "off";
    }
    require(sharing == p.at("dsa").at("sharing").get<std::string>(), "wrong DSA index-sharing map");
}

Mapping::Mapping(const Path& f) {
    int fd = open(f.c_str(),O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno,std::generic_category(),f.string());
    struct stat info{};
    if (fstat(fd,&info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 8) {
        close(fd);
        throw std::runtime_error("invalid shard " + f.string());
    }
    length_ = size_t(info.st_size);
    address_ = mmap(nullptr,length_,PROT_READ,MAP_PRIVATE,fd,0);
    int e = errno;
    close(fd);
    if (address_ == MAP_FAILED) throw std::system_error(e,std::generic_category(),f.string());
}
Mapping::~Mapping() { if (address_) munmap(address_,length_); }

void parse_safetensors(std::span<const uint8_t> bytes, int shard,
                       std::unordered_map<std::string,Tensor>& out,bool shortlist_file,bool packed_overlay) {
    require(bytes.size() >= 8, "missing safetensors length");
    uint64_t n;
    std::memcpy(&n,bytes.data(),8);
    require(n && n <= 64*MiB && n <= bytes.size()-8, "invalid safetensors header length");
    const auto header = strict({reinterpret_cast<const char*>(bytes.data()+8),n});
    require(header.is_object(), "invalid tensor dictionary");
    const auto data = bytes.subspan(8+n);
    std::vector<std::pair<size_t,size_t>> spans;
    spans.reserve(header.size());
    for (const auto& [key,v] : header.items()) {
        if (key=="__metadata__") continue;
        const auto& off = v.at("data_offsets");
        const auto& shape = v.at("shape");
        require(off.is_array() && off.size()==2 && shape.is_array() && shape.size()<=8,
                "invalid offsets or rank for " + key);
        const size_t start = natural(off[0]), end = natural(off[1]);
        require(start < end && end <= data.size(), "invalid tensor bounds for " + key);
        const auto& dt = v.at("dtype");
        require(shortlist_file ? (key=="shortlist_ids" && dt=="I32") :
                (dt=="U8" || dt=="BF16" || dt=="F32" || (packed_overlay && dt=="F8_E4M3")), "invalid dtype for " + key);
        size_t size = (dt=="U8" || dt=="F8_E4M3") ? 1 : dt=="BF16" ? 2 : 4;
        require((8+n+start)%size == 0,"misaligned tensor " + key);
        Tensor tensor{data.data()+start,end-start,{},dt=="U8" ? DType::U8 : dt=="F8_E4M3" ? DType::E4M3 :
                      dt=="BF16" ? DType::BF16 : dt=="I32" ? DType::I32 : DType::F32,shard,start};
        for (const auto& d : shape) {
            size_t dim = natural(d);
            require(dim && dim <= tensor.bytes/size, "invalid or overflowing extent for " + key);
            size *= dim;
            tensor.shape.push_back(dim);
        }
        require(size == tensor.bytes, "inconsistent byte count for " + key);
        require(out.emplace(key,std::move(tensor)).second, "duplicate tensor " + key);
        spans.emplace_back(start,end);
    }
    std::sort(spans.begin(),spans.end());
    size_t end = 0;
    for (auto [start,next] : spans) {
        require(start == end, "overlap or hole in safetensors payload");
        end = next;
    }
    require(end == data.size(),"trailing bytes in safetensors payload");
}

#include "g4_release.inc"
#include "loop_release.inc"

Checkpoint::Checkpoint(const Path& root) {
    check_config(read_text(root/"params.json"));
    using Table = decltype(tensors);
    std::array<std::future<Table>,4> loads;
    for (int i=0;i<4;++i) {
        loads[i] = std::async(std::launch::async,[this,root,i]() {
            files[i] = std::make_unique<Mapping>(root/shard_name(i));
            Table table;
            parse_safetensors(files[i]->bytes(),i,table);
            return table;
        });
    }
    tensors.reserve(60861);
    for (auto& load : loads) {
        auto table = load.get();
        tensors.merge(table);
        require(table.empty(),"duplicate shard key");
    }
    const auto index = strict(read_text(root/"consolidated.safetensors.index.json"));
    const auto& map = index.at("weight_map");
    require(map.is_object() && map.size()==60861 && map.size()==tensors.size(), "index count mismatch");
    for (const auto& [name,t] : tensors) {
        require(map.at(name)==shard_name(t.shard), "tensor in wrong shard " + name);
        bytes += t.bytes;
    }
    require(bytes == checkpoint_bytes && natural(index.at("metadata").at("total_size"))==bytes,
            "incorrect model byte count");

    int gdp=0, dsa=0, routed=0;
    for (int i=0;i<int(pattern.size());++i) {
        char c = pattern[i];
        if (c != 'M' && c != '*') continue;
        char next = i+1<int(pattern.size()) ? pattern[i+1] : 0;
        char ffn = next == 'E' || next == '-' ? next : 0;
        if (ffn=='E') ++routed;
        auto prefix = "layers." + std::to_string(i);
        layers.push_back({i,c=='M' ? gdp++ : dsa++,c,ffn,prefix,
                          ffn=='-' ? "layers." + std::to_string(i+1) : ffn ? prefix : ""});
    }
    require(gdp==gdp_layers && dsa==dsa_layers && routed==routed_layers && layers.size()==block_count,
            "incomplete decoder");
}
} // namespace hbm5::native
