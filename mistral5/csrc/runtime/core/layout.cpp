#include "checkpoint.hpp"
#include <algorithm>
#include <stdexcept>

namespace hbm5::native {
namespace {
using Shape = std::vector<size_t>;

class Builder {
    const Checkpoint& ck;
    Layout& l;
    bool aligned_bf16;
    const Tensor& take(const std::string& key, DType type, const Shape& shape) {
        auto found = ck.tensors.find(key);
        if (found == ck.tensors.end()) throw std::runtime_error("missing tensor " + key);
        const auto& t = found->second;
        if (t.type != type || t.shape != shape) throw std::runtime_error("unexpected schema " + key);
        ++l.source_count;
        l.source_bytes += t.bytes;
        return t;
    }
    size_t reserve(const std::string& key, size_t num_bytes) {
        size_t at = l.bytes;
        if (!l.addresses.emplace(key,at).second) throw std::runtime_error("repeated binding " + key);
        l.bytes += aligned(num_bytes);
        return at;
    }
    void raw(const std::string& key, Shape shape, DType type=DType::BF16,
             Conversion convert=Conversion::Raw) {
        const auto& t = take(key,type,shape);
        size_t size = t.bytes*(convert == Conversion::FloatFromBf16 ? 2 : 1);
        l.copies.push_back({&t,reserve(key,size),size,convert});
    }
    void mx(const std::string& p, size_t n, size_t k=width) {
        auto data = p + ".weight", scales = p + ".qscale_weight";
        const auto& t = take(data,DType::BF16,{n,k});
        const auto& s = take(scales,DType::F32,{n,k/32});
        size_t offset = reserve(data,n*k);
        size_t scale_offset = reserve(scales,n*k/32);
        l.packs.push_back({&t,&s,offset,scale_offset});
    }
    void wide(const std::string& p) {
        raw(p+"_norm.weight",{width});
        raw(p+"_connection.reader.read_logit",{streams});
        raw(p+"_connection.writer.write_logit",{streams});
        raw(p+"_connection.writer.discount.retention_logit",{streams});
    }
    void hot_moe(const std::string& p, bool draft) {
        if (!draft) raw(p+".shortcut_moe_reader.read_logit",{streams});
        raw(p+".shortcut_moe_pre_norm.weight",{width});
        raw(p+".router_biases",{expert_count},DType::F32);
        raw(p+".routed_expert_norm.weight",{768});
    }
    // Phase 2 rounds each start up to a 256-byte transaction boundary.
    // The historical inspector can still request the shard residue.
    // Reserve separately because two projections can straddle shards.
    void project(const std::string& key,Shape shape) {
        const auto& t=take(key,DType::BF16,shape);
        const size_t storage=t.bytes+256;
        const size_t at=reserve(key,storage);
        const size_t shift=((aligned_bf16 ? size_t(0) : t.offset)-at)&255;
        if ((t.offset&1) || (t.bytes&255))
            throw std::runtime_error("misaligned BF16 projection "+key);
        l.addresses.at(key)=at+shift;
        l.copies.push_back({&t,at,storage,Conversion::Raw,shift});
    }
    void moe(const std::string& p) {
        project(p+".routed_expert_down_proj.weight",{768,width});
        project(p+".routed_expert_up_proj.weight",{width,768});
        mx(p+".shared_experts.w1",4096);
        mx(p+".shared_experts.w2",width,4096);
        l.expert_prefixes.push_back(p);
        for (int i=0;i<expert_count;++i) {
            auto e = p+".experts."+std::to_string(i);
            raw(e+".w1.weight",{4096,384},DType::U8);
            raw(e+".w1.weight_scale",{4096,24},DType::U8);
            raw(e+".w2.weight",{768,2048},DType::U8);
            raw(e+".w2.weight_scale",{768,128},DType::U8);
        }
    }
    void dsa(const std::string& p) {
        mx(p+".wq",4096);
        mx(p+".wk",256);
        mx(p+".wv",256);
        mx(p+".wo",width,4096);
        auto idx = p+".indexer.";
        mx(idx+"wq_b",512);
        project(idx+"wk.weight",{128,width});
        project(idx+"weights_proj.weight",{4,width});
        for (auto suffix : {"weight","bias"}) {
            raw(idx+"q_input_norm."+suffix,{width});
            raw(idx+"k_norm."+suffix,{128});
        }
    }
    void gdp(const std::string& p) {
        // Choose independent, contiguous matrix group offsets for QKV/gate,
        // decay/beta and output. A group can cross a checkpoint shard.
        size_t shift=0;
        bool first=true;
        auto project = [&](const char* name,Shape shape,bool last=false) {
            const auto key=p+name;
            const auto& t=take(key,DType::BF16,shape);
            const size_t storage=t.bytes+(last?256:0);
            const size_t at=reserve(key,storage);
            if (first) shift=((aligned_bf16 ? size_t(0) : t.offset)-at)&255;
            first=last;
            if ((t.bytes&255) || (t.offset&1) ||
                (!aligned_bf16 && (t.offset&255)!=((at+shift)&255)))
                throw std::runtime_error("incompatible BF16 projection alignment "+key);
            l.addresses.at(key)=at+shift;
            l.copies.push_back({&t,at,storage,Conversion::Raw,shift});
        };
        project(".wq.weight",{3072,width});
        project(".wk.weight",{9216,width});
        project(".wv.weight",{4608,width});
        project(".wo_gate.weight",{1536,width},true);
        project(".w_decay.weight",{24,width});
        project(".w_beta.weight",{72,width},true);
        project(".wo.weight",{width,1536},true);
        raw(p+".q_conv1d.weight",{3072,4});
        raw(p+".k_conv1d.weight",{9216,4});
        raw(p+".v_conv1d.weight",{4608,4});
    }
public:
    Builder(const Checkpoint& model, Layout& layout,bool align):ck(model),l(layout),aligned_bf16(align) {}
    void build() {
        const std::string draft = "mtp_layers.0";
        raw("wide_residual_readout.read_logit",{streams});
        raw("norm.weight",{width});
        for (auto key : {"mtp_norm","mtp_norm_e","mtp_norm_h","mtp_layers.0.attention_norm",
                         "mtp_layers.0.ffn_norm"})
            raw(std::string(key)+".weight",{width});
        hot_moe(draft,true);
        for (const auto& layer : ck.layers) {
            std::string p = layer.prefix+".attention";
            wide(p);
            if (layer.mixer=='M') {
                for (auto name : {"A_log","dt_bias"})
                    raw(p+".decay."+name,{24},DType::BF16,Conversion::FloatFromBf16);
                raw(p+".o_norm.weight",{1536});
            }
            if (layer.ffn) wide(layer.ffn_prefix+".ffn");
            if (layer.ffn=='E') hot_moe(layer.ffn_prefix,false);
        }
        // Gate weights are stored as BF16. The router consumes exact FP32
        // expansions, so convert each gate once during the existing upload.
        auto gate = [&](const std::string& p) {
            raw(p+".gate.weight",{expert_count,width},DType::BF16,Conversion::FloatFromBf16);
        };
        gate(draft);
        for (const auto& layer : ck.layers)
            if (layer.ffn=='E') gate(layer.ffn_prefix);
        l.hot_bytes = l.bytes;
        raw("tok_embeddings.weight",{vocab,width});
        // One independent reservation preserves the original shard residue
        // without shifting any later operand modulo 256.
        project("output.weight",{vocab,width});
        if (l.at("output.weight")%256)
            throw std::runtime_error("unaligned BF16 output.weight");
        for (const auto& layer : ck.layers) {
            auto p = layer.prefix+".attention";
            if (layer.mixer=='M') gdp(p);
            else dsa(p);
            if (layer.ffn=='-') {
                mx(layer.ffn_prefix+".ffn.ffn.w1",12288);
                mx(layer.ffn_prefix+".ffn.ffn.w2",width,12288);
            } else if (layer.ffn=='E') moe(layer.ffn_prefix);
        }
        mx("mtp_linear",width,2*width);
        dsa(draft+".attention");
        moe(draft);
        if (l.source_count != 60585 || l.expert_prefixes.size() != routed_layers+1 ||
            l.packs.size() != 112)
            throw std::runtime_error("incomplete model layout, count=" + std::to_string(l.source_count) +
                                     " packed=" + std::to_string(l.packs.size()));
        for (const auto& [key,t] : ck.tensors) {
            if (!l.addresses.contains(key) && !key.starts_with("vision_encoder.") &&
                !key.starts_with("vision_language_adapter.") && !key.starts_with("patch_merger.") &&
                !key.starts_with("pre_mm_projector_norm."))
                throw std::runtime_error("unbound weight " + key);
        }
        for (const auto& p : l.expert_prefixes)
            reserve(p+".native_expert_table", expert_count*4*sizeof(const uint8_t*));
    }
};
} // namespace

Layout::Layout(const Checkpoint& ck,bool align_projections) : layers(ck.layers) {
    Builder(ck,*this,align_projections).build();
}
size_t Layout::at(std::string_view key) const {
    auto it = addresses.find(key);
    if (it == addresses.end()) throw std::runtime_error("no native offset for " + std::string(key));
    return it->second;
}
} // namespace hbm5::native
