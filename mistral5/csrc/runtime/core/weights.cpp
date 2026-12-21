#include "p8.hpp"
#include "gdp_route.hpp"
#include "../../gdp/layer.h"
#include "weights.hpp"
#include "g4_upload.hpp"
#include "upload.hpp"
#include "tekken_shortlist.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <vector>


cudaError_t pack_router_bf16(const float*,uint16_t*,cudaStream_t);
namespace hbm5::native {
cudaError_t pack_k32_e2m1(const BF*,uint8_t*,uint8_t*,int,int,cudaStream_t);
cudaError_t pack_ffn_k32_e2m1(Hbm5Mx8,Hbm5Mx8,int,int,cudaStream_t);

namespace {
constexpr size_t capacity = 32*MiB;
using Clock = std::chrono::steady_clock;
struct Lane {
    Pinned host;
    Stream stream;
    explicit Lane(size_t n):host(n) {}
    ~Lane() { cudaStreamSynchronize(stream); }
};

void upload(const Layout& layout,uint8_t* base,const Checkpoint& ck,Pinned* mappings,
            const G4Release* release) {
    const auto raw = transfers(layout,capacity);
    size_t max_pack=0;
    for (const auto& op : layout.packs)
        max_pack = std::max(max_pack,op.weight->bytes+op.scale->bytes);
    std::atomic<size_t> next{}, next_pack{};
    std::array<std::future<void>,4> workers;
    int device;
    check(cudaGetDevice(&device),"get upload device");
    for (auto& task : workers) {
        // Use one of the four existing upload workers for the single
        // tokenizer and centroid pass while the others stage real weights.
        const bool select=mappings && &task==&workers.front();
        task = std::async(std::launch::async,[&,select,mappings,device]{
            if (select) {
                Carver host{mappings->data(),mappings->size()};
                auto* forward=host.take<int32_t>(release?release->columns:shortlist);
                auto* inverse=host.take<DraftLookup>(draft_groups);
                if (release) release->shortlist_map(forward,inverse);
                else load_model_shortlist(default_model_path(),ck,forward,inverse);
            }
            check(cudaSetDevice(device),"select upload device");
            // Two pinned lanes let a DMA finish while the next CPU chunk is filled.
            DeviceBuffer temp(max_pack), flags(sizeof(uint32_t));
            Lane lanes[] = {Lane(std::max(max_pack,capacity)),Lane(capacity)};
            int current = 0;
            for (;;) {
                size_t i = next.fetch_add(1,std::memory_order_relaxed);
                if (i >= raw.size()) break;
                const auto& x = raw[i];
                auto& lane = lanes[current];
                current ^= 1;
                lane.stream.wait();
                x.fill(lane.host.data());
                check(cudaMemcpyAsync(base+x.begin,lane.host.data(),x.length,
                                      cudaMemcpyHostToDevice,lane.stream),"upload real weights");
            }
            lanes[1].stream.wait();
            auto& lane = lanes[0];
            flags.clear(lane.stream);
            for (;;) {
                size_t i = next_pack.fetch_add(1,std::memory_order_relaxed);
                if (i>=layout.packs.size()) break;
                const auto& op = layout.packs[i];
                size_t n = op.weight->bytes;
                lane.stream.wait();
                std::memcpy(lane.host.data(),op.weight->data,n);
                std::memcpy(lane.host.data()+n,op.scale->data,op.scale->bytes);
                check(cudaMemcpyAsync(temp.data(),lane.host.data(),n+op.scale->bytes,
                                      cudaMemcpyHostToDevice,lane.stream),"stage MXFP8");
                check(hbm5_pack_mxfp8(temp.data(),temp.data<float>(n),base+op.weight_offset,
                                      base+op.scale_offset,int(op.weight->shape[0]),
                                      int(op.weight->shape[1]),flags.data<uint32_t>(),lane.stream),
                      "pack official MXFP8 pair");
            }
            check(cudaMemcpyAsync(lane.host.data(),flags.data(),4,cudaMemcpyDeviceToHost,
                                  lane.stream),"retrieve conversion errors");
            lane.stream.wait();
            if (*lane.host.data<uint32_t>()) throw std::runtime_error("invalid MXFP8 conversion");
        });
    }
    for (auto& t : workers) t.get();
}

struct Lookup {
    const Checkpoint& source;
    const Layout& plan;
    uint8_t* base;
    const uint8_t* u(const std::string& name) const { return base+plan.at(name); }
    const BF* b(const std::string& name) const { return reinterpret_cast<const BF*>(u(name)); }
    const float* f(const std::string& name) const { return reinterpret_cast<const float*>(u(name)); }
    Hbm5Mx8 mx(const std::string& name) const { return {u(name+".weight"),u(name+".qscale_weight")}; }
    Connection wide(const std::string& p) const {
        return {b(p+"_connection.reader.read_logit"),b(p+"_norm.weight"),
                b(p+"_connection.writer.write_logit"),b(p+"_connection.writer.discount.retention_logit")};
    }
    DSA dsa(const std::string& p) const {
        auto i = p+".indexer.";
        return {mx(p+".wq"),mx(p+".wk"),mx(p+".wv"),mx(p+".wo"),mx(i+"wq_b"),
                b(i+"wk.weight"),b(i+"weights_proj.weight"),b(i+"q_input_norm.weight"),
                b(i+"q_input_norm.bias"),b(i+"k_norm.weight"),b(i+"k_norm.bias")};
    }
    GDP gdp(const std::string& p) const {
        return {b(p+".wq.weight"),b(p+".w_decay.weight"),b(p+".q_conv1d.weight"),
                b(p+".o_norm.weight"),b(p+".wo.weight"),f(p+".decay.A_log"),f(p+".decay.dt_bias")};
    }
    MoE moe(const std::string& p, bool single=false) const {
        static_assert(sizeof(Hbm5Expert)==4*sizeof(void*));
        auto ptr = base+plan.at(p+".native_expert_table");
        std::array<Hbm5Expert,expert_count> tables;
        for (int i=0;i<expert_count;++i) {
            auto e = p+".experts."+std::to_string(i);
            tables[i] = {u(e+".w1.weight"),u(e+".w1.weight_scale"),
                         u(e+".w2.weight"),u(e+".w2.weight_scale")};
        }
        check(cudaMemcpy(ptr,tables.data(),sizeof(tables),cudaMemcpyHostToDevice),"bind expert table");
        Hbm5MoeWeights w{
            f(p+".gate.weight"),f(p+".router_biases"),b(p+".routed_expert_down_proj.weight"),
            b(p+".routed_expert_norm.weight"),b(p+".routed_expert_up_proj.weight"),
            reinterpret_cast<const Hbm5Expert*>(ptr),
            {mx(p+".shared_experts.w1"),mx(p+".shared_experts.w2")},nullptr
        };
        check(hbm5_moe_pack_experts(w.experts,nullptr),"pack routed MXFP4 experts for K64");
        // Device weights are always aligned. Preserve the checkpoint's
        // alignment class separately for the native projection selector.
        const auto alignment=[&](const char* tail) {
            const size_t offset=source.tensors.at(p+tail).offset;
            return unsigned(offset&2 ? 2:offset&4 ? 4:offset&8 ? 8:16);
        };
        const unsigned original=alignment(".routed_expert_down_proj.weight");
        if (alignment(".routed_expert_up_proj.weight")!=original)
            throw std::logic_error("inconsistent MoE projection alignment");
        return {w,single ? nullptr : b(p+".shortcut_moe_reader.read_logit"),
                b(p+".shortcut_moe_pre_norm.weight"),{},original};
    }
};
} // namespace

Weights::Weights(size_t residual_bytes,bool use_turbo,bool model_draft,
                 int mode,const std::string& path,bool draft_fp4,const Options& options,
                 decltype(&hbm5_pack_fp8_mx32) pack_mx):
    turbo(use_turbo),fp8_gdp(use_turbo),fast_moe(false),fast_dense(false),fast_dsa(false) {
    auto start = Clock::now();
    if ((mode && (!model_draft || path.empty())) || (!mode && !path.empty()))
        throw std::invalid_argument("G4 requires the calibrated model shortlist and release path");
    if (!options.valid_execution()) throw std::invalid_argument("invalid execution policy");
    decode_planes=gdp_route::depth(fp8_gdp);
    if (options.precision=="hyper") {
        decode_planes=options.gdp_fp8_layers;
        early_layers=options.submoe_early_layers;
        early_spec=options.submoe_early_spec;
        root_limit=options.submoe_k_root;
        spec_limit=options.submoe_k_spec;
    }
    if (options.loop_steps==2) {
        loop_start=int(pattern.size())-options.loop_tail;
        repeat_gdp=std::count(pattern.begin()+loop_start,pattern.end(),'M');
    }
    if (!options.loop_overlay.empty()) {
        LoopRelease r(options.loop_overlay,options.loop_tail);
        if (r.rank) {
            const size_t bytes=2*(r.norm.size()+r.a.size()+r.b.size())+
                               4*(r.gate.size()+r.scale.size()+r.bias.size())+6*16;
            loop_storage=DeviceBuffer(bytes);
            Carver dst{loop_storage.data(),bytes};
            auto put=[&]<class T>(const std::vector<T>& v)->const T* {
                if (v.empty()) return nullptr;
                auto ptr=dst.take<T>(v.size());
                check(cudaMemcpy(ptr,v.data(),sizeof(T)*v.size(),cudaMemcpyHostToDevice),"install loop tensor");
                return ptr;
            };
            loop={r.rank,put(r.norm),put(r.a),put(r.b),put(r.gate),put(r.scale),put(r.bias)};
            check(cudaStreamSynchronize(nullptr),"complete loop upload");
        }
    }
    overlay.mode=mode;
    const auto model_dir = default_model_path();
    std::unique_ptr<G4Release> release;
    if (mode) release=std::make_unique<G4Release>(path,model_dir,mode);
    overlay.bytes=g4_size(mode,release && release->has_think_adapters);
    const int columns=draft_columns(mode);
    Checkpoint ck(model_dir);
    Layout plan(ck,true);
    if (release) release->replace_base(plan);
    residual_bytes = aligned(residual_bytes,256);
    weight_bytes = plan.bytes + overlay.bytes;
    hot_bytes = residual_bytes + overlay.bytes + plan.hot_bytes;
    overlay_offset = overlay.bytes ? residual_bytes : 0;
    storage = DeviceBuffer(residual_bytes+weight_bytes);
    if (release) {
        Pinned host(overlay.bytes);
        auto* weights=storage.data(residual_bytes);
        stage_g4(*release,ck.tensors.at("mtp_layers.0.router_biases"),overlay,weights,host.data());
        check(cudaMemcpy(weights,host.data(),overlay.bytes,cudaMemcpyHostToDevice),"install G4 overlay");
        check(cudaStreamSynchronize(nullptr),"finish G4 upload");
    }
    auto* base = storage.data(residual_bytes+overlay.bytes);
    std::unique_ptr<Pinned> mappings;
    if (model_draft)
        mappings=std::make_unique<Pinned>(sizeof(int32_t)*columns+sizeof(DraftLookup)*draft_groups);
    upload(plan,base,ck,mappings.get(),release.get());
    release.reset();
    Lookup a{ck,plan,base};
    embedding = a.b("tok_embeddings.weight");
    unembed = a.b("output.weight");
    final_read = a.b("wide_residual_readout.read_logit");
    final_norm = a.b("norm.weight");
    for (const auto& layer : plan.layers) {
        auto p = layer.prefix+".attention";
        Block block{};
        block.layer = layer;
        block.mixer = a.wide(p);
        if (layer.mixer=='M') {
            block.gdp = a.gdp(p);
            // Use the checkpoint payload offset, independent of file header
            // and the new 16-byte-aligned device allocation. A shard boundary
            // may give different alignment classes to the three groups.
            auto alignment=[&](const char* suffix) -> uint8_t {
                size_t offset=ck.tensors.at(p+suffix).offset;
                return (offset&2) ? 2 : (offset&4) ? 4 : (offset&8) ? 8 : 16;
            };
            block.gdp.qkv_alignment=alignment(".wq.weight");
            block.gdp.db_alignment=alignment(".w_decay.weight");
            block.gdp.wo_alignment=alignment(".wo.weight");
        } else {
            block.dsa = a.dsa(p);
            block.dsa.index_k_alignment=(ck.tensors.at(p+".indexer.wk.weight").offset&2) ? 2 : 4;
        }
        if (layer.ffn) block.ffn = a.wide(layer.ffn_prefix+".ffn");
        if (layer.ffn=='E') block.moe = a.moe(layer.ffn_prefix);
        if (layer.ffn=='-') block.dense = {a.mx(layer.ffn_prefix+".ffn.ffn.w1"),
                                         a.mx(layer.ffn_prefix+".ffn.ffn.w2")};
        if (layer.ffn=='E' && layer.index+1>=loop_start)
            tail_moe.push_back(base+plan.at(layer.ffn_prefix+".experts.0.w1.weight"));
        blocks.push_back(std::move(block));
    }
    draft = {a.b("mtp_norm_e.weight"),a.b("mtp_norm_h.weight"),a.b("mtp_norm.weight"),
             a.b("mtp_layers.0.attention_norm.weight"),a.b("mtp_layers.0.ffn_norm.weight"),
             a.mx("mtp_linear"),a.dsa("mtp_layers.0.attention"),a.moe("mtp_layers.0",true)};
    draft.attention.index_k_alignment=
        (ck.tensors.at("mtp_layers.0.attention.indexer.wk.weight").offset&2) ? 2 : 4;
    // Pageable cudaMemcpy may return once the CPU buffer has been staged.
    // Nonblocking compute streams do not implicitly wait for stream zero.
    check(cudaStreamSynchronize(nullptr),"finish binding expert tables");
    // Group-32 conversions consume the uploaded BF16 values. Recurrent
    // coefficients, decay/beta, routers and original quantized pairs are
    // untouched. The full BF16 head stays resident for exact rescoring.
    constexpr size_t head=size_t(vocab)*width;
    const size_t short_head=size_t(columns)*width;
    // Retain the canonical permuted BF16 prompt weights. Replace only
    // the selected layers' optional decode packets, with a single plane.
    const int split_depth=decode_planes;
    const bool mx=options.precision=="hyper" && split_depth>1;
    if (mx && !pack_mx) throw std::invalid_argument("missing MXFP8 packer");
    const size_t projections=split_depth*(gdp_route::plane_bytes+
        (mx ? size_t(width)*HBM5_GDP_OUTPUT/32*34 : 0));
    const size_t gate_bytes=fast_moe ? 0:hbm5_moe_guarded_bytes();
    // Preserve original row-major tensors for prompt kernels. The second
    // layout changes only byte order. Include all 29 shared and 9 DSA layers.
    constexpr size_t tile_elems=size_t(width)*((routed_layers+1)*2*4096+
        (dsa_layers+1)*(2*4096+2*256+512)+4*2*12288+2*width);
    constexpr size_t octet_bytes=size_t(width)*(4*2*12288+9*4096+2*width);
    constexpr size_t tile_bytes=tile_elems/32*33+octet_bytes;
    const size_t packets=size_t(gdp_layers-split_depth)*HBM5_GDP_PACKET_BYTES;
    const bool compact=p8::compact(mx,loop.rank);
    const bool split=p8::split(loop_start);
    constexpr bool fastdraft=false;
    const bool high=compact && loop.rank==256 && loop.scale;
    constexpr size_t up_bytes=width*768/32*34;
    size_t shared_bytes=fastdraft ? 2*p8::plane:0;
    if(high)for(auto& b:blocks)if(b.layer.mixer=='M' && b.layer.index>=loop_start &&
            b.layer.cache>=gdp_layers-decode_planes)
        shared_bytes+=gdp_route::plane_bytes+size_t(width)*HBM5_GDP_OUTPUT/32*34;
    if(compact && p8::dsa())for(auto& b:blocks)if(b.layer.mixer=='*')shared_bytes+=p8::plane;

    // Reserve equal-sized up planes for both targets so the BF16 gate and
    // MXFP8 down matrix always follow at the same byte offsets.
    if(compact)for(auto& b:blocks)if(b.layer.ffn=='E' && p8::shared(b.layer.index))shared_bytes+=2*p8::plane+(p8::up()?up_bytes*2+512*width*2:0);
    const size_t bytes=shared_bytes+packets+tile_bytes+projections+gate_bytes*(routed_layers+1)+head/32*34+short_head+short_head/32+
                       sizeof(int32_t)*columns+(turbo ? 0 : sizeof(VocabNorm)*vocab)+
                       (model_draft ? sizeof(DraftLookup)*draft_groups:0);
    packed=DeviceBuffer(bytes);
    Carver c{packed.data(),packed.size()};
    Stream work;
    DeviceBuffer scratch,packing_errors(sizeof(uint32_t));
    scratch=DeviceBuffer(size_t(HBM5_GDP_PROJECTED)*width*sizeof(BF));
    DrainOnError guard(work);
    packing_errors.clear(work);
    auto convert=[&](const void* src,int n,int k,bool pow2=false) {
        auto* data=c.take<uint8_t>(size_t(n)*k);
        auto* scale=c.take<uint16_t>(size_t(n)*k/32);
        check((pow2 ? pack_mx:hbm5_pack_fp8_b32)(src,data,scale,n,k,work),"pack block-32 FP8 weight");
        return Hbm5Fp8W{data,scale};
    };
    // Keep arena offsets fixed for the comparisons. Scale offset identifies
    // the compressed plane. A nonzero prefix keeps the first q rows in MXFP8.
    auto four=[&](const BF* src,int n,int k,int q) {
        auto* data=c.take<uint8_t>(size_t(n)*k);
        c.take<uint16_t>(size_t(n)*k/32);
        auto* scale=data+size_t(n+q)*k/2;
        if(q)check(pack_mx(src,data,reinterpret_cast<uint16_t*>(scale),q,k,work),"pack WQ");
        check(pack_k32_e2m1(src+q*k,data+q*k,scale+q*k/16,n-q,k,work),"pack K32");
        return Hbm5Fp8W{data,reinterpret_cast<uint16_t*>(scale)};
    };
    auto pack_moe=[&](MoE& moe) {
        if (!fast_moe) {
            auto* slab=c.take<uint8_t>(gate_bytes);
            check(hbm5_pack_moe_guarded(&moe.w,slab,gate_bytes,packing_errors.data<uint32_t>(),work),
                  "pack MoE gate and both latent projections");
            moe.packed_gate=slab;
        }
        // Both modes keep the checkpoint's small down/up pair in native BF16 HMMA.
    };
    for (auto& block:blocks) {
        if (block.layer.mixer=='M') {
            auto& a=block.gdp;
            const bool plane=block.layer.cache>=gdp_layers-decode_planes;
            if(plane && high && block.layer.index>=loop_start) {
                auto first=convert(a.qkv_gate,HBM5_GDP_PROJECTED,width,true);
                convert(a.output,width,HBM5_GDP_OUTPUT,true);
                a.wo_lanes=const_cast<uint8_t*>(first.data);
            }
            if (plane && compact && (!split || block.layer.cache>=4)) {
                a.qkv_fp8=four(a.qkv_gate,HBM5_GDP_PROJECTED,width,(!split && block.layer.cache>=8)?0:width);
                a.wo_fp8=four(a.output,width,HBM5_GDP_OUTPUT,0);
            } else if (plane) {
                a.qkv_fp8=convert(a.qkv_gate,HBM5_GDP_PROJECTED,width,mx);
                if (mx) a.wo_fp8=convert(a.output,width,HBM5_GDP_OUTPUT,true);
            }
            // All three operations share the upload stream. Conversion consumes
            // the row-major weights before the in-place BF16 permutation.
            auto permute=[&](const BF* src,int n,int k) {
                check(hbm5_gdp_pack_bf16(const_cast<BF*>(src),n,k,scratch.data(),
                                          scratch.size(),work),"pack BF16 GDP");
            };
            permute(a.qkv_gate,HBM5_GDP_PROJECTED,width);
            if (!plane) {
                a.packet=c.take<uint8_t>(HBM5_GDP_PACKET_BYTES);
                check(gdp::pack_model_packet(a.qkv_alignment,a.qkv_gate,a.packet,HBM5_GDP_PACKET_BYTES,scratch.data(),
                        scratch.size(),packing_errors.data<uint32_t>(),work),"prepare lossless GDP packet");
            }
            permute(a.output,width,HBM5_GDP_OUTPUT);
        }
        if (block.layer.ffn=='E') pack_moe(block.moe);
    }
    pack_moe(draft.moe);
    auto& v=vocabulary_head;
    v.target=compact?four(unembed,vocab,width,split?32768:0):convert(unembed,vocab,width);
    v.bf16=unembed;
    auto* data=c.take<uint8_t>(short_head);
    auto* scale=c.take<uint8_t>(short_head/32);
    auto* ids=c.take<int32_t>(columns);
    v.columns=columns;
    // Keep the original packing arena offsets. D8 reads only the first half
    // of the reserved byte plane, with all 65,536 shortlist IDs unchanged.
    v.packed4=mode==3 && draft_fp4;
    auto* reverse=model_draft ? c.take<DraftLookup>(draft_groups):nullptr;
    auto* norm=turbo ? nullptr:c.take<VocabNorm>(vocab);
    v.draft={data,scale};
    v.ids=ids;
    v.norm=norm;
    if (model_draft) {
        v.inverse=reverse;
        check(cudaMemcpyAsync(ids,mappings->data(),mappings->size(),cudaMemcpyHostToDevice,work),
              "upload bidirectional draft map");
    } else {
        check(hbm5_quantize(unembed,data,scale,shortlist,width,work),"pack MXFP8 draft ranks");
    }
    check(prepare_vocabulary(v,ids,norm,work),"initialize vocabulary map and error bounds");
    auto tile=[&](Hbm5Mx8 src,int n,int k) {
        auto* d=c.take<uint8_t>(size_t(n)*k);
        auto* f=c.take<uint8_t>(size_t(n)*k/32);
        check(hbm5_mx8_tile_weights(src,d,f,n,k,work),"tile MXFP8 for decode");
        return Hbm5Mx8{d,f};
    };
    auto octets=[&](Hbm5Mx8 raw,Hbm5Mx8 tiled,int n,int k) {
        auto* d=c.take<uint8_t>(size_t(n)*k);
        check(hbm5_pack_mx_octet(raw,tiled,d,n,k,packing_errors.data<uint32_t>(),work),
              "pack MXFP8 octets");
        return Hbm5Mx8{d,tiled.scale};
    };
    auto tile_ffn=[&](Hbm5FeedForward f,int h) {
        return Hbm5FeedForward{tile(f.w1,h,width),tile(f.w2,width,h)};
    };
    auto tile_moe=[&](MoE& moe) {
        moe.tiled=moe.w;
        moe.tiled.shared=tile_ffn(moe.w.shared,4096);
    };
    auto tile_dsa=[&](DSA& a) {
        a.tiled_q=tile(a.q,4096,width);
        a.tiled_k=tile(a.k,256,width);
        a.tiled_v=tile(a.v,256,width);
        a.tiled_o=tile(a.o,width,4096);
        a.oct_o=octets(a.o,a.tiled_o,width,4096);
        a.tiled_index_q=tile(a.index_q,512,width);
    };
    auto extra_wo=[&](DSA& a) {
        auto* d=c.take<uint8_t>(p8::plane);
        if(d!=a.tiled_index_q.scale+512*width/32)throw std::logic_error("WO offset");
        check(pack_ffn_k32_e2m1(a.o,{d,d+p8::matrix/2},width,4096,work),"compact WO");
    };
    for (auto& block:blocks) {
        if (block.layer.mixer!='M') {
            tile_dsa(block.dsa);
            if(compact && p8::dsa())extra_wo(block.dsa);
        }
        if (block.layer.ffn=='E') {
            tile_moe(block.moe);
            if(compact && p8::shared(block.layer.index)) {
                // Additional contiguous decode planes follow tiled W2 scales.
                auto* a=c.take<uint8_t>(2*p8::plane);
                if(a!=block.moe.tiled.shared.w2.scale+p8::matrix/32)throw std::logic_error("shared plane offset");
                auto pack=[&](Hbm5Mx8 raw,uint8_t* d,int n,int k){
                    check(pack_ffn_k32_e2m1(raw,{d,d+p8::matrix/2},n,k,work),"compact shared");
                };
                pack(block.moe.w.shared.w1,a,4096,width);
                pack(block.moe.w.shared.w2,a+p8::plane,width,4096);
                if(p8::up()) {
                    if(!split)four(static_cast<const BF*>(block.moe.w.up),width,768,0);
                    else convert(block.moe.w.up,width,768,true);
                    auto* gate=c.take<uint16_t>(512*width);
                    check(pack_router_bf16(block.moe.w.gate,gate,work),"pack BF16 router");
                    convert(block.moe.w.down,768,width,true);
                }
            }
        }
        if (block.layer.ffn=='-') {
            block.tiled_dense=tile_ffn(block.dense,12288);
            block.oct_dense={octets(block.dense.w1,block.tiled_dense.w1,12288,width),
                             octets(block.dense.w2,block.tiled_dense.w2,width,12288)};
        }
    }
    for (auto& b:blocks) {
        auto fit=[&](Hbm5FeedForward raw,Hbm5FeedForward dst,int h) {
            check(pack_ffn_k32_e2m1(raw.w1,dst.w1,h,width,work),"fit W1");
            check(pack_ffn_k32_e2m1(raw.w2,dst.w2,width,h,work),"fit W2");
        };
        if(compact && b.layer.ffn=='-'){
            // Use the octet reservation. Keep tiled prefill weights intact.
            for(auto* w:{&b.oct_dense.w1,&b.oct_dense.w2})w->scale=w->data+12288*width/2;
            fit(b.dense,b.oct_dense,12288);
        }
    }
    tile_moe(draft.moe);
    if(fastdraft) {
        auto* d=c.take<uint8_t>(2*p8::plane);
        check(pack_ffn_k32_e2m1(draft.moe.w.shared.w1,{d,d+p8::matrix/2},4096,width,work),"draft W1");
        d+=p8::plane;
        check(pack_ffn_k32_e2m1(draft.moe.w.shared.w2,{d,d+p8::matrix/2},width,4096,work),"draft W2");
    }
    tile_dsa(draft.attention);

    draft.tiled_linear=tile(draft.linear,width,2*width);
    draft.oct_linear=octets(draft.linear,draft.tiled_linear,width,2*width);
    if(fastdraft) {
        draft.oct_linear.scale=draft.oct_linear.data+width*width;
        check(pack_ffn_k32_e2m1(draft.linear,draft.oct_linear,width,2*width,work),"draft linear");
    }
    if (c.cursor!=bytes) throw std::logic_error("incomplete packed weight layout");
    work.wait();
    uint32_t errors=0;
    check(cudaMemcpy(&errors,packing_errors.data(),sizeof(errors),cudaMemcpyDeviceToHost),
          "read projection packing errors");
    if (errors) throw std::runtime_error(turbo ? "invalid MXFP8 octet layout"
                                               : "MoE gate has non-BF16 coefficients");
    weight_bytes+=bytes;
    load_s = std::chrono::duration<double>(Clock::now()-start).count();
}
} // namespace hbm5::native
