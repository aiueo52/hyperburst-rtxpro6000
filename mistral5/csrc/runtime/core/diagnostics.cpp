#include <optional>
#include "graph.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py=pybind11;
namespace hbm5::native {
namespace {
// Explicit validation interface. No Python callbacks and no torch dependency.
// A probe owns one real native network, target history, and separate MTP history.
struct Output {
    py::dict data;
    int error=0;
    std::vector<std::tuple<void*,const void*,size_t>> reads;
    void add(const char* key,const void* ptr,size_t bytes) {
        auto item=py::bytearray(static_cast<const char*>(nullptr),bytes);
        reads.emplace_back(PyByteArray_AsString(item.ptr()),ptr,bytes);
        data[py::str(key)]=item;
    }
    void transfer(cudaStream_t stream) const {
        for (auto [dst,src,bytes]:reads)
            check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToHost,stream),"read diagnostic tensor");
    }
};

class Probe {
    static constexpr int rows=256, context=4096;
    Options config_;
    const bool turbo_,model_draft_;
    Hardware hw_;
    Stream stream_;
    Cache cache_{1,context/page,verify,stream_};
    Network net_{rows,context,cache_.device,turbo_,model_draft_,0,{},cuda_decode_kernels(),false,config_};
    Persist l2_{hw_,net_.weights().storage,net_.weights().hot_bytes,stream_};
    Options shape_{1,context/page,0,rows,1,1};
    LoopStorage loop_{shape_,cache_.device};
    DeviceBuffer meta_{(rows*4+2)*sizeof(int)}, input_{rows*width*sizeof(BF)};
    DeviceBuffer hidden_{rows*width*sizeof(BF)}, logits_{size_t(rows)*vocab*sizeof(float)};
    DeviceBuffer trace_{size_t(rows)*pattern.size()*streams*width*sizeof(BF)};
    mutable std::mutex lock_;
    int target_len_=0, draft_len_=0;
    size_t resident_=0;
    std::unique_lock<std::mutex> enter() {
        std::unique_lock hold(lock_,std::try_to_lock);
        if (!hold) throw std::logic_error("a probe cannot execute overlapping calls");
        return hold;
    }
    void upload(void* to,const void* from,size_t bytes) {
        check(cudaMemcpyAsync(to,from,bytes,cudaMemcpyHostToDevice,stream_),"probe input");
    }
    void finish(Output& out) {
        out.transfer(stream_);
        check(cudaMemcpyAsync(&out.error,cache_.device.errors,sizeof(out.error),
                              cudaMemcpyDeviceToHost,stream_),"probe error flags");
        stream_.wait();
        if (out.error) throw std::runtime_error("native probe device error "+std::to_string(out.error));
    }
    py::dict apply(const std::vector<int>& ids,bool decode,bool trace,const std::string* incoming) {
        auto hold=enter();
        const bool draft=incoming!=nullptr;
        auto& length=draft?draft_len_:target_len_;
        const int n=int(ids.size());
        size_t elements=size_t(n)*width;
        if (ids.empty() || ids.size()>rows || n+length>context || (decode && n>16) ||
            (draft && incoming->size()!=elements*sizeof(BF)) ||
            !std::all_of(ids.begin(),ids.end(),[](int i){return i>=0 && i<vocab;}))
            throw std::invalid_argument("probe range, token or BF16 input shape mismatch");
        std::vector<int> raw(4*n+2,0);
        std::copy(ids.begin(),ids.end(),raw.begin());
        std::iota(raw.begin()+2*n,raw.begin()+3*n,length);
        std::fill(raw.begin()+3*n,raw.begin()+4*n-1,-1);
        raw[4*n]=length?0:-1;
        raw[4*n+1]=length;
        int* m=meta_.data<int>();
        Batch batch{n,1,length+n,m+n,m+2*n,m+4*n,m+3*n,m+4*n+1,nullptr,!decode};
        Output out;
        out.add("hidden",hidden_.data(),elements*sizeof(BF));
        out.add("logits",logits_.data(),size_t(n)*vocab*sizeof(float));
        BF* t=trace_.data<BF>();
        MtpTrace parts{t,t+2*elements,t+3*elements,t+4*elements,t+5*elements,t+6*elements};
        if (trace && draft) {
            Carver extra{trace_.data(),trace_.size(),7*elements*sizeof(BF)};
            auto matrix=[&](const char* name,BF*& p,int columns) {
                p=extra.take<BF>(size_t(n)*columns);
                out.add(name,p,size_t(n)*columns*sizeof(BF));
            };
            auto packed=[&](const char* name,MtpTrace::Packed& dst,int columns) {
                const size_t count=size_t(n)*columns;
                dst.values=extra.take<uint8_t>(count);
                dst.scales=extra.take<uint8_t>(count/32);
                out.add((std::string(name)+"_e4m3").c_str(),dst.values,count);
                out.add((std::string(name)+"_ue8m0").c_str(),dst.scales,count/32);
            };
            matrix("attention_input",parts.attention_input,width);
            matrix("q",parts.q,4096);
            matrix("k",parts.k,256);
            matrix("v",parts.v,256);
            matrix("pre_wo",parts.pre_wo,4096);
            matrix("shortcut",parts.shortcut,width);
            matrix("input",parts.input,width);
            packed("embed",parts.embed_mx,2*width);
            packed("attention",parts.attention_mx,width);
            packed("wo",parts.wo_mx,4096);
            packed("input",parts.input_mx,width);
            out.add("norm_pair",parts.norm_pair,2*elements*sizeof(BF));
            out.add("linear",parts.linear,elements*sizeof(BF));
            out.add("attention_output",parts.attention,elements*sizeof(BF));
            out.add("post",parts.post,elements*sizeof(BF));
            out.add("routed",parts.routed,elements*sizeof(BF));
            out.add("shared",parts.shared,elements*sizeof(BF));
        } else if (trace) {
            out.add("streams_out",t,pattern.size()*elements*streams*sizeof(BF));
        }
        {
            py::gil_scoped_release release;
            DrainOnError pending(stream_);
            upload(m,raw.data(),raw.size()*sizeof(int));
            if (draft) {
                upload(input_.data(),incoming->data(),incoming->size());
                net_.mtp(batch,m,input_.data<BF>(),hidden_.data<BF>(),stream_,{},trace?&parts:nullptr);
            } else {
                net_.target(batch,m,hidden_.data<BF>(),stream_,{},trace?t:nullptr);
            }
            net_.logits(hidden_.data<BF>(),n,logits_.data<float>(),stream_);
            finish(out);
        }
        out.data["start"]=length;
        out.data["rows"]=n;
        length+=n;
        return out.data;
    }
public:
    Probe(const Options& cfg,bool model_draft):config_(cfg),turbo_(cfg.precision!="normal"),model_draft_(model_draft) {
        std::array<int,context/page> direct;
        DrainOnError pending(stream_);
        std::iota(direct.begin(),direct.end(),0);
        upload(cache_.device.table,direct.data(),sizeof(direct));
        stream_.wait();
        resident_=hw_.consumed();
        if (resident_<(turbo_?45:48)*GiB || net_.weights().weight_bytes<48*GiB)
            throw std::runtime_error("native probe below real-weight memory floor");
    }
    ~Probe() {cudaStreamSynchronize(stream_);}
    void reset() {
        auto hold=enter();
        target_len_=draft_len_=0; // Cache rows overwritten before first causal use.
    }
    py::dict info() const {
        std::unique_lock hold(lock_,std::try_to_lock);
        if (!hold) throw std::logic_error("a probe cannot execute overlapping calls");
        py::dict data;
        data["draft_shortlist"]=model_draft_?"model":"rank";
        data["precision"]=config_.precision;
        data["device"]=hw_.gpu.name;
        data["device_index"]=hw_.index;
        data["capability"]=py::make_tuple(hw_.gpu.major,hw_.gpu.minor);
        data["gpu_sms"]=hw_.gpu.multiProcessorCount;
        data["vram_gib"]=double(resident_)/GiB;
        data["load_s"]=net_.weights().load_s;
        data["weight_bytes"]=net_.weights().weight_bytes;
        data["l2_reserved_bytes"]=l2_.reserved();
        data["l2_window_bytes"]=l2_.window.num_bytes;
        data["l2_hit_ratio"]=l2_.window.hitRatio;
        data["sublayers"]=std::string(pattern);
        data["snapshot_bytes"]=snapshot_bytes;
        data["kv_bytes_per_token"]=kv_bytes;
        int planes=0,packets=0;
        for (const auto& b:net_.weights().blocks) if (b.layer.mixer=='M') {
            const auto& a=b.gdp;
            const bool split=b.layer.cache>=gdp_layers-net_.weights().decode_planes;
            if (!a.qkv_gate || !a.output || bool(a.qkv_fp8.data)!=split ||
                bool(a.qkv_fp8.scale)!=split || bool(a.wo_fp8.data)!=(split && net_.weights().decode_planes>1) ||
                bool(a.wo_fp8.scale)!=bool(a.wo_fp8.data) || bool(a.packet)==split)
                throw std::logic_error("invalid GDP probe storage");
            planes+=int(split)+int(bool(a.wo_fp8.data));packets+=int(!split);
        }
        data["fp8_gdp_matrices"]=planes;
        data["bf16_gdp_packets"]=packets;
        net_.gdp_counts().report(turbo_,0,[&](const char* key,uint64_t v){data[key]=v;});
        return data;
    }
    py::dict target(const std::vector<int>& ids,bool decode,bool trace) {
        return apply(ids,decode,trace,nullptr);
    }
    py::dict mtp(const std::vector<int>& ids,const py::bytes& input,bool trace) {
        std::string bytes=input;
        return apply(ids,false,trace,&bytes);
    }
    // Run the same two target paths on identical real final states. These outputs
    // are used to check candidate coverage and never enter a generation request.
    py::dict heads(const py::bytes& input,float temperature,float top_p,float min_p,int top_k) {
        auto hold=enter();
        constexpr size_t row_bytes=width*sizeof(BF);
        const size_t count=py::len(input);
        if (!count || count%row_bytes || count>verify*row_bytes ||
            !std::isfinite(temperature) || temperature<0 || !(top_p>0 && top_p<=1) ||
            !(min_p>=0 && min_p<=1) || top_k<0 || top_k>vocabulary)
            throw std::invalid_argument("expected 1..4 BF16 rows and a valid sampling policy");
        auto c=loop_.view;
        const int n=int(count/row_bytes);
        int slot=0;
        Sequence seq{1,verify,2,0,0,temperature,top_p,min_p,0,top_k};
        const auto& head=net_.weights().vocabulary_head;
        Output out;
        out.add("full",logits_.data(),n*size_t(vocabulary)*sizeof(float));
        out.add("sampling",c.p.scores,n*size_t(vocabulary)*sizeof(float));
        out.add("draft",c.q.scores,n*size_t(shortlist)*sizeof(float));
        out.add("ids",head.ids,shortlist*sizeof(int32_t));
        out.add("counters",net_.vocab_counts(),sizeof(VocabStats));
        const char* ptr=PyBytes_AS_STRING(input.ptr());
        {
            py::gil_scoped_release release;
            DrainOnError pending(stream_);
            upload(c.slots,&slot,sizeof(slot));
            upload(c.seq,&seq,sizeof(seq));
            upload(input_.data(),ptr,count);
            net_.logits(input_.data<BF>(),n,logits_.data<float>(),stream_);
            net_.target_logits(input_.data<BF>(),n,c.p.scores,c.sampling(),n,stream_);
            net_.draft_logits(input_.data<BF>(),n,c.q.scores,stream_);
            finish(out);
        }
        return out.data;
    }
    // Independent row-major control for either draft map.
    // Never called by Engine. Both heads see the very same BF16 hidden bytes.
    py::dict draft_pair(const py::bytes& input) {
        auto hold=enter();
        constexpr size_t per_row=width*sizeof(BF);
        const size_t count=py::len(input);
        if (!count || count%per_row || count>64*per_row)
            throw std::invalid_argument("expected 1..64 BF16 rows");
        int n=int(count/per_row);
        const auto& head=net_.weights().vocabulary_head;
        const size_t payload=size_t(shortlist)*width;
        const size_t activations=size_t(n)*width;
        DeviceBuffer raw((payload+activations)*33/32),gather;
        std::vector<int32_t> map;
        if (model_draft_) {
            map.resize(shortlist);
            gather=DeviceBuffer(payload*sizeof(BF));
        }
        Carver arena{raw.data(),raw.size()};
        auto* w=arena.take<uint8_t>(payload);
        auto* ws=arena.take<uint8_t>(payload/32);
        auto* x=arena.take<uint8_t>(activations);
        auto* xs=arena.take<uint8_t>(activations/32);
        if (arena.cursor!=raw.size()) throw std::logic_error("draft comparison layout");
        auto* before=logits_.data<float>();
        auto* after=before+size_t(n)*shortlist;
        const Hbm5Mx8 row_major{w,ws},state{x,xs};
        Output out;
        out.add("before",before,n*size_t(shortlist)*sizeof(float));
        out.add("after",after,n*size_t(shortlist)*sizeof(float));
        out.add("ids",head.ids,shortlist*sizeof(int32_t));
        const char* ptr=PyBytes_AS_STRING(input.ptr());
        {
            py::gil_scoped_release release;
            DrainOnError pending(stream_);
            upload(input_.data(),ptr,count);
            auto source=head.bf16;
            if (model_draft_) {
                // Copy contiguous runs following the independently verified
                // ID table. The production gather and tiling kernels are
                // deliberately absent from the row-major reference path.
                check(cudaMemcpyAsync(map.data(),head.ids,map.size()*sizeof(int32_t),
                                      cudaMemcpyDeviceToHost,stream_),"read draft map");
                stream_.wait();
                for (int i=0;i<shortlist;++i)
                    if (unsigned(map[i])>=vocabulary || (i && map[i-1]>=map[i]))
                        throw std::runtime_error("invalid diagnostic draft map");
                for (int i=0,j;i<shortlist;i=j) {
                    j=i+1;
                    while (j<shortlist && map[j]==map[j-1]+1) ++j;
                    check(cudaMemcpyAsync(gather.data<BF>()+size_t(i)*width,
                                          head.bf16+size_t(map[i])*width,(j-i)*per_row,
                                          cudaMemcpyDeviceToDevice,stream_),"gather draft control");
                }
                source=gather.data<BF>();
            }
            check(hbm5_quantize(source,w,ws,shortlist,width,stream_),"row-major draft control");
            check(hbm5_quantize(input_.data(),x,xs,n,width,stream_),"row-major draft activation");
            check(hbm5_mxfp8_linear(&state,&row_major,before,n,shortlist,width,1,stream_),
                  "row-major draft projection");
            net_.draft_logits(input_.data<BF>(),n,after,stream_);
            finish(out);
        }
        return out.data;
    }
    py::dict sampler(const py::bytes& reference,float temperature,float top_p,float min_p,
                     uint64_t seed,int position,bool compact,int top_k) {
        auto hold=enter();
        constexpr size_t bytes=size_t(vocab)*sizeof(float);
        const size_t qbytes=size_t(compact?shortlist:vocab)*sizeof(float)*max_draft;
        if (py::len(reference)!=qbytes+verify*bytes || !std::isfinite(temperature) ||
            top_k<0 || top_k>vocabulary ||
            temperature<0 || !(top_p>0 && top_p<=1) || !(min_p>=0 && min_p<=1) ||
            position<1 || position>max_length-verify)
            throw std::invalid_argument("expected three draft then four target logit rows");
        auto c=loop_.view;
        std::array<Sample,max_draft+verify> decisions{};
        if (compact) {
            c.q.columns=shortlist;
            c.q.ids=net_.weights().vocabulary_head.ids;
            c.q.inverse=net_.weights().vocabulary_head.inverse;
        }
        Sequence seq{position,verify,2,0,0,temperature,top_p,min_p,seed,top_k};
        int slot=0;
        const char* ptr=PyBytes_AS_STRING(reference.ptr());
        Output out;
        out.add("draft",c.q.scores,qbytes);
        if (compact) out.add("ids",c.q.ids,shortlist*sizeof(int32_t));
        out.add("target",c.p.scores,verify*bytes);
        {
            py::gil_scoped_release release;
            DrainOnError pending(stream_);
            upload(c.slots,&slot,sizeof(slot));
            upload(c.seq,&seq,sizeof(seq));
            upload(c.q.scores,ptr,qbytes);
            upload(c.p.scores,ptr+qbytes,verify*bytes);
            for (int i=0;i<max_draft;++i)
                check(sample_distributions(c.sampling(),c.draft_step(i),c.work,
                                           Purpose::Draft,i,{},stream_),"probe draft sampling");
            check(sample_distributions(c.sampling(),c.p,c.work,Purpose::Target,0,c.q,stream_),
                  "probe target sampling");
            check(cudaMemcpyAsync(decisions.data(),c.q.rows,max_draft*sizeof(Sample),
                                  cudaMemcpyDeviceToHost,stream_),"draft choices");
            check(cudaMemcpyAsync(decisions.data()+max_draft,c.p.rows,verify*sizeof(Sample),
                                  cudaMemcpyDeviceToHost,stream_),"target choices");
            finish(out);
        }
        py::list rows_out;
        for (auto& row:decisions) {
            py::dict d;
            d["mass"]=row.total;
            d["argmax"]=row.best.id;
            d["draw"]=row.draw;
            d["accepted"]=bool(row.accepted);
            d["cutoff"]=row.cutoff;
            rows_out.append(d);
        }
        out.data["rows"]=rows_out;
        return out.data;
    }
};
} // namespace
void register_diagnostics(py::module_& m) {
    py::class_<Probe>(m,"NativeProbe",py::release_gil_before_calling_cpp_dtor())
        .def(py::init([](std::string precision,std::string draft_shortlist,
                         int root,std::optional<int> spec_opt,std::optional<float> mass_opt,std::optional<float> tau_opt,int steps,int tail,const std::string& overlay,
                         std::optional<int> early_opt,int early_spec,std::optional<float> beta_opt,std::optional<int> planes_opt){
            if (draft_shortlist!="rank" && draft_shortlist!="model")
                throw std::invalid_argument("draft_shortlist must be rank or model");
            const int spec=spec_opt.value_or(precision=="hyper"?5:4);
            const float mass=mass_opt.value_or(precision=="hyper"?0.9f:0.86f);
            const float tau=tau_opt.value_or(precision=="hyper"?0.07f:0.1f);
            const int early=early_opt.value_or(precision=="hyper"?4:0);
            const float beta=beta_opt.value_or(precision=="hyper"?0.5f:1.f);
            const int planes=planes_opt.value_or(precision=="hyper"?32:1);
            Options cfg;
            cfg.precision=precision;
            cfg.submoe_k_root=root;
            cfg.submoe_k_spec=spec;
            cfg.submoe_mass=mass;
            cfg.submoe_tau_cold=tau;
            cfg.submoe_early_layers=early;
            cfg.submoe_early_spec=early_spec;
            cfg.submoe_beta=beta;
            cfg.gdp_fp8_layers=planes;
            cfg.loop_steps=steps;
            cfg.loop_tail=tail;
            cfg.loop_overlay=overlay;
            if (!cfg.valid_execution()) throw std::invalid_argument("invalid probe settings");
            py::gil_scoped_release release;
            return std::make_unique<Probe>(cfg,draft_shortlist=="model");
        }), py::arg("precision")="normal",py::arg("draft_shortlist")="model",
            py::arg("submoe_k_root")=6,py::arg("submoe_k_spec")=py::none(),py::arg("submoe_mass")=py::none(),
            py::arg("submoe_tau_cold")=py::none(),py::arg("loop_steps")=1,py::arg("loop_tail")=8,
            py::arg("loop_overlay")="",py::arg("submoe_early_layers")=py::none(),
            py::arg("submoe_early_spec")=8,py::arg("submoe_beta")=py::none(),py::arg("gdp_fp8_layers")=py::none())
        .def("info",&Probe::info)
        .def("reset",&Probe::reset)
        .def("target",&Probe::target,py::arg("ids"),py::kw_only(),
             py::arg("decode")=false,py::arg("trace")=false)
        .def("mtp",&Probe::mtp,py::arg("ids"),py::arg("hidden_bf16"),py::kw_only(),py::arg("trace")=false)
        .def("draft_pair",&Probe::draft_pair,py::arg("hidden_bf16"))
        .def("heads",&Probe::heads,py::arg("hidden_bf16"),py::arg("temperature")=0.f,
             py::arg("top_p")=1.f,py::arg("min_p")=.005f,py::arg("top_k")=0)
        .def("sampler",&Probe::sampler,py::arg("logits_f32"),py::arg("temperature"),
             py::arg("top_p"),py::arg("min_p"),py::arg("seed"),py::arg("position"),
             py::arg("compact")=false,py::arg("top_k")=0);
}
} // namespace hbm5::native
