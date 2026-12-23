#include "project.h"
#include "../quant_gemm/m5_projection.h"
#include <algorithm>

namespace {
constexpr size_t projected=HBM5_GDP_PROJECTED, logits=HBM5_GDP_LOGITS, pre_wo=HBM5_GDP_OUTPUT;
constexpr size_t row=projected+logits+pre_wo;
constexpr size_t ticket_bytes(size_t n) { return ((n+7)/8)*sizeof(unsigned); }

bool valid_read(const Hbm5WideRead& r) {
    return r.read_logit && r.norm && (r.normed || r.data) && bool(r.data)==bool(r.scale);
}
bool aligned(const void* p,size_t n) { return !(reinterpret_cast<uintptr_t>(p)&(n-1)); }
bool vector_reader(const Hbm5WideRead& r) {
    return aligned(r.norm,8) && aligned(r.normed,8) && aligned(r.data,4);
}
bool valid_turbo(Hbm5Fp8W w) {
    return w.data && w.scale && aligned(w.data,16) && aligned(w.scale,4);
}
} // namespace

extern "C" size_t hbm5_gdp_blas_workspace_bytes() { return 0; }

extern "C" cudaError_t hbm5_gdp_blas_destroy(Hbm5GdpProjection* ctx) {
    return Hbm5GdpProjection::destroy(ctx);
}

extern "C" cudaError_t hbm5_gdp_blas_create(Hbm5GdpProjection** out) {
    return Hbm5GdpProjection::create(out);
}

extern "C" size_t hbm5_gdp_layer_workspace_bytes(int tokens,int sequences,int prefill) {
    const size_t wy=hbm5_gdp_prefill_workspace_bytes(tokens,sequences);
    if (!wy || (prefill!=0 && prefill!=1) || (!prefill && tokens>16*sequences)) return 0;
    const size_t t=size_t(tokens);
    // The widest decode pack uses four E4M3 digit bytes, one
    // exponent byte and one reduction mantissa byte per activation.
    // The same space holds the prefill workspace at disjoint times.
    const size_t rows=std::min(t,size_t(512));
    const size_t pairs=((rows+1)&~size_t(1))*3072*5;
    const size_t staging=std::max({t*(2*3072+96),rows*3072*6,pairs});
    return t*row*sizeof(uint16_t)+256+std::max(prefill ? wy : 0,staging)+ticket_bytes(t);
}

static cudaError_t run_layer(const Hbm5GdpLayer *layer,int prefill,void *workspace,
                             size_t bytes,cudaStream_t stream,bool grouped,void* packet=nullptr,void* wo_lanes=nullptr,
                             bool specialized=false) {
    if (!layer || !workspace || !aligned(workspace,16) || !layer->streams_in ||
        !layer->reader.normed || !valid_read(layer->reader) || !layer->w_decay_beta ||
        (layer->shortcut && !valid_read(*layer->shortcut)) ||
        (layer->next && !valid_read(*layer->next)) ||
        !layer->writer.streams_out || !layer->writer.write_logit || !layer->writer.retention_logit ||
        layer->writer.extra_update || layer->writer.update)
        return cudaErrorInvalidValue;
    const bool mx=layer->packed_bf16==hbm5::gdp::decode_mx32;
    const bool split=mx || layer->packed_bf16==hbm5::gdp::decode_b32;
    if (!split && unsigned(layer->packed_bf16)>1)
        return cudaErrorInvalidValue;
    const bool turbo=layer->qkv_fp8.data || layer->qkv_fp8.scale ||
                     layer->wo_fp8.data || layer->wo_fp8.scale;
    if (split) {
        if ((prefill && (!mx || layer->core.tokens>64 || layer->core.sequences!=1)) || grouped || !layer->decode_rms || packet || wo_lanes ||
            !aligned(layer->streams_in,8) || !vector_reader(layer->reader) ||
            (layer->shortcut && !vector_reader(*layer->shortcut)) ||
            (layer->next && !vector_reader(*layer->next)) ||
            layer->w_qkv_gate || !valid_turbo(layer->qkv_fp8) ||
            (mx ? (layer->w_o || !valid_turbo(layer->wo_fp8)) :
                  (!layer->w_o || !aligned(layer->w_o,16) || layer->wo_fp8.data || layer->wo_fp8.scale)))
            return cudaErrorInvalidValue;
    } else if (turbo) {
        if ((prefill && layer->decode_rms) || !valid_turbo(layer->qkv_fp8) ||
            !valid_turbo(layer->wo_fp8) || layer->packed_bf16!=0)
            return cudaErrorInvalidValue;
    } else if ((prefill && layer->decode_rms) || !layer->w_qkv_gate || !layer->w_o ||
               (layer->packed_bf16 && (!aligned(layer->w_qkv_gate,16) || !aligned(layer->w_o,16)))) {
        return cudaErrorInvalidValue;
    }
    Hbm5GdpArgs a=layer->core;
    const int n=a.tokens;
    const size_t need=hbm5_gdp_layer_workspace_bytes(n,a.sequences,prefill);
    if (!need || bytes<need || (prefill && a.parent_idx)) return cudaErrorInvalidValue;
    auto* qkv=static_cast<uint16_t*>(workspace);
    auto* db=qkv+n*projected;
    auto* o=db+n*logits;
    auto* tmp=reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(o+n*pre_wo)+255)&~uintptr_t(255));
    auto* tickets=static_cast<uint8_t*>(workspace)+(need-ticket_bytes(n));
    const size_t tmp_bytes=size_t(tickets-tmp);
    auto* ready=reinterpret_cast<unsigned*>(tickets);
    a.qkv_gate=qkv;
    a.decay_beta=db;
    a.pre_wo=o;
    if (grouped) {
        if (!prefill || layer->decode_rms || !a.offsets || !a.error_bits ||
            a.sequences<2 || n<17*a.sequences || n>64*a.sequences ||
            (!turbo && layer->packed_bf16!=1)) return cudaErrorInvalidValue;
        auto e=hbm5::gdp::grouped_input(*layer,a,tmp,ready,stream);
        if (e!=cudaSuccess) return e;
        e=hbm5::gdp::grouped_core(a,stream);
        if (e!=cudaSuccess) return e;
        return hbm5::gdp::grouped_output(*layer,a,ready,stream);
    }
    auto e=hbm5::gdp::project_input(*layer,a,tmp,ready,stream,packet,specialized);
    if (e!=cudaSuccess) return e;
    if (!prefill && turbo && !layer->packed_bf16 && layer->decode_rms &&
        a.tokens==8 && a.sequences==1 && !a.offsets && a.parent_idx && a.use_pdl==2)
        e=hbm5::gdp::decode_fp8_tree(&a,stream);
    // Both producers have the same explicit completion edge. Preserve the
    // validated one-sequence tree schedule independently of WQ storage.
    else if (!prefill && (split || (!turbo && packet && layer->packed_bf16==1)) && layer->decode_rms &&
             a.tokens==8 && a.sequences==1 && !a.offsets && a.parent_idx && a.use_pdl==2)
        e=hbm5::gdp::decode_packet_tree(&a,stream);
    else if (!prefill) e=hbm5_gdp_decode(&a,stream);
    else if (n<HBM5_GDP_PAGE) e=hbm5_gdp_tail(&a,stream);
    else e=hbm5_gdp_prefill(&a,tmp,tmp_bytes,stream);
    if (e!=cudaSuccess) return e;
    return hbm5::gdp::project_output(*layer,a,ready,stream,wo_lanes);
}

extern "C" cudaError_t hbm5_gdp_layer(const Hbm5GdpLayer *layer,int prefill,
                                       void *workspace,size_t bytes,cudaStream_t stream) {
    return run_layer(layer,prefill,workspace,bytes,stream,false);
}
extern "C" cudaError_t hbm5_gdp_layer_grouped(const Hbm5GdpLayer *layer,void *workspace,
                                               size_t bytes,cudaStream_t stream) {
    return run_layer(layer,1,workspace,bytes,stream,true);
}

extern "C" cudaError_t hbm5_gdp_layer_packet(const Hbm5GdpLayer* layer,void* packet,void* workspace,
                                               size_t bytes,cudaStream_t stream) {
    if (!layer || !packet || !aligned(packet,16) || layer->packed_bf16!=1 ||
        !layer->decode_rms || (layer->core.tokens!=4 && layer->core.tokens!=8)) return cudaErrorInvalidValue;
    return run_layer(layer,0,workspace,bytes,stream,false,packet);
}

extern "C" cudaError_t hbm5_gdp_layer_lanes(const Hbm5GdpLayer* layer,void* lanes,void* workspace,
                                              size_t bytes,cudaStream_t stream) {
    if (!layer || !lanes || !aligned(lanes,16) || layer->packed_bf16!=2 ||
        !layer->decode_rms || !hbm5::gdp::has_wq_lanes(layer->core.tokens,layer->qkv_alignment)) return cudaErrorInvalidValue;
    return run_layer(layer,0,workspace,bytes,stream,false,lanes);
}

extern "C" cudaError_t hbm5_gdp_layer_cached(const Hbm5GdpLayer* layer,void* packet,void* wo_lanes,
                                               void* workspace,size_t bytes,cudaStream_t stream) {
    using hbm5::gdp::WoRoute;
    if (!layer || !aligned(wo_lanes,16) || (packet && !aligned(packet,16)) ||
        (packet && packet==wo_lanes)) return cudaErrorInvalidValue;
    const auto route=hbm5::gdp::wo_route(layer->core.tokens,!layer->decode_rms,layer->packed_bf16==2,wo_lanes);
    if (route==WoRoute::original) return cudaErrorInvalidValue;
    // The aligned WQ band also covers some joined WO widths.
    void* input_lanes=hbm5::gdp::has_wq_lanes(layer->core.tokens,layer->qkv_alignment) ? packet:nullptr;
    return run_layer(layer,0,workspace,bytes,stream,false,input_lanes,wo_lanes);
}

cudaError_t hbm5::gdp::layer_model_packet(const Hbm5GdpLayer* layer,void* packet,void* workspace,
                                           size_t bytes,cudaStream_t stream,bool turbo) {
    if (layer && layer->core.tokens==16 && layer->core.parent_idx && layer->core.sequences==1) {
        if (!packet || !aligned(packet,16) || layer->packed_bf16!=1 || !layer->decode_rms)
            return cudaErrorInvalidValue;
        return run_layer(layer,0,workspace,bytes,stream,false,packet,nullptr,turbo);
    }
    if (!layer || layer->core.tokens!=4 || !model_palette(layer->qkv_alignment,packet))
        return hbm5_gdp_layer_packet(layer,packet,workspace,bytes,stream);
    if (layer->packed_bf16!=1 || !layer->decode_rms) return cudaErrorInvalidValue;
    return run_layer(layer,0,workspace,bytes,stream,false,packet,nullptr,true);
}
