#pragma once
#include "checkpoint.hpp"
#include "backend.hpp"
#include "resources.hpp"
#include "vocab.hpp"
#include "../../moe/m5_moe.h"
#include "../../quant_gemm/m5_tiles.h"
#include "../../gdp/gdp.h"
#include "../../dsa/dsa.h"

namespace hbm5::native {
using BF = uint16_t;
struct Connection {
    const BF *read, *norm, *write, *retention;
    Hbm5WideRead input(void* normed, uint8_t* data=nullptr, uint8_t* scale=nullptr) const {
        return {read,norm,normed,data,scale};
    }
    Hbm5WideWrite update(const void* u, void* output, const void* extra=nullptr) const {
        return {u,extra,write,retention,output};
    }
};
struct GDP {
    const BF *qkv_gate, *decay_beta, *conv, *norm, *output;
    const float *a_log, *dt_bias;
    Hbm5Fp8W qkv_fp8{}, wo_fp8{};
    uint8_t qkv_alignment=16, db_alignment=16, wo_alignment=16;
    void* packet=nullptr;
    void* wo_lanes=nullptr;
};
struct DSA {
    Hbm5Mx8 q,k,v,o,index_q;
    const BF *index_k, *index_weights, *q_norm, *q_bias, *k_norm, *k_bias;
    uint8_t index_k_alignment=4;
    Hbm5Mx8 tiled_q{}, tiled_k{}, tiled_v{}, tiled_o{}, tiled_index_q{}, oct_o{};
};
struct MoE {
    Hbm5MoeWeights w;
    const BF *shortcut, *norm;
    Hbm5MoeTurbo turbo{};
    unsigned source_alignment=16;
    Hbm5MoeWeights tiled{};
    const void* packed_gate=nullptr;
    Hbm5Fp8W lane_down{};
};
struct Block {
    Layer layer;
    Connection mixer, ffn;
    GDP gdp;
    DSA dsa;
    Hbm5FeedForward dense, tiled_dense{}, oct_dense{};
    MoE moe;
};
struct Draft {
    const BF *norm_e, *norm_h, *norm, *attn_norm, *ffn_norm;
    Hbm5Mx8 linear;
    DSA attention;
    MoE moe;
    Hbm5Mx8 tiled_linear{}, oct_linear{};
};
struct G4Weights {
    struct Step {
        const BF *norm_e{},*norm_h{},*norm_out{},*a{},*b{};
        const float* bias{};   // selection only, original bias plus step delta
    };
    struct Light { const BF *mix{},*up{},*gate{},*norm{}; };
    int mode{};
    size_t bytes{};
    std::array<Step,16> steps{};
    bool dual=false;
    bool refined{},v2{};
    const BF *fuse{}, *in{}, *conv{}, *query{}, *lag_bias{}, *out{};
    const BF *down[2]{}, *up[2]{};
    const BF* trunk{};
    std::array<Light,7> lite{};
    std::array<std::array<int,3>,16> wide{};
    std::array<std::array<int,3>,8> nodes{};
};
struct LoopWeights {
    int rank{};
    const BF *norm{}, *a{}, *b{};
    const float *gate{}, *scale{}, *bias{};
};
struct Weights {
    LoopWeights loop{};
    DeviceBuffer loop_storage;
    int decode_planes{}, early_layers{}, early_spec{};
    int repeat_gdp{}, loop_start=72, root_limit=10, spec_limit=10;
    std::vector<uint8_t*> tail_moe;
    G4Weights overlay{};
    DeviceBuffer storage,packed;
    bool turbo=false;
    // Keep the target-head precision separate from body packing and dispatch.
    // All switches are immutable for the lifetime of the uploaded checkpoint.
    const bool fp8_gdp, fast_moe, fast_dense, fast_dsa;
    VocabWeights vocabulary_head{};
    std::vector<Block> blocks;
    const BF *embedding=nullptr, *unembed=nullptr, *final_read=nullptr, *final_norm=nullptr;
    Draft draft{};
    size_t weight_bytes=0, hot_bytes=0, overlay_offset=0;
    double load_s=0;
    // The streaming residual buffer directly precedes hot weights in the same allocation.
    explicit Weights(size_t residual_bytes,bool use_turbo=false,bool model_draft=false,
                     int drafter_overlay=0,const std::string& drafter_path={},bool draft_fp4=false,const Options& options={},
                     decltype(&hbm5_pack_fp8_mx32) pack_mx=nullptr);
};
} // namespace hbm5::native
