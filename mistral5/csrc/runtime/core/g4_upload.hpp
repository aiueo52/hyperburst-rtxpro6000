#pragma once
#include <cmath>
#include <cstring>
#include "g4_release.hpp"
#include "weights.hpp"

namespace hbm5::native {
inline size_t g4_size(int mode,bool dual=false) {
    static_assert(G4Release::adapter_bytes%(256*6)==0 && G4Release::lite_bytes%256==0);
    if (mode==1) return G4Release::adapter_bytes;
    if (mode==2) return G4Release::adapter_bytes/6+G4Release::lite_bytes;
    constexpr size_t step8=(3*width+256*3*width)*sizeof(BF)+expert_count*sizeof(float);
    constexpr size_t lite2=52793856;
    static_assert(step8%256==0 && lite2%256==0);
    if (mode==3) return (dual?16:8)*step8;
    if (mode==4) return step8+lite2;
    if (mode==0) return 0;
    throw std::invalid_argument("invalid G4 mode");
}

// Stage an immutable view of the selected layers into the persisting window.
// LiteTree needs the real d=0 block but no d>0 LoRA, router or expert tables.
// The ID mapping uses the existing separate shortlist allocation.
inline void stage_g4(const G4Release& src,const Tensor& router,G4Weights& dst,
                     uint8_t* device,uint8_t* host) {
    if (!device || !host || !dst.mode || dst.bytes!=g4_size(dst.mode,src.has_think_adapters) ||
        router.type!=DType::F32 || router.bytes!=expert_count*sizeof(float) ||
        router.shape!=std::vector<size_t>{expert_count})
        throw std::invalid_argument("invalid G4 staging layout");
    if ((!src.v2 && dst.mode>2) || (src.v2 && dst.mode==2) ||
        src.columns!=draft_columns(dst.mode))
        throw std::invalid_argument("drafter mode disagrees with release");
    dst.nodes=src.v2 ? src.small:src.plans.at(dst.mode-1);
    dst.wide=src.v2 ? src.wide:src.wide_plans.at(dst.mode-1);
    dst.refined=src.refined;
    dst.v2=src.v2;
    Carver c{device,dst.bytes};
    dst.dual=src.has_think_adapters;
    auto* bank=&src.tensors;
    auto bf=[&](const std::string& name) {
        const Tensor& t=bank->at(name);
        if (t.type!=DType::BF16) throw std::logic_error("invalid G4 weight type");
        const size_t off=c.cursor;
        BF* ptr=c.take<BF>(t.bytes/sizeof(BF));
        std::memcpy(host+off,t.data,t.bytes);
        return ptr;
    };
    for (int d=0;d<(dst.mode==1?6:dst.mode==3?(dst.dual?16:8):1);++d) {
        if (d==8) bank=&src.d8_think;
        const std::string p="mtp_step."+std::to_string(d%8)+".";
        auto& s=dst.steps.at(d);
        s.norm_e=bf(p+"norm_e.weight");
        s.norm_h=bf(p+"norm_h.weight");
        s.norm_out=bf(p+"norm_out.weight");
        s.a=bf(p+"linear_lora_a");
        s.b=bf(p+"linear_lora_b");
        const auto& delta=bank->at(p+"router_bias_delta");
        const size_t off=c.cursor;
        s.bias=c.take<float>(expert_count);
        // Fuse only the two FP32 biases. The top-10 mixture still uses the
        // raw sigmoid values. No target or stock MTP parameters are mutated.
        for (int j=0;j<expert_count;++j) {
            float initial,shift;
            std::memcpy(&initial,router.data+j*sizeof(float),sizeof(float));
            std::memcpy(&shift,delta.data+j*sizeof(float),sizeof(float));
            float adjusted=initial+shift;
            if (!std::isfinite(adjusted)) throw std::runtime_error("invalid G4 router bias");
            std::memcpy(host+off+j*sizeof(float),&adjusted,sizeof(float));
        }
    }
    if (dst.mode==2) {
        dst.trunk=bf("lite_trunk");
        for (int d=1;d<6;++d) {
            const std::string p="lite_step."+std::to_string(d)+".";
            dst.lite.at(d-1)={bf(p+"mix"),bf(p+"up"),bf(p+"gate"),bf(p+"norm")};
        }
    }
    if (dst.mode==4) {
        dst.fuse=bf("lite_fuse");
        dst.in=bf("lite_in");
        dst.conv=bf("lite_conv");
        dst.query=bf("lite_query");
        dst.lag_bias=bf("lite_bias");
        dst.out=bf("lite_out");
        for (int i=0;i<2;++i) {
            auto p="lite_block."+std::to_string(i)+".";
            dst.down[i]=bf(p+"down");
            dst.up[i]=bf(p+"up");
        }
        for (int d=1;d<8;++d) {
            auto p="lite_step."+std::to_string(d)+".";
            dst.lite.at(d-1)={bf(p+"mix"),nullptr,bf(p+"gate"),bf(p+"norm")};
        }
    }
    if (c.cursor!=dst.bytes) throw std::logic_error("incomplete G4 upload");
}
} // namespace hbm5::native
