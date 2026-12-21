#pragma once
#include "../../quant_gemm/m5_quant.h"
#include "g4_math.hpp"
#include "ops.hpp"
#include "vocab.hpp"
#include "../../dsa/prefix.h"

namespace hbm5::native {
// Keep the original host integration surface for callers that implement
// only the 32K draft head, rank-192 adapters and ordered DSA entry points.
// The native engine and the diagnostic probe both bind this entire table
// with strong symbol references before capturing or executing any graph.
struct DecodeKernels {
    decltype(&hbm5_dsa_wide) residual{};
    decltype(&hbm5_dsa_guarded16) output16{};
    decltype(&hbm5_dsa_attend_prefix) prefix{};
    decltype(&hbm5_dsa_forward_selected) selected{};
    decltype(&g4_lora_rank) adapter{};
    decltype(&lite_v2) lite{};
    decltype(&project_draft_columns) head{};
    decltype(&loop_bridge) bridge{};
    decltype(&loop_scale) scale{};
    decltype(&hbm5_pack_fp8_mx32) pack_mx{};
    bool complete() const {
        return residual && output16 && prefix && selected && adapter && lite && head && bridge && scale && pack_mx;
    }
    bool empty() const {
        return !residual && !output16 && !prefix && !selected && !adapter && !lite && !head && !bridge && !scale && !pack_mx;
    }
};
inline constexpr DecodeKernels cuda_decode_kernels() {
    return {hbm5_dsa_wide,hbm5_dsa_guarded16,hbm5_dsa_attend_prefix,hbm5_dsa_forward_selected,
            g4_lora_rank,lite_v2,project_draft_columns,loop_bridge,loop_scale,hbm5_pack_fp8_mx32};
}
} // namespace hbm5::native
