#pragma once
#include "checkpoint.hpp"
#include "../../gdp/layer.h"
#include <stdexcept>
#include <algorithm>

namespace hbm5::native::gdp_route {
// The immutable cache ordinal counts GDP blocks, independently of
// intervening DSA, dense and expert sublayers in the model.
inline constexpr int suffix=1;
static_assert(gdp_layers==32 && (suffix==1 || suffix==2 || suffix==32));
inline constexpr size_t plane_bytes=size_t(HBM5_GDP_PROJECTED)*width/32*34;
static_assert(plane_bytes==60162048 && HBM5_GDP_PACKET_BYTES==84989952);
inline constexpr int depth(bool turbo) { return turbo?suffix:0; }
inline constexpr bool stores_plane(bool turbo,int ordinal) {
    return ordinal>=gdp_layers-depth(turbo) && ordinal<gdp_layers;
}
inline constexpr bool one_pass(bool turbo,int ordinal,bool prefill) {
    return !prefill && stores_plane(turbo,ordinal);
}

// Successful direct launches are counted once after dispatch. A capture
// only constructs a graph. Backend replay accounting is based on completed
// WHILE iterations and verified predecessor counts, including padded rows.
struct Counts {
    int repeated_gdp{}, hyper_planes{};
    int planes_per_pass(bool turbo) const { return hyper_planes ? hyper_planes : depth(turbo); }
    uint64_t prefill_calls{},prefill_rows{},fp8_calls{},fp8_rows{},bf16_calls{},bf16_rows{};
    uint64_t iterations{},physical_rows{},compact_calls{},compact_rows{};
    void add(bool prefill,bool turbo,int planes,int rows,int rounds=1) {
        if (planes!=(prefill && (!planes || hyper_planes<=1 || rows>64)?0:planes_per_pass(turbo)+std::min(repeated_gdp,planes_per_pass(turbo))) || rows<1 || rounds<1)
            throw std::logic_error("invalid GDP route totals");
        const auto count=uint64_t(rounds);
        if (prefill) {
            compact_calls+=count*planes;
            compact_rows+=count*planes*rows;
            prefill_calls+=count*(gdp_layers+repeated_gdp-planes);
            prefill_rows+=count*(gdp_layers+repeated_gdp-planes)*rows;
        } else {
            fp8_calls+=count*planes;
            fp8_rows+=count*planes*rows;
            bf16_calls+=count*(gdp_layers+repeated_gdp-planes);
            bf16_rows+=count*(gdp_layers+repeated_gdp-planes)*rows;
        }
    }
    void graph(bool turbo,int planes,int rows,int rounds) {
        add(false,turbo,planes,rows,rounds);
        iterations+=rounds;
        physical_rows+=uint64_t(rows)*rounds;
    }
    template<class Emit> void report(bool turbo,uint64_t captured,Emit emit) const {
        emit("gdp_split_depth",planes_per_pass(turbo));
        emit("gdp_split_bytes",planes_per_pass(turbo)*(plane_bytes+(hyper_planes>1 ? size_t(width)*HBM5_GDP_OUTPUT/32*34:0)));
        emit("gdp_split_prefill_compact_calls",compact_calls);
        emit("gdp_split_prefill_compact_rows",compact_rows);
        emit("gdp_split_prefill_bf16_calls",prefill_calls);
        emit("gdp_split_prefill_bf16_rows",prefill_rows);
        emit("gdp_split_decode_fp8_calls",fp8_calls);
        emit("gdp_split_decode_fp8_rows",fp8_rows);
        emit("gdp_split_decode_bf16_calls",bf16_calls);
        emit("gdp_split_decode_bf16_rows",bf16_rows);
        emit("gdp_split_graph_nodes",captured);
        emit("gdp_split_graph_iterations",iterations);
        emit("gdp_split_graph_rows",physical_rows);
    }
};
} // namespace hbm5::native::gdp_route
