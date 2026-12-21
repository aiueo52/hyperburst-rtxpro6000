#pragma once
#include "gdp.h"
#include <string_view>

namespace hbm5::gdp {
enum class ClusterHead { none, linear, tree, two, wide };
inline constexpr ClusterHead cluster_route(const Hbm5GdpArgs& a,bool supported,const char* flag) {
    if (!supported || (flag && flag[0]=='0' && !flag[1]) || a.use_pdl!=2 || a.offsets)
        return ClusterHead::none;
    if (a.parent_idx && a.tokens==16*a.sequences) return ClusterHead::wide;
    if (a.sequences==1) {
        if (a.tokens==8 && a.parent_idx) return ClusterHead::tree;
        if ((a.tokens==4 || a.tokens==8) && !a.parent_idx) return ClusterHead::linear;
    }
    if (a.sequences==2 && a.tokens==8 && !a.parent_idx) return ClusterHead::two;
    return ClusterHead::none;
}
// Only these specializations acquire the programmatic edge. Match the
// entire specialization name and its single Hbm5GdpArgs parameter.
inline constexpr ClusterHead cluster_symbol(std::string_view s) {
    if (!s.starts_with("_ZN4hbm53gdp")) return ClusterHead::none;
    if (s.ends_with("7local1512decode_localILi4ELi512ELb0ELb0EEEv11Hbm5GdpArgs")) return ClusterHead::linear;
    if (s.ends_with("9wave_wide11decode_wideE11Hbm5GdpArgs")) return ClusterHead::wide;
    if (s.ends_with("6wave1712decode_levelILi3EEEv11Hbm5GdpArgs")) return ClusterHead::tree;
    if (s.ends_with("6wave1611decode_waveE11Hbm5GdpArgs")) return ClusterHead::tree;
    if (s.ends_with("7local1512decode_localILi4ELi512ELb0ELb1EEEv11Hbm5GdpArgs")) return ClusterHead::tree;
    if (s.ends_with("7local1512decode_localILi4ELi256ELb1ELb0EEEv11Hbm5GdpArgs")) return ClusterHead::two;
    return ClusterHead::none;
}
inline constexpr bool cluster_shape(ClusterHead shape,const Hbm5GdpArgs& a,unsigned blocks,unsigned threads,
                                    unsigned cluster) {
    if (shape==ClusterHead::wide) return cluster_route(a,true,nullptr)==shape && cluster==4 &&
        blocks==unsigned(a.sequences*HBM5_GDP_HEADS*4) && threads==1024;
    return shape!=ClusterHead::none && cluster_route(a,true,nullptr)==shape && cluster==4 &&
           blocks==unsigned(a.sequences*HBM5_GDP_HEADS*4) && threads==(shape==ClusterHead::two?256u:512u);
}
bool cluster_input(const void* data,size_t size,const Hbm5GdpArgs& a);
} // namespace hbm5::gdp
