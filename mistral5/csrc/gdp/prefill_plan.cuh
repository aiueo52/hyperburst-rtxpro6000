#pragma once
#include <cstdlib>

namespace hbm5::gdp::candidate {
inline bool enabled(const char* key) {
    auto value=std::getenv(key);
    return value && value[0]=='1' && !value[1];
}
// Keep the previously measured compact-WY path for short prefills. The
// optional process-level override also governs workspace calculation.
constexpr int wy_limit=1024;
inline bool direct(int tokens) {
    static const int override_mode=[] {
        const char* value=std::getenv("HBM5_GDP_DIRECT_PREFILL");
        if (!value || !*value) return -1;
        return int(value[0]=='1' && !value[1]);
    }();
    return override_mode<0 ? tokens>wy_limit : override_mode!=0;
}
inline bool staged(int rows) {
    if (rows<=16*64) return false; // no legal verify/decode shape changes
    static const bool value=enabled("HBM5_GDP_STAGED_PREFILL");
    return value;
}
#if defined(__CUDACC__)
#define GDP_PLAN_HD __host__ __device__
#else
#define GDP_PLAN_HD
#endif

// Transpose each 32-column stripe in groups of eight FP32 elements. Each
// lane now reads four adjacent vectors at exactly its previous K indices.
GDP_PLAN_HD constexpr int transpose_col(int j) {
    return (j&~31)+4*(j&7)+(j%32)/8;
}
GDP_PLAN_HD constexpr int source_col(int j) {
    return (j&~31)+(j%32)/4+8*(j&3);
}
GDP_PLAN_HD constexpr int first_tile(int offset,int sequence) {
    return (offset+14*sequence)/8;
}
GDP_PLAN_HD constexpr int pieces(int tokens,int sequences) {
    return (tokens+14*sequences)/8;
}

// A 128 B staging row comprises eight aligned vectors. XOR maps the
// eight simultaneous matrix reads onto eight different 16-byte bank sets.
GDP_PLAN_HD constexpr int stage_vector(int row,int vector) {
    return row*8+(vector^(row&7));
}
// Each x4 matrix load sources two 8-token B fragments, low K then high K.
// Matrix 0/1 serve fragment 2*f and 2/3 serve fragment 2*f+1.
GDP_PLAN_HD constexpr int matrix_vector(int lane,int f,int k) {
    const int row=f*16+(lane&7)+(lane/16)*8;
    return stage_vector(row,k*2+((lane/8)&1));
}

#undef GDP_PLAN_HD
} // namespace hbm5::gdp::candidate
