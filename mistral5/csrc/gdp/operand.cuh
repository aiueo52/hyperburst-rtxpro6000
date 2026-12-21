#pragma once
#include <cstddef>
#include <cstdlib>

namespace hbm5::gdp::operand {
inline bool packed_decode(int rows) {
    if (rows>32) return false;
    static const bool installed=[] {
        auto name=std::getenv("HBM5_GDP_PACKED_X");
        return name && name[0]=='1' && !name[1];
    }();
    return installed;
}

#ifdef __CUDACC__
#define GDP_OPERAND_HD __host__ __device__
#else
#define GDP_OPERAND_HD
#endif
// One B register vector per lane, in increasing token order. Small
// requests never allocate or materialize a padded eighth row. For bf16,
// each vector is two 32-bit words; for hi+lo E4M3, four 32-bit words.
GDP_OPERAND_HD constexpr int vector_id(int n,int row,int block,int part) {
    return (((block/4)*n+row)*4+block%4)*4+part;
}
GDP_OPERAND_HD constexpr int scale_id(int n,int row,int block) {
    return ((block/4)*n+row)*4+block%4;
}
#undef GDP_OPERAND_HD
} // namespace hbm5::gdp::operand
