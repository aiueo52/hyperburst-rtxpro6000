#pragma once
#include <algorithm>
#include "m5_quant.h"
#include "sm120_stripes.cuh"

namespace hbm5::collective {
struct Plan {
    const int32_t* offsets;
    int count,lo,hi;
};
inline bool validate(Plan& out,const Hbm5PrefillRows* spans,int rows) {
    if (!spans || !spans->host_offsets || !spans->device_offsets ||
        (uintptr_t(spans->device_offsets)&3) || spans->count<1 || spans->count>64 ||
        rows<17*spans->count || rows>64*spans->count) return false;
    const auto* at=spans->host_offsets;
    if (at[0]!=0 || at[spans->count]!=rows) return false;
    out={spans->device_offsets,spans->count,64,17};
    for (int i=0;i<spans->count;++i) {
        if (at[i+1]<at[i] || at[i+1]>rows) return false;
        const int length=at[i+1]-at[i];
        if (length<17 || length>64) return false;
        out.lo=std::min(out.lo,length);
        out.hi=std::max(out.hi,length);
    }
    return true;
}
struct Slice {int begin,end,logical;};
__device__ __forceinline__ Slice slice(Plan info,int rows) {
    if (!info.offsets) return {0,rows,info.hi};
    const int base=info.offsets[blockIdx.y], end=info.offsets[blockIdx.y+1];
    return {base,end,end-base};
}
// The accepted interval is partitioned at the only MX8 schedule boundaries.
// Test actual rows so a later change to a split policy cannot silently group
// spans selected by a new non-monotonic rule.
inline bool uniform(const Plan& info,int n,int k) {
    const int first=mx8_plan(info.lo,n,k);
    for (int m=info.lo+1;m<=info.hi;++m)
        if (mx8_plan(m,n,k)!=first) return false;
    return first>0;
}
} // namespace hbm5::collective
