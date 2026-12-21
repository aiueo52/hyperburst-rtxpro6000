#pragma once
#include <cuda_runtime_api.h>
#include <stdint.h>

namespace hbm5::dsa {
// A physical slice may start or end in the middle of a packed prompt.
// Only the original prompt extent determines the prefill contraction.
struct ShortWidths { uint8_t rows[128]; };

inline bool short_widths(ShortWidths& widths,const int32_t* offsets,int count,
                         int first,int rows,int context) {
    if (!offsets || count<2 || count>64 || first<0 || first>64*count ||
        rows<1 || rows>128 || context<17 || context>64 || offsets[0]!=0)
        return false;
    for (int i=0;i<count;++i) {
        int begin=offsets[i],end=offsets[i+1];
        if (end<begin || end>64*count || end-begin<17 || end-begin>context)
            return false;
        int lo=begin>first?begin:first,hi=end<first+rows?end:first+rows;
        for (int t=lo;t<hi;++t) widths.rows[t-first]=uint8_t(end-begin);
    }
    return first+rows<=offsets[count];
}
} // namespace hbm5::dsa
