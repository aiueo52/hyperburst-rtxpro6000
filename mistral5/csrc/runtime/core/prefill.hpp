#pragma once
#include "backend.hpp"
#include "radix.hpp"
#include <span>
#include <stdexcept>

namespace hbm5::native {
// Host and device metadata have identical layouts. An optional compact BF16
// image matrix follows all map arrays. Only referenced image rows are copied.
struct PrefillMap {
    int32_t *ids,*seq,*position,*write,*shift,*past,*image,*next_image;
    int32_t *read,*start,*offset,*finished;
    uint16_t *features;
    static size_t metadata(int rows,int batch) {
        return aligned((8*rows+4*batch+1)*sizeof(int32_t));
    }
    static size_t bytes(int rows,int batch) {
        return metadata(rows,batch)+size_t(2*rows)*width*sizeof(uint16_t);
    }
    static PrefillMap bind(uint8_t* mem,int n,int b) {
        auto x=reinterpret_cast<int32_t*>(mem);
        auto y=x+8*n;
        return {x,x+n,x+2*n,x+3*n,x+4*n,x+5*n,x+6*n,x+7*n,
                y,y+b,y+2*b,y+3*b+1,reinterpret_cast<uint16_t*>(mem+metadata(n,b))};
    }
};
struct PrefillSpan {
    int first, rows, context;
};
struct PrefillPlan {
    int rows=0, batch=0, images=0, context=0, ready=0;
    std::array<int,max_batch> sessions{},ending{},last{};
    // A new long request must not inherit a smaller chunk solely because
    // another request consumed part of this turn's token budget.
    bool defer(int remaining,int budget) const;
    PrefillSpan span(PrefillMap,int index) const;
    bool collective(PrefillMap m) const {
        if (batch<2 || context>64 || rows<17*batch || rows>64*batch) return false;
        for (int i=0;i<batch;++i) {
            auto bounds=span(m,i);
            if (bounds.rows<17 || bounds.rows>64 || bounds.context!=bounds.rows) return false;
        }
        return true;
    }
    void append(PrefillMap,int slot,Radix&,Radix::Lease&,int live_state,
                const Request&,int budget);
};
inline PrefillSpan PrefillPlan::span(PrefillMap m,int index) const {
    if (index<0 || index>=batch || batch>max_batch || rows<=0 ||
        !m.offset || !m.start || m.offset[0]!=0 || m.offset[batch]!=rows)
        throw std::logic_error("invalid prefill span index");
    int first=m.offset[index], end=m.offset[index+1];
    if (first<0 || end<=first || end>rows || m.start[index]<0 ||
        ending[index]<end-first || ending[index]-(end-first)!=m.start[index] ||
        ending[index]>context)
        throw std::logic_error("invalid prefill span bounds");
    return {first,end-first,ending[index]};
}
} // namespace hbm5::native
