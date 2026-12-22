#include "prefill.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace hbm5::native {
bool PrefillPlan::defer(int remaining,int budget) const {
    if (remaining<0 || rows<0 || budget<=0 || rows>budget)
        throw std::logic_error("invalid prefill budget");
    return rows>0 && remaining>budget-rows;
}

void PrefillPlan::append(PrefillMap m,int slot,Radix& arena,Radix::Lease& l,int live_state,
                         const Request& request,int budget) {
    const int length=int(request.prompt.size());
    int first=l.consumed;
    if (first==length || rows==budget) return;
    if (slot<0 || slot>=max_batch || batch>=max_batch || rows>budget || first<0 ||
        first>length || first%page)
        throw std::logic_error("invalid packed prefill row");
    // Nonterminal chunks always leave an absolute page boundary for resume.
    int count=std::min(budget-rows,length-first);
    if (first+count<length) count-=count%page;
    if (!count) return;
    int end=first+count;
    int destination=arena.prepare(l,end,length);
    // A cache hit resumes at the last complete page with a shifted MTP
    // lookahead. Use the same terminal matrix width on the cold single-request
    // path. Fusing a 1..64 row tail into its prefix can change accumulation
    // order, even though a later hit sees exactly the same prompt IDs.
    const int terminal=(length-1)/page*page;
    if (destination>=0) end=l.boundary;
    else if (l.share && first<terminal && end==length) end=terminal;
    sessions[batch]=slot;
    ending[batch]=end;
    context=std::max(context,end);
    m.start[batch]=first;
    m.offset[batch]=rows;
    m.read[batch]=arena.read_slot(l,live_state);
    auto img=std::lower_bound(request.image_positions.begin(),request.image_positions.end(),first);
    auto add_image=[&](int p) {
        if (img==request.image_positions.end() || *img!=p) return -1;
        size_t source=size_t(img-request.image_positions.begin())*width;
        if (images>=2*budget || source+width>request.image_bf16.size())
            throw std::invalid_argument("invalid image embedding map");
        std::memcpy(m.features+size_t(images)*width,request.image_bf16.data()+source,
                    width*sizeof(uint16_t));
        ++img;
        return images++;
    };
    int feature=add_image(first);
    for (int pos=first;pos<end;++pos) {
        m.ids[rows]=request.prompt[pos];
        m.seq[rows]=slot;
        m.position[rows]=pos;
        m.write[rows]=pos+1==end ? live_state:-1;
        if (destination>=0 && pos+1==l.boundary) m.write[rows]=destination;
        m.image[rows]=feature;
        bool valid=pos+1<length;
        m.shift[rows]=valid?request.prompt[pos+1]:0;
        m.past[rows]=valid?pos:-1;
        feature=valid?add_image(pos+1):-1;
        m.next_image[rows]=feature;
        ++rows;
    }
    m.offset[++batch]=rows;
    if (end==length) {
        m.finished[ready]=slot;
        last[ready]=rows-1;
        ++ready;
    }
}
} // namespace hbm5::native
