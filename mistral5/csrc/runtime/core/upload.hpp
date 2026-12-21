#pragma once
#include "checkpoint.hpp"
#include <cstring>
#include <stdexcept>

namespace hbm5::native {
// CPU copy scheduling is separable from CUDA so every address and span can
// be tested without a device. Batches can cross tensor boundaries, never a
// reserved quantization destination. BF16 extension preserves the exact bits.
struct Segment {
    const uint8_t* src;
    size_t destination, bytes;
    Conversion conversion;
};
struct Transfer {
    size_t begin;
    size_t length;
    std::vector<Segment> segments;
    void fill(uint8_t* out) const {
        size_t filled = 0;
        for (const auto& segment : segments) {
            const size_t start = segment.destination-begin;
            if (start < filled || start > length || segment.bytes > length-start)
                throw std::logic_error("staging overflow");
            if (start != filled) std::memset(out+filled,0,start-filled);
            if (segment.conversion == Conversion::Raw)
                std::memcpy(out+start,segment.src,segment.bytes);
            else {
                for (size_t j=0;j<segment.bytes/4;++j) {
                    uint16_t bf;
                    std::memcpy(&bf,segment.src+2*j,2);
                    const uint32_t f = uint32_t(bf) << 16;
                    std::memcpy(out+start+4*j,&f,4);
                }
            }
            filled = start+segment.bytes;
        }
        if (filled < length) std::memset(out+filled,0,length-filled);
    }
};
inline std::vector<Transfer> transfers(const Layout& layout, size_t cap) {
    if (cap < 16 || cap%16 != 0) throw std::invalid_argument("invalid staging capacity");
    std::vector<Transfer> jobs;
    for (const auto& copy : layout.copies) {
        size_t pos = copy.destination+copy.shift;
        size_t left = copy.tensor->bytes*(copy.conversion==Conversion::Raw ? 1 : 2);
        auto src = copy.tensor->data;
        while (left) {
            // Round each transfer after joining all contiguous payloads,
            // otherwise the next unaligned matrix could overlap its tail.
            if (jobs.empty() || aligned(jobs.back().begin+jobs.back().length)<pos ||
                pos>=jobs.back().begin+cap) {
                const size_t start=pos&~size_t(15);
                if (!jobs.empty() && start<aligned(jobs.back().begin+jobs.back().length))
                    throw std::logic_error("overlapping staging transfer");
                jobs.push_back({start,0,{}});
            }
            auto& op = jobs.back();
            if (pos<op.begin+op.length) throw std::logic_error("overlapping payload");
            op.length=pos-op.begin;
            size_t n = std::min(cap-op.length,left);
            op.segments.push_back({src,pos,n,copy.conversion});
            src += copy.conversion == Conversion::Raw ? n : n/2;
            pos += n;
            left -= n;
            op.length += n;
        }
        if (src != copy.tensor->data+copy.tensor->bytes) throw std::logic_error("incomplete tensor");
    }
    for (auto& job:jobs) job.length=aligned(job.length);
    return jobs;
}
} // namespace hbm5::native
