#include "policy.hpp"
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace hbm5::native {

Hardware::Hardware() {
    size_t min_vram_gb = 80;
    if (const char* raw = std::getenv("HBM5_MIN_VRAM_GB"); raw && *raw) {
        char* end = nullptr;
        unsigned long parsed = std::strtoul(raw, &end, 10);
        if (end == raw || *end != '\0' || parsed == 0 || parsed > 1024)
            throw std::runtime_error("HBM5_MIN_VRAM_GB must be a positive integer");
        min_vram_gb = size_t(parsed);
    }
    check(cudaGetDevice(&index),"selected GPU");
    check(cudaGetDeviceProperties(&gpu,index),"GPU properties");
    check(cudaMemGetInfo(&free_before,&total),"initial GPU memory");
    auto gpu_summary = [&]() {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "GPU " << index << " (" << gpu.name << ", CC " << gpu.major << "." << gpu.minor
            << ", total " << (double(total) / GiB) << " GiB, free " << (double(free_before) / GiB) << " GiB)";
        return oss.str();
    };
    if (gpu.major!=12 || gpu.minor!=0)
        throw std::runtime_error("expected an SM120a (compute capability 12.0) Blackwell GPU, got " + gpu_summary() +
                                 "; set CUDA_VISIBLE_DEVICES to an SM120a GPU if present");
    if (total<48*GiB || free_before<48*GiB)
        throw std::runtime_error("insufficient single-GPU VRAM on " + gpu_summary() +
                                 ": this engine loads the full model onto one GPU without multi-GPU sharding or CPU offload "
                                 "(requires ~65.5-70.3 GiB free VRAM)");
    if (total<min_vram_gb*GiB)
        throw std::runtime_error("insufficient total GPU VRAM on " + gpu_summary() +
                                 " (below " + std::to_string(min_vram_gb) +
                                 " GiB; override floor via HBM5_MIN_VRAM_GB if single-GPU free VRAM is at least 65.5-70.3 GiB)");
}
size_t Hardware::consumed() const {
    size_t avail,size;
    check(cudaMemGetInfo(&avail,&size),"resident GPU memory");
    return avail<free_before?free_before-avail:0;
}

Persist::Persist(const Hardware& hw,const DeviceBuffer& storage,size_t hot,cudaStream_t stream,
                 size_t overlay_offset,size_t overlay_bytes,bool d6,int cap_mib)
    :stream_(stream) {
    const auto& p=hw.gpu;
    if (p.persistingL2CacheMaxSize<=0 || p.accessPolicyMaxWindowSize<=0 || hot>storage.size())
        throw std::runtime_error("persisting L2 unavailable");
    size_t length=std::min({hot,size_t(p.accessPolicyMaxWindowSize),128*MiB});
    size_t reserve=std::min({length,size_t(p.persistingL2CacheMaxSize),size_t(cap_mib)*MiB});
    check(cudaDeviceGetLimit(&previous_,cudaLimitPersistingL2CacheSize),"previous L2 reserve");
    try {
        check(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,reserve),"reserve L2");
        check(cudaDeviceGetLimit(&reserved_,cudaLimitPersistingL2CacheSize),"actual L2 reserve");
        if (!reserved_) throw std::runtime_error("L2 reservation was zero");
        // D6 benefits from hinting its entire adapter pool. The larger
        // LiteTree pool competes with six shortlist scans, so retain the
        // same distributed hint as stock for that overlay.
        if (overlay_bytes) {
            if (overlay_offset>hot || overlay_bytes>hot-overlay_offset)
                throw std::invalid_argument("overlay outside the hot prefix");
            if (d6) {
                length=std::min(length,reserved_);
                const size_t end=overlay_offset+overlay_bytes;
                window_offset=overlay_bytes>=length ? overlay_offset :
                              end<=length ? 0 : end-length;
            }
            // Address range covered by the hint. Actual hits are not known.
            if (overlay_offset<window_offset+length)
                overlay_covered=std::min(overlay_bytes,window_offset+length-overlay_offset);
        }
        window={storage.data(window_offset),length,std::min(1.f,float(reserved_)/float(length)),
                cudaAccessPropertyPersisting,cudaAccessPropertyStreaming};
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow=window;
        check(cudaStreamSetAttribute(stream_,cudaStreamAttributeAccessPolicyWindow,&attr),
              "bind hot projections and residuals");
        active_=true;
    } catch (...) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,previous_);
        throw;
    }
}
Persist::~Persist() {
    if (!active_) return;
    cudaStreamAttrValue clear{};
    cudaStreamSetAttribute(stream_,cudaStreamAttributeAccessPolicyWindow,&clear);
    cudaCtxResetPersistingL2Cache();
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,previous_);
}
} // namespace hbm5::native
