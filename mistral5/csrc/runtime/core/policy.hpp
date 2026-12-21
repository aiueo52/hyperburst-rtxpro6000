#pragma once
#include "backend.hpp"
#include "resources.hpp"

namespace hbm5::native {
struct Hardware {
    cudaDeviceProp gpu{};
    size_t free_before=0,total=0;
    int index=0;
    Hardware();
    size_t consumed() const;
};
class Persist {
    size_t previous_{}, reserved_{};
    cudaStream_t stream_;
    bool active_=false;
public:
    cudaAccessPolicyWindow window{};
    size_t window_offset=0,overlay_covered=0;
    Persist(const Hardware& hw,const DeviceBuffer& storage,size_t hot,cudaStream_t,
            size_t overlay_offset=0,size_t overlay_bytes=0,bool d6=false,int cap_mib=128);
    ~Persist();
    Persist(const Persist&)=delete;
    Persist& operator=(const Persist&)=delete;
    size_t reserved() const { return reserved_; }
};
} // namespace hbm5::native
