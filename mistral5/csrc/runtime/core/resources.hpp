#pragma once

#include "checkpoint.hpp"
#include <cuda_runtime_api.h>
#include <exception>
#include <stdexcept>
#include <utility>

namespace hbm5::native {
inline void check(cudaError_t rc, const char* where) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(where) + " failed: " + cudaGetErrorString(rc));
}

class Stream {
    cudaStream_t stream_{};
public:
    Stream() { check(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking),"create stream"); }
    ~Stream() { if(stream_) cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return stream_; }
    void wait() const { check(cudaStreamSynchronize(stream_),"stream boundary"); }
};

// Declare after the last host buffer used by an asynchronous copy. A failed
// enqueue can leave earlier transfers outstanding. The successful path still
// has exactly the explicit checked boundaries selected by the caller.
class DrainOnError {
    cudaStream_t stream_;
    const int depth_ = std::uncaught_exceptions();
public:
    explicit DrainOnError(cudaStream_t s) noexcept : stream_(s) {}
    DrainOnError(const DrainOnError&) = delete;
    DrainOnError& operator=(const DrainOnError&) = delete;
    ~DrainOnError() noexcept {
        if (std::uncaught_exceptions()>depth_) (void)cudaStreamSynchronize(stream_);
    }
};

class DeviceBuffer {
    uint8_t* ptr_{};
    size_t bytes_{};
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n):bytes_(n) {
        if (!n) throw std::invalid_argument("zero GPU allocation");
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_),n),"device allocation");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { std::swap(ptr_,other.ptr_); std::swap(bytes_,other.bytes_); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        std::swap(ptr_,other.ptr_); std::swap(bytes_,other.bytes_); return *this;
    }
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }
    size_t size() const { return bytes_; }
    template<class T=uint8_t> T* data(size_t byte_offset=0) const {
        if (byte_offset >= bytes_ || byte_offset % alignof(T)) throw std::out_of_range("device offset");
        return reinterpret_cast<T*>(ptr_+byte_offset);
    }
    void clear(cudaStream_t s) { check(cudaMemsetAsync(ptr_,0,bytes_,s),"clear device buffer"); }
};

class Pinned {
    uint8_t* ptr_{};
    size_t bytes_;
public:
    explicit Pinned(size_t n):bytes_(n) {
        check(cudaHostAlloc(reinterpret_cast<void**>(&ptr_),n,cudaHostAllocPortable),"allocate pinned buffer");
    }
    ~Pinned() { if (ptr_) cudaFreeHost(ptr_); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    template<class T=uint8_t> T* data() const { return reinterpret_cast<T*>(ptr_); }
    size_t size() const { return bytes_; }
};

struct Carver {
    uint8_t* base;
    size_t size;
    size_t cursor = 0;
    template<class T> T* take(size_t count) {
        if (cursor>size || count>(size-cursor)/sizeof(T)) throw std::out_of_range("workspace overflow");
        auto* p = reinterpret_cast<T*>(base+cursor);
        cursor += aligned(count*sizeof(T));
        return p;
    }
};
} // namespace hbm5::native
