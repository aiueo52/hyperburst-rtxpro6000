#pragma once

#include <cuda_runtime_api.h>
#include <new>

// The C ABI previously exported opaque projection handles. Keep create and
// destroy for old standalone clients. Native Phase 2 kernels are stateless,
// use the stream provided by the caller and allocate no library workspace.
struct Hbm5GdpProjection {
    static cudaError_t destroy(Hbm5GdpProjection* context) {
        delete context;
        return cudaSuccess;
    }
    static cudaError_t create(Hbm5GdpProjection** out) {
        if (!out) return cudaErrorInvalidValue;
        *out=new(std::nothrow) Hbm5GdpProjection{};
        return *out ? cudaSuccess : cudaErrorMemoryAllocation;
    }
};
