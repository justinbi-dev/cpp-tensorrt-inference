#pragma once
#include <cuda_runtime_api.h>

#include <memory>
#include <type_traits>

#include "utils/cuda_check.hpp"

// Deleters must not throw: they run during stack unwinding.
struct CudaStreamDeleter {
    void operator()(cudaStream_t s) const noexcept { cudaStreamDestroy(s); }
};
struct CudaEventDeleter {
    void operator()(cudaEvent_t e) const noexcept { cudaEventDestroy(e); }
};
struct CudaFreeDeleter {
    void operator()(void* p) const noexcept { cudaFree(p); }
};
struct CudaFreeHostDeleter {
    void operator()(void* p) const noexcept { cudaFreeHost(p); }
};
struct CudaGraphDeleter {
    void operator()(cudaGraph_t g) const noexcept { cudaGraphDestroy(g); }
};
struct CudaGraphExecDeleter {
    void operator()(cudaGraphExec_t e) const noexcept { cudaGraphExecDestroy(e); }
};

using CudaStream = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, CudaStreamDeleter>;
using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, CudaEventDeleter>;
using DeviceBuffer = std::unique_ptr<void, CudaFreeDeleter>;
using PinnedHostBuffer = std::unique_ptr<void, CudaFreeHostDeleter>;
using CudaGraph = std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, CudaGraphDeleter>;
using CudaGraphExec = std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, CudaGraphExecDeleter>;

// Each factory hands the handle to its owner right after creation succeeds,
// so there's no point where a raw handle can leak.
inline CudaStream makeStream(unsigned flags = cudaStreamDefault, int priority = 0) {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithPriority(&s, flags, priority));
    return CudaStream(s);
}
inline CudaEvent makeEvent() {
    cudaEvent_t e = nullptr;
    CUDA_CHECK(cudaEventCreate(&e));
    return CudaEvent(e);
}
inline DeviceBuffer makeDeviceBuffer(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    return DeviceBuffer(p);
}
inline PinnedHostBuffer makePinnedHostBuffer(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMallocHost(&p, bytes));
    return PinnedHostBuffer(p);
}
inline PinnedHostBuffer makeMappedHostBuffer(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped));
    return PinnedHostBuffer(p);
}