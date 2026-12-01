// The CUDA runtime calls this library uses, mapped to HIP when compiled with hipcc, so
// one source builds for NVIDIA and AMD GPUs.
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuGetLastError hipGetLastError
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemset hipMemset
#define gpuMemcpy hipMemcpy
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#else
#include <cuda_runtime.h>
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuGetLastError cudaGetLastError
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemset cudaMemset
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#endif

namespace exn {
constexpr int THREADS = 128;
inline unsigned blocks(int64_t n) { return (unsigned)((n + THREADS - 1) / THREADS); }
// Wait for the launches and report the first error, as an int for the C API.
inline int finish() {
    gpuError_t e = gpuGetLastError();
    if (e != gpuSuccess) return (int)e;
    return (int)gpuDeviceSynchronize();
}
}  // namespace exn
