// Internal interface between ops.cpp and the cuBLAS implementation in
// ops_cuda.cpp (compiled only with NN_USE_CUDA). Not part of the public API.
#pragma once

#include <string>

#include "nn/tensor.h"

namespace nn {
namespace ops {
namespace cuda_detail {

// Initializes the device and cuBLAS once; false if that failed.
bool available();
// Device name and CUDA/cuBLAS versions, or the reason it is unavailable.
std::string description();

// Same contracts as ops::linear_forward / ops::linear_backward. They return
// false (after printing the reason once) if a CUDA call failed; the caller then
// falls back to the CPU loops and the GPU path stays off from then on.
bool linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O);
bool linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                     int N, int I, int O);

long long gemm_calls();
void synchronize();  // cudaDeviceSynchronize; throws on a CUDA error

// --- Device-resident tensors (step 2) --------------------------------------
// These throw std::runtime_error on any CUDA error: once tensors live on the
// GPU there is no copy on the host to fall back to.

// Caching allocator: freed blocks are kept per size and reused, because
// cudaMalloc/cudaFree are far slower than the activations' lifetimes.
void* device_alloc(size_t bytes);
void device_free(void* p, size_t bytes);
size_t device_bytes_in_use();
size_t device_bytes_cached();

void copy_to_device(void* dst, const void* src, size_t bytes);
void copy_to_host(void* dst, const void* src, size_t bytes);
void copy_on_device(void* dst, const void* src, size_t bytes);

// C = op(A) op(B) (+ C when accumulate) on device pointers, column-major as in
// cuBLAS; ta / tb transpose A / B.
void gemm_device(bool ta, bool tb, int m, int n, int k, const real* A, int lda, const real* B, int ldb,
                 real* C, int ldc, bool accumulate);

}  // namespace cuda_detail
}  // namespace ops
}  // namespace nn
