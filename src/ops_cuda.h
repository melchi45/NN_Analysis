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
size_t device_bytes_peak();  // largest device_bytes_in_use() so far

void copy_to_device(void* dst, const void* src, size_t bytes);
void copy_to_host(void* dst, const void* src, size_t bytes);
void copy_on_device(void* dst, const void* src, size_t bytes);
// Page-locked host memory (cudaHostAlloc): copies from the GPU into it run at
// the bus's speed, without the driver's own staging copy.
void* host_alloc_pinned(size_t bytes);
void host_free_pinned(void* p) noexcept;

// C = op(A) op(B) (+ C when accumulate) on device pointers, column-major as in
// cuBLAS; ta / tb transpose A / B.
void gemm_device(bool ta, bool tb, int m, int n, int k, const real* A, int lda, const real* B, int ldb,
                 real* C, int ldc, bool accumulate);

// The same with 16-bit A and B (fmt 1 = bf16, 2 = fp16) and float C, summed
// in float (cublasGemmEx, tensor cores where the GPU has them). Float builds
// only.
void gemm_device_half(bool ta, bool tb, int m, int n, int k, const void* A, int lda, const void* B, int ldb,
                      real* C, int ldc, bool accumulate, int fmt);

// One generation step as a CUDA graph (chapter 6.33). graph_begin starts
// capturing: until graph_end, kernels and cuBLAS calls are recorded, not run,
// and device blocks come from the graph's own pool. graph_end instantiates
// the graph (false: the capture failed, e.g. a copy on the default stream;
// destroy it and run the step without a graph). graph_launch replays it on
// the same buffers; graph_destroy returns its blocks to the shared cache.
void* graph_begin();
bool graph_end(void* graph);
void graph_launch(void* graph);
void graph_destroy(void* graph);

}  // namespace cuda_detail
}  // namespace ops
}  // namespace nn
