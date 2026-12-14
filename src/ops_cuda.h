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

}  // namespace cuda_detail
}  // namespace ops
}  // namespace nn
