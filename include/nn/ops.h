// Low-level kernels. These are the hot loops of training; they are written
// as plain loops and parallelized with OpenMP when it is enabled.
//
// With -DNN_USE_CUDA=ON, linear_forward / linear_backward run their matrix
// products on the GPU with cuBLAS when N*I*O >= cuda_min_work(); smaller
// products, and builds without CUDA, use the CPU loops. The GPU results agree
// with the CPU loops to rounding, but are not bit-identical to them.
#pragma once

#include <string>

#include <cstdint>

#include "nn/precision.h"
#include "nn/tensor.h"

namespace nn {
namespace ops {

// y[N,O] = x[N,I] * W[O,I]^T + b[O]      (b may be null)
void linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O);

// dx[N,I]  = dy[N,O] * W[O,I]            (overwritten, skipped if dx is null)
// dW[O,I] += dy^T * x                    (accumulated)
// db[O]   += sum_n dy[n,:]               (accumulated, skipped if db is null)
void linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                     int N, int I, int O);

// Mixed precision on the CPU (p is bf16 or fp16): x and W hold 16-bit values
// of format p; the products sum in float. Backward rounds dy to p as it reads
// it and does not compute db (Linear sums the unrounded dy).
//   y[N,O]   = x W^T + b
//   dx[N,I]  = dy W          (overwritten, skipped if dx is null)
//   dW[O,I] += dy^T x
void linear_forward_half(real* y, const uint16_t* x, const uint16_t* W, const real* b, int N, int I, int O,
                         Precision p);
void linear_backward_half(real* dx, real* dW, const real* dy, const uint16_t* x, const uint16_t* W, int N, int I,
                          int O, Precision p);

// Numerically stable softmax of one row: out = softmax(in / temperature)
void softmax_row(const real* in, real* out, int n, real temperature = real(1));

// Number of OpenMP threads (1 when built without OpenMP)
int num_threads();

// --- CUDA backend ---------------------------------------------------------
// cuda_compiled():  the library was built with NN_USE_CUDA.
// cuda_available(): compiled, and a GPU and cuBLAS could be initialized
//                   (initializes them on the first call).
// set_cuda_enabled(): turn the GPU path on/off at run time. Default: on;
//                   the environment variable NN_CUDA=0 turns it off.
// set_cuda_min_work(): smallest N*I*O sent to the GPU (smaller products stay
//                   on the CPU, where copying to the GPU would cost more than
//                   it saves). Default 2^22; environment NN_CUDA_MIN_WORK.
// cuda_gemm_calls(): matrix products run on the GPU so far.
// cuda_tensor_downloads() / cuda_tensor_uploads(): copies of whole tensors
//                   between host and GPU so far (Tensor's own copies; token
//                   ids, targets and the loss are not tensors and not
//                   counted). Used to check that activations stay on the GPU.
// backend_info():   one line describing the backend, for program output.
// cuda_synchronize(): wait until all queued GPU work has finished. GPU
//                   operations return before the GPU is done, so timing
//                   code calls this before reading the clock. No-op
//                   without a usable GPU.
bool cuda_compiled();
bool cuda_available();
void set_cuda_enabled(bool on);
bool cuda_enabled();
void set_cuda_min_work(long long n);
long long cuda_min_work();
long long cuda_gemm_calls();
long long cuda_tensor_downloads();
long long cuda_tensor_uploads();
long long cuda_peak_bytes();  // most GPU memory held by tensors at one time so far (0 without CUDA)
std::string backend_info();
void cuda_synchronize();

}  // namespace ops
}  // namespace nn
