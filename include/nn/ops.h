// Low-level kernels. These are the hot loops of training; they are written
// as plain loops and parallelized with OpenMP when it is enabled.
#pragma once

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

// Numerically stable softmax of one row: out = softmax(in / temperature)
void softmax_row(const real* in, real* out, int n, real temperature = real(1));

// Number of OpenMP threads (1 when built without OpenMP)
int num_threads();

}  // namespace ops
}  // namespace nn
