// Device-resident layer operations (CUDA backend, step 2). Internal; only
// compiled with NN_USE_CUDA (src/device_ops.cpp).
//
// The rule that decides where an operation runs follows the data: an
// operation runs on the GPU when CUDA is enabled and either its input already
// lives only on the GPU (the previous operation ran there) or its work is at
// least NN_CUDA_MIN_WORK. Element-wise and per-row operations count 64 units
// of work per element, so with the default threshold (2^22) they move to the
// GPU from 65536 elements, the size from which the CPU loops use OpenMP.
#pragma once

#include "nn/tensor.h"

namespace nn {
namespace dev {

constexpr long long kElementWork = 64;

// The tensor's only current copy is on the GPU.
inline bool device_only(const Tensor& t) { return t.on_device() && !t.on_host(); }

bool enabled();                                  // ops::cuda_enabled()
bool prefer(const Tensor& x, long long work);    // see the rule above

// y[N, O] = x[N, I] W^T (+ b), W is [O, I].
Tensor linear_forward(const Tensor& x, const Tensor& W, const Tensor* b, int O);
// dW += dy^T x, db += column sums of dy; returns dx = dy W.
Tensor linear_backward(const Tensor& dy, const Tensor& x, const Tensor& W, Tensor& dW, Tensor* db);

}  // namespace dev
}  // namespace nn
