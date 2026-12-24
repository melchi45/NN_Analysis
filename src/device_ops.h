// Device-resident layer operations (CUDA backend, steps 2 and 3). Internal; only
// compiled with NN_USE_CUDA (src/device_ops.cpp).
//
// The rule that decides where an operation runs follows the data: an
// operation runs on the GPU when CUDA is enabled and either its input already
// lives only on the GPU (the previous operation ran there) or its work is at
// least NN_CUDA_MIN_WORK. Element-wise and per-row operations count 64 units
// of work per element, so with the default threshold (2^22) they move to the
// GPU from 65536 elements, the size from which the CPU loops use OpenMP.
#pragma once

#include <vector>

#include "nn/precision.h"
#include "nn/tensor.h"

namespace nn {
namespace dev {

constexpr long long kElementWork = 64;

// The tensor's only current copy is on the GPU.
inline bool device_only(const Tensor& t) { return t.on_device() && !t.on_host(); }

// ops::cuda_enabled(). The first call initializes CUDA, so callers test
// the cheap conditions (device_only, sizes) before it.
bool enabled();
bool prefer(const Tensor& x, long long work);    // see the rule above

// y[N, O] = x[N, I] W^T (+ b), W is [O, I].
Tensor linear_forward(const Tensor& x, const Tensor& W, const Tensor* b, int O);
// dW += dy^T x, db += column sums of dy; returns dx = dy W.
Tensor linear_backward(const Tensor& dy, const Tensor& x, const Tensor& W, Tensor& dW, Tensor* db);

// Mixed precision: the same products with 16-bit x and W (HalfTensor on
// the GPU) and float y. Backward rounds dy to x's format first; dW and db
// stay float.
Tensor linear_forward_half(HalfTensor& x, HalfTensor& W, const Tensor* b, int O);
Tensor linear_backward_half(const Tensor& dy, HalfTensor& x, HalfTensor& W, Tensor& dW, Tensor* db);

// --- Step 3 (ids and targets are uploaded per call: B*T ints) ---------------

// Rows W[ids[k], :] as a tensor of shape out_shape + [d]. ids are checked.
Tensor embedding_forward(const Tensor& W, const std::vector<int>& ids, std::vector<int> out_shape);
// dW[ids[k], :] += dy[k, :]
void embedding_backward(Tensor& dW, const Tensor& dy, const std::vector<int>& ids);

// Softmax cross-entropy: fills probs (device) and returns the mean loss; the
// row losses are summed on the host in row order, like the CPU loop.
// Targets of SoftmaxCrossEntropy::kIgnore (-1) get a zero row and no loss;
// the loss and the gradient are averaged over the `counted` other rows.
double softmax_ce_forward(const Tensor& logits, const std::vector<int>& targets, Tensor& probs, int counted);
Tensor softmax_ce_backward(const Tensor& probs, const std::vector<int>& targets, int counted);

}  // namespace dev
}  // namespace nn
