// CUDA kernels of the device-resident path (step 2), in src/cuda_kernels.cu.
// Internal; compiled only with NN_USE_CUDA. All pointers are device pointers
// and all functions throw std::runtime_error when a launch fails.
//
// Each kernel computes the same formula as the CPU loop it replaces (named in
// the comment). Reductions use a fixed order, so results are reproducible
// from run to run, but they are not bit-identical to the CPU loops.
#pragma once

#include <cstddef>

#include "nn/tensor.h"

namespace nn {
namespace cudak {

void fill(real* a, real v, size_t n);                    // Tensor::fill
void add(real* a, const real* b, size_t n);              // Tensor::add_: a += b
void scale(real* a, real s, size_t n);                   // clip_grad_norm
double sum_squares(const real* a, size_t n);             // clip_grad_norm

void bias_add(real* y, const real* b, int N, int O);     // Linear: y[n,:] += b
void col_sum_add(real* acc, const real* x, int N, int O);  // Linear: db += sum_n dy[n,:]

void gelu_forward(real* y, const real* x, size_t n);                         // GELU
void gelu_backward(real* dx, const real* dy, const real* x, size_t n);

// LayerNorm over the last dimension C of N rows (src/layers/layernorm.cpp).
void layernorm_forward(real* y, real* xhat, real* rstd, const real* x, const real* gamma,
                       const real* beta, int N, int C, real eps);
void layernorm_backward(real* dx, const real* dy, const real* xhat, const real* rstd,
                        const real* gamma, int N, int C);
void layernorm_param_grad(real* dgamma, real* dbeta, const real* dy, const real* xhat, int N, int C);

// AdamW update of one parameter tensor (src/optim.cpp).
void adamw(real* p, const real* g, real* m, real* v, size_t n, real lr, real beta1, real beta2,
           double bc1, double bc2, real eps, real wd);

}  // namespace cudak
}  // namespace nn
