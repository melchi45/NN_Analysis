// CUDA kernels of the device-resident path (steps 2 and 3), in src/cuda_kernels.cu.
// Internal; compiled only with NN_USE_CUDA. All pointers are device pointers
// and all functions throw std::runtime_error when a launch fails.
//
// Each kernel computes the same formula as the CPU loop it replaces (named in
// the comment). Reductions use a fixed order, so results are reproducible
// from run to run, but they are not bit-identical to the CPU loops.
#pragma once

#include <cstddef>
#include <cstdint>

#include "nn/tensor.h"

namespace nn {
namespace cudak {

void fill(real* a, real v, size_t n);                    // Tensor::fill
void add(real* a, const real* b, size_t n);              // Tensor::add_: a += b
void scale(real* a, real s, size_t n);                   // clip_grad_norm
double sum_squares(const real* a, size_t n);             // clip_grad_norm

void bias_add(real* y, const real* b, int N, int O);     // Linear: y[n,:] += b
void col_sum_add(real* acc, const real* x, int N, int O);  // Linear: db += sum_n dy[n,:]

void gelu_forward(real* y, const real* x, size_t n);
// Inference only (generation with the GPU KV cache), b may be null:
// y[n,:] = GELU(y[n,:] + b);  h[n,:] = (h[n,:] + b) + x[n,:], yn[n,:] = LayerNorm(h[n,:]).
void bias_gelu(real* y, const real* b, int N, int O);
void bias_residual_layernorm(real* h, real* yn, const real* b, const real* x, const real* gamma, const real* beta,
                             int N, int C, real eps);                         // GELU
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

// Mixed precision (nn/precision.h): fmt 1 = bf16, 2 = fp16; rounding to
// nearest, ties to even, as the CPU functions to_half / from_half.
void to_half(uint16_t* dst, const real* src, size_t n, int fmt);
void from_half(real* dst, const uint16_t* src, size_t n, int fmt);

// --- Step 3 -----------------------------------------------------------------
//
// Dropout masks on the GPU. The CPU draws every mask element from the
// training Rng; the GPU path draws one 64-bit seed from it instead and keeps
// element i when hash(seed, i) / 2^53 < 1 - p (splitmix64). Same distribution,
// different masks than the CPU, and still reproducible and resumable, because
// the seed comes from the saved Rng. The mask is never stored: backward
// recomputes it from the seed.

// y = x * mask (Dropout forward; with dy / dx, Dropout backward).
void dropout_apply(real* y, const real* x, size_t n, unsigned long long seed, real p);

// Embedding (src/layers/embedding.cpp): y[k, :] = W[ids[k], :], and
// dW[ids[k], :] += dy[k, :] with the rows added in order k = 0, 1, ...
void embedding_forward(real* y, const real* W, const int* ids, int n, int d);
void embedding_backward(real* dW, const real* dy, const int* ids, int n, int d);

// SoftmaxCrossEntropy (src/loss.cpp): probs = softmax of each row,
// row_loss[n] = -log(probs[n, target[n]] + 1e-12); backward
// g = (probs - onehot(target)) / N.
// A target of -1 (kIgnore) gives a zero probability row, loss 0 and gradient 0;
// the gradient of the other rows is divided by `counted`.
void softmax_ce_forward(real* probs, double* row_loss, const real* logits, const int* targets, int N, int V);
void softmax_ce_backward(real* g, const real* probs, const int* targets, int N, int V, int counted);

// Causal self-attention (src/layers/attention.cpp) on qkv = [B, T, 3C].
// rope(): rotate (inverse: rotate back) q and k of position t in place.
void rope(real* qkv, int B, int T, int C, int NH, real theta, bool inverse);
// att = softmax(q k^T * scale + causal mask) as [B, NH, T, T] (zeros above
// the diagonal), out[B, T, C] = (att * dropout mask) v. p = 0: no dropout.
void attention_forward(real* out, real* att, const real* qkv, int B, int T, int C, int NH, real scale,
                       unsigned long long seed, real p);
// dqkv[B, T, 3C] from dout[B, T, C]; dpre is a [B, NH, T, T] work buffer.
void attention_backward(real* dqkv, real* dpre, const real* dout, const real* att, const real* qkv, int B,
                        int T, int C, int NH, real scale, unsigned long long seed, real p);
// Largest T the attention kernels accept (their rows live in shared memory).
int attention_max_T();

// GPU KV cache (generation): see the comment above k_kv_append in cuda_kernels.cu.
// kv_append rotates q and k of the N new rows (RoPE) and writes their k and v
// into the caches; kv_attend computes the attention output [N, C] of the new
// rows over their caches (max_rows: the largest slot + 1, at most kv_max_rows());
// kv_shift drops the first row of every [cap, C] block (sliding window).
void kv_append(real* qkv, const real* bias, real* const* bases, size_t koff, size_t voff, const int* seq,
               const int* slot, const long long* pos, int N, int C, int NH, bool rope, real theta);
void kv_attend(real* out, const real* qkv, real* const* bases, size_t koff, size_t voff, const int* seq,
               const int* slot, int N, int max_rows, int C, int NH, real scale);
void kv_shift(real* dst, const real* src, int blocks, int cap, int rows, int C);
int kv_max_rows();
int kv_max_head_size();

// Greedy decoding without the logits on the host (chapter 6.36): out[s] is
// the index of the largest of the V values in row s of z [S, V], or -1 when
// that maximum occurs more than once or a value of the row is not finite
// (the cases sample_token_u leaves to its general path).
void argmax_rows(int* out, const real* z, int S, int V);

// Top-k sampling without the logits on the host (chapter 6.37): for row s of
// z [S, V], every value at least the k-th largest (1 <= k <= V; ties with the
// k-th included), as ids[s * cap + i] and vals[s * cap + i] for i below
// min(count[s], cap), in no particular order. count[s] is how many there are
// (it may exceed cap), or -1 when a value of the row is not finite.
void top_k_rows(int* count, int* ids, real* vals, const real* z, int S, int V, int k, int cap);

// The stream for all kernel launches (null: the default stream). Set only by
// ops::cuda_detail::graph_begin / graph_end.
void set_stream(void* stream);

}  // namespace cudak
}  // namespace nn
