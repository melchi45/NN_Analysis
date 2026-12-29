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
// Generation with 16-bit weights (6.34): W is a kept 16-bit copy on the GPU;
// x (float, on the GPU) is rounded to W's format for the product, y is float.
Tensor linear_forward_hw(const Tensor& x, HalfTensor& W, const Tensor* b, int O);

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

// --- GPU KV cache (generation) ------------------------------------------------

// Where the new rows of one generation step go, uploaded once per step and
// read by every layer. Sequence s keeps the keys and values of all layers in
// one device buffer bases[s] of [L][2][cap][C] floats. New row r belongs to
// sequence seq[r], fills cache row slot[r] (and attends to rows 0..slot[r])
// and has absolute position pos[r] (RoPE). The same upload carries the
// token ids[r] and, for learned positions, the position ids pos_ids[r].
// full_rows: attention buffers sized for all cap rows instead of the largest
// slot, so the step can be replayed from a CUDA graph; update() then uploads
// the next step's values into the same buffer (same number of rows).
class KvStep {
public:
    KvStep(const std::vector<real*>& bases, const std::vector<int>& seq, const std::vector<int>& slot,
           const std::vector<long long>& pos, const std::vector<int>& ids, const std::vector<int>& pos_ids,
           int cap, int C, bool full_rows = false);
    ~KvStep();
    void update(const std::vector<real*>& bases, const std::vector<int>& seq, const std::vector<int>& slot,
                const std::vector<long long>& pos, const std::vector<int>& ids, const std::vector<int>& pos_ids);
    KvStep(const KvStep&) = delete;
    KvStep& operator=(const KvStep&) = delete;
    int rows() const { return rows_; }
    size_t koff(int layer) const { return static_cast<size_t>(2 * layer) * cap_ * C_; }
    size_t voff(int layer) const { return koff(layer) + static_cast<size_t>(cap_) * C_; }

    real* const* bases = nullptr;
    const int* seq = nullptr;
    const int* slot = nullptr;
    const long long* pos = nullptr;
    const int* ids = nullptr;
    const int* pos_ids = nullptr;
    int max_rows = 0;  // largest slot + 1 (cap with full_rows)

private:
    std::vector<unsigned char> pack(const std::vector<real*>& bases, const std::vector<int>& seq,
                                    const std::vector<int>& slot, const std::vector<long long>& pos,
                                    const std::vector<int>& ids, const std::vector<int>& pos_ids);
    void* buf_ = nullptr;
    size_t bytes_ = 0;
    size_t nbases_ = 0;
    int rows_ = 0, cap_ = 0, C_ = 0;
    bool full_rows_ = false;
};

// The attention of the step's new rows in layer `layer`: qkv [N, 3C] is
// their projection (q and k are rotated in place when rope), their k and v
// are written into the caches, and the result [N, C] stays on the GPU.
// qkv_bias (optional): the projection's bias, when qkv was computed without it.
Tensor kv_attention(Tensor& qkv, const KvStep& step, int layer, int NH, bool rope, real theta,
                    const Tensor* qkv_bias = nullptr);

// Inference passes that fold a Linear layer's bias into the next element-wise
// step (generation with the GPU KV cache; the same sums as the separate passes).
// y = GELU(y + b) in place.
void bias_gelu_(Tensor& y, const Tensor* b);
// y = (y + b) + x in place (bias and residual); returns LayerNorm(y) with gamma, beta.
Tensor bias_residual_layernorm_(Tensor& y, const Tensor* b, const Tensor& x, const Tensor& gamma,
                                const Tensor& beta, real eps);

// Embedding rows for token ids already on the GPU (e.g. KvStep::ids).
Tensor embedding_forward_ids(const Tensor& W, const int* ids, int n, std::vector<int> out_shape);
// LayerNorm without the values a backward pass needs (inference).
Tensor layernorm_inference(const Tensor& x, const Tensor& gamma, const Tensor& beta, real eps);

// Sliding window: drop row 0 of every layer's keys and values in a cache
// buffer [L, 2, cap, C] that holds `rows` rows (rows 1.. move down by one).
void kv_drop_first(Tensor& cache, int rows);

// Greedy decoding on the GPU: for each row of logits [S, V], the index of its
// largest value, or -1 where that maximum is not unique or a value is not
// finite (cudak::argmax_rows). Only the S indices come back to the host.
std::vector<int> argmax_rows(const Tensor& logits);

// Top-k sampling on the GPU (chapter 6.37): for each row of logits [S, V],
// the values at least its k-th largest (ties with the k-th included), sorted
// by id (cudak::top_k_rows). A row gets no ids when it has more than `cap`
// such values or a value that is not finite. Only these come back to the host.
struct TopKRows {
    std::vector<std::vector<int>> ids;
    std::vector<std::vector<real>> logits;
};
TopKRows top_k_rows(const Tensor& logits, int k, int cap);

}  // namespace dev
}  // namespace nn
