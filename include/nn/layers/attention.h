// Multi-head causal self-attention (GPT style).
//
//   q, k, v = split(x Wqkv)                   x: [B, T, C]
//   per head h:  att = softmax(q k^T / sqrt(hs) + causal_mask)   [T, T]
//                out_h = att v
//   y = concat(out_h) Wproj
//
// The causal mask lets position t attend only to positions <= t, so the model
// can be trained to predict every next token of a sequence in one pass.
//
// Options (configure()):
//   attn_pdrop  dropout on the attention weights (training mode only)
//   rope        rotary position embedding: q and k of position p are rotated
//               by angles p * theta^(-2i/hs) before the dot product, so the
//               score depends only on the relative distance between positions
//
// CUDA builds: when the qkv product ran on the GPU (or the attention is large
// enough), RoPE, the scores, the softmax, dropout and the weighted sum run on
// the GPU too (src/cuda_kernels.cu), and so does backward. Attention dropout
// then uses the GPU masks described in dropout.h. Generation with the KV
// cache runs on the CPU (forward_cached*) or, with the caches in GPU memory,
// on the GPU (forward_cached_device).
#pragma once

#include <vector>

#include "nn/layers/linear.h"
#include "nn/module.h"

namespace nn {

namespace dev {
class KvStep;  // src/device_ops.h (CUDA builds)
}

class CausalSelfAttention : public Layer {
public:
    CausalSelfAttention(int n_embd, int n_head, Rng& rng, const std::string& name = "attn");

    void configure(real attn_pdrop, bool rope, real rope_theta = real(10000));
    void set_rng(Rng* rng) { rng_ = rng; }
    void set_training(bool on) override {
        Layer::set_training(on);
        qkv.set_training(on);
        proj.set_training(on);
    }
    bool rope() const { return rope_; }
    real rope_theta() const { return rope_theta_; }
    int n_head() const { return NH_; }

    Tensor forward(const Tensor& x) override;   // [B, T, C] -> [B, T, C]
    Tensor backward(const Tensor& dy) override;
    void collect_parameters(std::vector<Parameter*>& out) override;
    std::string name() const override { return "CausalSelfAttention"; }

    Linear qkv;   // C -> 3C
    Linear proj;  // C -> C

    // Attention weights of the last forward pass: [B, n_head, T, T]
    const Tensor& attention() const { return att_; }

    // Inference with a KV cache (batch size 1, no backward, no dropout).
    // x holds the Tn new positions [1, Tn, C]; k_cache / v_cache hold the
    // keys and values of the positions seen so far (row-major [rows, C]) and
    // are extended by Tn rows. pos0 is the absolute position of the first
    // new token (only used by RoPE). New position t attends to every cached
    // row and to the new positions up to itself. Same arithmetic as forward().
    Tensor forward_cached(const Tensor& x, std::vector<real>& k_cache, std::vector<real>& v_cache,
                          long long pos0);

    // Batched single-token step: x is [Bn, 1, C], one new token per sequence,
    // each with its own cache and absolute position.
    Tensor forward_cached_batch(const Tensor& x, const std::vector<std::vector<real>*>& k_caches,
                                const std::vector<std::vector<real>*>& v_caches,
                                const std::vector<long long>& positions);

    // General form of the two above: several sequences, each with its own
    // cache and any number of new tokens. x holds the new rows of all
    // sequences one after another (rows() == sum of counts); sequence s owns
    // counts[s] rows starting at absolute position positions[s]. The qkv and
    // output projections run once over all rows; each sequence attends only to
    // its own cache. Every output row equals forward_cached() on that
    // sequence alone, bit for bit (the projections compute rows independently).
    Tensor forward_cached_packed(const Tensor& x, const std::vector<std::vector<real>*>& k_caches,
                                 const std::vector<std::vector<real>*>& v_caches,
                                 const std::vector<long long>& positions, const std::vector<int>& counts);

    // The same as forward_cached_packed() with the caches in GPU memory (CUDA
    // builds): x [.., C] holds the new rows on the GPU, `step` says which
    // cache and row each one goes to, `layer` selects this layer's part of the
    // cache buffers. The output stays on the GPU.
    Tensor forward_cached_device(const Tensor& x, const dev::KvStep& step, int layer);

    // Rotate (or inverse-rotate) one head vector of size hs for position pos.
    static void rope_rotate(real* v, int hs, long long pos, real theta, bool inverse);

private:
    // Softmax-weighted sum for one query over cache rows [0, rows).
    void attend_cached(const real* q, const std::vector<real>& k_cache,
                       const std::vector<real>& v_cache, int rows, int h, real* out) const;

    int C_, NH_;
    int B_ = 0, T_ = 0;
    real attn_pdrop_ = 0;
    bool rope_ = false;
    real rope_theta_ = real(10000);
    Rng* rng_ = nullptr;
    bool drop_applied_ = false;
    bool on_device_ = false;            // the last forward() ran on the GPU
    unsigned long long drop_seed_ = 0;  // its dropout mask (GPU hash seed)
    Tensor qkv_out_;    // [B, T, 3C] (q and k rotated when rope)
    Tensor att_;        // [B, NH, T, T] softmax probabilities
    Tensor drop_mask_;  // [B, NH, T, T] when dropout was applied
};

}  // namespace nn
