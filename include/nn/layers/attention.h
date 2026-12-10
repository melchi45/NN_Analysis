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
#pragma once

#include <vector>

#include "nn/layers/linear.h"
#include "nn/module.h"

namespace nn {

class CausalSelfAttention : public Layer {
public:
    CausalSelfAttention(int n_embd, int n_head, Rng& rng, const std::string& name = "attn");

    void configure(real attn_pdrop, bool rope, real rope_theta = real(10000));
    void set_rng(Rng* rng) { rng_ = rng; }
    bool rope() const { return rope_; }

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
    Tensor qkv_out_;    // [B, T, 3C] (q and k rotated when rope)
    Tensor att_;        // [B, NH, T, T] softmax probabilities
    Tensor drop_mask_;  // [B, NH, T, T] when dropout was applied
};

}  // namespace nn
