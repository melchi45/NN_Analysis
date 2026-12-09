// Multi-head causal self-attention (GPT style).
//
//   q, k, v = split(x Wqkv)                   x: [B, T, C]
//   per head h:  att = softmax(q k^T / sqrt(hs) + causal_mask)   [T, T]
//                out_h = att v
//   y = concat(out_h) Wproj
//
// The causal mask lets position t attend only to positions <= t, so the model
// can be trained to predict every next token of a sequence in one pass.
#pragma once

#include "nn/layers/linear.h"
#include "nn/module.h"

namespace nn {

class CausalSelfAttention : public Layer {
public:
    CausalSelfAttention(int n_embd, int n_head, Rng& rng, const std::string& name = "attn");

    Tensor forward(const Tensor& x) override;   // [B, T, C] -> [B, T, C]
    Tensor backward(const Tensor& dy) override;
    void collect_parameters(std::vector<Parameter*>& out) override;
    std::string name() const override { return "CausalSelfAttention"; }

    Linear qkv;   // C -> 3C
    Linear proj;  // C -> C

    // Attention weights of the last forward pass: [B, n_head, T, T]
    const Tensor& attention() const { return att_; }

    // Inference with a KV cache (batch size 1, no backward).
    // x holds the Tn new positions [1, Tn, C]; k_cache / v_cache hold the
    // keys and values of the positions seen so far (row-major [past, C]) and
    // are extended by Tn rows. New position t attends to all past positions
    // and to the new positions up to itself. Produces the same values as
    // forward() over the full sequence, but costs O(Tn * (past + Tn)).
    Tensor forward_cached(const Tensor& x, std::vector<real>& k_cache, std::vector<real>& v_cache);

private:
    int C_, NH_;
    int B_ = 0, T_ = 0;
    Tensor qkv_out_;  // [B, T, 3C]
    Tensor att_;      // [B, NH, T, T]
};

}  // namespace nn
