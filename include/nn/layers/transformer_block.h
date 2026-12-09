// Pre-LayerNorm transformer block (GPT-2):
//   x = x + Attention(LayerNorm(x))        positions exchange information
//   x = x + MLP(LayerNorm(x))              each position is processed alone
// The MLP is exactly the stage-2 network: Linear(C,4C) -> GELU -> Linear(4C,C).
#pragma once

#include "nn/layers/activations.h"
#include "nn/layers/attention.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"

namespace nn {

class TransformerBlock : public Layer {
public:
    TransformerBlock(int n_embd, int n_head, Rng& rng, const std::string& name = "block");

    Tensor forward(const Tensor& x) override;   // [B, T, C]
    Tensor backward(const Tensor& dy) override;
    void collect_parameters(std::vector<Parameter*>& out) override;
    std::string name() const override { return "TransformerBlock"; }

    // Inference with a KV cache for this block's attention (see
    // CausalSelfAttention::forward_cached). x: [1, Tn, C].
    Tensor forward_cached(const Tensor& x, std::vector<real>& k_cache, std::vector<real>& v_cache);

    LayerNorm ln1;
    CausalSelfAttention attn;
    LayerNorm ln2;
    Linear fc;
    GELU gelu;
    Linear fc_proj;
};

}  // namespace nn
