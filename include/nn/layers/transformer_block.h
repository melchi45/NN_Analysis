// Pre-LayerNorm transformer block (GPT-2):
//   x = x + Dropout(Attention(LayerNorm(x)))   positions exchange information
//   x = x + Dropout(MLP(LayerNorm(x)))         each position is processed alone
// The MLP is exactly the stage-2 network: Linear(C,4C) -> GELU -> Linear(4C,C).
// Dropout (residual and attention) is active only in training mode with p > 0.
#pragma once

#include "nn/layers/activations.h"
#include "nn/layers/attention.h"
#include "nn/layers/dropout.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"

namespace nn {

class TransformerBlock : public Layer {
public:
    TransformerBlock(int n_embd, int n_head, Rng& rng, const std::string& name = "block");

    // dropout: probability for the attention weights and both residual
    // branches; rope: rotary position embedding in the attention.
    void configure(real dropout, bool rope);
    void set_rng(Rng* rng);
    void set_training(bool on) override;

    Tensor forward(const Tensor& x) override;   // [B, T, C]
    Tensor backward(const Tensor& dy) override;
    void collect_parameters(std::vector<Parameter*>& out) override;
    std::string name() const override { return "TransformerBlock"; }

    // Inference with a KV cache for this block's attention (see
    // CausalSelfAttention::forward_cached). x: [1, Tn, C]. No dropout.
    Tensor forward_cached(const Tensor& x, std::vector<real>& k_cache, std::vector<real>& v_cache,
                          long long pos0);
    // One new token for each of Bn sequences: x is [Bn, 1, C].
    Tensor forward_cached_batch(const Tensor& x, const std::vector<std::vector<real>*>& k_caches,
                                const std::vector<std::vector<real>*>& v_caches,
                                const std::vector<long long>& positions);
    // Several sequences with any number of new tokens each, packed row after
    // row (see CausalSelfAttention::forward_cached_packed).
    Tensor forward_cached_packed(const Tensor& x, const std::vector<std::vector<real>*>& k_caches,
                                 const std::vector<std::vector<real>*>& v_caches,
                                 const std::vector<long long>& positions, const std::vector<int>& counts);
    // The same with the caches in GPU memory (CausalSelfAttention::forward_cached_device).
    Tensor forward_cached_device(const Tensor& x, const dev::KvStep& step, int layer);
    // The same in fewer kernel launches (inference, fp32 products): the caller
    // passes xn = ln1(x), each Linear layer's bias is folded into the next step
    // (kv_append, GELU, residual + LayerNorm), and next(output) is returned in
    // out_n, where next is the following block's ln1 or the final LayerNorm.
    // The same sums in the same order as forward_cached_device.
    // w16: null for float weights, or 16-bit copies of the qkv, proj, fc and
    // fc_proj weights (generation with 16-bit weights, 6.34); the products
    // then round their input to the same format.
    Tensor forward_cached_device_fused(const Tensor& x, const Tensor& xn, const dev::KvStep& step, int layer,
                                       const LayerNorm& next, Tensor& out_n, HalfTensor* const* w16 = nullptr);

    LayerNorm ln1;
    CausalSelfAttention attn;
    Dropout drop_attn;
    LayerNorm ln2;
    Linear fc;
    GELU gelu;
    Linear fc_proj;
    Dropout drop_mlp;
};

}  // namespace nn
