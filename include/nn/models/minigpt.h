// Stage 5: a small GPT (decoder-only transformer language model).
//
//   tokens [B,T] -> token embedding + position embedding     [B,T,C]
//                -> n_layer x TransformerBlock                [B,T,C]
//                -> LayerNorm -> Linear(C, V)                 [B,T,V] logits
//
// Trained with softmax cross-entropy on the next token at *every* position.
//
// Options:
//   tie_weights  the output projection reuses the token embedding matrix
//                (logits = h · wteᵀ) instead of a separate lm_head.
//   KV cache     begin_generation / continue_generation keep the keys and
//                values of earlier positions, so each new token costs one
//                position instead of re-running the whole context.
#pragma once

#include <memory>
#include <vector>

#include "nn/layers/embedding.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"
#include "nn/layers/transformer_block.h"
#include "nn/models/language_model.h"

namespace nn {

struct GPTConfig {
    int vocab_size = 0;
    int block_size = 64;  // maximum context length T
    int n_layer = 4;
    int n_head = 4;
    int n_embd = 64;
    int tie_weights = 0;  // 1: lm_head shares the weights of wte
};

class MiniGPT : public LanguageModel {
public:
    MiniGPT(const GPTConfig& cfg, Rng& rng);

    // ids: B*T tokens (row-major [B,T]) -> logits [B,T,V]
    Tensor forward(const std::vector<int>& ids, int B, int T);
    void backward(const Tensor& dlogits);

    std::string type() const override { return "gpt"; }
    std::map<std::string, int> config() const override;
    int vocab_size() const override { return cfg_.vocab_size; }
    int context_size() const override { return cfg_.block_size; }
    Tensor next_token_logits(const std::vector<int>& context) override;
    void collect_parameters(std::vector<Parameter*>& out) override;

    // KV-cache generation (see LanguageModel). Within block_size the logits
    // equal next_token_logits() on the same context. When the cache is full,
    // it is rebuilt from the last block_size/2 tokens, so from then on the
    // model sees a shorter context than the recompute path would.
    Tensor begin_generation(const std::vector<int>& prompt) override;
    Tensor continue_generation(int token) override;
    void reset_cache();
    int cache_length() const { return cache_len_; }

    static GPTConfig config_from(const std::map<std::string, int>& m);
    const GPTConfig& cfg() const { return cfg_; }
    TransformerBlock& block(int i) { return *blocks_[static_cast<size_t>(i)]; }

private:
    Tensor head_forward(const Tensor& h);      // [.., C] -> [.., V]
    Tensor head_backward(const Tensor& dlogits);
    // Runs the new tokens through the model using and extending the cache;
    // returns the logits of the last new position [V].
    Tensor forward_incremental(const std::vector<int>& new_ids);

    GPTConfig cfg_;
    Embedding wte_;  // token embedding    [V, C]
    Embedding wpe_;  // position embedding [block_size, C]
    std::vector<std::unique_ptr<TransformerBlock>> blocks_;
    LayerNorm ln_f_;
    std::unique_ptr<Linear> lm_head_;  // null when tie_weights
    Tensor head_in_;                   // cached input of the tied head

    // KV cache: per layer, keys and values of the cached positions [len, C]
    std::vector<std::vector<real>> k_cache_, v_cache_;
    std::vector<int> cache_tokens_;
    int cache_len_ = 0;
};

}  // namespace nn
