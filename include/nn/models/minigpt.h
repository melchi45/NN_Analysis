// Stage 5: a small GPT (decoder-only transformer language model).
//
//   tokens [B,T] -> token embedding + position embedding     [B,T,C]
//                -> n_layer x TransformerBlock                [B,T,C]
//                -> LayerNorm -> Linear(C, V)                 [B,T,V] logits
//
// Trained with softmax cross-entropy on the next token at *every* position.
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

    static GPTConfig config_from(const std::map<std::string, int>& m);
    const GPTConfig& cfg() const { return cfg_; }
    TransformerBlock& block(int i) { return *blocks_[static_cast<size_t>(i)]; }

private:
    GPTConfig cfg_;
    Embedding wte_;  // token embedding    [V, C]
    Embedding wpe_;  // position embedding [block_size, C]
    std::vector<std::unique_ptr<TransformerBlock>> blocks_;
    LayerNorm ln_f_;
    Linear lm_head_;
};

}  // namespace nn
