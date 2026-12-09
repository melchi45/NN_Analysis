// Stage 4: character-level MLP language model (Bengio et al., 2003).
//
//   n previous characters -> Embedding (n x D) -> concat (n*D)
//     -> Linear(n*D, H) -> tanh -> Linear(H, V) -> logits of the next char
//
// It is still "just an MLP"; what is new compared with the iris network is
// the token embedding, the softmax over the vocabulary, and training on
// text by predicting the next character.
#pragma once

#include "nn/layers/activations.h"
#include "nn/layers/embedding.h"
#include "nn/layers/linear.h"
#include "nn/models/language_model.h"

namespace nn {

struct CharMLPConfig {
    int vocab_size = 0;
    int context = 8;   // n: number of previous characters
    int embd = 24;     // D: embedding size per character
    int hidden = 256;  // H: hidden units
};

class CharMLP : public LanguageModel {
public:
    CharMLP(const CharMLPConfig& cfg, Rng& rng);

    // ids: B*n context tokens -> logits [B, V]
    Tensor forward(const std::vector<int>& ids, int B);
    void backward(const Tensor& dlogits);

    std::string type() const override { return "char_mlp"; }
    std::map<std::string, int> config() const override;
    int vocab_size() const override { return cfg_.vocab_size; }
    int context_size() const override { return cfg_.context; }
    Tensor next_token_logits(const std::vector<int>& context) override;
    void collect_parameters(std::vector<Parameter*>& out) override;

    static CharMLPConfig config_from(const std::map<std::string, int>& m);

private:
    CharMLPConfig cfg_;
    Embedding emb_;
    Linear fc1_;
    Tanh act_;
    Linear fc2_;
    int B_ = 0;
};

}  // namespace nn
