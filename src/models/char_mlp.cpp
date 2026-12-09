#include "nn/models/char_mlp.h"

#include <stdexcept>

namespace nn {

CharMLP::CharMLP(const CharMLPConfig& cfg, Rng& rng)
    : cfg_(cfg),
      emb_(cfg.vocab_size, cfg.embd, rng, real(1), "emb"),
      fc1_(cfg.context * cfg.embd, cfg.hidden, rng, true, "fc1"),
      fc2_(cfg.hidden, cfg.vocab_size, rng, true, "fc2") {
    // Small output weights -> initial predictions close to uniform
    // (initial loss ~ ln(V) instead of a confidently wrong guess).
    for (size_t i = 0; i < fc2_.weight.value.size(); ++i) fc2_.weight.value[i] *= real(0.1);
}

Tensor CharMLP::forward(const std::vector<int>& ids, int B) {
    if (static_cast<int>(ids.size()) != B * cfg_.context) {
        throw std::invalid_argument("CharMLP: expected B*context ids");
    }
    B_ = B;
    Tensor e = emb_.forward(ids, {B, cfg_.context});  // [B, n, D]
    e.reshape({B, cfg_.context * cfg_.embd});         // concatenate the n embeddings
    return fc2_.forward(act_.forward(fc1_.forward(e)));
}

void CharMLP::backward(const Tensor& dlogits) {
    Tensor g = fc1_.backward(act_.backward(fc2_.backward(dlogits)));
    g.reshape({B_, cfg_.context, cfg_.embd});
    emb_.backward(g);
}

Tensor CharMLP::next_token_logits(const std::vector<int>& context) {
    // Use the last n tokens; pad on the left with the first token if shorter.
    std::vector<int> ctx(static_cast<size_t>(cfg_.context), context.empty() ? 0 : context.front());
    const int n = static_cast<int>(context.size());
    for (int i = 0; i < cfg_.context && i < n; ++i) {
        ctx[static_cast<size_t>(cfg_.context - 1 - i)] = context[static_cast<size_t>(n - 1 - i)];
    }
    Tensor logits = forward(ctx, 1);
    logits.reshape({cfg_.vocab_size});
    return logits;
}

void CharMLP::collect_parameters(std::vector<Parameter*>& out) {
    emb_.collect_parameters(out);
    fc1_.collect_parameters(out);
    fc2_.collect_parameters(out);
}

std::map<std::string, int> CharMLP::config() const {
    return {{"vocab_size", cfg_.vocab_size}, {"context", cfg_.context}, {"embd", cfg_.embd},
            {"hidden", cfg_.hidden}};
}

CharMLPConfig CharMLP::config_from(const std::map<std::string, int>& m) {
    CharMLPConfig c;
    c.vocab_size = m.at("vocab_size");
    c.context = m.at("context");
    c.embd = m.at("embd");
    c.hidden = m.at("hidden");
    return c;
}

}  // namespace nn
