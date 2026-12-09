#include "nn/models/minigpt.h"

#include <cmath>
#include <stdexcept>

namespace nn {

MiniGPT::MiniGPT(const GPTConfig& cfg, Rng& rng)
    : cfg_(cfg),
      wte_(cfg.vocab_size, cfg.n_embd, rng, real(0.02), "wte"),
      wpe_(cfg.block_size, cfg.n_embd, rng, real(0.02), "wpe"),
      ln_f_(cfg.n_embd, "ln_f"),
      lm_head_(cfg.n_embd, cfg.vocab_size, rng, false, "lm_head") {
    // GPT-2 initialization: N(0, 0.02); projections that write into the
    // residual stream are scaled down by 1/sqrt(2 * n_layer).
    const real proj_std = real(0.02) / std::sqrt(real(2) * static_cast<real>(cfg.n_layer));
    for (int i = 0; i < cfg.n_layer; ++i) {
        std::unique_ptr<TransformerBlock> b(
            new TransformerBlock(cfg.n_embd, cfg.n_head, rng, "h" + std::to_string(i)));
        b->attn.qkv.init_normal(rng, real(0.02));
        b->attn.proj.init_normal(rng, proj_std);
        b->fc.init_normal(rng, real(0.02));
        b->fc_proj.init_normal(rng, proj_std);
        blocks_.push_back(std::move(b));
    }
    lm_head_.init_normal(rng, real(0.02));
}

Tensor MiniGPT::forward(const std::vector<int>& ids, int B, int T) {
    if (T > cfg_.block_size) throw std::invalid_argument("MiniGPT: sequence longer than block_size");
    Tensor x = wte_.forward(ids, {B, T});
    std::vector<int> pos(static_cast<size_t>(B) * T);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) pos[static_cast<size_t>(b) * T + t] = t;
    x.add_(wpe_.forward(pos, {B, T}));
    for (auto& blk : blocks_) x = blk->forward(x);
    return lm_head_.forward(ln_f_.forward(x));
}

void MiniGPT::backward(const Tensor& dlogits) {
    Tensor g = ln_f_.backward(lm_head_.backward(dlogits));
    for (auto it = blocks_.rbegin(); it != blocks_.rend(); ++it) g = (*it)->backward(g);
    wte_.backward(g);  // x = tok_emb + pos_emb: both receive the same gradient
    wpe_.backward(g);
}

Tensor MiniGPT::next_token_logits(const std::vector<int>& context) {
    std::vector<int> ctx = context;
    if (ctx.empty()) ctx.push_back(0);
    if (static_cast<int>(ctx.size()) > cfg_.block_size) {
        ctx.erase(ctx.begin(), ctx.end() - cfg_.block_size);
    }
    const int T = static_cast<int>(ctx.size());
    Tensor logits = forward(ctx, 1, T);
    Tensor last({cfg_.vocab_size});
    const real* src = logits.data() + static_cast<size_t>(T - 1) * cfg_.vocab_size;
    for (int v = 0; v < cfg_.vocab_size; ++v) last[static_cast<size_t>(v)] = src[v];
    return last;
}

void MiniGPT::collect_parameters(std::vector<Parameter*>& out) {
    wte_.collect_parameters(out);
    wpe_.collect_parameters(out);
    for (auto& b : blocks_) b->collect_parameters(out);
    ln_f_.collect_parameters(out);
    lm_head_.collect_parameters(out);
}

std::map<std::string, int> MiniGPT::config() const {
    return {{"vocab_size", cfg_.vocab_size}, {"block_size", cfg_.block_size},
            {"n_layer", cfg_.n_layer},       {"n_head", cfg_.n_head},
            {"n_embd", cfg_.n_embd}};
}

GPTConfig MiniGPT::config_from(const std::map<std::string, int>& m) {
    GPTConfig c;
    c.vocab_size = m.at("vocab_size");
    c.block_size = m.at("block_size");
    c.n_layer = m.at("n_layer");
    c.n_head = m.at("n_head");
    c.n_embd = m.at("n_embd");
    return c;
}

}  // namespace nn
