#include "nn/models/minigpt.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nn/ops.h"

namespace nn {

MiniGPT::MiniGPT(const GPTConfig& cfg, Rng& rng)
    : cfg_(cfg),
      wte_(cfg.vocab_size, cfg.n_embd, rng, real(0.02), "wte"),
      wpe_(cfg.block_size, cfg.n_embd, rng, real(0.02), "wpe"),
      ln_f_(cfg.n_embd, "ln_f") {
    // The untied head is constructed before the blocks and initialized after
    // them: this keeps the RNG draws in the same order as before weight tying
    // existed, so a given seed still produces the same model.
    if (!cfg.tie_weights) {
        lm_head_.reset(new Linear(cfg.n_embd, cfg.vocab_size, rng, false, "lm_head"));
    }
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
    if (lm_head_) lm_head_->init_normal(rng, real(0.02));
    k_cache_.resize(static_cast<size_t>(cfg.n_layer));
    v_cache_.resize(static_cast<size_t>(cfg.n_layer));
}

// ---------------------------------------------------------------------------
// Output head: separate Linear, or the token embedding matrix (weight tying).
// wte.weight is [V, C], exactly the [out, in] layout of a Linear(C, V), so
// the tied head is the same kernel applied to the embedding table.
// ---------------------------------------------------------------------------
Tensor MiniGPT::head_forward(const Tensor& h) {
    if (lm_head_) return lm_head_->forward(h);
    head_in_ = h;
    std::vector<int> shape = h.shape();
    shape.back() = cfg_.vocab_size;
    Tensor y(shape);
    ops::linear_forward(y.data(), h.data(), wte_.weight.value.data(), nullptr, h.rows(), cfg_.n_embd,
                        cfg_.vocab_size);
    return y;
}

Tensor MiniGPT::head_backward(const Tensor& dlogits) {
    if (lm_head_) return lm_head_->backward(dlogits);
    Tensor dh(head_in_.shape());
    // Adds into wte.grad; the embedding lookup adds its own part later.
    ops::linear_backward(dh.data(), wte_.weight.grad.data(), nullptr, dlogits.data(), head_in_.data(),
                         wte_.weight.value.data(), head_in_.rows(), cfg_.n_embd, cfg_.vocab_size);
    return dh;
}

Tensor MiniGPT::forward(const std::vector<int>& ids, int B, int T) {
    if (T > cfg_.block_size) throw std::invalid_argument("MiniGPT: sequence longer than block_size");
    Tensor x = wte_.forward(ids, {B, T});
    std::vector<int> pos(static_cast<size_t>(B) * T);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) pos[static_cast<size_t>(b) * T + t] = t;
    x.add_(wpe_.forward(pos, {B, T}));
    for (auto& blk : blocks_) x = blk->forward(x);
    return head_forward(ln_f_.forward(x));
}

void MiniGPT::backward(const Tensor& dlogits) {
    Tensor g = ln_f_.backward(head_backward(dlogits));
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

// ---------------------------------------------------------------------------
// KV cache
// ---------------------------------------------------------------------------
void MiniGPT::reset_cache() {
    for (auto& k : k_cache_) k.clear();
    for (auto& v : v_cache_) v.clear();
    cache_tokens_.clear();
    cache_len_ = 0;
}

Tensor MiniGPT::forward_incremental(const std::vector<int>& new_ids) {
    const int Tn = static_cast<int>(new_ids.size());
    if (cache_len_ + Tn > cfg_.block_size) {
        throw std::logic_error("MiniGPT: KV cache would exceed block_size");
    }
    Tensor x = wte_.forward(new_ids, {1, Tn});
    std::vector<int> pos(static_cast<size_t>(Tn));
    for (int t = 0; t < Tn; ++t) pos[static_cast<size_t>(t)] = cache_len_ + t;  // absolute positions
    x.add_(wpe_.forward(pos, {1, Tn}));
    for (size_t l = 0; l < blocks_.size(); ++l) x = blocks_[l]->forward_cached(x, k_cache_[l], v_cache_[l]);
    Tensor logits = head_forward(ln_f_.forward(x));
    cache_len_ += Tn;
    cache_tokens_.insert(cache_tokens_.end(), new_ids.begin(), new_ids.end());
    Tensor last({cfg_.vocab_size});
    const real* src = logits.data() + static_cast<size_t>(Tn - 1) * cfg_.vocab_size;
    std::copy(src, src + cfg_.vocab_size, last.data());
    return last;
}

Tensor MiniGPT::begin_generation(const std::vector<int>& prompt) {
    reset_cache();
    std::vector<int> ctx = prompt;
    if (ctx.empty()) ctx.push_back(0);
    if (static_cast<int>(ctx.size()) > cfg_.block_size) {
        ctx.erase(ctx.begin(), ctx.end() - cfg_.block_size);
    }
    return forward_incremental(ctx);  // prefill: all prompt positions at once
}

Tensor MiniGPT::continue_generation(int token) {
    if (cache_len_ < cfg_.block_size) return forward_incremental({token});
    // Cache full: position embeddings only go up to block_size, and cached
    // keys/values carry their absolute positions. Rebuild from the most
    // recent half of the window (one prefill), then continue incrementally.
    std::vector<int> recent = cache_tokens_;
    recent.push_back(token);
    const int keep = std::max(1, cfg_.block_size / 2);
    recent.erase(recent.begin(), recent.end() - keep);
    reset_cache();
    return forward_incremental(recent);
}

// ---------------------------------------------------------------------------

void MiniGPT::collect_parameters(std::vector<Parameter*>& out) {
    wte_.collect_parameters(out);
    wpe_.collect_parameters(out);
    for (auto& b : blocks_) b->collect_parameters(out);
    ln_f_.collect_parameters(out);
    if (lm_head_) lm_head_->collect_parameters(out);  // tied: wte is already listed
}

std::map<std::string, int> MiniGPT::config() const {
    return {{"vocab_size", cfg_.vocab_size}, {"block_size", cfg_.block_size},
            {"n_layer", cfg_.n_layer},       {"n_head", cfg_.n_head},
            {"n_embd", cfg_.n_embd},         {"tie_weights", cfg_.tie_weights}};
}

GPTConfig MiniGPT::config_from(const std::map<std::string, int>& m) {
    GPTConfig c;
    c.vocab_size = m.at("vocab_size");
    c.block_size = m.at("block_size");
    c.n_layer = m.at("n_layer");
    c.n_head = m.at("n_head");
    c.n_embd = m.at("n_embd");
    // Checkpoints written before weight tying existed have no such key.
    auto it = m.find("tie_weights");
    c.tie_weights = it == m.end() ? 0 : it->second;
    return c;
}

}  // namespace nn
