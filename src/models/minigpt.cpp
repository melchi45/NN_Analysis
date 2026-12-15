#include "nn/models/minigpt.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nn/ops.h"
#ifdef NN_USE_CUDA
#include "device_ops.h"
#endif

namespace nn {

MiniGPT::MiniGPT(const GPTConfig& cfg, Rng& rng)
    : cfg_(cfg),
      wte_(cfg.vocab_size, cfg.n_embd, rng, real(0.02), "wte"),
      wpe_(cfg.rope ? nullptr : new Embedding(cfg.block_size, cfg.n_embd, rng, real(0.02), "wpe")),
      drop_emb_(static_cast<real>(cfg.dropout_permille) / real(1000)),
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
    const real p = static_cast<real>(cfg.dropout_permille) / real(1000);
    for (int i = 0; i < cfg.n_layer; ++i) {
        std::unique_ptr<TransformerBlock> b(
            new TransformerBlock(cfg.n_embd, cfg.n_head, rng, "h" + std::to_string(i)));
        b->attn.qkv.init_normal(rng, real(0.02));
        b->attn.proj.init_normal(rng, proj_std);
        b->fc.init_normal(rng, real(0.02));
        b->fc_proj.init_normal(rng, proj_std);
        b->configure(p, cfg.rope != 0);
        blocks_.push_back(std::move(b));
    }
    if (lm_head_) lm_head_->init_normal(rng, real(0.02));
}

void MiniGPT::set_dropout_rng(Rng* rng) {
    drop_emb_.set_rng(rng);
    for (auto& b : blocks_) b->set_rng(rng);
}

void MiniGPT::set_training(bool on) {
    Module::set_training(on);
    drop_emb_.set_training(on);
    for (auto& b : blocks_) b->set_training(on);
}

// ---------------------------------------------------------------------------
// Output head: separate Linear, or the token embedding matrix (weight tying).
// wte.weight is [V, C], exactly the [out, in] layout of a Linear(C, V), so
// the tied head is the same kernel applied to the embedding table.
// ---------------------------------------------------------------------------
Tensor MiniGPT::head_forward(const Tensor& h) {
    if (lm_head_) return lm_head_->forward(h);
    head_in_ = h;
#ifdef NN_USE_CUDA
    if (dev::prefer(h, static_cast<long long>(h.rows()) * cfg_.n_embd * cfg_.vocab_size))
        return dev::linear_forward(head_in_, wte_.weight.value, nullptr, cfg_.vocab_size);
#endif
    std::vector<int> shape = h.shape();
    shape.back() = cfg_.vocab_size;
    Tensor y(shape);
    ops::linear_forward(y.data(), h.data(), wte_.weight.value.data(), nullptr, h.rows(), cfg_.n_embd,
                        cfg_.vocab_size);
    return y;
}

Tensor MiniGPT::head_backward(const Tensor& dlogits) {
    if (lm_head_) return lm_head_->backward(dlogits);
#ifdef NN_USE_CUDA
    if (dev::enabled() &&
        (dev::device_only(head_in_) ||
         dev::prefer(dlogits, static_cast<long long>(head_in_.rows()) * cfg_.n_embd * cfg_.vocab_size)))
        return dev::linear_backward(dlogits, head_in_, wte_.weight.value, wte_.weight.grad, nullptr);
#endif
    Tensor dh(head_in_.shape());
    // Adds into wte.grad; the embedding lookup adds its own part later.
    ops::linear_backward(dh.data(), wte_.weight.grad.data(), nullptr, dlogits.data(), head_in_.data(),
                         wte_.weight.value.data(), head_in_.rows(), cfg_.n_embd, cfg_.vocab_size);
    return dh;
}

Tensor MiniGPT::embed(const std::vector<int>& ids, const std::vector<int>& pos, int B, int T) {
    Tensor x = wte_.forward(ids, {B, T});
    if (wpe_) x.add_(wpe_->forward(pos, {B, T}));
    return x;
}

Tensor MiniGPT::forward(const std::vector<int>& ids, int B, int T) {
    if (T > cfg_.block_size) throw std::invalid_argument("MiniGPT: sequence longer than block_size");
    std::vector<int> pos(static_cast<size_t>(B) * T);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) pos[static_cast<size_t>(b) * T + t] = t;
    Tensor x = drop_emb_.forward(embed(ids, pos, B, T));
    for (auto& blk : blocks_) x = blk->forward(x);
    return head_forward(ln_f_.forward(x));
}

void MiniGPT::backward(const Tensor& dlogits) {
    Tensor g = ln_f_.backward(head_backward(dlogits));
    for (auto it = blocks_.rbegin(); it != blocks_.rend(); ++it) g = (*it)->backward(g);
    g = drop_emb_.backward(g);
    wte_.backward(g);  // x = tok_emb + pos_emb: both receive the same gradient
    if (wpe_) wpe_->backward(g);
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
void MiniGPT::reset(KVCache& c) const {
    c.k.assign(static_cast<size_t>(cfg_.n_layer), std::vector<real>());
    c.v.assign(static_cast<size_t>(cfg_.n_layer), std::vector<real>());
    c.tokens.clear();
    c.len = 0;
    c.next_pos = 0;
}

Tensor MiniGPT::forward_incremental(KVCache& c, const std::vector<int>& new_ids) {
    const int Tn = static_cast<int>(new_ids.size());
    if (c.len + Tn > cfg_.block_size) throw std::logic_error("MiniGPT: KV cache would exceed block_size");
    std::vector<int> pos(static_cast<size_t>(Tn));
    for (int t = 0; t < Tn; ++t) pos[static_cast<size_t>(t)] = c.len + t;  // learned positions: row index
    Tensor x = embed(new_ids, pos, 1, Tn);
    for (size_t l = 0; l < blocks_.size(); ++l)
        x = blocks_[l]->forward_cached(x, c.k[l], c.v[l], c.next_pos);  // rope: absolute position
    Tensor logits = head_forward(ln_f_.forward(x));
    c.len += Tn;
    c.next_pos += Tn;
    c.tokens.insert(c.tokens.end(), new_ids.begin(), new_ids.end());
    Tensor last({cfg_.vocab_size});
    const real* src = logits.data() + static_cast<size_t>(Tn - 1) * cfg_.vocab_size;
    std::copy(src, src + cfg_.vocab_size, last.data());
    return last;
}

Tensor MiniGPT::prefill(KVCache& c, const std::vector<int>& prompt) {
    reset(c);
    std::vector<int> ctx = prompt;
    if (ctx.empty()) ctx.push_back(0);
    if (static_cast<int>(ctx.size()) > cfg_.block_size) {
        ctx.erase(ctx.begin(), ctx.end() - cfg_.block_size);
    }
    return forward_incremental(c, ctx);  // all prompt positions at once
}

bool MiniGPT::make_room(KVCache& c, int token, Tensor& logits) {
    if (c.len < cfg_.block_size) return false;
    const size_t C = static_cast<size_t>(cfg_.n_embd);
    if (cfg_.rope) {
        // Sliding window: drop the oldest row. With rotary embeddings the
        // score of two positions depends only on their distance, so the
        // remaining keys stay valid and positions keep increasing.
        for (size_t l = 0; l < c.k.size(); ++l) {
            c.k[l].erase(c.k[l].begin(), c.k[l].begin() + static_cast<std::ptrdiff_t>(C));
            c.v[l].erase(c.v[l].begin(), c.v[l].begin() + static_cast<std::ptrdiff_t>(C));
        }
        c.tokens.erase(c.tokens.begin());
        --c.len;
        return false;
    }
    // Learned positions only go up to block_size and are baked into the
    // cached keys: rebuild from the most recent half of the window.
    std::vector<int> recent = c.tokens;
    recent.push_back(token);
    const int keep = std::max(1, cfg_.block_size / 2);
    recent.erase(recent.begin(), recent.end() - keep);
    logits = prefill(c, recent);
    return true;
}

Tensor MiniGPT::begin_generation(const std::vector<int>& prompt) { return prefill(cache_, prompt); }

Tensor MiniGPT::continue_generation(int token) {
    Tensor logits;
    if (make_room(cache_, token, logits)) return logits;
    return forward_incremental(cache_, {token});
}

std::vector<Tensor> MiniGPT::begin_generation_batch(const std::vector<std::vector<int>>& prompts) {
    // Prompts may differ in length, so each one is prefilled on its own.
    batch_caches_.assign(prompts.size(), KVCache());
    std::vector<Tensor> out;
    for (size_t i = 0; i < prompts.size(); ++i) out.push_back(prefill(batch_caches_[i], prompts[i]));
    return out;
}

std::vector<Tensor> MiniGPT::continue_generation_batch(const std::vector<int>& tokens) {
    if (tokens.size() != batch_caches_.size()) throw std::invalid_argument("continue_generation_batch: size");
    std::vector<Tensor> out(tokens.size());
    std::vector<size_t> active;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!make_room(batch_caches_[i], tokens[i], out[i])) active.push_back(i);
    }
    if (active.empty()) return out;
    // One step for all remaining sequences: embeddings, LayerNorms, projections,
    // MLPs and the head run as [Bn, C] matrices; attention per sequence.
    const int Bn = static_cast<int>(active.size());
    std::vector<int> ids, pos;
    std::vector<long long> abs_pos;
    for (size_t i : active) {
        ids.push_back(tokens[i]);
        pos.push_back(batch_caches_[i].len);
        abs_pos.push_back(batch_caches_[i].next_pos);
    }
    Tensor x = embed(ids, pos, Bn, 1);
    for (size_t l = 0; l < blocks_.size(); ++l) {
        std::vector<std::vector<real>*> kc, vc;
        for (size_t i : active) {
            kc.push_back(&batch_caches_[i].k[l]);
            vc.push_back(&batch_caches_[i].v[l]);
        }
        x = blocks_[l]->forward_cached_batch(x, kc, vc, abs_pos);
    }
    Tensor logits = head_forward(ln_f_.forward(x));  // [Bn, 1, V]
    for (int b = 0; b < Bn; ++b) {
        KVCache& c = batch_caches_[active[static_cast<size_t>(b)]];
        c.len += 1;
        c.next_pos += 1;
        c.tokens.push_back(tokens[active[static_cast<size_t>(b)]]);
        Tensor row({cfg_.vocab_size});
        const real* src = logits.data() + static_cast<size_t>(b) * cfg_.vocab_size;
        std::copy(src, src + cfg_.vocab_size, row.data());
        out[active[static_cast<size_t>(b)]] = row;
    }
    return out;
}

// ---------------------------------------------------------------------------

void MiniGPT::collect_parameters(std::vector<Parameter*>& out) {
    wte_.collect_parameters(out);
    if (wpe_) wpe_->collect_parameters(out);
    for (auto& b : blocks_) b->collect_parameters(out);
    ln_f_.collect_parameters(out);
    if (lm_head_) lm_head_->collect_parameters(out);  // tied: wte is already listed
}

std::map<std::string, int> MiniGPT::config() const {
    return {{"vocab_size", cfg_.vocab_size},   {"block_size", cfg_.block_size},
            {"n_layer", cfg_.n_layer},         {"n_head", cfg_.n_head},
            {"n_embd", cfg_.n_embd},           {"tie_weights", cfg_.tie_weights},
            {"dropout_permille", cfg_.dropout_permille}, {"rope", cfg_.rope}};
}

GPTConfig MiniGPT::config_from(const std::map<std::string, int>& m) {
    GPTConfig c;
    c.vocab_size = m.at("vocab_size");
    c.block_size = m.at("block_size");
    c.n_layer = m.at("n_layer");
    c.n_head = m.at("n_head");
    c.n_embd = m.at("n_embd");
    // Keys added later default to 0 so older checkpoints keep loading.
    auto opt = [&](const char* key) {
        auto it = m.find(key);
        return it == m.end() ? 0 : it->second;
    };
    c.tie_weights = opt("tie_weights");
    c.dropout_permille = opt("dropout_permille");
    c.rope = opt("rope");
    return c;
}

std::unique_ptr<MiniGPT> extend_vocab(MiniGPT& src, int new_vocab, Rng& rng) {
    const int V = src.cfg().vocab_size;
    if (new_vocab < V) throw std::invalid_argument("extend_vocab: the vocabulary can only grow");
    GPTConfig cfg = src.cfg();
    cfg.vocab_size = new_vocab;
    std::unique_ptr<MiniGPT> dst(new MiniGPT(cfg, rng));
    std::vector<Parameter*> a = src.parameters(), b = dst->parameters();
    if (a.size() != b.size()) throw std::logic_error("extend_vocab: parameter lists differ");
    for (size_t k = 0; k < a.size(); ++k) {
        if (a[k]->name != b[k]->name) throw std::logic_error("extend_vocab: parameter order differs");
        const Tensor& from = a[k]->value;
        Tensor& to = b[k]->value;
        if (from.shape() == to.shape()) {
            std::copy(from.data(), from.data() + from.size(), to.data());
        } else if (a[k]->name == "wte.weight" || a[k]->name == "lm_head.weight") {
            // [V, C] -> [V', C]: the first V rows are the old tokens.
            std::copy(from.data(), from.data() + from.size(), to.data());
        } else {
            throw std::logic_error("extend_vocab: unexpected shape change in " + a[k]->name);
        }
    }
    return dst;
}

}  // namespace nn
