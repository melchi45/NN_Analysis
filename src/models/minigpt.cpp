#include "nn/models/minigpt.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "nn/ops.h"
#ifdef NN_USE_CUDA
#include "device_ops.h"
#include "ops_cuda.h"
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
    if (lm_head_) lm_head_->set_training(on);
}

// ---------------------------------------------------------------------------
// Output head: separate Linear, or the token embedding matrix (weight tying).
// wte.weight is [V, C], exactly the [out, in] layout of a Linear(C, V), so
// the tied head is the same kernel applied to the embedding table.
// ---------------------------------------------------------------------------
Tensor MiniGPT::head_forward(const Tensor& h) {
    if (lm_head_) return lm_head_->forward(h);
    if (training())
        head_in_ = h;  // for head_backward()
    else
        head_in_ = Tensor();
#ifdef NN_USE_CUDA
    if (dev::prefer(h, static_cast<long long>(h.rows()) * cfg_.n_embd * cfg_.vocab_size))
        return dev::linear_forward(h, wte_.weight.value, nullptr, cfg_.vocab_size);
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
    if (dev::prefer(dlogits, static_cast<long long>(head_in_.rows()) * cfg_.n_embd * cfg_.vocab_size) ||
        (dev::device_only(head_in_) && dev::enabled()))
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
bool MiniGPT::want_gpu_cache() const {
    if (kv_device_ == KvDevice::Cpu) return false;
#ifdef NN_USE_CUDA
    if (kv_device_ == KvDevice::Gpu) {
        if (!dev::enabled()) throw std::runtime_error("MiniGPT: --kv-device gpu needs a GPU (CUDA is disabled)");
        return true;
    }
    const long long C = cfg_.n_embd;
    const long long work = 12LL * cfg_.n_layer * C * C + static_cast<long long>(cfg_.vocab_size) * C;
    return work >= kv_device_auto_gpu && dev::enabled();
#else
    if (kv_device_ == KvDevice::Gpu)
        throw std::runtime_error("MiniGPT: --kv-device gpu needs a CUDA build (-DNN_USE_CUDA=ON)");
    return false;
#endif
}

void MiniGPT::reset(KVCache& c) const {
    // A new generation: weights may have changed (training between samples),
    // so the step graph is recorded again.
    graph_.reset();
    graph_failed_ = false;
    w16_stale_ = true;
    c.tokens.clear();
    c.len = 0;
    c.next_pos = 0;
    c.gpu = want_gpu_cache();
    if (c.gpu) {
        c.k.clear();
        c.v.clear();
        const std::vector<int> shape{cfg_.n_layer, 2, cfg_.block_size, cfg_.n_embd};
        if (c.dev.shape() != shape) c.dev = Tensor::device(shape);  // reused by the next generation
        return;
    }
    c.dev = Tensor();
    c.k.assign(static_cast<size_t>(cfg_.n_layer), std::vector<real>());
    c.v.assign(static_cast<size_t>(cfg_.n_layer), std::vector<real>());
}

Tensor MiniGPT::forward_incremental(KVCache& c, const std::vector<int>& new_ids) {
    return forward_packed({&c}, {new_ids}).at(0);
}

std::vector<Tensor> MiniGPT::forward_packed(const std::vector<KVCache*>& caches,
                                            const std::vector<std::vector<int>>& new_ids) {
    if (!caches.empty() && caches[0]->gpu) return forward_packed_device(caches, new_ids);
    const size_t S = caches.size();
    std::vector<int> ids, pos, counts;
    std::vector<long long> abs_pos;
    for (size_t s = 0; s < S; ++s) {
        const KVCache& c = *caches[s];
        const int Tn = static_cast<int>(new_ids[s].size());
        if (Tn < 1) throw std::logic_error("MiniGPT: a sequence needs at least one new token");
        if (c.len + Tn > cfg_.block_size) throw std::logic_error("MiniGPT: KV cache would exceed block_size");
        ids.insert(ids.end(), new_ids[s].begin(), new_ids[s].end());
        for (int t = 0; t < Tn; ++t) pos.push_back(c.len + t);  // learned positions: row index
        counts.push_back(Tn);
        abs_pos.push_back(c.next_pos);                           // rope: absolute position
    }
    const int N = static_cast<int>(ids.size());
#ifdef NN_USE_CUDA
    // Decoding adds one row per sequence. Then the largest product of a block
    // (N x C x 4C) is below the GPU threshold and the cached attention runs on
    // the CPU, so the rows should stay on the host. A table trained on the GPU
    // lives only there and would be read there, putting x on the GPU and making
    // it bounce between host and GPU in every layer. A const read downloads the
    // tables once and keeps both copies valid until the next update.
    if (static_cast<long long>(N) * cfg_.n_embd * 4 * cfg_.n_embd < ops::cuda_min_work()) {
        static_cast<const Tensor&>(wte_.weight.value).data();
        if (wpe_) static_cast<const Tensor&>(wpe_->weight.value).data();
    }
#endif
    Tensor x = embed(ids, pos, 1, N);  // [1, N, C]: the new rows of all sequences
    for (size_t l = 0; l < blocks_.size(); ++l) {
        std::vector<std::vector<real>*> kc, vc;
        for (KVCache* c : caches) {
            kc.push_back(&c->k[l]);
            vc.push_back(&c->v[l]);
        }
        x = blocks_[l]->forward_cached_packed(x, kc, vc, abs_pos, counts);
    }
    // Only the last new row of each sequence is needed for the next token:
    // the final LayerNorm and the head work row by row, so running them on
    // those rows alone gives the same numbers for a fraction of the cost.
    const size_t C = static_cast<size_t>(cfg_.n_embd);
    Tensor last({static_cast<int>(S), cfg_.n_embd});
    const real* xs = x.data();
    size_t end = 0;
    for (size_t s = 0; s < S; ++s) {
        end += static_cast<size_t>(counts[s]);
        std::copy(xs + (end - 1) * C, xs + end * C, last.data() + s * C);
    }
    Tensor logits = head_forward(ln_f_.forward(last));  // [S, V]
    std::vector<Tensor> out;
    const real* lg = logits.data();
    for (size_t s = 0; s < S; ++s) {
        KVCache& c = *caches[s];
        c.len += counts[s];
        c.next_pos += counts[s];
        c.tokens.insert(c.tokens.end(), new_ids[s].begin(), new_ids[s].end());
        Tensor row({cfg_.vocab_size});
        std::copy(lg + s * static_cast<size_t>(cfg_.vocab_size), lg + (s + 1) * static_cast<size_t>(cfg_.vocab_size),
                  row.data());
        out.push_back(row);
    }
    return out;
}

std::vector<Tensor> MiniGPT::forward_packed_device(const std::vector<KVCache*>& caches,
                                                   const std::vector<std::vector<int>>& new_ids) {
#ifdef NN_USE_CUDA
    Tensor storage;
    return split_logits(logits_device(caches, new_ids, storage));
#else
    (void)caches;
    (void)new_ids;
    throw std::logic_error("MiniGPT: GPU KV cache without CUDA support");
#endif
}

const Tensor& MiniGPT::logits_device(const std::vector<KVCache*>& caches,
                                     const std::vector<std::vector<int>>& new_ids, Tensor& storage) {
#ifdef NN_USE_CUDA
    // The same steps as forward_packed(), with the caches in GPU memory: x is
    // moved to the GPU after the embedding, so every layer runs there (each
    // follows its input), and the logits stay there.
    const size_t S = caches.size();
    const int C = cfg_.n_embd;
    std::vector<int> ids, pos, counts, seq, slot;
    std::vector<long long> rope_pos;
    std::vector<real*> bases;
    for (size_t s = 0; s < S; ++s) {
        KVCache& c = *caches[s];
        if (!c.gpu) throw std::logic_error("MiniGPT: caches on the host and on the GPU in one step");
        const int Tn = static_cast<int>(new_ids[s].size());
        if (Tn < 1) throw std::logic_error("MiniGPT: a sequence needs at least one new token");
        if (c.len + Tn > cfg_.block_size) throw std::logic_error("MiniGPT: KV cache would exceed block_size");
        ids.insert(ids.end(), new_ids[s].begin(), new_ids[s].end());
        for (int t = 0; t < Tn; ++t) {
            pos.push_back(c.len + t);
            seq.push_back(static_cast<int>(s));
            slot.push_back(c.len + t);
            rope_pos.push_back(c.next_pos + t);
        }
        counts.push_back(Tn);
        bases.push_back(c.dev.device_write());
    }
    const int N = static_cast<int>(ids.size());
    for (int id : ids)
        if (id < 0 || id >= cfg_.vocab_size) throw std::out_of_range("MiniGPT: token id " + std::to_string(id));
    const bool fused = decode_fusion_ && matmul_precision() == Precision::fp32;
    if (fused && decode_prec_ != Precision::fp32 && w16_stale_) refresh_decode_weights();
    const bool decode = N == static_cast<int>(S);  // one new row per sequence: all rows are last rows
    const Tensor* graph_logits = nullptr;
    if (fused && decode && decode_graph_ && !graph_failed_)
        graph_logits = decode_graph_step(bases, seq, slot, rope_pos, ids, pos);
    if (!graph_logits) {
        const dev::KvStep step(bases, seq, slot, rope_pos, ids, pos, cfg_.block_size, C);
        Tensor rows;
        if (fused) {
            rows = fused_rows_device(step, N);
        } else {
            // The embedding rows are gathered on the GPU: a host read of the
            // tables would leave their GPU copies stale, and the tied head
            // would upload wte again for every token.
            rows = dev::embedding_forward_ids(wte_.weight.value, step.ids, N, {1, N});  // on the GPU from here on
            if (wpe_) rows.add_(dev::embedding_forward_ids(wpe_->weight.value, step.pos_ids, N, {1, N}));
            for (size_t l = 0; l < blocks_.size(); ++l)
                rows = blocks_[l]->forward_cached_device(rows, step, static_cast<int>(l));
        }
        Tensor last;
        if (decode) {
            last = std::move(rows);
            last.reshape({static_cast<int>(S), C});
        } else {  // prefill: copy the last row of each sequence (once per prompt)
            last = Tensor({static_cast<int>(S), C});
            const real* xs = static_cast<const Tensor&>(rows).data();
            size_t end = 0;
            for (size_t s = 0; s < S; ++s) {
                end += static_cast<size_t>(counts[s]);
                std::copy(xs + (end - 1) * C, xs + end * C, last.data() + s * C);
            }
        }
        storage = fused ? fused_head(last) : head_forward(ln_f_.forward(last));  // [S, V]
    }
    for (size_t s = 0; s < S; ++s) {
        KVCache& c = *caches[s];
        c.len += counts[s];
        c.next_pos += counts[s];
        c.tokens.insert(c.tokens.end(), new_ids[s].begin(), new_ids[s].end());
    }
    return graph_logits ? *graph_logits : storage;
#else
    (void)caches;
    (void)new_ids;
    (void)storage;
    throw std::logic_error("MiniGPT: GPU KV cache without CUDA support");
#endif
}

std::vector<Tensor> MiniGPT::split_logits(const Tensor& logits) {
    const int V = cfg_.vocab_size;
    const int S = static_cast<int>(logits.size() / static_cast<size_t>(V));
    const real* lg = nullptr;
#ifdef NN_USE_CUDA
    if (dev::device_only(logits)) {
        // One copy from the GPU into page-locked memory instead of the
        // driver's copy through its own staging buffer (chapter 6.36).
        const size_t bytes = logits.size() * sizeof(real);
        if (pinned_bytes_ < bytes) {
            pinned_.reset();
            pinned_bytes_ = 0;
            pinned_ = std::shared_ptr<void>(ops::cuda_detail::host_alloc_pinned(bytes),
                                            ops::cuda_detail::host_free_pinned);
            pinned_bytes_ = bytes;
        }
        ops::cuda_detail::copy_to_host(pinned_.get(), logits.device_read(), bytes);
        lg = static_cast<const real*>(pinned_.get());
    }
#endif
    if (!lg) lg = logits.data();
    std::vector<Tensor> out(static_cast<size_t>(S));
    const long long work = static_cast<long long>(S) * V;
#pragma omp parallel for schedule(static) if (S > 1 && work >= (1LL << 16))
    for (int s = 0; s < S; ++s) {
        Tensor row({V});
        std::copy(lg + static_cast<size_t>(s) * V, lg + static_cast<size_t>(s + 1) * V, row.data());
        out[static_cast<size_t>(s)] = std::move(row);
    }
    return out;
}

const Tensor* MiniGPT::gpu_step(const std::vector<KVCache*>& caches, const std::vector<int>& tokens,
                                Tensor& storage) {
#ifdef NN_USE_CUDA
    if (caches.empty()) return nullptr;
    if (static_cast<long long>(caches.size()) * cfg_.vocab_size < greedy_min_logits_) return nullptr;
    for (const KVCache* c : caches) {
        if (!c->gpu) return nullptr;                                     // host cache
        if (c->len >= cfg_.block_size && !cfg_.rope) return nullptr;  // make_room() rebuilds the cache
    }
    for (size_t s = 0; s < caches.size(); ++s) {
        Tensor unused;
        make_room(*caches[s], tokens[s], unused);  // rope: drops the oldest row when full
    }
    std::vector<std::vector<int>> ids;
    for (int t : tokens) ids.push_back({t});
    return &logits_device(caches, ids, storage);
#else
    (void)caches;
    (void)tokens;
    (void)storage;
    return nullptr;
#endif
}

bool MiniGPT::greedy_step(const std::vector<KVCache*>& caches, const std::vector<int>& tokens,
                          std::vector<int>& best, std::vector<Tensor>& logits) {
#ifdef NN_USE_CUDA
    Tensor storage;
    const Tensor* lg = gpu_step(caches, tokens, storage);
    if (!lg) return false;
    best = dev::argmax_rows(*lg);
    logits.clear();
    if (std::find(best.begin(), best.end(), -1) != best.end()) logits = split_logits(*lg);
    return true;
#else
    (void)caches;
    (void)tokens;
    (void)best;
    (void)logits;
    return false;
#endif
}

bool MiniGPT::top_k_step(const std::vector<KVCache*>& caches, const std::vector<int>& tokens, int k,
                         real temperature, std::vector<TopKRow>& rows, std::vector<Tensor>& logits) {
#ifdef NN_USE_CUDA
    const int V = cfg_.vocab_size;
    if (k <= 1 || k >= V || k > kTopKMax) return false;
    Tensor storage;
    const Tensor* lg = gpu_step(caches, tokens, storage);
    if (!lg) return false;
    // Room for some ties with the k-th largest; a row with more goes the general way.
    dev::TopKRows got = dev::top_k_rows(*lg, k, std::min(V, k + 128));
    rows.assign(caches.size(), TopKRow{});
    bool all = true;
    for (size_t s = 0; s < caches.size(); ++s) {
        TopKRow row{std::move(got.ids[s]), std::move(got.logits[s])};
        if (top_k_exact(row, temperature))
            rows[s] = std::move(row);
        else
            all = false;
    }
    logits.clear();
    if (!all) logits = split_logits(*lg);
    return true;
#else
    (void)caches;
    (void)tokens;
    (void)k;
    (void)temperature;
    (void)rows;
    (void)logits;
    return false;
#endif
}

#ifdef NN_USE_CUDA
struct DecodeGraph {
    int S = 0;              // sequences (rows) per step
    bool warm = false;      // one decoding step ran without the graph
    void* handle = nullptr; // ops::cuda_detail graph
    std::unique_ptr<dev::KvStep> step;  // the inputs, at fixed addresses
    Tensor logits;                      // the output [1, S, V], at a fixed address
    ~DecodeGraph() { ops::cuda_detail::graph_destroy(handle); }  // before the buffers are freed
};
#else
struct DecodeGraph {};
#endif

Tensor MiniGPT::fused_rows_device(const dev::KvStep& step, int N) {
#ifdef NN_USE_CUDA
    // Each block also applies the next LayerNorm (the following block's ln1,
    // or ln_f after the last block), so the result holds normalized rows.
    Tensor x = dev::embedding_forward_ids(wte_.weight.value, step.ids, N, {1, N});
    if (wpe_) x.add_(dev::embedding_forward_ids(wpe_->weight.value, step.pos_ids, N, {1, N}));
    const LayerNorm& ln1 = blocks_[0]->ln1;
    Tensor xn = dev::layernorm_inference(x, ln1.gamma.value, ln1.beta.value, ln1.eps());
    for (size_t l = 0; l < blocks_.size(); ++l) {
        const LayerNorm& next = l + 1 < blocks_.size() ? blocks_[l + 1]->ln1 : ln_f_;
        Tensor out_n;
        HalfTensor* w16[4] = {nullptr, nullptr, nullptr, nullptr};
        if (decode_prec_ != Precision::fp32)
            for (int k = 0; k < 4; ++k) w16[k] = w16_[4 * l + static_cast<size_t>(k)].get();
        x = blocks_[l]->forward_cached_device_fused(x, xn, step, static_cast<int>(l), next, out_n,
                                                    decode_prec_ != Precision::fp32 ? w16 : nullptr);
        xn = std::move(out_n);
    }
    return xn;
#else
    (void)step;
    (void)N;
    throw std::logic_error("MiniGPT: GPU KV cache without CUDA support");
#endif
}

void MiniGPT::set_decode_precision(Precision p) {
    decode_prec_ = p;
    graph_.reset();  // its products read the other weights
    w16_.clear();
    w16_stale_ = true;
}

void MiniGPT::refresh_decode_weights() {
#ifdef NN_USE_CUDA
    // Rounded on the GPU from the float weights (uploaded once and kept, as
    // the embedding gather and the prefill need them anyway). The buffers keep
    // their addresses from one generation to the next.
    std::vector<const Tensor*> src;
    for (auto& b : blocks_)
        for (const Linear* l : {&b->attn.qkv, &b->attn.proj, &b->fc, &b->fc_proj}) src.push_back(&l->weight.value);
    src.push_back(lm_head_ ? &lm_head_->weight.value : &wte_.weight.value);
    if (w16_.size() != src.size()) {
        w16_.clear();
        for (size_t i = 0; i < src.size(); ++i) w16_.push_back(std::make_unique<HalfTensor>());
    }
    for (size_t i = 0; i < src.size(); ++i) w16_[i]->assign(*src[i], decode_prec_, true);
    w16_stale_ = false;
#endif
}

Tensor MiniGPT::fused_head(const Tensor& rows) {
#ifdef NN_USE_CUDA
    if (decode_prec_ != Precision::fp32)
        return dev::linear_forward_hw(rows, *w16_.back(), lm_head_ && lm_head_->has_bias() ? &lm_head_->bias.value : nullptr,
                                      cfg_.vocab_size);
#endif
    return head_forward(rows);
}

const Tensor* MiniGPT::decode_graph_step(const std::vector<real*>& bases, const std::vector<int>& seq,
                                         const std::vector<int>& slot, const std::vector<long long>& rope_pos,
                                         const std::vector<int>& ids, const std::vector<int>& pos) {
#ifdef NN_USE_CUDA
    const int S = static_cast<int>(seq.size());
    if (!graph_ || graph_->S != S) {
        graph_ = std::make_shared<DecodeGraph>();
        graph_->S = S;
    }
    DecodeGraph& g = *graph_;
    if (!g.warm) {  // first: one step without the graph puts every weight on the GPU
        g.warm = true;
        return nullptr;
    }
    if (!g.handle) {
        // Record the step once. Nothing runs while it is captured: the
        // launch below runs it for the first time.
        try {
            g.step = std::make_unique<dev::KvStep>(bases, seq, slot, rope_pos, ids, pos, cfg_.block_size,
                                                   cfg_.n_embd, true);
            g.handle = ops::cuda_detail::graph_begin();
            Tensor rows = fused_rows_device(*g.step, S);
            rows.reshape({S, cfg_.n_embd});
            g.logits = fused_head(rows);
            if (!ops::cuda_detail::graph_end(g.handle)) throw std::runtime_error("graph capture failed");
        } catch (const std::exception&) {
            graph_.reset();  // ends a capture that is still open
            graph_failed_ = true;
            return nullptr;
        }
    } else {
        g.step->update(bases, seq, slot, rope_pos, ids, pos);
    }
    ops::cuda_detail::graph_launch(g.handle);
    ++graph_launches_;
    g.logits.device_write();  // the graph wrote new values: the host copy is stale
    return &g.logits;
#else
    (void)bases;
    (void)seq;
    (void)slot;
    (void)rope_pos;
    (void)ids;
    (void)pos;
    return nullptr;
#endif
}

std::vector<int> MiniGPT::cropped(const std::vector<int>& prompt) const {
    std::vector<int> ctx = prompt;
    if (ctx.empty()) ctx.push_back(0);
    if (static_cast<int>(ctx.size()) > cfg_.block_size) {
        ctx.erase(ctx.begin(), ctx.end() - cfg_.block_size);
    }
    return ctx;
}

Tensor MiniGPT::prefill(KVCache& c, const std::vector<int>& prompt) {
    reset(c);
    return forward_incremental(c, cropped(prompt));  // all prompt positions at once
}

bool MiniGPT::make_room(KVCache& c, int token, Tensor& logits) {
    if (c.len < cfg_.block_size) return false;
    const size_t C = static_cast<size_t>(cfg_.n_embd);
    if (cfg_.rope) {
        // Sliding window: drop the oldest row. With rotary embeddings the
        // score of two positions depends only on their distance, so the
        // remaining keys stay valid and positions keep increasing.
#ifdef NN_USE_CUDA
        if (c.gpu) dev::kv_drop_first(c.dev, c.len);
#endif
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
    // All prompts in one pass, whatever their lengths: their rows are packed
    // one after another, so the projections and MLPs see one matrix and each
    // prompt attends only to its own cache.
    batch_caches_.assign(prompts.size(), KVCache());
    if (prompts.empty()) return {};
    std::vector<KVCache*> caches;
    std::vector<std::vector<int>> ids;
    for (size_t i = 0; i < prompts.size(); ++i) {
        reset(batch_caches_[i]);
        caches.push_back(&batch_caches_[i]);
        ids.push_back(cropped(prompts[i]));
    }
    return forward_packed(caches, ids);
}

std::vector<Tensor> MiniGPT::continue_generation_batch(const std::vector<int>& tokens) {
    if (tokens.size() != batch_caches_.size()) throw std::invalid_argument("continue_generation_batch: size");
    std::vector<Tensor> out(tokens.size());
    std::vector<size_t> active;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!make_room(batch_caches_[i], tokens[i], out[i])) active.push_back(i);
    }
    if (active.empty()) return out;
    // One step for all remaining sequences: one new token each.
    std::vector<KVCache*> caches;
    std::vector<std::vector<int>> ids;
    for (size_t i : active) {
        caches.push_back(&batch_caches_[i]);
        ids.push_back({tokens[i]});
    }
    std::vector<Tensor> step = forward_packed(caches, ids);
    for (size_t b = 0; b < active.size(); ++b) out[active[b]] = step[b];
    return out;
}

bool MiniGPT::continue_generation_greedy(int token, int& best, Tensor& logits) {
    std::vector<int> b;
    std::vector<Tensor> lg;
    if (!greedy_step({&cache_}, {token}, b, lg)) return false;
    best = b.at(0);
    if (!lg.empty()) logits = std::move(lg[0]);
    return true;
}

bool MiniGPT::continue_generation_batch_greedy(const std::vector<int>& tokens, std::vector<int>& best,
                                               std::vector<Tensor>& logits) {
    if (tokens.size() != batch_caches_.size()) throw std::invalid_argument("continue_generation_batch_greedy: size");
    std::vector<KVCache*> caches;
    for (KVCache& c : batch_caches_) caches.push_back(&c);
    return greedy_step(caches, tokens, best, logits);
}

bool MiniGPT::continue_generation_top_k(int token, int k, real temperature, TopKRow& row, Tensor& logits) {
    std::vector<TopKRow> r;
    std::vector<Tensor> lg;
    if (!top_k_step({&cache_}, {token}, k, temperature, r, lg)) return false;
    row = std::move(r.at(0));
    if (!lg.empty()) logits = std::move(lg[0]);
    return true;
}

bool MiniGPT::continue_generation_batch_top_k(const std::vector<int>& tokens, int k, real temperature,
                                              std::vector<TopKRow>& rows, std::vector<Tensor>& logits) {
    if (tokens.size() != batch_caches_.size()) throw std::invalid_argument("continue_generation_batch_top_k: size");
    std::vector<KVCache*> caches;
    for (KVCache& c : batch_caches_) caches.push_back(&c);
    return top_k_step(caches, tokens, k, temperature, rows, logits);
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
