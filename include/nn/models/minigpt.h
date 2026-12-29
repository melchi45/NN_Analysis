// Stage 5: a small GPT (decoder-only transformer language model).
//
//   tokens [B,T] -> token embedding (+ position embedding)    [B,T,C]
//                -> n_layer x TransformerBlock                [B,T,C]
//                -> LayerNorm -> Linear(C, V)                 [B,T,V] logits
//
// Trained with softmax cross-entropy on the next token at *every* position.
//
// Options (GPTConfig):
//   tie_weights       the output projection reuses the token embedding matrix
//   dropout_permille  dropout probability x 1000 (embeddings, attention
//                     weights, residual branches); training mode only
//   rope              rotary position embeddings in the attention instead of
//                     the learned position table wpe
//
// Generation uses a KV cache per sequence (KVCache): the keys and values of
// earlier positions are kept, so each new token costs one position. The cache
// lives in host memory, or in GPU memory (set_kv_device, CUDA builds): then
// every layer of a generation step runs on the GPU and only the logits of
// the last position come back to the host.
#pragma once

#include <memory>
#include <vector>

#include "nn/layers/dropout.h"
#include "nn/layers/embedding.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"
#include "nn/layers/transformer_block.h"
#include "nn/models/language_model.h"

namespace nn {

struct GPTConfig {
    int vocab_size = 0;
    int block_size = 64;        // maximum context length T
    int n_layer = 4;
    int n_head = 4;
    int n_embd = 64;
    int tie_weights = 0;        // 1: lm_head shares the weights of wte
    int dropout_permille = 0;   // e.g. 100 = dropout 0.1
    int rope = 0;               // 1: rotary position embeddings, no wpe
};

// Per-sequence generation state.
struct DecodeGraph;  // a decoding step as a CUDA graph (minigpt.cpp)

struct KVCache {
    std::vector<std::vector<real>> k, v;  // per layer, [rows, C] (host cache)
    bool gpu = false;                     // the cache lives on the GPU instead:
    Tensor dev;                           //   [n_layer, 2, block_size, C], keys then values
    std::vector<int> tokens;              // tokens currently in the cache
    int len = 0;                          // rows in the cache
    long long next_pos = 0;               // absolute position of the next token
};

class MiniGPT : public LanguageModel {
public:
    MiniGPT(const GPTConfig& cfg, Rng& rng);

    // ids: B*T tokens (row-major [B,T]) -> logits [B,T,V]
    Tensor forward(const std::vector<int>& ids, int B, int T);
    void backward(const Tensor& dlogits);

    // Random numbers for dropout masks (needed only when training with
    // dropout_permille > 0). Use the training RNG so runs stay resumable.
    void set_dropout_rng(Rng* rng);
    void set_training(bool on) override;

    std::string type() const override { return "gpt"; }
    std::map<std::string, int> config() const override;
    int vocab_size() const override { return cfg_.vocab_size; }
    int context_size() const override { return cfg_.block_size; }
    Tensor next_token_logits(const std::vector<int>& context) override;
    void collect_parameters(std::vector<Parameter*>& out) override;

    // KV-cache generation (see LanguageModel). Within block_size the logits
    // equal next_token_logits() on the same context. When the cache is full:
    //   rope: the oldest row is dropped and generation continues (a true
    //         sliding window, because scores depend only on relative positions)
    //   learned positions: the cache is rebuilt from the last block_size/2
    //         tokens, since positions only go up to block_size
    Tensor begin_generation(const std::vector<int>& prompt) override;
    Tensor continue_generation(int token) override;
    std::vector<Tensor> begin_generation_batch(const std::vector<std::vector<int>>& prompts) override;
    std::vector<Tensor> continue_generation_batch(const std::vector<int>& tokens) override;
    // With the cache on the GPU: the largest logits are found there and only
    // their indices come back (chapter 6.36). False when the cache is on the
    // host, or full with learned positions (continue_generation(_batch)
    // rebuilds it); with rope a full cache drops its oldest row, as there.
    // Also false for steps with fewer than greedy_min_logits() logits in all
    // (default 2^15): there one more kernel launch costs more than finding the
    // largest of a few logits on the host (character models, chapter 6.36).
    bool continue_generation_greedy(int token, int& best, Tensor& logits) override;
    bool continue_generation_batch_greedy(const std::vector<int>& tokens, std::vector<int>& best,
                                          std::vector<Tensor>& logits) override;
    // Top-k the same way (chapter 6.37): only the candidates come back. The
    // same conditions, and k at most kTopKMax.
    bool continue_generation_top_k(int token, int k, real temperature, TopKRow& row, Tensor& logits) override;
    bool continue_generation_batch_top_k(const std::vector<int>& tokens, int k, real temperature,
                                         std::vector<TopKRow>& rows, std::vector<Tensor>& logits) override;
    static constexpr int kTopKMax = 1024;
    void set_greedy_min_logits(long long n) { greedy_min_logits_ = n; }  // for tests and measurements
    long long greedy_min_logits() const { return greedy_min_logits_; }
    void reset_cache() { reset(cache_); }
    void set_kv_device(KvDevice d) override { kv_device_ = d; }
    bool kv_on_gpu() const override { return cache_.gpu || (!batch_caches_.empty() && batch_caches_[0].gpu); }
    // KvDevice::Auto puts the cache on the GPU when CUDA is available and one
    // generated token needs at least this many multiply-adds in the weight
    // products (12 n_layer C^2 + V C). Below it the CPU is faster for a single
    // sequence (chapter 6.32: 3.2 M is faster on the CPU, 10.6 M on the GPU).
    static constexpr long long kv_device_auto_gpu = 1LL << 23;
    int cache_length() const { return cache_.len; }
    // With the cache on the GPU, a step runs with fused kernels (fewer
    // launches, the same numbers; chapter 6.33). Off: one launch per layer
    // operation, as in chapter 6.32. For tests and measurements.
    void set_decode_fusion(bool on) { decode_fusion_ = on; }
    // Decoding steps (one new token per sequence) with fused kernels are
    // recorded once as a CUDA graph and then replayed with one launch: the
    // same kernels on the same buffers, only the step's ids and positions are
    // uploaded (chapter 6.33). Off: launched one by one. For tests and measurements.
    void set_decode_graph(bool on) {
        decode_graph_ = on;
        graph_.reset();
    }
    long long decode_graph_launches() const { return graph_launches_; }  // steps replayed so far
    // Format of the weights in fused GPU steps (chapter 6.34). fp32 (default):
    // the weights as trained. bf16 / fp16: the products of the transformer
    // blocks and the head read a 16-bit copy of their weights, kept on the GPU
    // and made again after every reset() (a new generation), and round their
    // input to the same format; sums stay float. Half the bytes per token, so
    // faster where a step is bound by memory bandwidth, but the logits change
    // by the rounding. Plain steps (set_decode_fusion(false)), the KV cache on
    // the host and mixed-precision training ignore it.
    void set_decode_precision(Precision p);
    Precision decode_precision() const { return decode_prec_; }

    static GPTConfig config_from(const std::map<std::string, int>& m);
    const GPTConfig& cfg() const { return cfg_; }
    TransformerBlock& block(int i) { return *blocks_[static_cast<size_t>(i)]; }

private:
    Tensor head_forward(const Tensor& h);      // [.., C] -> [.., V]
    Tensor head_backward(const Tensor& dlogits);
    void reset(KVCache& c) const;
    Tensor prefill(KVCache& c, const std::vector<int>& prompt);
    // Runs new tokens through the model using and extending cache c;
    // returns the logits of the last new position [V].
    Tensor forward_incremental(KVCache& c, const std::vector<int>& new_ids);
    // The same for several caches at once: sequence s gets new_ids[s] (any
    // length >= 1). All new rows go through the position-wise layers as one
    // matrix; the final LayerNorm and the head run only on the last new row of
    // each sequence. Returns the logits [V] of that row for every sequence.
    std::vector<Tensor> forward_packed(const std::vector<KVCache*>& caches,
                                       const std::vector<std::vector<int>>& new_ids);
    std::vector<int> cropped(const std::vector<int>& prompt) const;
    // Makes room in a full cache. Returns true if the token was consumed by a
    // rebuild (learned positions), in which case `logits` is set.
    bool make_room(KVCache& c, int token, Tensor& logits);
    Tensor embed(const std::vector<int>& ids, const std::vector<int>& pos, int B, int T);
    bool want_gpu_cache() const;  // decides KVCache::gpu at reset()
    std::vector<Tensor> forward_packed_device(const std::vector<KVCache*>& caches,
                                              const std::vector<std::vector<int>>& new_ids);
    // The GPU part of forward_packed_device: runs the step, extends the caches
    // and returns the logits [.., S, V], still on the GPU (in `storage`, or the
    // graph's own output).
    const Tensor& logits_device(const std::vector<KVCache*>& caches, const std::vector<std::vector<int>>& new_ids,
                                Tensor& storage);
    // Logits [.., S, V] on the GPU -> one host tensor [V] per row, copied
    // through a page-locked buffer (pinned_).
    std::vector<Tensor> split_logits(const Tensor& logits);
    // The greedy steps of both continue_generation*_greedy (the caches must
    // have room for one more row).
    // One decoding step whose logits stay on the GPU (make_room, then
    // logits_device), or null when this step cannot run that way (host cache,
    // full cache with learned positions, fewer than greedy_min_logits() logits).
    const Tensor* gpu_step(const std::vector<KVCache*>& caches, const std::vector<int>& tokens, Tensor& storage);
    bool greedy_step(const std::vector<KVCache*>& caches, const std::vector<int>& tokens, std::vector<int>& best,
                     std::vector<Tensor>& logits);
    // The same for continue_generation*_top_k.
    bool top_k_step(const std::vector<KVCache*>& caches, const std::vector<int>& tokens, int k, real temperature,
                    std::vector<TopKRow>& rows, std::vector<Tensor>& logits);
    // Fused GPU forward of one step: the rows after the final LayerNorm [1, N, C].
    Tensor fused_rows_device(const dev::KvStep& step, int N);
    // The head of a fused step: head_forward, or the 16-bit head weights.
    Tensor fused_head(const Tensor& rows);
    void refresh_decode_weights();  // the 16-bit copies, from the current weights
    // A decoding step through the CUDA graph; null when this step runs without it
    // (the first decoding step after a reset, or after a failed capture).
    const Tensor* decode_graph_step(const std::vector<real*>& bases, const std::vector<int>& seq,
                                    const std::vector<int>& slot, const std::vector<long long>& rope_pos,
                                    const std::vector<int>& ids, const std::vector<int>& pos);

    GPTConfig cfg_;
    Embedding wte_;                      // token embedding    [V, C]
    std::unique_ptr<Embedding> wpe_;     // position embedding [block_size, C], null with rope
    Dropout drop_emb_;
    std::vector<std::unique_ptr<TransformerBlock>> blocks_;
    LayerNorm ln_f_;
    std::unique_ptr<Linear> lm_head_;    // null when tie_weights
    Tensor head_in_;                     // cached input of the tied head

    KvDevice kv_device_ = KvDevice::Auto;
    bool decode_fusion_ = true;
    bool decode_graph_ = true;
    mutable std::shared_ptr<DecodeGraph> graph_;  // dropped at every reset()
    mutable bool graph_failed_ = false;
    long long graph_launches_ = 0;
    Precision decode_prec_ = Precision::fp32;
    // 16-bit weights of the fused steps: per block qkv, proj, fc, fc_proj,
    // then the head. Rounded again after every reset() (w16_stale_).
    std::vector<std::unique_ptr<HalfTensor>> w16_;
    mutable bool w16_stale_ = true;
    std::shared_ptr<void> pinned_;       // page-locked host buffer for the logits (split_logits)
    size_t pinned_bytes_ = 0;
    long long greedy_min_logits_ = 1LL << 15;
    KVCache cache_;                      // single-sequence generation
    std::vector<KVCache> batch_caches_;  // batched generation
};

// A copy of `src` with a larger vocabulary (fine-tuning with new tokens, such
// as the chat special tokens). All weights are copied; the rows of the new
// tokens in wte (and lm_head, if untied) keep the N(0, 0.02) initialization
// of a fresh model built with `rng`. The old tokens keep their ids, so the
// logits of the old tokens are unchanged.
std::unique_ptr<MiniGPT> extend_vocab(MiniGPT& src, int new_vocab, Rng& rng);

}  // namespace nn
