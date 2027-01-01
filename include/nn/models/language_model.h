// Common interface of the language models (CharMLP, MiniGPT) so that
// checkpoint loading and text generation work the same for both.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nn/data/tokenizer.h"
#include "nn/module.h"
#include "nn/random.h"

namespace nn {

// Where a model keeps its KV cache during generation (MiniGPT; other models
// ignore it). auto: on the GPU in CUDA builds with a GPU when the model is
// large enough for the GPU to be faster (MiniGPT::kv_device_auto_gpu).
enum class KvDevice { Auto, Cpu, Gpu };
KvDevice parse_kv_device(const std::string& s);  // "auto" | "cpu" | "gpu"

// The candidates of top-k sampling for one row of logits: every logit at
// least the k-th largest (ties with the k-th included), sorted by id. The
// others are the ones sample_token_u sets to -1e9.
struct TopKRow {
    std::vector<int> ids;
    std::vector<real> logits;
};

class LanguageModel : public Module {
public:
    virtual std::string type() const = 0;
    virtual std::map<std::string, int> config() const = 0;
    virtual int vocab_size() const = 0;
    virtual int context_size() const = 0;

    // Logits [vocab] for the token that follows `context`
    // (only the last context_size() tokens are used).
    virtual Tensor next_token_logits(const std::vector<int>& context) = 0;

    // Placement of the KV cache for the next begin_generation*() call.
    virtual void set_kv_device(KvDevice) {}
    // True when the current generation keeps its cache on the GPU.
    virtual bool kv_on_gpu() const { return false; }

    // Incremental generation. begin_generation() returns the logits after the
    // prompt; each continue_generation(token) appends one token and returns
    // the logits for the next one. The default recomputes the whole context
    // with next_token_logits(); MiniGPT overrides both with a KV cache.
    virtual Tensor begin_generation(const std::vector<int>& prompt) {
        gen_context_ = prompt;
        return next_token_logits(gen_context_);
    }
    virtual Tensor continue_generation(int token) {
        gen_context_.push_back(token);
        return next_token_logits(gen_context_);
    }

    // Batched generation: one context per prompt, one new token per sequence
    // per call. The default handles the sequences one after another;
    // MiniGPT overrides it with per-sequence KV caches and batched matrices.
    virtual std::vector<Tensor> begin_generation_batch(const std::vector<std::vector<int>>& prompts) {
        gen_contexts_ = prompts;
        std::vector<Tensor> out;
        for (auto& c : gen_contexts_) out.push_back(next_token_logits(c));
        return out;
    }
    virtual std::vector<Tensor> continue_generation_batch(const std::vector<int>& tokens) {
        std::vector<Tensor> out;
        for (size_t i = 0; i < tokens.size(); ++i) {
            gen_contexts_[i].push_back(tokens[i]);
            out.push_back(next_token_logits(gen_contexts_[i]));
        }
        return out;
    }

    // Greedy steps that leave the logits where they are (chapter 6.36). A
    // model that can find the largest logit of each new row itself (MiniGPT
    // with the KV cache on the GPU) appends the token(s) as above, returns
    // true and sets best to that logit's index, one per sequence. A sequence
    // whose largest logit is not unique, or that has a logit that is not
    // finite, gets -1: those are the cases sample_token_u's greedy path leaves
    // to its general path, which needs the logits, so `logits` then holds
    // every sequence's logits, as continue_generation(_batch) returns them.
    // Returning false (the default) changes nothing: the caller continues
    // with continue_generation(_batch).
    virtual bool continue_generation_greedy(int /*token*/, int& /*best*/, Tensor& /*logits*/) { return false; }
    virtual bool continue_generation_batch_greedy(const std::vector<int>& /*tokens*/, std::vector<int>& /*best*/,
                                                  std::vector<Tensor>& /*logits*/) {
        return false;
    }

    // Top-k steps (1 < k < V) that bring back only the candidates (chapter
    // 6.37): the same contract as the greedy steps, with rows[i] instead of
    // best[i]: the logits at least the k-th largest of sequence i, which is
    // all sample_top_k_u needs. A sequence for which that would not give
    // sample_token_u's token (top_k_exact is false: a logit not finite, too
    // many ties, or a temperature at which the dropped logits keep some
    // probability) gets empty rows[i], and `logits` then holds every
    // sequence's logits. temperature is SamplingOptions::temperature.
    virtual bool continue_generation_top_k(int /*token*/, int /*k*/, real /*temperature*/, TopKRow& /*row*/,
                                           Tensor& /*logits*/) {
        return false;
    }
    virtual bool continue_generation_batch_top_k(const std::vector<int>& /*tokens*/, int /*k*/, real /*temperature*/,
                                                 std::vector<TopKRow>& /*rows*/, std::vector<Tensor>& /*logits*/) {
        return false;
    }

protected:
    std::vector<int> gen_context_;
    std::vector<std::vector<int>> gen_contexts_;
};

struct SamplingOptions {
    real temperature = real(1.0);  // <1: more conservative, >1: more random
    int top_k = 0;                  // 0 = sample from the whole vocabulary
    real top_p = real(1.0);         // nucleus: the most likely tokens whose probabilities
                                    // (after temperature) add up to p; 1 = off
    bool use_cache = true;          // use begin/continue_generation (KV cache for GPT)
    std::vector<int> stop_tokens;   // generation ends after one of these (it is kept in the output)
    // Against repetition (applied to the logits before top-k; see
    // apply_repetition_controls). Both look at the generated tokens only,
    // unless penalize_prompt is set.
    real repetition_penalty = real(1.0);  // >1: tokens already used become less likely; 1 = off
    int no_repeat_ngram = 0;              // n > 0: never repeat an n-gram of tokens; 0 = off
    bool penalize_prompt = false;         // also count the prompt's tokens
    // Given the logits and the tokens so far, lowers the logits of tokens that
    // must not come next (to -1e9). Returns true when it decided the choice, and
    // the repetition controls are then left out for this token. Called from
    // several threads in generate_batch; must not throw.
    std::function<bool(Tensor&, const std::vector<int>&)> restrict_tokens;
};

// The repetition controls of opt, applied to logits [V] for the next token
// after seq; seq[from..] is the history they look at (from = the prompt length
// unless opt.penalize_prompt). Stop tokens are never penalized or banned.
//   repetition_penalty θ (Keskar et al., 2019): for each distinct token of the
//     history, a positive logit is divided by θ and a negative one multiplied
//     by θ, so the token always becomes less likely.
//   no_repeat_ngram n: if the last n-1 tokens already occurred followed by t,
//     token t gets logit -1e9 (the n-gram would repeat).
void apply_repetition_controls(Tensor& logits, const std::vector<int>& seq, size_t from,
                               const SamplingOptions& opt);

// Draw one token from logits [V]: top-k on the logits, softmax with the
// temperature, top-p on the probabilities, then a categorical sample from
// what is left (renormalized).
int sample_token(Tensor logits, const SamplingOptions& opt, Rng& rng);
// The same with the random number u in [0, 1) drawn by the caller (sample_token
// draws exactly one, rng.uniform01()); logits are overwritten. With top_k = 1
// and a single largest logit the answer is that token, found in one pass.
int sample_token_u(Tensor& logits, const SamplingOptions& opt, double u);
// sample_token_u for a row of V logits of which only the top-k candidates
// are known (opt.top_k = k with 1 < k < V, row as in TopKRow): the same token
// when top_k_exact(row, opt.temperature). It computes the softmax over the
// candidates alone, in id order, which gives the same sums because every
// other logit, set to -1e9, has probability exactly 0.
int sample_top_k_u(const TopKRow& row, int V, const SamplingOptions& opt, double u);
// True when the logits sample_token_u sets to -1e9 get probability exactly 0
// at this temperature (exp underflows), given the candidates in row.
bool top_k_exact(const TopKRow& row, real temperature);

// Autoregressive generation: repeatedly predict, sample and append a token,
// until max_new_tokens or a token of opt.stop_tokens.
std::vector<int> generate(LanguageModel& model, std::vector<int> prompt, int max_new_tokens,
                          const SamplingOptions& opt, Rng& rng);

// Several prompts at once. At every step the sequences that have not stopped
// are sampled in order 0..N-1 from the shared rng: each draws its random number
// in that order, then the sequences are sampled in parallel (the same tokens as
// one after the other). With greedy sampling (top_k = 1) the result equals
// calling generate() on each prompt separately.
std::vector<std::vector<int>> generate_batch(LanguageModel& model, std::vector<std::vector<int>> prompts,
                                             int max_new_tokens, const SamplingOptions& opt, Rng& rng);

// Save / load model + tokenizer (see serialize.h for the format).
void save_language_model(const std::string& path, LanguageModel& model, const Tokenizer& tok);
std::unique_ptr<LanguageModel> load_language_model(const std::string& path, std::unique_ptr<Tokenizer>& tok);

}  // namespace nn
