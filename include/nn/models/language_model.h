// Common interface of the language models (CharMLP, MiniGPT) so that
// checkpoint loading and text generation work the same for both.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nn/data/tokenizer.h"
#include "nn/module.h"
#include "nn/random.h"

namespace nn {

class LanguageModel : public Module {
public:
    virtual std::string type() const = 0;
    virtual std::map<std::string, int> config() const = 0;
    virtual int vocab_size() const = 0;
    virtual int context_size() const = 0;

    // Logits [vocab] for the token that follows `context`
    // (only the last context_size() tokens are used).
    virtual Tensor next_token_logits(const std::vector<int>& context) = 0;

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
};

// Draw one token from logits [V]: top-k on the logits, softmax with the
// temperature, top-p on the probabilities, then a categorical sample from
// what is left (renormalized).
int sample_token(Tensor logits, const SamplingOptions& opt, Rng& rng);

// Autoregressive generation: repeatedly predict, sample and append a token,
// until max_new_tokens or a token of opt.stop_tokens.
std::vector<int> generate(LanguageModel& model, std::vector<int> prompt, int max_new_tokens,
                          const SamplingOptions& opt, Rng& rng);

// Several prompts at once. At every step the sequences that have not stopped
// are sampled in order 0..N-1 from the shared rng. With greedy sampling (top_k = 1) the result
// equals calling generate() on each prompt separately.
std::vector<std::vector<int>> generate_batch(LanguageModel& model, std::vector<std::vector<int>> prompts,
                                             int max_new_tokens, const SamplingOptions& opt, Rng& rng);

// Save / load model + tokenizer (see serialize.h for the format).
void save_language_model(const std::string& path, LanguageModel& model, const Tokenizer& tok);
std::unique_ptr<LanguageModel> load_language_model(const std::string& path, std::unique_ptr<Tokenizer>& tok);

}  // namespace nn
