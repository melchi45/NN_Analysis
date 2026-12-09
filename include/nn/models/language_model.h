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

protected:
    std::vector<int> gen_context_;
};

struct SamplingOptions {
    real temperature = real(1.0);  // <1: more conservative, >1: more random
    int top_k = 0;                  // 0 = sample from the whole vocabulary
    bool use_cache = true;          // use begin/continue_generation (KV cache for GPT)
};

// Autoregressive generation: repeatedly predict, sample and append a token.
std::vector<int> generate(LanguageModel& model, std::vector<int> prompt, int max_new_tokens,
                          const SamplingOptions& opt, Rng& rng);

// Save / load model + tokenizer (see serialize.h for the format).
void save_language_model(const std::string& path, LanguageModel& model, const CharTokenizer& tok);
std::unique_ptr<LanguageModel> load_language_model(const std::string& path, CharTokenizer& tok);

}  // namespace nn
