#include "nn/models/language_model.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "nn/models/char_mlp.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/serialize.h"

namespace nn {

std::vector<int> generate(LanguageModel& model, std::vector<int> prompt, int max_new_tokens,
                          const SamplingOptions& opt, Rng& rng) {
    const int V = model.vocab_size();
    std::vector<real> probs(static_cast<size_t>(V));
    for (int step = 0; step < max_new_tokens; ++step) {
        Tensor logits;
        if (!opt.use_cache) {
            logits = model.next_token_logits(prompt);  // recompute the full context
        } else if (step == 0) {
            logits = model.begin_generation(prompt);   // prefill (fills the KV cache)
        } else {
            logits = model.continue_generation(prompt.back());  // one new token
        }
        if (opt.top_k > 0 && opt.top_k < V) {
            // Keep only the k most likely tokens
            std::vector<real> sorted(logits.data(), logits.data() + V);
            std::nth_element(sorted.begin(), sorted.begin() + (opt.top_k - 1), sorted.end(),
                             [](real a, real b) { return a > b; });
            const real kth = sorted[static_cast<size_t>(opt.top_k - 1)];
            for (int v = 0; v < V; ++v)
                if (logits[static_cast<size_t>(v)] < kth) logits[static_cast<size_t>(v)] = real(-1e9);
        }
        const real temp = opt.temperature > real(0) ? opt.temperature : real(1e-6);
        ops::softmax_row(logits.data(), probs.data(), V, temp);
        // Sample from the categorical distribution
        double r = rng.uniform01(), acc = 0.0;
        int next = V - 1;
        for (int v = 0; v < V; ++v) {
            acc += probs[static_cast<size_t>(v)];
            if (r < acc) {
                next = v;
                break;
            }
        }
        prompt.push_back(next);
    }
    return prompt;
}

void save_language_model(const std::string& path, LanguageModel& model, const CharTokenizer& tok) {
    CheckpointHeader h;
    h.model_type = model.type();
    h.config = model.config();
    save_checkpoint(path, h, tok, model.parameters());
}

std::unique_ptr<LanguageModel> load_language_model(const std::string& path, CharTokenizer& tok) {
    CheckpointHeader h;
    read_checkpoint_header(path, h, tok);
    Rng rng(0);
    std::unique_ptr<LanguageModel> model;
    if (h.model_type == "char_mlp") {
        model.reset(new CharMLP(CharMLP::config_from(h.config), rng));
    } else if (h.model_type == "gpt") {
        model.reset(new MiniGPT(MiniGPT::config_from(h.config), rng));
    }
    if (!model) throw std::runtime_error("unknown model type in checkpoint: " + h.model_type);
    load_checkpoint_params(path, model->parameters());
    return model;
}

}  // namespace nn
