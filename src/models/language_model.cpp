#include "nn/models/language_model.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "nn/models/char_mlp.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/serialize.h"

namespace nn {

KvDevice parse_kv_device(const std::string& s) {
    if (s == "auto") return KvDevice::Auto;
    if (s == "cpu") return KvDevice::Cpu;
    if (s == "gpu") return KvDevice::Gpu;
    throw std::invalid_argument("unknown KV cache device '" + s + "' (auto, cpu or gpu)");
}

void apply_repetition_controls(Tensor& logits, const std::vector<int>& seq, size_t from,
                               const SamplingOptions& opt) {
    const int V = static_cast<int>(logits.size());
    if (from > seq.size()) from = seq.size();
    auto is_stop = [&opt](int t) {
        return std::find(opt.stop_tokens.begin(), opt.stop_tokens.end(), t) != opt.stop_tokens.end();
    };
    if (opt.repetition_penalty != real(1) && opt.repetition_penalty > real(0)) {
        std::vector<char> seen(static_cast<size_t>(V), 0);
        for (size_t i = from; i < seq.size(); ++i) {
            const int t = seq[i];
            if (t < 0 || t >= V || seen[static_cast<size_t>(t)] || is_stop(t)) continue;
            seen[static_cast<size_t>(t)] = 1;
            real& l = logits[static_cast<size_t>(t)];
            l = l > real(0) ? l / opt.repetition_penalty : l * opt.repetition_penalty;
        }
    }
    const size_t n = opt.no_repeat_ngram > 0 ? static_cast<size_t>(opt.no_repeat_ngram) : 0;
    const size_t len = seq.size() - from;
    if (n > 0 && len >= n) {
        // The last n-1 tokens are the prefix; every earlier place where the
        // same prefix occurs bans the token that followed it.
        const size_t p = seq.size() - (n - 1);
        for (size_t i = from; i + n <= seq.size(); ++i) {
            if (!std::equal(seq.begin() + static_cast<std::ptrdiff_t>(i),
                            seq.begin() + static_cast<std::ptrdiff_t>(i + n - 1),
                            seq.begin() + static_cast<std::ptrdiff_t>(p)))
                continue;
            const int t = seq[i + n - 1];
            if (t >= 0 && t < V && !is_stop(t)) logits[static_cast<size_t>(t)] = real(-1e9);
        }
    }
}

int sample_token(Tensor logits, const SamplingOptions& opt, Rng& rng) {
    const int V = static_cast<int>(logits.size());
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
    std::vector<real> probs(static_cast<size_t>(V));
    ops::softmax_row(logits.data(), probs.data(), V, temp);
    if (opt.top_p > real(0) && opt.top_p < real(1)) {
        // Nucleus: the smallest set of most likely tokens whose probabilities
        // add up to at least p (ties: the smaller id first, so the set is
        // deterministic). The rest get probability 0; the kept ones are
        // renormalized by the sampling loop below (r is scaled by their sum).
        std::vector<int> order(static_cast<size_t>(V));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&probs](int a, int b) {
            const real pa = probs[static_cast<size_t>(a)], pb = probs[static_cast<size_t>(b)];
            return pa != pb ? pa > pb : a < b;
        });
        double kept = 0.0;
        size_t n = 0;
        while (n < order.size() && (n == 0 || kept < static_cast<double>(opt.top_p)))
            kept += probs[static_cast<size_t>(order[n++])];
        for (size_t i = n; i < order.size(); ++i) probs[static_cast<size_t>(order[i])] = real(0);
        double r = rng.uniform01() * kept, acc = 0.0;
        int last = order[0];
        for (int v = 0; v < V; ++v) {
            if (probs[static_cast<size_t>(v)] == real(0)) continue;
            last = v;
            acc += probs[static_cast<size_t>(v)];
            if (r < acc) return v;
        }
        return last;
    }
    // Sample from the categorical distribution
    double r = rng.uniform01(), acc = 0.0;
    for (int v = 0; v < V; ++v) {
        acc += probs[static_cast<size_t>(v)];
        if (r < acc) return v;
    }
    return V - 1;
}

std::vector<int> generate(LanguageModel& model, std::vector<int> prompt, int max_new_tokens,
                          const SamplingOptions& opt, Rng& rng) {
    const bool controls = opt.repetition_penalty != real(1) || opt.no_repeat_ngram > 0;
    const size_t from = opt.penalize_prompt ? 0 : prompt.size();
    for (int step = 0; step < max_new_tokens; ++step) {
        Tensor logits;
        if (!opt.use_cache) {
            logits = model.next_token_logits(prompt);  // recompute the full context
        } else if (step == 0) {
            logits = model.begin_generation(prompt);   // prefill (fills the KV cache)
        } else {
            logits = model.continue_generation(prompt.back());  // one new token
        }
        if (controls) apply_repetition_controls(logits, prompt, from, opt);
        const int tok = sample_token(logits, opt, rng);
        prompt.push_back(tok);
        if (std::find(opt.stop_tokens.begin(), opt.stop_tokens.end(), tok) != opt.stop_tokens.end()) break;
    }
    return prompt;
}

std::vector<std::vector<int>> generate_batch(LanguageModel& model, std::vector<std::vector<int>> prompts,
                                             int max_new_tokens, const SamplingOptions& opt, Rng& rng) {
    // A stopped sequence stays in the batch (the model keeps one context per
    // prompt) but its output no longer grows; `fed` is what its cache saw last.
    std::vector<char> done(prompts.size(), 0);
    std::vector<int> fed(prompts.size(), 0);
    const bool controls = opt.repetition_penalty != real(1) || opt.no_repeat_ngram > 0;
    std::vector<size_t> from(prompts.size(), 0);
    if (!opt.penalize_prompt)
        for (size_t i = 0; i < prompts.size(); ++i) from[i] = prompts[i].size();
    size_t running = prompts.size();
    for (int step = 0; step < max_new_tokens && running > 0; ++step) {
        std::vector<Tensor> logits;
        if (!opt.use_cache) {
            for (auto& p : prompts) logits.push_back(model.next_token_logits(p));
        } else if (step == 0) {
            logits = model.begin_generation_batch(prompts);
        } else {
            std::vector<int> last;
            for (size_t i = 0; i < prompts.size(); ++i) last.push_back(done[i] ? fed[i] : prompts[i].back());
            logits = model.continue_generation_batch(last);
        }
        for (size_t i = 0; i < prompts.size(); ++i) {
            if (done[i]) continue;
            if (controls) apply_repetition_controls(logits[i], prompts[i], from[i], opt);
            const int tok = sample_token(logits[i], opt, rng);
            prompts[i].push_back(tok);
            fed[i] = tok;
            if (std::find(opt.stop_tokens.begin(), opt.stop_tokens.end(), tok) != opt.stop_tokens.end()) {
                done[i] = 1;
                --running;
            }
        }
    }
    return prompts;
}

void save_language_model(const std::string& path, LanguageModel& model, const Tokenizer& tok) {
    CheckpointHeader h;
    h.model_type = model.type();
    h.config = model.config();
    save_checkpoint(path, h, tok, model.parameters());
}

std::unique_ptr<LanguageModel> load_language_model(const std::string& path, std::unique_ptr<Tokenizer>& tok) {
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
    model->set_training(false);  // loaded models are used for inference
    return model;
}

}  // namespace nn
