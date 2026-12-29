#include "nn/models/language_model.h"

#include <algorithm>
#include <cmath>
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
    // The random number is drawn first: nothing else here uses rng.
    return sample_token_u(logits, opt, rng.uniform01());
}

int sample_token_u(Tensor& logits, const SamplingOptions& opt, double u) {
    const int V = static_cast<int>(logits.size());
    if (opt.top_k == 1 && V > 0) {
        // Greedy. With one largest logit, the steps below keep only it, give it
        // probability exactly 1 and return it for every u: find it directly
        // (GPT-2: one pass over 50,257 logits instead of a selection, a softmax
        // and a sum). Ties and non-finite values take the general path.
        const real* z = logits.data();
        int best = 0;
        bool tie = false, finite = std::isfinite(z[0]);
        for (int v = 1; v < V; ++v) {
            finite = finite && std::isfinite(z[v]);
            if (z[v] > z[best]) {
                best = v;
                tie = false;
            } else if (z[v] == z[best]) {
                tie = true;
            }
        }
        if (finite && !tie) return best;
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
        double r = u * kept, acc = 0.0;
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
    double r = u, acc = 0.0;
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
    // Greedy without repetition controls: the model may pick the token where
    // the logits are (chapter 6.36). The random number is drawn all the same.
    const bool greedy = opt.use_cache && opt.top_k == 1 && !controls;
    for (int step = 0; step < max_new_tokens; ++step) {
        Tensor logits;
        int best = -1;
        bool picked = false;
        if (!opt.use_cache) {
            logits = model.next_token_logits(prompt);  // recompute the full context
        } else if (step == 0) {
            logits = model.begin_generation(prompt);   // prefill (fills the KV cache)
        } else if (!(greedy && (picked = model.continue_generation_greedy(prompt.back(), best, logits)))) {
            logits = model.continue_generation(prompt.back());  // one new token
        }
        if (controls) apply_repetition_controls(logits, prompt, from, opt);
        int tok;
        if (picked && best >= 0) {
            rng.uniform01();
            tok = best;
        } else {
            tok = sample_token(logits, opt, rng);
        }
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
    const bool greedy = opt.use_cache && opt.top_k == 1 && !controls;  // see generate()
    std::vector<int> best;
    for (int step = 0; step < max_new_tokens && running > 0; ++step) {
        std::vector<Tensor> logits;
        bool picked = false;
        if (!opt.use_cache) {
            for (auto& p : prompts) logits.push_back(model.next_token_logits(p));
        } else if (step == 0) {
            logits = model.begin_generation_batch(prompts);
        } else {
            std::vector<int> last;
            for (size_t i = 0; i < prompts.size(); ++i) last.push_back(done[i] ? fed[i] : prompts[i].back());
            if (!(greedy && (picked = model.continue_generation_batch_greedy(last, best, logits))))
                logits = model.continue_generation_batch(last);
        }
        // Random numbers in sequence order, as if sampled one after the other;
        // then each sequence is sampled on its own thread (GPT-2, 8 sequences:
        // 3.7 ms per step one after the other, chapter 6.35).
        std::vector<int> active;
        std::vector<double> u(prompts.size(), 0.0);
        for (size_t i = 0; i < prompts.size(); ++i)
            if (!done[i]) {
                active.push_back(static_cast<int>(i));
                u[i] = rng.uniform01();
            }
        std::vector<int> toks(prompts.size(), 0);
        const int A = static_cast<int>(active.size());
        const long long work = static_cast<long long>(A) * (logits.empty() ? 0 : static_cast<long long>(logits[0].size()));
#pragma omp parallel for schedule(dynamic, 1) if (A > 1 && work >= (1LL << 16))
        for (int a = 0; a < A; ++a) {
            const size_t i = static_cast<size_t>(active[static_cast<size_t>(a)]);
            if (picked && best[i] >= 0) {
                toks[i] = best[i];
                continue;
            }
            if (controls) apply_repetition_controls(logits[i], prompts[i], from[i], opt);
            toks[i] = sample_token_u(logits[i], opt, u[i]);
        }
        for (size_t i = 0; i < prompts.size(); ++i) {
            if (done[i]) continue;
            const int tok = toks[i];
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
