#include "nn/models/evaluate.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nn/data/byte_bpe.h"
#include "nn/models/char_mlp.h"
#include "nn/models/minigpt.h"

namespace nn {

double EvalResult::loss() const { return tokens ? nats / static_cast<double>(tokens) : 0.0; }
double EvalResult::perplexity() const { return std::exp(loss()); }
double EvalResult::bits_per_token() const { return loss() / std::log(2.0); }
double EvalResult::bits_per_char() const {
    return characters ? nats / std::log(2.0) / static_cast<double>(characters) : 0.0;
}

namespace {

// -ln softmax(z)[target] in double, with the max subtracted (log-sum-exp):
// unlike the training loss there is no epsilon, so the value is exact even
// for confident predictions.
double NegLogProb(const real* z, int V, int target) {
    double mx = z[0];
    for (int v = 1; v < V; ++v) mx = std::max(mx, static_cast<double>(z[v]));
    double sum = 0.0;
    for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(z[v]) - mx);
    return mx + std::log(sum) - static_cast<double>(z[target]);
}

// Number of characters each token id stands for.
std::vector<size_t> CharsPerId(const Tokenizer& tok, int V) {
    std::vector<size_t> n(static_cast<size_t>(V));
    // Counting the bytes that start a character also works for byte-level
    // tokens that end inside a character (ByteBpeTokenizer).
    for (int id = 0; id < V; ++id) n[static_cast<size_t>(id)] = utf8_char_starts(tok.token_text(id));
    return n;
}

// Adds the rows of logits [rows, V] whose target is not kIgnore.
void Accumulate(const Tensor& logits, const std::vector<int>& targets, const std::vector<size_t>& chars,
                EvalResult& r) {
    const int V = logits.cols();
    const real* z = logits.data();
    for (size_t n = 0; n < targets.size(); ++n) {
        const int t = targets[n];
        if (t < 0) continue;
        r.nats += NegLogProb(z + n * static_cast<size_t>(V), V, t);
        r.tokens += 1;
        r.characters += chars[static_cast<size_t>(t)];
    }
}

constexpr int kSkip = -1;

// Windows per forward pass: opt.batch, lowered until the estimated memory of
// one pass fits opt.max_gib. Per window of T tokens the forward pass keeps
// the logits T*V (counted twice: host and GPU copy in the CUDA build), the
// attention weights layers*heads*T*T and about 16*C activations per position
// and layer (qkv, attention output, LayerNorms, MLP with its 4C hidden layer).
int GptBatch(const GPTConfig& c, int T, const EvalOptions& opt) {
    const int B = std::max(1, opt.batch);
    if (opt.max_gib <= 0) return B;
    const double t = static_cast<double>(T);
    const double per_window = static_cast<double>(sizeof(real)) *
                              (2.0 * t * c.vocab_size + static_cast<double>(c.n_layer) * c.n_head * t * t +
                               16.0 * c.n_layer * t * c.n_embd);
    const double fit = std::floor(opt.max_gib * 1024.0 * 1024.0 * 1024.0 / per_window);
    return static_cast<int>(std::max(1.0, std::min(static_cast<double>(B), fit)));
}

// Windows of T tokens moved by `stride`; window w covers inputs
// [s, s+T) and targets [s+1, s+T+1) and scores the targets after `scored`.
// The last window is moved back to end at the last token, so every window
// has length T and every target is scored exactly once.
EvalResult EvaluateGpt(MiniGPT& model, const std::vector<int>& tokens, const std::vector<size_t>& chars,
                       const EvalOptions& opt) {
    EvalResult r;
    const size_t N = tokens.size();
    const int T = static_cast<int>(std::min<size_t>(static_cast<size_t>(model.context_size()), N - 1));
    const int stride = opt.stride > 0 ? std::min(opt.stride, T) : T;
    const int B = GptBatch(model.cfg(), T, opt);
    r.batch = B;

    // Window starts and the first target index (into tokens) each one scores.
    std::vector<size_t> starts, first;
    size_t scored = 1;  // next target not scored yet
    for (size_t s = 0; scored < N; s += static_cast<size_t>(stride)) {
        const size_t st = std::min(s, N - 1 - static_cast<size_t>(T));
        starts.push_back(st);
        first.push_back(scored);
        scored = st + static_cast<size_t>(T) + 1;
    }

    std::vector<int> x, y;
    for (size_t w0 = 0; w0 < starts.size(); w0 += static_cast<size_t>(B)) {
        const int nb = static_cast<int>(std::min<size_t>(static_cast<size_t>(B), starts.size() - w0));
        x.assign(static_cast<size_t>(nb) * T, 0);
        y.assign(static_cast<size_t>(nb) * T, kSkip);
        for (int b = 0; b < nb; ++b) {
            const size_t s = starts[w0 + static_cast<size_t>(b)], f = first[w0 + static_cast<size_t>(b)];
            for (int t = 0; t < T; ++t) {
                const size_t i = static_cast<size_t>(b) * T + static_cast<size_t>(t);
                x[i] = tokens[s + static_cast<size_t>(t)];
                if (s + static_cast<size_t>(t) + 1 >= f) y[i] = tokens[s + static_cast<size_t>(t) + 1];
            }
        }
        Accumulate(model.forward(x, nb, T), y, chars, r);
    }
    return r;
}

// One row per target token t >= 1: the n tokens before it, padded on the
// left with tokens[0] as CharMLP::next_token_logits does.
EvalResult EvaluateCharMlp(CharMLP& model, const std::vector<int>& tokens, const std::vector<size_t>& chars,
                           const EvalOptions& opt) {
    EvalResult r;
    const size_t N = tokens.size();
    const int n = model.context_size();
    const size_t rows = static_cast<size_t>(std::max(1, opt.batch)) * 16;
    r.batch = std::max(1, opt.batch);
    std::vector<int> x, y;
    for (size_t t0 = 1; t0 < N; t0 += rows) {
        const size_t nb = std::min(rows, N - t0);
        x.assign(nb * static_cast<size_t>(n), tokens[0]);
        y.resize(nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t t = t0 + b;
            for (int k = 1; k <= n && static_cast<size_t>(k) <= t; ++k)
                x[b * static_cast<size_t>(n) + static_cast<size_t>(n - k)] = tokens[t - static_cast<size_t>(k)];
            y[b] = tokens[t];
        }
        Accumulate(model.forward(x, static_cast<int>(nb)), y, chars, r);
    }
    return r;
}

}  // namespace

EvalResult evaluate_tokens(LanguageModel& model, const Tokenizer& tok, const std::vector<int>& tokens,
                           const EvalOptions& opt) {
    if (tokens.size() < 2) throw std::runtime_error("evaluate_tokens: need at least 2 tokens");
    const int V = model.vocab_size();
    for (int t : tokens)
        if (t < 0 || t >= V) throw std::runtime_error("evaluate_tokens: token id outside the vocabulary");
    const std::vector<size_t> chars = CharsPerId(tok, V);

    const bool was_training = model.training();
    model.set_training(false);
    EvalResult r;
    try {
        if (auto* gpt = dynamic_cast<MiniGPT*>(&model)) {
            r = EvaluateGpt(*gpt, tokens, chars, opt);
        } else if (auto* mlp = dynamic_cast<CharMLP*>(&model)) {
            r = EvaluateCharMlp(*mlp, tokens, chars, opt);
        } else {
            throw std::runtime_error("evaluate_tokens: unsupported model type " + model.type());
        }
    } catch (...) {
        model.set_training(was_training);
        throw;
    }
    model.set_training(was_training);
    return r;
}

}  // namespace nn
