// Held-out evaluation of a language model: the exact average loss over every
// token of a text, perplexity and bits per character.
//
// Every token after the first is predicted once, from the tokens before it
// (at most context_size() of them):
//
//   L   = -(1/N) sum_t ln p(x_t | x_<t)        (nats per token)
//   PPL = e^L
//   bpc = N L / (ln 2 * characters of x_1..x_N)
//
// bpc does not depend on the tokenizer, so it compares a character model with
// a BPE model; the loss per token does not.
#pragma once

#include <vector>

#include "nn/data/tokenizer.h"
#include "nn/models/language_model.h"

namespace nn {

struct EvalOptions {
    // GPT: windows of context_size() tokens moved by `stride`. Each window
    // scores only the tokens no earlier window scored, so a smaller stride
    // gives every token a longer context at a higher cost.
    // 0 = context_size() (windows do not overlap, as in gpt_train's estimate).
    int stride = 0;
    int batch = 16;  // windows (GPT) or positions / 16 (char MLP) per forward pass
    // GPT: memory budget of one forward pass in GiB. A forward pass keeps the
    // logits [B, T, V] (twice with CUDA: a host and a GPU copy), the attention
    // weights [B, heads, T, T] of every layer and the block activations; the
    // batch is lowered until their estimate fits (at least one window).
    // GPT-2 small needs about 1.6 GiB per window of 1,024 tokens. <= 0 = no limit.
    double max_gib = 2.0;
};

struct EvalResult {
    size_t tokens = 0;          // tokens scored (all but the first)
    size_t characters = 0;      // Unicode characters of the scored tokens
    double nats = 0;            // sum of -ln p over the scored tokens
    int batch = 0;              // windows (GPT) or rows / 16 (char MLP) per forward pass used
    double loss() const;        // nats per token
    double perplexity() const;  // e^loss
    double bits_per_token() const;
    double bits_per_char() const;
};

// Scores tokens[1..] with `model` (CharMLP or MiniGPT) in evaluation mode
// (no dropout); the model's training mode is restored afterwards.
EvalResult evaluate_tokens(LanguageModel& model, const Tokenizer& tok, const std::vector<int>& tokens,
                           const EvalOptions& opt = {});

}  // namespace nn
