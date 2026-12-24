#include "nn/data/text_dataset.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace nn {

TextDataset::TextDataset(std::vector<int> tokens, double val_fraction) {
    const size_t n_val = static_cast<size_t>(static_cast<double>(tokens.size()) * val_fraction);
    const size_t n_train = tokens.size() - n_val;
    val_.assign(tokens.begin() + static_cast<std::ptrdiff_t>(n_train), tokens.end());
    tokens.resize(n_train);
    train_ = std::move(tokens);  // no second copy of a large corpus
}

void TextDataset::sequence_batch(Split split, int B, int T, Rng& rng, std::vector<int>& x,
                                 std::vector<int>& y) const {
    const std::vector<int>& d = part(split);
    if (d.size() < static_cast<size_t>(T) + 2) {
        throw std::runtime_error("text too short for sequence length " + std::to_string(T));
    }
    const int max_start = static_cast<int>(d.size()) - T - 1;
    x.resize(static_cast<size_t>(B) * T);
    y.resize(static_cast<size_t>(B) * T);
    for (int b = 0; b < B; ++b) {
        const int s = rng.randint(max_start + 1);
        for (int t = 0; t < T; ++t) {
            x[static_cast<size_t>(b) * T + t] = d[static_cast<size_t>(s + t)];
            y[static_cast<size_t>(b) * T + t] = d[static_cast<size_t>(s + t + 1)];
        }
    }
}

void TextDataset::window_batch(Split split, int B, int n, Rng& rng, std::vector<int>& x,
                               std::vector<int>& y) const {
    const std::vector<int>& d = part(split);
    if (d.size() < static_cast<size_t>(n) + 2) {
        throw std::runtime_error("text too short for context " + std::to_string(n));
    }
    const int max_start = static_cast<int>(d.size()) - n - 1;
    x.resize(static_cast<size_t>(B) * n);
    y.resize(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        const int s = rng.randint(max_start + 1);
        for (int t = 0; t < n; ++t) x[static_cast<size_t>(b) * n + t] = d[static_cast<size_t>(s + t)];
        y[static_cast<size_t>(b)] = d[static_cast<size_t>(s + n)];
    }
}

}  // namespace nn
