// Token stream split into train / validation parts, sampled as random
// windows. For next-token prediction the target is the input shifted by one:
//   x = t[i .. i+T),  y = t[i+1 .. i+T+1)
#pragma once

#include <utility>
#include <vector>

#include "nn/random.h"

namespace nn {

class TextDataset {
public:
    // The last `val_fraction` of the tokens is held out for validation.
    TextDataset(std::vector<int> tokens, double val_fraction = 0.1);
    // Separate training and validation tokens (a held-out file).
    TextDataset(std::vector<int> train, std::vector<int> val) : train_(std::move(train)), val_(std::move(val)) {}

    enum Split { kTrain, kVal };

    // B sequences of length T: x and y are B*T ids (row-major [B, T]).
    void sequence_batch(Split split, int B, int T, Rng& rng, std::vector<int>& x,
                        std::vector<int>& y) const;

    // B windows of n context tokens and the single following token:
    // x is B*n ids, y is B ids (used by the character MLP model).
    void window_batch(Split split, int B, int n, Rng& rng, std::vector<int>& x,
                      std::vector<int>& y) const;

    size_t train_size() const { return train_.size(); }
    size_t val_size() const { return val_.size(); }

private:
    const std::vector<int>& part(Split s) const { return s == kTrain ? train_ : val_; }
    std::vector<int> train_, val_;
};

}  // namespace nn
