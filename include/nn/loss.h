// Loss functions. forward() returns the scalar loss and caches what
// backward() needs; backward() returns dL/d(prediction).
#pragma once

#include <vector>

#include "nn/tensor.h"

namespace nn {

// L = 0.5 * sum((pred - target)^2) / rows
// With a sigmoid output this gives exactly the classic BP output-node error
// term  (target - out) * out * (1 - out)  used by BP_Output_Node::Compute_Error.
class MSELoss {
public:
    real forward(const Tensor& pred, const Tensor& target);
    Tensor backward() const;

private:
    Tensor diff_;
    int rows_ = 0;
};

// Softmax over the last dimension followed by negative log-likelihood of the
// target class, averaged over rows. This is the loss of every language model:
// logits [N, V] (V = vocabulary size), targets = N token ids.
// Gradient: (softmax(logits) - onehot(target)) / N
//
// A target of kIgnore (-1) excludes its row: the loss is the average over the
// remaining rows only, and the ignored rows get a zero gradient. Chat
// fine-tuning uses this to train on the answer tokens and not on the prompt.
class SoftmaxCrossEntropy {
public:
    static constexpr int kIgnore = -1;

    real forward(const Tensor& logits, const std::vector<int>& targets);
    Tensor backward() const;
    const Tensor& probs() const { return probs_; }
    int counted() const { return counted_; }  // rows that are not ignored

private:
    Tensor probs_;
    std::vector<int> targets_;
    int counted_ = 0;
};

}  // namespace nn
