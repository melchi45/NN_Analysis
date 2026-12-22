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

// Sum of log p(target) over the rows of each sequence that are not kIgnore.
// logits [S*T, V] hold S sequences of T rows each; the result has S entries.
std::vector<double> sequence_logprobs(const Tensor& logits, const std::vector<int>& targets, int T);

// Direct preference optimization (Rafailov et al., 2023). A batch holds P
// pairs as 2P sequences of T rows: the chosen answer of pair i is sequence i,
// the rejected one sequence P+i; targets are kIgnore outside the answers.
// With s = sequence log-probability under the trained model and r the same
// under the frozen reference model (ref, 2P values computed beforehand),
//
//   z_i = beta * ((s_c - r_c) - (s_r - r_r)),   L = mean_i log(1 + exp(-z_i))
//
// dL/ds_c = -beta * sigmoid(-z_i) / P and dL/ds_r = -dL/ds_c; per row,
// d s / d logits = onehot(target) - softmax(logits).
class DpoLoss {
public:
    real forward(const Tensor& logits, const std::vector<int>& targets, int T, const std::vector<double>& ref,
                 real beta);
    Tensor backward() const;
    const std::vector<double>& logps() const { return logps_; }  // s of the 2P sequences
    double accuracy() const { return accuracy_; }  // share of pairs with z_i > 0
    double margin() const { return margin_; }      // mean z_i

private:
    Tensor probs_;
    std::vector<int> targets_;
    std::vector<double> logps_, seq_grad_;  // dL/ds per sequence
    int T_ = 0;
    double accuracy_ = 0, margin_ = 0;
};

}  // namespace nn
