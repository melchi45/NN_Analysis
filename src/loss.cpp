#include "nn/loss.h"

#include <cmath>
#include <stdexcept>

#include "nn/ops.h"

namespace nn {

real MSELoss::forward(const Tensor& pred, const Tensor& target) {
    if (pred.size() != target.size()) throw std::invalid_argument("MSELoss: size mismatch");
    rows_ = pred.rows();
    diff_ = Tensor(pred.shape());
    double s = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        diff_[i] = pred[i] - target[i];
        s += static_cast<double>(diff_[i]) * diff_[i];
    }
    return static_cast<real>(0.5 * s / rows_);
}

Tensor MSELoss::backward() const {
    Tensor g(diff_.shape());
    for (size_t i = 0; i < g.size(); ++i) g[i] = diff_[i] / static_cast<real>(rows_);
    return g;
}

real SoftmaxCrossEntropy::forward(const Tensor& logits, const std::vector<int>& targets) {
    const int N = logits.rows(), V = logits.cols();
    if (static_cast<int>(targets.size()) != N) {
        throw std::invalid_argument("SoftmaxCrossEntropy: " + std::to_string(targets.size()) +
                                    " targets for " + std::to_string(N) + " rows");
    }
    probs_ = Tensor(logits.shape());
    targets_ = targets;
    double loss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : loss) if (static_cast<long long>(N) * V >= 65536)
    for (int n = 0; n < N; ++n) {
        const size_t off = static_cast<size_t>(n) * V;
        ops::softmax_row(logits.data() + off, probs_.data() + off, V);
        const int t = targets[static_cast<size_t>(n)];
        const real p = probs_[off + static_cast<size_t>(t)];
        loss += -std::log(static_cast<double>(p) + 1e-12);
    }
    return static_cast<real>(loss / N);
}

Tensor SoftmaxCrossEntropy::backward() const {
    Tensor g = probs_;
    const int N = g.rows(), V = g.cols();
    const real inv = real(1) / static_cast<real>(N);
    for (int n = 0; n < N; ++n) {
        real* row = g.data() + static_cast<size_t>(n) * V;
        row[targets_[static_cast<size_t>(n)]] -= real(1);
        for (int v = 0; v < V; ++v) row[v] *= inv;
    }
    return g;
}

}  // namespace nn
