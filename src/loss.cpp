#include "nn/loss.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "nn/ops.h"
#ifdef NN_USE_CUDA
#include "device_ops.h"
#endif

namespace nn {

real MSELoss::forward(const Tensor& pred, const Tensor& target) {
    if (pred.size() != target.size()) throw std::invalid_argument("MSELoss: size mismatch");
    rows_ = pred.rows();
    diff_ = Tensor(pred.shape());
    const real* p = pred.data();
    const real* t = target.data();
    real* d = diff_.data();
    double s = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        d[i] = p[i] - t[i];
        s += static_cast<double>(d[i]) * d[i];
    }
    return static_cast<real>(0.5 * s / rows_);
}

Tensor MSELoss::backward() const {
    Tensor g(diff_.shape());
    const real* d = diff_.data();
    real* gp = g.data();
    for (size_t i = 0; i < g.size(); ++i) gp[i] = d[i] / static_cast<real>(rows_);
    return g;
}

real SoftmaxCrossEntropy::forward(const Tensor& logits, const std::vector<int>& targets) {
    const int N = logits.rows(), V = logits.cols();
    if (static_cast<int>(targets.size()) != N) {
        throw std::invalid_argument("SoftmaxCrossEntropy: " + std::to_string(targets.size()) +
                                    " targets for " + std::to_string(N) + " rows");
    }
    targets_ = targets;
    counted_ = 0;
    for (int t : targets) {
        if (t == kIgnore) continue;
        if (t < 0 || t >= V) throw std::invalid_argument("SoftmaxCrossEntropy: target out of range");
        ++counted_;
    }
    if (counted_ == 0) {  // nothing to learn from in this batch: zero loss, zero gradient
        probs_ = Tensor(logits.shape());
        return real(0);
    }
#ifdef NN_USE_CUDA
    if (dev::prefer(logits, static_cast<long long>(N) * V * dev::kElementWork))
        return static_cast<real>(dev::softmax_ce_forward(logits, targets, probs_, counted_));
#endif
    probs_ = Tensor(logits.shape());
    const real* lg = logits.data();
    real* pr = probs_.data();
    double loss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : loss) if (static_cast<long long>(N) * V >= 65536)
    for (int n = 0; n < N; ++n) {
        const int t = targets[static_cast<size_t>(n)];
        if (t == kIgnore) continue;  // probs_ row stays zero: zero gradient
        const size_t off = static_cast<size_t>(n) * V;
        ops::softmax_row(lg + off, pr + off, V);
        const real p = pr[off + static_cast<size_t>(t)];
        loss += -std::log(static_cast<double>(p) + 1e-12);
    }
    // Without ignored rows counted_ == N: the same result as before.
    return static_cast<real>(loss / counted_);
}

Tensor SoftmaxCrossEntropy::backward() const {
#ifdef NN_USE_CUDA
    if (counted_ > 0 && dev::device_only(probs_) && dev::enabled())
        return dev::softmax_ce_backward(probs_, targets_, counted_);
#endif
    Tensor g = probs_;
    const int N = g.rows(), V = g.cols();
    if (counted_ == 0) return g;  // all rows ignored: probs_ is all zero
    const real inv = real(1) / static_cast<real>(counted_);
    real* gp = g.data();
    for (int n = 0; n < N; ++n) {
        const int t = targets_[static_cast<size_t>(n)];
        if (t == kIgnore) continue;
        real* row = gp + static_cast<size_t>(n) * V;
        row[t] -= real(1);
        for (int v = 0; v < V; ++v) row[v] *= inv;
    }
    return g;
}

namespace {

// log softmax(row)[t], in double: max-shifted log-sum-exp.
double LogProb(const real* row, int V, int t) {
    double m = row[0];
    for (int v = 1; v < V; ++v) m = std::max(m, static_cast<double>(row[v]));
    double s = 0.0;
    for (int v = 0; v < V; ++v) s += std::exp(static_cast<double>(row[v]) - m);
    return static_cast<double>(row[t]) - m - std::log(s);
}

void CheckTargets(const Tensor& logits, const std::vector<int>& targets, int T, const char* who) {
    const int N = logits.rows(), V = logits.cols();
    if (static_cast<int>(targets.size()) != N || T <= 0 || N % T != 0)
        throw std::invalid_argument(std::string(who) + ": " + std::to_string(targets.size()) + " targets for " +
                                    std::to_string(N) + " rows of sequences of " + std::to_string(T));
    for (int t : targets)
        if (t != SoftmaxCrossEntropy::kIgnore && (t < 0 || t >= V))
            throw std::invalid_argument(std::string(who) + ": target out of range");
}

}  // namespace

std::vector<double> sequence_logprobs(const Tensor& logits, const std::vector<int>& targets, int T) {
    CheckTargets(logits, targets, T, "sequence_logprobs");
    const int N = logits.rows(), V = logits.cols(), S = N / T;
    std::vector<double> out(static_cast<size_t>(S), 0.0);
    // One sequence per iteration: each sum runs in row order, so the result
    // does not depend on the thread count.
#pragma omp parallel for schedule(static) if (static_cast<long long>(N) * V >= 65536)
    for (int s = 0; s < S; ++s) {
        double sum = 0.0;
        for (int n = s * T; n < (s + 1) * T; ++n) {
            const int t = targets[static_cast<size_t>(n)];
            if (t != SoftmaxCrossEntropy::kIgnore) sum += LogProb(logits.data() + static_cast<size_t>(n) * V, V, t);
        }
        out[static_cast<size_t>(s)] = sum;
    }
    return out;
}

real DpoLoss::forward(const Tensor& logits, const std::vector<int>& targets, int T, const std::vector<double>& ref,
                      real beta) {
    CheckTargets(logits, targets, T, "DpoLoss");
    const int N = logits.rows(), V = logits.cols(), S = N / T;
    if (S % 2 != 0 || static_cast<int>(ref.size()) != S)
        throw std::invalid_argument("DpoLoss: need 2P sequences and 2P reference log-probabilities");
    const int P = S / 2;
    T_ = T;
    targets_ = targets;
    logps_ = sequence_logprobs(logits, targets, T);
    seq_grad_.assign(static_cast<size_t>(S), 0.0);
    double loss = 0.0;
    int right = 0;
    margin_ = 0.0;
    for (int i = 0; i < P; ++i) {
        const double z = static_cast<double>(beta) * ((logps_[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)]) -
                                                      (logps_[static_cast<size_t>(P + i)] - ref[static_cast<size_t>(P + i)]));
        // log(1 + exp(-z)) without overflow; sigmoid(-z) likewise.
        loss += z > 0 ? std::log1p(std::exp(-z)) : -z + std::log1p(std::exp(z));
        const double sig = z > 0 ? std::exp(-z) / (1.0 + std::exp(-z)) : 1.0 / (1.0 + std::exp(z));
        const double g = -static_cast<double>(beta) * sig / P;
        seq_grad_[static_cast<size_t>(i)] = g;
        seq_grad_[static_cast<size_t>(P + i)] = -g;
        right += z > 0 ? 1 : 0;
        margin_ += z;
    }
    accuracy_ = P ? static_cast<double>(right) / P : 0.0;
    margin_ = P ? margin_ / P : 0.0;
    // Softmax of the answer rows only; the other rows get zero gradient.
    probs_ = Tensor(logits.shape());
#pragma omp parallel for schedule(static) if (static_cast<long long>(N) * V >= 65536)
    for (int n = 0; n < N; ++n) {
        if (targets[static_cast<size_t>(n)] == SoftmaxCrossEntropy::kIgnore) continue;
        const size_t off = static_cast<size_t>(n) * V;
        ops::softmax_row(logits.data() + off, probs_.data() + off, V);
    }
    return static_cast<real>(P ? loss / P : 0.0);
}

Tensor DpoLoss::backward() const {
    // dL/dlogits = dL/ds * (onehot - p) = -dL/ds * (p - onehot)
    Tensor g = probs_;
    const int N = g.rows(), V = g.cols();
    for (int n = 0; n < N; ++n) {
        const int t = targets_[static_cast<size_t>(n)];
        if (t == SoftmaxCrossEntropy::kIgnore) continue;
        const real w = static_cast<real>(-seq_grad_[static_cast<size_t>(n / T_)]);
        real* row = g.data() + static_cast<size_t>(n) * V;
        row[t] -= real(1);
        for (int v = 0; v < V; ++v) row[v] *= w;
    }
    return g;
}

}  // namespace nn
