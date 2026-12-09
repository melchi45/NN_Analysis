#include "nn/loss.h"

#include <stdexcept>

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

}  // namespace nn
