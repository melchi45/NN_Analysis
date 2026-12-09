#include "nn/optim.h"

namespace nn {

void Optimizer::zero_grad() {
    for (Parameter* p : params_) p->grad.zero();
}

SGD::SGD(std::vector<Parameter*> params, real lr, real momentum, real weight_decay)
    : Optimizer(std::move(params), lr), momentum_(momentum), weight_decay_(weight_decay) {
    for (Parameter* p : params_) delta_.emplace_back(p->value.shape());
}

void SGD::step() {
    for (size_t k = 0; k < params_.size(); ++k) {
        Parameter& p = *params_[k];
        Tensor& d = delta_[k];
        for (size_t i = 0; i < p.value.size(); ++i) {
            const real g = p.grad[i] + weight_decay_ * p.value[i];
            d[i] = -lr_ * g + momentum_ * d[i];
            p.value[i] += d[i];
        }
    }
}

}  // namespace nn
