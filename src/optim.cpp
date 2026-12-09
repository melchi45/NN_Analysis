#include "nn/optim.h"

#include <cmath>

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

AdamW::AdamW(std::vector<Parameter*> params, real lr, real beta1, real beta2, real eps,
             real weight_decay)
    : Optimizer(std::move(params), lr),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps),
      weight_decay_(weight_decay) {
    for (Parameter* p : params_) {
        m_.emplace_back(p->value.shape());
        v_.emplace_back(p->value.shape());
    }
}

void AdamW::step() {
    ++t_;
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1_), static_cast<double>(t_));
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2_), static_cast<double>(t_));
    for (size_t k = 0; k < params_.size(); ++k) {
        Parameter& p = *params_[k];
        Tensor& m = m_[k];
        Tensor& v = v_[k];
        const real wd = p.value.ndim() >= 2 ? weight_decay_ : real(0);
        for (size_t i = 0; i < p.value.size(); ++i) {
            const real g = p.grad[i];
            m[i] = beta1_ * m[i] + (real(1) - beta1_) * g;
            v[i] = beta2_ * v[i] + (real(1) - beta2_) * g * g;
            const real mhat = static_cast<real>(m[i] / bc1);
            const real vhat = static_cast<real>(v[i] / bc2);
            p.value[i] -= lr_ * (mhat / (std::sqrt(vhat) + eps_) + wd * p.value[i]);
        }
    }
}

real clip_grad_norm(const std::vector<Parameter*>& params, real max_norm) {
    double sq = 0.0;
    for (const Parameter* p : params)
        for (size_t i = 0; i < p->grad.size(); ++i) sq += static_cast<double>(p->grad[i]) * p->grad[i];
    const double norm = std::sqrt(sq);
    if (max_norm > 0 && norm > max_norm) {
        const real scale = static_cast<real>(max_norm / (norm + 1e-6));
        for (Parameter* p : params)
            for (size_t i = 0; i < p->grad.size(); ++i) p->grad[i] *= scale;
    }
    return static_cast<real>(norm);
}

real cosine_lr(long long step, long long warmup, long long total, real max_lr, real min_lr) {
    if (warmup > 0 && step < warmup) return max_lr * static_cast<real>(step + 1) / static_cast<real>(warmup);
    if (step >= total) return min_lr;
    const double progress = static_cast<double>(step - warmup) / static_cast<double>(total - warmup);
    const double coeff = 0.5 * (1.0 + std::cos(3.141592653589793 * progress));
    return static_cast<real>(min_lr + coeff * (max_lr - min_lr));
}

}  // namespace nn
