#include "nn/layers/dropout.h"

#include <stdexcept>

namespace nn {

void Dropout::make_mask(Tensor& mask, real p, Rng& rng) {
    const real keep = real(1) - p;
    const real scale = real(1) / keep;
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = rng.uniform01() < keep ? scale : real(0);
}

Tensor Dropout::forward(const Tensor& x) {
    applied_ = active();
    if (!applied_) return x;
    if (!rng_) throw std::logic_error("Dropout: set_rng() must be called before training with p > 0");
    mask_ = Tensor(x.shape());
    make_mask(mask_, p_, *rng_);
    Tensor y(x.shape());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * mask_[i];
    return y;
}

Tensor Dropout::backward(const Tensor& dy) {
    if (!applied_) return dy;
    Tensor dx(dy.shape());
    for (size_t i = 0; i < dy.size(); ++i) dx[i] = dy[i] * mask_[i];
    return dx;
}

}  // namespace nn
