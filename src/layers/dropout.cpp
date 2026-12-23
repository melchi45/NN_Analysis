#include "nn/layers/dropout.h"

#include <stdexcept>

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

void Dropout::make_mask(Tensor& mask, real p, Rng& rng) {
    const real keep = real(1) - p;
    const real scale = real(1) / keep;
    real* m = mask.data();
    for (size_t i = 0; i < mask.size(); ++i) m[i] = rng.uniform01() < keep ? scale : real(0);
}

Tensor Dropout::forward(const Tensor& x) {
    applied_ = active();
    if (!applied_) return x;
    if (!rng_) throw std::logic_error("Dropout: set_rng() must be called before training with p > 0");
    on_device_ = false;
#ifdef NN_USE_CUDA
    if (dev::prefer(x, static_cast<long long>(x.size()) * dev::kElementWork)) {
        on_device_ = true;
        seed_ = rng_->engine()();
        mask_ = Tensor();
        Tensor y = Tensor::device(x.shape());
        cudak::dropout_apply(y.device_out(), x.device_read(), x.size(), seed_, p_);
        return y;
    }
#endif
    mask_ = Tensor(x.shape());
    make_mask(mask_, p_, *rng_);
    Tensor y(x.shape());
    const real* xp = x.data();
    const real* m = mask_.data();
    real* yp = y.data();
    for (size_t i = 0; i < x.size(); ++i) yp[i] = xp[i] * m[i];
    return y;
}

Tensor Dropout::backward(const Tensor& dy) {
    if (!applied_) return dy;
#ifdef NN_USE_CUDA
    if (on_device_) {
        Tensor dx = Tensor::device(dy.shape());
        cudak::dropout_apply(dx.device_out(), dy.device_read(), dy.size(), seed_, p_);
        return dx;
    }
#endif
    Tensor dx(dy.shape());
    const real* g = dy.data();
    const real* m = mask_.data();
    real* d = dx.data();
    for (size_t i = 0; i < dy.size(); ++i) d[i] = g[i] * m[i];
    return dx;
}

}  // namespace nn
