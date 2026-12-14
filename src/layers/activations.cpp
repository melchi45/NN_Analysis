#include "nn/layers/activations.h"

#include <cmath>
#include <stdexcept>

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

Tensor Sigmoid::forward(const Tensor& x) {
    Tensor y(x.shape());
    for (size_t i = 0; i < x.size(); ++i) y[i] = real(1) / (real(1) + std::exp(-x[i]));
    y_ = y;
    return y;
}

Tensor Sigmoid::backward(const Tensor& dy) {
    Tensor dx(dy.shape());
    for (size_t i = 0; i < dy.size(); ++i) dx[i] = dy[i] * y_[i] * (real(1) - y_[i]);
    return dx;
}

Tensor Tanh::forward(const Tensor& x) {
    Tensor y(x.shape());
    for (size_t i = 0; i < x.size(); ++i) y[i] = std::tanh(x[i]);
    y_ = y;
    return y;
}

Tensor Tanh::backward(const Tensor& dy) {
    Tensor dx(dy.shape());
    for (size_t i = 0; i < dy.size(); ++i) dx[i] = dy[i] * (real(1) - y_[i] * y_[i]);
    return dx;
}

Tensor ReLU::forward(const Tensor& x) {
    x_ = x;
    Tensor y(x.shape());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] > 0 ? x[i] : real(0);
    return y;
}

Tensor ReLU::backward(const Tensor& dy) {
    Tensor dx(dy.shape());
    for (size_t i = 0; i < dy.size(); ++i) dx[i] = x_[i] > 0 ? dy[i] : real(0);
    return dx;
}

namespace {
const real kGeluC = static_cast<real>(0.7978845608028654);  // sqrt(2/pi)
}

Tensor GELU::forward(const Tensor& x) {
    x_ = x;
#ifdef NN_USE_CUDA
    if (dev::prefer(x, static_cast<long long>(x.size()) * dev::kElementWork)) {
        Tensor y = Tensor::device(x.shape());
        cudak::gelu_forward(y.device_out(), x_.device_read(), x.size());
        return y;
    }
#endif
    Tensor y(x.shape());
    const int n = static_cast<int>(x.size());
#pragma omp parallel for schedule(static) if (n >= 65536)
    for (int i = 0; i < n; ++i) {
        const real v = x[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        y[i] = real(0.5) * v * (real(1) + std::tanh(u));
    }
    return y;
}

Tensor GELU::backward(const Tensor& dy) {
#ifdef NN_USE_CUDA
    if (dev::enabled() &&
        (dev::device_only(x_) || dev::prefer(dy, static_cast<long long>(dy.size()) * dev::kElementWork))) {
        Tensor dx = Tensor::device(dy.shape());
        cudak::gelu_backward(dx.device_out(), dy.device_read(), x_.device_read(), dy.size());
        return dx;
    }
#endif
    Tensor dx(dy.shape());
    const int n = static_cast<int>(dy.size());
#pragma omp parallel for schedule(static) if (n >= 65536)
    for (int i = 0; i < n; ++i) {
        const real v = x_[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        const real t = std::tanh(u);
        const real sech2 = real(1) - t * t;
        const real du = kGeluC * (real(1) + real(3) * real(0.044715) * v * v);
        dx[i] = dy[i] * (real(0.5) * (real(1) + t) + real(0.5) * v * sech2 * du);
    }
    return dx;
}

LayerPtr make_activation(const std::string& name) {
    if (name == "sigmoid") return LayerPtr(new Sigmoid());
    if (name == "tanh") return LayerPtr(new Tanh());
    if (name == "relu") return LayerPtr(new ReLU());
    if (name == "gelu") return LayerPtr(new GELU());
    if (name == "none" || name == "linear" || name.empty()) return nullptr;
    throw std::invalid_argument("unknown activation: " + name);
}

}  // namespace nn
