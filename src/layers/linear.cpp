#include "nn/layers/linear.h"

#include <cmath>
#include <stdexcept>

#include "nn/ops.h"
#ifdef NN_USE_CUDA
#include "device_ops.h"
#endif

namespace nn {

Linear::Linear(int in_features, int out_features, Rng& rng, bool bias, const std::string& name)
    : weight(name + ".weight", {out_features, in_features}),
      bias(name + ".bias", {bias ? out_features : 0}),
      in_(in_features),
      out_(out_features),
      has_bias_(bias) {
    const real k = real(1) / std::sqrt(static_cast<real>(in_features));
    rng.fill_uniform(weight.value, -k, k);
}

void Linear::init_normal(Rng& rng, real stddev) {
    rng.fill_normal(weight.value, stddev);
    bias.value.zero();
}

Tensor Linear::forward(const Tensor& x) {
    if (x.cols() != in_) {
        throw std::invalid_argument("Linear: expected last dim " + std::to_string(in_) +
                                    ", got " + x.shape_str());
    }
    x_ = x;
#ifdef NN_USE_CUDA
    if (dev::prefer(x, static_cast<long long>(x.rows()) * in_ * out_))
        return dev::linear_forward(x_, weight.value, has_bias_ ? &bias.value : nullptr, out_);
#endif
    std::vector<int> shape = x.shape();
    shape.back() = out_;
    Tensor y(shape);
    ops::linear_forward(y.data(), x.data(), weight.value.data(),
                        has_bias_ ? bias.value.data() : nullptr, x.rows(), in_, out_);
    return y;
}

Tensor Linear::backward(const Tensor& dy) {
#ifdef NN_USE_CUDA
    if (dev::device_only(x_) || dev::prefer(dy, static_cast<long long>(x_.rows()) * in_ * out_))
        if (dev::enabled())
            return dev::linear_backward(dy, x_, weight.value, weight.grad, has_bias_ ? &bias.grad : nullptr);
#endif
    Tensor dx(x_.shape());
    ops::linear_backward(dx.data(), weight.grad.data(), has_bias_ ? bias.grad.data() : nullptr,
                         dy.data(), x_.data(), weight.value.data(), x_.rows(), in_, out_);
    return dx;
}

void Linear::collect_parameters(std::vector<Parameter*>& out) {
    out.push_back(&weight);
    if (has_bias_) out.push_back(&bias);
}

}  // namespace nn
