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
    fmt_ = matmul_precision();
    const long long work = static_cast<long long>(x.rows()) * in_ * out_;
    (void)work;  // used by the GPU paths only
    if (fmt_ != Precision::fp32) {
        // Mixed precision: x and W rounded to 16 bits; the rounded x replaces
        // the float copy kept for backward.
        x_ = Tensor();
#ifdef NN_USE_CUDA
        if (dev::prefer(x, work)) {
            xh_.assign(x, fmt_, true);
            wh_.assign(weight.value, fmt_, true);
            Tensor y = dev::linear_forward_half(xh_, wh_, has_bias_ ? &bias.value : nullptr, out_);
            wh_.clear();
            return y;
        }
#endif
        xh_.assign(x, fmt_, false);
        wh_.assign(weight.value, fmt_, false);
        // The CPU products convert the 16-bit values while they pack them;
        // the result is the float product of the rounded values.
        std::vector<int> shape = x.shape();
        shape.back() = out_;
        Tensor y(shape);
        ops::linear_forward_half(y.data(), xh_.host(), wh_.host(), has_bias_ ? bias.value.data() : nullptr,
                                 x.rows(), in_, out_, fmt_);
        wh_.clear();
        return y;
    }
    xh_.clear();
    wh_.clear();
    // The input is kept for backward only in training mode: in inference
    // (generation, evaluation) the copy would cost a memory copy per layer
    // and per step for nothing.
    if (training())
        x_ = x;
    else
        x_ = Tensor();
#ifdef NN_USE_CUDA
    if (dev::prefer(x, work))
        return dev::linear_forward(x, weight.value, has_bias_ ? &bias.value : nullptr, out_);
#endif
    std::vector<int> shape = x.shape();
    shape.back() = out_;
    Tensor y(shape);
    ops::linear_forward(y.data(), x.data(), weight.value.data(),
                        has_bias_ ? bias.value.data() : nullptr, x.rows(), in_, out_);
    return y;
}

Tensor Linear::backward(const Tensor& dy) {
    if (fmt_ == Precision::fp32 && x_.size() == 0)
        throw std::logic_error(name() + ": backward() after a forward() in inference mode (set_training(true))");
    if (fmt_ != Precision::fp32) {
        const long long work = static_cast<long long>(xh_.rows()) * in_ * out_;
        // W is rounded again rather than kept from forward: one layer's
        // 16-bit weights at a time instead of every layer's.
#ifdef NN_USE_CUDA
        if (xh_.on_device() || dev::prefer(dy, work)) {
            wh_.assign(weight.value, fmt_, true);
            Tensor dx = dev::linear_backward_half(dy, xh_, wh_, weight.grad, has_bias_ ? &bias.grad : nullptr);
            wh_.clear();
            return dx;
        }
#else
        (void)work;
#endif
        wh_.assign(weight.value, fmt_, false);
        // dy is rounded like x and W as the products read it, so both
        // products take 16-bit operands; dW is summed in float.
        Tensor dx(xh_.shape());
        ops::linear_backward_half(dx.data(), weight.grad.data(), dy.data(), xh_.host(), wh_.host(), xh_.rows(),
                                  in_, out_, fmt_);
        // db is the column sum of the unrounded dy (no product involved), as
        // on the GPU.
        if (has_bias_) {
            const real* d = dy.data();
            real* db = bias.grad.data();
            const int N = dy.rows(), O = out_;
#pragma omp parallel for schedule(static) if (static_cast<long long>(N) * O >= (1LL << 16))
            for (int o = 0; o < O; ++o) {
                real sum = 0;
                for (int n = 0; n < N; ++n) sum += d[static_cast<size_t>(n) * O + o];
                db[o] += sum;
            }
        }
        wh_.clear();
        return dx;
    }
#ifdef NN_USE_CUDA
    if (dev::prefer(dy, static_cast<long long>(x_.rows()) * in_ * out_) || (dev::device_only(x_) && dev::enabled()))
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
