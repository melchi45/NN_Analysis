#include "nn/layers/layernorm.h"

#include <cmath>
#include <stdexcept>

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

LayerNorm::LayerNorm(int dim, const std::string& name, real eps)
    : gamma(name + ".gamma", {dim}), beta(name + ".beta", {dim}), dim_(dim), eps_(eps) {
    gamma.value.fill(real(1));
}

Tensor LayerNorm::forward(const Tensor& x) {
    if (x.cols() != dim_) throw std::invalid_argument("LayerNorm: bad input " + x.shape_str());
    const int N = x.rows(), C = dim_;
#ifdef NN_USE_CUDA
    if (dev::prefer(x, static_cast<long long>(N) * C * dev::kElementWork)) {
        Tensor yd = Tensor::device(x.shape());
        xhat_ = Tensor::device(x.shape());
        rstd_ = Tensor::device({N});
        cudak::layernorm_forward(yd.device_out(), xhat_.device_out(), rstd_.device_out(), x.device_read(),
                                 gamma.value.device_read(), beta.value.device_read(), N, C, eps_);
        return yd;
    }
#endif
    Tensor y(x.shape());
    xhat_ = Tensor(x.shape());
    rstd_ = Tensor({N});
#pragma omp parallel for schedule(static) if (static_cast<long long>(N) * C >= 65536)
    for (int n = 0; n < N; ++n) {
        const real* xr = x.data() + static_cast<size_t>(n) * C;
        double mean = 0, var = 0;
        for (int c = 0; c < C; ++c) mean += xr[c];
        mean /= C;
        for (int c = 0; c < C; ++c) var += (xr[c] - mean) * (xr[c] - mean);
        var /= C;
        const real rs = static_cast<real>(1.0 / std::sqrt(var + eps_));
        rstd_[static_cast<size_t>(n)] = rs;
        real* xh = xhat_.data() + static_cast<size_t>(n) * C;
        real* yr = y.data() + static_cast<size_t>(n) * C;
        for (int c = 0; c < C; ++c) {
            xh[c] = static_cast<real>((xr[c] - mean) * rs);
            yr[c] = xh[c] * gamma.value[static_cast<size_t>(c)] + beta.value[static_cast<size_t>(c)];
        }
    }
    return y;
}

Tensor LayerNorm::backward(const Tensor& dy) {
    const int N = dy.rows(), C = dim_;
#ifdef NN_USE_CUDA
    if (dev::enabled() && dev::device_only(xhat_)) {  // the forward pass ran on the GPU
        Tensor dxd = Tensor::device(dy.shape());
        const real* g = dy.device_read();
        const real* xh = xhat_.device_read();
        cudak::layernorm_backward(dxd.device_out(), g, xh, rstd_.device_read(), gamma.value.device_read(), N, C);
        cudak::layernorm_param_grad(gamma.grad.device_write(), beta.grad.device_write(), g, xh, N, C);
        return dxd;
    }
#endif
    Tensor dx(dy.shape());
    // dx = rstd * (dnorm - mean(dnorm) - xhat * mean(dnorm * xhat)),  dnorm = dy * gamma
#pragma omp parallel for schedule(static) if (static_cast<long long>(N) * C >= 65536)
    for (int n = 0; n < N; ++n) {
        const real* g = dy.data() + static_cast<size_t>(n) * C;
        const real* xh = xhat_.data() + static_cast<size_t>(n) * C;
        double m1 = 0, m2 = 0;
        for (int c = 0; c < C; ++c) {
            const double dn = g[c] * gamma.value[static_cast<size_t>(c)];
            m1 += dn;
            m2 += dn * xh[c];
        }
        m1 /= C;
        m2 /= C;
        const real rs = rstd_[static_cast<size_t>(n)];
        real* d = dx.data() + static_cast<size_t>(n) * C;
        for (int c = 0; c < C; ++c) {
            const double dn = g[c] * gamma.value[static_cast<size_t>(c)];
            d[c] = static_cast<real>(rs * (dn - m1 - xh[c] * m2));
        }
    }
    // Parameter gradients summed over rows (serial: avoids write races)
    for (int n = 0; n < N; ++n) {
        const real* g = dy.data() + static_cast<size_t>(n) * C;
        const real* xh = xhat_.data() + static_cast<size_t>(n) * C;
        for (int c = 0; c < C; ++c) {
            gamma.grad[static_cast<size_t>(c)] += g[c] * xh[c];
            beta.grad[static_cast<size_t>(c)] += g[c];
        }
    }
    return dx;
}

void LayerNorm::collect_parameters(std::vector<Parameter*>& out) {
    out.push_back(&gamma);
    out.push_back(&beta);
}

}  // namespace nn
