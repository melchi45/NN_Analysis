#include "nn/layers/activations.h"

#include <cmath>
#include <stdexcept>

#if defined(__AVX2__) && !defined(NN_REAL_DOUBLE)
#include <immintrin.h>
#define NN_ACT_AVX2 1
#endif

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

Tensor Sigmoid::forward(const Tensor& x) {
    Tensor y(x.shape());
    const real* xp = x.data();
    real* yp = y.data();
    for (size_t i = 0; i < x.size(); ++i) yp[i] = real(1) / (real(1) + std::exp(-xp[i]));
    y_ = y;
    return y;
}

Tensor Sigmoid::backward(const Tensor& dy) {
    Tensor dx(dy.shape());
    const real* g = dy.data();
    const real* yv = y_.data();
    real* d = dx.data();
    for (size_t i = 0; i < dy.size(); ++i) d[i] = g[i] * yv[i] * (real(1) - yv[i]);
    return dx;
}

Tensor Tanh::forward(const Tensor& x) {
    Tensor y(x.shape());
    const real* xp = x.data();
    real* yp = y.data();
    for (size_t i = 0; i < x.size(); ++i) yp[i] = std::tanh(xp[i]);
    y_ = y;
    return y;
}

Tensor Tanh::backward(const Tensor& dy) {
    Tensor dx(dy.shape());
    const real* g = dy.data();
    const real* yv = y_.data();
    real* d = dx.data();
    for (size_t i = 0; i < dy.size(); ++i) d[i] = g[i] * (real(1) - yv[i] * yv[i]);
    return dx;
}

Tensor ReLU::forward(const Tensor& x) {
    x_ = x;
    Tensor y(x.shape());
    const real* xp = x.data();
    real* yp = y.data();
    for (size_t i = 0; i < x.size(); ++i) yp[i] = xp[i] > 0 ? xp[i] : real(0);
    return y;
}

Tensor ReLU::backward(const Tensor& dy) {
    Tensor dx(dy.shape());
    const real* g = dy.data();
    const real* xv = x_.data();
    real* d = dx.data();
    for (size_t i = 0; i < dy.size(); ++i) d[i] = xv[i] > 0 ? g[i] : real(0);
    return dx;
}

namespace {
const real kGeluC = static_cast<real>(0.7978845608028654);  // sqrt(2/pi)

#ifdef NN_ACT_AVX2
// tanh for 8 floats: tanh(u) = (e - 1) / (e + 1) with e = exp(2u), and exp
// from the Cephes single-precision polynomial (2^n times a degree-6
// polynomial on [-ln2/2, ln2/2]). |u| is clamped to 9, where tanh is 1 in
// float. Absolute error about 1e-7. Every element goes through this same
// code (the tail via a padded copy), so a value's result does not depend on
// its position or on the number of threads.
inline __m256 tanh8(__m256 u) {
    u = _mm256_min_ps(_mm256_max_ps(u, _mm256_set1_ps(-9.f)), _mm256_set1_ps(9.f));
    const __m256 x = _mm256_add_ps(u, u);
    const __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    const __m256i e2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    const __m256 e = _mm256_mul_ps(p, _mm256_castsi256_ps(e2));
    const __m256 one = _mm256_set1_ps(1.f);
    return _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
}

inline __m256 gelu_u8(__m256 v) {
    const __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
    return _mm256_mul_ps(_mm256_set1_ps(kGeluC), _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), v3, v));
}

void gelu_fwd8(const float* x, float* y) {
    const __m256 v = _mm256_loadu_ps(x);
    const __m256 t = tanh8(gelu_u8(v));
    const __m256 h = _mm256_mul_ps(_mm256_set1_ps(0.5f), v);
    _mm256_storeu_ps(y, _mm256_fmadd_ps(h, t, h));  // 0.5 v (1 + t)
}

void gelu_bwd8(const float* g, const float* x, float* d) {
    const __m256 v = _mm256_loadu_ps(x);
    const __m256 t = tanh8(gelu_u8(v));
    const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.f);
    const __m256 sech2 = _mm256_fnmadd_ps(t, t, one);
    const __m256 du = _mm256_mul_ps(_mm256_set1_ps(kGeluC),
                                    _mm256_fmadd_ps(_mm256_set1_ps(3.f * 0.044715f), _mm256_mul_ps(v, v), one));
    const __m256 a = _mm256_mul_ps(half, _mm256_add_ps(one, t));
    const __m256 b = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(half, v), sech2), du);
    _mm256_storeu_ps(d, _mm256_mul_ps(_mm256_loadu_ps(g), _mm256_add_ps(a, b)));
}

// Applies f8 to blocks of 8; the last partial block through a padded copy.
template <class F>
void blocks8(int n, F f8) {
    const int nb = n / 8;
#pragma omp parallel for schedule(static) if (n >= 65536)
    for (int b = 0; b < nb; ++b) f8(b * 8, 8);
    if (n % 8) f8(nb * 8, n % 8);
}
#endif
}  // namespace

Tensor GELU::forward(const Tensor& x) {
    if (training())  // kept for backward only when training (see Linear::forward)
        x_ = x;
    else
        x_ = Tensor();
#ifdef NN_USE_CUDA
    if (dev::prefer(x, static_cast<long long>(x.size()) * dev::kElementWork)) {
        Tensor y = Tensor::device(x.shape());
        cudak::gelu_forward(y.device_out(), x.device_read(), x.size());
        return y;
    }
#endif
    Tensor y(x.shape());
    const int n = static_cast<int>(x.size());
    const real* xp = x.data();
    real* yp = y.data();
#ifdef NN_ACT_AVX2
    blocks8(n, [&](int i, int m) {
        if (m == 8) return gelu_fwd8(xp + i, yp + i);
        float xi[8] = {0}, yo[8];
        for (int k = 0; k < m; ++k) xi[k] = xp[i + k];
        gelu_fwd8(xi, yo);
        for (int k = 0; k < m; ++k) yp[i + k] = yo[k];
    });
#else
#pragma omp parallel for schedule(static) if (n >= 65536)
    for (int i = 0; i < n; ++i) {
        const real v = xp[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        yp[i] = real(0.5) * v * (real(1) + std::tanh(u));
    }
#endif
    return y;
}

Tensor GELU::backward(const Tensor& dy) {
    if (x_.size() == 0) throw std::logic_error("GELU: backward() after a forward() in inference mode");
#ifdef NN_USE_CUDA
    if (dev::prefer(dy, static_cast<long long>(dy.size()) * dev::kElementWork) ||
        (dev::device_only(x_) && dev::enabled())) {
        Tensor dx = Tensor::device(dy.shape());
        cudak::gelu_backward(dx.device_out(), dy.device_read(), x_.device_read(), dy.size());
        return dx;
    }
#endif
    Tensor dx(dy.shape());
    const int n = static_cast<int>(dy.size());
    const real* g = dy.data();
    const real* xv = x_.data();
    real* d = dx.data();
#ifdef NN_ACT_AVX2
    blocks8(n, [&](int i, int m) {
        if (m == 8) return gelu_bwd8(g + i, xv + i, d + i);
        float gi[8] = {0}, xi[8] = {0}, dd[8];
        for (int k = 0; k < m; ++k) {
            gi[k] = g[i + k];
            xi[k] = xv[i + k];
        }
        gelu_bwd8(gi, xi, dd);
        for (int k = 0; k < m; ++k) d[i + k] = dd[k];
    });
#else
#pragma omp parallel for schedule(static) if (n >= 65536)
    for (int i = 0; i < n; ++i) {
        const real v = xv[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        const real t = std::tanh(u);
        const real sech2 = real(1) - t * t;
        const real du = kGeluC * (real(1) + real(3) * real(0.044715) * v * v);
        d[i] = g[i] * (real(0.5) * (real(1) + t) + real(0.5) * v * sech2 * du);
    }
#endif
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
