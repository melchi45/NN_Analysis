// Tiny test helpers (no external test framework needed).
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

#include "nn/module.h"
#include "nn/random.h"

namespace test {

inline int& failures() {
    static int n = 0;
    return n;
}

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++test::failures();                                                  \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        const double va_ = (a), vb_ = (b);                                       \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                  \
            std::printf("  FAIL %s:%d: %s=%g vs %s=%g (tol %g)\n", __FILE__,      \
                        __LINE__, #a, va_, #b, vb_, static_cast<double>(tol));   \
            ++test::failures();                                                  \
        }                                                                        \
    } while (0)

inline int finish(const char* suite) {
    if (failures() == 0) {
        std::printf("%s: all checks passed\n", suite);
        return 0;
    }
    std::printf("%s: %d check(s) FAILED\n", suite, failures());
    return 1;
}

// Compare the analytic gradient `grad` of the scalar function f() with the
// central finite difference (f(v+h) - f(v-h)) / 2h for every element of
// `value`. Must be built with NN_REAL_DOUBLE for meaningful precision.
inline void check_grad(const std::string& what, nn::Tensor& value, const nn::Tensor& grad,
                       const std::function<double()>& f, double h = 1e-5, double atol = 1e-6,
                       double rtol = 1e-4) {
    double worst = 0.0;
    int bad = 0;
    for (size_t i = 0; i < value.size(); ++i) {
        const nn::real orig = value[i];
        value[i] = static_cast<nn::real>(orig + h);
        const double fp = f();
        value[i] = static_cast<nn::real>(orig - h);
        const double fm = f();
        value[i] = orig;
        const double num = (fp - fm) / (2 * h);
        const double ana = grad[i];
        const double err = std::fabs(num - ana);
        const double allowed = atol + rtol * std::fmax(std::fabs(num), std::fabs(ana));
        worst = std::fmax(worst, err / allowed);
        if (err > allowed) {
            if (bad < 3) std::printf("  %s[%zu]: analytic %.8g numeric %.8g\n", what.c_str(), i, ana, num);
            ++bad;
        }
    }
    std::printf("  %-28s %6zu elems  worst err/allowed %.3f %s\n", what.c_str(), value.size(), worst,
                bad ? "FAIL" : "ok");
    if (bad) ++failures();
}

// Gradient check of a Layer: loss = sum(forward(x) * w) for a fixed random w,
// so dL/dy = w. Checks dL/dx and dL/dparam for every parameter.
inline void check_layer(const std::string& name, nn::Layer& layer, nn::Tensor x, nn::Rng& rng) {
    nn::Tensor y = layer.forward(x);
    nn::Tensor w(y.shape());
    rng.fill_uniform(w, -1, 1);
    auto f = [&]() {
        nn::Tensor yy = layer.forward(x);
        double s = 0;
        for (size_t i = 0; i < yy.size(); ++i) s += static_cast<double>(yy[i]) * w[i];
        return s;
    };
    layer.zero_grad();
    layer.forward(x);
    nn::Tensor dx = layer.backward(w);
    check_grad(name + " dx", x, dx, f);
    for (nn::Parameter* p : layer.parameters()) {
        nn::Tensor g = p->grad;  // copy: f() does not touch grads, but be safe
        check_grad(name + " " + p->name, p->value, g, f);
    }
}

}  // namespace test
