// Unit tests for tensor, RNG, optimizers and data helpers (float build).

#include <algorithm>
#include <exception>
#include <memory>
#include <cmath>
#include <vector>

#include "nn/data/pattern_dataset.h"
#include "nn/layers/activations.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/random.h"
#include "nn/tensor.h"
#include "test_util.h"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace nn;

static void TestTensor() {
    std::printf("[tensor]\n");
    Tensor t({2, 3, 4}, 1.5f);
    CHECK(t.size() == 24);
    CHECK(t.rows() == 6 && t.cols() == 4);
    CHECK(t.dim(-1) == 4 && t.dim(0) == 2);
    t.reshape({6, 4});
    CHECK(t.ndim() == 2);
    bool threw = false;
    try {
        t.reshape({5, 5});
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    Tensor u({6, 4}, 0.5f);
    t.add_(u);
    CHECK_NEAR(t[7], 2.0, 1e-6);
}

static void TestRng() {
    std::printf("[rng]\n");
    Rng a(7), b(7);
    for (int i = 0; i < 10; ++i) CHECK(a.normal() == b.normal());
    Rng r(99);
    double mean = 0, sq = 0;
    const int n = 200000;
    for (int i = 0; i < n; ++i) {
        const double v = r.normal();
        mean += v;
        sq += v * v;
    }
    mean /= n;
    CHECK_NEAR(mean, 0.0, 0.01);
    CHECK_NEAR(std::sqrt(sq / n - mean * mean), 1.0, 0.01);
    std::vector<int> idx = shuffled_indices(100, r);
    std::vector<int> sorted = idx;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < 100; ++i) CHECK(sorted[static_cast<size_t>(i)] == i);
}

static void TestLinearKernel() {
    std::printf("[linear kernel]\n");
    // y = x W^T + b with hand-computed values
    const real x[2 * 3] = {1, 2, 3, 4, 5, 6};
    const real W[2 * 3] = {1, 0, -1, 0.5f, 0.5f, 0.5f};
    const real b[2] = {0.1f, -0.1f};
    real y[4];
    ops::linear_forward(y, x, W, b, 2, 3, 2);
    CHECK_NEAR(y[0], 1 - 3 + 0.1, 1e-5);
    CHECK_NEAR(y[1], 3 - 0.1, 1e-5);
    CHECK_NEAR(y[2], 4 - 6 + 0.1, 1e-5);
    CHECK_NEAR(y[3], 7.5 - 0.1, 1e-5);
}

// The cache-blocked products (16 rows and more) against a double-precision
// reference, on sizes that leave partial tiles and cross the K, M and N
// blocks; and the same bits with one thread as with all of them.
static void TestLinearBlocked() {
    std::printf("[linear kernel, blocked]\n");
    const int sizes[][3] = {{16, 1, 1}, {17, 5, 3}, {100, 300, 37}, {257, 513, 70}, {40, 33, 300}, {5, 40, 33}};
    Rng rng(11);
    for (const auto& sz : sizes) {
        const int N = sz[0], I = sz[1], O = sz[2];
        std::vector<real> x(static_cast<size_t>(N) * I), W(static_cast<size_t>(O) * I), b(static_cast<size_t>(O)),
            dy(static_cast<size_t>(N) * O);
        for (real& v : x) v = static_cast<real>(rng.uniform(-1, 1));
        for (real& v : W) v = static_cast<real>(rng.uniform(-1, 1));
        for (real& v : b) v = static_cast<real>(rng.uniform(-1, 1));
        for (real& v : dy) v = static_cast<real>(rng.uniform(-1, 1));
        std::vector<real> y(static_cast<size_t>(N) * O), dx(x.size()), dW(W.size(), real(0.5)), db(b.size(), real(0.25));
        ops::linear_forward(y.data(), x.data(), W.data(), b.data(), N, I, O);
        ops::linear_backward(dx.data(), dW.data(), db.data(), dy.data(), x.data(), W.data(), N, I, O);
        double ey = 0, edx = 0, edw = 0, edb = 0;
        for (int n = 0; n < N; ++n)
            for (int o = 0; o < O; ++o) {
                double r = b[static_cast<size_t>(o)];
                for (int i = 0; i < I; ++i) r += static_cast<double>(x[static_cast<size_t>(n) * I + i]) * W[static_cast<size_t>(o) * I + i];
                ey = std::max(ey, std::fabs(r - y[static_cast<size_t>(n) * O + o]));
            }
        for (int n = 0; n < N; ++n)
            for (int i = 0; i < I; ++i) {
                double r = 0;
                for (int o = 0; o < O; ++o) r += static_cast<double>(dy[static_cast<size_t>(n) * O + o]) * W[static_cast<size_t>(o) * I + i];
                edx = std::max(edx, std::fabs(r - dx[static_cast<size_t>(n) * I + i]));
            }
        for (int o = 0; o < O; ++o) {
            double rb = 0.25;
            for (int n = 0; n < N; ++n) rb += dy[static_cast<size_t>(n) * O + o];
            edb = std::max(edb, std::fabs(rb - db[static_cast<size_t>(o)]));
            for (int i = 0; i < I; ++i) {
                double r = 0.5;
                for (int n = 0; n < N; ++n) r += static_cast<double>(dy[static_cast<size_t>(n) * O + o]) * x[static_cast<size_t>(n) * I + i];
                edw = std::max(edw, std::fabs(r - dW[static_cast<size_t>(o) * I + i]));
            }
        }
        // float sums of up to 513 terms of size <= 1
        CHECK(ey < 1e-4 && edx < 1e-4 && edw < 1e-4 && edb < 1e-4);
#ifdef _OPENMP
        const int threads = omp_get_max_threads();
        omp_set_num_threads(1);
        std::vector<real> y1(y.size()), dx1(dx.size()), dW1(W.size(), real(0.5)), db1(b.size(), real(0.25));
        ops::linear_forward(y1.data(), x.data(), W.data(), b.data(), N, I, O);
        ops::linear_backward(dx1.data(), dW1.data(), db1.data(), dy.data(), x.data(), W.data(), N, I, O);
        omp_set_num_threads(threads);
        CHECK(y1 == y && dx1 == dx && dW1 == dW && db1 == db);
#endif
    }
}

// Minimize f(w) = sum (w - target)^2 with each optimizer.
template <class MakeOpt>
static double Minimize(MakeOpt make, int steps) {
    Parameter p("w", {4});
    const real target[4] = {1, -2, 3, 0.5f};
    auto opt = make(std::vector<Parameter*>{&p});
    for (int s = 0; s < steps; ++s) {
        opt->zero_grad();
        for (int i = 0; i < 4; ++i) p.grad[static_cast<size_t>(i)] = 2 * (p.value[static_cast<size_t>(i)] - target[i]);
        opt->step();
    }
    double err = 0;
    for (int i = 0; i < 4; ++i) err += std::fabs(p.value[static_cast<size_t>(i)] - target[i]);
    return err;
}

static void TestOptimizers() {
    std::printf("[optim]\n");
    const double sgd = Minimize([](std::vector<Parameter*> ps) {
        return std::unique_ptr<Optimizer>(new SGD(ps, 0.05f, 0.9f));
    }, 300);
    const double adam = Minimize([](std::vector<Parameter*> ps) {
        return std::unique_ptr<Optimizer>(new AdamW(ps, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f));
    }, 1000);
    std::printf("  sgd err %.2e  adamw err %.2e\n", sgd, adam);
    CHECK(sgd < 1e-3);
    CHECK(adam < 1e-2);

    Parameter p("g", {2});
    p.grad[0] = 3;
    p.grad[1] = 4;
    const real norm = clip_grad_norm({&p}, 1.0f);
    CHECK_NEAR(norm, 5.0, 1e-5);
    CHECK_NEAR(std::sqrt(p.grad[0] * p.grad[0] + p.grad[1] * p.grad[1]), 1.0, 1e-4);

    CHECK_NEAR(cosine_lr(0, 10, 100, 1.0f, 0.1f), 0.1, 1e-6);   // warmup start
    CHECK_NEAR(cosine_lr(10, 10, 100, 1.0f, 0.1f), 1.0, 1e-6);  // peak
    CHECK_NEAR(cosine_lr(100, 10, 100, 1.0f, 0.1f), 0.1, 1e-6); // end
}

// GELU (vectorized tanh with AVX2): close to the exact formula, and each
// element's value does not depend on its position in the tensor.
static void TestGelu() {
    std::printf("[gelu]\n");
    const int n = 2003;  // not a multiple of 8: a padded last block
    Tensor x({1, n}), g({1, n});
    for (int i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = static_cast<real>(-12.0 + 24.0 * i / (n - 1));
        g[static_cast<size_t>(i)] = static_cast<real>(1.0 + 0.001 * i);
    }
    GELU a;
    const Tensor y = a.forward(x);
    const Tensor dx = a.backward(g);
    double ey = 0, ed = 0;
    for (int i = 0; i < n; ++i) {
        const double v = x[static_cast<size_t>(i)];
        const double u = 0.7978845608028654 * (v + 0.044715 * v * v * v);
        const double t = std::tanh(u);
        const double ry = 0.5 * v * (1 + t);
        const double rd = g[static_cast<size_t>(i)] *
                          (0.5 * (1 + t) + 0.5 * v * (1 - t * t) * 0.7978845608028654 * (1 + 3 * 0.044715 * v * v));
        ey = std::max(ey, std::fabs(y[static_cast<size_t>(i)] - ry) / std::max(1.0, std::fabs(ry)));
        ed = std::max(ed, std::fabs(dx[static_cast<size_t>(i)] - rd) / std::max(1.0, std::fabs(rd)));
    }
    std::printf("  max error: forward %.2e, backward %.2e\n", ey, ed);
    CHECK(ey < 2e-6);
    CHECK(ed < 1e-5);  // 1 - t*t loses digits in float as t nears 1
    // The same values one position later give the same bits.
    Tensor x2({1, n + 1});
    for (int i = 0; i < n; ++i) x2[static_cast<size_t>(i + 1)] = x[static_cast<size_t>(i)];
    GELU b;
    const Tensor y2 = b.forward(x2);
    bool same = true;
    for (int i = 0; i < n; ++i) same = same && y2[static_cast<size_t>(i + 1)] == y[static_cast<size_t>(i)];
    CHECK(same);
}

int main() {
    TestTensor();
    TestRng();
    TestLinearKernel();
    TestLinearBlocked();
    TestOptimizers();
    TestGelu();
    return test::finish("test_core");
}
