// Unit tests for tensor, RNG, optimizers and data helpers (float build).

#include <algorithm>
#include <exception>
#include <memory>
#include <cmath>
#include <vector>

#include "nn/data/pattern_dataset.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/random.h"
#include "nn/tensor.h"
#include "test_util.h"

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

int main() {
    TestTensor();
    TestRng();
    TestLinearKernel();
    TestOptimizers();
    return test::finish("test_core");
}
