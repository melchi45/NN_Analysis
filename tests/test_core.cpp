// Unit tests for tensor, RNG, optimizers and data helpers (float build).

#include <algorithm>
#include <exception>
#include <memory>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "nn/data/pattern_dataset.h"
#include "nn/layers/activations.h"
#include "nn/layers/linear.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/precision.h"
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

// bf16 / fp16 rounding: chosen values (ties to even, overflow, subnormals),
// every 16-bit pattern back and forth, and a Linear layer in bf16 against the
// fp32 layer fed the rounded values (the same bits: the 16-bit path only
// rounds the operands, the products are the same float sums).
static float FromBits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void TestPrecision() {
    std::printf("[mixed precision]\n");
    CHECK(float_to_bf16(1.0f) == 0x3f80);
    CHECK(float_to_bf16(FromBits(0x3f808000u)) == 0x3f80);  // 1 + 2^-8: tie, to even
    CHECK(float_to_bf16(FromBits(0x3f818000u)) == 0x3f82);  // 1 + 3*2^-8: tie, to even
    CHECK(float_to_bf16(FromBits(0x3f808001u)) == 0x3f81);  // just above the tie
    CHECK(float_to_bf16(-2.0f) == 0xc000);
    CHECK(float_to_bf16(FromBits(0x7f7fffffu)) == 0x7f80);  // largest float -> infinity
    CHECK(float_to_bf16(FromBits(0x7f800000u)) == 0x7f80);
    CHECK(std::isnan(bf16_to_float(float_to_bf16(std::nanf("")))));

    CHECK(float_to_fp16(1.0f) == 0x3c00);
    CHECK(float_to_fp16(-2.0f) == 0xc000);
    CHECK(float_to_fp16(65504.0f) == 0x7bff);
    CHECK(float_to_fp16(65519.0f) == 0x7bff);
    CHECK(float_to_fp16(65520.0f) == 0x7c00);  // halfway to 65536: to even = infinity
    CHECK(float_to_fp16(std::ldexp(1.0f, -14)) == 0x0400);  // smallest normal
    CHECK(float_to_fp16(std::ldexp(1.0f, -24)) == 0x0001);  // smallest subnormal
    CHECK(float_to_fp16(std::ldexp(1.0f, -25)) == 0x0000);  // tie with 0: to even
    CHECK(float_to_fp16(std::ldexp(3.0f, -25)) == 0x0002);  // tie between 1 and 2
    CHECK(float_to_fp16(std::ldexp(1.0f, -26)) == 0x0000);
    CHECK(float_to_fp16(-std::ldexp(1.0f, -30)) == 0x8000);
    CHECK(float_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00);  // tie, to even
    CHECK(float_to_fp16(1.0f + std::ldexp(3.0f, -11)) == 0x3c02);
    CHECK(std::isnan(fp16_to_float(float_to_fp16(std::nanf("")))));
    CHECK(fp16_to_float(0x7bff) == 65504.0f);
    CHECK(fp16_to_float(0x0001) == std::ldexp(1.0f, -24));

    int bad_bf = 0, bad_fp = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t v = static_cast<uint16_t>(h);
        const float b = bf16_to_float(v), f = fp16_to_float(v);
        if (!std::isnan(b) && float_to_bf16(b) != v) ++bad_bf;
        if (!std::isnan(f) && float_to_fp16(f) != v) ++bad_fp;
        // Halfway to the next value up rounds to the even one of the two.
        if (!std::isnan(f) && !std::isinf(f) && (h & 0x7fffu) < 0x7bffu) {
            const float up = fp16_to_float(static_cast<uint16_t>(v + 1));
            const float mid = static_cast<float>((static_cast<double>(f) + up) / 2);
            const uint16_t want = (v & 1) ? static_cast<uint16_t>(v + 1) : v;
            if (float_to_fp16(mid) != want) ++bad_fp;
        }
    }
    CHECK(bad_bf == 0);
    CHECK(bad_fp == 0);

    // The portable fp16 conversions agree with the ones in use (F16C on AVX2
    // builds): all 2^16 values, and a million float bit patterns.
    int bad_soft = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float a = fp16_to_float(static_cast<uint16_t>(h)), b = fp16_to_float_soft(static_cast<uint16_t>(h));
        if (!std::isnan(a) && std::memcmp(&a, &b, 4) != 0) ++bad_soft;
    }
    uint32_t lcg = 12345;
    for (int i = 0; i < 1000000; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        const float f = FromBits(lcg);
        if (!std::isnan(f) && float_to_fp16(f) != float_to_fp16_soft(f)) ++bad_soft;
    }
    CHECK(bad_soft == 0);

    // Array conversions (8 at a time with AVX2, plus a tail) = one at a time.
    {
        const size_t n = 1003;
        std::vector<real> src(n), back(n);
        std::vector<uint16_t> hb(n), hf(n);
        for (size_t i = 0; i < n; ++i) {
            lcg = lcg * 1664525u + 1013904223u;
            const float f = FromBits((lcg & 0x8fffffffu) | 0x30000000u);  // finite, wide range
            src[i] = static_cast<real>(i % 97 == 0 ? std::nanf("") : f);
        }
        to_half(hb.data(), src.data(), n, Precision::bf16);
        to_half(hf.data(), src.data(), n, Precision::fp16);
        int bad = 0;
        for (size_t i = 0; i < n; ++i) {
            const float f = static_cast<float>(src[i]);
            if (std::isnan(f)) {
                bad += !std::isnan(bf16_to_float(hb[i])) + !std::isnan(fp16_to_float(hf[i]));
                continue;
            }
            bad += (hb[i] != float_to_bf16(f)) + (hf[i] != float_to_fp16(f));
        }
        from_half(back.data(), hf.data(), n, Precision::fp16);
        for (size_t i = 0; i < n; ++i)
            if (!std::isnan(back[i])) bad += back[i] != static_cast<real>(fp16_to_float(hf[i]));
        from_half(back.data(), hb.data(), n, Precision::bf16);
        for (size_t i = 0; i < n; ++i)
            if (!std::isnan(back[i])) bad += back[i] != static_cast<real>(bf16_to_float(hb[i]));
        CHECK(bad == 0);
    }

    // Linear: bf16 and fp16 against fp32 on rounded operands.
    for (int pass = 0; pass < 4; ++pass) {
        const Precision p = pass % 2 ? Precision::fp16 : Precision::bf16;
        Rng rng(11);
        // 37 rows: packed panels, partial tiles everywhere; 5 rows: the few-rows path (decoding).
        const int N = pass < 2 ? 37 : 5, I = 29, O = 23;
        Linear a(I, O, rng), b(I, O, rng);
        rng.fill_uniform(a.bias.value, -1, 1);
        Tensor x({N, I}), dy({N, O});
        rng.fill_uniform(x, -2, 2);
        rng.fill_uniform(dy, -1, 1);
        const Tensor w0 = a.weight.value;
        b.weight.value = a.weight.value;
        b.bias.value = a.bias.value;
        round_to(b.weight.value.data(), b.weight.value.size(), p);
        Tensor xr = x, dyr = dy;
        round_to(xr.data(), xr.size(), p);
        round_to(dyr.data(), dyr.size(), p);

        set_matmul_precision(p);
        const Tensor ya = a.forward(x);
        const Tensor dxa = a.backward(dy);
        set_matmul_precision(Precision::fp32);
        const Tensor yb = b.forward(xr);
        const Tensor dxb = b.backward(dyr);
        int diff = 0;
        for (size_t i = 0; i < ya.size(); ++i) diff += ya[i] != yb[i];
        for (size_t i = 0; i < dxa.size(); ++i) diff += dxa[i] != dxb[i];
        for (size_t i = 0; i < a.weight.grad.size(); ++i) diff += a.weight.grad[i] != b.weight.grad[i];
        CHECK(diff == 0);
        // db: column sums of the unrounded dy.
        for (int o = 0; o < O; ++o) {
            double sum = 0;
            for (int n = 0; n < N; ++n) sum += dy.at(n, o);
            CHECK_NEAR(a.bias.grad[o], sum, 1e-5);
        }
        // The master weights are untouched.
        int changed = 0;
        for (size_t i = 0; i < w0.size(); ++i) changed += a.weight.value[i] != w0[i];
        CHECK(changed == 0);
    }

    LossScaler ls(1024.0, 3);
    CHECK(!ls.update(false) && ls.value() == 512.0 && ls.skipped() == 1);
    CHECK(ls.update(true) && ls.update(true) && ls.value() == 512.0);
    CHECK(ls.update(true) && ls.value() == 1024.0 && ls.good_steps() == 0);
}

int main() {
    TestTensor();
    TestRng();
    TestLinearKernel();
    TestLinearBlocked();
    TestOptimizers();
    TestGelu();
    TestPrecision();
    return test::finish("test_core");
}
