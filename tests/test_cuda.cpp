// CUDA backend (NN_USE_CUDA): the cuBLAS path of ops::linear_forward /
// linear_backward must agree with the CPU loops, on odd shapes, with and
// without bias / dx, and when dW and db already hold gradients (accumulation).
// Built against nn (float) and nn_f64 (double); the double build also runs
// the finite-difference gradient check of Linear on the GPU path.
//
// Exit code 77 (reported as "skipped" by ctest) when no GPU is usable.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "nn/layers/linear.h"
#include "nn/loss.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "test_util.h"

using namespace nn;

namespace {

#ifdef NN_REAL_DOUBLE
const double kRtol = 1e-12;
#else
const double kRtol = 2e-5;
#endif

// |a - b| <= rtol * (scale + |b|), where scale ~ sqrt(k) is the typical size of
// a sum of k products of numbers in [-1, 1].
void expect_close(const std::string& what, const std::vector<real>& got, const std::vector<real>& ref,
                  int k) {
    const double scale = std::sqrt(static_cast<double>(k));
    double worst = 0;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const double allowed = kRtol * (scale + std::fabs(static_cast<double>(ref[i])));
        worst = std::max(worst, err / allowed);
        if (err > allowed) {
            if (bad < 3) std::printf("    %s[%zu]: cuda %.10g cpu %.10g\n", what.c_str(), i, got[i], ref[i]);
            ++bad;
        }
    }
    std::printf("  %-34s %8zu elems  worst err/allowed %.3f %s\n", what.c_str(), ref.size(), worst,
                bad ? "FAIL" : "ok");
    if (bad) ++test::failures();
}

std::vector<real> random_vec(Rng& rng, size_t n) {
    Tensor t({static_cast<int>(n)});
    rng.fill_uniform(t, -1, 1);
    return std::vector<real>(t.data(), t.data() + n);
}

void compare_kernels(int N, int I, int O, bool bias, bool want_dx, Rng& rng) {
    const auto x = random_vec(rng, static_cast<size_t>(N) * I);
    const auto W = random_vec(rng, static_cast<size_t>(O) * I);
    const auto b = random_vec(rng, static_cast<size_t>(O));
    auto dy = random_vec(rng, static_cast<size_t>(N) * O);
    for (size_t i = 0; i < dy.size(); i += 7) dy[i] = 0;  // the CPU loop skips zeros
    const auto dW0 = random_vec(rng, W.size());            // existing gradients
    const auto db0 = random_vec(rng, b.size());

    struct Out {
        std::vector<real> y, dx, dW, db;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        Out o{std::vector<real>(static_cast<size_t>(N) * O), std::vector<real>(x.size(), real(99)), dW0, db0};
        ops::linear_forward(o.y.data(), x.data(), W.data(), bias ? b.data() : nullptr, N, I, O);
        ops::linear_backward(want_dx ? o.dx.data() : nullptr, o.dW.data(), bias ? o.db.data() : nullptr,
                             dy.data(), x.data(), W.data(), N, I, O);
        return o;
    };
    const Out cpu = run(false);
    const long long calls0 = ops::cuda_gemm_calls();
    const Out gpu = run(true);
    // forward 1 GEMM, backward 1 (dW) + 1 (dx)
    CHECK(ops::cuda_gemm_calls() - calls0 == (want_dx ? 3 : 2));

    char tag[64];
    std::snprintf(tag, sizeof tag, "%dx%dx%d%s%s", N, I, O, bias ? "" : " nobias", want_dx ? "" : " nodx");
    const std::string t = tag;
    expect_close(t + " y", gpu.y, cpu.y, I);
    expect_close(t + " dW", gpu.dW, cpu.dW, N);
    if (bias) expect_close(t + " db", gpu.db, cpu.db, N);
    if (want_dx)
        expect_close(t + " dx", gpu.dx, cpu.dx, O);
    else
        CHECK(gpu.dx == cpu.dx);  // untouched (still 99)
}

// A whole MiniGPT step: logits, loss and every parameter gradient on CPU vs GPU.
void compare_gpt(Rng& rng) {
    GPTConfig cfg;
    cfg.vocab_size = 50;
    cfg.block_size = 16;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 32;
    cfg.tie_weights = 1;  // also covers the tied output head in minigpt.cpp
    const int B = 3, T = 16;
    std::vector<int> xs(static_cast<size_t>(B) * T), ys(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) {
        xs[i] = rng.randint(cfg.vocab_size);
        ys[i] = rng.randint(cfg.vocab_size);
    }
    struct Out {
        std::vector<real> logits, grads;
        double loss;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        Rng init(7);
        MiniGPT model(cfg, init);
        SoftmaxCrossEntropy ce;
        model.zero_grad();
        Tensor logits = model.forward(xs, B, T);
        Out o;
        o.loss = ce.forward(logits, ys);
        model.backward(ce.backward());
        o.logits.assign(logits.data(), logits.data() + logits.size());
        for (Parameter* p : model.parameters()) o.grads.insert(o.grads.end(), p->grad.data(), p->grad.data() + p->grad.size());
        return o;
    };
    const Out cpu = run(false);
    const long long calls0 = ops::cuda_gemm_calls();
    const Out gpu = run(true);
    CHECK(ops::cuda_gemm_calls() > calls0);
    // Run-to-run reproducible on the same GPU (needed for bit-identical --resume).
    const Out again = run(true);
    CHECK(again.logits == gpu.logits);
    CHECK(again.grads == gpu.grads);
    expect_close("minigpt logits", gpu.logits, cpu.logits, cfg.n_embd);
    expect_close("minigpt parameter grads", gpu.grads, cpu.grads, B * T);
    CHECK_NEAR(gpu.loss, cpu.loss, 1e3 * kRtol);
}

}  // namespace

int main() {
    std::printf("%s\n", ops::backend_info().c_str());
    if (!ops::cuda_compiled() || !ops::cuda_available()) {
        std::printf("test_cuda: skipped (no usable CUDA device)\n");
        return 77;
    }
    ops::set_cuda_min_work(0);  // send every product to the GPU
    Rng rng(123);

    std::printf("kernels: cuBLAS vs CPU loops\n");
    compare_kernels(1, 1, 1, true, true, rng);
    compare_kernels(7, 5, 3, true, true, rng);
    compare_kernels(33, 65, 17, false, true, rng);
    compare_kernels(64, 128, 96, true, false, rng);
    compare_kernels(300, 129, 513, true, true, rng);
    compare_kernels(1024, 256, 384, true, true, rng);

    std::printf("model: MiniGPT forward + backward\n");
    compare_gpt(rng);

#ifdef NN_REAL_DOUBLE
    std::printf("gradient check of Linear on the GPU path (double)\n");
    ops::set_cuda_enabled(true);
    {
        Rng r(5);
        Linear lin(6, 4, r);
        Tensor x({5, 6});
        r.fill_uniform(x, -1, 1);
        const long long calls0 = ops::cuda_gemm_calls();
        test::check_layer("Linear 6->4 (cuda)", lin, x, r);
        CHECK(ops::cuda_gemm_calls() > calls0);
    }
#endif

    // The run-time switch and the threshold keep products on the CPU.
    {
        std::vector<real> x(8 * 8, real(1)), W(8 * 8, real(1)), y(8 * 8);
        ops::set_cuda_enabled(false);
        long long c0 = ops::cuda_gemm_calls();
        ops::linear_forward(y.data(), x.data(), W.data(), nullptr, 8, 8, 8);
        CHECK(ops::cuda_gemm_calls() == c0);
        ops::set_cuda_enabled(true);
        ops::set_cuda_min_work(8 * 8 * 8 + 1);
        ops::linear_forward(y.data(), x.data(), W.data(), nullptr, 8, 8, 8);
        CHECK(ops::cuda_gemm_calls() == c0);
        ops::set_cuda_min_work(8 * 8 * 8);
        ops::linear_forward(y.data(), x.data(), W.data(), nullptr, 8, 8, 8);
        CHECK(ops::cuda_gemm_calls() == c0 + 1);
        CHECK(y[0] == real(8));
    }

    return test::finish("test_cuda");
}
