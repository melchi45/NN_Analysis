// CUDA backend (NN_USE_CUDA): the cuBLAS path of ops::linear_forward /
// linear_backward must agree with the CPU loops, on odd shapes, with and
// without bias / dx, and when dW and db already hold gradients (accumulation).
// Built against nn (float) and nn_f64 (double); the double build also runs
// the finite-difference gradient check of Linear on the GPU path.
//
// Step 2 (device-resident tensors): host/device coherence of Tensor, the
// GELU / LayerNorm kernels against the CPU loops, and whole training steps
// (AdamW, gradient clipping) that keep parameters on the GPU.
//
// Exit code 77 (reported as "skipped" by ctest) when no GPU is usable.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "nn/layers/activations.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"
#include "nn/loss.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"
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

std::vector<real> to_vec(const Tensor& t) { return std::vector<real>(t.data(), t.data() + t.size()); }

// Tensor keeps its host and device copies coherent.
void check_coherence(Rng& rng) {
    ops::set_cuda_enabled(true);
    Tensor a({3, 5});
    rng.fill_uniform(a, -1, 1);
    const std::vector<real> ref = to_vec(a);
    CHECK(a.on_host() && !a.on_device());
    a.device_read();  // upload: both copies valid
    CHECK(a.on_host() && a.on_device());
    a[0] = real(42);  // host write: device copy stale
    CHECK(a.on_host() && !a.on_device());
    a.device_write();  // upload again, host stale
    CHECK(!a.on_host() && a.on_device());
    const Tensor& ca = a;  // const access reads; non-const access would also mark the device stale
    CHECK(ca[0] == real(42) && ca[1] == ref[1]);  // download on read
    CHECK(a.on_host() && a.on_device());

    // A device-only tensor: copy, move, fill and add_ stay on the device.
    Tensor d = Tensor::device({3, 5});
    d.fill(real(2));
    CHECK(!d.on_host() && d.on_device());
    Tensor c = d;  // copy on the device
    CHECK(!c.on_host() && c.on_device());
    c.add_(d);  // GPU add
    CHECK(!c.on_host());
    Tensor m = std::move(c);
    CHECK(c.empty() && m.size() == 15);
    for (size_t i = 0; i < m.size(); ++i) CHECK(m[i] == real(4));
    const Tensor& cd = d;
    CHECK(cd[7] == real(2));  // the source of the copy is untouched
    CHECK(d.on_device());

    // add_ with one operand on the host and one on the device
    Tensor h({3, 5}, real(1));
    Tensor e = Tensor::device({3, 5});
    e.fill(real(2));
    h.add_(e);  // e is device-only -> GPU path, uploads h
    CHECK(!h.on_host());
    CHECK(static_cast<const Tensor&>(h)[14] == real(3));
    // assignment to a tensor of another size, and reshape of a device tensor
    Tensor r = Tensor::device({2, 2});
    r.fill(real(5));
    r.reshape({4});
    CHECK(r.dim(0) == 4 && r[3] == real(5));
    r = h;
    CHECK(r.size() == 15 && r[0] == real(3));
}

// GELU and LayerNorm forward/backward: GPU kernels vs CPU loops.
void compare_layers(Rng& rng) {
    const int N = 37, C = 300;
    Tensor x({N, C}), dy({N, C});
    rng.fill_uniform(x, -2, 2);
    rng.fill_uniform(dy, -1, 1);
    struct Out {
        std::vector<real> gy, gdx, ly, ldx, dgamma, dbeta;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        Out o;
        GELU g;
        o.gy = to_vec(g.forward(x));
        o.gdx = to_vec(g.backward(dy));
        LayerNorm ln(C, "ln");
        Rng r(3);
        r.fill_uniform(ln.gamma.value, real(0.5), real(1.5));
        r.fill_uniform(ln.beta.value, -1, 1);
        r.fill_uniform(ln.gamma.grad, -1, 1);  // existing gradients: accumulation
        r.fill_uniform(ln.beta.grad, -1, 1);
        Tensor y = ln.forward(x);
        if (gpu) CHECK(!y.on_host());  // ran on the GPU
        o.ly = to_vec(y);
        o.ldx = to_vec(ln.backward(dy));
        o.dgamma = to_vec(ln.gamma.grad);
        o.dbeta = to_vec(ln.beta.grad);
        return o;
    };
    const Out cpu = run(false);
    const Out gpu = run(true);
    expect_close("GELU y", gpu.gy, cpu.gy, 1);
    expect_close("GELU dx", gpu.gdx, cpu.gdx, 1);
    expect_close("LayerNorm y", gpu.ly, cpu.ly, 1);
    expect_close("LayerNorm dx", gpu.ldx, cpu.ldx, C);
    expect_close("LayerNorm dgamma", gpu.dgamma, cpu.dgamma, N);
    expect_close("LayerNorm dbeta", gpu.dbeta, cpu.dbeta, N);
}

// Several AdamW steps with gradient clipping: parameters stay on the GPU and
// end close to the CPU run; a second GPU run is bit-identical.
void compare_training(Rng& rng) {
    GPTConfig cfg;
    cfg.vocab_size = 40;
    cfg.block_size = 16;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 32;
    const int B = 4, T = 16, steps = 5;
    std::vector<int> xs(static_cast<size_t>(B) * T), ys(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) {
        xs[i] = rng.randint(cfg.vocab_size);
        ys[i] = rng.randint(cfg.vocab_size);
    }
    struct Out {
        std::vector<real> params;
        std::vector<double> losses;
        bool resident = true;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        Rng init(11);
        MiniGPT model(cfg, init);
        std::vector<Parameter*> params = model.parameters();
        AdamW opt(params, real(1e-2));
        SoftmaxCrossEntropy ce;
        Out o;
        for (int s = 0; s < steps; ++s) {
            opt.zero_grad();
            Tensor logits = model.forward(xs, B, T);
            o.losses.push_back(ce.forward(logits, ys));
            model.backward(ce.backward());
            clip_grad_norm(params, real(0.5));
            opt.step();
        }
        // The block weights were updated on the GPU and never copied back.
        if (gpu) o.resident = !model.block(0).fc.weight.value.on_host();
        for (Parameter* p : params) {
            const std::vector<real> v = to_vec(p->value);
            o.params.insert(o.params.end(), v.begin(), v.end());
        }
        return o;
    };
    const Out cpu = run(false);
    const Out gpu = run(true);
    const Out again = run(true);
    CHECK(gpu.resident);
    CHECK(again.params == gpu.params);
    CHECK(again.losses == gpu.losses);
    for (int s = 0; s < steps; ++s) CHECK_NEAR(gpu.losses[s], cpu.losses[s], 1e3 * kRtol);
    // AdamW normalizes the step, so parameters move by ~lr per step whatever
    // the gradient's rounding: compare with an absolute tolerance.
    double worst = 0;
    for (size_t i = 0; i < cpu.params.size(); ++i)
        worst = std::max(worst, std::fabs(static_cast<double>(gpu.params[i]) - cpu.params[i]));
    std::printf("  %-34s %8zu elems  max |gpu - cpu| %.3g\n", "AdamW 5 steps params", cpu.params.size(), worst);
    CHECK(worst < 1e-3);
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

    std::printf("tensor: host/device coherence\n");
    check_coherence(rng);

    std::printf("layers: GELU and LayerNorm kernels vs CPU loops\n");
    compare_layers(rng);

    std::printf("model: MiniGPT forward + backward\n");
    compare_gpt(rng);

    std::printf("training: AdamW + clip_grad_norm on resident parameters\n");
    compare_training(rng);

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
        LayerNorm ln(6, "ln");
        r.fill_uniform(ln.gamma.value, real(0.5), real(1.5));
        r.fill_uniform(ln.beta.value, -1, 1);
        test::check_layer("LayerNorm 6 (cuda)", ln, x, r);
        GELU g;
        test::check_layer("GELU (cuda)", g, x, r);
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
