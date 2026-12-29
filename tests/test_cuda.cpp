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
// Step 3: attention (with and without RoPE), embeddings, softmax
// cross-entropy and dropout on the GPU, and a training step whose
// activations never come back to the host.
//
// Generation: the KV cache in GPU memory (--kv-device gpu) gives the logits of
// the host cache, for single and batched generation, prompts of different
// lengths, and past a full cache (sliding window with RoPE, rebuild with
// learned positions).
//
// Exit code 77 (reported as "skipped" by ctest) when no GPU is usable.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "nn/layers/activations.h"
#include "nn/layers/attention.h"
#include "nn/layers/dropout.h"
#include "nn/layers/embedding.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"
#include "nn/loss.h"
#include "nn/models/language_model.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/precision.h"
#include "test_util.h"

#include "device_ops.h"  // dev::argmax_rows (internal, src/)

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

// KV-cache generation with the cache on the GPU against the host cache. The
// fed tokens are fixed (not sampled), so both runs see the same contexts; the
// runs go past block_size, so the sliding window (rope) or the rebuild
// (learned positions) is covered too.
void compare_kv_generation(bool rope, Rng& rng) {
    GPTConfig cfg;
    cfg.vocab_size = 50;
    cfg.block_size = 12;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 32;
    cfg.tie_weights = 1;
    cfg.rope = rope ? 1 : 0;
    const std::vector<std::vector<int>> prompts = {{3, 1, 4}, {1, 5, 9, 2, 6, 5, 3}, {8}};
    std::vector<std::vector<int>> feed(20);
    for (auto& f : feed)
        for (size_t s = 0; s < prompts.size(); ++s) f.push_back(rng.randint(cfg.vocab_size));
    struct Out {
        std::vector<real> logits;
        bool on_gpu = false;
        long long graph_launches = 0;
    };
    // GPU steps: one launch per layer operation (6.32), fused kernels, or
    // fused kernels replayed from a CUDA graph (6.33, the default).
    enum class Steps { plain, fused, graph };
    auto run = [&](bool gpu, Steps steps = Steps::graph) {
        ops::set_cuda_enabled(gpu);
        Rng init(11);
        MiniGPT model(cfg, init);
        model.set_training(false);
        model.set_kv_device(gpu ? KvDevice::Gpu : KvDevice::Cpu);
        model.set_decode_fusion(steps != Steps::plain);
        model.set_decode_graph(steps == Steps::graph);
        Out o;
        auto keep = [&](const Tensor& t) { o.logits.insert(o.logits.end(), t.data(), t.data() + t.size()); };
        // Batched: prompts of different lengths in one packed prefill, then one token each.
        for (const Tensor& t : model.begin_generation_batch(prompts)) keep(t);
        o.on_gpu = model.kv_on_gpu();
        for (const auto& f : feed)
            for (const Tensor& t : model.continue_generation_batch(f)) keep(t);
        // Single sequence.
        keep(model.begin_generation(prompts[1]));
        o.on_gpu = o.on_gpu && model.kv_on_gpu();
        for (const auto& f : feed) keep(model.continue_generation(f[0]));
        o.graph_launches = model.decode_graph_launches();
        return o;
    };
    const Out cpu = run(false);
    const Out gpu = run(true);
    CHECK(!cpu.on_gpu);
    CHECK(gpu.on_gpu);
    CHECK(gpu.graph_launches > 0);
    CHECK(run(true).logits == gpu.logits);  // reproducible from run to run
    // Fusion and the graph change the launches, not the sums: equal bit for bit.
    const Out plain = run(true, Steps::plain), fused = run(true, Steps::fused);
    CHECK(plain.graph_launches == 0 && fused.graph_launches == 0);
    CHECK(plain.logits == gpu.logits);
    CHECK(fused.logits == gpu.logits);
    std::printf("  %-34s %8lld graph steps, plain = fused = graph %s\n",
                rope ? "kv cache steps, rope" : "kv cache steps, learned pos", gpu.graph_launches,
                plain.logits == gpu.logits && fused.logits == gpu.logits ? "ok" : "FAIL");
    expect_close(rope ? "kv cache on the GPU, rope" : "kv cache on the GPU, learned pos", gpu.logits, cpu.logits,
                 cfg.n_embd);
}

// Greedy decoding on the GPU (chapter 6.36). dev::argmax_rows must give what
// sample_token_u's greedy path gives: the first index of the largest value,
// or -1 (the general path) when that maximum is tied or a value is not finite.
int greedy_reference(const real* z, int V) {
    int best = 0;
    bool tie = false, finite = std::isfinite(z[0]);
    for (int v = 1; v < V; ++v) {
        finite = finite && std::isfinite(z[v]);
        if (z[v] > z[best]) {
            best = v;
            tie = false;
        } else if (z[v] == z[best]) {
            tie = true;
        }
    }
    return finite && !tie ? best : -1;
}

void check_argmax_rows(Rng& rng) {
    const real inf = std::numeric_limits<real>::infinity(), nan = std::numeric_limits<real>::quiet_NaN();
    int rows = 0, general = 0;
    bool ok = true;
    for (int V : {1, 3, 511, 512, 513, 5000, 50257}) {
        std::vector<std::vector<real>> r;
        for (int i = 0; i < 6; ++i) {
            std::vector<real> z(static_cast<size_t>(V));
            for (real& x : z) x = static_cast<real>(rng.normal() * 3.0);
            r.push_back(z);
        }
        auto with = [&](std::initializer_list<std::pair<int, real>> set) {
            std::vector<real> z = r[0];
            for (const auto& kv : set)
                if (kv.first < V) z[static_cast<size_t>(kv.first)] = kv.second;
            r.push_back(z);
        };
        const int last = V - 1;
        with({{last, real(100)}});                       // the maximum at the end
        with({{0, real(100)}});                          // ... at the start
        with({{0, real(100)}, {last, real(100)}});       // tied, far apart
        with({{7, real(50)}, {7 + 512, real(50)}});      // tied within one thread's part
        with({{10, real(50)}, {11, real(50)}});          // tied in neighbouring threads
        with({{3, nan}});                                // not finite
        with({{2, inf}});
        with({{V / 2, -inf}});                           // not finite, the maximum elsewhere
        r.push_back(std::vector<real>(static_cast<size_t>(V), real(1)));  // all equal
        const int S = static_cast<int>(r.size());
        Tensor t({S, V});
        for (int s = 0; s < S; ++s) std::copy(r[s].begin(), r[s].end(), t.data() + static_cast<size_t>(s) * V);
        const std::vector<int> got = dev::argmax_rows(t);
        CHECK(static_cast<int>(got.size()) == S);
        for (int s = 0; s < S; ++s) {
            const int want = greedy_reference(r[s].data(), V);
            CHECK(got[s] == want);
            ok = ok && got[s] == want;
            general += want < 0;
            ++rows;
        }
    }
    std::printf("  %-34s %8d rows, %d to the general path %s\n", "argmax on the GPU vs greedy path", rows, general,
                ok ? "ok" : "FAIL");
}

// Top-k sampling on the GPU (chapter 6.37). dev::top_k_rows must return the
// logits sample_token_u keeps (those at least the k-th largest, found there by
// nth_element), sorted by id, or nothing for a row with more than cap of them
// or a value that is not finite. With those candidates sample_top_k_u must
// pick sample_token_u's token for every u.
void check_top_k_rows(Rng& rng) {
    const real inf = std::numeric_limits<real>::infinity(), nan = std::numeric_limits<real>::quiet_NaN();
    int rows = 0, general = 0, samples = 0;
    bool ok = true;
    for (int V : {3, 511, 1024, 1025, 5000, 50257}) {
        for (int k : {2, 5, 40, 300}) {
            if (k >= V) continue;
            const int cap = std::min(V, k + 128);
            std::vector<std::vector<real>> r;
            for (int i = 0; i < 4; ++i) {
                std::vector<real> z(static_cast<size_t>(V));
                for (real& x : z) x = static_cast<real>(rng.normal() * 3.0);
                r.push_back(z);
            }
            {  // few distinct values: many ties with the k-th
                std::vector<real> z(static_cast<size_t>(V));
                for (real& x : z) x = static_cast<real>(rng.randint(50)) - real(25);
                r.push_back(z);
            }
            {  // the k-th largest is zero, as +0 and -0
                std::vector<real> z(static_cast<size_t>(V));
                for (int v = 0; v < V; ++v) z[static_cast<size_t>(v)] = v < k / 2 ? real(1) + v : -real(1) - v;
                if (k / 2 < V) z[static_cast<size_t>(k / 2)] = real(0);
                if (k / 2 + 1 < V) z[static_cast<size_t>(k / 2 + 1)] = -real(0);
                r.push_back(z);
            }
            std::vector<real> nz = r[0];
            nz[1] = nan;
            r.push_back(nz);
            nz = r[1];
            nz[static_cast<size_t>(V - 1)] = -inf;
            r.push_back(nz);
            r.push_back(std::vector<real>(static_cast<size_t>(V), real(1)));  // all equal: more than cap
            const int S = static_cast<int>(r.size());
            Tensor t({S, V});
            for (int s = 0; s < S; ++s) std::copy(r[s].begin(), r[s].end(), t.data() + static_cast<size_t>(s) * V);
            const dev::TopKRows got = dev::top_k_rows(t, k, cap);
            for (int s = 0; s < S; ++s) {
                const std::vector<real>& z = r[s];
                bool finite = true;
                for (real x : z) finite = finite && std::isfinite(x);
                std::vector<real> sorted = z;
                std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(),
                                 [](real a, real b) { return a > b; });
                const real kth = sorted[static_cast<size_t>(k - 1)];
                TopKRow want;
                for (int v = 0; v < V; ++v)
                    if (!(z[static_cast<size_t>(v)] < kth)) {
                        want.ids.push_back(v);
                        want.logits.push_back(z[static_cast<size_t>(v)]);
                    }
                if (!finite || static_cast<int>(want.ids.size()) > cap) want = TopKRow{};
                const bool same = got.ids[s] == want.ids && got.logits[s] == want.logits;
                CHECK(same);
                ok = ok && same;
                ++rows;
                general += want.ids.empty();
                if (want.ids.empty()) continue;
                for (real temp : {real(0.7), real(1), real(1.5)})
                    for (real top_p : {real(1), real(0.9)}) {
                        SamplingOptions opt;
                        opt.top_k = k;
                        opt.temperature = temp;
                        opt.top_p = top_p;
                        if (!top_k_exact(want, temp)) continue;
                        for (int i = 0; i < 8; ++i) {
                            const double u = rng.uniform01();
                            Tensor full({V});
                            std::copy(z.begin(), z.end(), full.data());
                            const int a = sample_token_u(full, opt, u), b = sample_top_k_u(want, V, opt, u);
                            CHECK(a == b);
                            ok = ok && a == b;
                            ++samples;
                        }
                    }
            }
        }
    }
    std::printf("  %-34s %8d rows, %d to the general path, %d samples %s\n", "top-k on the GPU vs sample_token", rows,
                general, samples, ok ? "ok" : "FAIL");
}

// The model behind generate()/generate_batch(), with the greedy and top-k steps on or off.
struct GreedySwitch : LanguageModel {
    MiniGPT& m;
    bool allow;
    long long used = 0;
    GreedySwitch(MiniGPT& model, bool on) : m(model), allow(on) {}
    std::string type() const override { return m.type(); }
    std::map<std::string, int> config() const override { return m.config(); }
    int vocab_size() const override { return m.vocab_size(); }
    int context_size() const override { return m.context_size(); }
    Tensor next_token_logits(const std::vector<int>& c) override { return m.next_token_logits(c); }
    Tensor begin_generation(const std::vector<int>& p) override { return m.begin_generation(p); }
    Tensor continue_generation(int t) override { return m.continue_generation(t); }
    std::vector<Tensor> begin_generation_batch(const std::vector<std::vector<int>>& p) override {
        return m.begin_generation_batch(p);
    }
    std::vector<Tensor> continue_generation_batch(const std::vector<int>& t) override {
        return m.continue_generation_batch(t);
    }
    bool continue_generation_greedy(int t, int& best, Tensor& logits) override {
        const bool r = allow && m.continue_generation_greedy(t, best, logits);
        used += r;
        return r;
    }
    bool continue_generation_batch_greedy(const std::vector<int>& t, std::vector<int>& best,
                                          std::vector<Tensor>& logits) override {
        const bool r = allow && m.continue_generation_batch_greedy(t, best, logits);
        used += r;
        return r;
    }
    bool continue_generation_top_k(int t, int k, real temp, TopKRow& row, Tensor& logits) override {
        const bool r = allow && m.continue_generation_top_k(t, k, temp, row, logits);
        used += r;
        return r;
    }
    bool continue_generation_batch_top_k(const std::vector<int>& t, int k, real temp, std::vector<TopKRow>& rows,
                                         std::vector<Tensor>& logits) override {
        const bool r = allow && m.continue_generation_batch_top_k(t, k, temp, rows, logits);
        used += r;
        return r;
    }
};

void compare_greedy_generation(bool rope, bool ties = false, int top_k = 1, real top_p = real(1)) {
    GPTConfig cfg;
    cfg.vocab_size = 700;  // more logits than threads per row
    cfg.block_size = 16;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 32;
    cfg.tie_weights = 1;
    cfg.rope = rope ? 1 : 0;
    const std::vector<std::vector<int>> prompts = {{3, 1, 4}, {1, 5, 9, 2, 6, 5, 3}, {8}, {2, 7}};
    SamplingOptions opt;
    opt.top_k = top_k;
    opt.top_p = top_p;
    opt.temperature = top_k > 1 ? real(0.9) : real(1);
    opt.stop_tokens = {5};  // a stopped sequence stays in the batch
    auto run = [&](bool allow, bool graph, long long& used) {
        ops::set_cuda_enabled(true);
        Rng init(11);
        MiniGPT model(cfg, init);
        model.set_training(false);
        model.set_kv_device(KvDevice::Gpu);
        model.set_decode_graph(graph);
        model.set_greedy_min_logits(0);  // a small model: use the GPU's argmax anyway
        if (ties) {  // every logit equal: each step takes the general path, with the logits
            std::vector<Parameter*> ps;
            model.collect_parameters(ps);
            for (Parameter* p : ps) p->value.fill(real(0));
        }
        GreedySwitch sw(model, allow);
        Rng r(5);
        // 24 new tokens: past block_size (rope: the window slides; learned
        // positions: the cache is rebuilt by the general path).
        std::vector<std::vector<int>> out = generate_batch(sw, prompts, 24, opt, r);
        out.push_back(generate(sw, prompts[1], 24, opt, r));
        out.push_back({static_cast<int>(r.randint(1000000))});  // the same random numbers were drawn
        used = sw.used;
        return out;
    };
    long long u0 = 0, u1 = 0, u2 = 0;
    const auto ref = run(false, true, u0);
    const auto got = run(true, true, u1);
    const auto fused = run(true, false, u2);
    CHECK(u0 == 0 && u1 > 0 && u2 == u1);
    CHECK(got == ref);
    CHECK(fused == ref);
    const std::string what = std::string(top_k > 1 ? "top-k" : "greedy") + (top_p < real(1) ? "+top-p" : "") +
                             " on the GPU, " + (ties ? "all tied" : rope ? "rope" : "learned pos");
    std::printf("  %-34s %8lld steps, same tokens %s\n", what.c_str(), u1, got == ref && fused == ref ? "ok" : "FAIL");
}

#ifndef NN_REAL_DOUBLE
// Mixed precision on the GPU (cublasGemmEx with 16-bit operands) against the
// CPU's 16-bit path. Both sum the exact products of the same 16-bit values in
// float, so they differ only by the order of the sums (and the tensor cores'
// accumulation), not by the rounding of the operands.
double rel_l2(const std::vector<real>& a, const std::vector<real>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

void compare_half(Precision p, Rng& rng) {
    // The conversion kernels round like the CPU functions.
    {
        Tensor t({1001});
        rng.fill_uniform(t, -70000, 70000);  // fp16 overflows above 65520
        for (int i = 0; i < 100; ++i) t[static_cast<size_t>(i)] *= real(1e-6);  // fp16 subnormals
        HalfTensor host, dev;
        ops::set_cuda_enabled(true);
        host.assign(t, p, false);
        dev.assign(t, p, true);
        CHECK(dev.on_device());
        const Tensor a = host.expand(), b = dev.expand();
        int diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += !(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])));
        std::printf("  %-34s %8zu elems  %d differ %s\n", (std::string(precision_name(p)) + " rounding").c_str(),
                    a.size(), diff, diff ? "FAIL" : "ok");
        CHECK(diff == 0);
    }
    const int N = 300, I = 129, O = 513;
    Tensor x({N, I}), dy({N, O});
    rng.fill_uniform(x, -1, 1);
    rng.fill_uniform(dy, -1, 1);
    struct Out {
        std::vector<real> y, dx, dW, db;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        set_matmul_precision(p);
        Rng r(9);
        Linear lin(I, O, r);
        r.fill_uniform(lin.bias.value, -1, 1);
        r.fill_uniform(lin.weight.grad, -1, 1);  // accumulation
        Out o;
        Tensor y = lin.forward(x);
        if (gpu) CHECK(!y.on_host());
        o.y = to_vec(y);
        o.dx = to_vec(lin.backward(dy));
        o.dW = to_vec(lin.weight.grad);
        o.db = to_vec(lin.bias.grad);
        set_matmul_precision(Precision::fp32);
        return o;
    };
    const Out cpu = run(false);
    const long long calls0 = ops::cuda_gemm_calls();
    const Out gpu = run(true);
    CHECK(ops::cuda_gemm_calls() >= calls0 + 3);
    const Out again = run(true);
    CHECK(again.y == gpu.y && again.dx == gpu.dx && again.dW == gpu.dW);
    const double e[4] = {rel_l2(gpu.y, cpu.y), rel_l2(gpu.dx, cpu.dx), rel_l2(gpu.dW, cpu.dW), rel_l2(gpu.db, cpu.db)};
    std::printf("  %-34s relative L2 y %.1e dx %.1e dW %.1e db %.1e %s\n",
                (std::string("Linear ") + precision_name(p)).c_str(), e[0], e[1], e[2], e[3],
                (e[0] < 1e-5 && e[1] < 1e-5 && e[2] < 1e-5 && e[3] < 1e-5) ? "ok" : "FAIL");
    for (double v : e) CHECK(v < 1e-5);
}

// Generation with 16-bit weights (6.34). With a separate head every product
// of the model is a Linear layer, so the CPU's mixed-precision path rounds the
// same operands: the GPU steps must match it up to the order of the sums.
// Against float weights the logits move by the rounding only.
void compare_kv_half(Precision p) {
    GPTConfig cfg;
    cfg.vocab_size = 50;
    cfg.block_size = 12;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 32;
    cfg.rope = 1;
    const std::vector<std::vector<int>> prompts = {{3, 1, 4}, {1, 5, 9, 2, 6, 5, 3}, {8}};
    Rng rng(21);
    std::vector<std::vector<int>> feed(20);
    for (auto& f : feed)
        for (size_t s = 0; s < prompts.size(); ++s) f.push_back(rng.randint(cfg.vocab_size));
    struct Out {
        std::vector<real> logits;
        long long graph_launches = 0;
    };
    // cpu: the host KV cache with every Linear in format p (set_matmul_precision).
    enum class Mode { cpu_half, gpu_fp32, gpu_fused, gpu_graph };
    auto run = [&](Mode m, bool tied) {
        const bool gpu = m != Mode::cpu_half;
        ops::set_cuda_enabled(gpu);
        set_matmul_precision(gpu ? Precision::fp32 : p);
        cfg.tie_weights = tied ? 1 : 0;
        Rng init(11);
        MiniGPT model(cfg, init);
        model.set_training(false);
        model.set_kv_device(gpu ? KvDevice::Gpu : KvDevice::Cpu);
        model.set_decode_graph(m != Mode::gpu_fused);
        if (m == Mode::gpu_fused || m == Mode::gpu_graph) model.set_decode_precision(p);
        Out o;
        auto keep = [&](const Tensor& t) { o.logits.insert(o.logits.end(), t.data(), t.data() + t.size()); };
        for (const Tensor& t : model.begin_generation_batch(prompts)) keep(t);
        for (const auto& f : feed)
            for (const Tensor& t : model.continue_generation_batch(f)) keep(t);
        keep(model.begin_generation(prompts[1]));
        for (const auto& f : feed) keep(model.continue_generation(f[0]));
        o.graph_launches = model.decode_graph_launches();
        set_matmul_precision(Precision::fp32);
        return o;
    };
    for (bool tied : {false, true}) {
        const Out graph = run(Mode::gpu_graph, tied), fused = run(Mode::gpu_fused, tied);
        const Out fp32 = run(Mode::gpu_fp32, tied);
        CHECK(graph.graph_launches > 0);
        CHECK(fused.logits == graph.logits);  // the graph replays the same kernels
        CHECK(run(Mode::gpu_graph, tied).logits == graph.logits);
        const double moved = rel_l2(graph.logits, fp32.logits);
        CHECK(moved > 0 && moved < (p == Precision::bf16 ? 3e-2 : 4e-3));
        std::string line = std::string("kv steps ") + precision_name(p) + (tied ? ", tied" : ", own head");
        if (!tied) {
            const double e = rel_l2(graph.logits, run(Mode::cpu_half, tied).logits);
            CHECK(e < 1e-4);
            std::printf("  %-34s vs fp32 %.1e, vs CPU %s path %.1e, fused = graph %s\n", line.c_str(), moved,
                        precision_name(p), e, e < 1e-4 && moved < 3e-2 ? "ok" : "FAIL");
        } else {
            std::printf("  %-34s vs fp32 %.1e, fused = graph %s\n", line.c_str(), moved,
                        fused.logits == graph.logits ? "ok" : "FAIL");
        }
    }
}
#endif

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

// Attention forward/backward: GPU kernels vs CPU loops, odd sizes, with RoPE.
void compare_attention(bool rope, Rng& rng) {
    const int B = 2, T = 13, C = 24, NH = 3;
    Tensor x({B, T, C}), dy({B, T, C});
    rng.fill_uniform(x, -1, 1);
    rng.fill_uniform(dy, -1, 1);
    struct Out {
        std::vector<real> y, att, dx, grads;
        bool resident = false;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        Rng init(9);
        CausalSelfAttention attn(C, NH, init, "attn");
        attn.configure(0, rope);
        Out o;
        Tensor y = attn.forward(x);
        o.resident = !attn.attention().on_host();
        o.y = to_vec(y);
        o.att = to_vec(attn.attention());
        o.dx = to_vec(attn.backward(dy));
        for (Parameter* p : attn.parameters()) {
            const std::vector<real> g = to_vec(p->grad);
            o.grads.insert(o.grads.end(), g.begin(), g.end());
        }
        return o;
    };
    const Out cpu = run(false);
    const Out gpu = run(true);
    const Out again = run(true);
    CHECK(gpu.resident);
    CHECK(again.y == gpu.y && again.dx == gpu.dx && again.grads == gpu.grads);
    const std::string t = rope ? "attention rope " : "attention ";
    expect_close(t + "y", gpu.y, cpu.y, C);
    expect_close(t + "weights", gpu.att, cpu.att, C);
    expect_close(t + "dx", gpu.dx, cpu.dx, T * C);
    expect_close(t + "param grads", gpu.grads, cpu.grads, B * T * C);
}

// Embedding lookup and its gradient with repeated ids; softmax cross-entropy
// with some rows ignored (kIgnore).
void compare_embedding_loss(Rng& rng) {
    const int V = 11, D = 37, N = 50;
    std::vector<int> ids(N), targets(N);
    for (int k = 0; k < N; ++k) {
        ids[static_cast<size_t>(k)] = rng.randint(V);  // 50 ids out of 11: many repeats
        targets[static_cast<size_t>(k)] = rng.randint(V);
        // Every 7th row is masked out, as the answer-only loss of chat SFT does.
        if (k % 7 == 3) targets[static_cast<size_t>(k)] = SoftmaxCrossEntropy::kIgnore;
    }
    Tensor dy({5, 10, D}), logits({N, V});
    rng.fill_uniform(dy, -1, 1);
    rng.fill_uniform(logits, -4, 4);
    struct Out {
        std::vector<real> y, dW, probs, g;
        double loss = 0;
        bool resident = false;
    };
    auto run = [&](bool gpu) {
        ops::set_cuda_enabled(gpu);
        Rng init(4);
        Embedding emb(V, D, init, 1, "emb");
        init.fill_uniform(emb.weight.grad, -1, 1);  // existing gradient: accumulation
        Out o;
        Tensor y = emb.forward(ids, {5, 10});
        CHECK(y.dim(0) == 5 && y.dim(1) == 10 && y.dim(2) == D);
        o.y = to_vec(y);
        emb.backward(dy);
        o.resident = !emb.weight.grad.on_host();
        o.dW = to_vec(emb.weight.grad);
        SoftmaxCrossEntropy ce;
        o.loss = ce.forward(logits, targets);
        Tensor g = ce.backward();
        if (gpu) o.resident = o.resident && !ce.probs().on_host() && !g.on_host();
        o.probs = to_vec(ce.probs());
        o.g = to_vec(g);
        return o;
    };
    const Out cpu = run(false);
    const Out gpu = run(true);
    CHECK(gpu.resident);
    CHECK(gpu.y == cpu.y);    // a copy: exact
    CHECK(gpu.dW == cpu.dW);  // same additions in the same order: exact
    std::printf("  %-34s %8zu elems  exact %s\n", "embedding y, dW", cpu.y.size() + cpu.dW.size(),
                gpu.y == cpu.y && gpu.dW == cpu.dW ? "ok" : "FAIL");
    expect_close("softmax CE probs", gpu.probs, cpu.probs, 1);
    expect_close("softmax CE grad", gpu.g, cpu.g, 1);
    CHECK_NEAR(gpu.loss, cpu.loss, 10 * kRtol);
    // Out-of-range ids are rejected before anything is uploaded.
    ops::set_cuda_enabled(true);
    Rng init(4);
    Embedding emb(V, D, init, 1, "emb");
    bool threw = false;
    try {
        emb.forward({0, V}, {2});
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

// GPU dropout: every element is 0 or x / (1 - p), about 1 - p of them kept,
// backward uses the same mask, and a generator with the same seed repeats it.
void check_dropout(Rng& rng) {
    ops::set_cuda_enabled(true);
    const real p = real(0.3);
    Tensor x({64, 1000}), dy({64, 1000});
    rng.fill_uniform(x, real(0.5), real(1.5));  // no zeros, so a zero means "dropped"
    rng.fill_uniform(dy, real(0.5), real(1.5));
    auto run = [&](uint64_t seed, std::vector<real>& y, std::vector<real>& dx) {
        Rng r(seed);
        Dropout d(p);
        d.set_rng(&r);
        d.set_training(true);
        Tensor yt = d.forward(x);
        CHECK(!yt.on_host());
        Tensor dxt = d.backward(dy);
        y = to_vec(yt);
        dx = to_vec(dxt);
    };
    std::vector<real> y1, dx1, y2, dx2, y3, dx3;
    run(1, y1, dx1);
    run(1, y2, dx2);
    run(2, y3, dx3);
    CHECK(y1 == y2 && dx1 == dx2);
    CHECK(y1 != y3);
    size_t kept = 0, bad = 0;
    const real scale = real(1) / (real(1) - p);
    for (size_t i = 0; i < y1.size(); ++i) {
        const bool k = y1[i] != 0;
        kept += k;
        if (k != (dx1[i] != 0)) ++bad;  // backward: same mask
        if (k && std::fabs(y1[i] - x[i] * scale) > 1e-6 * std::fabs(y1[i])) ++bad;
        if (k && std::fabs(dx1[i] - dy[i] * scale) > 1e-6 * std::fabs(dx1[i])) ++bad;
    }
    const double frac = static_cast<double>(kept) / static_cast<double>(y1.size());
    std::printf("  %-34s %8zu elems  kept %.4f (expect 0.7000) %s\n", "dropout mask", y1.size(), frac,
                bad || std::fabs(frac - 0.7) > 0.01 ? "FAIL" : "ok");
    CHECK(bad == 0);
    CHECK(std::fabs(frac - 0.7) < 0.01);  // 64000 draws: sd 0.0018
}

// Several AdamW steps with gradient clipping: parameters stay on the GPU and
// end close to the CPU run; a second GPU run is bit-identical.
void compare_training(Rng& rng) {
    GPTConfig cfg;
    cfg.rope = 1;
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
        long long copies = 0;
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
            const long long d0 = ops::cuda_tensor_downloads(), u0 = ops::cuda_tensor_uploads();
            opt.zero_grad();
            Tensor logits = model.forward(xs, B, T);
            o.losses.push_back(ce.forward(logits, ys));
            model.backward(ce.backward());
            clip_grad_norm(params, real(0.5));
            opt.step();
            // After the first step (which uploads the initial weights) a
            // whole training step copies no tensor in either direction.
            if (gpu && s > 0) {
                o.copies += ops::cuda_tensor_downloads() - d0;
                o.copies += ops::cuda_tensor_uploads() - u0;
            }
        }
        // The weights (embedding table included) were updated on the GPU and
        // never copied back; the last step's activations stayed there too.
        if (gpu) {
            o.resident = !model.block(0).fc.weight.value.on_host() && !params[0]->value.on_host() &&
                         !params[0]->grad.on_host() && !ce.probs().on_host() &&
                         !model.block(0).attn.attention().on_host();
        }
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
    CHECK(gpu.copies == 0);
    std::printf("  %-34s %8lld copies %s\n", "tensor copies in steps 2-5", gpu.copies,
                gpu.copies ? "FAIL" : "ok");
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

// Training with dropout everywhere on the GPU: two runs from the same seed
// are bit-identical, and the loss goes down.
void compare_training_dropout(Rng& rng) {
    GPTConfig cfg;
    cfg.vocab_size = 30;
    cfg.block_size = 16;
    cfg.n_layer = 2;
    cfg.n_head = 2;
    cfg.n_embd = 32;
    cfg.dropout_permille = 100;
    const int B = 4, T = 16, steps = 8;
    std::vector<int> xs(static_cast<size_t>(B) * T), ys(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) {
        xs[i] = rng.randint(cfg.vocab_size);
        ys[i] = rng.randint(cfg.vocab_size);
    }
    auto run = [&]() {
        ops::set_cuda_enabled(true);
        Rng init(13), drop(17);
        MiniGPT model(cfg, init);
        model.set_dropout_rng(&drop);
        model.set_training(true);
        AdamW opt(model.parameters(), real(1e-2));
        SoftmaxCrossEntropy ce;
        std::vector<double> losses;
        for (int s = 0; s < steps; ++s) {
            opt.zero_grad();
            losses.push_back(ce.forward(model.forward(xs, B, T), ys));
            model.backward(ce.backward());
            opt.step();
        }
        return losses;
    };
    const std::vector<double> a = run(), b = run();
    CHECK(a == b);
    CHECK(a.back() < a.front());
    std::printf("  %-34s loss %.4f -> %.4f  %s\n", "dropout 0.1 training, 8 steps", a.front(), a.back(),
                a == b ? "reproducible" : "FAIL");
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

    std::printf("attention, embeddings, loss and dropout (step 3) vs CPU loops\n");
    compare_attention(false, rng);
    compare_attention(true, rng);
    compare_embedding_loss(rng);
    check_dropout(rng);

    std::printf("generation: KV cache on the GPU vs on the host\n");
    compare_kv_generation(false, rng);
    compare_kv_generation(true, rng);
    check_argmax_rows(rng);
    compare_greedy_generation(false);
    compare_greedy_generation(true);
    compare_greedy_generation(true, true);
    check_top_k_rows(rng);
    compare_greedy_generation(false, false, 40);
    compare_greedy_generation(true, false, 40);
    compare_greedy_generation(true, false, 5, real(0.9));
    compare_greedy_generation(true, true, 40);

#ifndef NN_REAL_DOUBLE
    std::printf("mixed precision: 16-bit products on the GPU vs the CPU\n");
    compare_half(Precision::bf16, rng);
    compare_half(Precision::fp16, rng);
    std::printf("generation with 16-bit weights on the GPU\n");
    compare_kv_half(Precision::bf16);
    compare_kv_half(Precision::fp16);
#endif

    std::printf("training: AdamW + clip_grad_norm on resident parameters\n");
    compare_training(rng);
    compare_training_dropout(rng);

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
        CausalSelfAttention attn(8, 2, r, "attn");
        attn.configure(0, true);
        Tensor xa({2, 5, 8});
        r.fill_uniform(xa, -1, 1);
        test::check_layer("CausalSelfAttention rope (cuda)", attn, xa, r);

        // The whole model with the loss: embeddings, attention, head and
        // softmax cross-entropy all on the GPU.
        for (int rope = 0; rope <= 1; ++rope) {
            GPTConfig c;
            c.vocab_size = 9;
            c.block_size = 6;
            c.n_layer = 2;
            c.n_head = 2;
            c.n_embd = 8;
            c.rope = rope;
            c.tie_weights = rope;  // the second model also covers tying
            MiniGPT model(c, r);
            const int B = 2, T = 5;
            const std::vector<int> xs = {1, 2, 3, 4, 5, 8, 7, 6, 0, 0};
            const std::vector<int> ys = {2, 3, 4, 5, 6, 7, 6, 0, 0, 1};
            SoftmaxCrossEntropy ce;
            auto f = [&]() { return static_cast<double>(ce.forward(model.forward(xs, B, T), ys)); };
            model.zero_grad();
            f();
            CHECK(!ce.probs().on_host());  // the loss ran on the GPU
            model.backward(ce.backward());
            const std::string tag = rope ? "MiniGPT rope tied (cuda) " : "MiniGPT (cuda) ";
            for (Parameter* p : model.parameters()) {
                Tensor g = p->grad;
                test::check_grad(tag + p->name, p->value, g, f);
            }
        }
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
