// Performance benchmark: linear-layer GFLOP/s and GPT training-step speed.
// Writes a JSON array that CI can store as an artifact or feed to a
// benchmark tracker:  [{"name": ..., "unit": ..., "value": ...}, ...]
//
//   nn_bench [--quick] [--large] [--json bench.json]
//
// --large adds GPT-2-sized linear layers and a larger GPT step (C=384), where
// the CUDA backend (-DNN_USE_CUDA=ON) pays off. Compare with NN_CUDA=0.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "nn/args.h"
#include "nn/precision.h"
#include "nn/layers/linear.h"
#include "nn/loss.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"

using namespace nn;

namespace {

struct Result {
    std::string name, unit;
    double value;
};

double Seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// Repeat fn until at least min_secs elapsed; returns seconds per call.
// GPU work is asynchronous: the clock is read only after it has finished.
template <class F>
double TimeIt(F fn, double min_secs) {
    fn();  // warm up
    ops::cuda_synchronize();
    int iters = 0;
    const auto t0 = std::chrono::steady_clock::now();
    double el = 0;
    do {
        fn();
        ++iters;
        ops::cuda_synchronize();
        el = Seconds(t0, std::chrono::steady_clock::now());
    } while (el < min_secs);
    return el / iters;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    const bool quick = args.has("quick");
    const double min_secs = quick ? 0.2 : 1.0;
    std::vector<Result> results;
    Rng rng(1);

    const bool large = args.has("large");
    std::printf("threads: %d\n", ops::num_threads());
    std::printf("backend: %s\n", ops::backend_info().c_str());
    // --precision bf16 | fp16: every Linear product below in that format.
    set_matmul_precision(parse_precision(args.str("precision", "fp32")));
    std::printf("precision: %s\n", precision_name(matmul_precision()));

    // 1) Linear layer forward / backward
    std::vector<std::vector<int>> sizes = {{256, 256, 256}, {1024, 256, 1024}, {1024, 512, 512}};
    if (large) {
        // GPT-2 small (C=768) with 8 sequences of 1024 tokens: attention
        // projection and the first MLP layer.
        sizes.push_back({8192, 768, 768});
        sizes.push_back({8192, 768, 3072});
    }
    for (const auto& s : sizes) {
        const int N = s[0], I = s[1], O = s[2];
        Linear lin(I, O, rng);
        Tensor x({N, I});
        rng.fill_uniform(x, -1, 1);
        Tensor y = lin.forward(x);
        Tensor dy(y.shape());
        rng.fill_uniform(dy, -1, 1);
        const double flops = 2.0 * N * I * O;
        const double tf = TimeIt([&]() { lin.forward(x); }, min_secs);
        const double tb = TimeIt([&]() { lin.backward(dy); }, min_secs);
        std::ostringstream name;
        name << "linear " << N << "x" << I << "x" << O;
        results.push_back({name.str() + " forward", "GFLOP/s", flops / tf * 1e-9});
        results.push_back({name.str() + " backward", "GFLOP/s", 2 * flops / tb * 1e-9});
        std::printf("%-28s forward %7.2f GFLOP/s   backward %7.2f GFLOP/s\n", name.str().c_str(),
                    flops / tf * 1e-9, 2 * flops / tb * 1e-9);
    }

    // 2) GPT training step (forward + backward + AdamW)
    GPTConfig cfg;
    cfg.vocab_size = 64;
    cfg.block_size = 64;
    cfg.n_layer = quick ? 2 : 4;
    cfg.n_head = 4;
    cfg.n_embd = quick ? 64 : 128;
    const int B = quick ? 4 : 8, T = cfg.block_size;
    MiniGPT model(cfg, rng);
    AdamW opt(model.parameters(), real(1e-3));
    SoftmaxCrossEntropy ce;
    std::vector<int> xs(static_cast<size_t>(B) * T), ys(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) {
        xs[i] = rng.randint(cfg.vocab_size);
        ys[i] = rng.randint(cfg.vocab_size);
    }
    const double step = TimeIt([&]() {
        opt.zero_grad();
        ce.forward(model.forward(xs, B, T), ys);
        model.backward(ce.backward());
        opt.step();
    }, min_secs);
    const double gen = TimeIt([&]() { model.next_token_logits(std::vector<int>(T, 1)); }, min_secs);
    std::ostringstream gname;
    gname << "gpt L" << cfg.n_layer << " C" << cfg.n_embd << " T" << T << " B" << B;
    results.push_back({gname.str() + " train step", "ms", step * 1e3});
    results.push_back({gname.str() + " train throughput", "tokens/s", B * T / step});
    results.push_back({gname.str() + " next-token latency", "ms", gen * 1e3});
    std::printf("%s (%zu params): train step %.1f ms, %.0f tokens/s, next-token %.2f ms\n",
                gname.str().c_str(), model.num_parameters(), step * 1e3, B * T / step, gen * 1e3);

    if (large) {
        // A larger GPT step: L4 C384 T128 B16 (2048 tokens, about 7M parameters).
        GPTConfig big;
        big.vocab_size = 256;
        big.block_size = 128;
        big.n_layer = 4;
        big.n_head = 6;
        big.n_embd = 384;
        const int BB = 16, BT = big.block_size;
        MiniGPT bm(big, rng);
        AdamW bopt(bm.parameters(), real(1e-3));
        std::vector<int> bx(static_cast<size_t>(BB) * BT), by(bx.size());
        for (size_t i = 0; i < bx.size(); ++i) {
            bx[i] = rng.randint(big.vocab_size);
            by[i] = rng.randint(big.vocab_size);
        }
        const double bstep = TimeIt([&]() {
            bopt.zero_grad();
            ce.forward(bm.forward(bx, BB, BT), by);
            bm.backward(ce.backward());
            bopt.step();
        }, min_secs);
        std::ostringstream bname;
        bname << "gpt L" << big.n_layer << " C" << big.n_embd << " T" << BT << " B" << BB;
        results.push_back({bname.str() + " train step", "ms", bstep * 1e3});
        results.push_back({bname.str() + " train throughput", "tokens/s", BB * BT / bstep});
        std::printf("%s (%zu params): train step %.1f ms, %.0f tokens/s\n", bname.str().c_str(),
                    bm.num_parameters(), bstep * 1e3, BB * BT / bstep);
    }

    // 3) Text generation: fill one context window (T tokens from a 1-token
    //    prompt), with and without the KV cache.
    SamplingOptions so;
    so.top_k = 1;  // greedy: no randomness in the timing
    auto gen_time = [&](bool cache) {
        so.use_cache = cache;
        return TimeIt([&]() {
            Rng r(3);
            generate(model, {1}, T - 1, so, r);
        }, min_secs);
    };
    const double g_full = gen_time(false), g_kv = gen_time(true);
    results.push_back({gname.str() + " generate (recompute)", "tokens/s", (T - 1) / g_full});
    results.push_back({gname.str() + " generate (KV cache)", "tokens/s", (T - 1) / g_kv});
    std::printf("generate %d tokens: recompute %.0f tokens/s, KV cache %.0f tokens/s (%.1fx)\n", T - 1,
                (T - 1) / g_full, (T - 1) / g_kv, g_full / g_kv);

    // 4) Batched generation: 8 prompts, one after another vs. as one batch
    //    (both with the KV cache).
    const int NP = 8;
    std::vector<std::vector<int>> prompts(NP, std::vector<int>(1, 1));
    so.use_cache = true;
    const double g_seq = TimeIt([&]() {
        for (auto& p : prompts) {
            Rng r(3);
            generate(model, p, T - 1, so, r);
        }
    }, min_secs);
    const double g_bat = TimeIt([&]() {
        Rng r(3);
        generate_batch(model, prompts, T - 1, so, r);
    }, min_secs);
    results.push_back({gname.str() + " generate 8 prompts (one by one)", "tokens/s", NP * (T - 1) / g_seq});
    results.push_back({gname.str() + " generate 8 prompts (batched)", "tokens/s", NP * (T - 1) / g_bat});
    std::printf("generate %d prompts x %d tokens: one by one %.0f tokens/s, batched %.0f tokens/s (%.1fx)\n",
                NP, T - 1, NP * (T - 1) / g_seq, NP * (T - 1) / g_bat, g_seq / g_bat);

    // 5) Prefill: 8 prompts of different lengths (T/4 to T/2 tokens), one
    //    after another vs. packed into one pass (begin_generation_batch).
    std::vector<std::vector<int>> long_prompts;
    long long prompt_tokens = 0;
    for (int i = 0; i < NP; ++i) {
        std::vector<int> p(static_cast<size_t>(T / 4 + i * (T / 4) / (NP - 1)));
        for (size_t t = 0; t < p.size(); ++t) p[t] = static_cast<int>((t * 7 + static_cast<size_t>(i)) % cfg.vocab_size);
        prompt_tokens += static_cast<long long>(p.size());
        long_prompts.push_back(p);
    }
    const double p_seq = TimeIt([&]() {
        for (auto& p : long_prompts) model.begin_generation(p);
    }, min_secs);
    const double p_bat = TimeIt([&]() { model.begin_generation_batch(long_prompts); }, min_secs);
    results.push_back({gname.str() + " prefill 8 prompts (one by one)", "tokens/s", prompt_tokens / p_seq});
    results.push_back({gname.str() + " prefill 8 prompts (batched)", "tokens/s", prompt_tokens / p_bat});
    std::printf("prefill %d prompts (%lld tokens): one by one %.0f tokens/s, batched %.0f tokens/s (%.1fx)\n", NP,
                prompt_tokens, prompt_tokens / p_seq, prompt_tokens / p_bat, p_seq / p_bat);

    const std::string json_path = args.str("json", "bench.json");
    std::ofstream js(json_path);
    js << "[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        js << "  {\"name\": \"" << results[i].name << "\", \"unit\": \"" << results[i].unit
           << "\", \"value\": " << results[i].value << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "]\n";
    std::printf("wrote %s\n", json_path.c_str());
    return 0;
}
