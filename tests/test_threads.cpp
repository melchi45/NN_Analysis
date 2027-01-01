// Every parallel loop of the library, on data large enough that it really runs on
// several threads (the other tests mostly stay below the limits of the loops):
//
// - the results are the same bits with one thread and with four;
// - built with NN_SANITIZE_THREAD (docs/07_ci.md, 7.1), ThreadSanitizer watches
//   the loops for data races. A new parallel loop needs a case here.

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "nn/data/byte_bpe.h"
#include "nn/layers/activations.h"
#include "nn/layers/attention.h"
#include "nn/layers/embedding.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/linear.h"
#include "nn/loss.h"
#include "nn/models/language_model.h"
#include "nn/models/minigpt.h"
#include "nn/optim.h"
#include "nn/precision.h"
#include "nn/random.h"
#include "test_util.h"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace nn;

namespace {

// FNV-1a over the bytes of all results of a case
struct Sum {
    uint64_t h = 14695981039346656037ull;
    void bytes(const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    }
    void add(const Tensor& t) { bytes(t.data(), t.size() * sizeof(real)); }
    void add(const std::vector<int>& v) { bytes(v.data(), v.size() * sizeof(int)); }
    void add(double v) { bytes(&v, sizeof v); }
    void grads(Module& m) {
        for (Parameter* p : m.parameters()) add(p->grad);
    }
};

Tensor random(std::vector<int> shape, int seed) {
    Tensor t(std::move(shape));
    Rng rng(static_cast<uint64_t>(seed));
    rng.fill_normal(t, real(1));
    return t;
}

void Tensors(Sum& s) {
    Tensor a({600, 500}, real(0.5));
    const Tensor b = random({600, 500}, 1);
    Tensor c = b;  // a copy
    c.scale_(real(1.5));
    c.add_(a);
    s.add(c);
}

// Products with many rows (packed) and with few, in the three formats
void Products(Sum& s) {
    for (const Precision p : {Precision::fp32, Precision::bf16, Precision::fp16}) {
        set_matmul_precision(p);
        for (const int rows : {300, 3}) {
            Rng rng(2);
            Linear fc(700, 400, rng);
            s.add(fc.forward(random({rows, 700}, 3)));
            s.add(fc.backward(random({rows, 400}, 4)));
            s.grads(fc);
        }
    }
    set_matmul_precision(Precision::fp32);
}

void Halves(Sum& s) {
    const Tensor x = random({200000}, 5);
    for (const Precision p : {Precision::bf16, Precision::fp16}) {
        std::vector<uint16_t> h(x.size());
        to_half(h.data(), x.data(), x.size(), p);
        Tensor y({200000}), z = x;
        from_half(y.data(), h.data(), h.size(), p);
        round_to(z.data(), z.size(), p);
        s.add(y);
        s.add(z);
    }
}

void Losses(Sum& s) {
    const int rows = 512, classes = 400, T = 64;
    const Tensor logits = random({rows, classes}, 6);
    std::vector<int> targets;
    for (int i = 0; i < rows; ++i) targets.push_back(i % 9 ? i * 7 % classes : SoftmaxCrossEntropy::kIgnore);
    SoftmaxCrossEntropy ce;
    ce.forward(logits, targets);  // its loss is a sum over the threads: the last bits depend on their number
    s.add(ce.probs());
    s.add(ce.backward());
    const std::vector<double> ref = sequence_logprobs(logits, targets, T);
    DpoLoss dpo;
    s.add(static_cast<double>(dpo.forward(logits, targets, T, ref, real(0.1))));
    s.add(dpo.backward());
}

void Optimizers(Sum& s) {
    Parameter p("p", {300, 400});
    p.value = random({300, 400}, 7);
    SGD sgd({&p}, real(0.1), real(0.9));
    AdamW adam({&p}, real(0.01));
    for (int i = 0; i < 3; ++i) {
        p.grad = random({300, 400}, 8 + i);
        s.add(static_cast<double>(clip_grad_norm({&p}, real(1))));
        sgd.step();
        adam.step();
    }
    LossScaler(4).unscale({&p});
    s.add(p.grad);
    s.add(p.value);
}

void Layers(Sum& s) {
    const Tensor x = random({400, 300}, 11), dy = random({400, 300}, 12);
    GELU gelu;
    s.add(gelu.forward(x));
    s.add(gelu.backward(dy));
    LayerNorm ln(300);
    s.add(ln.forward(x));
    s.add(ln.backward(dy));
    s.grads(ln);
    Rng rng(13);
    Embedding emb(50, 300, rng);
    std::vector<int> ids;
    for (int i = 0; i < 400; ++i) ids.push_back(i * i % 50);  // the same row many times
    s.add(emb.forward(ids, {400}));
    emb.backward(dy);
    s.grads(emb);
}

// Many small heads (one task each) and one large one (the product is divided)
void Attention(Sum& s) {
    for (const bool large : {false, true}) {
        const int B = large ? 1 : 4, T = large ? 160 : 64, C = 64, heads = large ? 1 : 4;
        Rng rng(14);
        CausalSelfAttention att(C, heads, rng);
        att.configure(real(0), true);
        s.add(att.forward(random({B, T, C}, 15)));
        s.add(att.backward(random({B, T, C}, 16)));
        s.grads(att);
    }
}

// A training step, then several prompts at once with the KV cache
void Gpt(Sum& s) {
    GPTConfig c;
    c.vocab_size = 9000;
    c.block_size = 48;
    c.n_layer = 2;
    c.n_head = 4;
    c.n_embd = 64;
    c.rope = 1;
    c.dropout_permille = 100;
    Rng rng(17), drop(18);
    MiniGPT model(c, rng);
    model.set_dropout_rng(&drop);
    std::vector<int> ids, next;
    for (int i = 0; i < 2 * 32; ++i) {
        ids.push_back(i * 37 % c.vocab_size);
        next.push_back((i + 1) * 37 % c.vocab_size);
    }
    SoftmaxCrossEntropy ce;
    ce.forward(model.forward(ids, 2, 32), next);
    model.backward(ce.backward());
    s.grads(model);
    model.set_training(false);
    std::vector<std::vector<int>> prompts;
    for (int i = 0; i < 8; ++i) prompts.push_back(std::vector<int>(ids.begin() + i, ids.begin() + 20 + 3 * i));
    SamplingOptions so;
    so.top_k = 40;
    Rng sample(19);
    for (const std::vector<int>& out : generate_batch(model, prompts, 12, so, sample)) s.add(out);
}

// Texts of more than 4 MB are divided among the threads
void BytePairs(Sum& s) {
    std::string text;
    for (int i = 0; text.size() < (size_t(1) << 22) + 1000; ++i) text += "word" + std::to_string(i % 997) + (i % 13 ? " " : ".\n");
    const ByteBpeTokenizer t = ByteBpeTokenizer::train(text, 300);
    s.add(t.encode(text));
}

uint64_t run(const std::function<void(Sum&)>& f, int threads) {
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
    Sum s;
    f(s);
    return s.h;
}

}  // namespace

int main() {
    const std::pair<const char*, std::function<void(Sum&)>> cases[] = {
        {"tensors", Tensors}, {"products", Products}, {"16-bit numbers", Halves}, {"losses", Losses},
        {"optimizers", Optimizers}, {"layers", Layers}, {"attention", Attention}, {"gpt", Gpt}, {"byte pairs", BytePairs}};
    for (const auto& c : cases) {
        const uint64_t four = run(c.second, 4), one = run(c.second, 1);
        std::printf("  %-15s %016llx %s\n", c.first, static_cast<unsigned long long>(four), four == one ? "same with 1 and 4 threads" : "DIFFERENT with 1 and 4 threads");
        CHECK(four == one);
    }
    return test::finish("test_threads");
}
