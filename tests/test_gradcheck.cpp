// Gradient checks: every backward() must match numerical differentiation.
// Built against nn_f64 (NN_REAL_DOUBLE).

#include <memory>
#include <vector>

#include "nn/layers/activations.h"
#include "nn/layers/embedding.h"
#include "nn/models/char_mlp.h"
#include "nn/layers/layernorm.h"
#include "nn/layers/attention.h"
#include "nn/layers/transformer_block.h"
#include "nn/models/minigpt.h"
#include "nn/layers/linear.h"
#include "nn/layers/sequential.h"
#include "nn/loss.h"
#include "nn/models/mlp.h"
#include "test_util.h"

using namespace nn;

static Tensor RandomTensor(std::vector<int> shape, Rng& rng, real scale = 1) {
    Tensor t(std::move(shape));
    rng.fill_uniform(t, -scale, scale);
    return t;
}

static void TestLayers(Rng& rng) {
    std::printf("[layers]\n");
    {
        Linear l(5, 4, rng, true, "lin");
        test::check_layer("Linear", l, RandomTensor({3, 5}, rng), rng);
    }
    {
        Linear l(4, 3, rng, false, "nobias");
        test::check_layer("Linear(no bias) 3D", l, RandomTensor({2, 3, 4}, rng), rng);
    }
    {
        Sigmoid a;
        test::check_layer("Sigmoid", a, RandomTensor({4, 6}, rng, 3), rng);
    }
    {
        Tanh a;
        test::check_layer("Tanh", a, RandomTensor({4, 6}, rng, 3), rng);
    }
    {
        ReLU a;
        test::check_layer("ReLU", a, RandomTensor({4, 6}, rng, 3), rng);
    }
    {
        GELU a;
        test::check_layer("GELU", a, RandomTensor({4, 6}, rng, 3), rng);
    }
    {
        auto mlp = make_mlp({4, 6, 5, 3}, "tanh", "sigmoid", rng);
        test::check_layer("MLP 4-6-5-3", *mlp, RandomTensor({5, 4}, rng), rng);
    }
}

static void TestLosses(Rng& rng) {
    std::printf("[losses]\n");
    {
        Tensor pred = RandomTensor({4, 3}, rng), target = RandomTensor({4, 3}, rng);
        MSELoss mse;
        mse.forward(pred, target);
        Tensor g = mse.backward();
        test::check_grad("MSELoss", pred, g, [&]() { return static_cast<double>(mse.forward(pred, target)); });
    }
    {
        Tensor logits = RandomTensor({5, 7}, rng, 2);
        std::vector<int> t = {0, 3, 6, 2, 2};
        SoftmaxCrossEntropy ce;
        ce.forward(logits, t);
        Tensor g = ce.backward();
        test::check_grad("SoftmaxCrossEntropy", logits, g,
                         [&]() { return static_cast<double>(ce.forward(logits, t)); });
        // probabilities must sum to one
        ce.forward(logits, t);
        for (int r = 0; r < 5; ++r) {
            double s = 0;
            for (int c = 0; c < 7; ++c) s += ce.probs().at(r, c);
            CHECK_NEAR(s, 1.0, 1e-9);
        }
    }
    {
        // Ignored rows (chat loss mask): the loss averages the other rows only,
        // and equals the plain loss on those rows alone.
        Tensor logits = RandomTensor({5, 7}, rng, 2);
        const int I = SoftmaxCrossEntropy::kIgnore;
        std::vector<int> t = {I, 3, I, 2, 6};
        SoftmaxCrossEntropy ce;
        const double masked = ce.forward(logits, t);
        CHECK(ce.counted() == 3);
        Tensor g = ce.backward();
        test::check_grad("SoftmaxCrossEntropy ignore", logits, g,
                         [&]() { return static_cast<double>(ce.forward(logits, t)); });
        for (int c = 0; c < 7; ++c) CHECK(g.at(0, c) == 0.0 && g.at(2, c) == 0.0);
        Tensor kept({3, 7});
        const int rows[3] = {1, 3, 4};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 7; ++c) kept.at(r, c) = logits.at(rows[r], c);
        SoftmaxCrossEntropy plain;
        CHECK_NEAR(masked, static_cast<double>(plain.forward(kept, {3, 2, 6})), 1e-12);
        // All rows ignored: zero loss and zero gradient, no division by zero.
        CHECK(ce.forward(logits, {I, I, I, I, I}) == 0.0);
        Tensor z = ce.backward();
        for (size_t i = 0; i < z.size(); ++i) CHECK(z[i] == 0.0);
    }
    {
        // DPO: 2 pairs = 4 sequences of 3 rows; answer rows only. The loss
        // equals the formula from sequence log-probabilities, and its gradient
        // matches finite differences; prompt rows get zero gradient.
        const int I = SoftmaxCrossEntropy::kIgnore;
        Tensor logits = RandomTensor({12, 5}, rng, 2);
        std::vector<int> t = {I, 1, 4, I, I, 2, I, 0, 3, I, 2, 2};
        const std::vector<double> ref = {-3.1, -2.4, -4.0, -1.7};
        const real beta = real(0.7);
        DpoLoss dpo;
        const double l = dpo.forward(logits, t, 3, ref, beta);
        const std::vector<double> s = sequence_logprobs(logits, t, 3);
        double want = 0, right = 0;
        for (int i = 0; i < 2; ++i) {
            const double z = 0.7 * ((s[i] - ref[i]) - (s[2 + i] - ref[2 + i]));
            want += std::log(1 + std::exp(-z)) / 2;
            right += z > 0 ? 0.5 : 0.0;
        }
        CHECK_NEAR(l, want, 1e-12);
        CHECK_NEAR(dpo.accuracy(), right, 1e-12);
        // sequence_logprobs = minus the summed cross-entropy of those rows
        SoftmaxCrossEntropy ce;
        const std::vector<int> t0 = {I, 1, 4, I, I, I, I, I, I, I, I, I};
        CHECK_NEAR(s[0], -2.0 * ce.forward(logits, t0), 1e-9);
        Tensor g = dpo.backward();
        test::check_grad("DpoLoss", logits, g,
                         [&]() { return static_cast<double>(dpo.forward(logits, t, 3, ref, beta)); });
        for (int c = 0; c < 5; ++c) CHECK(g.at(0, c) == 0.0 && g.at(3, c) == 0.0 && g.at(10, c) != 0.0);
    }
    {
        // End to end: MLP + cross-entropy, gradient w.r.t. all parameters
        auto mlp = make_mlp({3, 8, 4}, "relu", "none", rng);
        Tensor x = RandomTensor({6, 3}, rng);
        std::vector<int> t = {0, 1, 2, 3, 1, 0};
        SoftmaxCrossEntropy ce;
        auto f = [&]() { return static_cast<double>(ce.forward(mlp->forward(x), t)); };
        mlp->zero_grad();
        f();
        mlp->backward(ce.backward());
        for (Parameter* p : mlp->parameters()) {
            Tensor g = p->grad;
            test::check_grad("MLP+CE " + p->name, p->value, g, f);
        }
    }
}

static void TestLanguageModels(Rng& rng) {
    std::printf("[language models]\n");
    {
        Embedding emb(6, 4, rng, 1, "emb");
        std::vector<int> ids = {1, 5, 1, 0, 3, 3};
        Tensor w = RandomTensor({2, 3, 4}, rng);
        auto f = [&]() {
            Tensor y = emb.forward(ids, {2, 3});
            double s = 0;
            for (size_t i = 0; i < y.size(); ++i) s += static_cast<double>(y[i]) * w[i];
            return s;
        };
        emb.zero_grad();
        emb.forward(ids, {2, 3});
        emb.backward(w);
        Tensor g = emb.weight.grad;
        test::check_grad("Embedding (repeated ids)", emb.weight.value, g, f);
    }
    {
        CharMLPConfig c;
        c.vocab_size = 7;
        c.context = 3;
        c.embd = 4;
        c.hidden = 10;
        CharMLP model(c, rng);
        std::vector<int> x = {0, 1, 2, 6, 6, 5, 3, 0, 1, 2, 2, 2};
        std::vector<int> y = {3, 0, 4, 1};
        SoftmaxCrossEntropy ce;
        auto f = [&]() { return static_cast<double>(ce.forward(model.forward(x, 4), y)); };
        model.zero_grad();
        f();
        model.backward(ce.backward());
        for (Parameter* p : model.parameters()) {
            Tensor g = p->grad;
            test::check_grad("CharMLP+CE " + p->name, p->value, g, f);
        }
    }
}

static void TestTransformer(Rng& rng) {
    std::printf("[transformer]\n");
    {
        LayerNorm ln(6, "ln");
        rng.fill_uniform(ln.gamma.value, real(0.5), real(1.5));
        rng.fill_uniform(ln.beta.value, -1, 1);
        test::check_layer("LayerNorm", ln, RandomTensor({4, 6}, rng, 2), rng);
    }
    {
        CausalSelfAttention attn(8, 2, rng, "attn");
        test::check_layer("CausalSelfAttention", attn, RandomTensor({2, 5, 8}, rng), rng);
    }
    {
        TransformerBlock blk(8, 2, rng, "blk");
        test::check_layer("TransformerBlock", blk, RandomTensor({2, 4, 8}, rng), rng);
    }
    {
        GPTConfig c;
        c.vocab_size = 9;
        c.block_size = 6;
        c.n_layer = 2;
        c.n_head = 2;
        c.n_embd = 8;
        MiniGPT model(c, rng);
        const int B = 2, T = 5;
        std::vector<int> x = {1, 2, 3, 4, 5, 8, 7, 6, 0, 0};
        std::vector<int> y = {2, 3, 4, 5, 6, 7, 6, 0, 0, 1};
        SoftmaxCrossEntropy ce;
        auto f = [&]() { return static_cast<double>(ce.forward(model.forward(x, B, T), y)); };
        model.zero_grad();
        f();
        model.backward(ce.backward());
        for (Parameter* p : model.parameters()) {
            Tensor g = p->grad;
            test::check_grad("MiniGPT+CE " + p->name, p->value, g, f);
        }
    }
}

// Weight tying: wte is used twice (input lookup and output projection), so
// its gradient is the sum of both paths.
static void TestTiedGPT(Rng& rng) {
    std::printf("[gpt with weight tying]\n");
    GPTConfig c;
    c.vocab_size = 9;
    c.block_size = 6;
    c.n_layer = 1;
    c.n_head = 2;
    c.n_embd = 8;
    c.tie_weights = 1;
    MiniGPT model(c, rng);
    bool has_head = false;
    for (Parameter* p : model.parameters()) has_head = has_head || p->name.find("lm_head") == 0;
    CHECK(!has_head);  // no separate output matrix
    const int B = 2, T = 4;
    std::vector<int> x = {1, 2, 3, 4, 8, 7, 6, 0};
    std::vector<int> y = {2, 3, 4, 5, 7, 6, 0, 1};
    SoftmaxCrossEntropy ce;
    auto f = [&]() { return static_cast<double>(ce.forward(model.forward(x, B, T), y)); };
    model.zero_grad();
    f();
    model.backward(ce.backward());
    for (Parameter* p : model.parameters()) {
        Tensor g = p->grad;
        test::check_grad("TiedGPT+CE " + p->name, p->value, g, f);
    }
}

// Gradient accumulation: one batch of 4 sequences must give the same
// gradient as two batches of 2 whose loss gradients are scaled by 1/2.
static void TestGradAccumulation(Rng& rng) {
    std::printf("[gradient accumulation]\n");
    GPTConfig c;
    c.vocab_size = 7;
    c.block_size = 5;
    c.n_layer = 1;
    c.n_head = 1;
    c.n_embd = 6;
    MiniGPT model(c, rng);
    const int T = 3;
    std::vector<int> x = {1, 2, 3, 4, 5, 6, 0, 1, 2, 6, 5, 4};
    std::vector<int> y = {2, 3, 4, 5, 6, 0, 1, 2, 3, 5, 4, 3};
    SoftmaxCrossEntropy ce;

    model.zero_grad();
    ce.forward(model.forward(x, 4, T), y);
    model.backward(ce.backward());
    std::vector<Tensor> full;
    for (Parameter* p : model.parameters()) full.push_back(p->grad);

    model.zero_grad();
    for (int half = 0; half < 2; ++half) {
        std::vector<int> xs(x.begin() + half * 2 * T, x.begin() + (half + 1) * 2 * T);
        std::vector<int> ys(y.begin() + half * 2 * T, y.begin() + (half + 1) * 2 * T);
        ce.forward(model.forward(xs, 2, T), ys);
        Tensor d = ce.backward();
        for (size_t i = 0; i < d.size(); ++i) d[i] *= real(0.5);
        model.backward(d);
    }
    double worst = 0;
    std::vector<Parameter*> ps = model.parameters();
    for (size_t k = 0; k < ps.size(); ++k)
        for (size_t i = 0; i < ps[k]->grad.size(); ++i)
            worst = std::fmax(worst, std::fabs(ps[k]->grad[i] - full[k][i]));
    std::printf("  max |g(4) - g(2+2)| = %.3g\n", worst);
    CHECK(worst < 1e-12);
}

// Dropout and RoPE. Dropout draws a new mask on every forward pass, so the
// finite-difference function f() restores the mask RNG before each forward:
// all evaluations then use the same mask, and the analytic gradient (taken
// with that mask) must match.
static void TestDropoutRope(Rng& rng) {
    std::printf("[dropout / rope]\n");
    Rng mask_rng(77);
    const Rng mask_start = mask_rng;
    {
        Dropout d(real(0.3));
        d.set_rng(&mask_rng);
        Tensor x = RandomTensor({3, 5}, rng);
        Tensor w = RandomTensor({3, 5}, rng);
        auto f = [&]() {
            mask_rng = mask_start;
            Tensor y = d.forward(x);
            double s = 0;
            for (size_t i = 0; i < y.size(); ++i) s += static_cast<double>(y[i]) * w[i];
            return s;
        };
        f();
        Tensor dx = d.backward(w);
        test::check_grad("Dropout(0.3) dx", x, dx, f);
        d.set_training(false);
        Tensor y = d.forward(x);
        double diff = 0;
        for (size_t i = 0; i < y.size(); ++i) diff += std::fabs(y[i] - x[i]);
        CHECK(diff == 0.0);  // evaluation mode: identity
    }
    {
        CausalSelfAttention attn(8, 2, rng, "rope_attn");
        attn.configure(real(0), true);
        test::check_layer("Attention+RoPE", attn, RandomTensor({2, 5, 8}, rng), rng);
    }
    {
        GPTConfig c;
        c.vocab_size = 9;
        c.block_size = 6;
        c.n_layer = 2;
        c.n_head = 2;
        c.n_embd = 8;
        c.dropout_permille = 200;
        c.rope = 1;
        c.tie_weights = 1;
        MiniGPT model(c, rng);
        model.set_dropout_rng(&mask_rng);
        const int B = 2, T = 5;
        std::vector<int> x = {1, 2, 3, 4, 5, 8, 7, 6, 0, 0};
        std::vector<int> y = {2, 3, 4, 5, 6, 7, 6, 0, 0, 1};
        SoftmaxCrossEntropy ce;
        auto f = [&]() {
            mask_rng = mask_start;
            return static_cast<double>(ce.forward(model.forward(x, B, T), y));
        };
        model.zero_grad();
        f();
        model.backward(ce.backward());
        for (Parameter* p : model.parameters()) {
            Tensor g = p->grad;
            test::check_grad("GPT(dropout,rope,tied) " + p->name, p->value, g, f);
        }
    }
}

int main() {
    Rng rng(1234);
    TestLayers(rng);
    TestLosses(rng);
    TestLanguageModels(rng);
    TestTransformer(rng);
    TestTiedGPT(rng);
    TestGradAccumulation(rng);
    TestDropoutRope(rng);
    return test::finish("test_gradcheck");
}
