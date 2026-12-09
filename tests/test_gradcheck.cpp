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

int main() {
    Rng rng(1234);
    TestLayers(rng);
    TestLosses(rng);
    TestLanguageModels(rng);
    TestTransformer(rng);
    return test::finish("test_gradcheck");
}
