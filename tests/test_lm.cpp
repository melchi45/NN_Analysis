// Tokenizer, text batching, checkpoint round trip and generation.

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "nn/data/text_dataset.h"
#include "nn/data/tokenizer.h"
#include "nn/loss.h"
#include "nn/models/char_mlp.h"
#include "nn/models/language_model.h"
#include "nn/models/minigpt.h"
#include "nn/train_state.h"
#include "test_util.h"

using namespace nn;

static void TestUtf8() {
    std::printf("[utf8 / tokenizer]\n");
    const std::string s = "Hi \xED\x95\x9C\xEA\xB8\x80!";  // "Hi 한글!"
    std::vector<uint32_t> cps = utf8_decode(s);
    CHECK(cps.size() == 6);
    CHECK(cps[3] == 0xD55C && cps[4] == 0xAE00);
    CHECK(utf8_encode(cps) == s);
    // truncated sequence becomes U+FFFD instead of reading past the end
    std::vector<uint32_t> bad = utf8_decode(std::string("a\xED\x95"));
    CHECK(bad.size() == 2 && bad[1] == 0xFFFD);

    CharTokenizer tok = CharTokenizer::build(s);
    CHECK(tok.vocab_size() == 6);
    std::vector<int> ids = tok.encode(s);
    CHECK(tok.decode(ids) == s);
    CHECK(tok.encode("Hx", true).size() == 1);  // unknown 'x' skipped
}

static void TestBatches() {
    std::printf("[text batches]\n");
    std::vector<int> toks;
    for (int i = 0; i < 100; ++i) toks.push_back(i);
    TextDataset ds(toks, 0.2);
    CHECK(ds.train_size() == 80 && ds.val_size() == 20);
    Rng rng(3);
    std::vector<int> x, y;
    ds.sequence_batch(TextDataset::kTrain, 4, 10, rng, x, y);
    CHECK(x.size() == 40 && y.size() == 40);
    for (size_t i = 0; i < x.size(); ++i) CHECK(y[i] == x[i] + 1);  // shifted by one
    ds.window_batch(TextDataset::kVal, 5, 3, rng, x, y);
    for (int b = 0; b < 5; ++b) {
        CHECK(x[static_cast<size_t>(b) * 3] >= 80);  // validation tokens only
        CHECK(y[static_cast<size_t>(b)] == x[static_cast<size_t>(b) * 3 + 2] + 1);
    }
}

static void TestCheckpoint(const std::string& dir) {
    std::printf("[checkpoint]\n");
    CharTokenizer tok = CharTokenizer::build("abcdefg \n");
    CharMLPConfig c;
    c.vocab_size = tok.vocab_size();
    c.context = 4;
    c.embd = 3;
    c.hidden = 8;
    Rng rng(5);
    CharMLP model(c, rng);
    const std::string path = dir + "/test_lm.ckpt";
    save_language_model(path, model, tok);

    CharTokenizer tok2;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, tok2);
    CHECK(loaded->type() == "char_mlp");
    CHECK(tok2.chars() == tok.chars());
    std::vector<Parameter*> a = model.parameters(), b = loaded->parameters();
    CHECK(a.size() == b.size());
    for (size_t k = 0; k < a.size() && k < b.size(); ++k) {
        for (size_t i = 0; i < a[k]->value.size(); ++i) CHECK(a[k]->value[i] == b[k]->value[i]);
    }
    // Same weights + same seed -> same generated text
    SamplingOptions so;
    Rng r1(9), r2(9);
    CHECK(generate(model, {0, 1}, 20, so, r1) == generate(*loaded, {0, 1}, 20, so, r2));
    // top-k = 1 is greedy decoding: deterministic regardless of the seed
    so.top_k = 1;
    Rng r3(1), r4(2);
    CHECK(generate(model, {2}, 10, so, r3) == generate(model, {2}, 10, so, r4));
}

// The causal mask must make position t independent of every token after t.
static void TestCausality(const std::string& dir) {
    std::printf("[gpt causality / checkpoint]\n");
    GPTConfig c;
    c.vocab_size = 10;
    c.block_size = 8;
    c.n_layer = 2;
    c.n_head = 2;
    c.n_embd = 16;
    Rng rng(11);
    MiniGPT model(c, rng);
    std::vector<int> a = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int> b = a;
    b[5] = 0;  // change the token at position 5 only
    Tensor la = model.forward(a, 1, 8), lb = model.forward(b, 1, 8);
    for (int t = 0; t < 8; ++t) {
        double diff = 0;
        for (int v = 0; v < 10; ++v) diff += std::fabs(la.at(t, v) - lb.at(t, v));
        if (t < 5) CHECK(diff == 0.0);   // the past cannot see the future
        else CHECK(diff > 0.0);          // later positions do see it
    }
    // checkpoint round trip for the GPT
    CharTokenizer tok = CharTokenizer::build("0123456789");
    const std::string path = dir + "/test_gpt.ckpt";
    save_language_model(path, model, tok);
    CharTokenizer tok2;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, tok2);
    CHECK(loaded->type() == "gpt" && loaded->context_size() == 8);
    Tensor l1 = model.next_token_logits(a), l2 = loaded->next_token_logits(a);
    for (size_t i = 0; i < l1.size(); ++i) CHECK(l1[i] == l2[i]);
}

static double MaxDiff(const Tensor& a, const Tensor& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
}

// KV cache: within block_size the cached logits must equal a full
// recomputation, both after the prompt (prefill) and after every new token.
static void TestKVCache(int tie) {
    std::printf("[kv cache, tie_weights=%d]\n", tie);
    GPTConfig c;
    c.vocab_size = 11;
    c.block_size = 8;
    c.n_layer = 2;
    c.n_head = 2;
    c.n_embd = 16;
    c.tie_weights = tie;
    Rng rng(21);
    MiniGPT model(c, rng);
    std::vector<int> ctx = {3, 1, 4};
    double worst = MaxDiff(model.begin_generation(ctx), model.next_token_logits(ctx));
    CHECK(model.cache_length() == 3);
    const int extra[] = {1, 5, 9, 2, 6};
    for (int tkn : extra) {
        Tensor cached = model.continue_generation(tkn);
        ctx.push_back(tkn);
        worst = std::fmax(worst, MaxDiff(cached, model.next_token_logits(ctx)));
    }
    std::printf("  max |cached - recomputed| over 6 steps = %.3g\n", worst);
    CHECK(worst < 1e-5);
    CHECK(model.cache_length() == 8);
    // Beyond block_size the cache is rebuilt from the last block_size/2 tokens
    Tensor next = model.continue_generation(5);
    CHECK(model.cache_length() == 4);
    CHECK(next.size() == 11);
    // generate(): same tokens with and without the cache inside the window
    SamplingOptions so;
    so.top_k = 1;
    Rng r1(1), r2(1);
    so.use_cache = true;
    std::vector<int> a = generate(model, {2, 7}, 6, so, r1);
    so.use_cache = false;
    std::vector<int> b = generate(model, {2, 7}, 6, so, r2);
    CHECK(a == b);
}

// Optimizer and RNG state must survive a save/load round trip exactly.
static void TestTrainState(const std::string& dir) {
    std::printf("[train state]\n");
    GPTConfig c;
    c.vocab_size = 6;
    c.block_size = 4;
    c.n_layer = 1;
    c.n_head = 1;
    c.n_embd = 4;
    Rng rng(8);
    MiniGPT model(c, rng);
    AdamW opt(model.parameters(), 0.01f);
    SoftmaxCrossEntropy ce;
    std::vector<int> x = {1, 2, 3, 4}, y = {2, 3, 4, 5};
    auto train_step = [&](MiniGPT& m, AdamW& o) {
        o.zero_grad();
        ce.forward(m.forward(x, 1, 4), y);
        m.backward(ce.backward());
        o.step();
    };
    for (int i = 0; i < 3; ++i) train_step(model, opt);
    TrainProgress prog;
    prog.step = 3;
    prog.best_val = 1.25;
    prog.best_step = 2;
    const std::string path = dir + "/test_state.bin";
    save_train_state(path, prog, rng, model.parameters(), opt);

    // Restore into a differently initialized model / optimizer / rng
    Rng other(99);
    MiniGPT model2(c, other);
    AdamW opt2(model2.parameters(), 0.01f);
    TrainProgress prog2;
    load_train_state(path, prog2, other, model2.parameters(), opt2);
    CHECK(prog2.step == 3 && prog2.best_step == 2 && prog2.best_val == 1.25);
    CHECK(opt2.steps() == opt.steps());
    CHECK(parameter_checksum(model.parameters()) == parameter_checksum(model2.parameters()));
    CHECK(rng.uniform01() == other.uniform01());
    CHECK(rng.normal() == other.normal());
    // Continuing both runs gives identical weights
    for (int i = 0; i < 3; ++i) {
        train_step(model, opt);
        train_step(model2, opt2);
    }
    CHECK(parameter_checksum(model.parameters()) == parameter_checksum(model2.parameters()));
}

int main(int argc, char** argv) {
    TestUtf8();
    TestBatches();
    TestCheckpoint(argc > 1 ? argv[1] : ".");
    TestCausality(argc > 1 ? argv[1] : ".");
    TestKVCache(0);
    TestKVCache(1);
    TestTrainState(argc > 1 ? argv[1] : ".");
    return test::finish("test_lm");
}
