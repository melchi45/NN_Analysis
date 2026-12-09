// Tokenizer, text batching, checkpoint round trip and generation.

#include <cstdio>
#include <string>
#include <vector>

#include "nn/data/text_dataset.h"
#include "nn/data/tokenizer.h"
#include "nn/models/char_mlp.h"
#include "nn/models/language_model.h"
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

int main(int argc, char** argv) {
    TestUtf8();
    TestBatches();
    TestCheckpoint(argc > 1 ? argv[1] : ".");
    return test::finish("test_lm");
}
