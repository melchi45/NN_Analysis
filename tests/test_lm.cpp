// Tokenizer, text batching, checkpoint round trip and generation.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "nn/data/bpe_tokenizer.h"
#include "nn/data/byte_bpe.h"
#include "nn/data/calculator.h"
#include "nn/data/chat.h"
#include "nn/data/json.h"
#include "nn/data/request_set.h"
#include "nn/data/sp_bpe.h"
#include "nn/data/text_dataset.h"
#include "nn/data/tokenizer.h"
#include "nn/loss.h"
#include "nn/models/char_mlp.h"
#include "nn/models/evaluate.h"
#include "nn/models/gpt2_import.h"
#include "nn/models/language_model.h"
#include "nn/models/attention_export.h"
#include "nn/models/minigpt.h"
#include "nn/serialize.h"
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

    std::unique_ptr<Tokenizer> tok2;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, tok2);
    CHECK(loaded->type() == "char_mlp");
    CHECK(tok2->kind() == "char");
    CHECK(static_cast<CharTokenizer&>(*tok2).chars() == tok.chars());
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
    std::unique_ptr<Tokenizer> tok2;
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

static GPTConfig SmallGPT(int vocab, int block, int rope, int dropout_permille) {
    GPTConfig c;
    c.vocab_size = vocab;
    c.block_size = block;
    c.n_layer = 2;
    c.n_head = 2;
    c.n_embd = 16;
    c.rope = rope;
    c.dropout_permille = dropout_permille;
    return c;
}

// Dropout is only active in training mode; in evaluation mode a model with
// dropout gives exactly the same outputs as the same weights without it.
static void TestDropoutModes() {
    std::printf("[dropout train/eval]\n");
    Rng r1(4), r2(4), masks(5);
    MiniGPT with(SmallGPT(9, 6, 0, 300), r1);
    MiniGPT without(SmallGPT(9, 6, 0, 0), r2);  // same seed -> same weights
    with.set_dropout_rng(&masks);
    std::vector<int> x = {1, 2, 3, 4, 5, 6};
    with.set_training(false);
    CHECK(MaxDiff(with.forward(x, 1, 6), without.forward(x, 1, 6)) == 0.0);
    with.set_training(true);
    Tensor a = with.forward(x, 1, 6), b = with.forward(x, 1, 6);
    CHECK(MaxDiff(a, b) > 0.0);  // a new mask every forward pass
}

// RoPE: attention scores depend only on relative positions, so the KV cache
// can slide past block_size by dropping its oldest row.
//  - 1 layer: the cached keys/values depend only on their own token, so a
//    sliding step equals a recomputation of the last block_size tokens
//    (up to rounding of the rotation angles at larger positions).
//  - 2+ layers: a cached key of layer 2 was computed when its token still saw
//    its own, earlier context; recomputing the cropped window cannot see that
//    context. The sliding cache therefore carries information from beyond
//    the window (as in sliding-window attention) and is not identical.
static double SlidingDiff(int n_layer) {
    GPTConfig c = SmallGPT(11, 8, 1, 0);
    c.n_layer = n_layer;
    Rng rng(31);
    MiniGPT model(c, rng);
    model.set_training(false);
    std::vector<int> ctx = {3, 1, 4, 1};
    double inside = MaxDiff(model.begin_generation(ctx), model.next_token_logits(ctx));
    double beyond = 0;
    const int extra[] = {5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3};
    for (int tkn : extra) {  // 4 + 12 = 16 tokens: twice the window
        Tensor cached = model.continue_generation(tkn);
        ctx.push_back(tkn);
        const double d = MaxDiff(cached, model.next_token_logits(ctx));
        if (ctx.size() <= 8) inside = std::fmax(inside, d);
        else beyond = std::fmax(beyond, d);
        CHECK(model.cache_length() <= 8);
    }
    std::printf("  %d layer(s): inside the window %.3g, after sliding %.3g\n", n_layer, inside, beyond);
    CHECK(inside == 0.0);  // before the first slide: bit-identical
    return beyond;
}

static void TestRopeSlidingCache() {
    std::printf("[rope sliding kv cache]\n");
    CHECK(SlidingDiff(1) < 1e-5);  // exact up to angle rounding
    CHECK(SlidingDiff(2) > 0.0);   // longer effective context: differs by design
}

// Batched prefill: all prompts of a batch go through the model in one pass,
// packed row after row. The logits after the prompt and after every further
// token must equal those of prefilling each prompt on its own, bit for bit
// (the position-wise layers compute rows independently), for prompts of
// different lengths, an empty one, one longer than the window, with learned
// positions and with RoPE, and with a tied head.
static void TestBatchedPrefill() {
    std::printf("[batched prefill]\n");
    for (int rope = 0; rope <= 1; ++rope)
        for (int tie = 0; tie <= 1; ++tie) {
            GPTConfig c = SmallGPT(13, 8, rope, 0);
            c.tie_weights = tie;
            Rng rng(61 + 2 * rope + tie);
            MiniGPT model(c, rng);
            model.set_training(false);
            const std::vector<std::vector<int>> prompts = {
                {1}, {2, 3, 4}, {}, {5, 6, 7, 8, 9, 10}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
            const std::vector<int> next = {3, 7, 1, 12, 4};
            std::vector<Tensor> batch = model.begin_generation_batch(prompts);
            CHECK(batch.size() == prompts.size());
            std::vector<std::vector<Tensor>> steps(3);
            for (auto& st : steps) st = model.continue_generation_batch(next);
            double worst = 0;
            for (size_t i = 0; i < prompts.size(); ++i) {
                worst = std::fmax(worst, MaxDiff(batch[i], model.begin_generation(prompts[i])));
                for (auto& st : steps) worst = std::fmax(worst, MaxDiff(st[i], model.continue_generation(next[i])));
            }
            std::printf("  rope=%d tie=%d: max |packed - one by one| = %.3g\n", rope, tie, worst);
            CHECK(worst == 0.0);
        }
}

// Batched generation must give the same tokens as generating every prompt
// separately (greedy sampling), for prompts of different lengths and past
// the end of the window, with learned positions and with RoPE.
static void TestBatchGeneration() {
    std::printf("[batched generation]\n");
    for (int rope = 0; rope <= 1; ++rope) {
        Rng rng(41 + rope);
        MiniGPT model(SmallGPT(13, 8, rope, 0), rng);
        model.set_training(false);
        std::vector<std::vector<int>> prompts = {{1}, {2, 3, 4}, {5, 6, 7, 8, 9, 10}};
        SamplingOptions so;
        so.top_k = 1;
        Rng rb(1);
        std::vector<std::vector<int>> batch = generate_batch(model, prompts, 12, so, rb);
        bool same = true, same_nocache = true;
        so.use_cache = false;
        Rng rn(1);
        std::vector<std::vector<int>> nocache = generate_batch(model, prompts, 12, so, rn);
        so.use_cache = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            Rng r(1);
            std::vector<int> single = generate(model, prompts[i], 12, so, r);
            same = same && single == batch[i];
            // without cache only the first window is guaranteed identical
            same_nocache = same_nocache && std::equal(single.begin(), single.begin() + 8, nocache[i].begin());
        }
        std::printf("  rope=%d: batch == separate %s\n", rope, same ? "yes" : "NO");
        CHECK(same);
        CHECK(same_nocache);
    }
}

// The faster sampling of 6.35 gives the same tokens: greedy (top_k = 1) finds
// the single largest logit directly, ties still go through the general path,
// and generate_batch, which samples the sequences of a step in parallel, gives
// the tokens of sampling them one after the other from the same rng.
static void TestSamplingFastPaths() {
    std::printf("[sampling fast paths]\n");
    Rng rng(77);
    const int V = 5000;
    SamplingOptions greedy, nucleus;
    greedy.top_k = 1;
    nucleus.top_p = real(1e-6);  // no top-k: the general path, keeps only the largest
    bool argmax_ok = true, tie_ok = true;
    for (int t = 0; t < 50; ++t) {
        Tensor z({V});
        rng.fill_uniform(z, -5, 5);
        int best = 0;
        for (int v = 1; v < V; ++v)
            if (z[static_cast<size_t>(v)] > z[static_cast<size_t>(best)]) best = v;
        Rng a(t), b(t);
        argmax_ok = argmax_ok && sample_token(z, greedy, a) == best && sample_token(z, nucleus, b) == best;
        argmax_ok = argmax_ok && a.uniform01() == b.uniform01();  // one draw each, as before
        const int other = (best + 1 + t) % V;
        z[static_cast<size_t>(other)] = z[static_cast<size_t>(best)];  // a tie: either may be drawn
        const int tok = sample_token(z, greedy, a);
        tie_ok = tie_ok && (tok == best || tok == other);
    }
    std::printf("  greedy = argmax %s, ties %s\n", argmax_ok ? "yes" : "NO", tie_ok ? "ok" : "FAIL");
    CHECK(argmax_ok);
    CHECK(tie_ok);
    // Large enough vocabulary that generate_batch samples in parallel.
    Rng init(5);
    MiniGPT model(SmallGPT(16384, 8, 1, 0), init);
    model.set_training(false);
    const std::vector<std::vector<int>> prompts = {{1}, {2, 3, 4}, {5, 6}, {7}, {8, 9, 10}};
    SamplingOptions so;
    so.temperature = real(1.0);
    so.top_k = 50;
    for (int run = 0; run < 2; ++run) {
        if (run == 1) so.top_k = 1;
        Rng rb(9);
        const std::vector<std::vector<int>> batch = generate_batch(model, prompts, 10, so, rb);
        // Reference: the same steps, sampled one after the other.
        Rng rs(9);
        std::vector<std::vector<int>> seq = prompts;
        std::vector<Tensor> lg = model.begin_generation_batch(seq);
        for (int step = 0; step < 10; ++step) {
            if (step > 0) {
                std::vector<int> last;
                for (auto& s : seq) last.push_back(s.back());
                lg = model.continue_generation_batch(last);
            }
            for (size_t i = 0; i < seq.size(); ++i) seq[i].push_back(sample_token(lg[i], so, rs));
        }
        std::printf("  top_k=%d: parallel batch == one after the other %s\n", so.top_k, batch == seq ? "yes" : "NO");
        CHECK(batch == seq);
    }
}

// BPE: lossless round trip, deterministic training, vocabulary size, and
// save/load through a checkpoint.
static void TestBpe(const std::string& dir) {
    std::printf("[bpe tokenizer]\n");
    const std::string text =
        "the cat sat on the mat. the cat ate the rat. that is the end of the tale. "
        "\xED\x95\x9C\xEA\xB8\x80 \xED\x95\x9C\xEA\xB8\x80 \xED\x95\x9C\xEA\xB8\x80 the end.";
    BpeTokenizer a = BpeTokenizer::train(text, 40), b = BpeTokenizer::train(text, 40);
    std::vector<int> ids = a.encode(text);
    CHECK(a.decode(ids) == text);
    CHECK(ids == b.encode(text));  // deterministic
    CHECK(a.vocab_size() <= 40 && a.num_merges() > 0);
    CHECK(ids.size() < utf8_decode(text).size());  // merges shorten the sequence
    std::printf("  %zu characters -> %zu tokens, vocabulary %d (%d merges)\n", utf8_decode(text).size(),
                ids.size(), a.vocab_size(), a.num_merges());
    CHECK(a.decode(a.encode("the rat sat")) == "the rat sat");

    // checkpoint v2 with a BPE tokenizer
    Rng rng(3);
    MiniGPT model(SmallGPT(a.vocab_size(), 8, 1, 0), rng);
    const std::string path = dir + "/test_bpe.ckpt";
    save_language_model(path, model, a);
    std::unique_ptr<Tokenizer> tok;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, tok);
    CHECK(tok->kind() == "bpe");
    CHECK(tok->encode(text) == ids);
    CHECK(loaded->vocab_size() == a.vocab_size());
}

// Reference trainer for the byte-level BPE: recounts every pair of every
// chunk before each merge (slow but obviously right); ties go to the
// smallest pair, as in ByteBpeTokenizer::train.
static std::vector<std::pair<int, int>> NaiveByteBpeMerges(const std::string& text, int vocab) {
    std::map<std::string, long long> freq_of;
    for (const std::string& c : gpt2_split(text)) ++freq_of[c];
    std::vector<std::vector<int>> words;
    std::vector<long long> freq;
    for (const auto& kv : freq_of) {
        std::vector<int> w;
        for (char ch : kv.first) w.push_back(static_cast<unsigned char>(ch));
        words.push_back(w);
        freq.push_back(kv.second);
    }
    std::vector<std::pair<int, int>> merges;
    for (int id = 256; id < vocab; ++id) {
        std::map<std::pair<int, int>, long long> count;
        for (size_t w = 0; w < words.size(); ++w)
            for (size_t i = 0; i + 1 < words[w].size(); ++i) count[{words[w][i], words[w][i + 1]}] += freq[w];
        std::pair<int, int> best{-1, -1};
        long long bc = 0;
        for (const auto& kv : count)  // ascending pairs: the first maximum is the smallest pair
            if (kv.second > bc) bc = kv.second, best = kv.first;
        if (bc < 2) break;
        merges.push_back(best);
        for (auto& w : words) {
            std::vector<int> out;
            for (size_t i = 0; i < w.size(); ++i) {
                if (i + 1 < w.size() && w[i] == best.first && w[i + 1] == best.second) {
                    out.push_back(id);
                    ++i;
                } else {
                    out.push_back(w[i]);
                }
            }
            w = out;
        }
    }
    return merges;
}

static void TestTopP() {
    std::printf("[top-p sampling]\n");
    // Probabilities 0.5, 0.3, 0.15, 0.05 (temperature 1).
    const std::vector<double> pr = {0.15, 0.5, 0.05, 0.3};  // ids 0..3; order by probability: 1, 3, 0, 2
    Tensor logits({4});
    for (size_t i = 0; i < pr.size(); ++i) logits[i] = static_cast<real>(std::log(pr[i]));
    auto counts = [&](real p, int n) {
        SamplingOptions so;
        so.top_p = p;
        Rng rng(7);
        std::vector<int> c(4, 0);
        for (int i = 0; i < n; ++i) ++c[static_cast<size_t>(sample_token(logits, so, rng))];
        return c;
    };
    const int n = 20000;
    // p = 0.5: the most likely token alone reaches 0.5.
    std::vector<int> c = counts(real(0.5), n);
    CHECK(c[1] == n);
    // p = 0.6: tokens 1 and 3 (0.8), renormalized to 0.625 / 0.375.
    c = counts(real(0.6), n);
    CHECK(c[0] == 0 && c[2] == 0);
    CHECK_NEAR(static_cast<double>(c[1]) / n, 0.625, 0.02);
    // p = 0.9: tokens 1, 3, 0 (0.95); token 2 never.
    c = counts(real(0.9), n);
    CHECK(c[2] == 0 && c[0] > 0);
    CHECK_NEAR(static_cast<double>(c[0]) / n, 0.15 / 0.95, 0.02);
    // p = 1 is off: the same draws as without top-p.
    SamplingOptions off, one;
    one.top_p = real(1);
    Rng r1(3), r2(3);
    bool same = true;
    for (int i = 0; i < 200; ++i) same = same && sample_token(logits, off, r1) == sample_token(logits, one, r2);
    CHECK(same);
    // A tiny p keeps exactly the most likely token: greedy.
    SamplingOptions tiny;
    tiny.top_p = real(1e-6);
    Rng r3(5);
    bool greedy = true;
    for (int i = 0; i < 100; ++i) greedy = greedy && sample_token(logits, tiny, r3) == 1;
    CHECK(greedy);
    std::printf("  p=0.9: %d / %d / %d / %d\n", c[0], c[1], c[2], c[3]);
}

// Repetition penalty and no-repeat n-gram: the logit rules, the history they
// look at, stop tokens exempt, and greedy generation that obeys them (batched
// equal to separate).
static void TestRepetitionControls() {
    std::printf("[repetition controls]\n");
    auto logits4 = [] {
        Tensor t({4});
        t[0] = real(2);
        t[1] = real(-1);
        t[2] = real(0.5);
        t[3] = real(3);
        return t;
    };
    SamplingOptions so;
    so.repetition_penalty = real(2);
    Tensor l = logits4();
    apply_repetition_controls(l, {0, 1, 0}, 0, so);  // tokens 0 and 1 used (0 twice: once)
    CHECK(l[0] == real(1) && l[1] == real(-2) && l[2] == real(0.5) && l[3] == real(3));
    l = logits4();
    apply_repetition_controls(l, {0, 1, 0}, 2, so);  // history = {0}
    CHECK(l[0] == real(1) && l[1] == real(-1));
    so.stop_tokens = {1};
    l = logits4();
    apply_repetition_controls(l, {0, 1, 0}, 0, so);  // stop token 1 exempt
    CHECK(l[0] == real(1) && l[1] == real(-1));

    SamplingOptions ng;
    ng.no_repeat_ngram = 3;
    l = logits4();
    apply_repetition_controls(l, {1, 2, 3, 1, 2}, 0, ng);  // "1 2" was followed by 3
    CHECK(l[3] == real(-1e9) && l[0] == real(2) && l[1] == real(-1) && l[2] == real(0.5));
    l = logits4();
    apply_repetition_controls(l, {1, 2, 3, 1, 2}, 3, ng);  // history {1, 2}: nothing to repeat
    CHECK(l[3] == real(3));
    ng.no_repeat_ngram = 1;  // every used token banned
    l = logits4();
    apply_repetition_controls(l, {0, 2}, 0, ng);
    CHECK(l[0] == real(-1e9) && l[2] == real(-1e9) && l[1] == real(-1) && l[3] == real(3));

    CHECK(has_repeated_ngram({5, 1, 2, 1, 2}, 0, 2));
    CHECK(!has_repeated_ngram({5, 1, 2, 1, 2}, 2, 2));  // from 2: {2, 1, 2}
    CHECK(!has_repeated_ngram({1, 2, 3, 4}, 0, 1));

    Rng rng(43);
    MiniGPT model(SmallGPT(13, 32, 0, 0), rng);
    model.set_training(false);
    std::vector<std::vector<int>> prompts = {{1, 2, 1, 2}, {3}, {4, 5, 6}};
    SamplingOptions g;
    g.top_k = 1;
    g.no_repeat_ngram = 2;
    g.repetition_penalty = real(1.3);
    Rng rb(1);
    std::vector<std::vector<int>> batch = generate_batch(model, prompts, 20, g, rb);
    bool same = true, clean = true;
    for (size_t i = 0; i < prompts.size(); ++i) {
        Rng r(1);
        same = same && generate(model, prompts[i], 20, g, r) == batch[i];
        clean = clean && !has_repeated_ngram(batch[i], prompts[i].size(), 2);
    }
    CHECK(same);
    CHECK(clean);  // the prompt repeats "1 2"; only the generated part is checked
    std::printf("  batch == separate %s, no repeated 2-gram %s\n", same ? "yes" : "NO", clean ? "yes" : "NO");
}

static void TestByteBpe(const std::string& dir) {
    std::printf("[byte-level bpe]\n");
    // GPT-2 pre-splitting.
    const std::vector<std::string> want = {"Hello", " world", "'s", " ", " 3", ".", "14", "!", "\n\n", " ok"};
    CHECK(gpt2_split("Hello world's  3.14!\n\n ok") == want);
    const std::string ko = "\xED\x95\x9C\xEA\xB8\x80 \xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8";  // "한글 테스트"
    const std::vector<std::string> want_ko = {"\xED\x95\x9C\xEA\xB8\x80", " \xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8"};
    CHECK(gpt2_split(ko) == want_ko);
    CHECK(gpt2_split("a   b  ").size() == 4);  // "a", "  ", " b", "  " (trailing white space stays one chunk)
    const std::string bad = std::string("x\xFF\xFEy ") + "\xE2\x82" + "z";  // invalid and cut UTF-8
    std::string joined;
    for (const std::string& c : gpt2_split(bad)) joined += c;
    CHECK(joined == bad);

    const std::string text =
        "the cat sat on the mat. the cat ate the rat. that's the end of the tale, isn't it? "
        "1234 5678 1234. " + ko + " " + ko + " " + ko + " the end.\n\nThe END!!";
    ByteBpeTokenizer a = ByteBpeTokenizer::train(text, 320), b = ByteBpeTokenizer::train(text, 320);
    std::vector<int> ids = a.encode(text);
    CHECK(a.decode(ids) == text);
    CHECK(ids == b.encode(text));  // deterministic
    CHECK(a.vocab_size() <= 320 && a.num_merges() > 0);
    CHECK(ids.size() < text.size());  // shorter than the bytes
    std::printf("  %zu bytes -> %zu tokens, vocabulary %d (%d merges)\n", text.size(), ids.size(), a.vocab_size(),
                a.num_merges());

    // Incremental training = recounting every pair at every step.
    const std::vector<std::pair<int, int>> ref = NaiveByteBpeMerges(text, 320);
    bool same = static_cast<int>(ref.size()) == a.num_merges();
    for (int k = 0; same && k < a.num_merges(); ++k) same = a.merge(k) == ref[static_cast<size_t>(k)];
    CHECK(same);

    // Merges never cross a chunk: encoding the chunks one by one is the same.
    std::vector<int> by_chunk;
    for (const std::string& c : gpt2_split(text)) {
        const std::vector<int> part = a.encode(c);
        by_chunk.insert(by_chunk.end(), part.begin(), part.end());
    }
    CHECK(by_chunk == ids);

    // Long texts go in segments (gpt2_segments). Cutting there changes no
    // chunk, and the parallel encoding and training of a text of several MB
    // equal the single pass.
    {
        const std::vector<std::string> words = {"Once", "upon", "a", "time", "Tom's", "dog", "isn't", "42", "3.14",
                                                ko, "\"hi\"", "!!", "...", "you'll", "x\xFFy"};
        const std::vector<std::string> gaps = {" ", " ", " ", "  ", ". ", ", ", ".\n", "\n", " \n", "  \n", "\n\n",
                                               "\t\n", ".\n\n", "!\n"};
        Rng r(11);
        std::string big;
        while (big.size() < (size_t(5) << 20)) {
            big += words[static_cast<size_t>(r.randint(static_cast<int>(words.size())))];
            big += gaps[static_cast<size_t>(r.randint(static_cast<int>(gaps.size())))];
        }
        const std::string small = big.substr(0, 20000);
        const std::vector<size_t> cut = gpt2_segments(small, 64);
        CHECK(cut.size() > 20 && cut.front() == 0 && cut.back() == small.size());
        std::vector<std::string> joined_chunks;
        for (size_t k = 0; k + 1 < cut.size(); ++k)
            for (const std::string& c : gpt2_split(small.substr(cut[k], cut[k + 1] - cut[k])))
                joined_chunks.push_back(c);
        CHECK(joined_chunks == gpt2_split(small));  // < 1 MB: gpt2_split runs it in one piece

        const ByteBpeTokenizer t = ByteBpeTokenizer::train(small, 400);
        const std::vector<int> big_ids = t.encode(big);  // >= 4 MB: segment groups on all threads
        std::vector<int> ref_ids;
        const std::vector<size_t> bc = gpt2_segments(big);
        for (size_t k = 0; k + 1 < bc.size(); ++k) {  // each piece < 4 MB: the single pass
            const std::vector<int> part = t.encode(big.substr(bc[k], bc[k + 1] - bc[k]));
            ref_ids.insert(ref_ids.end(), part.begin(), part.end());
        }
        CHECK(bc.size() > 4);
        CHECK(big_ids == ref_ids);
        CHECK(t.decode(big_ids) == big);

        const ByteBpeTokenizer tb = ByteBpeTokenizer::train(big, 300);  // chunks counted on all threads
        const std::vector<std::pair<int, int>> ref_big = NaiveByteBpeMerges(big, 300);
        bool same_big = static_cast<int>(ref_big.size()) == tb.num_merges();
        for (int k = 0; same_big && k < tb.num_merges(); ++k) same_big = tb.merge(k) == ref_big[static_cast<size_t>(k)];
        CHECK(same_big);
        std::printf("  %zu bytes in %zu segments -> %zu tokens; parallel encoding and training equal the single pass\n",
                    big.size(), bc.size() - 1, big_ids.size());
    }

    // Any text round-trips, also characters never seen in training and bad bytes.
    for (const std::string& s : {std::string("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E and \xF0\x9F\x98\x80"), bad,
                                 std::string(""), std::string("   ")}) {
        CHECK(a.decode(a.encode(s)) == s);
    }
    // Characters per token add up even when a token ends inside a character.
    size_t chars = 0;
    for (int id : ids) chars += utf8_char_starts(a.decode({id}));
    CHECK(chars == utf8_decode(text).size());

    // Checkpoint round trip.
    Rng rng(4);
    MiniGPT model(SmallGPT(a.vocab_size(), 8, 1, 0), rng);
    const std::string path = dir + "/test_bytebpe.ckpt";
    save_language_model(path, model, a);
    std::unique_ptr<Tokenizer> tok;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, tok);
    CHECK(tok->kind() == "bytebpe");
    CHECK(tok->encode(text) == ids);
    CHECK(loaded->vocab_size() == a.vocab_size());
}

// GPT-2's printable form of a byte (bytes_to_unicode in GPT-2's encoder.py)
// and its token id in GPT-2's vocabulary: the printable bytes first, in
// byte order, then the others.
static void Gpt2ByteTable(std::vector<std::string>& text, std::vector<int>& id) {
    std::vector<int> order;
    auto printable = [](int b) { return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF); };
    text.assign(256, "");
    id.assign(256, 0);
    for (int b = 0; b < 256; ++b)
        if (printable(b)) order.push_back(b);
    int n = 0;
    for (int b = 0; b < 256; ++b)
        if (!printable(b)) {
            text[static_cast<size_t>(b)] = utf8_encode({static_cast<uint32_t>(256 + n++)});
            order.push_back(b);
        } else {
            text[static_cast<size_t>(b)] = utf8_encode({static_cast<uint32_t>(b)});
        }
    for (size_t i = 0; i < order.size(); ++i) id[static_cast<size_t>(order[i])] = static_cast<int>(i);
}

static void WriteSafetensors(const std::string& path, const std::map<std::string, SafeTensor>& t) {
    std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
    size_t off = 0;
    for (const auto& kv : t) {
        header += ",\"" + kv.first + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < kv.second.shape.size(); ++i) header += (i ? "," : "") + std::to_string(kv.second.shape[i]);
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + 4 * kv.second.data.size()) + "]}";
        off += 4 * kv.second.data.size();
    }
    header += "}";
    std::ofstream out(path, std::ios::binary);
    uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(static_cast<char>((n >> (8 * i)) & 0xFF));
    out << header;
    for (const auto& kv : t) out.write(reinterpret_cast<const char*>(kv.second.data.data()), static_cast<std::streamsize>(4 * kv.second.data.size()));
}

static void TestGpt2Import(const std::string& dir) {
    std::printf("[gpt-2 import]\n");
    // A GPT-2-style vocabulary: 256 bytes in GPT-2's order, 3 merges, <|endoftext|>.
    std::vector<std::string> btext;
    std::vector<int> bid;
    Gpt2ByteTable(btext, bid);
    CHECK(bid[' '] == 220 && bid['!'] == 0 && bid['A'] == 32);  // as in GPT-2's vocab.json
    const std::string G = btext[' '];                             // "Ġ"
    std::string vocab = "{";
    for (int b = 0; b < 256; ++b) vocab += "\"" + json::escape(btext[static_cast<size_t>(b)]) + "\": " + std::to_string(bid[static_cast<size_t>(b)]) + ", ";
    vocab += "\"" + G + "t\": 256, \"he\": 257, \"" + G + "the\": 258, \"<|endoftext|>\": 259}";
    const std::string merges = "#version: 0.2\n" + G + " t\nh e\r\n" + G + "t he\n";
    const ByteBpeTokenizer tok = ByteBpeTokenizer::from_gpt2(vocab, merges);
    CHECK(tok.vocab_size() == 260 && tok.num_merges() == 3 && tok.num_specials() == 1);
    CHECK(tok.byte_id(' ') == 220);
    const std::vector<int> want = {bid['t'], 257, 258, bid['.']};
    CHECK(tok.encode("the the.") == want);
    CHECK(tok.decode({259}) == "<|endoftext|>");
    const std::string mixed = "\xED\x95\x9C the\tthe \xF0\x9F\x98\x80 \xFF";
    CHECK(tok.decode(tok.encode(mixed)) == mixed);
    bool threw = false;
    try {
        ByteBpeTokenizer::from_gpt2(vocab, "#version: 0.2\nh e\n");  // creates 257, not 256
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // Tiny GPT-2 weights: V 260, C 8, 1 layer, 2 heads, 16 positions.
    const int V = 260, C = 8, P = 16;
    std::map<std::string, SafeTensor> t;
    int seed = 0;
    auto add = [&](const std::string& name, std::vector<int> shape) {
        SafeTensor x;
        x.shape = shape;
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        for (size_t i = 0; i < n; ++i) x.data.push_back(0.1f * std::sin(0.37f * static_cast<float>(i) + static_cast<float>(seed)));
        ++seed;
        t[name] = x;
    };
    add("wte.weight", {V, C});
    add("wpe.weight", {P, C});
    add("h.0.ln_1.weight", {C});
    add("h.0.ln_1.bias", {C});
    add("h.0.attn.bias", {1, 1, P, P});  // causal mask buffer, not a weight
    add("h.0.attn.c_attn.weight", {C, 3 * C});
    add("h.0.attn.c_attn.bias", {3 * C});
    add("h.0.attn.c_proj.weight", {C, C});
    add("h.0.attn.c_proj.bias", {C});
    add("h.0.ln_2.weight", {C});
    add("h.0.ln_2.bias", {C});
    add("h.0.mlp.c_fc.weight", {C, 4 * C});
    add("h.0.mlp.c_fc.bias", {4 * C});
    add("h.0.mlp.c_proj.weight", {4 * C, C});
    add("h.0.mlp.c_proj.bias", {C});
    add("ln_f.weight", {C});
    add("ln_f.bias", {C});
    const std::string st = dir + "/test_gpt2.safetensors";
    WriteSafetensors(st, t);
    const std::map<std::string, SafeTensor> r = read_safetensors(st);
    CHECK(r.size() == t.size());
    CHECK(r.at("h.0.mlp.c_fc.weight").data == t.at("h.0.mlp.c_fc.weight").data);

    const GPTConfig cfg = gpt2_config(r, 2, 12);
    CHECK(cfg.vocab_size == V && cfg.n_embd == C && cfg.n_layer == 1 && cfg.n_head == 2 && cfg.block_size == 12);
    CHECK(cfg.tie_weights == 1 && cfg.rope == 0);
    Rng rng(0);
    MiniGPT model(cfg, rng);
    load_gpt2_weights(model, r);
    std::map<std::string, Parameter*> p;
    for (Parameter* q : model.parameters()) p[q->name] = q;
    // Conv1D [in, out] -> Linear [out, in]; wpe keeps its first 12 rows.
    const SafeTensor& qkv = t.at("h.0.attn.c_attn.weight");
    bool ok = true;
    for (int o = 0; o < 3 * C; ++o)
        for (int i = 0; i < C; ++i) ok = ok && p["h0.attn.qkv.weight"]->value[static_cast<size_t>(o * C + i)] == static_cast<real>(qkv.data[static_cast<size_t>(i * 3 * C + o)]);
    CHECK(ok);
    const SafeTensor& fp = t.at("h.0.mlp.c_proj.weight");  // [4C, C] -> [C, 4C]
    CHECK(p["h0.fc_proj.weight"]->value[static_cast<size_t>(2 * 4 * C + 5)] == static_cast<real>(fp.data[static_cast<size_t>(5 * C + 2)]));
    CHECK(p["wpe.weight"]->value.size() == static_cast<size_t>(12 * C));
    CHECK(p["wpe.weight"]->value[static_cast<size_t>(11 * C + 3)] == static_cast<real>(t.at("wpe.weight").data[static_cast<size_t>(11 * C + 3)]));
    CHECK(p["ln_f.beta"]->value[4] == static_cast<real>(t.at("ln_f.bias").data[4]));

    // Saved with the GPT-2 tokenizer (format 2) and loaded back.
    const std::string path = dir + "/test_gpt2.ckpt";
    save_language_model(path, model, tok);
    std::unique_ptr<Tokenizer> tok2;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, tok2);
    CHECK(tok2->kind() == "bytebpe" && tok2->vocab_size() == 260);
    CHECK(tok2->encode(mixed) == tok.encode(mixed) && tok2->decode({259}) == "<|endoftext|>");
    model.set_training(false);
    const Tensor a = model.next_token_logits(tok.encode("the the"));
    const Tensor b = loaded->next_token_logits(tok.encode("the the"));
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i) same = a[i] == b[i];
    CHECK(same);
}

// Checkpoints written before the tokenizer kind existed (version 1) still load.
static void TestCheckpointV1(const std::string& dir) {
    std::printf("[checkpoint version 1]\n");
    CharTokenizer tok = CharTokenizer::build("abc ");
    CharMLPConfig c;
    c.vocab_size = tok.vocab_size();
    c.context = 2;
    c.embd = 2;
    c.hidden = 3;
    Rng rng(6);
    CharMLP model(c, rng);
    const std::string path = dir + "/test_v1.ckpt";
    {
        std::ofstream out(path, std::ios::binary);
        out.write("NNCK", 4);
        io::write_u32(out, 1);  // version 1: no tokenizer kind
        io::write_string(out, model.type());
        std::map<std::string, int> cfg = model.config();
        io::write_u32(out, static_cast<uint32_t>(cfg.size()));
        for (const auto& kv : cfg) {
            io::write_string(out, kv.first);
            io::write_i32(out, kv.second);
        }
        tok.save(out);
        std::vector<Parameter*> ps = model.parameters();
        io::write_u32(out, static_cast<uint32_t>(ps.size()));
        for (const Parameter* p : ps) {
            io::write_string(out, p->name);
            io::write_u32(out, static_cast<uint32_t>(p->value.ndim()));
            for (int d : p->value.shape()) io::write_i32(out, d);
            for (size_t i = 0; i < p->value.size(); ++i) {
                const float f = static_cast<float>(p->value[i]);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                io::write_u32(out, bits);
            }
        }
    }
    std::unique_ptr<Tokenizer> t2;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, t2);
    CHECK(t2->kind() == "char" && t2->vocab_size() == tok.vocab_size());
    CHECK(MaxDiff(model.next_token_logits({0, 1}), loaded->next_token_logits({0, 1})) == 0.0);
}

// Exported attention maps: one T x T matrix per layer and head, rows are
// probability distributions, and the causal mask makes the upper triangle 0.
static void TestAttentionExport(const std::string& dir) {
    std::printf("[attention export]\n");
    Rng rng(17);
    MiniGPT model(SmallGPT(12, 8, 0, 100), rng);  // dropout: export must use eval mode
    std::vector<int> ids = {3, 1, 4, 1, 5, 9, 2};
    auto att = collect_attention(model, ids);
    CHECK(att.size() == 2 && att[0].size() == 2 && att[0][0].size() == ids.size());
    double worst_sum = 0, upper = 0;
    for (auto& layer : att)
        for (auto& head : layer)
            for (size_t t = 0; t < head.size(); ++t) {
                double s = 0;
                for (size_t k = 0; k < head[t].size(); ++k) {
                    s += head[t][k];
                    if (k > t) upper = std::fmax(upper, std::fabs(head[t][k]));
                }
                worst_sum = std::fmax(worst_sum, std::fabs(s - 1.0));
            }
    CHECK(worst_sum < 1e-5);
    CHECK(upper == 0.0);
    CHECK(model.training());  // the previous mode is restored
    // JSON file round trip: the expected keys are present
    CharTokenizer tok = CharTokenizer::build("abcdefghijkl");
    const std::string path = dir + "/test_attention.json";
    export_attention_json(model, tok, ids, path);
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(text.find("\"layers\": 2") != std::string::npos);
    CHECK(text.find("\"tokens\": [\"d\", \"b\"") != std::string::npos);
    CHECK(text.find("\"attention\"") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Chat fine-tuning (M6 phase 1)
// ---------------------------------------------------------------------------
static void TestJson() {
    std::printf("[json]\n");
    json::Value v = json::parse(
        " {\"a\": [1, -2.5e3, true, false, null], \"s\": \"x\\\"y\\\\z\\n\\u00e9\\uD55C\\ud83d\\ude00\", \"o\": {}} ");
    CHECK(v.is_object() && v.find("a") && v.find("a")->items.size() == 5);
    CHECK(v.find("a")->items[1].text == "-2.5e3" && v.find("a")->items[2].boolean);
    CHECK(v.find("missing") == nullptr && v.find("o")->is_object());
    const std::vector<uint32_t> cps = utf8_decode(v.find("s")->text);
    CHECK(cps.size() == 9 && cps[5] == '\n' && cps[6] == 0xE9 && cps[7] == 0xD55C && cps[8] == 0x1F600);
    // escape() and parse() are inverse
    const std::string raw = "quote \" back \\ tab \t nl \n bell \x07 \xED\x95\x9C";
    CHECK(json::parse("\"" + json::escape(raw) + "\"").text == raw);
    const char* bad[] = {"", "{", "[1,]", "{\"a\" 1}", "\"abc", "\"\\ud800\"", "1 2", "{\"a\":1,}", "tru"};
    for (const char* b : bad) {
        bool threw = false;
        try {
            json::parse(b);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

// A tiny tokenizer.json in the layout of KoGPT2's (BPE model, NFKC,
// Metaspace): ids 0-5 control tokens, ":)" an added token matched in text.
static const char* kSpJson = R"J({"added_tokens":[{"id":0,"content":"<s>"},{"id":1,"content":"</s>"},
{"id":2,"content":"<usr>"},{"id":3,"content":"<pad>"},{"id":4,"content":"<sys>"},{"id":5,"content":"<unk>"},
{"id":6,"content":":)"}],
"normalizer":{"type":"Sequence","normalizers":[{"type":"NFKC"},{"type":"BertNormalizer","clean_text":false,
"handle_chinese_chars":false,"strip_accents":false,"lowercase":false}]},
"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Metaspace","replacement":"\u2581","add_prefix_space":true}]},
"decoder":{"type":"Metaspace","replacement":"\u2581","add_prefix_space":true},
"model":{"unk_token":"<unk>","vocab":{"<s>":0,"</s>":1,"<usr>":2,"<pad>":3,"<sys>":4,"<unk>":5,":)":6,
"\u2581":7,"a":8,"b":9,"c":10,"\uac00":11,"\n":12,"\u2581a":13,"ab":14,"\u2581ab":15,"A":16,"1":17,"\u00e9":18},
"merges":["a b","\u2581 ab","\u2581 a"]}})J";

static void TestSpBpe() {
    std::printf("[character bpe with word markers (KoGPT2)]\n");
    // NFKC: compatibility forms, Hangul jamo composed, a combining accent composed.
    CHECK(nfkc("\xEF\xBC\xA1\xEF\xBC\xA2") == "AB");          // full-width "ＡＢ"
    CHECK(nfkc("\xE2\x91\xA0") == "1");                        // "①"
    CHECK(nfkc("\xE3\x84\xB1\xE3\x85\x8F") == "\xEA\xB0\x80");  // compatibility jamo "ㄱㅏ" -> "가"
    CHECK(nfkc("e\xCC\x81") == "\xC3\xA9");                    // e + U+0301 -> "é"
    CHECK(nfkc("plain \xEA\xB0\x80") == "plain \xEA\xB0\x80");

    const SpBpeTokenizer t = SpBpeTokenizer::from_hf_json(kSpJson);
    CHECK(t.vocab_size() == 19 && t.num_merges() == 3 && t.num_added() == 1 && t.unk_id() == 5);
    CHECK(t.encode("ab") == std::vector<int>({15}));            // "▁ab": a+b, then ▁+ab
    CHECK(t.encode("ab a") == std::vector<int>({15, 13}));
    CHECK(t.encode("  a") == std::vector<int>({7, 13}));        // "▁", "▁a"
    CHECK(t.decode(t.encode("  a")) == " a");                   // the space put in front is dropped
    CHECK(t.encode("ab a\nc") == std::vector<int>({15, 13, 12, 10}));
    CHECK(t.decode(t.encode("ab a\nc")) == "ab a\nc");
    CHECK(t.encode("ab:)c") == std::vector<int>({15, 6, 7, 10}));  // the piece after ":)" gets its own "▁"
    CHECK(t.encode("\xEF\xBC\xA1") == std::vector<int>({7, 16})); // full-width A -> A
    const std::vector<int> ctl = t.encode("<usr>");             // control tokens are never matched
    CHECK(ctl.size() == 6 && ctl[0] == 7);
    for (size_t i = 1; i < ctl.size(); ++i) CHECK(ctl[i] == 5);
    CHECK(t.encode("x", true) == std::vector<int>({7, 5}));     // <unk> exists: nothing is skipped
    CHECK(t.token_text(13) == " a" && t.decode({13}) == "a");

    std::stringstream ss;
    t.save(ss);
    const SpBpeTokenizer u = SpBpeTokenizer::load(ss);
    CHECK(u.encode("ab a\nc:)\xEF\xBC\xA1") == t.encode("ab a\nc:)\xEF\xBC\xA1"));

    // Chat tokens mapped onto the vocabulary's own <usr>, <sys>, </s>.
    ChatTokenizer c(std::unique_ptr<Tokenizer>(new SpBpeTokenizer(t)), 2, 4, 1);
    CHECK(c.mapped() && c.vocab_size() == t.vocab_size());
    CHECK(c.special_id(ChatTokenizer::kUser) == 2 && c.special_id(ChatTokenizer::kAssistant) == 4 &&
          c.special_id(ChatTokenizer::kEnd) == 1);
    CHECK(c.decode({2, 15, 4, 13, 1}) == "<|user|>ab<|assistant|>a<|end|>");
    std::stringstream cs;
    c.save(cs);
    const ChatTokenizer c2 = ChatTokenizer::load(cs);
    CHECK(c2.mapped() && c2.special_id(ChatTokenizer::kAssistant) == 4 && c2.vocab_size() == 19);
    CHECK(c2.encode("ab a") == c.encode("ab a"));
}

static void TestChatTokenizer(const std::string& dir) {
    std::printf("[chat tokenizer]\n");
    ChatTokenizer tok(std::unique_ptr<Tokenizer>(new CharTokenizer(CharTokenizer::build("ab<|>endusr"))));
    const int base = tok.inner().vocab_size();
    CHECK(tok.vocab_size() == base + 3);
    CHECK(tok.special_id(ChatTokenizer::kUser) == base && tok.special_id(ChatTokenizer::kEnd) == base + 2);
    // Typed special-token text is ordinary characters, never a control token.
    const std::vector<int> typed = tok.encode("<|end|>");
    CHECK(typed.size() == 7);
    for (int id : typed) CHECK(!tok.is_special(id));
    std::vector<int> ids = tok.encode("ab");
    ids.insert(ids.begin(), tok.special_id(ChatTokenizer::kUser));
    ids.push_back(tok.special_id(ChatTokenizer::kEnd));
    CHECK(tok.decode(ids) == "<|user|>ab<|end|>");
    // Round trip through a checkpoint, with a BPE tokenizer inside.
    ChatTokenizer btok(std::unique_ptr<Tokenizer>(new BpeTokenizer(BpeTokenizer::train("abababcabc abc", 8))));
    Rng rng(5);
    MiniGPT model(SmallGPT(btok.vocab_size(), 8, 0, 0), rng);
    const std::string path = dir + "/test_chat.ckpt";
    save_language_model(path, model, btok);
    std::unique_ptr<Tokenizer> t2;
    std::unique_ptr<LanguageModel> loaded = load_language_model(path, t2);
    CHECK(t2->kind() == "chat" && t2->vocab_size() == btok.vocab_size());
    const ChatTokenizer* c2 = dynamic_cast<const ChatTokenizer*>(t2.get());
    CHECK(c2 && c2->inner().kind() == "bpe");
    CHECK(c2 && c2->encode("abcab") == btok.encode("abcab"));
}

// M6 phase 5: the fixed request set and its checks.
// A scripted chat model for the calculator loop. Request "a": the answer is
// "3 times 4 is <<3*4=X>>X." where X is the result already after "<<3*4="
// and ">>" in the answer, else 13 (the model's own, wrong product). Request
// "b": "Hi = hello." (an '=' that is no call). Request "c": "<<3*=1>>1."
// (no valid expression). Request "d 34 plus 12": "34 plus 12 is <<34+13=X>>X."
// (an operand miscopied), where the call is the one already in the answer if
// it has one, so a repaired call is copied on. Each step puts all weight on
// the next character.
struct ScriptedChat : LanguageModel {
    const ChatTokenizer& tok;
    explicit ScriptedChat(const ChatTokenizer& t) : tok(t) {}
    std::string type() const override { return "scripted"; }
    std::map<std::string, int> config() const override { return {}; }
    int vocab_size() const override { return tok.vocab_size(); }
    int context_size() const override { return 1 << 20; }
    Tensor next_token_logits(const std::vector<int>& c) override {
        const int user = tok.special_id(ChatTokenizer::kUser), asst = tok.special_id(ChatTokenizer::kAssistant);
        size_t a = c.size(), u = 0;
        while (a > 0 && c[a - 1] != asst) --a;
        for (size_t i = 0; i < a; ++i)
            if (c[i] == user) u = i + 1;
        const std::string req = tok.decode(std::vector<int>(c.begin() + static_cast<std::ptrdiff_t>(u),
                                                            c.begin() + static_cast<std::ptrdiff_t>(a - 1)));
        const std::string ans = tok.decode(std::vector<int>(c.begin() + static_cast<std::ptrdiff_t>(a), c.end()));
        std::string target;
        if (req == "a") {
            std::string x = "13";
            const size_t eq = ans.find("<<3*4="), close = ans.find(">>");
            if (eq != std::string::npos && close != std::string::npos && close > eq + 6) x = ans.substr(eq + 6, close - eq - 6);
            target = "3 times 4 is <<3*4=" + x + ">>" + x + ".";
        } else if (req == "d 34 plus 12") {
            std::string call = "<<34+13=", x = "47";
            const size_t lt = ans.find("<<"), eq = ans.find('=', lt == std::string::npos ? 0 : lt);
            if (lt != std::string::npos && eq != std::string::npos) call = ans.substr(lt, eq - lt + 1);
            const size_t close = ans.find(">>");
            if (eq != std::string::npos && close != std::string::npos && close > eq + 1) x = ans.substr(eq + 1, close - eq - 1);
            target = "34 plus 12 is " + call + x + ">>" + x + ".";
        } else if (req == "b") {
            target = "Hi = hello.";
        } else {
            target = "<<3*=1>>1.";
        }
        // The longest token after which the answer still reads as the
        // target (with a character tokenizer: its next character; a "▁" token
        // only where a space follows; "=1" where the target goes on so).
        Tensor logits({vocab_size()});
        int next = tok.special_id(ChatTokenizer::kEnd);
        if (ans.size() < target.size() && target.compare(0, ans.size(), ans) == 0) {
            std::vector<int> ids(c.begin() + static_cast<std::ptrdiff_t>(a), c.end());
            ids.push_back(0);
            size_t best = ans.size();
            for (int t = 0; t < vocab_size(); ++t) {
                if (tok.is_special(t)) continue;
                ids.back() = t;
                const std::string d = tok.decode(ids);
                if (d.size() > best && d.size() <= target.size() && target.compare(0, d.size(), d) == 0) {
                    next = t;
                    best = d.size();
                }
            }
        }
        logits.data()[next] = real(1);
        return logits;
    }
};

static void TestCalculator() {
    std::printf("[calculator]\n");
    double v = 0;
    CHECK(evaluate_expression("7+5", v) && v == 12);
    CHECK(evaluate_expression(" 2 + 3 * 4 ", v) && v == 14);
    CHECK(evaluate_expression("(2+3)*4", v) && v == 20);
    CHECK(evaluate_expression("2^3^2", v) && v == 512);  // right-associative
    CHECK(evaluate_expression("-2^2", v) && v == -4);
    CHECK(evaluate_expression("10-4-3", v) && v == 3);
    CHECK(evaluate_expression("100/4/5", v) && v == 5);
    CHECK(evaluate_expression("sqrt(144)", v) && v == 12);
    CHECK(evaluate_expression("2.5*4", v) && v == 10 && evaluate_expression("2^-1", v) && v == 0.5);
    CHECK(!evaluate_expression("1/0", v) && !evaluate_expression("sqrt(-1)", v));
    CHECK(!evaluate_expression("", v) && !evaluate_expression("3*", v) && !evaluate_expression("(1+2", v));
    CHECK(!evaluate_expression("1..2", v) && !evaluate_expression("2 3", v) && !evaluate_expression("10^400", v));
    CHECK(!evaluate_expression(std::string(200, '-') + "1", v));
    CHECK(format_number(12) == "12" && format_number(-3) == "-3" && format_number(-0.0) == "0");
    CHECK(format_number(2.5) == "2.5" && format_number(1.0 / 3) == "0.333333" && format_number(1e20) == "100000000000000000000");

    // Numbers of a call checked against the request (6.43).
    auto repair = [](const std::string& req, const std::string& ans, std::string expr) {
        return repair_call_numbers(req, ans, expr) ? expr : std::string("-");
    };
    CHECK(repair("What is 760 plus 998?", "", "760+98") == "760+998");
    CHECK(repair("What is 760 plus 998?", "", "755+982") == "760+998");  // two numbers
    CHECK(repair("12 / 6?", "", "126/6") == "12/6" && repair("60 / 2?", "", "60/4") == "60/2");
    CHECK(repair("I have 3 apples and buy 4 more.", "You have ", "2+4") == "3+4");
    CHECK(repair("What is 9 times 9?", "", "9*9") == "-");                 // nothing to repair
    CHECK(repair("What is half of 64?", "", "64/2") == "-");               // 2 is not in the request
    CHECK(repair("A box holds 12 eggs. How many in three boxes?", "", "12*3") == "-");
    CHECK(repair("Boxes of 7, eight boxes.", "", "8*8") == "-");           // two unsupported, one left
    CHECK(repair("What is 15 percent of 80?", "", "80*0.15") == "-");      // a decimal is no miscopy of 15
    CHECK(repair("What is 7 plus 500?", "", "7+12") == "-");               // too different
    CHECK(repair("34 plus 12", "", "34+21") == "-");                     // two digits swapped: 2 of 2 changed
    CHECK(repair("2 bags of 12, then 5 more", "<<2*12=24>>24 and ", "24+5") == "-");  // an earlier result
    CHECK(repair("2.5 times 4", "", "2.6*4") == "2.5*4" && repair("sqrt of 625", "", "sqrt(652)") == "sqrt(625)");

    std::string e;
    CHECK(open_calculator_call("It is <<7+5=", e) && e == "7+5");
    CHECK(!open_calculator_call("It is <<7+5=12>> and x=", e));  // the last call is closed
    CHECK(!open_calculator_call("a = ", e) && !open_calculator_call("<<=", e) && !open_calculator_call("<<a+b=", e));
    CHECK(strip_calculator_calls("7 plus 5 is <<7+5=12>>12.") == "7 plus 5 is 12.");
    CHECK(strip_calculator_calls("<<2*3=6>>6 and <<6-1=5>>5") == "6 and 5");
    CHECK(strip_calculator_calls("cout << x; a<<b=c>>") == "cout << x; a<<b=c>>");  // no calls
    CHECK(strip_calculator_calls("<<1+1=") == "<<1+1=" && strip_calculator_calls("") == "");

    ChatTokenizer tok(std::make_unique<CharTokenizer>(CharTokenizer::build("abcdefghijklmnopqrstuvwxyzH0123456789 <>=*+-./")));
    ScriptedChat model(tok);
    std::vector<std::vector<int>> prompts;
    for (const char* r : {"a", "b", "c"}) prompts.push_back(chat_prompt(tok, {{"user", r}}));
    const std::vector<size_t> plen = {prompts[0].size(), prompts[1].size(), prompts[2].size()};
    auto answer = [&](const std::vector<int>& out, size_t n) {
        std::vector<int> a(out.begin() + static_cast<std::ptrdiff_t>(n), out.end());
        if (!a.empty() && a.back() == tok.special_id(ChatTokenizer::kEnd)) a.pop_back();
        return tok.decode(a);
    };
    SamplingOptions greedy;
    greedy.top_k = 1;
    Rng rng(1);
    std::vector<int> calls, failed;
    std::vector<std::vector<int>> off = generate_chat_answers(model, tok, prompts, 64, greedy, rng, false, &calls, &failed);
    CHECK(answer(off[0], plen[0]) == "3 times 4 is <<3*4=13>>13." && calls[0] == 0);
    std::vector<std::vector<int>> on = generate_chat_answers(model, tok, prompts, 64, greedy, rng, true, &calls, &failed);
    CHECK(answer(on[0], plen[0]) == "3 times 4 is <<3*4=12>>12." && calls[0] == 1 && failed[0] == 0);
    CHECK(answer(on[1], plen[1]) == "Hi = hello." && calls[1] == 0 && failed[1] == 0);
    CHECK(answer(on[2], plen[2]) == "<<3*=1>>1." && calls[2] == 0 && failed[2] == 1);
    CHECK(on[1] == off[1] && on[2] == off[2]);
    for (size_t i = 0; i < 3; ++i) CHECK(on[i].back() == tok.special_id(ChatTokenizer::kEnd));
    // The appended tokens count toward max_new_tokens: the call is open after
    // 19 answer tokens (no room left for a result), 20 end inside "12>>" and
    // 23 just after it.
    on = generate_chat_answers(model, tok, prompts, 19, greedy, rng, true, &calls);
    CHECK(answer(on[0], plen[0]) == "3 times 4 is <<3*4=" && calls[0] == 0);
    on = generate_chat_answers(model, tok, prompts, 20, greedy, rng, true, &calls);
    CHECK(answer(on[0], plen[0]) == "3 times 4 is <<3*4=1" && on[0].size() == plen[0] + 20 && calls[0] == 1);
    on = generate_chat_answers(model, tok, prompts, 23, greedy, rng, true, &calls);
    CHECK(answer(on[0], plen[0]) == "3 times 4 is <<3*4=12>>" && calls[0] == 1);
    CHECK(answer(on[1], plen[1]) == "Hi = hello.");
    std::string raw;
    CHECK(chat_reply(model, tok, {{"user", "a"}}, 64, greedy, rng, true, &raw) == "3 times 4 is 12." &&
          raw == "3 times 4 is <<3*4=12>>12.");
    CHECK(chat_reply(model, tok, {{"user", "a"}}, 64, greedy, rng) == "3 times 4 is 13.");

    // Exact match compares answers and references without their calls.
    std::vector<Conversation> convs = {{{{"user", "a"}, {"assistant", "3 times 4 is <<3*4=12>>12."}}, "arithmetic"},
                                       {{{"user", "b"}, {"assistant", "Hi = hello."}}, "other"}};
    ExactMatch em = evaluate_exact_match(model, tok, convs, 64);
    CHECK(em.correct == 1 && em.calculator_calls == 0 && em.answers[0] == "3 times 4 is 13.");
    em = evaluate_exact_match(model, tok, convs, 64, 0, 64, SamplingOptions(), true);
    CHECK(em.correct == 2 && em.calculator_calls == 1 && em.calls[0] == 1 && em.raw[0] == "3 times 4 is <<3*4=12>>12.");

    // --check-calls: the miscopied operand is repaired before the result is
    // computed; without the check the calculator computes the wrong call.
    std::vector<std::vector<int>> dp = {chat_prompt(tok, {{"user", "d 34 plus 12"}}), prompts[0]};
    std::vector<int> repaired;
    on = generate_chat_answers(model, tok, dp, 64, greedy, rng, true, &calls, &failed, &repaired);
    CHECK(answer(on[0], dp[0].size()) == "34 plus 12 is <<34+13=47>>47." && repaired[0] == 0);
    on = generate_chat_answers(model, tok, dp, 64, greedy, rng, CalculatorMode(true, true), &calls, &failed, &repaired);
    CHECK(answer(on[0], dp[0].size()) == "34 plus 12 is <<34+12=46>>46." && calls[0] == 1 && repaired[0] == 1);
    CHECK(answer(on[1], dp[1].size()) == "3 times 4 is <<3*4=12>>12." && repaired[1] == 0);
    CHECK(!CalculatorMode(false, true).check);  // the check needs the calculator
    convs.push_back({{{"user", "d 34 plus 12"}, {"assistant", "34 plus 12 is <<34+12=46>>46."}}, "arithmetic"});
    em = evaluate_exact_match(model, tok, convs, 64, 0, 64, SamplingOptions(), CalculatorMode(true, true));
    CHECK(em.correct == 3 && em.calculator_repaired == 1 && em.calculator_calls == 2);

    // A Metaspace tokenizer (KoGPT2) puts "▁" in front of a text it encodes:
    // the appended result must still continue the answer without a space.
    std::string vocab = R"J("<s>":0,"</s>":1,"<usr>":2,"<pad>":3,"<sys>":4,"<unk>":5,"\u2581":6)J";
    int id = 7;
    for (char ch : std::string("abcdefghijklmnopqrstuvwxyz0123456789<>=*+-./"))
        vocab += ",\"" + std::string(1, ch) + "\":" + std::to_string(id++);
    vocab += ",\"=1\":" + std::to_string(id++);  // a token with the '=' of a call and a digit, as in KoGPT2
    const std::string json_text =
        R"J({"added_tokens":[{"id":0,"content":"<s>"},{"id":1,"content":"</s>"},{"id":2,"content":"<usr>"},)J"
        R"J({"id":3,"content":"<pad>"},{"id":4,"content":"<sys>"},{"id":5,"content":"<unk>"}],"normalizer":null,)J"
        R"J("pre_tokenizer":{"type":"Metaspace","replacement":"\u2581","add_prefix_space":true},)J"
        R"J("decoder":{"type":"Metaspace","replacement":"\u2581","add_prefix_space":true},)J"
        R"J("model":{"unk_token":"<unk>","vocab":{)J" + vocab + R"J(},"merges":["= 1"]}})J";
    const SpBpeTokenizer sp = SpBpeTokenizer::from_hf_json(json_text);
    CHECK(sp.decode({6}).empty() && sp.encode("12>>").size() == 5);  // "▁", "1", "2", ">", ">"
    ChatTokenizer mtok(std::unique_ptr<Tokenizer>(new SpBpeTokenizer(sp)), 2, 4, 1);
    ScriptedChat mmodel(mtok);
    std::vector<std::vector<int>> mp = {chat_prompt(mtok, {{"user", "a"}})};
    const size_t mlen = mp[0].size();
    on = generate_chat_answers(mmodel, mtok, mp, 64, greedy, rng, true, &calls, &failed);
    std::vector<int> mans(on[0].begin() + static_cast<std::ptrdiff_t>(mlen), on[0].end() - 1);
    CHECK(mtok.decode(mans) == "3 times 4 is <<3*4=12>>12." && calls[0] == 1);
    // Without the calculator the model writes "=1" as one token (its own 13).
    const std::vector<std::vector<int>> moff = generate_chat_answers(mmodel, mtok, mp, 64, greedy, rng, false);
    CHECK(std::find(moff[0].begin(), moff[0].end(), mtok.encode("=1").back()) != moff[0].end());
    // The repaired call also continues the answer exactly (no "▁" before it).
    mp = {chat_prompt(mtok, {{"user", "d 34 plus 12"}})};
    on = generate_chat_answers(mmodel, mtok, mp, 64, greedy, rng, CalculatorMode(true, true), &calls, &failed, &repaired);
    mans.assign(on[0].begin() + static_cast<std::ptrdiff_t>(mp[0].size()), on[0].end() - 1);
    CHECK(mtok.decode(mans) == "34 plus 12 is <<34+12=46>>46." && repaired[0] == 1);
    std::printf("  calculator calls in generation ok\n");
}

static void TestRequestSet(const std::string& dir) {
    std::printf("[request set]\n");
    CHECK(contains_term("The capital is Paris.", "paris"));
    CHECK(!contains_term("It is 14.", "4") && contains_term("It is 4.", "4") && contains_term("4+4", "4"));
    CHECK(!contains_term("Parisian", "paris") && contains_term("Paris!", "PARIS"));
    CHECK(contains_term(u8"\uc11c\uc6b8\uc740 \uc218\ub3c4", u8"\uc11c\uc6b8"));  // a particle may follow a Korean word
    CHECK(contains_term("x = -3", "-3") && !contains_term("", "a"));
    CHECK(contains_term("apple", "APPLE") && !contains_term("apple", "APPLE", true) && contains_term("APPLE", "APPLE", true));

    EvalRequest r;
    r.id = "t";
    r.reference = "The capital of France is Paris.";
    CHECK(check_answer(r, "anything") == Verdict::kUnchecked);
    r.include = {{"paris"}, {"france", "french"}};
    r.exclude = {"london"};
    CHECK(check_answer(r, "Paris is in France.") == Verdict::kCorrect);
    CHECK(check_answer(r, "The French capital: Paris") == Verdict::kCorrect);
    CHECK(check_answer(r, "Paris.") == Verdict::kPartly);
    CHECK(check_answer(r, "Berlin.") == Verdict::kWrong);
    CHECK(check_answer(r, "Paris, France, not London") == Verdict::kWrong);
    r.max_words = 3;
    CHECK(check_answer(r, "Paris, France.") == Verdict::kCorrect);
    CHECK(check_answer(r, "It is Paris in France.") == Verdict::kPartly);
    EvalRequest len;
    len.max_words = 2;
    CHECK(check_answer(len, "one two") == Verdict::kUnchecked && check_answer(len, "one two three") == Verdict::kWrong);
    EvalRequest ex;
    ex.exclude = {"no"};
    CHECK(check_answer(ex, "yes") == Verdict::kCorrect && check_answer(ex, "No.") == Verdict::kWrong);

    // Values of tools/answer_quality.py.
    CHECK(std::fabs(chrf("The capital is Paris.", "The capital of France is Paris.") - 58.505981660648466) < 1e-9);
    CHECK(std::fabs(chrf(u8"\uc11c\uc6b8\uc740 \ud55c\uad6d\uc758 \uc218\ub3c4\uc785\ub2c8\ub2e4",
                         u8"\ud55c\uad6d\uc758 \uc218\ub3c4\ub294 \uc11c\uc6b8\uc785\ub2c8\ub2e4.") -
                    37.655067461557515) < 1e-9);
    CHECK(std::fabs(chrf("ab", "abc") - 63.63636363636363) < 1e-9 && chrf("", "abc") == 0.0);
    CHECK(has_repeated_chars("abcdefghijXabcdefghij") && !has_repeated_chars("abcdefghijXabcdefghi"));

    const std::string path = dir + "/test_requests.jsonl";
    {
        std::ofstream f(path, std::ios::binary);
        f << "{\"id\": \"a\", \"category\": \"fact\", \"request\": \"Capital of France?\", "
             "\"reference\": \"Paris.\", \"include\": [[\"paris\"]], \"exclude\": [\"lyon\"], \"case_sensitive\": false}\r\n"
             "\n"
             "{\"id\": \"b\", \"request\": \"Write a line.\", \"reference\": \"A line.\", \"max_words\": 5}\n"
             "{\"id\": \"c\", \"category\": \"open\", \"request\": \"Tell a story.\", \"reference\": \"Once.\"}\n";
    }
    const std::vector<EvalRequest> reqs = read_request_set(path);
    CHECK(reqs.size() == 3 && reqs[0].category == "fact" && reqs[1].category == "all" && reqs[1].max_words == 5);
    CHECK(reqs[0].checked() && !reqs[1].checked() && !reqs[0].case_sensitive);
    CHECK(reqs[0].include.size() == 1 && reqs[0].exclude.size() == 1 && !reqs[2].checked());
    CHECK(file_fingerprint(path).size() == 16 && file_fingerprint(path) != file_fingerprint(dir + "/test_chat.jsonl"));
    const RequestSetResult res = score_answers(reqs, {"Paris.", "one two three four five six", "Once upon"}, {1, 1, 0});
    CHECK(res.all.total == 3 && res.all.correct == 1 && res.all.wrong == 1 && res.all.unchecked == 1);
    CHECK(res.all.unfinished == 1 && std::fabs(res.all.score() - 0.5) < 1e-12);
    CHECK(res.per_category.at("fact").correct == 1 && res.per_category.at("open").unchecked == 1);
    CHECK(std::fabs(res.items[0].chrf - 100.0) < 1e-9);
    {
        std::ofstream f(path, std::ios::binary);
        f << "{\"id\": \"a\", \"request\": \"x\", \"reference\": \"y\"}\n"
             "{\"id\": \"a\", \"request\": \"x\", \"reference\": \"y\"}\n";
    }
    bool threw = false;
    try {
        read_request_set(path);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find(":2: duplicate id") != std::string::npos;
    }
    CHECK(threw);
}

static void TestChatData(const std::string& dir) {
    std::printf("[chat data]\n");
    const std::string path = dir + "/test_chat.jsonl";
    {
        std::ofstream f(path, std::ios::binary);
        f << "{\"task\":\"rev\",\"messages\":[{\"role\":\"user\",\"content\":\"ab\"},"
             "{\"role\":\"assistant\",\"content\":\"ba\"}]}\r\n"
             "\r\n"
          << chat_to_json({{{"user", "a"}, {"assistant", "b"}, {"user", "ba"}, {"assistant", "ab"}}, ""}) << "\n";
    }
    const std::vector<Conversation> convs = read_chat_jsonl(path);
    CHECK(convs.size() == 2 && convs[0].task == "rev" && convs[1].task.empty());
    CHECK(convs[1].messages.size() == 4 && convs[1].messages[3].content == "ab");
    {
        std::ofstream f(path, std::ios::binary);
        f << "{\"messages\":[{\"role\":\"assistant\",\"content\":\"x\"}]}\n";
    }
    bool threw = false;
    try {
        read_chat_jsonl(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);  // must start with the user

    ChatTokenizer tok(std::unique_ptr<Tokenizer>(new CharTokenizer(CharTokenizer::build(chat_corpus_text(convs)))));
    const int U = tok.special_id(ChatTokenizer::kUser), A = tok.special_id(ChatTokenizer::kAssistant),
              E = tok.special_id(ChatTokenizer::kEnd), I = SoftmaxCrossEntropy::kIgnore;
    const int a = tok.encode("a")[0], b = tok.encode("b")[0];
    std::vector<int> ids;
    std::vector<char> ans;
    render_chat(tok, convs[0].messages, ids, ans);
    CHECK((ids == std::vector<int>{U, a, b, A, b, a, E}));
    CHECK((ans == std::vector<char>{0, 0, 0, 0, 1, 1, 1}));
    CHECK((chat_prompt(tok, {{"user", "ab"}}) == std::vector<int>{U, a, b, A}));
    {
        // Without the results of calls: what stands between '=' and the end of ">>".
        const std::string answer = "1+2 is <<1+2=3>>3, <<f(@1)=4 a>>4 a=b";
        const std::string trained = "1111111" "111111" "000" "111" "11111111" "00000" "111111" "1";  // the last: the end token
        for (const char* kind : {"char", "bpe", "bytebpe"}) {
            const ChatTokenizer t(build_tokenizer(kind, answer + "\n" + answer, std::string(kind) == "bytebpe" ? 262 : 22));
            std::vector<int> id;
            std::vector<char> train;
            render_chat(t, {{"user", "1"}, {"assistant", answer}}, id, train, true);
            size_t at = 0;
            bool same = true;
            for (size_t i = 3; i + 1 < id.size(); ++i) {  // after user, "1", assistant
                const size_t n = t.decode({id[i]}).size();
                bool all_given = true;  // a token is left out when all of it is a result
                for (size_t k = at; k < at + n; ++k) all_given = all_given && trained[k] == '0';
                same = same && train[i] == (all_given ? 0 : 1);
                at += n;
            }
            CHECK(same && at == answer.size() && train.back() == 1);
        }
    }

    std::vector<int> x, y;
    ChatDataset ds(tok, {convs[0]}, 8);
    ds.fixed_batch(0, 1, x, y);
    CHECK((x == std::vector<int>{U, a, b, A, b, a, E, E}));  // padded with <|end|>
    CHECK((y == std::vector<int>{I, I, I, b, a, E, I, I}));  // only the answer is trained
    CHECK(ds.trained_tokens() == 3 && ds.truncated() == 0);
    ChatDataset all(tok, {convs[0]}, 8, true);
    all.fixed_batch(0, 1, x, y);
    CHECK((y == std::vector<int>{a, b, A, b, a, E, I, I}));  // every next token except padding
    ChatDataset cut(tok, {convs[0]}, 4);
    cut.fixed_batch(0, 1, x, y);
    CHECK(cut.truncated() == 1 && (x == std::vector<int>{U, a, b, A}) && (y == std::vector<int>{I, I, I, b}));
    // Two turns: both answers are trained, the second request is not.
    ChatDataset two(tok, {convs[1]}, 16);
    CHECK(two.trained_tokens() == 2 + 3);  // "b"+<|end|>, "ab"+<|end|>
}

static void TestStopAndVocab() {
    std::printf("[stop tokens, extend_vocab]\n");
    for (int tie = 0; tie <= 1; ++tie) {
        GPTConfig c = SmallGPT(9, 16, 0, 0);
        c.tie_weights = tie;
        Rng rng(77 + tie);
        MiniGPT model(c, rng);
        model.set_training(false);
        SamplingOptions so;
        so.top_k = 1;
        Rng r1(1);
        const std::vector<int> free_run = generate(model, {1, 2}, 6, so, r1);
        so.stop_tokens = {free_run[3]};  // the second generated token
        Rng r2(1);
        const std::vector<int> stopped = generate(model, {1, 2}, 6, so, r2);
        const size_t first_stop =
            static_cast<size_t>(std::find(free_run.begin() + 2, free_run.end(), free_run[3]) - free_run.begin());
        CHECK(stopped.size() == first_stop + 1);
        CHECK(std::equal(stopped.begin(), stopped.end(), free_run.begin()));
        // Batched generation with stop tokens equals separate greedy runs.
        std::vector<std::vector<int>> prompts = {{1, 2}, {3}, {4, 5, 6}};
        Rng rb(1);
        std::vector<std::vector<int>> batch = generate_batch(model, prompts, 6, so, rb);
        for (size_t i = 0; i < prompts.size(); ++i) {
            Rng r(1);
            CHECK(batch[i] == generate(model, prompts[i], 6, so, r));
        }
        // Three new tokens: the logits of the old tokens do not change.
        Rng re(3);
        std::unique_ptr<MiniGPT> big = extend_vocab(model, 12, re);
        big->set_training(false);
        CHECK(big->vocab_size() == 12 && big->num_parameters() == model.num_parameters() + 3 * 16 * (tie ? 1 : 2));
        const Tensor l0 = model.next_token_logits({1, 2, 3});
        const Tensor l1 = big->next_token_logits({1, 2, 3});
        double worst = 0;
        for (size_t v = 0; v < 9; ++v) worst = std::fmax(worst, std::fabs(static_cast<double>(l0[v] - l1[v])));
        CHECK(worst == 0.0);
    }
}

// -ln softmax(logits)[target] for the reference sums of TestEvaluate.
static double RefNll(const Tensor& logits, int target) {
    const int V = static_cast<int>(logits.size());
    double mx = logits[0];
    for (int v = 1; v < V; ++v) mx = std::max(mx, static_cast<double>(logits[static_cast<size_t>(v)]));
    double s = 0;
    for (int v = 0; v < V; ++v) s += std::exp(static_cast<double>(logits[static_cast<size_t>(v)]) - mx);
    return mx + std::log(s) - static_cast<double>(logits[static_cast<size_t>(target)]);
}

// lm_eval: scoring every token in batched windows equals predicting each
// token on its own from next_token_logits(prefix), for GPT (stride 1: every
// token sees min(t, T) previous tokens) and the char MLP (left padding).
static void TestEvaluate() {
    std::printf("[evaluate_tokens]\n");
    const CharTokenizer tok = CharTokenizer::build("abcdefghijklm");  // V = 13
    Rng rd(5);
    std::vector<int> tokens(41);
    for (int& t : tokens) t = rd.randint(13);

    auto reference = [&](LanguageModel& m) {
        double nats = 0;
        for (size_t t = 1; t < tokens.size(); ++t) {
            std::vector<int> prefix(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(t));
            nats += RefNll(m.next_token_logits(prefix), tokens[t]);
        }
        return nats;
    };

    Rng rg(7);
    MiniGPT gpt(SmallGPT(13, 8, 0, 100), rg);  // dropout: evaluate_tokens must switch it off
    gpt.set_training(false);
    const double ref_gpt = reference(gpt);
    gpt.set_training(true);
    EvalOptions o1;
    o1.stride = 1;
    o1.batch = 5;
    const EvalResult g1 = evaluate_tokens(gpt, tok, tokens, o1);
    std::printf("  gpt stride 1: %.6f nats vs reference %.6f\n", g1.nats, ref_gpt);
    CHECK(g1.tokens == tokens.size() - 1);
    CHECK(g1.characters == g1.tokens);  // one character per token
    CHECK_NEAR(g1.nats, ref_gpt, 1e-4 * ref_gpt);
    CHECK(gpt.training());  // mode restored

    // Every stride scores every token once; non-overlapping windows give
    // the early tokens of each window less context, so a higher loss.
    for (int stride : {0, 3, 7, 8}) {
        EvalOptions o;
        o.stride = stride;
        o.batch = 2;
        const EvalResult g = evaluate_tokens(gpt, tok, tokens, o);
        CHECK(g.tokens == tokens.size() - 1);
        CHECK(g.nats > 0);
    }
    // The memory budget only lowers the windows per pass; the sum is the
    // same, bit for bit (every window is computed on its own). A small model
    // keeps the requested batch under the default budget.
    {
        EvalOptions wide, tight;
        wide.batch = tight.batch = 8;
        wide.max_gib = 0;        // no limit
        tight.max_gib = 1e-9;    // one window per pass
        const EvalResult a = evaluate_tokens(gpt, tok, tokens, wide);
        const EvalResult b = evaluate_tokens(gpt, tok, tokens, tight);
        CHECK(a.batch == 8 && b.batch == 1);
        CHECK(a.nats == b.nats && a.tokens == b.tokens);
        CHECK(evaluate_tokens(gpt, tok, tokens).batch == 16);
    }
    // Shorter than the context: one window, the same as stride 1.
    const std::vector<int> few(tokens.begin(), tokens.begin() + 6);
    EvalOptions o2;
    o2.stride = 1;
    CHECK_NEAR(evaluate_tokens(gpt, tok, few).nats, evaluate_tokens(gpt, tok, few, o2).nats, 1e-5);

    CharMLPConfig mc;
    mc.vocab_size = 13;
    mc.context = 4;
    mc.embd = 6;
    mc.hidden = 20;
    Rng rm(9);
    CharMLP mlp(mc, rm);
    const double ref_mlp = reference(mlp);
    EvalOptions o3;
    o3.batch = 1;  // 16 rows per pass: several passes over 40 targets
    const EvalResult m = evaluate_tokens(mlp, tok, tokens, o3);
    std::printf("  char mlp: %.6f nats vs reference %.6f\n", m.nats, ref_mlp);
    CHECK(m.tokens == tokens.size() - 1);
    CHECK_NEAR(m.nats, ref_mlp, 1e-4 * ref_mlp);
    CHECK_NEAR(m.perplexity(), std::exp(m.nats / 40.0), 1e-9 * m.perplexity());
    CHECK_NEAR(m.bits_per_char(), m.nats / 40.0 / std::log(2.0), 1e-12);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    TestEvaluate();
    TestJson();
    TestChatTokenizer(dir);
    TestSpBpe();
    TestChatData(dir);
    TestRequestSet(dir);
    TestCalculator();
    TestStopAndVocab();
    TestAttentionExport(dir);
    TestUtf8();
    TestBatches();
    TestCheckpoint(dir);
    TestCausality(dir);
    TestKVCache(0);
    TestKVCache(1);
    TestTrainState(dir);
    TestDropoutModes();
    TestRopeSlidingCache();
    TestBatchGeneration();
    TestBatchedPrefill();
    TestBpe(dir);
    TestTopP();
    TestSamplingFastPaths();
    TestRepetitionControls();
    TestByteBpe(dir);
    TestGpt2Import(dir);
    TestCheckpointV1(dir);
    return test::finish("test_lm");
}
