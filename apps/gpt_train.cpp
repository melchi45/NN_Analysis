// Stage 5: train a small GPT (character level) on a UTF-8 text file.
//
//   gpt_train --text data/sample.txt --steps 2000
//
// Each step samples B random sequences of T characters and trains the model
// to predict the next character at every position (B*T predictions/step).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>

#include "nn/args.h"
#include "nn/data/text_dataset.h"
#include "nn/data/tokenizer.h"
#include "nn/loss.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"

using namespace nn;

namespace {

void PrintUsage() {
    std::cout <<
        "usage: gpt_train [options]\n"
        "  --text FILE          UTF-8 training text             [data/sample.txt]\n"
        "  --block N            context length T                [64]\n"
        "  --layers N           transformer blocks              [4]\n"
        "  --heads N            attention heads                 [4]\n"
        "  --embd N             embedding size C                [64]\n"
        "  --batch N            sequences per step B            [16]\n"
        "  --steps N            training steps                  [2000]\n"
        "  --lr X               peak learning rate (AdamW)      [0.001]\n"
        "  --warmup N           linear warmup steps             [100]\n"
        "  --weight-decay X     AdamW weight decay              [0.1]\n"
        "  --grad-clip X        max global gradient norm        [1.0]\n"
        "  --eval-every N       evaluate every N steps          [100]\n"
        "  --eval-batches N     batches per evaluation          [8]\n"
        "  --save FILE          best (lowest val loss) checkpoint [gpt.ckpt]\n"
        "  --log FILE           CSV step,lr,train_loss,val_loss,tokens_per_s [gpt_log.csv]\n"
        "  --prompt TEXT        prompt for the final sample     [\"The \"]\n"
        "  --sample-tokens N    characters to generate          [400]\n"
        "  --temperature X      sampling temperature            [0.8]\n"
        "  --top-k N            top-k sampling (0 = off)        [0]\n"
        "  --target-val-loss X  exit code 1 if best val loss is above X\n"
        "  --seed N             random seed                     [1]\n";
}

double Evaluate(MiniGPT& model, const TextDataset& ds, TextDataset::Split split, int B, int T,
                int batches) {
    Rng rng(4242);  // same batches every evaluation
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    double sum = 0;
    for (int i = 0; i < batches; ++i) {
        ds.sequence_batch(split, B, T, rng, x, y);
        sum += ce.forward(model.forward(x, B, T), y);
    }
    return sum / batches;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help")) {
        PrintUsage();
        return 0;
    }
    std::string text;
    try {
        text = read_text_file(args.str("text", "data/sample.txt"));
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
    CharTokenizer tok = CharTokenizer::build(text);
    TextDataset ds(tok.encode(text), 0.1);

    GPTConfig cfg;
    cfg.vocab_size = tok.vocab_size();
    cfg.block_size = args.i("block", 64);
    cfg.n_layer = args.i("layers", 4);
    cfg.n_head = args.i("heads", 4);
    cfg.n_embd = args.i("embd", 64);
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
    MiniGPT model(cfg, rng);

    const int B = args.i("batch", 16);
    const int T = cfg.block_size;
    const int steps = args.i("steps", 2000);
    const int warmup = args.i("warmup", 100);
    const int eval_every = args.i("eval-every", 100);
    const int eval_batches = args.i("eval-batches", 8);
    const real lr = static_cast<real>(args.d("lr", 0.001));
    const real clip = static_cast<real>(args.d("grad-clip", 1.0));
    AdamW opt(model.parameters(), lr, real(0.9), real(0.95), real(1e-8),
              static_cast<real>(args.d("weight-decay", 0.1)));

    std::printf("characters %zu (train %zu / val %zu), vocabulary %d, threads %d\n", text.size(),
                ds.train_size(), ds.val_size(), tok.vocab_size(), ops::num_threads());
    std::printf("model gpt: block %d, layers %d, heads %d, embd %d, parameters %zu\n", cfg.block_size,
                cfg.n_layer, cfg.n_head, cfg.n_embd, model.num_parameters());
    std::printf("uniform-guess loss ln(V) = %.4f\n", std::log(static_cast<double>(tok.vocab_size())));

    const std::string ckpt = args.str("save", "gpt.ckpt");
    std::ofstream log(args.str("log", "gpt_log.csv"));
    log << "step,lr,train_loss,val_loss,tokens_per_s\n";
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    double best_val = 1e30, last_train = 0;
    int best_step = 0;
    long long tokens = 0;
    double train_secs = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step <= steps; ++step) {
        const real cur_lr = cosine_lr(step, warmup, steps, lr, lr * real(0.1));
        if (step % eval_every == 0 || step == steps) {
            const double tr = Evaluate(model, ds, TextDataset::kTrain, B, T, eval_batches);
            const double val = Evaluate(model, ds, TextDataset::kVal, B, T, eval_batches);
            const double tps = train_secs > 0 ? static_cast<double>(tokens) / train_secs : 0.0;
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("step %5d  lr %.5f  train %.4f  val %.4f  %7.0f tok/s  (%.0fs)\n", step, cur_lr,
                        tr, val, tps, secs);
            std::fflush(stdout);
            log << step << "," << cur_lr << "," << tr << "," << val << "," << tps << "\n";
            log.flush();
            if (val < best_val) {
                best_val = val;
                best_step = step;
                save_language_model(ckpt, model, tok);
            }
        }
        if (step == steps) break;
        const auto s0 = std::chrono::steady_clock::now();
        opt.set_lr(cur_lr);
        ds.sequence_batch(TextDataset::kTrain, B, T, rng, x, y);
        opt.zero_grad();
        last_train = ce.forward(model.forward(x, B, T), y);
        model.backward(ce.backward());
        clip_grad_norm(model.parameters(), clip);
        opt.step();
        train_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        tokens += static_cast<long long>(B) * T;
    }
    (void)last_train;
    std::printf("best val loss %.4f at step %d -> saved %s\n", best_val, best_step, ckpt.c_str());
    std::printf("average training throughput %.0f tokens/s\n",
                train_secs > 0 ? static_cast<double>(tokens) / train_secs : 0.0);

    CharTokenizer best_tok;
    std::unique_ptr<LanguageModel> best = load_language_model(ckpt, best_tok);
    SamplingOptions so;
    so.temperature = static_cast<real>(args.d("temperature", 0.8));
    so.top_k = args.i("top-k", 0);
    std::vector<int> out = generate(*best, tok.encode(args.str("prompt", "The "), true),
                                    args.i("sample-tokens", 400), so, rng);
    std::printf("---- sample ----\n%s\n----------------\n", tok.decode(out).c_str());

    if (args.has("target-val-loss") && best_val > args.d("target-val-loss", 0.0)) {
        std::printf("val loss %.4f is above the target %.4f\n", best_val, args.d("target-val-loss", 0.0));
        return 1;
    }
    return 0;
}
