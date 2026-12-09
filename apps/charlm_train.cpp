// Stage 4: train a character-level MLP language model on a text file.
//
//   charlm_train --text data/sample.txt --steps 3000
//
// Every step: take B random windows of `context` characters, predict the
// following character, minimize softmax cross-entropy with AdamW.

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
#include "nn/models/char_mlp.h"
#include "nn/optim.h"

using namespace nn;

namespace {

void PrintUsage() {
    std::cout <<
        "usage: charlm_train [options]\n"
        "  --text FILE          UTF-8 training text            [data/sample.txt]\n"
        "  --context N          characters of context          [8]\n"
        "  --embd N             embedding size per character   [24]\n"
        "  --hidden N           hidden units                   [256]\n"
        "  --batch N            windows per step               [64]\n"
        "  --steps N            training steps                 [3000]\n"
        "  --lr X               peak AdamW learning rate        [0.003]\n"
        "  --weight-decay X     AdamW weight decay             [0.01]\n"
        "  --eval-every N       evaluate every N steps         [250]\n"
        "  --eval-batches N     batches per evaluation         [20]\n"
        "  --save FILE          best (lowest val loss) checkpoint [charlm.ckpt]\n"
        "  --log FILE           CSV step,lr,train_loss,val_loss [charlm_log.csv]\n"
        "  --prompt TEXT        prompt for the final sample    [\"The \"]\n"
        "  --sample-tokens N    characters to generate         [300]\n"
        "  --temperature X      sampling temperature           [0.8]\n"
        "  --target-val-loss X  exit code 1 if final val loss is above X\n"
        "  --seed N             random seed                    [1]\n";
}

double Evaluate(CharMLP& model, const TextDataset& ds, TextDataset::Split split, int B, int n,
                int batches) {
    Rng rng(12345);  // fixed windows -> comparable numbers between evaluations
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    double sum = 0;
    for (int i = 0; i < batches; ++i) {
        ds.window_batch(split, B, n, rng, x, y);
        sum += ce.forward(model.forward(x, B), y);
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

    CharMLPConfig cfg;
    cfg.vocab_size = tok.vocab_size();
    cfg.context = args.i("context", 8);
    cfg.embd = args.i("embd", 24);
    cfg.hidden = args.i("hidden", 256);
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
    CharMLP model(cfg, rng);

    const int B = args.i("batch", 64);
    const int steps = args.i("steps", 3000);
    const int eval_every = args.i("eval-every", 250);
    const int eval_batches = args.i("eval-batches", 20);
    const real lr = static_cast<real>(args.d("lr", 0.003));
    AdamW opt(model.parameters(), lr, real(0.9), real(0.999), real(1e-8),
              static_cast<real>(args.d("weight-decay", 0.01)));

    std::printf("characters %zu (train %zu / val %zu), vocabulary %d\n", text.size(), ds.train_size(),
                ds.val_size(), tok.vocab_size());
    std::printf("model char_mlp: context %d, embd %d, hidden %d, parameters %zu\n", cfg.context,
                cfg.embd, cfg.hidden, model.num_parameters());
    std::printf("uniform-guess loss ln(V) = %.4f\n", std::log(static_cast<double>(tok.vocab_size())));

    std::ofstream log(args.str("log", "charlm_log.csv"));
    log << "step,lr,train_loss,val_loss\n";
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    double val = 0, best_val = 1e30;
    int best_step = 0;
    const std::string ckpt = args.str("save", "charlm.ckpt");
    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step <= steps; ++step) {
        const real cur_lr = cosine_lr(step, steps / 20, steps, lr, lr * real(0.1));
        if (step % eval_every == 0 || step == steps) {
            const double tr = Evaluate(model, ds, TextDataset::kTrain, B, cfg.context, eval_batches);
            val = Evaluate(model, ds, TextDataset::kVal, B, cfg.context, eval_batches);
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("step %5d  lr %.5f  train %.4f  val %.4f  (%.1fs)\n", step, cur_lr, tr, val, secs);
            log << step << "," << cur_lr << "," << tr << "," << val << "\n";
            // Early stopping by checkpoint: keep the weights with the best
            // validation loss (on a small text the model starts to memorize).
            if (val < best_val) {
                best_val = val;
                best_step = step;
                save_language_model(ckpt, model, tok);
            }
        }
        if (step == steps) break;
        opt.set_lr(cur_lr);
        ds.window_batch(TextDataset::kTrain, B, cfg.context, rng, x, y);
        opt.zero_grad();
        ce.forward(model.forward(x, B), y);
        model.backward(ce.backward());
        clip_grad_norm(model.parameters(), real(1.0));
        opt.step();
    }
    std::printf("best val loss %.4f at step %d -> saved %s\n", best_val, best_step, ckpt.c_str());

    // Sample from the best checkpoint
    CharTokenizer best_tok;
    std::unique_ptr<LanguageModel> best = load_language_model(ckpt, best_tok);
    SamplingOptions so;
    so.temperature = static_cast<real>(args.d("temperature", 0.8));
    const std::string prompt = args.str("prompt", "The ");
    std::vector<int> out = generate(*best, tok.encode(prompt, true), args.i("sample-tokens", 300), so, rng);
    std::printf("---- sample ----\n%s\n----------------\n", tok.decode(out).c_str());

    if (args.has("target-val-loss") && best_val > args.d("target-val-loss", 0.0)) {
        std::printf("val loss %.4f is above the target %.4f\n", best_val, args.d("target-val-loss", 0.0));
        return 1;
    }
    return 0;
}
