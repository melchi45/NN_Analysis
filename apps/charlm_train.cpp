// Stage 4: train a character-level MLP language model on a text file.
//
//   charlm_train --text data/sample.txt --steps 3000
//
// Every step: take B random windows of `context` characters, predict the
// following character, minimize softmax cross-entropy with AdamW.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>

#include "nn/args.h"
#include "nn/data/bpe_tokenizer.h"
#include "nn/data/text_dataset.h"
#include "nn/data/tokenizer.h"
#include "nn/loss.h"
#include "nn/models/char_mlp.h"
#include "nn/optim.h"
#include "nn/train_state.h"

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
        "  --log FILE           CSV step,lr,train_loss,val_loss,elapsed_s [charlm_log.csv]\n"
        "  --prompt TEXT        prompt for the final sample    [\"The \"]\n"
        "  --sample-tokens N    characters to generate         [300]\n"
        "  --temperature X      sampling temperature           [0.8]\n"
        "  --target-val-loss X  exit code 1 if final val loss is above X\n"
        "  --tokenizer K        char | bpe | bytebpe           [char]\n"
        "  --vocab N            target vocabulary size for bpe and bytebpe\n"
        "                       (bytebpe: 256 bytes + merges)  [256]\n"
        "  --grad-accum N       micro-batches per optimizer step [1]\n"
        "  --state FILE         save the full training state at every evaluation\n"
        "  --resume             continue from --state FILE (bit-identical)\n"
        "  --stop-after N       stop at the first evaluation at or after step N\n"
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
    std::unique_ptr<Tokenizer> tok;
    try {
        const auto t_tok = std::chrono::steady_clock::now();
        tok = build_tokenizer(args.str("tokenizer", "char"), text, args.i("vocab", 256));
        if (tok->kind() != "char")
            std::printf("tokenizer %s trained in %.2f s (vocabulary %d)\n", tok->kind().c_str(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tok).count(),
                        tok->vocab_size());
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
    TextDataset ds(tok->encode(text), 0.1);

    CharMLPConfig cfg;
    cfg.vocab_size = tok->vocab_size();
    cfg.context = args.i("context", 8);
    cfg.embd = args.i("embd", 24);
    cfg.hidden = args.i("hidden", 256);
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
    CharMLP model(cfg, rng);

    const int B = args.i("batch", 64);
    const int accum = std::max(1, args.i("grad-accum", 1));
    const int steps = args.i("steps", 3000);
    const int eval_every = args.i("eval-every", 250);
    const int eval_batches = args.i("eval-batches", 20);
    const real lr = static_cast<real>(args.d("lr", 0.003));
    AdamW opt(model.parameters(), lr, real(0.9), real(0.999), real(1e-8),
              static_cast<real>(args.d("weight-decay", 0.01)));
    const std::string state_path = args.str("state", "");
    const int stop_after = args.i("stop-after", -1);

    std::printf("characters %zu (train %zu / val %zu tokens), tokenizer %s, vocabulary %d\n", text.size(),
                ds.train_size(), ds.val_size(), tok->kind().c_str(), tok->vocab_size());
    std::printf("model char_mlp: context %d, embd %d, hidden %d, parameters %zu\n", cfg.context,
                cfg.embd, cfg.hidden, model.num_parameters());
    std::printf("uniform-guess loss ln(V) = %.4f\n", std::log(static_cast<double>(tok->vocab_size())));

    TrainProgress prog;
    bool resumed = false;
    if (args.has("resume")) {
        if (state_path.empty()) {
            std::cerr << "--resume needs --state FILE\n";
            return 2;
        }
        try {
            load_train_state(state_path, prog, rng, model.parameters(), opt);
        } catch (const std::exception& e) {
            std::cerr << "cannot resume: " << e.what() << "\n";
            return 2;
        }
        resumed = true;
        std::printf("resumed from %s at step %lld (best val %.4f at step %d)\n", state_path.c_str(),
                    prog.step, prog.best_val, prog.best_step);
    }

    std::ofstream log(args.str("log", "charlm_log.csv"), resumed ? std::ios::app : std::ios::trunc);
    if (!resumed) log << "step,lr,train_loss,val_loss,elapsed_s\n";
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    const std::string ckpt = args.str("save", "charlm.ckpt");
    const auto t0 = std::chrono::steady_clock::now();
    const long long first = prog.step;
    for (long long step = first; step <= steps; ++step) {
        const real cur_lr = cosine_lr(step, steps / 20, steps, lr, lr * real(0.1));
        const bool eval_due = step % eval_every == 0 || step == steps;
        if (eval_due && !(resumed && step == first)) {
            const double tr = Evaluate(model, ds, TextDataset::kTrain, B, cfg.context, eval_batches);
            const double val = Evaluate(model, ds, TextDataset::kVal, B, cfg.context, eval_batches);
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("step %5lld  lr %.5f  train %.4f  val %.4f  (%.1fs)\n", step, cur_lr, tr, val, secs);
            log << step << "," << cur_lr << "," << tr << "," << val << "," << secs << "\n";
            log.flush();
            // Early stopping by checkpoint: keep the weights with the best
            // validation loss (on a small text the model starts to memorize).
            if (val < prog.best_val) {
                prog.best_val = val;
                prog.best_step = static_cast<int>(step);
                save_language_model(ckpt, model, *tok);
            }
            if (!state_path.empty()) {
                prog.step = step;
                save_train_state(state_path, prog, rng, model.parameters(), opt);
            }
            if (stop_after >= 0 && step >= stop_after && step < steps) {
                std::printf("stopping after step %lld; continue with --resume --state %s\n", step,
                            state_path.empty() ? "FILE" : state_path.c_str());
                std::printf("weights checksum %016llx\n", parameter_checksum(model.parameters()));
                return 0;
            }
        }
        if (step == steps) break;
        opt.set_lr(cur_lr);
        opt.zero_grad();
        for (int a = 0; a < accum; ++a) {  // gradient accumulation
            ds.window_batch(TextDataset::kTrain, B, cfg.context, rng, x, y);
            ce.forward(model.forward(x, B), y);
            Tensor d = ce.backward();
            if (accum > 1)
                for (size_t i = 0; i < d.size(); ++i) d[i] /= static_cast<real>(accum);
            model.backward(d);
        }
        clip_grad_norm(model.parameters(), real(1.0));
        opt.step();
    }
    std::printf("best val loss %.4f at step %d -> saved %s\n", prog.best_val, prog.best_step, ckpt.c_str());
    std::printf("weights checksum %016llx\n", parameter_checksum(model.parameters()));

    // Sample from the best checkpoint
    std::unique_ptr<Tokenizer> best_tok;
    std::unique_ptr<LanguageModel> best = load_language_model(ckpt, best_tok);
    SamplingOptions so;
    so.temperature = static_cast<real>(args.d("temperature", 0.8));
    const std::string prompt = args.str("prompt", "The ");
    std::vector<int> out = generate(*best, tok->encode(prompt, true), args.i("sample-tokens", 300), so, rng);
    std::printf("---- sample ----\n%s\n----------------\n", tok->decode(out).c_str());

    if (args.has("target-val-loss") && prog.best_val > args.d("target-val-loss", 0.0)) {
        std::printf("val loss %.4f is above the target %.4f\n", prog.best_val, args.d("target-val-loss", 0.0));
        return 1;
    }
    return 0;
}
