// Stage 5: train a small GPT (character level) on a UTF-8 text file.
//
//   gpt_train --text data/sample.txt --steps 2000
//
// Each step samples B random sequences of T characters and trains the model
// to predict the next character at every position (B*T predictions/step).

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
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/train_state.h"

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
        "  --grad-accum N       micro-batches per optimizer step [1]\n"
        "  --tie-weights        share wte with the output head\n"
        "  --dropout X          dropout on embeddings, attention, residuals [0]\n"
        "  --rope               rotary position embeddings instead of wpe\n"
        "  --tokenizer K        char | bpe                       [char]\n"
        "  --vocab N            target vocabulary size for bpe  [256]\n"
        "  --eval-every N       evaluate every N steps          [100]\n"
        "  --eval-batches N     batches per evaluation          [8]\n"
        "  --save FILE          best (lowest val loss) checkpoint [gpt.ckpt]\n"
        "  --log FILE           CSV step,lr,train_loss,val_loss,tokens_per_s,elapsed_s [gpt_log.csv]\n"
        "  --prompt TEXT        prompt for the final sample     [\"The \"]\n"
        "  --sample-tokens N    characters to generate          [400]\n"
        "  --temperature X      sampling temperature            [0.8]\n"
        "  --top-k N            top-k sampling (0 = off)        [0]\n"
        "  --target-val-loss X  exit code 1 if best val loss is above X\n"
        "  --state FILE         save the full training state at every evaluation\n"
        "  --resume             continue from --state FILE (bit-identical to an uninterrupted run)\n"
        "  --stop-after N       stop at the first evaluation at or after step N (needs --state)\n"
        "  --seed N             random seed                     [1]\n";
}

double Evaluate(MiniGPT& model, const TextDataset& ds, TextDataset::Split split, int B, int T,
                int batches) {
    Rng rng(4242);  // same batches every evaluation
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    double sum = 0;
    model.set_training(false);  // no dropout while measuring
    for (int i = 0; i < batches; ++i) {
        ds.sequence_batch(split, B, T, rng, x, y);
        sum += ce.forward(model.forward(x, B, T), y);
    }
    model.set_training(true);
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
        tok = build_tokenizer(args.str("tokenizer", "char"), text, args.i("vocab", 256));
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
    TextDataset ds(tok->encode(text), 0.1);
    const double cpt = chars_per_token(*tok, text);

    GPTConfig cfg;
    cfg.vocab_size = tok->vocab_size();
    cfg.block_size = args.i("block", 64);
    cfg.n_layer = args.i("layers", 4);
    cfg.n_head = args.i("heads", 4);
    cfg.n_embd = args.i("embd", 64);
    cfg.tie_weights = args.has("tie-weights") ? 1 : 0;
    cfg.dropout_permille = static_cast<int>(args.d("dropout", 0.0) * 1000.0 + 0.5);
    cfg.rope = args.has("rope") ? 1 : 0;
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
    MiniGPT model(cfg, rng);
    model.set_dropout_rng(&rng);  // training RNG: keeps --resume exact
    model.set_training(true);

    const int B = args.i("batch", 16);
    const int T = cfg.block_size;
    const int accum = std::max(1, args.i("grad-accum", 1));
    const int steps = args.i("steps", 2000);
    const int warmup = args.i("warmup", 100);
    const int eval_every = args.i("eval-every", 100);
    const int eval_batches = args.i("eval-batches", 8);
    const real lr = static_cast<real>(args.d("lr", 0.001));
    const real clip = static_cast<real>(args.d("grad-clip", 1.0));
    AdamW opt(model.parameters(), lr, real(0.9), real(0.95), real(1e-8),
              static_cast<real>(args.d("weight-decay", 0.1)));
    const std::string state_path = args.str("state", "");
    const int stop_after = args.i("stop-after", -1);

    std::printf("text %zu bytes; tokenizer %s, vocabulary %d, %.3f characters/token; tokens train %zu / val %zu; threads %d\n",
                text.size(), tok->kind().c_str(), tok->vocab_size(), cpt, ds.train_size(), ds.val_size(),
                ops::num_threads());
    std::printf("model gpt: block %d, layers %d, heads %d, embd %d, tied %d, dropout %.3f, rope %d, parameters %zu\n",
                cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.tie_weights,
                cfg.dropout_permille / 1000.0, cfg.rope, model.num_parameters());
    std::printf("batch %d x grad-accum %d = %d sequences (%d tokens) per optimizer step\n", B, accum,
                B * accum, B * accum * T);
    std::printf("uniform-guess loss ln(V) = %.4f\n", std::log(static_cast<double>(tok->vocab_size())));

    // ----- resume ---------------------------------------------------------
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

    const std::string ckpt = args.str("save", "gpt.ckpt");
    std::ofstream log(args.str("log", "gpt_log.csv"), resumed ? std::ios::app : std::ios::trunc);
    if (!resumed) log << "step,lr,train_loss,val_loss,tokens_per_s,elapsed_s\n";
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    long long tokens = 0;
    double train_secs = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const long long first = prog.step;
    for (long long step = first; step <= steps; ++step) {
        const real cur_lr = cosine_lr(step, warmup, steps, lr, lr * real(0.1));
        const bool eval_due = step % eval_every == 0 || step == steps;
        // When resuming, the evaluation of the first step was already done
        // (and logged) by the run that saved the state.
        if (eval_due && !(resumed && step == first)) {
            const double tr = Evaluate(model, ds, TextDataset::kTrain, B, T, eval_batches);
            const double val = Evaluate(model, ds, TextDataset::kVal, B, T, eval_batches);
            const double tps = train_secs > 0 ? static_cast<double>(tokens) / train_secs : 0.0;
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("step %5lld  lr %.5f  train %.4f  val %.4f  %7.0f tok/s  (%.0fs)\n", step, cur_lr,
                        tr, val, tps, secs);
            std::fflush(stdout);
            log << step << "," << cur_lr << "," << tr << "," << val << "," << tps << "," << secs << "\n";
            log.flush();
            if (val < prog.best_val) {
                prog.best_val = val;
                prog.best_step = static_cast<int>(step);
                save_language_model(ckpt, model, *tok);
            }
            if (!state_path.empty()) {
                prog.step = step;  // a resumed run continues here, after this evaluation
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
        const auto s0 = std::chrono::steady_clock::now();
        opt.set_lr(cur_lr);
        opt.zero_grad();
        // Gradient accumulation: `accum` micro-batches add their gradients
        // (backward() accumulates), each scaled by 1/accum, so the update is
        // the average over B*accum sequences with the memory of B sequences.
        for (int a = 0; a < accum; ++a) {
            ds.sequence_batch(TextDataset::kTrain, B, T, rng, x, y);
            ce.forward(model.forward(x, B, T), y);
            Tensor dlogits = ce.backward();
            if (accum > 1) {
                const real s = real(1) / static_cast<real>(accum);
                for (size_t i = 0; i < dlogits.size(); ++i) dlogits[i] *= s;
            }
            model.backward(dlogits);
        }
        clip_grad_norm(model.parameters(), clip);
        opt.step();
        train_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        tokens += static_cast<long long>(B) * T * accum;
    }
    const double best_val = prog.best_val;
    std::printf("best val loss %.4f at step %d -> saved %s\n", best_val, prog.best_step, ckpt.c_str());
    std::printf("best val loss per character %.4f (%.3f characters/token)\n", best_val / cpt, cpt);
    std::printf("average training throughput %.0f tokens/s\n",
                train_secs > 0 ? static_cast<double>(tokens) / train_secs : 0.0);
    std::printf("weights checksum %016llx\n", parameter_checksum(model.parameters()));

    std::unique_ptr<Tokenizer> best_tok;
    std::unique_ptr<LanguageModel> best = load_language_model(ckpt, best_tok);
    SamplingOptions so;
    so.temperature = static_cast<real>(args.d("temperature", 0.8));
    so.top_k = args.i("top-k", 0);
    std::vector<int> out = generate(*best, tok->encode(args.str("prompt", "The "), true),
                                    args.i("sample-tokens", 400), so, rng);
    std::printf("---- sample ----\n%s\n----------------\n", tok->decode(out).c_str());

    if (args.has("target-val-loss") && best_val > args.d("target-val-loss", 0.0)) {
        std::printf("val loss %.4f is above the target %.4f\n", best_val, args.d("target-val-loss", 0.0));
        return 1;
    }
    return 0;
}
