// Preference tuning with DPO (M6 phase 2) of a chat checkpoint.
//
//   lm_chat --ckpt sft.ckpt --eval train.jsonl --pairs-out pairs.jsonl   (rejected = own mistakes)
//   dpo_train --ckpt sft.ckpt --pairs pairs.jsonl --pairs-val val_pairs.jsonl --save dpo.ckpt
//
// The checkpoint is both the starting point and the frozen reference model:
// the reference log-probabilities of every pair are computed once, before the
// first step, so no second copy of the model is kept. Each step trains on
// `--batch` pairs (2 x batch rows: the chosen answers, then the rejected ones)
// with the DPO loss of nn/loss.h; --sft-weight adds the cross-entropy of the
// chosen answers. The checkpoint with the lowest validation DPO loss is saved.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/args.h"
#include "nn/data/chat.h"
#include "nn/loss.h"
#include "nn/models/language_model.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"

using namespace nn;

namespace {

void PrintUsage() {
    std::cout << "usage: dpo_train --ckpt CKPT --pairs FILE [options]\n"
                 "  --ckpt CKPT        chat checkpoint (gpt_train --chat): start and reference model\n"
                 "  --pairs FILE       JSON Lines pairs: messages, chosen, rejected\n"
                 "  --pairs-val FILE   validation pairs [last 10% of --pairs]\n"
                 "  --beta X           DPO temperature beta                 [0.1]\n"
                 "  --sft-weight X     add X * cross-entropy of the chosen answers [0]\n"
                 "  --block N          training window (<= the checkpoint's block) [checkpoint]\n"
                 "  --batch N          pairs per step                       [8]\n"
                 "  --steps N          optimizer steps                      [200]\n"
                 "  --lr X / --warmup N  peak learning rate, warmup steps   [1e-5 / 20]\n"
                 "  --weight-decay X / --grad-clip X                        [0 / 1.0]\n"
                 "  --eval-every N     evaluation interval                  [50]\n"
                 "  --save FILE        checkpoint with the lowest validation loss [dpo.ckpt]\n"
                 "  --log FILE         step,lr,train_loss,val_loss,val_accuracy,val_margin,chosen,rejected,elapsed_s\n"
                 "  --seed N           random seed                          [1]\n";
}

struct PairData {
    std::unique_ptr<ChatDataset> chosen, rejected;
    std::vector<double> ref;  // 2 per pair: ref[2k] chosen, ref[2k+1] rejected
    size_t size() const { return chosen->size(); }
};

// x, y for the pairs idx: the chosen rows, then the rejected rows.
void PairBatch(const PairData& d, const std::vector<size_t>& idx, std::vector<int>& x, std::vector<int>& y) {
    std::vector<int> xr, yr;
    d.chosen->rows(idx, x, y);
    d.rejected->rows(idx, xr, yr);
    x.insert(x.end(), xr.begin(), xr.end());
    y.insert(y.end(), yr.begin(), yr.end());
}

std::vector<double> RefOf(const PairData& d, const std::vector<size_t>& idx) {
    std::vector<double> r(2 * idx.size());
    for (size_t b = 0; b < idx.size(); ++b) {
        r[b] = d.ref[2 * idx[b]];
        r[idx.size() + b] = d.ref[2 * idx[b] + 1];
    }
    return r;
}

std::vector<size_t> Range(size_t first, size_t n, size_t total) {
    std::vector<size_t> idx;
    for (size_t k = first; k < std::min(first + n, total); ++k) idx.push_back(k);
    return idx;
}

// Sequence log-probabilities of every pair under the model as it is now.
void ComputeRef(MiniGPT& model, PairData& d, int P, int T) {
    d.ref.assign(2 * d.size(), 0.0);
    std::vector<int> x, y;
    for (size_t first = 0; first < d.size(); first += static_cast<size_t>(P)) {
        const std::vector<size_t> idx = Range(first, static_cast<size_t>(P), d.size());
        PairBatch(d, idx, x, y);
        const int S = static_cast<int>(2 * idx.size());
        const std::vector<double> s = sequence_logprobs(model.forward(x, S, T), y, T);
        for (size_t b = 0; b < idx.size(); ++b) {
            d.ref[2 * idx[b]] = s[b];
            d.ref[2 * idx[b] + 1] = s[idx.size() + b];
        }
    }
}

struct Eval {
    double loss = 0, accuracy = 0, margin = 0, chosen = 0, rejected = 0;  // chosen/rejected: mean s - ref
};

Eval Evaluate(MiniGPT& model, const PairData& d, int P, int T, real beta) {
    Eval e;
    DpoLoss dpo;
    std::vector<int> x, y;
    for (size_t first = 0; first < d.size(); first += static_cast<size_t>(P)) {
        const std::vector<size_t> idx = Range(first, static_cast<size_t>(P), d.size());
        PairBatch(d, idx, x, y);
        const int S = static_cast<int>(2 * idx.size());
        const std::vector<double> ref = RefOf(d, idx);
        const double n = static_cast<double>(idx.size());
        e.loss += dpo.forward(model.forward(x, S, T), y, T, ref, beta) * n;
        e.accuracy += dpo.accuracy() * n;
        e.margin += dpo.margin() * n;
        for (size_t b = 0; b < idx.size(); ++b) {
            e.chosen += dpo.logps()[b] - ref[b];
            e.rejected += dpo.logps()[idx.size() + b] - ref[idx.size() + b];
        }
    }
    const double n = static_cast<double>(d.size());
    e.loss /= n;
    e.accuracy /= n;
    e.margin /= n;
    e.chosen /= n;
    e.rejected /= n;
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help") || !args.has("ckpt") || !args.has("pairs")) {
        PrintUsage();
        return args.has("help") ? 0 : 2;
    }
    try {
        std::vector<PreferencePair> train = read_preference_jsonl(args.str("pairs", "")), val;
        if (args.has("pairs-val")) {
            val = read_preference_jsonl(args.str("pairs-val", ""));
        } else {
            if (train.size() < 2) throw std::runtime_error("--pairs needs at least 2 pairs");
            const size_t n_val = std::max<size_t>(1, train.size() / 10);
            val.assign(train.end() - static_cast<std::ptrdiff_t>(n_val), train.end());
            train.resize(train.size() - n_val);
        }
        if (train.empty() || val.empty()) throw std::runtime_error("no preference pairs");

        const std::string from = args.str("ckpt", "");
        std::unique_ptr<Tokenizer> tok;
        std::unique_ptr<LanguageModel> lm = load_language_model(from, tok);
        MiniGPT* gpt = dynamic_cast<MiniGPT*>(lm.get());
        const ChatTokenizer* ctok = dynamic_cast<const ChatTokenizer*>(tok.get());
        if (!gpt || !ctok) throw std::runtime_error(from + " is not a GPT chat checkpoint (gpt_train --chat)");
        MiniGPT& model = *gpt;
        const int T = std::max(1, std::min(args.i("block", model.cfg().block_size), model.cfg().block_size));
        const int P = std::max(1, args.i("batch", 8));
        const real beta = static_cast<real>(args.d("beta", 0.1));
        const real sft_weight = static_cast<real>(args.d("sft-weight", 0.0));

        PairData tr, va;
        tr.chosen.reset(new ChatDataset(*ctok, preference_side(train, true), T));
        tr.rejected.reset(new ChatDataset(*ctok, preference_side(train, false), T));
        va.chosen.reset(new ChatDataset(*ctok, preference_side(val, true), T));
        va.rejected.reset(new ChatDataset(*ctok, preference_side(val, false), T));
        std::printf("loaded %s: %zu parameters, chat tokenizer (%s), vocabulary %d\n", from.c_str(),
                    model.num_parameters(), ctok->inner().kind().c_str(), tok->vocab_size());
        std::printf("pairs train %zu / val %zu; window %d tokens, cut: %zu + %zu train, %zu + %zu val; "
                    "beta %.3f, sft weight %.3f, %d pairs (%d rows) per step; threads %d\n",
                    tr.size(), va.size(), T, tr.chosen->truncated(), tr.rejected->truncated(),
                    va.chosen->truncated(), va.rejected->truncated(), static_cast<double>(beta),
                    static_cast<double>(sft_weight), P, 2 * P, ops::num_threads());

        const auto t0 = std::chrono::steady_clock::now();
        model.set_training(false);  // the reference: no dropout
        ComputeRef(model, tr, P, T);
        ComputeRef(model, va, P, T);
        std::printf("reference log-probabilities of %zu pairs in %.0f s\n", tr.size() + va.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

        Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
        model.set_dropout_rng(&rng);
        const int steps = args.i("steps", 200);
        const int warmup = args.i("warmup", 20);
        const int eval_every = std::max(1, args.i("eval-every", 50));
        const real lr = static_cast<real>(args.d("lr", 1e-5));
        const real clip = static_cast<real>(args.d("grad-clip", 1.0));
        AdamW opt(model.parameters(), lr, real(0.9), real(0.95), real(1e-8),
                  static_cast<real>(args.d("weight-decay", 0.0)));
        const std::string ckpt = args.str("save", "dpo.ckpt");
        std::ofstream log(args.str("log", "dpo_log.csv"));
        log << "step,lr,train_loss,val_loss,val_accuracy,val_margin,chosen,rejected,elapsed_s\n";

        DpoLoss dpo;
        SoftmaxCrossEntropy ce;
        std::vector<int> x, y;
        double train_sum = 0, best = 1e300;
        int train_n = 0, best_step = -1;
        for (int step = 0; step <= steps; ++step) {
            const real cur_lr = cosine_lr(step, warmup, steps, lr, lr * real(0.1));
            if (step % eval_every == 0 || step == steps) {
                model.set_training(false);
                const Eval e = Evaluate(model, va, P, T, beta);
                model.set_training(true);
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const double tl = train_n ? train_sum / train_n : 0.0;
                std::printf("step %4d  lr %.2e  train %.4f  val %.4f  accuracy %.3f  margin %+.3f  "
                            "chosen %+.2f  rejected %+.2f  (%.0fs)\n",
                            step, static_cast<double>(cur_lr), tl, e.loss, e.accuracy, e.margin, e.chosen, e.rejected,
                            secs);
                std::fflush(stdout);
                log << step << "," << cur_lr << "," << tl << "," << e.loss << "," << e.accuracy << "," << e.margin
                    << "," << e.chosen << "," << e.rejected << "," << secs << "\n";
                log.flush();
                train_sum = 0;
                train_n = 0;
                if (e.loss < best) {
                    best = e.loss;
                    best_step = step;
                    save_language_model(ckpt, model, *tok);
                }
            }
            if (step == steps) break;
            std::vector<size_t> idx(static_cast<size_t>(P));
            for (size_t& k : idx) k = static_cast<size_t>(rng.randint(static_cast<int>(tr.size())));
            PairBatch(tr, idx, x, y);
            opt.set_lr(cur_lr);
            opt.zero_grad();
            const Tensor logits = model.forward(x, 2 * P, T);
            train_sum += dpo.forward(logits, y, T, RefOf(tr, idx), beta);
            ++train_n;
            Tensor g = dpo.backward();
            if (sft_weight > real(0)) {
                // Cross-entropy of the chosen answers (first P rows): the rejected rows are ignored.
                std::vector<int> yc = y;
                std::fill(yc.begin() + static_cast<std::ptrdiff_t>(P) * T, yc.end(), SoftmaxCrossEntropy::kIgnore);
                ce.forward(logits, yc);
                const Tensor gc = ce.backward();
                for (size_t i = 0; i < g.size(); ++i) g[i] += sft_weight * gc[i];
            }
            model.backward(g);
            clip_grad_norm(model.parameters(), clip);
            opt.step();
        }
        std::printf("best val loss %.4f at step %d -> saved %s\n", best, best_step, ckpt.c_str());
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
