// Stage 5: train a small GPT (character level) on a UTF-8 text file.
//
//   gpt_train --text data/sample.txt --steps 2000
//
// Each step samples B random sequences of T characters and trains the model
// to predict the next character at every position (B*T predictions/step).
//
// Chat fine-tuning (SFT) on JSON Lines conversations instead of plain text:
//
//   gpt_train --chat train.jsonl --chat-val val.jsonl --steps 3000
//   gpt_train --init-from gpt.ckpt --chat train.jsonl --lr 3e-4
//
// One conversation per row; only the answer tokens are trained (data/chat.h).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "nn/args.h"
#include "nn/data/bpe_tokenizer.h"
#include "nn/data/byte_bpe.h"
#include "nn/data/chat.h"
#include "nn/data/sp_bpe.h"
#include "nn/data/text_dataset.h"
#include "nn/data/tokenizer.h"
#include "nn/loss.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/precision.h"
#include "nn/train_state.h"

using namespace nn;

namespace {

void PrintUsage() {
    std::cout <<
        "usage: gpt_train [options]\n"
        "  --text FILE          UTF-8 training text             [data/sample.txt]\n"
        "  --val-text FILE      held-out text for validation      [last 10% of --text]\n"
        "  --chat FILE          train on JSON Lines conversations instead of --text\n"
        "  --chat-val FILE      validation conversations [last 10% of --chat]\n"
        "  --loss-on K          chat: answer (mask the prompt) | all  [answer]\n"
        "  --skip-results       chat: no loss on the results of calls, 12>> in <<7+5=12>>12, which the\n"
        "                       program writes when the model is used (chapter 11.7)\n"
        "  --init-from CKPT     start from a GPT checkpoint: its architecture and tokenizer\n"
        "                       (chat special tokens are added if missing)\n"
        "  --answer-tokens N    chat: longest generated answer when scoring  [64]\n"
        "  --eval-answers N     chat: validation answers scored at the end (0 = all) [500]\n"
        "  --target-exact X     chat: exit code 1 if the exact-match rate is below X\n"
        "  --block N            context length T                [64]\n"
        "                       with --init-from: training window, at most the\n"
        "                       checkpoint's block size (which it keeps) [block size]\n"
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
        "  --precision P        fp32 | bf16 | fp16: format of the linear layers' matrix\n"
        "                       products (weights and optimizer stay fp32) [fp32]\n"
        "  --loss-scale X       fp16: initial dynamic loss scale [65536]\n"
        "  --tie-weights        share wte with the output head\n"
        "  --dropout X          dropout on embeddings, attention, residuals [0]\n"
        "  --rope               rotary position embeddings instead of wpe\n"
        "  --tokenizer K        char | bpe | bytebpe            [char]\n"
        "  --vocab N            target vocabulary size for bpe and bytebpe\n"
        "                       (bytebpe: 256 bytes + merges)   [256]\n"
        "  --eval-every N       evaluate every N steps          [100]\n"
        "  --eval-batches N     batches per evaluation          [8]\n"
        "  --save FILE          best (lowest val loss) checkpoint [gpt.ckpt]\n"
        "  --log FILE           CSV step,lr,train_loss,val_loss,tokens_per_s,elapsed_s [gpt_log.csv]\n"
        "  --prompt TEXT        prompt for the final sample     [\"The \"]\n"
        "                       (chat: the user message; default: the first validation request)\n"
        "  --sample-tokens N    characters to generate          [400]\n"
        "  --temperature X      sampling temperature            [0.8]\n"
        "  --top-k N            top-k sampling (0 = off)        [0]\n"
        "  --top-p P            nucleus sampling (1 = off)      [1]\n"
        "  --repetition-penalty X / --no-repeat-ngram N / --penalize-prompt\n"
        "                       against repetition in the sample and the --chat score\n"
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

double EvaluateChat(MiniGPT& model, const ChatDataset& ds, int B, int batches) {
    SoftmaxCrossEntropy ce;
    std::vector<int> x, y;
    double sum = 0;
    model.set_training(false);
    for (int i = 0; i < batches; ++i) {  // the same conversations every evaluation
        ds.fixed_batch(static_cast<size_t>(i) * static_cast<size_t>(B), B, x, y);
        sum += ce.forward(model.forward(x, B, ds.block()), y);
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
    const bool chat = args.has("chat");
    const bool init = args.has("init-from");
    const std::string loss_on = args.str("loss-on", "answer");
    if (loss_on != "answer" && loss_on != "all") {
        std::cerr << "--loss-on must be answer or all\n";
        return 2;
    }

    Precision precision = Precision::fp32;
    try {
        precision = parse_precision(args.str("precision", "fp32"));
    } catch (const std::exception& e) {
        std::cerr << "--precision: " << e.what() << "\n";
        return 2;
    }
    set_matmul_precision(precision);
    LossScaler scaler(args.d("loss-scale", 65536.0));
    const bool scaled = precision == Precision::fp16;

    // ----- data -------------------------------------------------------------
    std::string text;                                 // --text
    std::string val_text;                             // --val-text
    std::vector<Conversation> chat_train, chat_val;  // --chat
    try {
        if (chat) {
            chat_train = read_chat_jsonl(args.str("chat", ""));
            if (args.has("chat-val")) {
                chat_val = read_chat_jsonl(args.str("chat-val", ""));
            } else {  // hold out the last 10% (at least one conversation)
                const size_t n_val = std::max<size_t>(1, chat_train.size() / 10);
                if (chat_train.size() < 2) throw std::runtime_error("--chat needs at least 2 conversations");
                chat_val.assign(chat_train.end() - static_cast<std::ptrdiff_t>(n_val), chat_train.end());
                chat_train.resize(chat_train.size() - n_val);
            }
            if (chat_train.empty() || chat_val.empty()) throw std::runtime_error("no conversations");
            std::vector<Conversation> all = chat_train;
            all.insert(all.end(), chat_val.begin(), chat_val.end());
            text = chat_corpus_text(all);  // what a new tokenizer is built from
        } else {
            text = read_text_file(args.str("text", "data/sample.txt"));
            if (args.has("val-text")) val_text = read_text_file(args.str("val-text", ""));
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }

    // ----- tokenizer and model ----------------------------------------------
    Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
    std::unique_ptr<Tokenizer> tok;
    std::unique_ptr<MiniGPT> model_ptr;
    try {
        if (init) {
            const std::string from = args.str("init-from", "");
            std::unique_ptr<LanguageModel> lm = load_language_model(from, tok);
            MiniGPT* gpt = dynamic_cast<MiniGPT*>(lm.get());
            if (!gpt) throw std::runtime_error(from + " is not a GPT checkpoint");
            lm.release();
            model_ptr.reset(gpt);
            std::printf("initialized from %s (%s tokenizer, vocabulary %d); architecture options are ignored\n",
                        from.c_str(), tok->kind().c_str(), tok->vocab_size());
            const SpBpeTokenizer* sp = dynamic_cast<const SpBpeTokenizer*>(tok.get());
            if (chat && sp && sp->id_of("<usr>") >= 0 && sp->id_of("<sys>") >= 0 && sp->id_of("</s>") >= 0) {
                // KoGPT2 has role and end tokens of its own: use them instead of new rows.
                const int u = sp->id_of("<usr>"), a = sp->id_of("<sys>"), e = sp->id_of("</s>");
                tok.reset(new ChatTokenizer(std::move(tok), u, a, e));
                std::printf("chat special tokens are the vocabulary's own <usr> (%d), <sys> (%d) and </s> (%d)\n", u, a,
                            e);
            } else if (chat && tok->kind() != "chat") {
                tok.reset(new ChatTokenizer(std::move(tok)));
                model_ptr = extend_vocab(*model_ptr, tok->vocab_size(), rng);
                std::printf("added %d chat special tokens: vocabulary %d\n", ChatTokenizer::kNumSpecial,
                            tok->vocab_size());
            }
        } else {
            const auto t_tok = std::chrono::steady_clock::now();
            tok = build_tokenizer(args.str("tokenizer", "char"), text, args.i("vocab", 256));
            if (tok->kind() != "char")
                std::printf("tokenizer %s trained in %.2f s (vocabulary %d)\n", tok->kind().c_str(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tok).count(),
                            tok->vocab_size());
            if (chat) tok.reset(new ChatTokenizer(std::move(tok)));
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
    const ChatTokenizer* ctok = dynamic_cast<const ChatTokenizer*>(tok.get());
    // Plain text is encoded once here; characters per token come from that
    // count (a second encoding of a large corpus would cost as much again).
    const auto t_enc = std::chrono::steady_clock::now();
    std::vector<int> train_ids, val_ids;
    double cpt = 1.0;
    const size_t text_bytes = text.size();
    if (chat) {
        cpt = chars_per_token(*tok, text);
    } else {
        train_ids = tok->encode(text, init);  // a loaded tokenizer may not know every character
        if (!train_ids.empty()) cpt = static_cast<double>(utf8_char_starts(text)) / static_cast<double>(train_ids.size());
        std::string().swap(text);  // not needed any more: frees a large corpus
        if (!val_text.empty()) {
            val_ids = tok->encode(val_text, true);
            std::string().swap(val_text);
        }
        const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc).count();
        if (enc_s >= 1.0) std::printf("text encoded in %.1f s\n", enc_s);
    }

    if (!init) {
        GPTConfig c;
        c.vocab_size = tok->vocab_size();
        c.block_size = args.i("block", 64);
        c.n_layer = args.i("layers", 4);
        c.n_head = args.i("heads", 4);
        c.n_embd = args.i("embd", 64);
        c.tie_weights = args.has("tie-weights") ? 1 : 0;
        c.dropout_permille = static_cast<int>(args.d("dropout", 0.0) * 1000.0 + 0.5);
        c.rope = args.has("rope") ? 1 : 0;
        model_ptr.reset(new MiniGPT(c, rng));
    }
    MiniGPT& model = *model_ptr;
    const GPTConfig& cfg = model.cfg();
    model.set_dropout_rng(&rng);  // training RNG: keeps --resume exact
    model.set_training(true);

    const int B = args.i("batch", 16);
    // A loaded model keeps its block size (positions, checkpoint); --block can
    // only shorten the training window, which saves activation memory.
    const int T = init && args.has("block") ? std::max(1, std::min(args.i("block", cfg.block_size), cfg.block_size))
                                            : cfg.block_size;

    // Plain text: random windows. Chat: one conversation per row; the
    // evaluation sets always score the answer tokens only, so runs with
    // --loss-on all and answer are compared on the same numbers.
    std::unique_ptr<TextDataset> ds;
    std::unique_ptr<ChatDataset> chat_ds, chat_train_eval, chat_val_ds;
    if (chat) {
        chat_ds.reset(new ChatDataset(*ctok, chat_train, T, loss_on == "all", args.has("skip-results")));
        chat_train_eval.reset(new ChatDataset(*ctok, chat_train, T, false, args.has("skip-results")));
        chat_val_ds.reset(new ChatDataset(*ctok, chat_val, T, false, args.has("skip-results")));
    } else {
        ds.reset(val_ids.empty() ? new TextDataset(std::move(train_ids), 0.1)
                                 : new TextDataset(std::move(train_ids), std::move(val_ids)));
    }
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

    if (chat) {
        std::printf("chat: conversations train %zu / val %zu; tokenizer %s (%s), vocabulary %d, %.3f characters/token; "
                    "trained tokens %zu (loss on %s); cut to %d tokens: %zu train, %zu val; threads %d\n",
                    chat_ds->size(), chat_val_ds->size(), tok->kind().c_str(), ctok->inner().kind().c_str(),
                    tok->vocab_size(), cpt, chat_ds->trained_tokens(), loss_on.c_str(), T + 1,
                    chat_ds->truncated(), chat_val_ds->truncated(), ops::num_threads());
    } else {
        std::printf("text %zu bytes; tokenizer %s, vocabulary %d, %.3f characters/token; tokens train %zu / val %zu; threads %d\n",
                    text_bytes, tok->kind().c_str(), tok->vocab_size(), cpt, ds->train_size(), ds->val_size(),
                    ops::num_threads());
    }
    std::printf("model gpt: block %d, layers %d, heads %d, embd %d, tied %d, dropout %.3f, rope %d, parameters %zu\n",
                cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.tie_weights,
                cfg.dropout_permille / 1000.0, cfg.rope, model.num_parameters());
    std::printf("batch %d x grad-accum %d = %d sequences (%d tokens) per optimizer step%s\n", B, accum,
                B * accum, B * accum * T, T < cfg.block_size ? " (training window shorter than the block size)" : "");
    std::printf("uniform-guess loss ln(V) = %.4f\n", std::log(static_cast<double>(tok->vocab_size())));
    if (precision != Precision::fp32) {
        std::printf("precision %s: linear products in %s with float sums; weights, gradients, AdamW in fp32",
                    precision_name(precision), precision_name(precision));
        if (scaled) std::printf("; dynamic loss scale from %.0f", scaler.value());
        std::printf("\n");
    }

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
        if (prog.precision != precision_name(precision)) {
            std::cerr << "cannot resume: the state was trained with --precision " << prog.precision << "\n";
            return 2;
        }
        if (scaled) scaler.restore(prog.loss_scale, prog.scale_good, prog.scale_skipped);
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
            const double tr = chat ? EvaluateChat(model, *chat_train_eval, B, eval_batches)
                                   : Evaluate(model, *ds, TextDataset::kTrain, B, T, eval_batches);
            const double val = chat ? EvaluateChat(model, *chat_val_ds, B, eval_batches)
                                    : Evaluate(model, *ds, TextDataset::kVal, B, T, eval_batches);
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
                prog.precision = precision_name(precision);
                prog.loss_scale = scaler.value();
                prog.scale_good = scaler.good_steps();
                prog.scale_skipped = scaler.skipped();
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
            if (chat) chat_ds->random_batch(B, rng, x, y);
            else ds->sequence_batch(TextDataset::kTrain, B, T, rng, x, y);
            ce.forward(model.forward(x, B, T), y);
            Tensor dlogits = ce.backward();
            // fp16: the gradient is multiplied by the loss scale here and
            // divided by it again before clipping.
            const real s = (accum > 1 ? real(1) / static_cast<real>(accum) : real(1)) *
                           (scaled ? scaler.scale() : real(1));
            if (s != real(1)) dlogits.scale_(s);  // on the GPU when dlogits lives there
            model.backward(dlogits);
        }
        if (scaled) scaler.unscale(model.parameters());
        const real norm = clip_grad_norm(model.parameters(), clip);
        // fp16: an overflow makes the norm infinite or NaN; that step is skipped.
        if (!scaled || scaler.update(std::isfinite(static_cast<double>(norm)))) opt.step();
        train_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        tokens += static_cast<long long>(B) * T * accum;
    }
    const double best_val = prog.best_val;
    std::printf("best val loss %.4f at step %d -> saved %s\n", best_val, prog.best_step, ckpt.c_str());
    if (!chat) std::printf("best val loss per character %.4f (%.3f characters/token)\n", best_val / cpt, cpt);
    std::printf("average training throughput %.0f tokens/s\n",
                train_secs > 0 ? static_cast<double>(tokens) / train_secs : 0.0);
    if (ops::cuda_peak_bytes() > 0)
        std::printf("GPU memory held by tensors: peak %.0f MiB\n", ops::cuda_peak_bytes() / 1048576.0);
    if (scaled)
        std::printf("fp16 loss scale %.0f at the end; %lld steps skipped after an overflow\n", scaler.value(),
                    scaler.skipped());
    std::printf("weights checksum %016llx\n", parameter_checksum(model.parameters()));

    // The sample and the chat score decode one row at a time, where 16-bit
    // products only add conversions (chapter 6.30); the checkpoint holds
    // float weights, so they run in fp32.
    set_matmul_precision(Precision::fp32);
    std::unique_ptr<Tokenizer> best_tok;
    std::unique_ptr<LanguageModel> best = load_language_model(ckpt, best_tok);
    SamplingOptions so;
    so.temperature = static_cast<real>(args.d("temperature", 0.8));
    so.top_k = args.i("top-k", 0);
    so.top_p = static_cast<real>(args.d("top-p", 1.0));
    so.repetition_penalty = static_cast<real>(args.d("repetition-penalty", 1.0));
    so.no_repeat_ngram = args.i("no-repeat-ngram", 0);
    so.penalize_prompt = args.has("penalize-prompt");
    if (chat) {
        // Score the best checkpoint: greedy answers to the validation requests.
        const ChatTokenizer& bt = static_cast<const ChatTokenizer&>(*best_tok);
        const ExactMatch em = evaluate_exact_match(*best, bt, chat_val, args.i("answer-tokens", 64),
                                                   args.i("eval-answers", 500), 64, so);
        for (const auto& t : em.per_task)
            std::printf("exact match %-10s %5d / %5d = %.3f\n", t.first.c_str(), t.second.first, t.second.second,
                        t.second.second ? static_cast<double>(t.second.first) / t.second.second : 0.0);
        std::printf("exact match (validation, greedy) %d / %d = %.4f\n", em.correct, em.total, em.rate());
        const std::string request =
            args.has("prompt") ? args.str("prompt", "") : chat_val.front().messages.front().content;
        if (!args.has("top-k")) so.top_k = 1;  // greedy unless asked otherwise
        const std::string answer =
            chat_reply(*best, bt, {{"user", request}}, args.i("answer-tokens", 64), so, rng);
        std::printf("---- sample ----\nuser: %s\nassistant: %s\n----------------\n", request.c_str(),
                    answer.c_str());
        if (args.has("target-exact") && em.rate() < args.d("target-exact", 0.0)) {
            std::printf("exact match %.4f is below the target %.4f\n", em.rate(), args.d("target-exact", 0.0));
            return 1;
        }
    } else {
        std::vector<int> out = generate(*best, tok->encode(args.str("prompt", "The "), true),
                                        args.i("sample-tokens", 400), so, rng);
        std::printf("---- sample ----\n%s\n----------------\n", tok->decode(out).c_str());
    }

    if (args.has("target-val-loss") && best_val > args.d("target-val-loss", 0.0)) {
        std::printf("val loss %.4f is above the target %.4f\n", best_val, args.d("target-val-loss", 0.0));
        return 1;
    }
    return 0;
}
