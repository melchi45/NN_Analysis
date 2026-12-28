// Chat with a fine-tuned GPT checkpoint (M6 phase 1), or score it.
//
//   lm_chat --ckpt chat.ckpt                          interactive
//   lm_chat --ckpt chat.ckpt --ask "reverse: hello"   one answer
//   lm_chat --ckpt chat.ckpt --eval tasks_test.jsonl  exact match per task
//
// The checkpoint must have a chat tokenizer (gpt_train --chat). Answers are
// greedy by default; --top-k / --temperature sample instead, and
// --repetition-penalty / --no-repeat-ngram work against loops.

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/args.h"
#include "nn/data/chat.h"
#include "nn/data/json.h"
#include "nn/models/language_model.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace nn;

namespace {

// Drops the oldest exchanges until the prompt leaves room for an answer.
void FitHistory(const ChatTokenizer& tok, std::vector<ChatMessage>& history, int context, int answer_tokens) {
    while (history.size() > 1 &&
           static_cast<int>(chat_prompt(tok, history).size()) + answer_tokens > context) {
        history.erase(history.begin(), history.begin() + std::min<size_t>(2, history.size() - 1));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help") || !args.has("ckpt")) {
        std::cout << "usage: lm_chat --ckpt FILE [options]\n"
                     "  --ask TEXT        answer one request and exit\n"
                     "  --eval FILE       exact match on JSON Lines conversations, per task\n"
                     "  --limit N         --eval: only the first N conversations [all]\n"
                     "  --show N          --eval: print up to N wrong answers   [10]\n"
                     "  --answers-out F   --eval: write request, reference and answer as JSON Lines\n"
                     "  --pairs-out F     --eval: DPO pairs (chosen = reference, rejected = answer) where they differ\n"
                     "  --max-tokens N    longest answer                        [64]\n"
                     "  --top-k N         sample among the k best (1 = greedy)  [1]\n"
                     "  --top-p P         nucleus sampling                      [1 = off]\n"
                     "  --temperature X   sampling temperature                  [1.0]\n"
                     "  --repetition-penalty X  >1: used tokens less likely     [1 = off]\n"
                     "  --no-repeat-ngram N     never repeat an N-gram of tokens [0 = off]\n"
                     "  --penalize-prompt       the two above also count the prompt\n"
                     "  --no-history      interactive: every request on its own\n"
                     "  --kv-device D     auto | cpu | gpu: where the KV cache runs [auto]\n"
                     "  --seed N          random seed                           [1]\n"
                     "interactive commands: /reset clears the history, /quit exits\n";
        return args.has("help") ? 0 : 2;
    }
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    try {
        std::unique_ptr<Tokenizer> tok_base;
        std::unique_ptr<LanguageModel> model = load_language_model(args.str("ckpt", ""), tok_base);
        model->set_kv_device(parse_kv_device(args.str("kv-device", "auto")));
        const ChatTokenizer* tok = dynamic_cast<const ChatTokenizer*>(tok_base.get());
        if (!tok) {
            std::cerr << "the checkpoint has no chat tokenizer: train it with gpt_train --chat\n";
            return 2;
        }
        std::fprintf(stderr, "loaded %s model, %zu parameters, chat tokenizer (%s), vocabulary %d, context %d\n",
                     model->type().c_str(), model->num_parameters(), tok->inner().kind().c_str(),
                     model->vocab_size(), model->context_size());
        const int max_tokens = args.i("max-tokens", 64);
        SamplingOptions so;
        so.top_k = args.i("top-k", 1);
        so.top_p = static_cast<real>(args.d("top-p", 1.0));
        so.temperature = static_cast<real>(args.d("temperature", 1.0));
        so.repetition_penalty = static_cast<real>(args.d("repetition-penalty", 1.0));
        so.no_repeat_ngram = args.i("no-repeat-ngram", 0);
        so.penalize_prompt = args.has("penalize-prompt");

        if (args.has("eval")) {
            const std::vector<Conversation> convs = read_chat_jsonl(args.str("eval", ""));
            const ExactMatch em = evaluate_exact_match(*model, *tok, convs, max_tokens, args.i("limit", 0), 64, so);
            for (const auto& t : em.per_task)
                std::printf("%-10s %5d / %5d = %.3f\n", t.first.c_str(), t.second.first, t.second.second,
                            t.second.second ? static_cast<double>(t.second.first) / t.second.second : 0.0);
            std::printf("exact match %d / %d = %.4f\n", em.correct, em.total, em.rate());
            std::printf("unfinished (no end token in %d) %d, repeated 4-gram %d, %.1f tokens per answer\n",
                        max_tokens, em.unfinished, em.repeated,
                        em.total ? static_cast<double>(em.answer_tokens) / em.total : 0.0);
            if (args.has("answers-out")) {
                std::ofstream out(args.str("answers-out", ""), std::ios::binary);
                if (!out) throw std::runtime_error("cannot write " + args.str("answers-out", ""));
                for (size_t k = 0; k < em.answers.size(); ++k) {
                    const Conversation& c = convs[em.index[k]];
                    out << "{\"request\": \"" << json::escape(c.messages[c.messages.size() - 2].content)
                        << "\", \"reference\": \"" << json::escape(c.messages.back().content)
                        << "\", \"answer\": \"" << json::escape(em.answers[k]) << "\"}\n";
                }
            }
            if (args.has("pairs-out")) {
                // DPO data from the model's own mistakes: chosen = the reference,
                // rejected = the generated answer, wherever the two differ.
                std::ofstream out(args.str("pairs-out", ""), std::ios::binary);
                if (!out) throw std::runtime_error("cannot write " + args.str("pairs-out", ""));
                int pairs = 0;
                for (size_t k = 0; k < em.answers.size(); ++k) {
                    const Conversation& c = convs[em.index[k]];
                    if (em.answers[k] == c.messages.back().content) continue;
                    PreferencePair p;
                    p.prompt.assign(c.messages.begin(), c.messages.end() - 1);
                    p.chosen = c.messages.back().content;
                    p.rejected = em.answers[k];
                    p.task = c.task;
                    out << preference_to_json(p) << "\n";
                    ++pairs;
                }
                std::fprintf(stderr, "wrote %d preference pairs to %s\n", pairs, args.str("pairs-out", "").c_str());
            }
            int shown = 0;
            const int show = args.i("show", 10);
            for (size_t k = 0; k < em.answers.size() && shown < show; ++k) {
                const Conversation& c = convs[em.index[k]];
                const std::string& ref = c.messages[c.messages.size() - 1].content;
                if (em.answers[k] == ref) continue;
                if (shown++ == 0) std::printf("wrong answers (request | expected | generated):\n");
                std::printf("  %s | %s | %s\n", c.messages[c.messages.size() - 2].content.c_str(), ref.c_str(),
                            em.answers[k].c_str());
            }
            return 0;
        }

        Rng rng(static_cast<uint64_t>(args.i("seed", 1)));

        if (args.has("ask")) {
            std::printf("%s\n", chat_reply(*model, *tok, {{"user", args.str("ask", "")}}, max_tokens, so, rng).c_str());
            return 0;
        }

        const bool keep_history = !args.has("no-history");
        std::vector<ChatMessage> history;
        std::string line;
        for (;;) {
            std::printf("> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "/quit") break;
            if (line == "/reset") {
                history.clear();
                std::printf("(history cleared)\n");
                continue;
            }
            if (line.empty()) continue;
            if (!keep_history) history.clear();
            history.push_back({"user", line});
            FitHistory(*tok, history, model->context_size(), max_tokens);
            const std::string answer = chat_reply(*model, *tok, history, max_tokens, so, rng);
            std::printf("%s\n", answer.c_str());
            history.push_back({"assistant", answer});
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
