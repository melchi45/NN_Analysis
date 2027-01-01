// Chat with a fine-tuned GPT checkpoint (M6 phase 1), or score it.
//
//   lm_chat --ckpt chat.ckpt                          interactive
//   lm_chat --ckpt chat.ckpt --ask "reverse: hello"   one answer
//   lm_chat --ckpt chat.ckpt --eval tasks_test.jsonl  exact match per task
//   lm_chat --ckpt chat.ckpt --eval-set eval/requests_en.jsonl --report-out r.json
//                                                     fixed request set, checked answers
//
// The checkpoint must have a chat tokenizer (gpt_train --chat). Answers are
// greedy by default; --top-k / --temperature sample instead, and
// --repetition-penalty / --no-repeat-ngram work against loops.

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/args.h"
#include "nn/data/calculator.h"
#include "nn/data/chat.h"
#include "nn/data/json.h"
#include "nn/data/request_set.h"
#include "nn/models/language_model.h"
#include "nn/tools/calls.h"
#include "nn/tools/choose.h"
#include "nn/tools/detect.h"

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

// --check-set: every reference must pass its own checks, so a mistake in a
// check is found before it scores a model. Needs no checkpoint.
int CheckRequestSet(const std::string& path) {
    const std::vector<EvalRequest> reqs = read_request_set(path);
    std::vector<std::string> refs;
    for (const EvalRequest& r : reqs) refs.push_back(r.reference);
    const RequestSetResult res = score_answers(reqs, refs);
    // A check that an answer can pass by repeating the request is weak:
    // list the include groups that are met by the request text itself.
    int echo = 0;
    for (const EvalRequest& r : reqs)
        for (size_t g = 0; g < r.include.size(); ++g)
            if (std::any_of(r.include[g].begin(), r.include[g].end(),
                            [&](const std::string& a) { return contains_term(r.request, a, r.case_sensitive); })) {
                std::printf("note: %s include group %zu is met by the request itself\n", r.id.c_str(), g + 1);
                ++echo;
            }
    int bad = 0;
    for (const auto& it : res.items)
        if (it.verdict != Verdict::kCorrect && it.verdict != Verdict::kUnchecked) {
            std::printf("reference fails its checks: %s (%s) %s\n", reqs[it.request].id.c_str(),
                        verdict_name(it.verdict), reqs[it.request].reference.c_str());
            ++bad;
        }
    std::printf("%s: %zu requests, %zu categories, %d checked, %d open; %d references fail their checks; "
                "%d include groups met by the request\n",
                path.c_str(), reqs.size(), res.per_category.size(), res.all.checked(), res.all.unchecked, bad, echo);
    return bad ? 1 : 0;
}

// The fixed request set (M6 phase 5): per-category table, optional report
// and answers as JSON.
int RunRequestSet(const Args& args, int argc, char** argv, LanguageModel& model, const ChatTokenizer& tok,
                  int max_tokens, const SamplingOptions& so) {
    const std::string path = args.str("eval-set", "");
    const std::vector<EvalRequest> reqs = read_request_set(path);
    const CalculatorMode calculator(args.has("calculator"), args.has("check-calls"));
    const RequestSetResult res =
        evaluate_request_set(model, tok, reqs, max_tokens, args.i("batch", 32), so, calculator);
    std::printf("%-10s %5s %7s %6s %6s %9s %7s %10s %8s\n", "category", "n", "correct", "partly", "wrong",
                "unchecked", "score", "unfinished", "chrF");
    auto row = [](const std::string& name, const RequestSetResult::Tally& t) {
        std::printf("%-10s %5d %7d %6d %6d %9d %7.3f %10d %8.1f\n", name.c_str(), t.total, t.correct, t.partly,
                    t.wrong, t.unchecked, t.score(), t.unfinished, t.chrf_mean());
    };
    for (const auto& kv : res.per_category) row(kv.first, kv.second);
    row("all", res.all);
    std::printf("score = (correct + partly/2) / checked; unfinished = no end token in %d; "
                "repeated phrase (character 10-gram) in %d answers\n",
                max_tokens, res.all.repeated);
    if (calculator)
        std::printf("calculator: %d results appended, %d calls that were not expressions%s\n", res.calculator_calls,
                    res.calculator_failed,
                    calculator.check ? (", " + std::to_string(res.calculator_repaired) + " calls repaired").c_str() : "");

    std::string command;
    for (int i = 0; i < argc; ++i) command += (i ? " " : "") + std::string(argv[i]);
    if (args.has("report-out")) {
        std::ofstream out(args.str("report-out", ""), std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + args.str("report-out", ""));
        auto tally = [](const RequestSetResult::Tally& t) {
            char b[512];
            std::snprintf(b, sizeof b,
                          "{\"n\": %d, \"correct\": %d, \"partly\": %d, \"wrong\": %d, \"unchecked\": %d, "
                          "\"score\": %.4f, \"unfinished\": %d, \"repeated\": %d, \"chrf\": %.2f}",
                          t.total, t.correct, t.partly, t.wrong, t.unchecked, t.score(), t.unfinished, t.repeated,
                          t.chrf_mean());
            return std::string(b);
        };
        out << "{\n  \"checkpoint\": \"" << json::escape(args.str("ckpt", "")) << "\",\n"
            << "  \"request_set\": \"" << json::escape(path) << "\",\n"
            << "  \"request_set_fnv1a\": \"" << file_fingerprint(path) << "\",\n"
            << "  \"command\": \"" << json::escape(command) << "\",\n"
            << "  \"max_tokens\": " << max_tokens << ", \"repetition_penalty\": " << so.repetition_penalty
            << ", \"no_repeat_ngram\": " << so.no_repeat_ngram
            << ", \"penalize_prompt\": " << (so.penalize_prompt ? "true" : "false")
            << ", \"calculator\": " << (calculator ? "true" : "false") << ", \"calculator_calls\": "
            << res.calculator_calls << ", \"check_calls\": " << (calculator.check ? "true" : "false")
            << ", \"calculator_repaired\": " << res.calculator_repaired << ",\n"
            << "  \"all\": " << tally(res.all) << ",\n  \"categories\": {";
        bool first = true;
        for (const auto& kv : res.per_category) {
            out << (first ? "\n" : ",\n") << "    \"" << json::escape(kv.first) << "\": " << tally(kv.second);
            first = false;
        }
        out << "\n  }\n}\n";
    }
    if (args.has("answers-out")) {
        std::ofstream out(args.str("answers-out", ""), std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + args.str("answers-out", ""));
        for (const auto& it : res.items) {
            const EvalRequest& r = reqs[it.request];
            char num[64];
            std::snprintf(num, sizeof num, "%.2f", it.chrf);
            out << "{\"id\": \"" << json::escape(r.id) << "\", \"category\": \"" << json::escape(r.category)
                << "\", \"request\": \"" << json::escape(r.request) << "\", \"reference\": \""
                << json::escape(r.reference) << "\", \"answer\": \"" << json::escape(it.answer)
                << "\", \"verdict\": \"" << verdict_name(it.verdict) << "\", \"chrf\": " << num
                << ", \"finished\": " << (it.finished ? "true" : "false");
            if (it.raw != it.answer) out << ", \"raw\": \"" << json::escape(it.raw) << "\", \"calls\": " << it.calls;
            out << "}\n";
        }
    }
    int shown = 0;
    const int show = args.i("show", 10);
    for (const auto& it : res.items) {
        if (shown >= show) break;
        if (it.verdict != Verdict::kWrong && it.verdict != Verdict::kPartly) continue;
        if (shown++ == 0) std::printf("answers not fully correct (id, verdict | request | answer):\n");
        std::printf("  %s %s | %s | %s\n", reqs[it.request].id.c_str(), verdict_name(it.verdict),
                    reqs[it.request].request.c_str(), it.answer.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("eval-set") && args.has("check-set")) {
        try {
            return CheckRequestSet(args.str("eval-set", ""));
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }
    if (args.has("help") || !args.has("ckpt")) {
        std::cout << "usage: lm_chat --ckpt FILE [options]\n"
                     "  --ask TEXT        answer one request and exit\n"
                     "  --eval FILE       exact match on JSON Lines conversations, per task\n"
                     "  --limit N         --eval: only the first N conversations [all]\n"
                     "  --show N          --eval / --eval-set: print up to N wrong answers [10]\n"
                     "  --eval-set FILE   fixed request set with checks (eval/requests_*.jsonl)\n"
                     "  --report-out F    --eval-set: summary as JSON (checkpoint, set fingerprint, command)\n"
                     "  --check-set       with --eval-set, no --ckpt: check that every reference passes\n"
                     "  --batch N         --eval-set: requests answered together  [32]\n"
                     "  --answers-out F   --eval / --eval-set: request, reference and answer as JSON Lines\n"
                     "  --pairs-out F     --eval: DPO pairs (chosen = reference, rejected = answer) where they differ\n"
                     "  --calculator      compute the model's calls <<expr=  (calculator.h)\n"
                     "  --check-calls     with --calculator: repair a call's numbers miscopied from the request\n"
                     "  --show-calls      --ask / interactive: print the answer with its calls\n"
                     "  --image FILES     --ask / interactive: JPEG pictures, separated by commas; the model\n"
                     "                    knows them as @1, @2, ...\n"
                     "  --detector FILE   YOLOX model (ONNX): the model can call detect(@1), which counts\n"
                     "                    people and vehicles (needs a build with -DNN_USE_ONNX=ON)\n"
                     "  --device D        auto | cpu | cuda: where the detector runs [auto]\n"
                     "  --choose W        who chooses the calls of the detector: rules (keywords; the model\n"
                     "                    only words the answer) | model [rules, chapter 11.7]\n"
                     "  --max-tokens N    longest answer                        [64, with --detector 192]\n"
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
        const int max_tokens = args.i("max-tokens", args.has("detector") ? 192 : 64);
        SamplingOptions so;
        so.top_k = args.i("top-k", 1);
        so.top_p = static_cast<real>(args.d("top-p", 1.0));
        so.temperature = static_cast<real>(args.d("temperature", 1.0));
        so.repetition_penalty = static_cast<real>(args.d("repetition-penalty", 1.0));
        so.no_repeat_ngram = args.i("no-repeat-ngram", 0);
        so.penalize_prompt = args.has("penalize-prompt");
        const CalculatorMode calculator(args.has("calculator"), args.has("check-calls"));

        if (args.has("eval-set")) return RunRequestSet(args, argc, argv, *model, *tok, max_tokens, so);

        if (args.has("eval")) {
            const std::vector<Conversation> convs = read_chat_jsonl(args.str("eval", ""));
            const ExactMatch em =
                evaluate_exact_match(*model, *tok, convs, max_tokens, args.i("limit", 0), 64, so, calculator);
            for (const auto& t : em.per_task)
                std::printf("%-10s %5d / %5d = %.3f\n", t.first.c_str(), t.second.first, t.second.second,
                            t.second.second ? static_cast<double>(t.second.first) / t.second.second : 0.0);
            std::printf("exact match %d / %d = %.4f\n", em.correct, em.total, em.rate());
            std::printf("unfinished (no end token in %d) %d, repeated 4-gram %d, %.1f tokens per answer\n",
                        max_tokens, em.unfinished, em.repeated,
                        em.total ? static_cast<double>(em.answer_tokens) / em.total : 0.0);
            if (calculator)
                std::printf("calculator: %d results appended, %d calls that were not expressions%s\n",
                            em.calculator_calls, em.calculator_failed,
                            calculator.check ? (", " + std::to_string(em.calculator_repaired) + " calls repaired").c_str()
                                             : "");
            if (args.has("answers-out")) {
                std::ofstream out(args.str("answers-out", ""), std::ios::binary);
                if (!out) throw std::runtime_error("cannot write " + args.str("answers-out", ""));
                for (size_t k = 0; k < em.answers.size(); ++k) {
                    const Conversation& c = convs[em.index[k]];
                    out << "{\"request\": \"" << json::escape(c.messages[c.messages.size() - 2].content)
                        << "\", \"reference\": \"" << json::escape(c.messages.back().content)
                        << "\", \"answer\": \"" << json::escape(em.answers[k]) << "\"";
                    if (em.raw[k] != em.answers[k]) out << ", \"raw\": \"" << json::escape(em.raw[k]) << "\"";
                    out << "}\n";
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
                    if (em.answers[k] == strip_calculator_calls(c.messages.back().content)) continue;
                    PreferencePair p;
                    p.prompt.assign(c.messages.begin(), c.messages.end() - 1);
                    p.chosen = c.messages.back().content;
                    p.rejected = em.raw[k];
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
                const std::string ref = strip_calculator_calls(c.messages[c.messages.size() - 1].content);
                if (em.answers[k] == ref) continue;
                if (shown++ == 0) std::printf("wrong answers (request | expected | generated):\n");
                std::printf("  %s | %s | %s\n", c.messages[c.messages.size() - 2].content.c_str(), ref.c_str(),
                            em.answers[k].c_str());
            }
            return 0;
        }

        Rng rng(static_cast<uint64_t>(args.i("seed", 1)));

        // Chapter 11.6: the model calls ONNX models as tools while it writes.
        std::unique_ptr<ToolCalls> tools;
        if (args.has("image") != args.has("detector")) throw std::runtime_error("--image and --detector go together");
        if (args.has("detector")) {
            ToolRegistry registry;
            registry.add(detect_tool(std::make_shared<Detector>(args.str("detector", ""), args.str("device", "auto"))));
            std::vector<ToolValue> inputs;
            std::stringstream files(args.str("image", ""));
            for (std::string f; std::getline(files, f, ',');) inputs.push_back(ToolValue::of(read_jpeg(f)));
            tools.reset(new ToolCalls(std::move(registry), std::move(inputs)));
        }
        // The answer, and below it what the tools said: the number of the tool
        // can be compared with the model's sentence.
        const auto print = [&](const std::string& answer, const std::string& raw) {
            std::vector<std::pair<std::string, std::string>> results;
            if (tools) tools->strip(raw, &results);
            std::vector<std::string> said;
            for (const auto& r : results) said.push_back(r.second);
            // A sentence that contradicts the tool is not shown, only what the tool said.
            if (args.has("show-calls") || said.empty() || agrees_with_results(answer, said)) std::printf("%s\n", (args.has("show-calls") ? raw : answer).c_str());
            else std::fprintf(stderr, "the model's sentence did not fit the result and was left out: %s\n", answer.c_str());
            for (const auto& r : results) std::printf("[%s: %s]\n", r.first.c_str(), r.second.c_str());
        };
        const auto marked = [&](const std::string& request) { return tools ? tools->mark(request) : request; };
        const std::string chooser = args.str("choose", "rules");
        if (chooser != "rules" && chooser != "model") throw std::runtime_error("--choose must be rules or model");
        const std::string images = args.str("image", "");
        const int pictures = tools ? static_cast<int>(std::count(images.begin(), images.end(), ',')) + 1 : 0;
        const auto reply = [&](const std::vector<ChatMessage>& messages, const std::string& request, std::string* raw) {
            if (!tools || chooser == "model") return chat_reply(*model, *tok, messages, max_tokens, so, rng, calculator, raw, tools.get());
            return chat_reply_after(*model, *tok, messages, choose_tools_by_keywords(request, pictures), max_tokens, so, rng, calculator, raw, *tools);
        };

        if (args.has("ask")) {
            std::string raw;
            const std::string answer = reply({{"user", marked(args.str("ask", ""))}}, args.str("ask", ""), &raw);
            print(answer, raw);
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
            history.push_back({"user", marked(line)});
            FitHistory(*tok, history, model->context_size(), max_tokens);
            std::string raw;
            const std::string answer = reply(history, line, &raw);
            print(answer, raw);
            history.push_back({"assistant", raw});  // the model's own text, calls included
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
