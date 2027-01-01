// Does a model call the right tool, and only when one is needed (chapter 11.7)?
// Compared with fixed rules. No ONNX: the set says what detect would answer.
//
//   tool_eval --set eval/tool_requests.jsonl [--ckpt tools.ckpt] [--show]
//             [--target X] [--max-needless Y]   exit code 1 if the model calls the right
//                                               tool for less than X of the requests that
//                                               need one, or any tool for more than Y of
//                                               those that need none
//
// One JSON object a line: "request"; "seen", what detect answers for picture 1, 2, ...;
// "tools", the calls that are right ("calc" for any calculator call); "want", of which
// one must stand in the answer (a number: as a whole number).

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/args.h"
#include "nn/data/calculator.h"
#include "nn/data/chat.h"
#include "nn/data/json.h"
#include "nn/tools/calls.h"
#include "nn/tools/choose.h"

using namespace nn;

namespace {

std::vector<std::string> strings(const json::Value& row, const char* name) {
    std::vector<std::string> v;
    const json::Value* list = row.find(name);
    if (list == nullptr || !list->is_array()) throw std::runtime_error(std::string("a request without the list '") + name + "'");
    for (const json::Value& x : list->items) v.push_back(x.text);
    return v;
}

bool stands_in(const std::string& answer, const std::string& want) {
    const auto digit = [&](size_t i) { return i < answer.size() && std::isdigit(static_cast<unsigned char>(answer[i])); };
    const bool number = std::all_of(want.begin(), want.end(), [](char c) { return c >= '0' && c <= '9'; });
    for (size_t at = answer.find(want); at != std::string::npos; at = answer.find(want, at + 1))
        if (!number || (!digit(at + want.size()) && (at == 0 || !digit(at - 1)))) return true;
    return false;
}

struct Score {
    int right = 0, needless = 0, answers = 0;
};

std::string joined(const std::set<std::string>& calls) {
    std::string s;
    for (const std::string& c : calls) s += (s.empty() ? "" : " ") + c;
    return s.empty() ? "none" : s;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help")) {
            std::printf("usage: tool_eval --set FILE [--ckpt CKPT] [--show] [--target X] [--max-needless Y]\n");
            return 0;
        }
        const std::string path = args.str("set", "eval/tool_requests.jsonl");
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        std::unique_ptr<Tokenizer> any;
        std::unique_ptr<LanguageModel> model;
        const ChatTokenizer* tok = nullptr;
        if (args.has("ckpt")) {
            model = load_language_model(args.str("ckpt", ""), any);
            tok = dynamic_cast<const ChatTokenizer*>(any.get());
            if (tok == nullptr) throw std::runtime_error("not a chat checkpoint");
        }
        SamplingOptions greedy;
        greedy.top_k = 1;
        Rng rng(1);
        int need = 0, none = 0;
        Score rules, llm;
        int worded = 0;  // right answers when the rules choose and the model only words
        for (std::string line; std::getline(in, line);) {
            if (line.empty()) continue;
            const json::Value row = json::parse(line);
            const std::string request = row.find("request")->text;
            const std::vector<std::string> seen = strings(row, "seen"), tools = strings(row, "tools"), want = strings(row, "want");
            const std::set<std::string> expected(tools.begin(), tools.end());
            ++(expected.empty() ? none : need);
            const auto count = [&](Score& s, const std::set<std::string>& calls) {
                if (expected.empty()) s.needless += calls.empty() ? 0 : 1;
                else s.right += calls == expected ? 1 : 0;
                return calls == expected;
            };
            const std::vector<std::string> ruled = choose_tools_by_keywords(request, static_cast<int>(seen.size()));
            const std::set<std::string> by_rules(ruled.begin(), ruled.end());
            const bool rules_right = count(rules, by_rules);

            bool right = true, answered = true;
            std::set<std::string> by_model;
            std::string answer;
            if (model) {
                // Each picture is as wide as its number, so that the tool knows which it got.
                Tool detect;
                detect.name = "detect";
                detect.inputs = {{"image", ToolValue::kImage}};
                detect.run = [&seen](const std::vector<ToolValue>& v) { return seen.at(static_cast<size_t>(v[0].image->width) - 1); };
                ToolRegistry registry;
                registry.add(detect);
                std::vector<ToolValue> pictures;
                for (size_t i = 0; i < seen.size(); ++i) {
                    Picture p;
                    p.width = static_cast<int>(i) + 1;
                    p.height = 1;
                    p.rgb.resize(3 * (i + 1));
                    pictures.push_back(ToolValue::of(std::move(p)));
                }
                ToolCalls calls(std::move(registry), std::move(pictures));
                std::string raw;
                answer = chat_reply(*model, *tok, {{"user", calls.mark(request)}}, args.i("max-tokens", 128), greedy, rng, CalculatorMode(true, args.has("check-calls")), &raw, &calls);
                std::vector<std::pair<std::string, std::string>> results;
                const std::string rest = calls.strip(raw, &results);
                for (const auto& r : results) by_model.insert(r.first);
                if (strip_calculator_calls(rest) != rest) by_model.insert("calc");
                right = count(llm, by_model);
                if (!expected.empty()) {
                    answered = std::any_of(want.begin(), want.end(), [&](const std::string& w) { return stands_in(answer, w); });
                    llm.answers += answered ? 1 : 0;
                    const std::string said = chat_reply_after(*model, *tok, {{"user", calls.mark(request)}}, ruled, args.i("max-tokens", 128), greedy, rng, CalculatorMode(true, args.has("check-calls")), nullptr, calls);
                    const bool good = std::any_of(want.begin(), want.end(), [&](const std::string& w) { return stands_in(said, w); });
                    worded += good ? 1 : 0;
                    if (args.has("show") && !good) std::printf("%s\n    after the rules' call: %s\n", request.c_str(), said.c_str());
                }
            }
            if (args.has("show") && (!rules_right || !right || !answered))
                std::printf("%s\n    expected %s; rules %s; model %s: %s\n", request.c_str(), joined(expected).c_str(), joined(by_rules).c_str(), joined(by_model).c_str(), answer.c_str());
        }
        const auto print = [&](const char* name, const Score& s) {
            std::printf("%-6s right tool %d of %d (%.1f %%), needless call %d of %d (%.1f %%)", name, s.right, need, 100.0 * s.right / std::max(need, 1), s.needless, none, 100.0 * s.needless / std::max(none, 1));
        };
        print("rules", rules);
        if (model) std::printf(", right answer worded by the model %d of %d (%.1f %%)", worded, need, 100.0 * worded / std::max(need, 1));
        std::printf("\n");
        if (!model) return 0;
        print("model", llm);
        std::printf(", right answer %d of %d (%.1f %%)\n", llm.answers, need, 100.0 * llm.answers / std::max(need, 1));
        return llm.right < args.d("target", 0) * need || llm.needless > args.d("max-needless", 1) * none ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
