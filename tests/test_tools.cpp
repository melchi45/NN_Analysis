// Tools a language model may call (chapter 11): registry, calculator, counts.

#include <algorithm>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/data/bpe_tokenizer.h"
#include "nn/data/chat.h"
#include "nn/tools/calls.h"
#include "nn/tools/choose.h"
#include "nn/tools/detect.h"
#include "nn/tools/registry.h"
#include "test_util.h"

using namespace nn;

template <class E, class F>
static bool throws(F f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
    }
    return false;
}

static Tool says(const std::string& name, const std::string& result) {
    Tool t;
    t.name = name;
    t.run = [result](const std::vector<ToolValue>&) { return result; };
    return t;
}

static void TestRegistry() {
    std::printf("[registry]\n");
    ToolRegistry r;
    r.add(calculator_tool());
    CHECK(r.find("calc") != nullptr && r.find("calc")->signature() == "calc(expression)");
    CHECK(r.find("detect") == nullptr);
    CHECK(r.run("calc", {ToolValue::of(std::string("17*23"))}) == "391");
    CHECK(r.run("calc", {ToolValue::of(std::string("sqrt(2)"))}) == "1.414214");

    // Only what is registered runs, and only with its own inputs.
    using Bad = std::invalid_argument;
    CHECK(throws<Bad>([&] { r.run("rm", {}); }));
    CHECK(throws<Bad>([&] { r.run("calc", {}); }));
    Picture p;
    p.width = p.height = 1;
    p.rgb = {0, 0, 0};
    CHECK(throws<Bad>([&] { r.run("calc", {ToolValue::of(p)}); }));
    CHECK(throws<std::runtime_error>([&] { r.run("calc", {ToolValue::of(std::string("1/0"))}); }));

    CHECK(throws<Bad>([&] { r.add(calculator_tool()); }));
    for (const char* name : {"", "Detect", "1x", "a b", "a(", "a<<"}) CHECK(throws<Bad>([&] { r.add(says(name, "x")); }));
    Tool empty;
    empty.name = "empty";
    CHECK(throws<Bad>([&] { r.add(empty); }));

    // A result must be able to stand in an answer.
    const std::vector<std::string> bad = {"", "a\nb", "a\tb", "a>>b", "<<1", std::string(kMaxToolResult + 1, 'x')};
    for (size_t i = 0; i < bad.size(); ++i) {
        const std::string name = "bad" + std::to_string(i);
        r.add(says(name, bad[i]));
        CHECK(throws<std::runtime_error>([&] { r.run(name, {}); }));
    }
    r.add(says("korean", "사람 3명"));
    CHECK(r.run("korean", {}) == "사람 3명");

    Tool look = says("look", "seen");
    look.inputs = {{"image", ToolValue::kImage}};
    r.add(look);
    CHECK(r.run("look", {ToolValue::of(p)}) == "seen");
    ToolValue none;
    none.type = ToolValue::kImage;
    CHECK(throws<Bad>([&] { r.run("look", {none}); }));
}

static void TestCounts() {
    std::printf("[counts]\n");
    const auto objects = [](const std::vector<std::string>& types) {
        std::vector<SeenObject> v(types.size());
        for (size_t i = 0; i < types.size(); ++i) v[i].type = types[i];
        return v;
    };
    CHECK(describe_objects({}) == "nothing");
    CHECK(describe_objects(objects({"car", "person", "person", "person"})) == "3 persons, 1 car");
    CHECK(describe_objects(objects({"truck", "bus", "bus", "bicycle"})) == "1 bicycle, 2 buses, 1 truck");
    CHECK(throws<std::invalid_argument>([] { detect_tool(nullptr); }));
}

static Picture dot() {
    Picture p;
    p.width = p.height = 1;
    p.rgb = {0, 0, 0};
    return p;
}

// detect(image), compare(image, image) and a broken one; `runs` counts.
static ToolRegistry some_tools(int* runs) {
    ToolRegistry r;
    r.add(calculator_tool());
    Tool t = says("detect", "");
    t.inputs = {{"image", ToolValue::kImage}};
    t.run = [runs](const std::vector<ToolValue>&) {
        ++*runs;
        return std::string("3 persons, 1 car");
    };
    r.add(t);
    Tool two = says("compare", "alike");
    two.inputs = {{"a", ToolValue::kImage}, {"b", ToolValue::kImage}};
    r.add(two);
    Tool broken = says("broken", "");  // an empty result is refused
    broken.inputs = {{"image", ToolValue::kImage}};
    r.add(broken);
    return r;
}

static void TestCalls() {
    std::printf("[calls]\n");
    int runs = 0;
    ToolCalls c(some_tools(&runs), {ToolValue::of(dot()), ToolValue::of(dot())});
    const std::vector<std::string> all = {"broken(@1)", "broken(@2)", "compare(@1,@1)", "compare(@1,@2)", "compare(@2,@1)", "compare(@2,@2)", "detect(@1)", "detect(@2)"};
    CHECK(c.calls() == all);  // not calc: it has its own form
    CHECK(c.mark("How many?") == "[@1 image] [@2 image] How many?");
    CHECK(ToolCalls(some_tools(&runs), {}).calls().empty());
    CHECK(ToolCalls(some_tools(&runs), {ToolValue::of(std::string("x"))}).calls().empty());  // no text tool but calc
    CHECK(throws<std::invalid_argument>([&] { ToolCalls(some_tools(&runs), std::vector<ToolValue>(20, ToolValue::of(dot()))); }));

    std::string call;
    CHECK(c.open("I see <<detect(@2)=", call) && call == "detect(@2)");
    CHECK(!c.open("I see <<detect(@3)=", call) && !c.open("<<detect(@1)", call) && !c.open("<<detect(@1)=3>> x=", call) && !c.open("detect(@1)=", call));
    for (const char* good : {"", "a = b", "<<", "x <<de", "<<detect(@1)=", "<<detect(@1)=3 pe", "<<detect(@1)=3>> <<compare(@2,"}) CHECK(c.may_begin(good, false));
    for (const char* bad : {"<<x", "<<detect(@3", "<<detect(@1)x", "<<=", "<<7+5=", "<<detect(@1)=3>> <<rm", "<<<", "<<<detect(@1)=", "<<detect(@1)>>"}) CHECK(!c.may_begin(bad, false));
    CHECK(c.may_begin("<<7+5=", true) && c.may_begin("<<7+", true) && !c.may_begin("<<=", true) && !c.may_begin("<<rm", true));

    bool failed = true;
    CHECK(c.run("detect(@1)", failed) == "3 persons, 1 car" && !failed && runs == 1);
    CHECK(c.run("detect(@1)", failed) == "3 persons, 1 car" && runs == 1);  // kept
    CHECK(c.run("broken(@1)", failed) == "error" && failed);
    CHECK(throws<std::invalid_argument>([&] { c.run("detect(@9)", failed); }));

    std::vector<std::pair<std::string, std::string>> results;
    CHECK(c.strip("I see <<detect(@1)=3 persons, 1 car>>3 people. <<7+5=12>>12 <<detect(@1)=3 persons, 1 car>><<detect(", &results) == "I see 3 people. <<7+5=12>>12 <<detect(");
    CHECK(results.size() == 1 && results[0].first == "detect(@1)" && results[0].second == "3 persons, 1 car");
}

// Writes "I see <<"; in a call it wants a 'z', then "detect(@7)=", so that only
// the restriction leads to a call that exists; after the result it copies that.
struct Stubborn : LanguageModel {
    const ChatTokenizer& tok;
    explicit Stubborn(const ChatTokenizer& t) : tok(t) {}
    std::string type() const override { return "stubborn"; }
    std::map<std::string, int> config() const override { return {}; }
    int vocab_size() const override { return tok.vocab_size(); }
    int context_size() const override { return 1 << 20; }
    Tensor next_token_logits(const std::vector<int>& c) override {
        size_t a = c.size();
        while (a > 0 && c[a - 1] != tok.special_id(ChatTokenizer::kAssistant)) --a;
        const std::string ans = tok.decode(std::vector<int>(c.begin() + static_cast<std::ptrdiff_t>(a), c.end()));
        Tensor z({vocab_size()});
        const auto want = [&](const std::string& target, size_t at, real w) {
            z[static_cast<size_t>(at < target.size() ? tok.encode(target.substr(at, 1)).at(0) : tok.special_id(ChatTokenizer::kEnd))] = w;
        };
        const size_t open = ans.find("<<"), eq = ans.find('='), close = ans.find(">>");
        if (open == std::string::npos || open + 2 > ans.size()) {
            want("I see <<", ans.size(), real(2));
        } else if (eq == std::string::npos) {
            want("z", 0, real(3));
            want("detect(@7)=", ans.size() - open - 2, real(2));
        } else if (close == std::string::npos) {
            want("9 cars>>", ans.size() - eq - 1, real(2));  // its own invention
        } else {
            want(ans.substr(eq + 1, close - eq - 1) + ".", ans.size() - close - 2, real(2));
        }
        return z;
    }
};

// Random logits: whatever the model would like, a call must exist.
// Begins each answer with "a <<".
struct Noise : LanguageModel {
    const ChatTokenizer& tok;
    int V;
    Rng rng{7};
    std::vector<int> start;
    explicit Noise(const ChatTokenizer& t) : tok(t), V(t.vocab_size()), start(t.encode("a <<", true)) {}
    std::string type() const override { return "noise"; }
    std::map<std::string, int> config() const override { return {}; }
    int vocab_size() const override { return V; }
    int context_size() const override { return 1 << 20; }
    Tensor next_token_logits(const std::vector<int>& c) override {
        Tensor z({V});
        rng.fill_uniform(z, 0, 5);
        size_t n = 0;
        while (c[c.size() - 1 - n] != tok.special_id(ChatTokenizer::kAssistant)) ++n;
        if (n < start.size()) z[static_cast<size_t>(start[n])] = real(100);
        return z;
    }
};

static void TestAnswers() {
    std::printf("[answers]\n");
    const std::string letters = "abcdefghijklmnopqrstuvwxyzI0123456789 <>=*+-./@(),[]?";
    ChatTokenizer tok(std::unique_ptr<Tokenizer>(new CharTokenizer(CharTokenizer::build(letters))));
    Stubborn model(tok);
    SamplingOptions greedy;
    greedy.top_k = 1;
    Rng rng(1);
    int runs = 0;
    ToolCalls tools(some_tools(&runs), {ToolValue::of(dot())});
    std::string raw;
    const std::vector<ChatMessage> ask = {{"user", tools.mark("how many?")}};
    CHECK(chat_reply(model, tok, ask, 90, greedy, rng, {}, &raw, &tools) == "I see 3 persons, 1 car.");
    CHECK(raw == "I see <<detect(@1)=3 persons, 1 car>>3 persons, 1 car." && runs == 1);
    CHECK(chat_reply(model, tok, ask, 90, greedy, rng, true, &raw, &tools) == "I see 3 persons, 1 car.");  // with the calculator too
    CHECK(chat_reply(model, tok, ask, 90, greedy, rng, {}, &raw) == "I see <<zzz" + std::string(79, 'z'));  // without tools it goes astray
    // Repetition controls must not forbid the second same call.
    greedy.no_repeat_ngram = 2;
    chat_reply(model, tok, ask, 90, greedy, rng, {}, &raw, &tools);
    CHECK(raw.compare(0, 25, "I see <<detect(@1)=3 pers") == 0);

    // The program chooses: the answer begins with the result, and the model, which
    // would write "<<" again, can call nothing.
    greedy.no_repeat_ngram = 0;
    CHECK(chat_reply_after(model, tok, ask, {"detect(@1)", "detect(@5)"}, 90, greedy, rng, {}, &raw, tools) == "3 persons, 1 car.");
    CHECK(raw == "<<detect(@1)=3 persons, 1 car>>3 persons, 1 car.");
    chat_reply_after(model, tok, ask, {}, 30, greedy, rng, {}, &raw, tools);
    CHECK(raw.find("<<") == std::string::npos);

    using V = std::vector<std::string>;
    CHECK(choose_tools_by_keywords("How many people are there?", 1) == V{"detect(@1)"});
    CHECK(choose_tools_by_keywords("How many people are there?", 0).empty());
    CHECK((choose_tools_by_keywords("차가 몇 대 있어?", 2) == V{"detect(@1)", "detect(@2)"}));
    CHECK(choose_tools_by_keywords("How many cars are in the second picture?", 2) == V{"detect(@2)"});
    CHECK(choose_tools_by_keywords("What is 17 times 23?", 1) == V{"calc"});
    CHECK(choose_tools_by_keywords("Good morning", 1).empty());

    const V one = {"3 persons, 1 bus"}, two = {"3 persons, 1 bus", "nothing"};
    for (const char* good : {"I see 3 people.", "Yes, I see 1 bus.", "I see no cars.", "사람이 3명 보입니다.", "네, 버스가 1대 보입니다.", "차는 보이지 않습니다.", "I have 7 apples.", ""}) CHECK(agrees_with_results(good, one));
    for (const char* bad : {"I see 1 person.", "Yes, I see 3 buses.", "I see no people.", "I see 13 people.", "사람이 1명 보입니다.", "버스가 3대 보입니다.", "사람은 보이지 않습니다.", "I see 2 cars."}) CHECK(!agrees_with_results(bad, one));
    CHECK(agrees_with_results("Picture 1: 3 people. Picture 2: no people.", two) && agrees_with_results("1번 사진: 사람이 3명 보입니다. 2번 사진: 사람은 보이지 않습니다.", two));
    CHECK(!agrees_with_results("Picture 1: 3 people. Picture 2: 1 person.", two));

    for (const char* sum : {"What is 17 times 23?", "8 나누기 5은?", "17*23"}) CHECK(is_sum(sum));
    for (const char* other : {"More than 2 cars at camera 1?", "Tell me if 2 people stay for more than 5 minutes", "3명이 5분 이상 모두 머무르면 알려줘", "How is the weather?", ""}) CHECK(!is_sum(other));

    for (const char* good : {"100 divided by 7 is 14.285714.", "It is 14.29.", "It is about 14.", "100 나누기 7은 14.3입니다."}) CHECK(holds_number(good, "14.285714"));
    for (const char* bad : {"100 나누기 7은 1485입니다.", "It is 14.5.", "It is 14.2.", "It is -14.29.", "It is 100.", ""}) CHECK(!holds_number(bad, "14.285714"));
    CHECK(holds_number("17 times 23 is 391.", "391") && !holds_number("17 times 23 is 39.", "391") && !holds_number("It is 3910.", "391") && !holds_number("It is 391.4.", "391"));
    CHECK(holds_number("It is -18.", "-18") && !holds_number("It is 18.", "-18") && holds_number("It is 1,485.", "1485") && holds_number("Can't.", "error"));

    ChatTokenizer poor(std::unique_ptr<Tokenizer>(new CharTokenizer(CharTokenizer::build("abc<>="))));
    Noise n0(poor);
    CHECK(throws<std::runtime_error>([&] { chat_reply(n0, poor, {{"user", "a"}}, 9, greedy, rng, {}, nullptr, &tools); }));

    // Tokens of several characters, some with "<<" and '=' in the middle.
    std::string corpus;
    for (int i = 0; i < 40; ++i) corpus += "a <<detect(@1)=3>>b <<broken(@2)=error>> persons <<detect(@2)=1>>c <<compare(@1,@2)=x>> x <<7+5=12>> d = e\n";
    for (const char* kind : {"char", "bpe", "bytebpe"}) {
        ChatTokenizer t(build_tokenizer(kind, corpus, std::string(kind) == "bytebpe" ? 300 : 60));
        Noise noise(t);
        ToolCalls two(some_tools(&runs), {ToolValue::of(dot()), ToolValue::of(dot())});
        SamplingOptions any;
        int made = 0, wrong = 0;
        for (int round = 0; round < 40; ++round) {
            std::vector<std::vector<int>> prompts(2, chat_prompt(t, {{"user", "a"}}));
            const size_t len = prompts[0].size();
            std::vector<int> calls;
            auto out = generate_chat_answers(noise, t, prompts, 60, any, rng, {}, &calls, nullptr, nullptr, &two);
            for (size_t i = 0; i < out.size(); ++i) {
                if (out[i].back() == t.special_id(ChatTokenizer::kEnd)) out[i].pop_back();  // is written "<|end|>"
                const std::string text = t.decode(std::vector<int>(out[i].begin() + static_cast<std::ptrdiff_t>(len), out[i].end()));
                wrong += two.may_begin(text, false) ? 0 : 1;
                made += calls[i];
            }
        }
        std::printf("  %s: %d calls from noise, all exist\n", kind, made);
        CHECK(made >= 40 && wrong == 0);
    }
}

int main() {
    TestRegistry();
    TestCounts();
    TestCalls();
    TestAnswers();
    return test::finish("test_tools");
}
