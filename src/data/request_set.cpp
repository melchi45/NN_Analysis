#include "nn/data/request_set.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "nn/data/json.h"

namespace nn {

namespace {

bool ascii_alnum(unsigned char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

std::string ascii_lower(const std::string& s) {
    std::string r = s;
    for (char& c : r)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return r;
}

// UTF-8 to code points; a byte that does not start a valid sequence stands for itself.
std::vector<uint32_t> code_points(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = len > 0 && i + static_cast<size_t>(len) <= s.size();
        for (int k = 1; ok && k < len; ++k) ok = (static_cast<unsigned char>(s[i + k]) >> 6) == 2;
        if (!ok) {
            out.push_back(c);
            ++i;
            continue;
        }
        uint32_t cp = len == 1 ? c : len == 2 ? (c & 0x1Fu) : len == 3 ? (c & 0x0Fu) : (c & 0x07u);
        for (int k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3Fu);
        out.push_back(cp);
        i += static_cast<size_t>(len);
    }
    return out;
}

using Gram = std::vector<uint32_t>;

struct GramHash {
    size_t operator()(const Gram& g) const {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t c : g) h = (h ^ c) * 1099511628211ull;
        return static_cast<size_t>(h);
    }
};

std::unordered_map<Gram, int, GramHash> ngram_counts(const std::vector<uint32_t>& s, size_t n) {
    std::unordered_map<Gram, int, GramHash> m;
    for (size_t i = 0; i + n <= s.size(); ++i) ++m[Gram(s.begin() + static_cast<std::ptrdiff_t>(i),
                                                         s.begin() + static_cast<std::ptrdiff_t>(i + n))];
    return m;
}

int word_count(const std::string& s) {
    int n = 0;
    bool in = false;
    for (char c : s) {
        const bool space = c == ' ' || c == '\t' || c == '\n' || c == '\r';
        if (!space && !in) ++n;
        in = !space;
    }
    return n;
}

std::vector<std::string> string_list(const json::Value& v, const std::string& what) {
    if (!v.is_array()) throw std::runtime_error(what + " must be an array of strings");
    std::vector<std::string> r;
    for (const json::Value& x : v.items) {
        if (!x.is_string() || x.text.empty()) throw std::runtime_error(what + " must hold non-empty strings");
        r.push_back(x.text);
    }
    return r;
}

}  // namespace

const char* verdict_name(Verdict v) {
    switch (v) {
        case Verdict::kCorrect: return "correct";
        case Verdict::kPartly: return "partly";
        case Verdict::kWrong: return "wrong";
        default: return "unchecked";
    }
}

std::vector<EvalRequest> read_request_set(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open request set " + path);
    std::vector<EvalRequest> out;
    std::set<std::string> ids;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        const std::string where = path + ":" + std::to_string(lineno) + ": ";
        try {
            const json::Value v = json::parse(line);
            EvalRequest r;
            auto str = [&](const char* key, bool required) {
                const json::Value* x = v.find(key);
                if (!x) {
                    if (required) throw std::runtime_error(std::string("missing \"") + key + "\"");
                    return std::string();
                }
                if (!x->is_string()) throw std::runtime_error(std::string("\"") + key + "\" must be a string");
                return x->text;
            };
            r.id = str("id", true);
            r.category = str("category", false);
            if (r.category.empty()) r.category = "all";
            r.request = str("request", true);
            r.reference = str("reference", true);
            if (const json::Value* x = v.find("include")) {
                if (!x->is_array()) throw std::runtime_error("\"include\" must be an array of arrays");
                for (const json::Value& g : x->items) {
                    r.include.push_back(string_list(g, "an include group"));
                    if (r.include.back().empty()) throw std::runtime_error("empty include group");
                }
            }
            if (const json::Value* x = v.find("exclude")) r.exclude = string_list(*x, "\"exclude\"");
            if (const json::Value* x = v.find("max_words")) {
                if (x->type != json::Value::kNumber) throw std::runtime_error("\"max_words\" must be a number");
                r.max_words = std::stoi(x->text);
            }
            if (const json::Value* x = v.find("case_sensitive")) {
                if (x->type != json::Value::kBool) throw std::runtime_error("\"case_sensitive\" must be true or false");
                r.case_sensitive = x->boolean;
            }
            if (!ids.insert(r.id).second) throw std::runtime_error("duplicate id " + r.id);
            out.push_back(std::move(r));
        } catch (const std::exception& e) {
            throw std::runtime_error(where + e.what());
        }
    }
    if (out.empty()) throw std::runtime_error("no requests in " + path);
    return out;
}

bool contains_term(const std::string& text, const std::string& needle, bool case_sensitive) {
    if (needle.empty()) return false;
    const std::string t = case_sensitive ? text : ascii_lower(text);
    const std::string n = case_sensitive ? needle : ascii_lower(needle);
    const bool left = ascii_alnum(static_cast<unsigned char>(n.front()));
    const bool right = ascii_alnum(static_cast<unsigned char>(n.back()));
    for (size_t p = t.find(n); p != std::string::npos; p = t.find(n, p + 1)) {
        if (left && p > 0 && ascii_alnum(static_cast<unsigned char>(t[p - 1]))) continue;
        const size_t e = p + n.size();
        if (right && e < t.size() && ascii_alnum(static_cast<unsigned char>(t[e]))) continue;
        return true;
    }
    return false;
}

Verdict check_answer(const EvalRequest& r, const std::string& answer) {
    const bool short_enough = r.max_words <= 0 || word_count(answer) <= r.max_words;
    if (!r.checked()) return short_enough ? Verdict::kUnchecked : Verdict::kWrong;
    for (const std::string& x : r.exclude)
        if (contains_term(answer, x, r.case_sensitive)) return Verdict::kWrong;
    size_t matched = 0;
    for (const auto& group : r.include)
        if (std::any_of(group.begin(), group.end(), [&](const std::string& a) { return contains_term(answer, a, r.case_sensitive); }))
            ++matched;
    if (r.include.empty()) return short_enough ? Verdict::kCorrect : Verdict::kPartly;
    if (matched == 0) return Verdict::kWrong;
    return matched == r.include.size() && short_enough ? Verdict::kCorrect : Verdict::kPartly;
}

double chrf(const std::string& hyp_text, const std::string& ref_text) {
    std::string h = hyp_text, r = ref_text;
    h.erase(std::remove(h.begin(), h.end(), ' '), h.end());
    r.erase(std::remove(r.begin(), r.end(), ' '), r.end());
    const std::vector<uint32_t> hyp = code_points(h), ref = code_points(r);
    double psum = 0, rsum = 0;
    int orders = 0;
    for (size_t n = 1; n <= 6; ++n) {
        if (hyp.size() < n || ref.size() < n) continue;
        const auto hc = ngram_counts(hyp, n), rc = ngram_counts(ref, n);
        long long match = 0;
        for (const auto& kv : hc) {
            const auto it = rc.find(kv.first);
            if (it != rc.end()) match += std::min(kv.second, it->second);
        }
        psum += static_cast<double>(match) / static_cast<double>(hyp.size() - n + 1);
        rsum += static_cast<double>(match) / static_cast<double>(ref.size() - n + 1);
        ++orders;
    }
    if (orders == 0) return 0.0;
    const double p = psum / orders, rec = rsum / orders;
    if (p + rec == 0) return 0.0;
    const double b2 = 4.0;
    return 100.0 * (1 + b2) * p * rec / (b2 * p + rec);
}

bool has_repeated_chars(const std::string& s, int n) {
    const std::vector<uint32_t> cp = code_points(s);
    if (n <= 0 || cp.size() < 2 * static_cast<size_t>(n) - 1) return false;
    std::set<Gram> seen;
    for (size_t i = 0; i + static_cast<size_t>(n) <= cp.size(); ++i)
        if (!seen.insert(Gram(cp.begin() + static_cast<std::ptrdiff_t>(i),
                              cp.begin() + static_cast<std::ptrdiff_t>(i) + n))
                 .second)
            return true;
    return false;
}

RequestSetResult score_answers(const std::vector<EvalRequest>& requests, const std::vector<std::string>& answers,
                               const std::vector<char>& finished) {
    if (answers.size() != requests.size() || (!finished.empty() && finished.size() != requests.size()))
        throw std::invalid_argument("score_answers: one answer per request");
    RequestSetResult res;
    for (size_t i = 0; i < requests.size(); ++i) {
        RequestSetResult::Item it;
        it.request = i;
        it.answer = answers[i];
        it.verdict = check_answer(requests[i], answers[i]);
        it.chrf = chrf(answers[i], requests[i].reference);
        it.finished = finished.empty() || finished[i] != 0;
        it.repeated = has_repeated_chars(answers[i], 10);
        for (RequestSetResult::Tally* t : {&res.per_category[requests[i].category], &res.all}) {
            ++t->total;
            t->correct += it.verdict == Verdict::kCorrect;
            t->partly += it.verdict == Verdict::kPartly;
            t->wrong += it.verdict == Verdict::kWrong;
            t->unchecked += it.verdict == Verdict::kUnchecked;
            t->unfinished += it.finished ? 0 : 1;
            t->repeated += it.repeated ? 1 : 0;
            t->chrf_sum += it.chrf;
        }
        res.items.push_back(std::move(it));
    }
    return res;
}

RequestSetResult evaluate_request_set(LanguageModel& model, const ChatTokenizer& tok,
                                      const std::vector<EvalRequest>& requests, int max_new_tokens, int batch,
                                      const SamplingOptions& controls, CalculatorMode calculator) {
    std::vector<Conversation> convs;
    convs.reserve(requests.size());
    for (const EvalRequest& r : requests) convs.push_back({{{"user", r.request}, {"assistant", r.reference}}, r.category});
    const ExactMatch em = evaluate_exact_match(model, tok, convs, max_new_tokens, 0, batch, controls, calculator);
    if (em.answers.size() != requests.size()) throw std::logic_error("evaluate_request_set: missing answers");
    RequestSetResult res = score_answers(requests, em.answers, em.finished);
    for (size_t i = 0; i < res.items.size(); ++i) {
        res.items[i].raw = em.raw[i];
        res.items[i].calls = em.calls[i];
    }
    res.calculator_calls = em.calculator_calls;
    res.calculator_failed = em.calculator_failed;
    res.calculator_repaired = em.calculator_repaired;
    return res;
}

std::string file_fingerprint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    uint64_t h = 1469598103934665603ull;
    char buf[65536];
    while (in) {
        in.read(buf, sizeof buf);
        const std::streamsize n = in.gcount();
        for (std::streamsize i = 0; i < n; ++i) h = (h ^ static_cast<unsigned char>(buf[i])) * 1099511628211ull;
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    return hex;
}

}  // namespace nn
