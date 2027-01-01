#include "nn/tools/choose.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <initializer_list>

#include "nn/analyst/request.h"

namespace nn {

std::vector<std::string> choose_tools_by_keywords(const std::string& request, int pictures) {
    std::string s;
    for (const char c : request) s += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    const auto has = [&](std::initializer_list<const char*> words) {
        for (const char* w : words)
            if (s.find(w) != std::string::npos) return true;
        return false;
    };
    int numbers = 0;
    for (size_t i = 0; i < s.size(); ++i)
        if (std::isdigit(static_cast<unsigned char>(s[i])) && (i == 0 || !std::isdigit(static_cast<unsigned char>(s[i - 1])))) ++numbers;
    if ((numbers >= 2 && has({"+", "*", "/", " - ", "plus", "minus", "times", "multipl", "divid", "split", "share", "left", "more", "each", "더하", "더한", "빼", "뺀", "곱", "나누", "남", "모두", "한 "})) ||
        (numbers >= 1 && has({"square root", "half of", "제곱", "절반"})))
        return {"calc"};

    const PreparedRequest prepared = prepare_request(request, {});
    const Request::Kind kind = read_choice(choose_by_keywords(prepared), prepared).kind;
    std::vector<std::string> calls;
    if (kind != Request::kFind && kind != Request::kCount) return calls;
    int only = 0;
    if (has({"first", "1st", "picture 1", "image 1", "photo 1", "첫", "1번", "사진 1"})) only = 1;
    if (has({"second", "2nd", "picture 2", "image 2", "photo 2", "두 번째", "두번째", "2번", "사진 2"})) only = 2;
    for (int i = 1; i <= pictures; ++i)
        if (only == 0 || only > pictures || only == i) calls.push_back("detect(@" + std::to_string(i) + ")");
    return calls;
}

namespace {

struct Name {
    const char* word;
    int type;
};
// Longer words first where one holds another.
const Name kEnglish[] = {{"person", 0}, {"people", 0}, {"bicycle", 1}, {"motorcycle", 3}, {"bus", 4}, {"truck", 5}, {"car", 2}};
const Name kKorean[] = {{"사람", 0}, {"자전거", 1}, {"오토바이", 3}, {"버스", 4}, {"트럭", 5}, {"차", 2}};

bool digit(char c) { return c >= '0' && c <= '9'; }

// The type a text begins with, or -1.
int type_at(const std::string& s, size_t at) {
    for (const Name& n : kEnglish)
        if (s.compare(at, std::string(n.word).size(), n.word) == 0) return n.type;
    return -1;
}

// The last Korean name in s[from, to), or -1.
int type_before(const std::string& s, size_t from, size_t to) {
    int type = -1;
    size_t best = 0;
    for (const Name& n : kKorean) {
        const size_t at = s.rfind(n.word, to);
        if (at == std::string::npos || at < from || at >= to || (type >= 0 && at < best)) continue;
        type = n.type;
        best = at;
    }
    return type;
}

}  // namespace

bool is_sum(const std::string& request) {
    std::string s;
    for (const char c : request) s += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    for (const char* w : {"camera", "vehicle", "카메라", "차량", "명"})
        if (s.find(w) != std::string::npos) return false;
    for (const Name& n : kEnglish)
        if (s.find(n.word) != std::string::npos) return false;
    for (const Name& n : kKorean)
        if (s.find(n.word) != std::string::npos) return false;
    return choose_tools_by_keywords(request, 0) == std::vector<std::string>{"calc"};
}

bool agrees_with_results(const std::string& answer, const std::vector<std::string>& results) {
    std::string s;
    for (const char c : answer) s += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    const auto fits = [&](int type, long count) {
        return std::any_of(results.begin(), results.end(), [&](const std::string& r) {
            long there = 0;
            for (size_t i = 0; i < r.size(); ++i)
                if (digit(r[i]) && (i == 0 || !digit(r[i - 1]))) {
                    const long n = std::strtol(r.c_str() + i, nullptr, 10);
                    while (i < r.size() && digit(r[i])) ++i;
                    if (i + 1 < r.size() && type_at(r, i + 1) == type) there = n;
                }
            return there == count;
        });
    };
    size_t sentence = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '.' || s[i] == ':') sentence = i + 1;
        if (digit(s[i]) && (i == 0 || !digit(s[i - 1]))) {
            const long n = std::strtol(s.c_str() + i, nullptr, 10);
            size_t end = i;
            while (end < s.size() && digit(s[end])) ++end;
            int type = end + 1 < s.size() && s[end] == ' ' ? type_at(s, end + 1) : -1;
            if (type < 0 && (s.compare(end, 3, "명") == 0 || s.compare(end, 3, "대") == 0)) type = type_before(s, sentence, i);
            if (type >= 0 && !fits(type, n)) return false;
        }
        if (s.compare(i, 3, "no ") == 0 && (i == 0 || s[i - 1] == ' ')) {
            const int type = type_at(s, i + 3);
            if (type >= 0 && !fits(type, 0)) return false;
        }
        if (s.compare(i, 9, "보이지") == 0) {
            const int type = type_before(s, sentence, i);
            if (type >= 0 && !fits(type, 0)) return false;
        }
    }
    return true;
}

bool holds_number(const std::string& answer, const std::string& result) {
    char* rest = nullptr;
    const double wanted = std::strtod(result.c_str(), &rest);
    if (rest == result.c_str() || *rest != '\0') return true;
    std::string s;
    for (size_t i = 0; i < answer.size(); ++i)  // "1,485" is one number
        if (!(answer[i] == ',' && i > 0 && digit(answer[i - 1]) && i + 1 < answer.size() && digit(answer[i + 1]))) s += answer[i];
    for (size_t i = 0; i < s.size(); ++i) {
        if (!digit(s[i])) continue;
        const bool negative = i > 0 && s[i - 1] == '-';
        size_t end = i, decimals = 0;
        while (end < s.size() && digit(s[end])) ++end;
        if (end + 1 < s.size() && s[end] == '.' && digit(s[end + 1]))
            for (++end; end < s.size() && digit(s[end]); ++end) ++decimals;
        const double n = std::strtod(s.substr(i, end - i).c_str(), nullptr) * (negative ? -1 : 1);
        // A whole number has to be exact; of a fraction the last digit may be rounded.
        const double off = wanted == std::floor(wanted) ? 1e-9 : 0.5 * std::pow(10.0, -static_cast<double>(decimals)) + 1e-9;
        if (std::fabs(n - wanted) <= off) return true;
        i = end - 1;
    }
    return false;
}

}  // namespace nn
