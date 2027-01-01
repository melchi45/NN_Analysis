#include "nn/data/calculator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace nn {

namespace {

// Recursive descent:
//   sum     = product (('+' | '-') product)*
//   product = unary (('*' | '/') unary)*
//   unary   = '-' unary | power
//   power   = atom ('^' unary)?      (so -2^2 = -4 and 2^3^2 = 2^9)
//   atom    = number | '(' sum ')' | "sqrt" '(' sum ')'
struct Parser {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    int depth = 0;

    void skip() {
        while (i < s.size() && s[i] == ' ') ++i;
    }
    bool eat(char c) {
        skip();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    double fail() {
        ok = false;
        return 0.0;
    }
    double sum() {
        double v = product();
        while (ok) {
            if (eat('+'))
                v += product();
            else if (eat('-'))
                v -= product();
            else
                break;
        }
        return v;
    }
    double product() {
        double v = unary();
        while (ok) {
            if (eat('*')) {
                v *= unary();
            } else if (eat('/')) {
                const double d = unary();
                if (d == 0.0) return fail();
                v /= d;
            } else {
                break;
            }
        }
        return v;
    }
    double power() {
        const double b = atom();
        if (ok && eat('^')) return std::pow(b, unary());
        return b;
    }
    double unary() {
        if (++depth > 64) return fail();  // "-----..." or deep parentheses
        double v;
        if (eat('-'))
            v = -unary();
        else
            v = power();
        --depth;
        return v;
    }
    double atom() {
        skip();
        if (i >= s.size()) return fail();
        if (s.compare(i, 4, "sqrt") == 0) {
            i += 4;
            if (!eat('(')) return fail();
            const double v = sum();
            if (!eat(')') || v < 0) return fail();
            return std::sqrt(v);
        }
        if (eat('(')) {
            const double v = sum();
            if (!eat(')')) return fail();
            return v;
        }
        const size_t start = i;
        while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.')) ++i;
        if (i == start) return fail();
        const std::string num = s.substr(start, i - start);
        if (num.find('.') != num.rfind('.') || num == ".") return fail();
        return std::strtod(num.c_str(), nullptr);
    }
};

bool expression_char(char c) {
    return (c >= '0' && c <= '9') || c == '.' || c == '+' || c == '-' || c == '*' || c == '/' || c == '^' ||
           c == '(' || c == ')' || c == ' ' || c == 's' || c == 'q' || c == 'r' || c == 't';
}

}  // namespace

bool evaluate_expression(const std::string& expr, double& value) {
    Parser p{expr};
    const double v = p.sum();
    p.skip();
    if (!p.ok || p.i != expr.size() || !std::isfinite(v)) return false;
    value = v;
    return true;
}

std::string format_number(double v) {
    if (v == 0.0) v = 0.0;  // no "-0"
    const double r = std::round(v);
    char buf[64];
    if (std::fabs(v) < 1e15 && r == v) {
        std::snprintf(buf, sizeof buf, "%.0f", v);
        return buf;
    }
    std::snprintf(buf, sizeof buf, "%.6f", v);
    std::string s = buf;
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    if (s == "-0") s = "0";
    return s;
}

namespace {

struct Number {
    size_t pos, len;
    std::string text;
};

bool digit(char c) { return c >= '0' && c <= '9'; }

// Runs of digits, with a fraction ".digits" attached.
std::vector<Number> numbers_in(const std::string& t) {
    std::vector<Number> out;
    size_t i = 0;
    while (i < t.size()) {
        if (!digit(t[i])) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < t.size() && digit(t[j])) ++j;
        if (j + 1 < t.size() && t[j] == '.' && digit(t[j + 1])) {
            ++j;
            while (j < t.size() && digit(t[j])) ++j;
        }
        out.push_back({i, j - i, t.substr(i, j - i)});
        i = j;
    }
    return out;
}

size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<size_t> d(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) d[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        size_t diag = d[0];
        d[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const size_t up = d[j];
            d[j] = std::min({d[j] + 1, d[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0 : 1)});
            diag = up;
        }
    }
    return d[b.size()];
}

// A miscopy of b: the same kind of number, about the same length, and at
// most half of its digits (rounded up) changed.
bool looks_like_miscopy(const std::string& a, const std::string& b) {
    const bool fa = a.find('.') != std::string::npos, fb = b.find('.') != std::string::npos;
    const size_t la = a.size(), lb = b.size(), lmax = std::max(la, lb);
    return fa == fb && (la > lb ? la - lb : lb - la) <= 1 && edit_distance(a, b) <= (lmax + 1) / 2;
}

}  // namespace

bool repair_call_numbers(const std::string& request, const std::string& answer, std::string& expr) {
    std::vector<std::string> pool;
    for (const Number& n : numbers_in(request)) pool.push_back(n.text);
    // Results of the complete calls before this one: "=value>>".
    std::set<std::string> results;
    for (size_t open = answer.find("<<"); open != std::string::npos; open = answer.find("<<", open + 2)) {
        const size_t eq = answer.find('=', open), close = answer.find(">>", open);
        if (eq != std::string::npos && close != std::string::npos && eq < close)
            results.insert(answer.substr(eq + 1, close - eq - 1));
    }
    const std::vector<Number> nums = numbers_in(expr);
    std::vector<size_t> bad;
    for (size_t k = 0; k < nums.size(); ++k) {
        const auto it = std::find(pool.begin(), pool.end(), nums[k].text);
        if (it != pool.end())
            pool.erase(it);
        else if (!results.count(nums[k].text))
            bad.push_back(k);
    }
    if (bad.empty() || bad.size() != pool.size() || bad.size() > 4) return false;
    std::vector<size_t> perm(pool.size()), best;
    for (size_t j = 0; j < perm.size(); ++j) perm[j] = j;
    size_t best_cost = 0;
    do {
        size_t cost = 0;
        bool ok = true;
        for (size_t j = 0; j < bad.size() && ok; ++j) {
            ok = looks_like_miscopy(nums[bad[j]].text, pool[perm[j]]);
            cost += edit_distance(nums[bad[j]].text, pool[perm[j]]);
        }
        if (ok && (best.empty() || cost < best_cost)) {
            best = perm;
            best_cost = cost;
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
    if (best.empty()) return false;
    for (size_t j = bad.size(); j-- > 0;) {  // from the end: earlier positions stay valid
        const Number& n = nums[bad[j]];
        expr.replace(n.pos, n.len, pool[best[j]]);
    }
    return true;
}

bool is_expression_text(const std::string& text) { return std::all_of(text.begin(), text.end(), expression_char); }

bool open_calculator_call(const std::string& text, std::string& expr) {
    if (text.empty() || text.back() != '=') return false;
    const size_t open = text.rfind("<<");
    if (open == std::string::npos) return false;
    if (text.find(">>", open) != std::string::npos) return false;
    expr = text.substr(open + 2, text.size() - open - 3);
    if (expr.empty()) return false;
    for (char c : expr)
        if (!expression_char(c)) return false;
    return true;
}

std::string strip_calculator_calls(const std::string& text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        const size_t open = text.find("<<", i);
        if (open == std::string::npos) break;
        // expr '=' value '>>', expr of calculator characters, value of a number.
        size_t j = open + 2;
        while (j < text.size() && expression_char(text[j])) ++j;
        bool call = j > open + 2 && j < text.size() && text[j] == '=';
        size_t k = j + 1;
        if (call) {
            while (k < text.size() && ((text[k] >= '0' && text[k] <= '9') || text[k] == '.' || text[k] == '-')) ++k;
            call = text.compare(k, 2, ">>") == 0;
        }
        if (call) {
            out.append(text, i, open - i);
            i = k + 2;
        } else {
            out.append(text, i, open + 2 - i);
            i = open + 2;
        }
    }
    out.append(text, i, std::string::npos);
    return out;
}

}  // namespace nn
