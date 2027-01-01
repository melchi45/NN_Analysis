#include "nn/tools/calls.h"

#include <algorithm>
#include <exception>
#include <stdexcept>

#include "nn/data/calculator.h"

namespace nn {
namespace {

// The last call of a text, found from the front, so that "<<<" begins one call
// at its first "<<". eq is its '=', or npos while it is being written.
struct Last {
    size_t at = std::string::npos, eq = std::string::npos;
};

Last last_call(const std::string& text) {
    Last last;
    for (size_t at = text.find("<<"); at != std::string::npos;) {
        const size_t eq = text.find('=', at + 2), closed = text.find(">>", at + 2);
        if (closed != std::string::npos && (eq == std::string::npos || closed < eq)) {  // "<<x>>": no call
            at = text.find("<<", closed + 2);
            continue;
        }
        last.at = at;
        last.eq = eq;
        at = eq == std::string::npos ? eq : text.find("<<", eq + 1);
    }
    return last;
}

}  // namespace

ToolCalls::ToolCalls(ToolRegistry registry, std::vector<ToolValue> inputs) : registry_(std::move(registry)), inputs_(std::move(inputs)) {
    for (const Tool& tool : registry_.tools()) {
        if (tool.name == "calc") continue;
        std::vector<Call> open = {{tool.name, {}}};
        for (const ToolInput& want : tool.inputs) {
            std::vector<Call> longer;
            for (const Call& c : open)
                for (size_t i = 0; i < inputs_.size(); ++i) {
                    if (inputs_[i].type != want.type) continue;
                    Call next = c;
                    next.inputs.push_back(i);
                    longer.push_back(std::move(next));
                    if (longer.size() > kMaxCalls) throw std::invalid_argument("too many inputs for " + tool.signature());
                }
            open = std::move(longer);
        }
        for (Call& c : open) {
            std::string text = tool.name + "(";
            for (size_t k = 0; k < c.inputs.size(); ++k) text += (k > 0 ? ",@" : "@") + std::to_string(c.inputs[k] + 1);
            calls_.emplace(text + ")", std::move(c));
        }
    }
    if (calls_.size() > kMaxCalls) throw std::invalid_argument("more than " + std::to_string(kMaxCalls) + " possible tool calls");
}

std::vector<std::string> ToolCalls::calls() const {
    std::vector<std::string> v;
    for (const auto& c : calls_) v.push_back(c.first);
    return v;
}

std::string ToolCalls::mark(const std::string& request) const {
    std::string s;
    for (size_t i = 0; i < inputs_.size(); ++i) s += "[@" + std::to_string(i + 1) + " " + ToolValue::type_name(inputs_[i].type) + "] ";
    return s + request;
}

size_t ToolCalls::inside(const std::string& text) {
    const Last last = last_call(text);
    return last.eq == std::string::npos ? last.at : std::string::npos;
}

bool ToolCalls::open(const std::string& text, std::string& call) const {
    if (text.empty() || text.back() != '=') return false;
    const Last last = last_call(text);
    if (last.at == std::string::npos || last.eq != text.size() - 1) return false;
    const std::string name = text.substr(last.at + 2, last.eq - last.at - 2);
    if (calls_.count(name) == 0) return false;
    call = name;
    return true;
}

bool ToolCalls::may_begin(const std::string& text, bool calculator) const {
    const size_t at = text.find("<<");
    if (at == std::string::npos) return true;
    const size_t eq = text.find('=', at);
    const std::string head = text.substr(at + 2, eq == std::string::npos ? std::string::npos : eq - at - 2);
    bool good = calculator && is_expression_text(head) && (eq == std::string::npos || !head.empty());
    if (!good && eq != std::string::npos) good = calls_.count(head) > 0;
    if (!good && eq == std::string::npos) {
        const auto next = calls_.lower_bound(head);  // the first call not before head begins with it, if any does
        good = next != calls_.end() && next->first.compare(0, head.size(), head) == 0;
    }
    return good && (eq == std::string::npos || may_begin(text.substr(eq + 1), calculator));
}

std::string ToolCalls::run(const std::string& call, bool& failed) {
    const auto known = results_.find(call);
    if (known != results_.end()) {
        failed = known->second.second;
        return known->second.first;
    }
    std::pair<std::string, bool> result("error", true);
    const auto c = calls_.find(call);
    if (c == calls_.end()) throw std::invalid_argument("no such call: " + call);
    std::vector<ToolValue> in;
    for (const size_t i : c->second.inputs) in.push_back(inputs_[i]);
    try {
        result = {registry_.run(c->second.tool, in), false};
    } catch (const std::exception&) {
    }
    results_[call] = result;
    failed = result.second;
    return result.first;
}

std::string ToolCalls::strip(const std::string& text, std::vector<std::pair<std::string, std::string>>* results) const {
    std::string out;
    size_t i = 0;
    for (size_t at = text.find("<<"); at != std::string::npos; at = text.find("<<", at)) {
        const size_t eq = text.find('=', at);
        const size_t end = eq == std::string::npos ? eq : text.find(">>", eq);
        if (end == std::string::npos || calls_.count(text.substr(at + 2, eq - at - 2)) == 0) {
            at += 2;
            continue;
        }
        const std::pair<std::string, std::string> r(text.substr(at + 2, eq - at - 2), text.substr(eq + 1, end - eq - 1));
        if (results && std::find(results->begin(), results->end(), r) == results->end()) results->push_back(r);
        out.append(text, i, at - i);
        i = at = end + 2;
    }
    return out + text.substr(i);
}

}  // namespace nn
