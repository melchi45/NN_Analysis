#include "nn/tools/registry.h"

#include <stdexcept>
#include <utility>

#include "nn/data/calculator.h"

namespace nn {

ToolValue ToolValue::of(std::string text) {
    ToolValue v;
    v.text = std::move(text);
    return v;
}

ToolValue ToolValue::of(Picture picture) {
    ToolValue v;
    v.type = kImage;
    v.image = std::make_shared<const Picture>(std::move(picture));
    return v;
}

const char* ToolValue::type_name(Type t) { return t == kImage ? "image" : "text"; }

std::string Tool::signature() const {
    std::string s = name + "(";
    for (size_t i = 0; i < inputs.size(); ++i) s += (i > 0 ? ", " : "") + inputs[i].name;
    return s + ")";
}

void ToolRegistry::add(Tool tool) {
    bool good = !tool.name.empty() && tool.name[0] >= 'a' && tool.name[0] <= 'z';
    for (const char c : tool.name) good = good && ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_');
    if (!good) throw std::invalid_argument("bad tool name '" + tool.name + "'");
    if (find(tool.name) != nullptr) throw std::invalid_argument("there is already a tool " + tool.name);
    if (!tool.run) throw std::invalid_argument("tool " + tool.name + " has no function");
    tools_.push_back(std::move(tool));
}

const Tool* ToolRegistry::find(const std::string& name) const {
    for (const Tool& t : tools_)
        if (t.name == name) return &t;
    return nullptr;
}

std::string ToolRegistry::run(const std::string& name, const std::vector<ToolValue>& inputs) const {
    const Tool* tool = find(name);
    if (tool == nullptr) throw std::invalid_argument("no such tool: " + name);
    if (inputs.size() != tool->inputs.size())
        throw std::invalid_argument(tool->signature() + " takes " + std::to_string(tool->inputs.size()) + " input(s), got " + std::to_string(inputs.size()));
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].type != tool->inputs[i].type)
            throw std::invalid_argument(tool->signature() + ": '" + tool->inputs[i].name + "' is " + ToolValue::type_name(tool->inputs[i].type) + ", got " +
                                        ToolValue::type_name(inputs[i].type));
        if (inputs[i].type == ToolValue::kImage && !inputs[i].image) throw std::invalid_argument(tool->signature() + ": an image without a picture");
    }
    const std::string result = tool->run(inputs);
    if (result.empty() || result.size() > kMaxToolResult) throw std::runtime_error("tool " + name + ": the result is empty or too long");
    for (const char c : result)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) throw std::runtime_error("tool " + name + ": the result is not one line of text");
    if (result.find("<<") != std::string::npos || result.find(">>") != std::string::npos) throw std::runtime_error("tool " + name + ": the result contains a call mark");
    return result;
}

Tool calculator_tool() {
    Tool t;
    t.name = "calc";
    t.description = "computes an expression: numbers, + - * / ^, parentheses, sqrt(x)";
    t.inputs = {{"expression", ToolValue::kText}};
    t.run = [](const std::vector<ToolValue>& in) {
        double v = 0;
        if (!evaluate_expression(in[0].text, v)) throw std::runtime_error("calc: not an expression with a result: " + in[0].text);
        return format_number(v);
    };
    return t;
}

}  // namespace nn
