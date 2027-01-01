// Programs a language model may call (chapter 11): each has a name, typed
// inputs, and a function that returns one short line of text. Only what is in
// the registry can run. The calculator is the first one; others, such as the
// detector of people and vehicles, are added by the program that has them.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nn/analyst/picture.h"

namespace nn {

struct ToolValue {
    enum Type { kText, kImage };
    Type type = kText;
    std::string text;                      // kText
    std::shared_ptr<const Picture> image;  // kImage

    static ToolValue of(std::string text);
    static ToolValue of(Picture picture);
    static const char* type_name(Type t);  // "text", "image"
};

struct ToolInput {
    std::string name;
    ToolValue::Type type = ToolValue::kText;
};

struct Tool {
    std::string name;  // a-z, 0-9 and _, beginning with a letter
    std::string description;
    std::vector<ToolInput> inputs;
    // Gets exactly the inputs above. Throws std::exception when it can't answer.
    std::function<std::string(const std::vector<ToolValue>&)> run;

    std::string signature() const;  // "detect(image)"
};

class ToolRegistry {
public:
    // Throws std::invalid_argument on a bad or taken name, or without a function.
    void add(Tool tool);
    const Tool* find(const std::string& name) const;  // nullptr: no such tool
    const std::vector<Tool>& tools() const { return tools_; }

    // The tool's result. Throws std::invalid_argument when there is no such tool
    // or the inputs are not the ones it takes, and std::runtime_error when the
    // result could not stand in an answer: empty, longer than kMaxToolResult
    // bytes, with a line break or other control character, or with "<<" or ">>",
    // which mark calls.
    std::string run(const std::string& name, const std::vector<ToolValue>& inputs) const;

private:
    std::vector<Tool> tools_;
};

constexpr size_t kMaxToolResult = 200;

// calc(text): evaluate_expression and format_number of nn/data/calculator.h.
Tool calculator_tool();

}  // namespace nn
