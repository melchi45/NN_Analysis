// Calls of the registry's tools while a language model writes an answer
// (chapter 11.6). The model writes "<<detect(@1)=", the program runs the tool,
// appends "3 persons, 1 car>>", and the model goes on. The calculator keeps its
// own form "<<7+5=" (nn/data/calculator.h).
//
// The model never writes a file name or data. The program gives its inputs the
// names @1, @2, ..., and only names that exist can be written.
#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "nn/tools/registry.h"

namespace nn {

class ToolCalls {
public:
    // The tools of `registry` with every choice of `inputs` that fits their
    // types, except calc. Throws std::invalid_argument when there are more than
    // kMaxCalls such calls.
    ToolCalls(ToolRegistry registry, std::vector<ToolValue> inputs);

    // All that can be called: "detect(@1)", "detect(@2)", ...
    std::vector<std::string> calls() const;

    // The request as the model reads it, with its inputs in front:
    // "[@1 image] How many people are there?".
    std::string mark(const std::string& request) const;

    // Whether `text` ends with an open call of these, "<<detect(@1)=".
    bool open(const std::string& text, std::string& call) const;

    // Whether an answer may read so, or begin so: after each "<<" there is a
    // call or the beginning of one, or with `calculator` of an expression. What
    // follows the '=' is free until the next "<<".
    bool may_begin(const std::string& text, bool calculator) const;
    // When `text` ends inside a call, before its '=': where its "<<" is; else npos.
    static size_t inside(const std::string& text);

    // The result of a call, of calls(). Each runs once; its result is kept. A
    // tool that fails gives "error", so that the model does not fill in a
    // result of its own, and sets `failed`.
    std::string run(const std::string& call, bool& failed);

    // The text without the complete calls of these; their calls and results
    // are appended to `results`, each once.
    std::string strip(const std::string& text, std::vector<std::pair<std::string, std::string>>* results = nullptr) const;

    static constexpr size_t kMaxCalls = 256;

private:
    struct Call {
        std::string tool;
        std::vector<size_t> inputs;
    };
    ToolRegistry registry_;
    std::vector<ToolValue> inputs_;
    std::map<std::string, Call> calls_;
    std::map<std::string, std::pair<std::string, bool>> results_;
};

}  // namespace nn
