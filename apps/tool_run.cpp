// Runs one tool of the registry (chapter 11), without a language model.
//
//   tool_run --list
//   tool_run --tool calc --text "17*23"
//   tool_run --tool detect --image street.jpg --detector yolox_nano.onnx
//
// The result goes to stdout as one line; errors go to stderr, exit code 1.

#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn/analyst/detector.h"
#include "nn/args.h"
#include "nn/tools/detect.h"
#include "nn/tools/registry.h"

using namespace nn;

namespace {

const char* const kUsage =
    "usage: tool_run --list\n"
    "       tool_run --tool NAME [--text TEXT] [--image FILE]\n"
    "  --text TEXT       input of type text\n"
    "  --image FILE      input of type image: a baseline JPEG\n"
    "  --detector FILE   YOLOX model in the ONNX format: adds the tool 'detect'\n"
    "                    (needs a build with -DNN_USE_ONNX=ON)\n"
    "  --device D        auto | cpu | cuda: where the detector runs [auto]\n";

Picture read_jpeg(const std::string& path) {
    constexpr std::streamoff kMaxBytes = 64 * 1024 * 1024;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    if (in.tellg() > kMaxBytes) throw std::runtime_error(path + " is larger than 64 MB");
    in.seekg(0);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try {
        return decode_jpeg(std::vector<uint8_t>(bytes.begin(), bytes.end()));
    } catch (const std::exception& e) {
        throw std::runtime_error(path + ": " + e.what());
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help") || (!args.has("list") && !args.has("tool"))) {
            (args.has("help") ? std::cout : std::cerr) << kUsage;
            return args.has("help") ? 0 : 2;
        }
        ToolRegistry registry;
        registry.add(calculator_tool());
        if (args.has("detector")) registry.add(detect_tool(std::make_shared<Detector>(args.str("detector", ""), args.str("device", "auto"))));

        if (args.has("list")) {
            for (const Tool& t : registry.tools()) std::cout << t.signature() << "  " << t.description << "\n";
            return 0;
        }
        const std::string name = args.str("tool", "");
        const Tool* tool = registry.find(name);
        if (tool == nullptr) throw std::runtime_error("no such tool: " + name + (name == "detect" ? " (it needs --detector FILE)" : " (see --list)"));
        // The option of each input's type; a tool with two of one type needs more than this program has.
        std::vector<ToolValue> inputs;
        for (const ToolInput& i : tool->inputs) {
            const std::string option = ToolValue::type_name(i.type);
            if (!args.has(option)) throw std::runtime_error(tool->signature() + " needs --" + option);
            if (i.type == ToolValue::kImage) inputs.push_back(ToolValue::of(read_jpeg(args.str(option, ""))));
            else inputs.push_back(ToolValue::of(args.str(option, "")));
        }
        std::cout << registry.run(name, inputs) << "\n";
    } catch (const std::exception& e) {
        std::cerr << "tool_run: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
