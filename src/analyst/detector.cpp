#include "nn/analyst/detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#ifdef NN_USE_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace nn {
namespace {

// COCO numbers of what is asked for.
const std::pair<size_t, const char*> kClasses[] = {{0, "person"}, {1, "bicycle"}, {2, "car"}, {3, "motorcycle"}, {5, "bus"}, {7, "truck"}};
constexpr double kMaxOverlap = 0.45;

double overlap(const SeenObject& a, const SeenObject& b) {
    const double w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
    const double h = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
    if (w <= 0 || h <= 0) return 0;
    return w * h / (a.width * a.height + b.width * b.height - w * h);
}

}  // namespace

std::vector<SeenObject> read_yolox(const float* output, size_t cells, size_t columns, int size, double scale,
                                   const Picture& picture, double min_confidence) {
    std::vector<SeenObject> found;
    size_t cell = 0;
    for (const int stride : {8, 16, 32}) {
        const int grid = size / stride;
        for (int y = 0; y < grid; ++y)
            for (int x = 0; x < grid; ++x, ++cell) {
                if (cell >= cells) throw std::runtime_error("the model's output has another size");
                const float* row = output + cell * columns;
                if (row[4] < min_confidence) continue;
                for (const auto& c : kClasses) {
                    if (5 + c.first >= columns) continue;
                    const double confidence = static_cast<double>(row[4]) * row[5 + c.first];
                    if (confidence < min_confidence) continue;
                    const double w = std::exp(static_cast<double>(row[2])) * stride / scale, h = std::exp(static_cast<double>(row[3])) * stride / scale;
                    const double left = std::max(0.0, (row[0] + x) * stride / scale - w / 2), top = std::max(0.0, (row[1] + y) * stride / scale - h / 2);
                    const double right = std::min<double>(picture.width, (row[0] + x) * stride / scale + w / 2), bottom = std::min<double>(picture.height, (row[1] + y) * stride / scale + h / 2);
                    if (!(right > left && bottom > top)) continue;
                    SeenObject o;
                    o.type = c.second;
                    o.confidence = confidence;
                    o.x = left / picture.width;
                    o.y = top / picture.height;
                    o.width = (right - left) / picture.width;
                    o.height = (bottom - top) / picture.height;
                    found.push_back(o);
                }
            }
    }
    if (cell != cells) throw std::runtime_error("the model's output has another size");
    std::sort(found.begin(), found.end(), [](const SeenObject& a, const SeenObject& b) { return a.confidence > b.confidence; });
    std::vector<SeenObject> kept;
    for (const SeenObject& o : found)
        if (std::none_of(kept.begin(), kept.end(), [&](const SeenObject& k) { return k.type == o.type && overlap(k, o) > kMaxOverlap; })) kept.push_back(o);
    return kept;
}

#ifdef NN_USE_ONNX

struct Detector::Runtime {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "nn"};
    Ort::Session session{nullptr};
    std::string input, output;
    int size = 0;
};

bool Detector::compiled() { return true; }

Detector::Detector(const std::string& model, const std::string& device) : runtime_(new Runtime) {
    if (device != "auto" && device != "cpu" && device != "cuda") throw std::runtime_error("unknown device " + device);
    const std::vector<std::string> providers = Ort::GetAvailableProviders();
    const bool has_cuda = std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
    if (device == "cuda" && !has_cuda) throw std::runtime_error("this ONNX Runtime has no CUDA");
    const auto open = [&](bool cuda) {
        Ort::SessionOptions options;
        if (cuda) {
            OrtCUDAProviderOptions cuda_options;
            options.AppendExecutionProvider_CUDA(cuda_options);
        }
#ifdef _WIN32
        // The programs have UTF-8 as their code page (utf8.manifest).
        std::wstring path(model.size(), L'\0');
        path.resize(std::mbstowcs(&path[0], model.c_str(), model.size()));
        runtime_->session = Ort::Session(runtime_->env, path.c_str(), options);
#else
        runtime_->session = Ort::Session(runtime_->env, model.c_str(), options);
#endif
        device_ = cuda ? "cuda" : "cpu";
    };
    if (has_cuda && device != "cpu") {
        try {
            open(true);
        } catch (const Ort::Exception&) {  // without a card or its libraries
            if (device == "cuda") throw;
            open(false);
        }
    } else open(false);
    Ort::AllocatorWithDefaultOptions allocator;
    runtime_->input = runtime_->session.GetInputNameAllocated(0, allocator).get();
    runtime_->output = runtime_->session.GetOutputNameAllocated(0, allocator).get();
    const std::vector<int64_t> shape = runtime_->session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || shape[1] != 3 || shape[2] != shape[3] || shape[2] < 32 || shape[2] % 32 != 0) throw std::runtime_error(model + " is not a YOLOX model with a fixed square input");
    runtime_->size = static_cast<int>(shape[2]);
}

std::vector<SeenObject> Detector::find(const Picture& p, double min_confidence) {
    const int size = runtime_->size;
    const double scale = std::min(static_cast<double>(size) / p.width, static_cast<double>(size) / p.height);
    const int w = std::max(1, static_cast<int>(p.width * scale)), h = std::max(1, static_cast<int>(p.height * scale));
    const size_t plane = static_cast<size_t>(size) * static_cast<size_t>(size);
    // Blue, green, red from 0 to 255, in the upper left corner; the rest is gray.
    std::vector<float> input(3 * plane, 114.0f);
    const Picture small = resize(p, w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (size_t c = 0; c < 3; ++c)
                input[(2 - c) * plane + static_cast<size_t>(y) * static_cast<size_t>(size) + static_cast<size_t>(x)] =
                    small.rgb[(static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3 + c];
    const std::array<int64_t, 4> shape = {1, 3, size, size};
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape.data(), shape.size());
    const char* const in = runtime_->input.c_str();
    const char* const out = runtime_->output.c_str();
    const std::vector<Ort::Value> result = runtime_->session.Run(Ort::RunOptions{nullptr}, &in, &tensor, 1, &out, 1);
    const std::vector<int64_t> got = result[0].GetTensorTypeAndShapeInfo().GetShape();
    if (got.size() != 3 || got[2] < 6) throw std::runtime_error("the model's output is not that of YOLOX");
    return read_yolox(result[0].GetTensorData<float>(), static_cast<size_t>(got[1]), static_cast<size_t>(got[2]), size, scale, p, min_confidence);
}

#else

struct Detector::Runtime {};
bool Detector::compiled() { return false; }
Detector::Detector(const std::string&, const std::string&) { throw std::runtime_error("this program was built without ONNX (-DNN_USE_ONNX=ON)"); }
std::vector<SeenObject> Detector::find(const Picture&, double) { return {}; }

#endif

Detector::~Detector() = default;

}  // namespace nn
