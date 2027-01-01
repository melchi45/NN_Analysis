// Finds people and vehicles in a picture with a YOLOX model and ONNX Runtime
// (chapter 10.6). A library of its own, nn_detector: without -DNN_USE_ONNX=ON
// it has no dependency, and the constructor throws.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nn/analyst/analyst.h"
#include "nn/analyst/picture.h"

namespace nn {

class Detector {
public:
    // device: "cpu", "cuda", or "auto": CUDA when this ONNX Runtime has it.
    Detector(const std::string& model, const std::string& device);
    ~Detector();
    std::vector<SeenObject> find(const Picture& picture, double min_confidence = 0.4);
    const std::string& device() const { return device_; }  // "cpu" or "cuda"
    static bool compiled();

private:
    struct Runtime;
    std::unique_ptr<Runtime> runtime_;
    std::string device_ = "cpu";
};

// Of a model that takes size x size pixels: what it found as boxes, without
// those that are mostly covered by a better one of the same class. `output` is
// [cells, 5 + classes]; `scale` is how much the picture was made smaller.
std::vector<SeenObject> read_yolox(const float* output, size_t cells, size_t columns, int size, double scale,
                                   const Picture& picture, double min_confidence);

}  // namespace nn
