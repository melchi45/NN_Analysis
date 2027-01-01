// Writes a trained MLP as an ONNX file, so that programs with ONNX Runtime (or
// another reader of the format) can run it without this library (chapter 5.4).
//
// An ONNX file is a list of steps with the weights, encoded with Protocol
// Buffers. The few fields needed are written by hand here, so there is no new
// dependency. Operator set 13 (2020), which current and older runtimes read.
#pragma once

#include <string>
#include <vector>

#include "nn/layers/sequential.h"

namespace nn {

struct OnnxOptions {
    // (x - mean) / stddev in front of the network, one value per input. Empty:
    // none. With it the file takes the raw numbers, as the data file has them.
    std::vector<float> mean, stddev;
    // Softmax behind the network: probabilities instead of raw scores.
    bool softmax = false;
};

// The bytes of the file: input "input" [N, in], output "output" [N, out], both
// float32, any number of rows N. Takes Linear, Sigmoid, Tanh, ReLU, GELU and
// nested Sequential; leaves Dropout out, which does nothing after training.
// Throws std::invalid_argument for other layers and for sizes that do not fit.
std::string to_onnx(Sequential& net, const OnnxOptions& options = {});

// Throws std::runtime_error when the file cannot be written.
void save_onnx(const std::string& path, Sequential& net, const OnnxOptions& options = {});

}  // namespace nn
