// Element-wise activation functions.
// Sigmoid is the transfer function of the classic BP_Node; the others are
// what modern networks use (GELU is the one used inside GPT blocks).
#pragma once

#include "nn/module.h"

namespace nn {

class Sigmoid : public Layer {
public:
    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::string name() const override { return "Sigmoid"; }
private:
    Tensor y_;
};

class Tanh : public Layer {
public:
    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::string name() const override { return "Tanh"; }
private:
    Tensor y_;
};

class ReLU : public Layer {
public:
    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::string name() const override { return "ReLU"; }
private:
    Tensor x_;
};

// GELU, tanh approximation (as in GPT-2)
class GELU : public Layer {
public:
    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::string name() const override { return "GELU"; }
private:
    Tensor x_;
};

// "sigmoid" | "tanh" | "relu" | "gelu"; returns nullptr for "none"/"linear"
LayerPtr make_activation(const std::string& name);

}  // namespace nn
