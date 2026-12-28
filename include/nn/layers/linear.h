// Fully connected layer: y = x W^T + b
// One Linear(in, out) replaces in*out BP_Link objects and `out` BP_Node objects.
#pragma once

#include "nn/module.h"
#include "nn/precision.h"
#include "nn/random.h"

namespace nn {

class Linear : public Layer {
public:
    // Weights ~ U(-1/sqrt(in), 1/sqrt(in)), bias = 0
    Linear(int in_features, int out_features, Rng& rng, bool bias = true,
           const std::string& name = "linear");

    Tensor forward(const Tensor& x) override;     // [..., in] -> [..., out]
    Tensor backward(const Tensor& dy) override;   // [..., out] -> [..., in]
    void collect_parameters(std::vector<Parameter*>& out) override;
    std::string name() const override { return "Linear"; }

    // GPT-style initialization: W ~ N(0, std), b = 0
    void init_normal(Rng& rng, real stddev);

    int in_features() const { return in_; }
    int out_features() const { return out_; }
    bool has_bias() const { return has_bias_; }

    Parameter weight;  // [out, in]
    Parameter bias;    // [out]

private:
    int in_, out_;
    bool has_bias_;
    Tensor x_;  // cached input (fp32 products)
    // bf16 / fp16 products (matmul_precision()): the rounded input, kept for
    // backward instead of x_, and the rounded weights (only during a product).
    HalfTensor xh_, wh_;
    Precision fmt_ = Precision::fp32;  // format of the last forward
};

}  // namespace nn
