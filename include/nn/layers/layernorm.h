// Layer normalization over the last dimension:
//   y = (x - mean) / sqrt(var + eps) * gamma + beta
// Keeps activations at a stable scale in deep transformer stacks.
#pragma once

#include <vector>

#include "nn/module.h"

namespace nn {

class LayerNorm : public Layer {
public:
    explicit LayerNorm(int dim, const std::string& name = "ln", real eps = real(1e-5));

    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    void collect_parameters(std::vector<Parameter*>& out) override;
    std::string name() const override { return "LayerNorm"; }

    real eps() const { return eps_; }

    Parameter gamma;  // [dim], initialized to 1
    Parameter beta;   // [dim], initialized to 0

private:
    int dim_;
    real eps_;
    Tensor xhat_;              // normalized input
    Tensor rstd_;              // [N]: 1 / std per row
};

}  // namespace nn
