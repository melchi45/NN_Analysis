// Loss functions. forward() returns the scalar loss and caches what
// backward() needs; backward() returns dL/d(prediction).
#pragma once

#include <vector>

#include "nn/tensor.h"

namespace nn {

// L = 0.5 * sum((pred - target)^2) / rows
// With a sigmoid output this gives exactly the classic BP output-node error
// term  (target - out) * out * (1 - out)  used by BP_Output_Node::Compute_Error.
class MSELoss {
public:
    real forward(const Tensor& pred, const Tensor& target);
    Tensor backward() const;

private:
    Tensor diff_;
    int rows_ = 0;
};

}  // namespace nn
