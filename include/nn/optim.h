// Optimizers: turn accumulated gradients into weight updates.
// SGD with momentum is the vectorized form of BP_Link::Update_Weight():
//   delta = -lr * grad + momentum * previous_delta;   w += delta
#pragma once

#include <vector>

#include "nn/tensor.h"

namespace nn {

class Optimizer {
public:
    explicit Optimizer(std::vector<Parameter*> params, real lr) : params_(std::move(params)), lr_(lr) {}
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    void zero_grad();
    void set_lr(real lr) { lr_ = lr; }
    real lr() const { return lr_; }

protected:
    std::vector<Parameter*> params_;
    real lr_;
};

class SGD : public Optimizer {
public:
    SGD(std::vector<Parameter*> params, real lr, real momentum = 0, real weight_decay = 0);
    void step() override;

private:
    real momentum_, weight_decay_;
    std::vector<Tensor> delta_;  // previous update (classic DELTA link value)
};

}  // namespace nn
