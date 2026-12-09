// Module / Layer abstractions.
//
// Classic design                     ->  this design
//   Base_Node::Run()                 ->  Layer::forward()  (whole layer at once)
//   BP_*_Node::Learn() delta rule    ->  Layer::backward() (returns dL/dinput,
//                                        accumulates dL/dparam into grad)
//   BP_Link::Update_Weight()         ->  Optimizer::step()  (see optim.h)
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nn/tensor.h"

namespace nn {

class Module {
public:
    virtual ~Module() = default;

    // Append this module's parameters (and its children's) to `out`.
    virtual void collect_parameters(std::vector<Parameter*>& out) { (void)out; }

    std::vector<Parameter*> parameters();
    void zero_grad();
    size_t num_parameters();

    // Training / evaluation mode. Only layers with stochastic behaviour
    // (Dropout) care; containers override set_training to forward the mode
    // to their children. New modules start in training mode.
    virtual void set_training(bool on) { training_ = on; }
    bool training() const { return training_; }

protected:
    bool training_ = true;
};

// A layer maps a tensor of shape [..., in] to [..., out].
// forward() caches what backward() needs, so call them in pairs.
class Layer : public Module {
public:
    virtual Tensor forward(const Tensor& x) = 0;
    virtual Tensor backward(const Tensor& dy) = 0;
    virtual std::string name() const = 0;
};

using LayerPtr = std::unique_ptr<Layer>;

}  // namespace nn
