// Optimizers: turn accumulated gradients into weight updates.
// SGD with momentum is the vectorized form of BP_Link::Update_Weight():
//   delta = -lr * grad + momentum * previous_delta;   w += delta
#pragma once

#include <iosfwd>
#include <string>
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

    // Exact (bit-for-bit) save/restore of the internal state, used to resume
    // training. The parameter list must have the same order and shapes.
    virtual std::string kind() const = 0;
    virtual void save_state(std::ostream& out) const = 0;
    virtual void load_state(std::istream& in) = 0;

protected:
    std::vector<Parameter*> params_;
    real lr_;
};

class SGD : public Optimizer {
public:
    SGD(std::vector<Parameter*> params, real lr, real momentum = 0, real weight_decay = 0);
    void step() override;
    std::string kind() const override { return "sgd"; }
    void save_state(std::ostream& out) const override;
    void load_state(std::istream& in) override;

private:
    real momentum_, weight_decay_;
    std::vector<Tensor> delta_;  // previous update (classic DELTA link value)
};

// AdamW (Adam with decoupled weight decay), the standard optimizer for
// transformers. Weight decay is only applied to matrices (ndim >= 2), not to
// biases or LayerNorm gains.
class AdamW : public Optimizer {
public:
    AdamW(std::vector<Parameter*> params, real lr, real beta1 = real(0.9), real beta2 = real(0.999),
          real eps = real(1e-8), real weight_decay = real(0.01));
    void step() override;
    long long steps() const { return t_; }
    std::string kind() const override { return "adamw"; }
    void save_state(std::ostream& out) const override;
    void load_state(std::istream& in) override;

private:
    real beta1_, beta2_, eps_, weight_decay_;
    long long t_ = 0;
    std::vector<Tensor> m_, v_;
};

// Scale all gradients so their global L2 norm is at most max_norm.
// Returns the norm before clipping.
real clip_grad_norm(const std::vector<Parameter*>& params, real max_norm);

// Dynamic loss scaling for fp16 products (Micikevicius et al., 2018).
// fp16 has no values below 2^-24, so small gradients would become 0 in the
// rounded dy of the backward products. Training multiplies the loss gradient
// by scale() before backward, and unscale() divides the parameter gradients
// by it afterwards. If the gradients are not finite (the scaled values
// overflowed fp16), the step is skipped and the scale halved; after
// `growth_interval` good steps in a row it is doubled.
class LossScaler {
public:
    explicit LossScaler(double scale = 65536.0, int growth_interval = 2000)
        : scale_(scale), interval_(growth_interval) {}
    real scale() const { return static_cast<real>(scale_); }
    void unscale(const std::vector<Parameter*>& params) const;
    // Call with whether the gradients were finite (e.g. the norm returned
    // by clip_grad_norm); returns that value: true means apply the step.
    bool update(bool finite);

    double value() const { return scale_; }
    int good_steps() const { return good_; }
    long long skipped() const { return skipped_; }
    void restore(double scale, int good_steps, long long skipped) {
        scale_ = scale, good_ = good_steps, skipped_ = skipped;
    }

private:
    double scale_;
    int interval_;
    int good_ = 0;
    long long skipped_ = 0;
};

// Cosine learning-rate schedule with linear warmup.
real cosine_lr(long long step, long long warmup, long long total, real max_lr, real min_lr);

}  // namespace nn
