// Inverted dropout (Srivastava et al., 2014).
//
// Training mode: every element is kept with probability 1-p and then scaled
// by 1/(1-p), so the expected value of the output equals the input.
// Evaluation mode (or p = 0): identity, no random numbers are drawn.
//
// CUDA builds: an input that lives on the GPU is masked there. One 64-bit
// seed is drawn from the generator per mask and each element is kept
// according to a hash of (seed, index); backward recomputes the mask from the
// seed (see src/cuda_kernels.h). The masks differ from the CPU ones but have
// the same distribution, and runs stay reproducible and resumable.
//
// Note: dropout is covered by U.S. patent US 9,406,017 B2 (see
// docs/09_references_ip.md). It is off by default in this project.
#pragma once

#include "nn/module.h"
#include "nn/random.h"

namespace nn {

class Dropout : public Layer {
public:
    explicit Dropout(real p = 0) : p_(p) {}

    // The generator used for the masks (must outlive the layer while
    // training with p > 0). Using the training RNG keeps runs resumable.
    void set_rng(Rng* rng) { rng_ = rng; }
    real p() const { return p_; }
    bool active() const { return training_ && p_ > 0; }

    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::string name() const override { return "Dropout"; }

    // Fill `mask` (same size as `like`) with 0 or 1/(1-p).
    static void make_mask(Tensor& mask, real p, Rng& rng);

private:
    real p_;
    Rng* rng_ = nullptr;
    bool applied_ = false;
    bool on_device_ = false;       // the mask is the GPU hash of seed_
    unsigned long long seed_ = 0;
    Tensor mask_;
};

}  // namespace nn
