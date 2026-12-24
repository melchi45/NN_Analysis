// Resumable training state.
//
// A model checkpoint (serialize.h) stores float32 weights for inference. To
// continue an interrupted run *exactly* as if it had never stopped, more is
// needed: the current (not the best) weights in full precision, the
// optimizer's internal state (AdamW moments and step count), the data RNG,
// and the progress counters. This file stores all of them:
//
//   "NNST" u32 version
//   i64 step, f64 best_val, i32 best_step
//   string rng_state                 (textual mt19937_64 state, portable)
//   string optimizer_kind
//   u32 n_params, n x (string name, exact tensor)
//   optimizer state                  (Optimizer::save_state)
#pragma once

#include <string>
#include <vector>

#include "nn/optim.h"
#include "nn/random.h"
#include "nn/tensor.h"

namespace nn {

struct TrainProgress {
    long long step = 0;  // next step to run (its evaluation is already done)
    double best_val = 1e30;
    int best_step = 0;
    // Mixed precision (state version 2): the format of the run, and the fp16
    // loss scaler, so that a resumed fp16 run continues with the same scale.
    std::string precision = "fp32";
    double loss_scale = 0;
    int scale_good = 0;
    long long scale_skipped = 0;
};

void save_train_state(const std::string& path, const TrainProgress& progress, const Rng& rng,
                      const std::vector<Parameter*>& params, const Optimizer& opt);

// Restores everything into already constructed objects. Parameter names,
// shapes, precision and the optimizer kind must match.
void load_train_state(const std::string& path, TrainProgress& progress, Rng& rng,
                      const std::vector<Parameter*>& params, Optimizer& opt);

// FNV-1a hash of the exact parameter values: a compact fingerprint used to
// check that a resumed run ends with bit-identical weights.
unsigned long long parameter_checksum(const std::vector<Parameter*>& params);

}  // namespace nn
