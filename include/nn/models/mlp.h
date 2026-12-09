// Multi-layer perceptron built from layer sizes, e.g. {4, 5, 3}:
//   Linear(4,5) -> act -> Linear(5,3) -> out_act
// This is the tensor equivalent of Generic_BackProp<...>(lr, mt, 3, {4,5,3}).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nn/layers/activations.h"
#include "nn/layers/linear.h"
#include "nn/layers/sequential.h"

namespace nn {

inline std::unique_ptr<Sequential> make_mlp(const std::vector<int>& sizes, const std::string& hidden_act,
                                            const std::string& out_act, Rng& rng) {
    std::unique_ptr<Sequential> net(new Sequential());
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        net->emplace<Linear>(sizes[i], sizes[i + 1], rng, true, "fc" + std::to_string(i));
        const bool last = i + 2 == sizes.size();
        net->add(make_activation(last ? out_act : hidden_act));
    }
    return net;
}

}  // namespace nn
