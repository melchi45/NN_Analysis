// Embedding table: token id -> learned vector.
// Equivalent to multiplying a one-hot input by a weight matrix, but done as a
// row lookup. The backward pass adds dL/dy into the rows that were used.
#pragma once

#include <vector>

#include "nn/module.h"
#include "nn/random.h"

namespace nn {

class Embedding : public Module {
public:
    Embedding(int num_embeddings, int dim, Rng& rng, real init_std = real(1),
              const std::string& name = "embedding");

    // ids.size() == product(out_shape[:-1]); returns shape out_shape + [dim]
    Tensor forward(const std::vector<int>& ids, std::vector<int> out_shape);
    void backward(const Tensor& dy);  // accumulates into weight.grad
    void collect_parameters(std::vector<Parameter*>& out) override { out.push_back(&weight); }

    int num_embeddings() const { return n_; }
    int dim() const { return d_; }

    Parameter weight;  // [num_embeddings, dim]

private:
    int n_, d_;
    std::vector<int> ids_;
};

}  // namespace nn
