#include "nn/layers/embedding.h"

#include <algorithm>
#include <stdexcept>

#ifdef NN_USE_CUDA
#include "device_ops.h"
#endif

namespace nn {

Embedding::Embedding(int num_embeddings, int dim, Rng& rng, real init_std, const std::string& name)
    : weight(name + ".weight", {num_embeddings, dim}), n_(num_embeddings), d_(dim) {
    rng.fill_normal(weight.value, init_std);
}

Tensor Embedding::forward(const std::vector<int>& ids, std::vector<int> out_shape) {
    if (shape_numel(out_shape) != ids.size()) {
        throw std::invalid_argument("Embedding: ids do not match the requested shape");
    }
    ids_ = ids;
#ifdef NN_USE_CUDA
    // A table that lives on the GPU (updated there by AdamW) is read there.
    if (dev::prefer(weight.value, static_cast<long long>(ids.size()) * d_ * dev::kElementWork))
        return dev::embedding_forward(weight.value, ids, std::move(out_shape));
#endif
    out_shape.push_back(d_);
    Tensor y(out_shape);
    for (size_t k = 0; k < ids.size(); ++k) {
        const int id = ids[k];
        if (id < 0 || id >= n_) throw std::out_of_range("Embedding: id " + std::to_string(id));
        const real* src = weight.value.data() + static_cast<size_t>(id) * d_;
        std::copy(src, src + d_, y.data() + k * d_);
    }
    return y;
}

void Embedding::backward(const Tensor& dy) {
#ifdef NN_USE_CUDA
    if (dev::prefer(dy, static_cast<long long>(ids_.size()) * d_ * dev::kElementWork) ||
        (dev::device_only(weight.grad) && dev::enabled())) {
        dev::embedding_backward(weight.grad, dy, ids_);
        return;
    }
#endif
    for (size_t k = 0; k < ids_.size(); ++k) {
        real* dst = weight.grad.data() + static_cast<size_t>(ids_[k]) * d_;
        const real* g = dy.data() + k * d_;
        for (int j = 0; j < d_; ++j) dst[j] += g[j];
    }
}

}  // namespace nn
