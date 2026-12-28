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
    // A const read: it keeps a GPU copy of the table valid. A tied output head
    // reads the same table on the GPU, and a non-const read here would make it
    // upload the whole table again for every generated token.
    const real* table = static_cast<const Tensor&>(weight.value).data();
    for (size_t k = 0; k < ids.size(); ++k) {
        const int id = ids[k];
        if (id < 0 || id >= n_) throw std::out_of_range("Embedding: id " + std::to_string(id));
        const real* src = table + static_cast<size_t>(id) * d_;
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
    const int K = static_cast<int>(ids_.size());
    real* gw = weight.grad.data();
    const real* gy = dy.data();
    if (static_cast<long long>(K) * d_ < 65536) {
        for (int k = 0; k < K; ++k) {
            real* dst = gw + static_cast<size_t>(ids_[k]) * d_;
            const real* g = gy + static_cast<size_t>(k) * d_;
            for (int j = 0; j < d_; ++j) dst[j] += g[j];
        }
        return;
    }
    // Rows with the same id add into the same table row. A stable counting
    // sort groups the positions by id; then each id is one task that adds its
    // rows in their original order: no races, and the same sums whatever the
    // number of threads.
    std::vector<int> start(static_cast<size_t>(n_) + 1, 0), order(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) ++start[static_cast<size_t>(ids_[k]) + 1];
    for (int i = 0; i < n_; ++i) start[i + 1] += start[i];
    {
        std::vector<int> next(start.begin(), start.end() - 1);
        for (int k = 0; k < K; ++k) order[next[ids_[k]]++] = k;
    }
#pragma omp parallel for schedule(dynamic, 16)
    for (int id = 0; id < n_; ++id) {
        if (start[id] == start[id + 1]) continue;
        real* dst = gw + static_cast<size_t>(id) * d_;
        for (int r = start[id]; r < start[id + 1]; ++r) {
            const real* g = gy + static_cast<size_t>(order[r]) * d_;
            for (int j = 0; j < d_; ++j) dst[j] += g[j];
        }
    }
}

}  // namespace nn
