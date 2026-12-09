#include "nn/tensor.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace nn {

size_t shape_numel(const std::vector<int>& shape) {
    size_t n = 1;
    for (int d : shape) {
        if (d < 0) throw std::invalid_argument("negative tensor dimension");
        n *= static_cast<size_t>(d);
    }
    return shape.empty() ? 0 : n;
}

Tensor::Tensor(std::vector<int> shape, real fill)
    : shape_(std::move(shape)), data_(shape_numel(shape_), fill) {}

int Tensor::dim(int i) const {
    if (i < 0) i += ndim();
    if (i < 0 || i >= ndim()) throw std::out_of_range("Tensor::dim index " + std::to_string(i));
    return shape_[static_cast<size_t>(i)];
}

void Tensor::fill(real v) { std::fill(data_.begin(), data_.end(), v); }

void Tensor::reshape(std::vector<int> shape) {
    if (shape_numel(shape) != data_.size()) {
        throw std::invalid_argument("Tensor::reshape size mismatch: " + shape_str());
    }
    shape_ = std::move(shape);
}

std::string Tensor::shape_str() const {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < shape_.size(); ++i) os << (i ? "," : "") << shape_[i];
    os << "]";
    return os.str();
}

void Tensor::add_(const Tensor& o) {
    if (o.size() != size()) throw std::invalid_argument("Tensor::add_ size mismatch");
    for (size_t i = 0; i < data_.size(); ++i) data_[i] += o.data_[i];
}

}  // namespace nn
