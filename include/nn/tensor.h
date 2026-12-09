// Dense row-major tensor.
//
// This replaces the classic design where every neuron (Base_Node) and every
// weight (Base_Link) was its own heap object connected through linked lists.
// A layer's weights now live in one contiguous array, so a layer is a matrix
// multiplication instead of a pointer walk.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace nn {

#ifdef NN_REAL_DOUBLE
using real = double;  // used by the gradient-check tests
#else
using real = float;
#endif

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<int> shape, real fill = real(0));

    const std::vector<int>& shape() const { return shape_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    int dim(int i) const;  // negative index counts from the end
    size_t size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    // A tensor of shape [..., C] is viewed as a matrix of rows() x cols().
    int cols() const { return shape_.empty() ? 0 : shape_.back(); }
    int rows() const { return cols() ? static_cast<int>(size() / cols()) : 0; }

    real* data() { return data_.data(); }
    const real* data() const { return data_.data(); }
    real& operator[](size_t i) { return data_[i]; }
    const real& operator[](size_t i) const { return data_[i]; }
    real& at(int r, int c) { return data_[static_cast<size_t>(r) * cols() + c]; }
    const real& at(int r, int c) const { return data_[static_cast<size_t>(r) * cols() + c]; }

    void fill(real v);
    void zero() { fill(real(0)); }
    void reshape(std::vector<int> shape);  // total size must not change
    bool same_shape(const Tensor& o) const { return shape_ == o.shape_; }
    std::string shape_str() const;

    void add_(const Tensor& o);  // this += o (same size)

private:
    std::vector<int> shape_;
    std::vector<real> data_;
};

// A trainable parameter: value and the gradient accumulated by backward().
struct Parameter {
    std::string name;
    Tensor value;
    Tensor grad;

    Parameter() = default;
    Parameter(std::string n, const std::vector<int>& shape)
        : name(std::move(n)), value(shape), grad(shape) {}
};

size_t shape_numel(const std::vector<int>& shape);

}  // namespace nn
