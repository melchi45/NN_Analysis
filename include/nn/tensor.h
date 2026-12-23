// Dense row-major tensor.
//
// This replaces the classic design where every neuron (Base_Node) and every
// weight (Base_Link) was its own heap object connected through linked lists.
// A layer's weights now live in one contiguous array, so a layer is a matrix
// multiplication instead of a pointer walk.
//
// Host and device copies (CUDA backend, step 2). A tensor keeps its values in
// host memory, in GPU memory, or in both, and remembers which copy is current.
// Host access (data(), operator[], at()) first makes the host copy current,
// downloading it from the GPU when needed; the non-const forms also mark the
// GPU copy stale. GPU kernels use device_read() / device_write() /
// device_out() instead. So CPU code never sees stale values, and a chain of
// GPU operations keeps its tensors on the GPU without copies. Builds without
// NN_USE_CUDA never create a device copy; the class layout is the same in
// every build.
#pragma once

#include <atomic>
#include <cstddef>
#include <new>
#include <string>
#include <vector>

namespace nn {

#ifdef NN_REAL_DOUBLE
using real = double;  // used by the gradient-check tests
#else
using real = float;
#endif

namespace detail {
// Host memory for tensor values. Blocks of 256 KiB and more are kept after
// they are freed and handed out again for the same size, so a training step,
// which frees and allocates the same shapes every time, does not return pages
// to the operating system and fault them in again. Elements are not
// initialized here: Tensor fills them.
void* pool_alloc(size_t bytes);
void pool_free(void* p, size_t bytes) noexcept;

template <class T>
struct PoolAllocator {
    using value_type = T;
    PoolAllocator() noexcept = default;
    template <class U>
    PoolAllocator(const PoolAllocator<U>&) noexcept {}
    T* allocate(size_t n) { return static_cast<T*>(pool_alloc(n * sizeof(T))); }
    void deallocate(T* p, size_t n) noexcept { pool_free(p, n * sizeof(T)); }
    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;  // default-initialized: no zeroing
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(static_cast<Args&&>(args)...);
    }
    template <class U>
    bool operator==(const PoolAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PoolAllocator<U>&) const noexcept { return false; }
};
}  // namespace detail

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<int> shape, real fill = real(0));
    // A tensor whose only copy is uninitialized GPU memory, for kernel outputs
    // that are written completely (CUDA builds only).
    static Tensor device(std::vector<int> shape);

    Tensor(const Tensor& o);
    Tensor(Tensor&& o) noexcept;
    Tensor& operator=(const Tensor& o);
    Tensor& operator=(Tensor&& o) noexcept;
    ~Tensor();

    const std::vector<int>& shape() const { return shape_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    int dim(int i) const;  // negative index counts from the end
    size_t size() const { return numel_; }
    bool empty() const { return numel_ == 0; }

    // A tensor of shape [..., C] is viewed as a matrix of rows() x cols().
    int cols() const { return shape_.empty() ? 0 : shape_.back(); }
    int rows() const { return cols() ? static_cast<int>(size() / cols()) : 0; }

    // Host access (see the comment at the top).
    real* data() {
        host_writable();
        return data_.data();
    }
    const real* data() const {
        host_readable();
        return data_.data();
    }
    real& operator[](size_t i) {
        host_writable();
        return data_[i];
    }
    const real& operator[](size_t i) const {
        host_readable();
        return data_[i];
    }
    real& at(int r, int c) { return (*this)[static_cast<size_t>(r) * cols() + c]; }
    const real& at(int r, int c) const { return (*this)[static_cast<size_t>(r) * cols() + c]; }

    // GPU access (CUDA builds only; throws otherwise).
    // device_read():  current values on the GPU; the host copy stays valid.
    // device_write(): current values on the GPU, to be modified; host copy stale.
    // device_out():   GPU memory whose old values are not needed (no upload).
    bool on_device() const { return (state_.load(std::memory_order_acquire) & kDevice) != 0; }
    bool on_host() const { return (state_.load(std::memory_order_acquire) & kHost) != 0; }
    const real* device_read() const;
    real* device_write();
    real* device_out();

    void fill(real v);
    void zero() { fill(real(0)); }
    void reshape(std::vector<int> shape);  // total size must not change
    bool same_shape(const Tensor& o) const { return shape_ == o.shape_; }
    std::string shape_str() const;

    void add_(const Tensor& o);  // this += o (same size)
    void scale_(real s);         // this *= s

private:
    enum : int { kHost = 1, kDevice = 2, kBoth = 3 };
    void host_readable() const {
        if (state_.load(std::memory_order_acquire) == kDevice) sync_host();
    }
    void host_writable() {
        if (state_.load(std::memory_order_acquire) != kHost) make_host_only();
    }
    void sync_host() const;  // download (slow path, thread safe)
    void make_host_only();   // download if needed, then drop the device copy's validity
    void ensure_device_alloc() const;
    void free_device();
    void copy_from(const Tensor& o);

    std::vector<int> shape_;
    size_t numel_ = 0;
    mutable std::vector<real, detail::PoolAllocator<real>> data_;  // host copy (empty while it was never needed)
    mutable void* dev_ = nullptr;     // device copy (CUDA builds)
    mutable std::atomic<int> state_{kHost};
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
