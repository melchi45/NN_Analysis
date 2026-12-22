#include "nn/tensor.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "nn/ops.h"
#include "ops_cuda.h"
#endif

namespace nn {

namespace {
// Serializes host<->device transitions. Host access can happen inside OpenMP
// loops, so several threads may find the same tensor out of date at once:
// the first one copies, the others wait and then see the new state.
std::mutex& sync_mutex() {
    static std::mutex m;
    return m;
}

std::atomic<long long> g_downloads{0}, g_uploads{0};

#ifndef NN_USE_CUDA
[[noreturn]] void no_cuda() {
    throw std::logic_error("nn: device tensors need a build with -DNN_USE_CUDA=ON");
}
#endif
}  // namespace

namespace ops {
long long cuda_tensor_downloads() { return g_downloads.load(); }
long long cuda_tensor_uploads() { return g_uploads.load(); }
}  // namespace ops

size_t shape_numel(const std::vector<int>& shape) {
    size_t n = 1;
    for (int d : shape) {
        if (d < 0) throw std::invalid_argument("negative tensor dimension");
        n *= static_cast<size_t>(d);
    }
    return shape.empty() ? 0 : n;
}

Tensor::Tensor(std::vector<int> shape, real fill)
    : shape_(std::move(shape)), numel_(shape_numel(shape_)), data_(numel_, fill) {}

Tensor Tensor::device(std::vector<int> shape) {
    Tensor t;
    t.shape_ = std::move(shape);
    t.numel_ = shape_numel(t.shape_);
#ifdef NN_USE_CUDA
    t.ensure_device_alloc();
    t.state_.store(kDevice, std::memory_order_release);
#else
    no_cuda();
#endif
    return t;
}

void Tensor::copy_from(const Tensor& o) {
    shape_ = o.shape_;
    numel_ = o.numel_;
    const int st = o.state_.load(std::memory_order_acquire);
    if (st & kHost)
        data_ = o.data_;
    else
        data_.clear();
#ifdef NN_USE_CUDA
    if ((st & kDevice) && numel_) {
        ensure_device_alloc();
        ops::cuda_detail::copy_on_device(dev_, o.dev_, numel_ * sizeof(real));
    }
#endif
    state_.store(st, std::memory_order_release);
}

Tensor::Tensor(const Tensor& o) { copy_from(o); }

Tensor::Tensor(Tensor&& o) noexcept
    : shape_(std::move(o.shape_)),
      numel_(o.numel_),
      data_(std::move(o.data_)),
      dev_(o.dev_),
      state_(o.state_.load(std::memory_order_acquire)) {
    o.numel_ = 0;
    o.dev_ = nullptr;
    o.shape_.clear();
    o.data_.clear();
    o.state_.store(kHost, std::memory_order_release);
}

Tensor& Tensor::operator=(const Tensor& o) {
    if (this == &o) return *this;
    if (o.numel_ != numel_) free_device();  // a same-size device block is reused
    copy_from(o);
    return *this;
}

Tensor& Tensor::operator=(Tensor&& o) noexcept {
    if (this == &o) return *this;
    free_device();
    shape_ = std::move(o.shape_);
    numel_ = o.numel_;
    data_ = std::move(o.data_);
    dev_ = o.dev_;
    state_.store(o.state_.load(std::memory_order_acquire), std::memory_order_release);
    o.numel_ = 0;
    o.dev_ = nullptr;
    o.shape_.clear();
    o.data_.clear();
    o.state_.store(kHost, std::memory_order_release);
    return *this;
}

Tensor::~Tensor() { free_device(); }

void Tensor::free_device() {
#ifdef NN_USE_CUDA
    if (dev_) {
        ops::cuda_detail::device_free(dev_, numel_ * sizeof(real));
        dev_ = nullptr;
    }
#endif
}

void Tensor::ensure_device_alloc() const {
#ifdef NN_USE_CUDA
    if (!dev_ && numel_) dev_ = ops::cuda_detail::device_alloc(numel_ * sizeof(real));
#else
    no_cuda();
#endif
}

void Tensor::sync_host() const {
#ifdef NN_USE_CUDA
    std::lock_guard<std::mutex> lock(sync_mutex());
    if (state_.load(std::memory_order_acquire) != kDevice) return;  // another thread did it
    data_.resize(numel_);
    ops::cuda_detail::copy_to_host(data_.data(), dev_, numel_ * sizeof(real));
    ++g_downloads;
    state_.store(kBoth, std::memory_order_release);
#endif
}

void Tensor::make_host_only() {
    std::lock_guard<std::mutex> lock(sync_mutex());
    const int st = state_.load(std::memory_order_acquire);
    if (st == kHost) return;
#ifdef NN_USE_CUDA
    if (st == kDevice) {
        data_.resize(numel_);
        ops::cuda_detail::copy_to_host(data_.data(), dev_, numel_ * sizeof(real));
        ++g_downloads;
    }
#endif
    // The device block stays allocated for the next upload; only its validity goes.
    state_.store(kHost, std::memory_order_release);
}

const real* Tensor::device_read() const {
#ifdef NN_USE_CUDA
    if (!numel_) return nullptr;
    std::lock_guard<std::mutex> lock(sync_mutex());
    ensure_device_alloc();
    if (state_.load(std::memory_order_acquire) == kHost) {
        ops::cuda_detail::copy_to_device(dev_, data_.data(), numel_ * sizeof(real));
        ++g_uploads;
        state_.store(kBoth, std::memory_order_release);
    }
    return static_cast<const real*>(dev_);
#else
    no_cuda();
#endif
}

real* Tensor::device_write() {
#ifdef NN_USE_CUDA
    device_read();
    state_.store(kDevice, std::memory_order_release);
    return static_cast<real*>(dev_);
#else
    no_cuda();
#endif
}

real* Tensor::device_out() {
#ifdef NN_USE_CUDA
    if (!numel_) return nullptr;
    std::lock_guard<std::mutex> lock(sync_mutex());
    ensure_device_alloc();
    state_.store(kDevice, std::memory_order_release);
    return static_cast<real*>(dev_);
#else
    no_cuda();
#endif
}

int Tensor::dim(int i) const {
    if (i < 0) i += ndim();
    if (i < 0 || i >= ndim()) throw std::out_of_range("Tensor::dim index " + std::to_string(i));
    return shape_[static_cast<size_t>(i)];
}

void Tensor::fill(real v) {
#ifdef NN_USE_CUDA
    // A tensor that lives only on the GPU (e.g. a gradient between steps) is
    // filled there.
    if (state_.load(std::memory_order_acquire) == kDevice && ops::cuda_enabled()) {
        cudak::fill(device_out(), v, numel_);
        return;
    }
#endif
    real* p = data();
    std::fill(p, p + numel_, v);
}

void Tensor::reshape(std::vector<int> shape) {
    if (shape_numel(shape) != numel_) {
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

void Tensor::scale_(real s) {
#ifdef NN_USE_CUDA
    if (state_.load(std::memory_order_acquire) == kDevice && ops::cuda_enabled()) {
        cudak::scale(device_write(), s, numel_);
        return;
    }
#endif
    real* d = data();
    for (size_t i = 0; i < numel_; ++i) d[i] *= s;
}

void Tensor::add_(const Tensor& o) {
    if (o.size() != size()) throw std::invalid_argument("Tensor::add_ size mismatch");
#ifdef NN_USE_CUDA
    if ((on_device() && !on_host()) || (o.on_device() && !o.on_host())) {
        if (ops::cuda_enabled()) {
            const real* src = o.device_read();
            cudak::add(device_write(), src, numel_);
            return;
        }
    }
#endif
    real* d = data();
    const real* s = o.data();
    for (size_t i = 0; i < numel_; ++i) d[i] += s[i];
}

}  // namespace nn
