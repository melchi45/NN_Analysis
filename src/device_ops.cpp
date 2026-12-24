#include "device_ops.h"

#include <stdexcept>
#include <string>

#include "cuda_kernels.h"
#include "nn/ops.h"
#include "ops_cuda.h"

namespace nn {
namespace dev {

bool enabled() { return ops::cuda_enabled(); }

bool prefer(const Tensor& x, long long work) {
    // Size and placement first: enabled() initializes CUDA on its first call,
    // which small models that never use the GPU should not pay for.
    if (!device_only(x) && work < ops::cuda_min_work()) return false;
    return enabled();
}

// Row-major [rows, cols] is column-major [cols, rows] for cuBLAS, so every
// product below is written for the transposed (column-major) operands.
Tensor linear_forward(const Tensor& x, const Tensor& W, const Tensor* b, int O) {
    const int I = x.cols(), N = x.rows();
    std::vector<int> shape = x.shape();
    shape.back() = O;
    Tensor y = Tensor::device(shape);
    real* yp = y.device_out();
    // y^T[O, N] = W[O, I] (column-major: W^T op) * x^T[I, N]
    ops::cuda_detail::gemm_device(true, false, O, N, I, W.device_read(), I, x.device_read(), I, yp, O, false);
    if (b) cudak::bias_add(yp, b->device_read(), N, O);
    return y;
}

Tensor linear_backward(const Tensor& dy, const Tensor& x, const Tensor& W, Tensor& dW, Tensor* db) {
    const int I = x.cols(), N = x.rows(), O = dy.cols();
    const real* dyp = dy.device_read();
    const real* xp = x.device_read();
    // dW^T[I, O] += x^T[I, N] * dy[N, O]
    ops::cuda_detail::gemm_device(false, true, I, O, N, xp, I, dyp, O, dW.device_write(), I, true);
    if (db) cudak::col_sum_add(db->device_write(), dyp, N, O);
    // dx^T[I, N] = W^T[I, O] * dy^T[O, N]
    Tensor dx = Tensor::device(x.shape());
    ops::cuda_detail::gemm_device(false, false, I, N, O, W.device_read(), I, dyp, O, dx.device_out(), I, false);
    return dx;
}

namespace {
int half_code(Precision p) { return p == Precision::bf16 ? 1 : 2; }
}  // namespace

Tensor linear_forward_half(HalfTensor& x, HalfTensor& W, const Tensor* b, int O) {
    const int I = x.cols(), N = x.rows();
    std::vector<int> shape = x.shape();
    shape.back() = O;
    Tensor y = Tensor::device(shape);
    real* yp = y.device_out();
    ops::cuda_detail::gemm_device_half(true, false, O, N, I, W.device(), I, x.device(), I, yp, O, false,
                                       half_code(x.format()));
    if (b) cudak::bias_add(yp, b->device_read(), N, O);
    return y;
}

Tensor linear_backward_half(const Tensor& dy, HalfTensor& x, HalfTensor& W, Tensor& dW, Tensor* db) {
    const int I = x.cols(), N = x.rows(), O = dy.cols();
    HalfTensor dyh;
    dyh.assign(dy, x.format(), true);
    const int code = half_code(x.format());
    ops::cuda_detail::gemm_device_half(false, true, I, O, N, x.device(), I, dyh.device(), O, dW.device_write(), I,
                                       true, code);
    if (db) cudak::col_sum_add(db->device_write(), dy.device_read(), N, O);
    Tensor dx = Tensor::device(x.shape());
    ops::cuda_detail::gemm_device_half(false, false, I, N, O, W.device(), I, dyh.device(), O, dx.device_out(), I,
                                       false, code);
    return dx;
}

namespace {

// A host vector of ints copied to a block of the caching allocator. The block
// goes back to the cache when this object dies; kernels that still read it
// are queued before any later reuse (all work runs on the default stream).
class DeviceInts {
public:
    explicit DeviceInts(const std::vector<int>& v) : bytes_(v.size() * sizeof(int)) {
        if (!bytes_) return;
        p_ = ops::cuda_detail::device_alloc(bytes_);
        ops::cuda_detail::copy_to_device(p_, v.data(), bytes_);
    }
    ~DeviceInts() {
        if (p_) ops::cuda_detail::device_free(p_, bytes_);
    }
    DeviceInts(const DeviceInts&) = delete;
    DeviceInts& operator=(const DeviceInts&) = delete;
    const int* get() const { return static_cast<const int*>(p_); }

private:
    void* p_ = nullptr;
    size_t bytes_;
};

void check_ids(const std::vector<int>& ids, int n, const char* what) {
    for (int id : ids)
        if (id < 0 || id >= n) throw std::out_of_range(std::string(what) + ": id " + std::to_string(id));
}

}  // namespace

Tensor embedding_forward(const Tensor& W, const std::vector<int>& ids, std::vector<int> out_shape) {
    const int n = W.rows(), d = W.cols();
    check_ids(ids, n, "Embedding");
    out_shape.push_back(d);
    Tensor y = Tensor::device(out_shape);
    const DeviceInts dids(ids);
    cudak::embedding_forward(y.device_out(), W.device_read(), dids.get(), static_cast<int>(ids.size()), d);
    return y;
}

void embedding_backward(Tensor& dW, const Tensor& dy, const std::vector<int>& ids) {
    const DeviceInts dids(ids);
    const real* g = dy.device_read();
    cudak::embedding_backward(dW.device_write(), g, dids.get(), static_cast<int>(ids.size()), dW.cols());
}

double softmax_ce_forward(const Tensor& logits, const std::vector<int>& targets, Tensor& probs, int counted) {
    const int N = logits.rows(), V = logits.cols();
    for (int t : targets)  // kIgnore (-1) is allowed: that row is skipped
        if (t < -1 || t >= V) throw std::out_of_range("SoftmaxCrossEntropy: id " + std::to_string(t));
    probs = Tensor::device(logits.shape());
    const DeviceInts dt(targets);
    const size_t bytes = static_cast<size_t>(N) * sizeof(double);
    void* rl = ops::cuda_detail::device_alloc(bytes);
    std::vector<double> loss(static_cast<size_t>(N));
    try {
        cudak::softmax_ce_forward(probs.device_out(), static_cast<double*>(rl), logits.device_read(), dt.get(),
                                  N, V);
        ops::cuda_detail::copy_to_host(loss.data(), rl, bytes);
    } catch (...) {
        ops::cuda_detail::device_free(rl, bytes);
        throw;
    }
    ops::cuda_detail::device_free(rl, bytes);
    double s = 0;  // ignored rows hold 0
    for (double l : loss) s += l;
    return counted > 0 ? s / counted : 0.0;
}

Tensor softmax_ce_backward(const Tensor& probs, const std::vector<int>& targets, int counted) {
    Tensor g = Tensor::device(probs.shape());
    const DeviceInts dt(targets);
    cudak::softmax_ce_backward(g.device_out(), probs.device_read(), dt.get(), probs.rows(), probs.cols(), counted);
    return g;
}

}  // namespace dev
}  // namespace nn
