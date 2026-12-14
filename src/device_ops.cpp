#include "device_ops.h"

#include "cuda_kernels.h"
#include "nn/ops.h"
#include "ops_cuda.h"

namespace nn {
namespace dev {

bool enabled() { return ops::cuda_enabled(); }

bool prefer(const Tensor& x, long long work) {
    if (!enabled()) return false;
    return device_only(x) || work >= ops::cuda_min_work();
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

}  // namespace dev
}  // namespace nn
