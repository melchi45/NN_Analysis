// cuBLAS implementation of the linear-layer matrix products (NN_USE_CUDA).
//
// Step 1 of the GPU backend: tensors still live in host memory, so every call
// copies its operands to the device, runs one GEMM per product and copies the
// result back. This pays off for large products only; ops.cpp therefore sends
// a product here only when N*I*O >= cuda_min_work().
//
// Row-major <-> column-major: cuBLAS is column-major, and a row-major [R, C]
// array is the column-major [C, R] matrix, i.e. its transpose. With that,
//   y[N,O]  = x W^T   is   y^T  (O x N) = W^T(cm: I x O)^T * x^T(cm: I x N)
//   dx[N,I] = dy W    is   dx^T (I x N) = W^T(cm: I x O)   * dy^T(cm: O x N)
//   dW[O,I] = dy^T x  is   dW^T (I x O) = x^T(cm: I x N)   * (dy^T(cm: O x N))^T
// The bias add, the bias gradient and the dW accumulation are O(N*O) or
// O(O*I) and stay on the host.
#include "ops_cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdio>
#include <mutex>
#include <string>
#include <sstream>
#include <vector>

namespace nn {
namespace ops {
namespace cuda_detail {

namespace {

// A device allocation that only grows.
struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    bool reserve(size_t n) {
        if (n <= bytes) return true;
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
        if (cudaMalloc(&ptr, n) != cudaSuccess) {
            ptr = nullptr;
            return false;
        }
        bytes = n;
        return true;
    }
    real* get() const { return static_cast<real*>(ptr); }
};

struct Context {
    std::mutex mu;
    bool tried = false;
    bool ok = false;
    std::string info = "CUDA not initialized";
    cublasHandle_t handle = nullptr;
    DeviceBuffer a, b, c, d;     // operands and result
    std::vector<real> host_tmp;  // dW product before it is accumulated
    long long calls = 0;
};

// Intentionally never destroyed: freeing CUDA resources from a static
// destructor can run after the CUDA runtime has already been unloaded.
Context& ctx() {
    static Context* c = new Context;
    return *c;
}

bool init_locked(Context& c) {
    if (c.tried) return c.ok;
    c.tried = true;
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0) {
        c.info = std::string("no CUDA device (") +
                 (e != cudaSuccess ? cudaGetErrorString(e) : "0 devices") + ")";
        return false;
    }
    int dev = 0;
    cudaDeviceProp prop{};
    if ((e = cudaGetDevice(&dev)) != cudaSuccess ||
        (e = cudaGetDeviceProperties(&prop, dev)) != cudaSuccess) {
        c.info = std::string("cannot query the CUDA device: ") + cudaGetErrorString(e);
        return false;
    }
    if (cublasCreate(&c.handle) != CUBLAS_STATUS_SUCCESS) {
        c.info = "cublasCreate failed";
        return false;
    }
    int rt = 0, blas = 0;
    cudaRuntimeGetVersion(&rt);
    cublasGetVersion(c.handle, &blas);
    std::ostringstream os;
    os << prop.name << " (sm_" << prop.major << prop.minor << ", "
       << (prop.totalGlobalMem >> 20) << " MiB), CUDA runtime " << rt / 1000 << "."
       << (rt % 1000) / 10 << ", cuBLAS " << blas;
    c.info = os.str();
    c.ok = true;
    return true;
}

// Disables the GPU path after a failure and reports why (once).
bool fail_locked(Context& c, const char* what, const char* detail) {
    std::fprintf(stderr, "nn: CUDA %s failed (%s); using the CPU from now on\n", what, detail);
    c.info = std::string("disabled after an error in ") + what;
    c.ok = false;
    return false;
}

bool upload(Context& c, real* dst, const real* src, size_t n) {
    const cudaError_t e = cudaMemcpy(dst, src, n * sizeof(real), cudaMemcpyHostToDevice);
    return e == cudaSuccess || fail_locked(c, "cudaMemcpy (to device)", cudaGetErrorString(e));
}

bool download(Context& c, real* dst, const real* src, size_t n) {
    const cudaError_t e = cudaMemcpy(dst, src, n * sizeof(real), cudaMemcpyDeviceToHost);
    return e == cudaSuccess || fail_locked(c, "cudaMemcpy (to host)", cudaGetErrorString(e));
}

bool reserve(Context& c, DeviceBuffer& buf, size_t n) {
    return buf.reserve(n * sizeof(real)) || fail_locked(c, "cudaMalloc", "out of device memory?");
}

// C = op(A) * op(B), column-major, alpha = 1, beta = 0.
cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                    const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    const float one = 1.0f, zero = 0.0f;
    return cublasSgemm(h, ta, tb, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
}
cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                    const double* A, int lda, const double* B, int ldb, double* C, int ldc) {
    const double one = 1.0, zero = 0.0;
    return cublasDgemm(h, ta, tb, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
}

bool check(Context& c, cublasStatus_t s) {
    if (s == CUBLAS_STATUS_SUCCESS) {
        ++c.calls;
        return true;
    }
    const std::string status = "status " + std::to_string(static_cast<int>(s));
    return fail_locked(c, "cuBLAS GEMM", status.c_str());
}

}  // namespace

bool available() {
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    return init_locked(c);
}

std::string description() {
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    init_locked(c);
    return c.info;
}

long long gemm_calls() {
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    return c.calls;
}

bool linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O) {
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    if (!init_locked(c)) return false;
    const size_t nx = static_cast<size_t>(N) * I, nw = static_cast<size_t>(O) * I,
                 ny = static_cast<size_t>(N) * O;
    if (!reserve(c, c.a, nx) || !reserve(c, c.b, nw) || !reserve(c, c.c, ny)) return false;
    if (!upload(c, c.a.get(), x, nx) || !upload(c, c.b.get(), W, nw)) return false;
    if (!check(c, gemm(c.handle, CUBLAS_OP_T, CUBLAS_OP_N, O, N, I, c.b.get(), I, c.a.get(), I,
                       c.c.get(), O)))
        return false;
    if (!download(c, y, c.c.get(), ny)) return false;
    if (b) {
#pragma omp parallel for schedule(static) if (ny >= (1u << 16))
        for (int n = 0; n < N; ++n) {
            real* yr = y + static_cast<size_t>(n) * O;
            for (int o = 0; o < O; ++o) yr[o] += b[o];
        }
    }
    return true;
}

bool linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                     int N, int I, int O) {
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    if (!init_locked(c)) return false;
    const size_t nx = static_cast<size_t>(N) * I, nw = static_cast<size_t>(O) * I,
                 ny = static_cast<size_t>(N) * O;
    const size_t nout = nx > nw ? nx : nw;
    if (!reserve(c, c.a, nx) || !reserve(c, c.b, nw) || !reserve(c, c.c, nout) || !reserve(c, c.d, ny))
        return false;
    if (!upload(c, c.a.get(), x, nx) || !upload(c, c.d.get(), dy, ny)) return false;

    // dW += dy^T x: the product goes to a host buffer and is added there, so the
    // old dW never has to be uploaded.
    if (!check(c, gemm(c.handle, CUBLAS_OP_N, CUBLAS_OP_T, I, O, N, c.a.get(), I, c.d.get(), O,
                       c.c.get(), I)))
        return false;
    c.host_tmp.resize(nw);
    if (!download(c, c.host_tmp.data(), c.c.get(), nw)) return false;
    const real* tmp = c.host_tmp.data();
    // (MSVC only supports OpenMP 2.0: signed int loop variables.)
#pragma omp parallel for schedule(static) if (nw >= (1u << 16))
    for (int o = 0; o < O; ++o) {
        real* dwr = dW + static_cast<size_t>(o) * I;
        const real* tr = tmp + static_cast<size_t>(o) * I;
        for (int i = 0; i < I; ++i) dwr[i] += tr[i];
    }

    // dx = dy W (overwritten)
    if (dx) {
        if (!upload(c, c.b.get(), W, nw)) return false;
        if (!check(c, gemm(c.handle, CUBLAS_OP_N, CUBLAS_OP_N, I, N, O, c.b.get(), I, c.d.get(), O,
                           c.c.get(), I)))
            return false;
        if (!download(c, dx, c.c.get(), nx)) return false;
    }

    // db += column sums of dy, in the same order as the CPU loop.
    if (db) {
#pragma omp parallel for schedule(static) if (ny >= (1u << 16))
        for (int o = 0; o < O; ++o) {
            real s = 0;
            for (int n = 0; n < N; ++n) s += dy[static_cast<size_t>(n) * O + o];
            db[o] += s;
        }
    }
    return true;
}

}  // namespace cuda_detail
}  // namespace ops
}  // namespace nn
