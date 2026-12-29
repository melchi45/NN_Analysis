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
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>

#include "cuda_kernels.h"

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

void synchronize() {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nn: CUDA cudaDeviceSynchronize failed: ") + cudaGetErrorString(e));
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

// ---------------------------------------------------------------------------
// Device-resident tensors (step 2)
// ---------------------------------------------------------------------------
namespace {

[[noreturn]] void throw_cuda(const char* what, cudaError_t e) {
    throw std::runtime_error(std::string("nn: CUDA ") + what + " failed: " + cudaGetErrorString(e));
}

// Sizes are rounded up so that tensors of nearly the same size share blocks.
size_t round_bytes(size_t n) { return (n + 255) & ~static_cast<size_t>(255); }

// While a generation step is captured as a CUDA graph, blocks are allocated
// from and freed into the graph's own pool: the graph replays its kernels on
// the same addresses, so none of its blocks may go to other tensors until the
// graph is destroyed (graph_destroy returns them to the shared cache).
struct GraphPool {
    std::map<size_t, std::vector<void*>> free_blocks;
};

struct Pool {
    std::mutex mu;
    std::map<size_t, std::vector<void*>> free_blocks;  // rounded size -> blocks
    size_t in_use = 0, cached = 0, peak = 0;
    GraphPool* capture = nullptr;  // set between graph_begin and graph_end

    void release_cached_locked() {
        for (auto& kv : free_blocks)
            for (void* p : kv.second) cudaFree(p);
        free_blocks.clear();
        cached = 0;
    }
};

Pool& pool() {
    static Pool* p = new Pool;  // never destroyed (see ctx())
    return *p;
}

void require_device() {
    if (!available()) throw std::runtime_error("nn: a device tensor was used, but CUDA is not available");
}

}  // namespace

void* device_alloc(size_t bytes) {
    require_device();
    const size_t n = round_bytes(bytes ? bytes : 1);
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mu);
    if (p.capture) {
        auto g = p.capture->free_blocks.find(n);
        if (g != p.capture->free_blocks.end() && !g->second.empty()) {
            void* ptr = g->second.back();
            g->second.pop_back();
            return ptr;  // still counted in in_use
        }
    }
    auto it = p.free_blocks.find(n);
    if (it != p.free_blocks.end() && !it->second.empty()) {
        void* ptr = it->second.back();
        it->second.pop_back();
        p.cached -= n;
        p.in_use += n;
        if (p.in_use > p.peak) p.peak = p.in_use;
        return ptr;
    }
    void* ptr = nullptr;
    cudaError_t e = cudaMalloc(&ptr, n);
    if (e != cudaSuccess) {
        // Out of memory with blocks cached for other sizes: give them back and retry.
        cudaGetLastError();
        p.release_cached_locked();
        e = cudaMalloc(&ptr, n);
        if (e != cudaSuccess) throw_cuda("cudaMalloc", e);
    }
    p.in_use += n;
    if (p.in_use > p.peak) p.peak = p.in_use;
    return ptr;
}

void device_free(void* ptr, size_t bytes) {
    if (!ptr) return;
    const size_t n = round_bytes(bytes ? bytes : 1);
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mu);
    if (p.capture) {  // kept for the graph being captured
        p.capture->free_blocks[n].push_back(ptr);
        return;
    }
    p.free_blocks[n].push_back(ptr);
    p.in_use -= n;
    p.cached += n;
}

// ---------------------------------------------------------------------------
// CUDA graph of one generation step (chapter 6.33)
// ---------------------------------------------------------------------------
namespace {

struct StepGraph {
    cudaStream_t stream = nullptr;
    cudaGraphExec_t exec = nullptr;
    GraphPool pool;
    bool capturing = false;
};

void set_stream(cudaStream_t s) {
    Context& c = ctx();
    {
        std::lock_guard<std::mutex> lock(c.mu);
        if (c.handle) cublasSetStream(c.handle, s);
    }
    cudak::set_stream(s);
}

void stop_capture() {
    set_stream(nullptr);
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mu);
    p.capture = nullptr;
}

}  // namespace

void* graph_begin() {
    require_device();
    auto* g = new StepGraph;
    // A blocking stream: copies on the default stream wait for a launched graph.
    cudaError_t e = cudaStreamCreate(&g->stream);
    if (e != cudaSuccess) {
        delete g;
        throw_cuda("cudaStreamCreate", e);
    }
    {
        Pool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        if (p.capture) {
            cudaStreamDestroy(g->stream);
            delete g;
            throw std::logic_error("nn: graph_begin while another graph is captured");
        }
        p.capture = &g->pool;
    }
    set_stream(g->stream);
    // Relaxed: the allocator may call cudaMalloc while the step is captured.
    e = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeRelaxed);
    if (e != cudaSuccess) {
        stop_capture();
        graph_destroy(g);
        throw_cuda("cudaStreamBeginCapture", e);
    }
    g->capturing = true;
    return g;
}

bool graph_end(void* handle) {
    auto* g = static_cast<StepGraph*>(handle);
    if (!g || !g->capturing) return false;
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(g->stream, &graph);
    g->capturing = false;
    stop_capture();
    if (e != cudaSuccess || !graph) {
        cudaGetLastError();
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    e = cudaGraphInstantiate(&g->exec, graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess) {
        cudaGetLastError();
        g->exec = nullptr;
        return false;
    }
    return true;
}

void graph_launch(void* handle) {
    auto* g = static_cast<StepGraph*>(handle);
    if (!g || !g->exec) throw std::logic_error("nn: graph_launch without an instantiated graph");
    const cudaError_t e = cudaGraphLaunch(g->exec, g->stream);
    if (e != cudaSuccess) throw_cuda("cudaGraphLaunch", e);
}

void graph_destroy(void* handle) {
    auto* g = static_cast<StepGraph*>(handle);
    if (!g) return;
    if (g->capturing) {  // an exception during the capture
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(g->stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
        g->capturing = false;
        stop_capture();
    }
    if (g->stream) cudaStreamSynchronize(g->stream);
    if (g->exec) cudaGraphExecDestroy(g->exec);
    {
        Pool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        for (auto& kv : g->pool.free_blocks)
            for (void* ptr : kv.second) {
                p.free_blocks[kv.first].push_back(ptr);
                p.in_use -= kv.first;
                p.cached += kv.first;
            }
    }
    if (g->stream) cudaStreamDestroy(g->stream);
    delete g;
}

size_t device_bytes_in_use() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mu);
    return p.in_use;
}

size_t device_bytes_peak() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mu);
    return p.peak;
}

size_t device_bytes_cached() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mu);
    return p.cached;
}

void copy_to_device(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) throw_cuda("cudaMemcpy (to device)", e);
}

void copy_to_host(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) throw_cuda("cudaMemcpy (to host)", e);
}

void* host_alloc_pinned(size_t bytes) {
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocDefault);
    if (e != cudaSuccess) throw_cuda("cudaHostAlloc", e);
    return p;
}

void host_free_pinned(void* p) noexcept {
    if (p) cudaFreeHost(p);
}

void copy_on_device(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
    if (e != cudaSuccess) throw_cuda("cudaMemcpy (device to device)", e);
}

namespace {
cublasStatus_t gemm_acc(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                        const float* A, int lda, const float* B, int ldb, float* C, int ldc, bool acc) {
    const float one = 1.0f, beta = acc ? 1.0f : 0.0f;
    return cublasSgemm(h, ta, tb, m, n, k, &one, A, lda, B, ldb, &beta, C, ldc);
}
cublasStatus_t gemm_acc(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                        const double* A, int lda, const double* B, int ldb, double* C, int ldc, bool acc) {
    const double one = 1.0, beta = acc ? 1.0 : 0.0;
    return cublasDgemm(h, ta, tb, m, n, k, &one, A, lda, B, ldb, &beta, C, ldc);
}
}  // namespace

void gemm_device(bool ta, bool tb, int m, int n, int k, const real* A, int lda, const real* B, int ldb,
                 real* C, int ldc, bool accumulate) {
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    if (!init_locked(c)) throw std::runtime_error("nn: CUDA is not available for gemm_device");
    const cublasStatus_t s = gemm_acc(c.handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                      m, n, k, A, lda, B, ldb, C, ldc, accumulate);
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("nn: cuBLAS GEMM failed, status " + std::to_string(static_cast<int>(s)));
    ++c.calls;
}

void gemm_device_half(bool ta, bool tb, int m, int n, int k, const void* A, int lda, const void* B, int ldb,
                      real* C, int ldc, bool accumulate, int fmt) {
#ifdef NN_REAL_DOUBLE
    (void)ta, (void)tb, (void)m, (void)n, (void)k, (void)A, (void)lda, (void)B, (void)ldb, (void)C, (void)ldc,
        (void)accumulate, (void)fmt;
    throw std::runtime_error("nn: 16-bit products need a float build");
#else
    Context& c = ctx();
    std::lock_guard<std::mutex> lock(c.mu);
    if (!init_locked(c)) throw std::runtime_error("nn: CUDA is not available for gemm_device_half");
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cudaDataType_t t = fmt == 1 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasStatus_t s = cublasGemmEx(c.handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                          m, n, k, &one, A, t, lda, B, t, ldb, &beta, C, CUDA_R_32F, ldc,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("nn: cuBLAS GemmEx failed, status " + std::to_string(static_cast<int>(s)));
    ++c.calls;
#endif
}

}  // namespace cuda_detail
}  // namespace ops
}  // namespace nn
