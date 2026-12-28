#include "nn/ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <sstream>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gemm.h"

#ifdef NN_USE_CUDA
#include "ops_cuda.h"
#endif

namespace nn {
namespace ops {

namespace {
// Opening an OpenMP parallel region costs microseconds; for tiny layers
// (e.g. iris with 5 hidden units) that is far more than the work itself.
const long long kParallelWork = 1 << 15;

// Below this N*I*O, copying the operands to the GPU costs more than the CPU
// needs for the whole product. Measured on an RTX 2000 Ada with 20 CPU
// threads: 2^22 gives the fastest GPT training step without slowing down
// generation (2^20 and below slow down generation; docs/06_results.md 6.11).
const long long kCudaMinWork = 1LL << 22;

struct CudaSettings {
    std::atomic<bool> enabled{true};
    std::atomic<long long> min_work{kCudaMinWork};
    CudaSettings() {
        if (const char* e = std::getenv("NN_CUDA")) enabled = std::string(e) != "0";
        if (const char* w = std::getenv("NN_CUDA_MIN_WORK")) min_work = std::atoll(w);
    }
};

CudaSettings& cuda_settings() {
    static CudaSettings s;
    return s;
}

bool use_cuda(int N, int I, int O) {
#ifdef NN_USE_CUDA
    const CudaSettings& s = cuda_settings();
    return s.enabled && static_cast<long long>(N) * I * O >= s.min_work && cuda_detail::available();
#else
    (void)N, (void)I, (void)O;
    return false;
#endif
}

void cpu_linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O);
void cpu_linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                         int N, int I, int O);
}  // namespace

int num_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

bool cuda_compiled() {
#ifdef NN_USE_CUDA
    return true;
#else
    return false;
#endif
}

bool cuda_available() {
#ifdef NN_USE_CUDA
    return cuda_detail::available();
#else
    return false;
#endif
}

void set_cuda_enabled(bool on) { cuda_settings().enabled = on; }
bool cuda_enabled() { return cuda_settings().enabled && cuda_available(); }
void set_cuda_min_work(long long n) { cuda_settings().min_work = n; }
long long cuda_min_work() { return cuda_settings().min_work; }

long long cuda_peak_bytes() {
#ifdef NN_USE_CUDA
    return static_cast<long long>(cuda_detail::device_bytes_peak());
#else
    return 0;
#endif
}

long long cuda_gemm_calls() {
#ifdef NN_USE_CUDA
    return cuda_detail::gemm_calls();
#else
    return 0;
#endif
}

void cuda_synchronize() {
#ifdef NN_USE_CUDA
    if (cuda_available()) cuda_detail::synchronize();
#endif
}

std::string backend_info() {
    std::ostringstream os;
    os << "CPU " << num_threads() << " thread(s), gemm " << gemm::kernel_name();
#ifdef NN_USE_CUDA
    if (!cuda_settings().enabled)
        os << "; CUDA off (NN_CUDA=0)";
    else if (cuda_detail::available())
        os << "; CUDA " << cuda_detail::description() << ", linear layers with N*I*O >= "
           << cuda_settings().min_work.load();
    else
        os << "; CUDA unavailable: " << cuda_detail::description();
#else
    os << "; built without CUDA";
#endif
    return os.str();
}

void linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O) {
#ifdef NN_USE_CUDA
    if (use_cuda(N, I, O) && cuda_detail::linear_forward(y, x, W, b, N, I, O)) return;
#endif
    cpu_linear_forward(y, x, W, b, N, I, O);
}

void linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                     int N, int I, int O) {
#ifdef NN_USE_CUDA
    if (use_cuda(N, I, O) && cuda_detail::linear_backward(dx, dW, db, dy, x, W, N, I, O)) return;
#endif
    cpu_linear_backward(dx, dW, db, dy, x, W, N, I, O);
}

namespace {

// Both directions go through the cache-blocked gemm (src/gemm.cpp). Each
// output element is one chain of fused multiply-adds in a fixed order, so a
// row gives the same bits whether it is multiplied alone (decoding) or with
// thousands of others (training, batched prefill).
void cpu_linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O) {
    // y = b + x W^T: B(i, o) = W[o * I + i]
    for (int n = 0; n < N; ++n) {
        real* yr = y + static_cast<size_t>(n) * O;
        if (b)
            std::copy(b, b + O, yr);
        else
            std::fill(yr, yr + O, real(0));
    }
    gemm::gemm(N, O, I, x, I, 1, W, 1, I, y, O);
}

void cpu_linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                         int N, int I, int O) {
    if (dx) {
        // dx = dy W
        std::fill(dx, dx + static_cast<size_t>(N) * I, real(0));
        gemm::gemm(N, I, O, dy, O, 1, W, I, 1, dx, I);
    }
    // dW += dy^T x: A(o, n) = dy[n * O + o]
    gemm::gemm(O, I, N, dy, 1, O, x, I, 1, dW, I);
    if (db) {
        // Column sums of dy, 64 columns per thread at a time (MSVC only
        // supports OpenMP 2.0: signed int loop variables, no collapse).
        const bool par = static_cast<long long>(N) * O >= kParallelWork;
        (void)par;
#pragma omp parallel for schedule(static) if (par)
        for (int ob = 0; ob < O; ob += 64) {
            const int oe = std::min(O, ob + 64);
            real acc[64] = {};
            for (int n = 0; n < N; ++n) {
                const real* dyr = dy + static_cast<size_t>(n) * O;
                for (int o = ob; o < oe; ++o) acc[o - ob] += dyr[o];
            }
            for (int o = ob; o < oe; ++o) db[o] += acc[o - ob];
        }
    }
}

}  // namespace

void softmax_row(const real* in, real* out, int n, real temperature) {
    // Below `cut` the exponential is exactly 0 in `real`. Skipping it matters:
    // top-k sampling sets the logits it drops to -1e9, and the library's exp
    // takes a slow path for every such underflow (GPT-2: 1.4 ms per token).
    static const real cut = std::log(std::numeric_limits<real>::denorm_min()) - real(2);
    real mx = in[0] / temperature;
    for (int i = 1; i < n; ++i) mx = std::max(mx, in[i] / temperature);
    real sum = 0;
    for (int i = 0; i < n; ++i) {
        const real z = in[i] / temperature - mx;
        out[i] = z < cut ? real(0) : std::exp(z);
        sum += out[i];
    }
    for (int i = 0; i < n; ++i) out[i] /= sum;
}

namespace {
gemm::Elem stored(Precision p) { return p == Precision::bf16 ? gemm::Elem::bf16 : gemm::Elem::fp16; }
}  // namespace

void linear_forward_half(real* y, const uint16_t* x, const uint16_t* W, const real* b, int N, int I, int O,
                         Precision p) {
    for (int n = 0; n < N; ++n) {
        real* yr = y + static_cast<size_t>(n) * O;
        if (b)
            std::copy(b, b + O, yr);
        else
            std::fill(yr, yr + O, real(0));
    }
    gemm::gemm_ex(N, O, I, x, stored(p), I, 1, W, stored(p), 1, I, y, O);
}

void linear_backward_half(real* dx, real* dW, const real* dy, const uint16_t* x, const uint16_t* W, int N, int I,
                          int O, Precision p) {
    // dy rounded once (the products read their A operand several times).
    std::vector<uint16_t, detail::PoolAllocator<uint16_t>> d(static_cast<size_t>(N) * O);
    to_half(d.data(), dy, d.size(), p);
    if (dx) {
        std::fill(dx, dx + static_cast<size_t>(N) * I, real(0));
        gemm::gemm_ex(N, I, O, d.data(), stored(p), O, 1, W, stored(p), I, 1, dx, I);
    }
    gemm::gemm_ex(O, I, N, d.data(), stored(p), 1, O, x, stored(p), I, 1, dW, I);
}

}  // namespace ops
}  // namespace nn
