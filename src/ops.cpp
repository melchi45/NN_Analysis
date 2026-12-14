#include "nn/ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <sstream>

#ifdef _OPENMP
#include <omp.h>
#endif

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
    os << "CPU " << num_threads() << " thread(s)";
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

void cpu_linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O) {
    // Each output row is independent -> parallel over rows.
    // (MSVC only supports OpenMP 2.0: signed int loop variables, no collapse.)
    const bool par = static_cast<long long>(N) * I * O >= kParallelWork;
    (void)par;
#pragma omp parallel for schedule(static) if (par)
    for (int n = 0; n < N; ++n) {
        const real* xr = x + static_cast<size_t>(n) * I;
        real* yr = y + static_cast<size_t>(n) * O;
        for (int o = 0; o < O; ++o) {
            const real* wr = W + static_cast<size_t>(o) * I;
            // 8 independent partial sums: lets the compiler use SIMD without
            // -ffast-math (a single running sum forces strict sequential order).
            real acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int i = 0;
            for (; i + 8 <= I; i += 8)
                for (int k = 0; k < 8; ++k) acc[k] += xr[i + k] * wr[i + k];
            real s = b ? b[o] : real(0);
            for (; i < I; ++i) s += xr[i] * wr[i];
            yr[o] = s + ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        }
    }
}

void cpu_linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
                         int N, int I, int O) {
    const bool par = static_cast<long long>(N) * I * O >= kParallelWork;
    (void)par;
    if (dx) {
#pragma omp parallel for schedule(static) if (par)
        for (int n = 0; n < N; ++n) {
            real* dxr = dx + static_cast<size_t>(n) * I;
            const real* dyr = dy + static_cast<size_t>(n) * O;
            std::fill(dxr, dxr + I, real(0));
            for (int o = 0; o < O; ++o) {
                const real d = dyr[o];
                const real* wr = W + static_cast<size_t>(o) * I;
                for (int i = 0; i < I; ++i) dxr[i] += d * wr[i];
            }
        }
    }
    // Each weight row o is written by exactly one thread -> no races.
#pragma omp parallel for schedule(static) if (par)
    for (int o = 0; o < O; ++o) {
        real* dwr = dW + static_cast<size_t>(o) * I;
        real bsum = 0;
        for (int n = 0; n < N; ++n) {
            const real d = dy[static_cast<size_t>(n) * O + o];
            if (d == real(0)) continue;
            const real* xr = x + static_cast<size_t>(n) * I;
            for (int i = 0; i < I; ++i) dwr[i] += d * xr[i];
            bsum += d;
        }
        if (db) db[o] += bsum;
    }
}

}  // namespace

void softmax_row(const real* in, real* out, int n, real temperature) {
    real mx = in[0] / temperature;
    for (int i = 1; i < n; ++i) mx = std::max(mx, in[i] / temperature);
    real sum = 0;
    for (int i = 0; i < n; ++i) {
        out[i] = std::exp(in[i] / temperature - mx);
        sum += out[i];
    }
    for (int i = 0; i < n; ++i) out[i] /= sum;
}

}  // namespace ops
}  // namespace nn
