#include "nn/ops.h"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nn {
namespace ops {

namespace {
// Opening an OpenMP parallel region costs microseconds; for tiny layers
// (e.g. iris with 5 hidden units) that is far more than the work itself.
const long long kParallelWork = 1 << 15;
}  // namespace

int num_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void linear_forward(real* y, const real* x, const real* W, const real* b, int N, int I, int O) {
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

void linear_backward(real* dx, real* dW, real* db, const real* dy, const real* x, const real* W,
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
