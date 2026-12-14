// CUDA kernels of the device-resident path (step 2); see cuda_kernels.h.
//
// Conventions: 256 threads per block; element-wise kernels use a grid-stride
// loop; per-row kernels (LayerNorm) use one block per row; per-column sums
// (bias / LayerNorm parameter gradients) use one thread per column that walks
// the rows in order, exactly like the serial CPU loop. No atomics are used,
// so every result is reproducible from run to run.
#include "cuda_kernels.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace nn {
namespace cudak {

namespace {

constexpr int kThreads = 256;

void check_launch(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nn: CUDA kernel ") + name + " failed: " + cudaGetErrorString(e));
}

int blocks_for(size_t n) {
    const size_t b = (n + kThreads - 1) / kThreads;
    return static_cast<int>(b < 65535 ? (b ? b : 1) : 65535);
}

// Sum of v over the block, in a fixed tree order. All threads get the result.
__device__ double block_sum(double v, double* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    const double r = sh[0];
    __syncthreads();
    return r;
}

__global__ void k_fill(real* a, real v, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        a[i] = v;
}

__global__ void k_add(real* a, const real* b, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        a[i] += b[i];
}

__global__ void k_scale(real* a, real s, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        a[i] *= s;
}

__global__ void k_sum_squares(double* partial, const real* a, size_t n) {
    __shared__ double sh[kThreads];
    double s = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        s += static_cast<double>(a[i]) * a[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

__global__ void k_bias_add(real* y, const real* b, size_t total, int O) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        y[i] += b[i % static_cast<size_t>(O)];
}

// acc[o] += sum_n x[n, o]  (sum in row order, then added: as the CPU loop)
__global__ void k_col_sum_add(real* acc, const real* x, int N, int O) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= O) return;
    real s = 0;
    for (int n = 0; n < N; ++n) s += x[static_cast<size_t>(n) * O + o];
    acc[o] += s;
}

constexpr real kGeluC = static_cast<real>(0.7978845608028654);  // sqrt(2/pi)

__global__ void k_gelu_forward(real* y, const real* x, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const real v = x[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        y[i] = real(0.5) * v * (real(1) + tanh(u));
    }
}

__global__ void k_gelu_backward(real* dx, const real* dy, const real* x, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const real v = x[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        const real t = tanh(u);
        const real sech2 = real(1) - t * t;
        const real du = kGeluC * (real(1) + real(3) * real(0.044715) * v * v);
        dx[i] = dy[i] * (real(0.5) * (real(1) + t) + real(0.5) * v * sech2 * du);
    }
}

// One block per row. Mean and variance in double, two passes, as on the CPU.
__global__ void k_layernorm_forward(real* y, real* xhat, real* rstd, const real* x, const real* gamma,
                                    const real* beta, int C, real eps) {
    __shared__ double sh[kThreads];
    const size_t row = blockIdx.x;
    const real* xr = x + row * C;
    double s = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) s += xr[c];
    const double mean = block_sum(s, sh) / C;
    double v = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) v += (xr[c] - mean) * (xr[c] - mean);
    const double var = block_sum(v, sh) / C;
    const real rs = static_cast<real>(1.0 / sqrt(var + eps));
    if (threadIdx.x == 0) rstd[row] = rs;
    real* xh = xhat + row * C;
    real* yr = y + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        xh[c] = static_cast<real>((xr[c] - mean) * rs);
        yr[c] = xh[c] * gamma[c] + beta[c];
    }
}

// dx = rstd * (dn - mean(dn) - xhat * mean(dn * xhat)),  dn = dy * gamma
__global__ void k_layernorm_backward(real* dx, const real* dy, const real* xhat, const real* rstd,
                                     const real* gamma, int C) {
    __shared__ double sh[kThreads];
    const size_t row = blockIdx.x;
    const real* g = dy + row * C;
    const real* xh = xhat + row * C;
    double a = 0, b = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const double dn = g[c] * gamma[c];
        a += dn;
        b += dn * xh[c];
    }
    const double m1 = block_sum(a, sh) / C;
    const double m2 = block_sum(b, sh) / C;
    const real rs = rstd[row];
    real* d = dx + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const double dn = g[c] * gamma[c];
        d[c] = static_cast<real>(rs * (dn - m1 - xh[c] * m2));
    }
}

// One thread per column, rows in order (the CPU loop is serial for the same reason).
__global__ void k_layernorm_param_grad(real* dgamma, real* dbeta, const real* dy, const real* xhat, int N,
                                       int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    real sg = dgamma[c], sb = dbeta[c];
    for (int n = 0; n < N; ++n) {
        const size_t i = static_cast<size_t>(n) * C + c;
        sg += dy[i] * xhat[i];
        sb += dy[i];
    }
    dgamma[c] = sg;
    dbeta[c] = sb;
}

__global__ void k_adamw(real* p, const real* g, real* m, real* v, size_t n, real lr, real beta1, real beta2,
                        double bc1, double bc2, real eps, real wd) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const real gi = g[i];
        const real mi = beta1 * m[i] + (real(1) - beta1) * gi;
        const real vi = beta2 * v[i] + (real(1) - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const real mhat = static_cast<real>(mi / bc1);
        const real vhat = static_cast<real>(vi / bc2);
        p[i] -= lr * (mhat / (sqrt(vhat) + eps) + wd * p[i]);
    }
}

}  // namespace

void fill(real* a, real v, size_t n) {
    if (!n) return;
    k_fill<<<blocks_for(n), kThreads>>>(a, v, n);
    check_launch("fill");
}

void add(real* a, const real* b, size_t n) {
    if (!n) return;
    k_add<<<blocks_for(n), kThreads>>>(a, b, n);
    check_launch("add");
}

void scale(real* a, real s, size_t n) {
    if (!n) return;
    k_scale<<<blocks_for(n), kThreads>>>(a, s, n);
    check_launch("scale");
}

double sum_squares(const real* a, size_t n) {
    if (!n) return 0.0;
    const int blocks = 256;  // fixed, so the summation order never changes
    double* partial = nullptr;
    cudaError_t e = cudaMalloc(&partial, blocks * sizeof(double));
    if (e != cudaSuccess) throw std::runtime_error(std::string("nn: cudaMalloc failed: ") + cudaGetErrorString(e));
    k_sum_squares<<<blocks, kThreads>>>(partial, a, n);
    check_launch("sum_squares");
    std::vector<double> host(blocks);
    e = cudaMemcpy(host.data(), partial, blocks * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(partial);
    if (e != cudaSuccess) throw std::runtime_error(std::string("nn: cudaMemcpy failed: ") + cudaGetErrorString(e));
    double s = 0;
    for (double x : host) s += x;
    return s;
}

void bias_add(real* y, const real* b, int N, int O) {
    const size_t total = static_cast<size_t>(N) * O;
    if (!total) return;
    k_bias_add<<<blocks_for(total), kThreads>>>(y, b, total, O);
    check_launch("bias_add");
}

void col_sum_add(real* acc, const real* x, int N, int O) {
    if (!O) return;
    k_col_sum_add<<<(O + kThreads - 1) / kThreads, kThreads>>>(acc, x, N, O);
    check_launch("col_sum_add");
}

void gelu_forward(real* y, const real* x, size_t n) {
    if (!n) return;
    k_gelu_forward<<<blocks_for(n), kThreads>>>(y, x, n);
    check_launch("gelu_forward");
}

void gelu_backward(real* dx, const real* dy, const real* x, size_t n) {
    if (!n) return;
    k_gelu_backward<<<blocks_for(n), kThreads>>>(dx, dy, x, n);
    check_launch("gelu_backward");
}

void layernorm_forward(real* y, real* xhat, real* rstd, const real* x, const real* gamma, const real* beta,
                       int N, int C, real eps) {
    if (!N) return;
    k_layernorm_forward<<<N, kThreads>>>(y, xhat, rstd, x, gamma, beta, C, eps);
    check_launch("layernorm_forward");
}

void layernorm_backward(real* dx, const real* dy, const real* xhat, const real* rstd, const real* gamma, int N,
                        int C) {
    if (!N) return;
    k_layernorm_backward<<<N, kThreads>>>(dx, dy, xhat, rstd, gamma, C);
    check_launch("layernorm_backward");
}

void layernorm_param_grad(real* dgamma, real* dbeta, const real* dy, const real* xhat, int N, int C) {
    if (!C) return;
    k_layernorm_param_grad<<<(C + kThreads - 1) / kThreads, kThreads>>>(dgamma, dbeta, dy, xhat, N, C);
    check_launch("layernorm_param_grad");
}

void adamw(real* p, const real* g, real* m, real* v, size_t n, real lr, real beta1, real beta2, double bc1,
           double bc2, real eps, real wd) {
    if (!n) return;
    k_adamw<<<blocks_for(n), kThreads>>>(p, g, m, v, n, lr, beta1, beta2, bc1, bc2, eps, wd);
    check_launch("adamw");
}

}  // namespace cudak
}  // namespace nn
