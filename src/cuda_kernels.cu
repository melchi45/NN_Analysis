// CUDA kernels of the device-resident path (steps 2 and 3); see cuda_kernels.h.
//
// Conventions: 256 threads per block; element-wise kernels use a grid-stride
// loop; per-row kernels (LayerNorm) use one block per row; per-column sums
// (bias / LayerNorm parameter gradients, embedding backward) use one thread
// per column that walks the rows in order, exactly like the serial CPU loop;
// attention uses one block per row of the [B, NH, T, T] weights. No atomics
// are used, so every result is reproducible from run to run.
#include "cuda_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {
namespace cudak {

namespace {

constexpr int kThreads = 256;

// The stream every kernel is launched on: the default stream, except while a
// generation step is captured as a CUDA graph (set_stream).
cudaStream_t g_stream = nullptr;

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

__global__ void k_to_half(uint16_t* dst, const real* src, size_t n, int fmt) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float f = static_cast<float>(src[i]);
        dst[i] = fmt == 1 ? __bfloat16_as_ushort(__float2bfloat16_rn(f)) : __half_as_ushort(__float2half_rn(f));
    }
}

__global__ void k_from_half(real* dst, const uint16_t* src, size_t n, int fmt) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        dst[i] = static_cast<real>(fmt == 1 ? __bfloat162float(__ushort_as_bfloat16(src[i]))
                                            : __half2float(__ushort_as_half(src[i])));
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

// Inference: y = GELU(y + b), the bias pass and the GELU pass in one.
__global__ void k_bias_gelu(real* y, const real* b, size_t total, int O) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const real v = b ? y[i] + b[i % static_cast<size_t>(O)] : y[i];
        const real u = kGeluC * (v + real(0.044715) * v * v * v);
        y[i] = real(0.5) * v * (real(1) + tanh(u));
    }
}

// Inference, one block per row: h = (h + b) + x (bias and residual), then
// yn = LayerNorm(h) with the arithmetic of k_layernorm_forward. Replaces a
// bias pass, a residual addition and a LayerNorm launch.
__global__ void k_bias_residual_layernorm(real* h, real* yn, const real* b, const real* x, const real* gamma,
                                          const real* beta, int C, real eps) {
    __shared__ double sh[kThreads];
    const size_t row = blockIdx.x;
    real* hr = h + row * C;
    const real* xr = x + row * C;
    double s = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        real v = b ? hr[c] + b[c] : hr[c];
        v += xr[c];
        hr[c] = v;
        s += v;
    }
    const double mean = block_sum(s, sh) / C;
    double v = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) v += (hr[c] - mean) * (hr[c] - mean);
    const double var = block_sum(v, sh) / C;
    const real rs = static_cast<real>(1.0 / sqrt(var + eps));
    real* yr = yn + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const real xh = static_cast<real>((hr[c] - mean) * rs);
        yr[c] = xh * gamma[c] + beta[c];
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

// --- Step 3 -----------------------------------------------------------------

// Maximum of v over the block (all threads get the result).
__device__ double block_max(double v, double* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] = fmax(sh[t], sh[t + s]);
        __syncthreads();
    }
    const double r = sh[0];
    __syncthreads();
    return r;
}

// Dropout: keep element i with probability `keep` (splitmix64 of seed and i,
// 53 bits, compared like Rng::uniform01() < keep on the CPU).
__device__ __forceinline__ bool keep_element(unsigned long long seed, unsigned long long i, double keep) {
    unsigned long long z = seed + (i + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) < keep;
}

__global__ void k_dropout(real* y, const real* x, size_t n, unsigned long long seed, double keep, real scale) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        y[i] = keep_element(seed, i, keep) ? x[i] * scale : real(0);
}

__global__ void k_embedding_forward(real* y, const real* W, const int* ids, size_t total, int d) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t k = i / d, j = i % d;
        y[i] = W[static_cast<size_t>(ids[k]) * d + j];
    }
}

// One thread per column; the rows are added in order k = 0, 1, ... exactly as
// in the CPU loop, so repeated ids need no atomics and the result is the same
// on every run.
__global__ void k_embedding_backward(real* dW, const real* dy, const int* ids, int n, int d) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    for (int k = 0; k < n; ++k) dW[static_cast<size_t>(ids[k]) * d + j] += dy[static_cast<size_t>(k) * d + j];
}

// One block per row: ops::softmax_row, then the row's loss.
__global__ void k_softmax_ce_forward(real* probs, double* row_loss, const real* logits, const int* targets,
                                     int V) {
    __shared__ double sh[kThreads];
    const size_t row = blockIdx.x;
    const real* in = logits + row * V;
    real* out = probs + row * V;
    if (targets[row] < 0) {  // kIgnore: the whole block takes this branch, before any barrier
        for (int i = threadIdx.x; i < V; i += blockDim.x) out[i] = real(0);
        if (threadIdx.x == 0) row_loss[row] = 0.0;
        return;
    }
    double mx = -1e300;
    for (int i = threadIdx.x; i < V; i += blockDim.x) mx = fmax(mx, static_cast<double>(in[i]));
    const real m = static_cast<real>(block_max(mx, sh));
    double s = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const real e = exp(in[i] - m);
        out[i] = e;
        s += e;
    }
    const real sum = static_cast<real>(block_sum(s, sh));
    for (int i = threadIdx.x; i < V; i += blockDim.x) out[i] /= sum;
    __syncthreads();
    if (threadIdx.x == 0) row_loss[row] = -log(static_cast<double>(out[targets[row]]) + 1e-12);
}

__global__ void k_softmax_ce_backward(real* g, const real* probs, const int* targets, size_t total, int V,
                                      real inv) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t n = i / V;
        const int v = static_cast<int>(i % V);
        const int t = targets[n];
        g[i] = t < 0 ? real(0) : (probs[i] - (v == t ? real(1) : real(0))) * inv;
    }
}

// One thread per rotated pair of q or k: (b, t, part, h, i), part 0 = q, 1 = k.
__global__ void k_rope(real* qkv, int B, int T, int C, int NH, double log_theta, bool inverse) {
    const int hs = C / NH, half = hs / 2;
    const size_t total = static_cast<size_t>(B) * T * 2 * NH * half;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int i = static_cast<int>(idx % half);
        size_t r = idx / half;
        const int h = static_cast<int>(r % NH);
        r /= NH;
        const int part = static_cast<int>(r % 2);
        const size_t bt = r / 2;  // b * T + t
        const int t = static_cast<int>(bt % T);
        // Same formula as CausalSelfAttention::rope_rotate.
        const double freq = exp(-log_theta * (2.0 * i) / hs);
        const double ang = static_cast<double>(t) * freq;
        const real c = static_cast<real>(cos(ang));
        const real s = static_cast<real>(inverse ? -sin(ang) : sin(ang));
        real* v = qkv + bt * 3 * C + static_cast<size_t>(part) * C + static_cast<size_t>(h) * hs + 2 * i;
        const real a = v[0], b = v[1];
        v[0] = a * c - b * s;
        v[1] = a * s + b * c;
    }
}

constexpr int kAttnThreads = 128;

// Attention forward, one block per query row (b, h, t); grid = B * NH * T in
// the [B, NH, T, T] order of att. Shared memory: probabilities and dropped
// weights of the row (2T values). Same arithmetic as the CPU loop; the
// softmax sums use a tree instead of a serial order.
__global__ void k_attention_forward(real* out, real* att, const real* qkv, int T, int C, int NH, real scale,
                                    unsigned long long seed, double keep, real dscale, bool drop) {
    extern __shared__ unsigned char smem[];
    real* p = reinterpret_cast<real*>(smem);
    real* w = p + T;
    __shared__ double sh[kAttnThreads];
    const size_t row = blockIdx.x;
    const int t = static_cast<int>(row % T);
    const size_t bh = row / T;
    const int h = static_cast<int>(bh % NH);
    const size_t b = bh / NH;
    const int hs = C / NH;
    const size_t ld = 3 * static_cast<size_t>(C);
    const real* base = qkv + b * T * ld + static_cast<size_t>(h) * hs;
    const real* q = base + static_cast<size_t>(t) * ld;

    double mx = -1e30;
    for (int t2 = threadIdx.x; t2 <= t; t2 += blockDim.x) {
        const real* k = base + static_cast<size_t>(t2) * ld + C;
        real s = 0;
        for (int i = 0; i < hs; ++i) s += q[i] * k[i];
        s *= scale;
        p[t2] = s;
        mx = fmax(mx, static_cast<double>(s));
    }
    const real m = static_cast<real>(block_max(mx, sh));
    double sum = 0;
    for (int t2 = threadIdx.x; t2 <= t; t2 += blockDim.x) {
        const real e = exp(p[t2] - m);
        p[t2] = e;
        sum += e;
    }
    const real inv = real(1) / static_cast<real>(block_sum(sum, sh));
    real* a = att + row * T;
    for (int t2 = threadIdx.x; t2 < T; t2 += blockDim.x) {
        if (t2 <= t) {
            const real v = p[t2] * inv;
            a[t2] = v;
            w[t2] = drop ? (keep_element(seed, row * T + t2, keep) ? v * dscale : real(0)) : v;
        } else {
            a[t2] = 0;  // causal mask (the CPU tensor starts zeroed)
        }
    }
    __syncthreads();
    real* o = out + (b * T + t) * C + static_cast<size_t>(h) * hs;
    for (int i = threadIdx.x; i < hs; i += blockDim.x) {
        real acc = 0;
        for (int t2 = 0; t2 <= t; ++t2) acc += w[t2] * base[static_cast<size_t>(t2) * ld + 2 * C + i];
        o[i] = acc;
    }
}

// Backward, part 1: one block per query row (b, h, t).
//   datt[t2] = (dout_t . v_t2) * mask,  dpre = att * (datt - sum(att * datt)) * scale
//   dq_t = sum_{t2 <= t} dpre[t2] k_t2
// dpre is also written to global memory for part 2.
__global__ void k_attention_backward_q(real* dqkv, real* dpre, const real* dout, const real* att,
                                       const real* qkv, int T, int C, int NH, real scale,
                                       unsigned long long seed, double keep, real dscale, bool drop) {
    extern __shared__ unsigned char smem[];
    real* datt = reinterpret_cast<real*>(smem);
    real* d = datt + T;
    __shared__ double sh[kAttnThreads];
    const size_t row = blockIdx.x;
    const int t = static_cast<int>(row % T);
    const size_t bh = row / T;
    const int h = static_cast<int>(bh % NH);
    const size_t b = bh / NH;
    const int hs = C / NH;
    const size_t ld = 3 * static_cast<size_t>(C);
    const real* base = qkv + b * T * ld + static_cast<size_t>(h) * hs;
    const real* g = dout + (b * T + t) * C + static_cast<size_t>(h) * hs;
    const real* a = att + row * T;

    double dot = 0;
    for (int t2 = threadIdx.x; t2 <= t; t2 += blockDim.x) {
        const real* v = base + static_cast<size_t>(t2) * ld + 2 * C;
        real s = 0;
        for (int i = 0; i < hs; ++i) s += g[i] * v[i];
        if (drop) s = keep_element(seed, row * T + t2, keep) ? s * dscale : real(0);
        datt[t2] = s;
        dot += static_cast<double>(a[t2]) * s;
    }
    const real dt = static_cast<real>(block_sum(dot, sh));
    real* dp = dpre + row * T;
    for (int t2 = threadIdx.x; t2 <= t; t2 += blockDim.x) {
        const real v = a[t2] * (datt[t2] - dt) * scale;
        d[t2] = v;
        dp[t2] = v;
    }
    __syncthreads();
    real* dq = dqkv + (b * T + t) * ld + static_cast<size_t>(h) * hs;
    for (int i = threadIdx.x; i < hs; i += blockDim.x) {
        real acc = 0;
        for (int t2 = 0; t2 <= t; ++t2) acc += d[t2] * base[static_cast<size_t>(t2) * ld + C + i];
        dq[i] = acc;
    }
}

// Backward, part 2: one block per key/value row (b, h, t2).
//   dk_t2 = sum_{t >= t2} dpre[t][t2] q_t,   dv_t2 = sum_{t >= t2} att[t][t2] * mask * dout_t
// Rows t are added in increasing order, as in the CPU loop.
__global__ void k_attention_backward_kv(real* dqkv, const real* dpre, const real* dout, const real* att,
                                        const real* qkv, int T, int C, int NH, unsigned long long seed,
                                        double keep, real dscale, bool drop) {
    extern __shared__ unsigned char smem[];
    real* dcol = reinterpret_cast<real*>(smem);
    real* wcol = dcol + T;
    const size_t row = blockIdx.x;  // (b * NH + h) * T + t2
    const int t2 = static_cast<int>(row % T);
    const size_t bh = row / T;
    const int h = static_cast<int>(bh % NH);
    const size_t b = bh / NH;
    const int hs = C / NH;
    const size_t ld = 3 * static_cast<size_t>(C);
    for (int t = t2 + threadIdx.x; t < T; t += blockDim.x) {
        const size_t i = (bh * T + t) * T + t2;  // element [b, h, t, t2]
        dcol[t] = dpre[i];
        const real a = att[i];
        wcol[t] = drop ? (keep_element(seed, i, keep) ? a * dscale : real(0)) : a;
    }
    __syncthreads();
    const real* base = qkv + b * T * ld + static_cast<size_t>(h) * hs;
    const real* gbase = dout + b * T * C + static_cast<size_t>(h) * hs;
    real* dk = dqkv + (b * T + t2) * ld + C + static_cast<size_t>(h) * hs;
    real* dv = dk + C;
    for (int i = threadIdx.x; i < hs; i += blockDim.x) {
        real ak = 0, av = 0;
        for (int t = t2; t < T; ++t) {
            ak += dcol[t] * base[static_cast<size_t>(t) * ld + i];
            av += wcol[t] * gbase[static_cast<size_t>(t) * C + i];
        }
        dk[i] = ak;
        dv[i] = av;
    }
}

size_t attention_smem(int T) { return 2 * static_cast<size_t>(T) * sizeof(real); }

}  // namespace

void fill(real* a, real v, size_t n) {
    if (!n) return;
    k_fill<<<blocks_for(n), kThreads, 0, g_stream>>>(a, v, n);
    check_launch("fill");
}

void to_half(uint16_t* dst, const real* src, size_t n, int fmt) {
    if (!n) return;
    k_to_half<<<blocks_for(n), kThreads, 0, g_stream>>>(dst, src, n, fmt);
    check_launch("to_half");
}

void from_half(real* dst, const uint16_t* src, size_t n, int fmt) {
    if (!n) return;
    k_from_half<<<blocks_for(n), kThreads, 0, g_stream>>>(dst, src, n, fmt);
    check_launch("from_half");
}

void add(real* a, const real* b, size_t n) {
    if (!n) return;
    k_add<<<blocks_for(n), kThreads, 0, g_stream>>>(a, b, n);
    check_launch("add");
}

void scale(real* a, real s, size_t n) {
    if (!n) return;
    k_scale<<<blocks_for(n), kThreads, 0, g_stream>>>(a, s, n);
    check_launch("scale");
}

double sum_squares(const real* a, size_t n) {
    if (!n) return 0.0;
    const int blocks = 256;  // fixed, so the summation order never changes
    double* partial = nullptr;
    cudaError_t e = cudaMalloc(&partial, blocks * sizeof(double));
    if (e != cudaSuccess) throw std::runtime_error(std::string("nn: cudaMalloc failed: ") + cudaGetErrorString(e));
    k_sum_squares<<<blocks, kThreads, 0, g_stream>>>(partial, a, n);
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
    k_bias_add<<<blocks_for(total), kThreads, 0, g_stream>>>(y, b, total, O);
    check_launch("bias_add");
}

void col_sum_add(real* acc, const real* x, int N, int O) {
    if (!O) return;
    k_col_sum_add<<<(O + kThreads - 1) / kThreads, kThreads, 0, g_stream>>>(acc, x, N, O);
    check_launch("col_sum_add");
}

void gelu_forward(real* y, const real* x, size_t n) {
    if (!n) return;
    k_gelu_forward<<<blocks_for(n), kThreads, 0, g_stream>>>(y, x, n);
    check_launch("gelu_forward");
}

void gelu_backward(real* dx, const real* dy, const real* x, size_t n) {
    if (!n) return;
    k_gelu_backward<<<blocks_for(n), kThreads, 0, g_stream>>>(dx, dy, x, n);
    check_launch("gelu_backward");
}

void layernorm_forward(real* y, real* xhat, real* rstd, const real* x, const real* gamma, const real* beta,
                       int N, int C, real eps) {
    if (!N) return;
    k_layernorm_forward<<<N, kThreads, 0, g_stream>>>(y, xhat, rstd, x, gamma, beta, C, eps);
    check_launch("layernorm_forward");
}

void bias_gelu(real* y, const real* b, int N, int O) {
    const size_t total = static_cast<size_t>(N) * O;
    if (!total) return;
    k_bias_gelu<<<blocks_for(total), kThreads, 0, g_stream>>>(y, b, total, O);
    check_launch("bias_gelu");
}

void bias_residual_layernorm(real* h, real* yn, const real* b, const real* x, const real* gamma, const real* beta,
                             int N, int C, real eps) {
    if (!N) return;
    k_bias_residual_layernorm<<<N, kThreads, 0, g_stream>>>(h, yn, b, x, gamma, beta, C, eps);
    check_launch("bias_residual_layernorm");
}

void layernorm_backward(real* dx, const real* dy, const real* xhat, const real* rstd, const real* gamma, int N,
                        int C) {
    if (!N) return;
    k_layernorm_backward<<<N, kThreads, 0, g_stream>>>(dx, dy, xhat, rstd, gamma, C);
    check_launch("layernorm_backward");
}

void layernorm_param_grad(real* dgamma, real* dbeta, const real* dy, const real* xhat, int N, int C) {
    if (!C) return;
    k_layernorm_param_grad<<<(C + kThreads - 1) / kThreads, kThreads, 0, g_stream>>>(dgamma, dbeta, dy, xhat, N, C);
    check_launch("layernorm_param_grad");
}

void adamw(real* p, const real* g, real* m, real* v, size_t n, real lr, real beta1, real beta2, double bc1,
           double bc2, real eps, real wd) {
    if (!n) return;
    k_adamw<<<blocks_for(n), kThreads, 0, g_stream>>>(p, g, m, v, n, lr, beta1, beta2, bc1, bc2, eps, wd);
    check_launch("adamw");
}

void dropout_apply(real* y, const real* x, size_t n, unsigned long long seed, real p) {
    if (!n) return;
    const real keep = real(1) - p;
    k_dropout<<<blocks_for(n), kThreads, 0, g_stream>>>(y, x, n, seed, static_cast<double>(keep), real(1) / keep);
    check_launch("dropout");
}

void embedding_forward(real* y, const real* W, const int* ids, int n, int d) {
    const size_t total = static_cast<size_t>(n) * d;
    if (!total) return;
    k_embedding_forward<<<blocks_for(total), kThreads, 0, g_stream>>>(y, W, ids, total, d);
    check_launch("embedding_forward");
}

void embedding_backward(real* dW, const real* dy, const int* ids, int n, int d) {
    if (!n || !d) return;
    k_embedding_backward<<<(d + kThreads - 1) / kThreads, kThreads, 0, g_stream>>>(dW, dy, ids, n, d);
    check_launch("embedding_backward");
}

void softmax_ce_forward(real* probs, double* row_loss, const real* logits, const int* targets, int N, int V) {
    if (!N) return;
    k_softmax_ce_forward<<<N, kThreads, 0, g_stream>>>(probs, row_loss, logits, targets, V);
    check_launch("softmax_ce_forward");
}

void softmax_ce_backward(real* g, const real* probs, const int* targets, int N, int V, int counted) {
    const size_t total = static_cast<size_t>(N) * V;
    if (!total) return;
    k_softmax_ce_backward<<<blocks_for(total), kThreads, 0, g_stream>>>(g, probs, targets, total, V,
                                                           real(1) / static_cast<real>(counted > 0 ? counted : 1));
    check_launch("softmax_ce_backward");
}

void rope(real* qkv, int B, int T, int C, int NH, real theta, bool inverse) {
    const size_t total = static_cast<size_t>(B) * T * C;  // 2 parts * NH heads * hs/2 pairs
    if (!total) return;
    k_rope<<<blocks_for(total), kThreads, 0, g_stream>>>(qkv, B, T, C, NH, std::log(static_cast<double>(theta)), inverse);
    check_launch("rope");
}

int attention_max_T() {
    // 48 KiB of shared memory per block without opting in, minus the
    // reduction buffer.
    return static_cast<int>((48 * 1024 - kAttnThreads * sizeof(double)) / (2 * sizeof(real)));
}

void attention_forward(real* out, real* att, const real* qkv, int B, int T, int C, int NH, real scale,
                       unsigned long long seed, real p) {
    const unsigned rows = static_cast<unsigned>(static_cast<size_t>(B) * NH * T);
    if (!rows) return;
    const real keep = real(1) - p;
    k_attention_forward<<<rows, kAttnThreads, attention_smem(T), g_stream>>>(out, att, qkv, T, C, NH, scale, seed,
                                                                    static_cast<double>(keep),
                                                                    real(1) / keep, p > 0);
    check_launch("attention_forward");
}

void attention_backward(real* dqkv, real* dpre, const real* dout, const real* att, const real* qkv, int B,
                        int T, int C, int NH, real scale, unsigned long long seed, real p) {
    const unsigned rows = static_cast<unsigned>(static_cast<size_t>(B) * NH * T);
    if (!rows) return;
    const real keep = real(1) - p;
    const double kd = static_cast<double>(keep);
    k_attention_backward_q<<<rows, kAttnThreads, attention_smem(T), g_stream>>>(dqkv, dpre, dout, att, qkv, T, C, NH,
                                                                       scale, seed, kd, real(1) / keep, p > 0);
    check_launch("attention_backward_q");
    k_attention_backward_kv<<<rows, kAttnThreads, attention_smem(T), g_stream>>>(dqkv, dpre, dout, att, qkv, T, C, NH,
                                                                        seed, kd, real(1) / keep, p > 0);
    check_launch("attention_backward_kv");
}


// --- GPU KV cache (generation) ----------------------------------------------
//
// Each sequence owns one buffer of [L][2][cap][C] floats: layer l's keys start
// at base + koff, its values at base + voff (koff = 2 l cap C, voff = koff + cap C).
// The new rows of one step (any number per sequence) are described per row:
// seq[r] (which buffer), slot[r] (the cache row it fills; it attends to rows
// [0, slot[r]]) and pos[r] (its absolute position, used by RoPE).

namespace {

// One thread per pair (2i, 2i+1) of q or k of a new row, plus the copy of v:
// idx over N * C, r = idx / C, j = idx % C. j < C/2: pair j of q; j >= C/2:
// pair j - C/2 of k, rotated and then written to the cache. The values of v
// are copied by the same threads (element j). bias (optional, [3C]) is the
// projection's bias, added here instead of in a separate pass: the same sums.
__global__ void k_kv_append(real* qkv, const real* bias, real* const* bases, size_t koff, size_t voff,
                            const int* seq, const int* slot, const long long* pos, int N, int C, int NH,
                            double log_theta, bool rope) {
    const int hs = C / NH, half = hs / 2, hc = C / 2;
    const size_t total = static_cast<size_t>(N) * C;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(idx / C), j = static_cast<int>(idx % C);
        real* row = qkv + static_cast<size_t>(r) * 3 * C;
        real* base = bases[seq[r]];
        const size_t crow = static_cast<size_t>(slot[r]) * C;
        base[voff + crow + j] = bias ? row[2 * C + j] + bias[2 * C + j] : row[2 * C + j];
        const int part = j / hc, p = j % hc, h = p / half, i = p % half;
        const size_t off = static_cast<size_t>(part) * C + static_cast<size_t>(h) * hs + 2 * i;
        real* v = row + off;
        if (bias) {
            v[0] += bias[off];
            v[1] += bias[off + 1];
        }
        if (rope) {
            // Same formula as CausalSelfAttention::rope_rotate.
            const double freq = exp(-log_theta * (2.0 * i) / hs);
            const double ang = static_cast<double>(pos[r]) * freq;
            const real c = static_cast<real>(cos(ang));
            const real s = static_cast<real>(sin(ang));
            const real a = v[0], b = v[1];
            v[0] = a * c - b * s;
            v[1] = a * s + b * c;
        }
        if (part == 1) {
            real* k = base + koff + crow + static_cast<size_t>(h) * hs + 2 * i;
            k[0] = v[0];
            k[1] = v[1];
        }
    }
}

constexpr int kKvThreads = 256;
constexpr int kKvWarps = kKvThreads / 32;
constexpr int kKvMaxHs = 256;  // head size limit of k_kv_attend (8 values per lane)

// One block per (new row r, head h) over cache rows [0, n), n = slot[r] + 1.
// Each warp takes rows w, w + 8, ...: the lanes read one cached key row
// together (coalesced) and add up the dot product with shuffles; then each
// warp accumulates its rows' share of the weighted value sum, and the eight
// partial sums are added in warp order. Shared memory: the n scores.
__global__ void k_kv_attend(real* out, const real* qkv, real* const* bases, size_t koff, size_t voff,
                            const int* seq, const int* slot, int C, int NH, real scale) {
    extern __shared__ unsigned char smem[];
    real* p = reinterpret_cast<real*>(smem);
    __shared__ double sh[kKvThreads];
    __shared__ real part[kKvWarps][kKvMaxHs];
    const int r = static_cast<int>(blockIdx.x / NH), h = static_cast<int>(blockIdx.x % NH);
    const int hs = C / NH, n = slot[r] + 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const real* q = qkv + static_cast<size_t>(r) * 3 * C + static_cast<size_t>(h) * hs;
    const real* kc = bases[seq[r]] + koff + static_cast<size_t>(h) * hs;
    const real* vc = bases[seq[r]] + voff + static_cast<size_t>(h) * hs;

    double mx = -1e30;
    for (int t2 = warp; t2 < n; t2 += kKvWarps) {
        const real* k = kc + static_cast<size_t>(t2) * C;
        real s = 0;
        for (int i = lane; i < hs; i += 32) s += q[i] * k[i];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        if (lane == 0) p[t2] = s;
        mx = fmax(mx, static_cast<double>(s));
    }
    const real m = static_cast<real>(block_max(mx, sh));
    double sum = 0;
    for (int t2 = threadIdx.x; t2 < n; t2 += blockDim.x) {
        const real e = exp(p[t2] - m);
        p[t2] = e;
        sum += e;
    }
    const real inv = real(1) / static_cast<real>(block_sum(sum, sh));
    for (int t2 = threadIdx.x; t2 < n; t2 += blockDim.x) p[t2] *= inv;
    __syncthreads();
    real acc[kKvMaxHs / 32];
    for (int j = 0; j < kKvMaxHs / 32; ++j) acc[j] = 0;
    for (int t2 = warp; t2 < n; t2 += kKvWarps) {
        const real w = p[t2];
        const real* v = vc + static_cast<size_t>(t2) * C;
        for (int j = 0, i = lane; i < hs; ++j, i += 32) acc[j] += w * v[i];
    }
    for (int j = 0, i = lane; i < hs; ++j, i += 32) part[warp][i] = acc[j];
    __syncthreads();
    real* o = out + static_cast<size_t>(r) * C + static_cast<size_t>(h) * hs;
    for (int i = threadIdx.x; i < hs; i += blockDim.x) {
        real t = 0;
        for (int w = 0; w < kKvWarps; ++w) t += part[w][i];
        o[i] = t;
    }
}

// dst row t = src row t + 1 for t < rows - 1, in each of the `blocks`
// [cap, C] blocks (all layers' keys and values).
__global__ void k_kv_shift(real* dst, const real* src, int blocks, int cap, int rows, int C) {
    const size_t per = static_cast<size_t>(rows - 1) * C;
    const size_t total = per * blocks;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t blk = idx / per, e = idx % per;
        const size_t off = blk * static_cast<size_t>(cap) * C;
        dst[off + e] = src[off + C + e];
    }
}

}  // namespace

void kv_append(real* qkv, const real* bias, real* const* bases, size_t koff, size_t voff, const int* seq,
               const int* slot, const long long* pos, int N, int C, int NH, bool rope, real theta) {
    const size_t total = static_cast<size_t>(N) * C;
    if (!total) return;
    k_kv_append<<<blocks_for(total), kThreads, 0, g_stream>>>(qkv, bias, bases, koff, voff, seq, slot, pos, N, C, NH,
                                                 std::log(static_cast<double>(theta)), rope);
    check_launch("kv_append");
}

void kv_attend(real* out, const real* qkv, real* const* bases, size_t koff, size_t voff, const int* seq,
               const int* slot, int N, int max_rows, int C, int NH, real scale) {
    const unsigned blocks = static_cast<unsigned>(static_cast<size_t>(N) * NH);
    if (!blocks) return;
    k_kv_attend<<<blocks, kKvThreads, static_cast<size_t>(max_rows) * sizeof(real), g_stream>>>(out, qkv, bases, koff,
                                                                                         voff, seq, slot, C, NH,
                                                                                         scale);
    check_launch("kv_attend");
}

namespace {
constexpr int kArgThreads = 512;

// One block per row. Each thread scans a strided part of the row in order
// (keeping the first index of its maximum and whether it saw that maximum
// again); a tree reduction then merges the threads: equal maxima keep the
// smaller index and count as a tie. A part without values (V < threads) has
// the index kNone and loses every merge.
constexpr int kNone = 0x7fffffff;

__global__ void k_argmax_rows(int* out, const real* z, int V) {
    __shared__ real sm[kArgThreads];
    __shared__ int si[kArgThreads];
    __shared__ unsigned char sf[kArgThreads];  // bit 0: tie, bit 1: a value not finite
    const real* row = z + static_cast<size_t>(blockIdx.x) * V;
    real m = 0;
    int idx = kNone;
    unsigned char f = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const real x = row[v];
        if (!isfinite(x)) f |= 2;
        if (idx == kNone || x > m) {
            m = x;
            idx = v;
            f &= 2;
        } else if (x == m) {
            f |= 1;
        }
    }
    sm[threadIdx.x] = m;
    si[threadIdx.x] = idx;
    sf[threadIdx.x] = f;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {
        const int t = threadIdx.x, o = t + h;
        if (t < h && si[o] != kNone) {
            const unsigned char nf = (sf[t] | sf[o]) & 2;
            if (si[t] == kNone || sm[o] > sm[t]) {
                sm[t] = sm[o];
                si[t] = si[o];
                sf[t] = static_cast<unsigned char>(nf | (sf[o] & 1));
            } else if (sm[o] == sm[t]) {
                if (si[o] < si[t]) si[t] = si[o];
                sf[t] = static_cast<unsigned char>(nf | 1);
            } else {
                sf[t] = static_cast<unsigned char>(nf | (sf[t] & 1));
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = (sf[0] || si[0] == kNone) ? -1 : si[0];
}
}  // namespace

void argmax_rows(int* out, const real* z, int S, int V) {
    if (S <= 0) return;
    k_argmax_rows<<<S, kArgThreads, 0, g_stream>>>(out, z, V);
    check_launch("argmax_rows");
}

namespace {
// Top-k sampling without the logits on the host (chapter 6.37). One block per
// row finds the exact k-th largest value by radix select: each value gets an
// unsigned key that orders like the value (-0 counts as +0), and the key of
// the k-th largest is fixed one byte at a time, from the top, by a histogram
// of the values that match the bytes fixed so far. A last pass collects every
// value whose key is at least that key (the k largest and any ties with the
// k-th), in no particular order.
constexpr int kTopThreads = 1024;

#ifndef NN_REAL_DOUBLE
using TopKey = unsigned int;
__device__ inline TopKey order_key(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) == 0) u = 0;  // -0 == +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
#else
using TopKey = unsigned long long;
__device__ inline TopKey order_key(double x) {
    unsigned long long u = static_cast<unsigned long long>(__double_as_longlong(x));
    if ((u & 0x7fffffffffffffffull) == 0) u = 0;
    return (u >> 63) ? ~u : (u | (1ull << 63));
}
#endif

__global__ void k_top_k_rows(int* count, int* ids, real* vals, const real* z, int V, int k, int cap) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int suffix[256];
    __shared__ int sel, krem, bad, found;
    const real* row = z + static_cast<size_t>(blockIdx.x) * V;
    const int t = threadIdx.x;
    if (t == 0) {
        krem = k;
        bad = 0;
        found = 0;
    }
    using K = TopKey;
    K prefix = 0, mask = 0;
    for (int d = static_cast<int>(sizeof(K)) - 1; d >= 0; --d) {
        const int shift = d * 8;
        if (t < 256) hist[t] = 0;
        __syncthreads();
        for (int v = t; v < V; v += blockDim.x) {
            const real x = row[v];
            if (d == static_cast<int>(sizeof(K)) - 1 && !isfinite(x)) bad = 1;
            const K key = order_key(x);
            if ((key & mask) == prefix) atomicAdd(&hist[static_cast<unsigned int>(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        // suffix[b] = values in bins b..255; the k-th largest is in the bin b
        // with suffix[b] >= krem > suffix[b + 1].
        if (t < 256) suffix[t] = hist[t];
        __syncthreads();
        for (int off = 1; off < 256; off *= 2) {
            const unsigned int add = (t < 256 && t + off < 256) ? suffix[t + off] : 0u;
            __syncthreads();
            if (t < 256) suffix[t] += add;
            __syncthreads();
        }
        if (t < 256) {
            const unsigned int above = t < 255 ? suffix[t + 1] : 0u;
            if (above < static_cast<unsigned int>(krem) && suffix[t] >= static_cast<unsigned int>(krem)) sel = t;
        }
        __syncthreads();
        const int b = sel;
        if (t == 0) krem -= static_cast<int>(b < 255 ? suffix[b + 1] : 0u);
        prefix |= static_cast<K>(b) << shift;
        mask |= static_cast<K>(255) << shift;
        __syncthreads();
    }
    for (int v = t; v < V; v += blockDim.x) {
        const real x = row[v];
        if (order_key(x) >= prefix) {
            const int p = atomicAdd(&found, 1);
            if (p < cap) {
                ids[static_cast<size_t>(blockIdx.x) * cap + p] = v;
                vals[static_cast<size_t>(blockIdx.x) * cap + p] = x;
            }
        }
    }
    __syncthreads();
    if (t == 0) count[blockIdx.x] = bad ? -1 : found;
}
}  // namespace

void top_k_rows(int* count, int* ids, real* vals, const real* z, int S, int V, int k, int cap) {
    if (S <= 0) return;
    k_top_k_rows<<<S, kTopThreads, 0, g_stream>>>(count, ids, vals, z, V, k, cap);
    check_launch("top_k_rows");
}

void kv_shift(real* dst, const real* src, int blocks, int cap, int rows, int C) {
    const size_t total = static_cast<size_t>(rows > 1 ? rows - 1 : 0) * C * blocks;
    if (!total) return;
    k_kv_shift<<<blocks_for(total), kThreads, 0, g_stream>>>(dst, src, blocks, cap, rows, C);
    check_launch("kv_shift");
}

int kv_max_rows() {
    // 48 KiB of shared memory per block, minus the reduction buffer and the partial sums.
    return static_cast<int>((48 * 1024 - kKvThreads * sizeof(double) - kKvWarps * kKvMaxHs * sizeof(real)) /
                            sizeof(real));
}
int kv_max_head_size() { return kKvMaxHs; }

void set_stream(void* stream) { g_stream = static_cast<cudaStream_t>(stream); }

}  // namespace cudak
}  // namespace nn
