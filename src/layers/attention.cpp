#include "nn/layers/attention.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../gemm.h"
#include "nn/layers/dropout.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

namespace {

constexpr int kRowBlock = 64;  // query rows per pair of matrix products

int omp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Per-thread scratch buffers, reused across calls.
std::vector<real>& scratch(int i) {
    thread_local std::vector<real> buf[2];
    return buf[i];
}

// s = softmax(s * scale) over n entries; forward() and attend_cached() share it.
void softmax_scaled(real* s, int n, real scale) {
    real maxv = real(-1e30);
    for (int i = 0; i < n; ++i) {
        s[i] *= scale;
        maxv = std::max(maxv, s[i]);
    }
    real sum = 0;
    for (int i = 0; i < n; ++i) {
        s[i] = std::exp(s[i] - maxv);
        sum += s[i];
    }
    const real inv = real(1) / sum;
    for (int i = 0; i < n; ++i) s[i] *= inv;
}

}  // namespace

CausalSelfAttention::CausalSelfAttention(int n_embd, int n_head, Rng& rng, const std::string& name)
    : qkv(n_embd, 3 * n_embd, rng, true, name + ".qkv"),
      proj(n_embd, n_embd, rng, true, name + ".proj"),
      C_(n_embd),
      NH_(n_head) {
    if (n_embd % n_head != 0) throw std::invalid_argument("n_embd must be divisible by n_head");
}

void CausalSelfAttention::configure(real attn_pdrop, bool rope, real rope_theta) {
    attn_pdrop_ = attn_pdrop;
    rope_ = rope;
    rope_theta_ = rope_theta;
    if (rope_ && (C_ / NH_) % 2 != 0) throw std::invalid_argument("RoPE needs an even head size");
}

void CausalSelfAttention::rope_rotate(real* v, int hs, long long pos, real theta, bool inverse) {
    // Pairs (2i, 2i+1) are rotated by angle pos * theta^(-2i/hs).
    const double log_theta = std::log(static_cast<double>(theta));
    for (int i = 0; i < hs / 2; ++i) {
        const double freq = std::exp(-log_theta * (2.0 * i) / hs);
        const double ang = static_cast<double>(pos) * freq;
        const real c = static_cast<real>(std::cos(ang));
        const real s = static_cast<real>(inverse ? -std::sin(ang) : std::sin(ang));
        const real a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

Tensor CausalSelfAttention::forward(const Tensor& x) {
    if (x.ndim() != 3 || x.dim(2) != C_) {
        throw std::invalid_argument("CausalSelfAttention: expected [B,T,C], got " + x.shape_str());
    }
    B_ = x.dim(0);
    T_ = x.dim(1);
    const int B = B_, T = T_, C = C_, NH = NH_, hs = C / NH;
    const real scale = real(1) / std::sqrt(static_cast<real>(hs));

    qkv_out_ = qkv.forward(x);  // [B, T, 3C]
    drop_applied_ = training_ && attn_pdrop_ > 0;
    on_device_ = false;
#ifdef NN_USE_CUDA
    if (T <= cudak::attention_max_T() &&
        dev::prefer(qkv_out_, static_cast<long long>(B) * NH * T * T * hs)) {
        on_device_ = true;
        if (rope_) cudak::rope(qkv_out_.device_write(), B, T, C, NH, rope_theta_, false);
        if (drop_applied_) {
            if (!rng_) throw std::logic_error("attention dropout needs set_rng()");
            drop_seed_ = rng_->engine()();
            drop_mask_ = Tensor();
        }
        att_ = Tensor::device({B, NH, T, T});
        Tensor outd = Tensor::device({B, T, C});
        cudak::attention_forward(outd.device_out(), att_.device_out(), qkv_out_.device_read(), B, T, C, NH,
                                 scale, drop_seed_, drop_applied_ ? attn_pdrop_ : real(0));
        return proj.forward(outd);
    }
#endif
    if (rope_) {
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t) {
                real* row = qkv_out_.data() + (static_cast<size_t>(b) * T + t) * 3 * C;
                for (int h = 0; h < NH; ++h) {
                    rope_rotate(row + h * hs, hs, t, rope_theta_, false);      // q
                    rope_rotate(row + C + h * hs, hs, t, rope_theta_, false);  // k
                }
            }
    }
    att_ = Tensor({B, NH, T, T});
    if (drop_applied_) {
        if (!rng_) throw std::logic_error("attention dropout needs set_rng()");
        drop_mask_ = Tensor({B, NH, T, T});
        Dropout::make_mask(drop_mask_, attn_pdrop_, *rng_);  // drawn serially: deterministic
    }
    Tensor out({B, T, C});
    const real* Q = qkv_out_.data();
    const long long ld = 3LL * C;

    // Per (b, h) pair, two matrix products in blocks of query rows:
    //   scores = Q K^T (only the columns up to the block's last row: causal),
    //   out = P V, with P the softmax weights (times the dropout mask).
    // Each element is one gemm chain, the same one attend_cached() computes
    // for a single row, so cached generation gives the same bits. Every
    // (pair, row block) is independent: they are the parallel tasks.
    const int pairs = B * NH, nblk = (T + kRowBlock - 1) / kRowBlock;
#pragma omp parallel for schedule(dynamic) if (static_cast<long long>(pairs) * T * T * hs >= 32768)
    for (int task = 0; task < pairs * nblk; ++task) {
        const int bh = task / nblk, b = bh / NH, h = bh % NH;
        const real* Qb = Q + static_cast<size_t>(b) * T * ld + h * hs;
        const size_t abase = static_cast<size_t>(bh) * T * T;
        real* A = att_.data() + abase;
        const real* Mk = drop_applied_ ? drop_mask_.data() + abase : nullptr;
        real* Ob = out.data() + static_cast<size_t>(b) * T * C + h * hs;
        std::vector<real>& pbuf = scratch(0);
        {
            const int t0 = (task % nblk) * kRowBlock;
            const int rows = std::min(kRowBlock, T - t0), t1 = t0 + rows;
            gemm::gemm(rows, t1, hs, Qb + t0 * ld, ld, 1, Qb + C, 1, ld, A + static_cast<size_t>(t0) * T, T);
            for (int t = t0; t < t1; ++t) {
                real* row = A + static_cast<size_t>(t) * T;
                softmax_scaled(row, t + 1, scale);
                for (int t2 = t + 1; t2 < t1; ++t2) row[t2] = 0;  // causal mask
            }
            const real* P = A + static_cast<size_t>(t0) * T;
            long long ldp = T;
            if (Mk) {  // weights times the dropout mask, in a scratch copy
                pbuf.resize(static_cast<size_t>(rows) * t1);
                for (int r = 0; r < rows; ++r)
                    for (int t2 = 0; t2 < t1; ++t2) {
                        const size_t i = static_cast<size_t>(t0 + r) * T + t2;
                        pbuf[static_cast<size_t>(r) * t1 + t2] = A[i] * Mk[i];
                    }
                P = pbuf.data();
                ldp = t1;
            }
            gemm::gemm(rows, hs, t1, P, ldp, 1, Qb + 2 * C, ld, 1, Ob + static_cast<size_t>(t0) * C, C);
        }
    }
    return proj.forward(out);
}

void CausalSelfAttention::attend_cached(const real* q, const std::vector<real>& k_cache,
                                        const std::vector<real>& v_cache, int rows, int h,
                                        real* o) const {
    // The same gemm chains, in the same order, as forward() for one row.
    const int C = C_, hs = C / NH_;
    const real scale = real(1) / std::sqrt(static_cast<real>(hs));
    std::vector<real> att(static_cast<size_t>(rows), real(0));
    gemm::gemm(1, rows, hs, q, hs, 1, k_cache.data() + h * hs, 1, C, att.data(), rows);
    softmax_scaled(att.data(), rows, scale);
    for (int i = 0; i < hs; ++i) o[i] = 0;
    gemm::gemm(1, hs, rows, att.data(), rows, 1, v_cache.data() + h * hs, C, 1, o, hs);
}

Tensor CausalSelfAttention::forward_cached(const Tensor& x, std::vector<real>& k_cache,
                                           std::vector<real>& v_cache, long long pos0) {
    if (x.ndim() != 3 || x.dim(0) != 1 || x.dim(2) != C_) {
        throw std::invalid_argument("forward_cached: expected [1,T,C], got " + x.shape_str());
    }
    return forward_cached_packed(x, {&k_cache}, {&v_cache}, {pos0}, {x.dim(1)});
}

Tensor CausalSelfAttention::forward_cached_batch(const Tensor& x,
                                                 const std::vector<std::vector<real>*>& k_caches,
                                                 const std::vector<std::vector<real>*>& v_caches,
                                                 const std::vector<long long>& positions) {
    if (x.ndim() != 3 || x.dim(1) != 1 || static_cast<int>(k_caches.size()) != x.dim(0)) {
        throw std::invalid_argument("forward_cached_batch: expected [Bn,1,C] and Bn caches");
    }
    return forward_cached_packed(x, k_caches, v_caches, positions, std::vector<int>(k_caches.size(), 1));
}

Tensor CausalSelfAttention::forward_cached_packed(const Tensor& x,
                                                  const std::vector<std::vector<real>*>& k_caches,
                                                  const std::vector<std::vector<real>*>& v_caches,
                                                  const std::vector<long long>& positions,
                                                  const std::vector<int>& counts) {
    const int C = C_, NH = NH_, hs = C / NH;
    const size_t S = counts.size();
    if (x.cols() != C || k_caches.size() != S || v_caches.size() != S || positions.size() != S) {
        throw std::invalid_argument("forward_cached_packed: sizes do not match");
    }
    // Row r of x belongs to sequence seq[r]; it is that sequence's new token
    // number t, so it attends to rows [0, past + t + 1) of that cache.
    std::vector<int> seq, rows_seen;
    for (size_t s = 0; s < S; ++s) {
        const int past = static_cast<int>(k_caches[s]->size() / static_cast<size_t>(C));
        for (int t = 0; t < counts[s]; ++t) {
            seq.push_back(static_cast<int>(s));
            rows_seen.push_back(past + t + 1);
        }
    }
    const int N = static_cast<int>(seq.size());
    if (N != x.rows()) throw std::invalid_argument("forward_cached_packed: rows != sum of counts");

    Tensor q3 = qkv.forward(x);  // one matrix product for every new row of every sequence
    real* Q = q3.data();
    for (int r = 0, t = 0; r < N; ++r) {
        const size_t s = static_cast<size_t>(seq[static_cast<size_t>(r)]);
        t = (r > 0 && seq[static_cast<size_t>(r - 1)] == seq[static_cast<size_t>(r)]) ? t + 1 : 0;
        real* row = Q + static_cast<size_t>(r) * 3 * C;
        if (rope_) {
            for (int h = 0; h < NH; ++h) {
                rope_rotate(row + h * hs, hs, positions[s] + t, rope_theta_, false);
                rope_rotate(row + C + h * hs, hs, positions[s] + t, rope_theta_, false);
            }
        }
        k_caches[s]->insert(k_caches[s]->end(), row + C, row + 2 * C);
        v_caches[s]->insert(v_caches[s]->end(), row + 2 * C, row + 3 * C);
    }
    std::vector<int> shape = x.shape();
    Tensor out(shape);
    real* O = out.data();
    // Every (row, head) pair writes its own slice of out and only reads the
    // caches, so it can run in parallel without changing any result.
    long long work = 0;
    for (int r = 0; r < N; ++r) work += static_cast<long long>(rows_seen[static_cast<size_t>(r)]) * C;
    const int pairs = N * NH;
    (void)work;
#pragma omp parallel for schedule(dynamic, 4) if (work >= 32768)
    for (int rh = 0; rh < pairs; ++rh) {
        const int r = rh / NH, h = rh % NH;
        const size_t s = static_cast<size_t>(seq[static_cast<size_t>(r)]);
        attend_cached(Q + static_cast<size_t>(r) * 3 * C + h * hs, *k_caches[s], *v_caches[s],
                      rows_seen[static_cast<size_t>(r)], h, O + static_cast<size_t>(r) * C + h * hs);
    }
    return proj.forward(out);
}

Tensor CausalSelfAttention::forward_cached_device(const Tensor& x, const dev::KvStep& step, int layer) {
#ifdef NN_USE_CUDA
    if (x.cols() != C_) throw std::invalid_argument("forward_cached_device: expected [.., C], got " + x.shape_str());
    Tensor q3 = qkv.forward(x);  // on the GPU, since x is
    Tensor out = dev::kv_attention(q3, step, layer, NH_, rope_, rope_theta_);
    return proj.forward(out);
#else
    (void)x;
    (void)step;
    (void)layer;
    throw std::logic_error("forward_cached_device: CUDA support was not compiled in");
#endif
}

Tensor CausalSelfAttention::backward(const Tensor& dy) {
    const int B = B_, T = T_, C = C_, NH = NH_, hs = C / NH;
    const real scale = real(1) / std::sqrt(static_cast<real>(hs));
    Tensor dout = proj.backward(dy);  // [B, T, C]
#ifdef NN_USE_CUDA
    if (on_device_) {
        Tensor dqkvd = Tensor::device({B, T, 3 * C});
        Tensor dpre = Tensor::device({B, NH, T, T});
        cudak::attention_backward(dqkvd.device_out(), dpre.device_out(), dout.device_read(), att_.device_read(),
                                  qkv_out_.device_read(), B, T, C, NH, scale, drop_seed_,
                                  drop_applied_ ? attn_pdrop_ : real(0));
        if (rope_) cudak::rope(dqkvd.device_write(), B, T, C, NH, rope_theta_, true);
        return qkv.backward(dqkvd);
    }
#endif
    Tensor dqkv({B, T, 3 * C});
    const real* Q = qkv_out_.data();
    const long long ld = 3LL * C;

    // Per (b, h) pair, with W = att (times the dropout mask):
    //   dW = dO V^T, then the softmax backward dS = att * (dW*mask - rowdot) * scale,
    //   dV += W^T dO,  dQ += dS K,  dK += dS^T Q.
    // All four products skip the zero upper triangle. A pair writes only its
    // own head's columns of dqkv for batch b, so pairs run in parallel. With
    // fewer pairs than threads and large pairs, gemm splits each product
    // instead; small pairs stay one task each (waking every thread for a
    // small product costs more than it saves).
    const int pairs = B * NH;
    const bool outer = (pairs >= omp_threads() || static_cast<long long>(T) * T * hs < (1LL << 20)) &&
                       static_cast<long long>(pairs) * T * T * hs >= 32768;
#pragma omp parallel for schedule(dynamic) if (outer)
    for (int bh = 0; bh < pairs; ++bh) {
        const int b = bh / NH, h = bh % NH;
        const size_t abase = static_cast<size_t>(bh) * T * T;
        const real* A = att_.data() + abase;
        const real* Mk = drop_applied_ ? drop_mask_.data() + abase : nullptr;
        const real* Qb = Q + static_cast<size_t>(b) * T * ld + h * hs;
        const real* dOb = dout.data() + static_cast<size_t>(b) * T * C + h * hs;
        real* dQb = dqkv.data() + static_cast<size_t>(b) * T * ld + h * hs;
        std::vector<real>& ds = scratch(0);
        std::vector<real>& wb = scratch(1);
        ds.assign(static_cast<size_t>(T) * T, real(0));
        const real* W = A;
        if (Mk) {
            wb.resize(static_cast<size_t>(T) * T);
            for (size_t i = 0; i < static_cast<size_t>(T) * T; ++i) wb[i] = A[i] * Mk[i];
            W = wb.data();
        }
        for (int t0 = 0; t0 < T; t0 += kRowBlock) {
            const int rows = std::min(kRowBlock, T - t0), t1 = t0 + rows;
            real* D = ds.data() + static_cast<size_t>(t0) * T;
            gemm::gemm(rows, t1, hs, dOb + static_cast<size_t>(t0) * C, C, 1, Qb + 2 * C, 1, ld, D, T);
            for (int t = t0; t < t1; ++t) {
                real* d = ds.data() + static_cast<size_t>(t) * T;
                const real* a = A + static_cast<size_t>(t) * T;
                const real* m = Mk ? Mk + static_cast<size_t>(t) * T : nullptr;
                if (m)
                    for (int t2 = 0; t2 <= t; ++t2) d[t2] *= m[t2];
                real dot = 0;
                for (int t2 = 0; t2 <= t; ++t2) dot += a[t2] * d[t2];
                for (int t2 = 0; t2 <= t; ++t2) d[t2] = a[t2] * (d[t2] - dot) * scale;
                for (int t2 = t + 1; t2 < t1; ++t2) d[t2] = 0;
            }
            // dQ rows of this block: only columns t2 < t1 are nonzero.
            gemm::gemm(rows, hs, t1, D, T, 1, Qb + C, ld, 1, dQb + t0 * ld, ld);
        }
        // dV and dK rows t2 in [s0, s1): W[t][t2] and dS[t][t2] vanish for t < t2.
        for (int s0 = 0; s0 < T; s0 += kRowBlock) {
            const int rows = std::min(kRowBlock, T - s0), kk = T - s0;
            const size_t diag = static_cast<size_t>(s0) * T + s0;
            gemm::gemm(rows, hs, kk, W + diag, 1, T, dOb + static_cast<size_t>(s0) * C, C, 1,
                       dQb + 2 * C + s0 * ld, ld);
            gemm::gemm(rows, hs, kk, ds.data() + diag, 1, T, Qb + s0 * ld, ld, 1, dQb + C + s0 * ld, ld);
        }
    }
    if (rope_) {
        // The gradients above are with respect to the rotated q and k. The
        // rotation is orthogonal, so the gradient w.r.t. the unrotated values
        // is the inverse rotation of it.
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t) {
                real* row = dqkv.data() + (static_cast<size_t>(b) * T + t) * 3 * C;
                for (int h = 0; h < NH; ++h) {
                    rope_rotate(row + h * hs, hs, t, rope_theta_, true);
                    rope_rotate(row + C + h * hs, hs, t, rope_theta_, true);
                }
            }
    }
    return qkv.backward(dqkv);
}

void CausalSelfAttention::collect_parameters(std::vector<Parameter*>& out) {
    qkv.collect_parameters(out);
    proj.collect_parameters(out);
}

}  // namespace nn
