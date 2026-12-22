#include "nn/layers/attention.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "nn/layers/dropout.h"

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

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

    // Every (b, t, h) is independent in the forward pass.
    const int work = B * T * NH;
#pragma omp parallel for schedule(static) if (static_cast<long long>(work) * T * hs >= 32768)
    for (int idx = 0; idx < work; ++idx) {
        const int b = idx / (T * NH);
        const int t = (idx / NH) % T;
        const int h = idx % NH;
        const real* q = Q + (static_cast<size_t>(b) * T + t) * 3 * C + h * hs;
        const size_t arow = ((static_cast<size_t>(b) * NH + h) * T + t) * T;
        real* att = att_.data() + arow;

        // scores for t2 <= t, then softmax (positions > t stay 0: causal mask)
        real maxv = real(-1e30);
        for (int t2 = 0; t2 <= t; ++t2) {
            const real* k = Q + (static_cast<size_t>(b) * T + t2) * 3 * C + C + h * hs;
            real s = 0;
            for (int i = 0; i < hs; ++i) s += q[i] * k[i];
            s *= scale;
            att[t2] = s;
            maxv = std::max(maxv, s);
        }
        real sum = 0;
        for (int t2 = 0; t2 <= t; ++t2) {
            att[t2] = std::exp(att[t2] - maxv);
            sum += att[t2];
        }
        const real inv = real(1) / sum;
        for (int t2 = 0; t2 <= t; ++t2) att[t2] *= inv;

        // weighted sum of the values (with dropout on the weights if active)
        real* o = out.data() + (static_cast<size_t>(b) * T + t) * C + h * hs;
        for (int i = 0; i < hs; ++i) o[i] = 0;
        const real* m = drop_applied_ ? drop_mask_.data() + arow : nullptr;
        for (int t2 = 0; t2 <= t; ++t2) {
            const real* v = Q + (static_cast<size_t>(b) * T + t2) * 3 * C + 2 * C + h * hs;
            const real a = m ? att[t2] * m[t2] : att[t2];
            for (int i = 0; i < hs; ++i) o[i] += a * v[i];
        }
    }
    return proj.forward(out);
}

void CausalSelfAttention::attend_cached(const real* q, const std::vector<real>& k_cache,
                                        const std::vector<real>& v_cache, int rows, int h,
                                        real* o) const {
    // Same arithmetic, in the same order, as forward().
    const int C = C_, hs = C / NH_;
    const real scale = real(1) / std::sqrt(static_cast<real>(hs));
    std::vector<real> att(static_cast<size_t>(rows));
    real maxv = real(-1e30);
    for (int t2 = 0; t2 < rows; ++t2) {
        const real* k = k_cache.data() + static_cast<size_t>(t2) * C + h * hs;
        real s = 0;
        for (int i = 0; i < hs; ++i) s += q[i] * k[i];
        s *= scale;
        att[static_cast<size_t>(t2)] = s;
        maxv = std::max(maxv, s);
    }
    real sum = 0;
    for (int t2 = 0; t2 < rows; ++t2) {
        att[static_cast<size_t>(t2)] = std::exp(att[static_cast<size_t>(t2)] - maxv);
        sum += att[static_cast<size_t>(t2)];
    }
    const real inv = real(1) / sum;
    for (int t2 = 0; t2 < rows; ++t2) att[static_cast<size_t>(t2)] *= inv;
    for (int i = 0; i < hs; ++i) o[i] = 0;
    for (int t2 = 0; t2 < rows; ++t2) {
        const real* v = v_cache.data() + static_cast<size_t>(t2) * C + h * hs;
        const real a = att[static_cast<size_t>(t2)];
        for (int i = 0; i < hs; ++i) o[i] += a * v[i];
    }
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

    // A (b, h) pair only touches its own head's columns of dqkv for batch b,
    // so parallelizing over (b, h) is race free.
    const int work = B * NH;
#pragma omp parallel for schedule(static) if (static_cast<long long>(work) * T * T * hs >= 32768)
    for (int bh = 0; bh < work; ++bh) {
        const int b = bh / NH, h = bh % NH;
        std::vector<real> datt(static_cast<size_t>(T)), dpre(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            const size_t arow = ((static_cast<size_t>(b) * NH + h) * T + t) * T;
            const real* att = att_.data() + arow;
            const real* m = drop_applied_ ? drop_mask_.data() + arow : nullptr;
            const real* g = dout.data() + (static_cast<size_t>(b) * T + t) * C + h * hs;
            const real* q = Q + (static_cast<size_t>(b) * T + t) * 3 * C + h * hs;
            real* dq = dqkv.data() + (static_cast<size_t>(b) * T + t) * 3 * C + h * hs;

            // out = sum_t2 (att[t2] * mask[t2]) v[t2]  ->  datt, dv
            for (int t2 = 0; t2 <= t; ++t2) {
                const real* v = Q + (static_cast<size_t>(b) * T + t2) * 3 * C + 2 * C + h * hs;
                real* dv = dqkv.data() + (static_cast<size_t>(b) * T + t2) * 3 * C + 2 * C + h * hs;
                const real w = m ? att[t2] * m[t2] : att[t2];
                real s = 0;
                for (int i = 0; i < hs; ++i) {
                    s += g[i] * v[i];
                    dv[i] += w * g[i];
                }
                datt[static_cast<size_t>(t2)] = m ? s * m[t2] : s;
            }
            // softmax backward: dpre = att * (datt - sum(att * datt))
            real dot = 0;
            for (int t2 = 0; t2 <= t; ++t2) dot += att[t2] * datt[static_cast<size_t>(t2)];
            for (int t2 = 0; t2 <= t; ++t2)
                dpre[static_cast<size_t>(t2)] = att[t2] * (datt[static_cast<size_t>(t2)] - dot);
            // scores = q . k * scale  ->  dq, dk
            for (int t2 = 0; t2 <= t; ++t2) {
                const real* k = Q + (static_cast<size_t>(b) * T + t2) * 3 * C + C + h * hs;
                real* dk = dqkv.data() + (static_cast<size_t>(b) * T + t2) * 3 * C + C + h * hs;
                const real d = dpre[static_cast<size_t>(t2)] * scale;
                for (int i = 0; i < hs; ++i) {
                    dq[i] += d * k[i];
                    dk[i] += d * q[i];
                }
            }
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
