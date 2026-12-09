#include "nn/layers/attention.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nn {

CausalSelfAttention::CausalSelfAttention(int n_embd, int n_head, Rng& rng, const std::string& name)
    : qkv(n_embd, 3 * n_embd, rng, true, name + ".qkv"),
      proj(n_embd, n_embd, rng, true, name + ".proj"),
      C_(n_embd),
      NH_(n_head) {
    if (n_embd % n_head != 0) throw std::invalid_argument("n_embd must be divisible by n_head");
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
    att_ = Tensor({B, NH, T, T});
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
        real* att = att_.data() + ((static_cast<size_t>(b) * NH + h) * T + t) * T;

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

        // weighted sum of the values
        real* o = out.data() + (static_cast<size_t>(b) * T + t) * C + h * hs;
        for (int i = 0; i < hs; ++i) o[i] = 0;
        for (int t2 = 0; t2 <= t; ++t2) {
            const real* v = Q + (static_cast<size_t>(b) * T + t2) * 3 * C + 2 * C + h * hs;
            const real a = att[t2];
            for (int i = 0; i < hs; ++i) o[i] += a * v[i];
        }
    }
    return proj.forward(out);
}

Tensor CausalSelfAttention::forward_cached(const Tensor& x, std::vector<real>& k_cache,
                                           std::vector<real>& v_cache) {
    if (x.ndim() != 3 || x.dim(0) != 1 || x.dim(2) != C_) {
        throw std::invalid_argument("forward_cached: expected [1,T,C], got " + x.shape_str());
    }
    const int Tn = x.dim(1), C = C_, NH = NH_, hs = C / NH;
    const int past = static_cast<int>(k_cache.size() / static_cast<size_t>(C));
    const real scale = real(1) / std::sqrt(static_cast<real>(hs));

    Tensor q3 = qkv.forward(x);  // [1, Tn, 3C]
    // Append the new keys and values to the cache
    for (int t = 0; t < Tn; ++t) {
        const real* row = q3.data() + static_cast<size_t>(t) * 3 * C;
        k_cache.insert(k_cache.end(), row + C, row + 2 * C);
        v_cache.insert(v_cache.end(), row + 2 * C, row + 3 * C);
    }
    const int total = past + Tn;
    Tensor out({1, Tn, C});
    std::vector<real> att(static_cast<size_t>(total));
    // Same arithmetic, in the same order, as forward(): only the source of
    // k and v differs (cache instead of the qkv buffer).
    for (int t = 0; t < Tn; ++t) {
        const int pos = past + t;
        for (int h = 0; h < NH; ++h) {
            const real* q = q3.data() + static_cast<size_t>(t) * 3 * C + h * hs;
            real maxv = real(-1e30);
            for (int t2 = 0; t2 <= pos; ++t2) {
                const real* k = k_cache.data() + static_cast<size_t>(t2) * C + h * hs;
                real s = 0;
                for (int i = 0; i < hs; ++i) s += q[i] * k[i];
                s *= scale;
                att[static_cast<size_t>(t2)] = s;
                maxv = std::max(maxv, s);
            }
            real sum = 0;
            for (int t2 = 0; t2 <= pos; ++t2) {
                att[static_cast<size_t>(t2)] = std::exp(att[static_cast<size_t>(t2)] - maxv);
                sum += att[static_cast<size_t>(t2)];
            }
            const real inv = real(1) / sum;
            for (int t2 = 0; t2 <= pos; ++t2) att[static_cast<size_t>(t2)] *= inv;

            real* o = out.data() + static_cast<size_t>(t) * C + h * hs;
            for (int i = 0; i < hs; ++i) o[i] = 0;
            for (int t2 = 0; t2 <= pos; ++t2) {
                const real* v = v_cache.data() + static_cast<size_t>(t2) * C + h * hs;
                const real a = att[static_cast<size_t>(t2)];
                for (int i = 0; i < hs; ++i) o[i] += a * v[i];
            }
        }
    }
    return proj.forward(out);
}

Tensor CausalSelfAttention::backward(const Tensor& dy) {
    const int B = B_, T = T_, C = C_, NH = NH_, hs = C / NH;
    const real scale = real(1) / std::sqrt(static_cast<real>(hs));
    Tensor dout = proj.backward(dy);  // [B, T, C]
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
            const real* att = att_.data() + ((static_cast<size_t>(b) * NH + h) * T + t) * T;
            const real* g = dout.data() + (static_cast<size_t>(b) * T + t) * C + h * hs;
            const real* q = Q + (static_cast<size_t>(b) * T + t) * 3 * C + h * hs;
            real* dq = dqkv.data() + (static_cast<size_t>(b) * T + t) * 3 * C + h * hs;

            // out = sum_t2 att[t2] v[t2]  ->  datt, dv
            for (int t2 = 0; t2 <= t; ++t2) {
                const real* v = Q + (static_cast<size_t>(b) * T + t2) * 3 * C + 2 * C + h * hs;
                real* dv = dqkv.data() + (static_cast<size_t>(b) * T + t2) * 3 * C + 2 * C + h * hs;
                real s = 0;
                for (int i = 0; i < hs; ++i) {
                    s += g[i] * v[i];
                    dv[i] += att[t2] * g[i];
                }
                datt[static_cast<size_t>(t2)] = s;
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
    return qkv.backward(dqkv);
}

void CausalSelfAttention::collect_parameters(std::vector<Parameter*>& out) {
    qkv.collect_parameters(out);
    proj.collect_parameters(out);
}

}  // namespace nn
