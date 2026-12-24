#include "nn/optim.h"

#include <cmath>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <vector>

#include "nn/serialize.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "device_ops.h"
#endif

namespace nn {

namespace {
// The element-wise updates below are split over threads from this size on.
const long long kParallelElems = 1 << 15;
// Block size of the sum of squares: fixed blocks, added in order, give the
// same norm whatever the number of threads.
const int kNormBlock = 1 << 14;

double sum_squares(const real* g, size_t n) {
    const int blocks = static_cast<int>((n + kNormBlock - 1) / kNormBlock);
    std::vector<double> part(static_cast<size_t>(blocks), 0.0);
#pragma omp parallel for schedule(static) if (static_cast<long long>(n) >= kParallelElems)
    for (int b = 0; b < blocks; ++b) {
        const size_t lo = static_cast<size_t>(b) * kNormBlock;
        const size_t hi = lo + kNormBlock < n ? lo + kNormBlock : n;
        double s = 0.0;
        for (size_t i = lo; i < hi; ++i) s += static_cast<double>(g[i]) * g[i];
        part[static_cast<size_t>(b)] = s;
    }
    double sq = 0.0;
    for (double s : part) sq += s;
    return sq;
}
}  // namespace

void Optimizer::zero_grad() {
    for (Parameter* p : params_) p->grad.zero();
}

SGD::SGD(std::vector<Parameter*> params, real lr, real momentum, real weight_decay)
    : Optimizer(std::move(params), lr), momentum_(momentum), weight_decay_(weight_decay) {
    for (Parameter* p : params_) delta_.emplace_back(p->value.shape());
}

void SGD::step() {
    for (size_t k = 0; k < params_.size(); ++k) {
        Parameter& p = *params_[k];
        real* d = delta_[k].data();
        real* w = p.value.data();
        const real* gr = p.grad.data();
        const int n = static_cast<int>(p.value.size());
#pragma omp parallel for schedule(static) if (n >= kParallelElems)
        for (int i = 0; i < n; ++i) {
            const real g = gr[i] + weight_decay_ * w[i];
            d[i] = -lr_ * g + momentum_ * d[i];
            w[i] += d[i];
        }
    }
}

AdamW::AdamW(std::vector<Parameter*> params, real lr, real beta1, real beta2, real eps,
             real weight_decay)
    : Optimizer(std::move(params), lr),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps),
      weight_decay_(weight_decay) {
    for (Parameter* p : params_) {
        m_.emplace_back(p->value.shape());
        v_.emplace_back(p->value.shape());
    }
}

void AdamW::step() {
    ++t_;
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1_), static_cast<double>(t_));
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2_), static_cast<double>(t_));
    for (size_t k = 0; k < params_.size(); ++k) {
        Parameter& p = *params_[k];
        Tensor& m = m_[k];
        Tensor& v = v_[k];
        const real wd = p.value.ndim() >= 2 ? weight_decay_ : real(0);
#ifdef NN_USE_CUDA
        // Parameters whose gradient or value lives on the GPU are updated there,
        // so that they stay resident between steps.
        if ((dev::device_only(p.grad) || dev::device_only(p.value)) && dev::enabled()) {
            cudak::adamw(p.value.device_write(), p.grad.device_read(), m.device_write(), v.device_write(),
                         p.value.size(), lr_, beta1_, beta2_, bc1, bc2, eps_, wd);
            continue;
        }
#endif
        real* mp = m.data();
        real* vp = v.data();
        real* w = p.value.data();
        const real* gr = p.grad.data();
        const int n = static_cast<int>(p.value.size());
        const real b1 = beta1_, b2 = beta2_, lr = lr_, eps = eps_;
#pragma omp parallel for schedule(static) if (n >= kParallelElems)
        for (int i = 0; i < n; ++i) {
            const real g = gr[i];
            mp[i] = b1 * mp[i] + (real(1) - b1) * g;
            vp[i] = b2 * vp[i] + (real(1) - b2) * g * g;
            const real mhat = static_cast<real>(mp[i] / bc1);
            const real vhat = static_cast<real>(vp[i] / bc2);
            w[i] -= lr * (mhat / (std::sqrt(vhat) + eps) + wd * w[i]);
        }
    }
}

real clip_grad_norm(const std::vector<Parameter*>& params, real max_norm) {
    double sq = 0.0;
    for (const Parameter* p : params) {
#ifdef NN_USE_CUDA
        if (dev::device_only(p->grad) && dev::enabled()) {
            sq += cudak::sum_squares(p->grad.device_read(), p->grad.size());
            continue;
        }
#endif
        sq += sum_squares(p->grad.data(), p->grad.size());
    }
    const double norm = std::sqrt(sq);
    if (max_norm > 0 && norm > max_norm) {
        const real scale = static_cast<real>(max_norm / (norm + 1e-6));
        for (Parameter* p : params) {
#ifdef NN_USE_CUDA
            if (dev::device_only(p->grad) && dev::enabled()) {
                cudak::scale(p->grad.device_write(), scale, p->grad.size());
                continue;
            }
#endif
            real* g = p->grad.data();
            const int n = static_cast<int>(p->grad.size());
#pragma omp parallel for schedule(static) if (n >= kParallelElems)
            for (int i = 0; i < n; ++i) g[i] *= scale;
        }
    }
    return static_cast<real>(norm);
}

void LossScaler::unscale(const std::vector<Parameter*>& params) const {
    const real inv = static_cast<real>(1.0 / scale_);
    for (Parameter* p : params) p->grad.scale_(inv);
}

bool LossScaler::update(bool finite) {
    if (!finite) {
        scale_ = scale_ > 1.0 ? scale_ * 0.5 : 1.0;
        good_ = 0;
        ++skipped_;
        return false;
    }
    if (++good_ >= interval_) {
        if (scale_ < 1e30) scale_ *= 2.0;
        good_ = 0;
    }
    return true;
}

real cosine_lr(long long step, long long warmup, long long total, real max_lr, real min_lr) {
    if (warmup > 0 && step < warmup) return max_lr * static_cast<real>(step + 1) / static_cast<real>(warmup);
    if (step >= total) return min_lr;
    const double progress = static_cast<double>(step - warmup) / static_cast<double>(total - warmup);
    const double coeff = 0.5 * (1.0 + std::cos(3.141592653589793 * progress));
    return static_cast<real>(min_lr + coeff * (max_lr - min_lr));
}

// ---------------------------------------------------------------------------
// Optimizer state (resume training)
// ---------------------------------------------------------------------------
namespace {
void check_count(std::istream& in, size_t expected) {
    if (io::read_u32(in) != expected) throw std::runtime_error("optimizer state: parameter count mismatch");
}
}  // namespace

void SGD::save_state(std::ostream& out) const {
    io::write_u32(out, static_cast<uint32_t>(delta_.size()));
    for (const Tensor& d : delta_) io::write_tensor_exact(out, d);
}

void SGD::load_state(std::istream& in) {
    check_count(in, delta_.size());
    for (Tensor& d : delta_) io::read_tensor_exact(in, d);
}

void AdamW::save_state(std::ostream& out) const {
    io::write_u64(out, static_cast<uint64_t>(t_));
    io::write_u32(out, static_cast<uint32_t>(m_.size()));
    for (size_t k = 0; k < m_.size(); ++k) {
        io::write_tensor_exact(out, m_[k]);
        io::write_tensor_exact(out, v_[k]);
    }
}

void AdamW::load_state(std::istream& in) {
    t_ = static_cast<long long>(io::read_u64(in));
    check_count(in, m_.size());
    for (size_t k = 0; k < m_.size(); ++k) {
        io::read_tensor_exact(in, m_[k]);
        io::read_tensor_exact(in, v_[k]);
    }
}

}  // namespace nn
