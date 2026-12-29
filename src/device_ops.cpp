#include "device_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "cuda_kernels.h"
#include "nn/ops.h"
#include "ops_cuda.h"

namespace nn {
namespace dev {

bool enabled() { return ops::cuda_enabled(); }

bool prefer(const Tensor& x, long long work) {
    // Size and placement first: enabled() initializes CUDA on its first call,
    // which small models that never use the GPU should not pay for.
    if (!device_only(x) && work < ops::cuda_min_work()) return false;
    return enabled();
}

// Row-major [rows, cols] is column-major [cols, rows] for cuBLAS, so every
// product below is written for the transposed (column-major) operands.
Tensor linear_forward(const Tensor& x, const Tensor& W, const Tensor* b, int O) {
    const int I = x.cols(), N = x.rows();
    std::vector<int> shape = x.shape();
    shape.back() = O;
    Tensor y = Tensor::device(shape);
    real* yp = y.device_out();
    // y^T[O, N] = W[O, I] (column-major: W^T op) * x^T[I, N]
    ops::cuda_detail::gemm_device(true, false, O, N, I, W.device_read(), I, x.device_read(), I, yp, O, false);
    if (b) cudak::bias_add(yp, b->device_read(), N, O);
    return y;
}

Tensor linear_backward(const Tensor& dy, const Tensor& x, const Tensor& W, Tensor& dW, Tensor* db) {
    const int I = x.cols(), N = x.rows(), O = dy.cols();
    const real* dyp = dy.device_read();
    const real* xp = x.device_read();
    // dW^T[I, O] += x^T[I, N] * dy[N, O]
    ops::cuda_detail::gemm_device(false, true, I, O, N, xp, I, dyp, O, dW.device_write(), I, true);
    if (db) cudak::col_sum_add(db->device_write(), dyp, N, O);
    // dx^T[I, N] = W^T[I, O] * dy^T[O, N]
    Tensor dx = Tensor::device(x.shape());
    ops::cuda_detail::gemm_device(false, false, I, N, O, W.device_read(), I, dyp, O, dx.device_out(), I, false);
    return dx;
}

namespace {
int half_code(Precision p) { return p == Precision::bf16 ? 1 : 2; }
}  // namespace

Tensor linear_forward_half(HalfTensor& x, HalfTensor& W, const Tensor* b, int O) {
    const int I = x.cols(), N = x.rows();
    std::vector<int> shape = x.shape();
    shape.back() = O;
    Tensor y = Tensor::device(shape);
    real* yp = y.device_out();
    ops::cuda_detail::gemm_device_half(true, false, O, N, I, W.device(), I, x.device(), I, yp, O, false,
                                       half_code(x.format()));
    if (b) cudak::bias_add(yp, b->device_read(), N, O);
    return y;
}

Tensor linear_forward_hw(const Tensor& x, HalfTensor& W, const Tensor* b, int O) {
    HalfTensor xh;  // freed at return; inside a graph capture its block stays with the graph
    xh.assign(x, W.format(), true);
    return linear_forward_half(xh, W, b, O);
}

Tensor linear_backward_half(const Tensor& dy, HalfTensor& x, HalfTensor& W, Tensor& dW, Tensor* db) {
    const int I = x.cols(), N = x.rows(), O = dy.cols();
    HalfTensor dyh;
    dyh.assign(dy, x.format(), true);
    const int code = half_code(x.format());
    ops::cuda_detail::gemm_device_half(false, true, I, O, N, x.device(), I, dyh.device(), O, dW.device_write(), I,
                                       true, code);
    if (db) cudak::col_sum_add(db->device_write(), dy.device_read(), N, O);
    Tensor dx = Tensor::device(x.shape());
    ops::cuda_detail::gemm_device_half(false, false, I, N, O, W.device(), I, dyh.device(), O, dx.device_out(), I,
                                       false, code);
    return dx;
}

namespace {

// A host vector of ints copied to a block of the caching allocator. The block
// goes back to the cache when this object dies; kernels that still read it
// are queued before any later reuse (all work runs on the default stream).
class DeviceInts {
public:
    explicit DeviceInts(const std::vector<int>& v) : bytes_(v.size() * sizeof(int)) {
        if (!bytes_) return;
        p_ = ops::cuda_detail::device_alloc(bytes_);
        ops::cuda_detail::copy_to_device(p_, v.data(), bytes_);
    }
    ~DeviceInts() {
        if (p_) ops::cuda_detail::device_free(p_, bytes_);
    }
    DeviceInts(const DeviceInts&) = delete;
    DeviceInts& operator=(const DeviceInts&) = delete;
    const int* get() const { return static_cast<const int*>(p_); }

private:
    void* p_ = nullptr;
    size_t bytes_;
};

void check_ids(const std::vector<int>& ids, int n, const char* what) {
    for (int id : ids)
        if (id < 0 || id >= n) throw std::out_of_range(std::string(what) + ": id " + std::to_string(id));
}

}  // namespace

Tensor embedding_forward(const Tensor& W, const std::vector<int>& ids, std::vector<int> out_shape) {
    const int n = W.rows(), d = W.cols();
    check_ids(ids, n, "Embedding");
    out_shape.push_back(d);
    Tensor y = Tensor::device(out_shape);
    const DeviceInts dids(ids);
    cudak::embedding_forward(y.device_out(), W.device_read(), dids.get(), static_cast<int>(ids.size()), d);
    return y;
}

void embedding_backward(Tensor& dW, const Tensor& dy, const std::vector<int>& ids) {
    const DeviceInts dids(ids);
    const real* g = dy.device_read();
    cudak::embedding_backward(dW.device_write(), g, dids.get(), static_cast<int>(ids.size()), dW.cols());
}

double softmax_ce_forward(const Tensor& logits, const std::vector<int>& targets, Tensor& probs, int counted) {
    const int N = logits.rows(), V = logits.cols();
    for (int t : targets)  // kIgnore (-1) is allowed: that row is skipped
        if (t < -1 || t >= V) throw std::out_of_range("SoftmaxCrossEntropy: id " + std::to_string(t));
    probs = Tensor::device(logits.shape());
    const DeviceInts dt(targets);
    const size_t bytes = static_cast<size_t>(N) * sizeof(double);
    void* rl = ops::cuda_detail::device_alloc(bytes);
    std::vector<double> loss(static_cast<size_t>(N));
    try {
        cudak::softmax_ce_forward(probs.device_out(), static_cast<double*>(rl), logits.device_read(), dt.get(),
                                  N, V);
        ops::cuda_detail::copy_to_host(loss.data(), rl, bytes);
    } catch (...) {
        ops::cuda_detail::device_free(rl, bytes);
        throw;
    }
    ops::cuda_detail::device_free(rl, bytes);
    double s = 0;  // ignored rows hold 0
    for (double l : loss) s += l;
    return counted > 0 ? s / counted : 0.0;
}

Tensor softmax_ce_backward(const Tensor& probs, const std::vector<int>& targets, int counted) {
    Tensor g = Tensor::device(probs.shape());
    const DeviceInts dt(targets);
    cudak::softmax_ce_backward(g.device_out(), probs.device_read(), dt.get(), probs.rows(), probs.cols(), counted);
    return g;
}

// --- GPU KV cache -------------------------------------------------------------

namespace {
size_t align8(size_t n) { return (n + 7) / 8 * 8; }
}  // namespace

KvStep::KvStep(const std::vector<real*>& b, const std::vector<int>& sq, const std::vector<int>& sl,
               const std::vector<long long>& ps, const std::vector<int>& id, const std::vector<int>& pid,
               int cap, int C, bool full_rows)
    : nbases_(b.size()), rows_(static_cast<int>(sq.size())), cap_(cap), C_(C), full_rows_(full_rows) {
    const std::vector<unsigned char> host = pack(b, sq, sl, ps, id, pid);
    bytes_ = host.size();
    if (!bytes_) return;
    buf_ = ops::cuda_detail::device_alloc(bytes_);
    ops::cuda_detail::copy_to_device(buf_, host.data(), bytes_);
    const size_t pb = align8(nbases_ * sizeof(real*)), lb = align8(rows_ * sizeof(long long)),
                 ib = align8(rows_ * sizeof(int));
    unsigned char* d = static_cast<unsigned char*>(buf_);
    bases = reinterpret_cast<real* const*>(d);
    pos = reinterpret_cast<const long long*>(d + pb);
    seq = reinterpret_cast<const int*>(d + pb + lb);
    slot = reinterpret_cast<const int*>(d + pb + lb + ib);
    ids = reinterpret_cast<const int*>(d + pb + lb + 2 * ib);
    pos_ids = reinterpret_cast<const int*>(d + pb + lb + 3 * ib);
}

void KvStep::update(const std::vector<real*>& b, const std::vector<int>& sq, const std::vector<int>& sl,
                    const std::vector<long long>& ps, const std::vector<int>& id, const std::vector<int>& pid) {
    if (b.size() != nbases_ || sq.size() != static_cast<size_t>(rows_))
        throw std::logic_error("KvStep::update: a different number of sequences or rows");
    const std::vector<unsigned char> host = pack(b, sq, sl, ps, id, pid);
    if (bytes_) ops::cuda_detail::copy_to_device(buf_, host.data(), bytes_);
}

std::vector<unsigned char> KvStep::pack(const std::vector<real*>& b, const std::vector<int>& sq,
                                        const std::vector<int>& sl, const std::vector<long long>& ps,
                                        const std::vector<int>& id, const std::vector<int>& pid) {
    if (sl.size() != sq.size() || ps.size() != sq.size() || id.size() != sq.size() || pid.size() != sq.size())
        throw std::invalid_argument("KvStep: sizes differ");
    for (int s : sq)
        if (s < 0 || static_cast<size_t>(s) >= b.size()) throw std::out_of_range("KvStep: sequence index");
    int mr = 0;
    for (int x : sl) {
        if (x < 0 || x >= cap_) throw std::out_of_range("KvStep: cache row " + std::to_string(x));
        mr = std::max(mr, x + 1);
    }
    max_rows = full_rows_ ? cap_ : mr;
    if (max_rows > cudak::kv_max_rows())
        throw std::runtime_error("KvStep: " + std::to_string(max_rows) + " cached rows exceed the GPU limit of " +
                                 std::to_string(cudak::kv_max_rows()));
    // One upload: pointers, positions, then the int arrays (seq, slot, ids, pos_ids).
    const size_t pb = align8(b.size() * sizeof(real*)), lb = align8(ps.size() * sizeof(long long)),
                 ib = align8(sq.size() * sizeof(int));
    std::vector<unsigned char> host(pb + lb + 4 * ib, 0);
    if (host.empty()) return host;
    std::memcpy(host.data(), b.data(), b.size() * sizeof(real*));
    std::memcpy(host.data() + pb, ps.data(), ps.size() * sizeof(long long));
    std::memcpy(host.data() + pb + lb, sq.data(), sq.size() * sizeof(int));
    std::memcpy(host.data() + pb + lb + ib, sl.data(), sl.size() * sizeof(int));
    std::memcpy(host.data() + pb + lb + 2 * ib, id.data(), id.size() * sizeof(int));
    std::memcpy(host.data() + pb + lb + 3 * ib, pid.data(), pid.size() * sizeof(int));
    return host;
}

KvStep::~KvStep() {
    if (buf_) ops::cuda_detail::device_free(buf_, bytes_);
}

Tensor embedding_forward_ids(const Tensor& W, const int* ids, int n, std::vector<int> out_shape) {
    const int d = W.cols();
    out_shape.push_back(d);
    Tensor y = Tensor::device(out_shape);
    cudak::embedding_forward(y.device_out(), W.device_read(), ids, n, d);
    return y;
}

std::vector<int> argmax_rows(const Tensor& logits) {
    const int S = logits.rows(), V = logits.cols();
    std::vector<int> best(static_cast<size_t>(S));
    if (!S) return best;
    const size_t bytes = best.size() * sizeof(int);
    void* d = ops::cuda_detail::device_alloc(bytes);
    try {
        cudak::argmax_rows(static_cast<int*>(d), logits.device_read(), S, V);
        ops::cuda_detail::copy_to_host(best.data(), d, bytes);
    } catch (...) {
        ops::cuda_detail::device_free(d, bytes);
        throw;
    }
    ops::cuda_detail::device_free(d, bytes);
    return best;
}

TopKRows top_k_rows(const Tensor& logits, int k, int cap) {
    const int S = logits.rows(), V = logits.cols();
    TopKRows out;
    out.ids.resize(static_cast<size_t>(S));
    out.logits.resize(static_cast<size_t>(S));
    if (!S) return out;
    if (k < 1 || k > V || cap < k) throw std::invalid_argument("top_k_rows: need 1 <= k <= V and cap >= k");
    // One buffer, one copy back: the values, then the ids, then the counts.
    const size_t n = static_cast<size_t>(S) * static_cast<size_t>(cap);
    const size_t bytes = n * sizeof(real) + (n + static_cast<size_t>(S)) * sizeof(int);
    std::vector<unsigned char> host(bytes);
    void* d = ops::cuda_detail::device_alloc(bytes);
    try {
        real* vals = static_cast<real*>(d);
        int* ids = reinterpret_cast<int*>(vals + n);
        cudak::top_k_rows(ids + n, ids, vals, logits.device_read(), S, V, k, cap);
        ops::cuda_detail::copy_to_host(host.data(), d, bytes);
    } catch (...) {
        ops::cuda_detail::device_free(d, bytes);
        throw;
    }
    ops::cuda_detail::device_free(d, bytes);
    const real* vals = reinterpret_cast<const real*>(host.data());
    const int* ids = reinterpret_cast<const int*>(vals + n);
    const int* count = ids + n;
    for (int s = 0; s < S; ++s) {
        const int c = count[s];
        if (c < 0 || c > cap) continue;
        // The kernel collects in no particular order: sort by id.
        std::vector<std::pair<int, real>> row;
        for (int i = 0; i < c; ++i) {
            const size_t at = static_cast<size_t>(s) * cap + static_cast<size_t>(i);
            row.emplace_back(ids[at], vals[at]);
        }
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        auto& oi = out.ids[static_cast<size_t>(s)];
        auto& ov = out.logits[static_cast<size_t>(s)];
        for (const auto& p : row) {
            oi.push_back(p.first);
            ov.push_back(p.second);
        }
    }
    return out;
}

Tensor layernorm_inference(const Tensor& x, const Tensor& gamma, const Tensor& beta, real eps) {
    const int N = x.rows(), C = x.cols();
    Tensor y = Tensor::device(x.shape());
    Tensor xhat = Tensor::device(x.shape());
    Tensor rstd = Tensor::device({N});
    cudak::layernorm_forward(y.device_out(), xhat.device_out(), rstd.device_out(), x.device_read(),
                             gamma.device_read(), beta.device_read(), N, C, eps);
    return y;
}

void kv_drop_first(Tensor& cache, int rows) {
    if (cache.ndim() != 4) throw std::invalid_argument("kv_drop_first: expected [L, 2, cap, C]");
    Tensor moved = Tensor::device(cache.shape());  // a copy: the source and destination rows overlap
    cudak::kv_shift(moved.device_out(), cache.device_read(), cache.dim(0) * 2, cache.dim(2), rows, cache.dim(3));
    cache = std::move(moved);
}

Tensor kv_attention(Tensor& qkv, const KvStep& step, int layer, int NH, bool rope, real theta,
                    const Tensor* qkv_bias) {
    const int N = qkv.rows(), C = qkv.cols() / 3;
    if (N != step.rows()) throw std::invalid_argument("kv_attention: rows differ from the step");
    if (C / NH > cudak::kv_max_head_size())
        throw std::runtime_error("kv_attention: head size " + std::to_string(C / NH) + " above the GPU limit");
    real* q = qkv.device_write();
    cudak::kv_append(q, qkv_bias ? qkv_bias->device_read() : nullptr, step.bases, step.koff(layer),
                     step.voff(layer), step.seq, step.slot, step.pos, N, C, NH, rope, theta);
    std::vector<int> shape = qkv.shape();
    shape.back() = C;
    Tensor out = Tensor::device(shape);
    const real scale = real(1) / std::sqrt(static_cast<real>(C / NH));
    cudak::kv_attend(out.device_out(), q, step.bases, step.koff(layer), step.voff(layer), step.seq, step.slot, N,
                     step.max_rows, C, NH, scale);
    return out;
}

void bias_gelu_(Tensor& y, const Tensor* b) {
    cudak::bias_gelu(y.device_write(), b ? b->device_read() : nullptr, y.rows(), y.cols());
}

Tensor bias_residual_layernorm_(Tensor& y, const Tensor* b, const Tensor& x, const Tensor& gamma,
                                const Tensor& beta, real eps) {
    if (x.size() != y.size() || gamma.size() != static_cast<size_t>(y.cols()))
        throw std::invalid_argument("bias_residual_layernorm_: shapes " + y.shape_str() + ", " + x.shape_str());
    Tensor yn = Tensor::device(y.shape());
    cudak::bias_residual_layernorm(y.device_write(), yn.device_out(), b ? b->device_read() : nullptr,
                                   x.device_read(), gamma.device_read(), beta.device_read(), y.rows(), y.cols(), eps);
    return yn;
}

}  // namespace dev
}  // namespace nn
