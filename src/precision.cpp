#include "nn/precision.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(__AVX2__) && !defined(NN_REAL_DOUBLE)
#include <immintrin.h>
#endif

#ifdef NN_USE_CUDA
#include "cuda_kernels.h"
#include "ops_cuda.h"
#endif

namespace nn {

const char* precision_name(Precision p) {
    switch (p) {
        case Precision::bf16: return "bf16";
        case Precision::fp16: return "fp16";
        default: return "fp32";
    }
}

Precision parse_precision(const std::string& s) {
    if (s == "fp32" || s == "f32" || s == "float") return Precision::fp32;
    if (s == "bf16") return Precision::bf16;
    if (s == "fp16" || s == "f16" || s == "half") return Precision::fp16;
    throw std::invalid_argument("precision must be fp32, bf16 or fp16, not '" + s + "'");
}

namespace {
inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

uint16_t float_to_fp16_soft(float f) {
    const uint32_t u = bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);   // NaN
    if (a >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);  // >= 65520: infinity
    if (a < 0x38800000u) {
        // Below 2^-14: a subnormal (or zero) in steps of 2^-24. Adding 0.5,
        // whose float spacing is 2^-24, rounds |f| to that step (ties to even)
        // in the float addition itself; the low bits are the fp16 mantissa.
        const float t = from_bits(a) + 0.5f;
        return static_cast<uint16_t>(sign | (bits(t) - 0x3f000000u));
    }
    // Normal: rebias the exponent (127 -> 15) and round off 13 mantissa bits.
    const uint32_t r = a - 0x38000000u + 0xfffu + ((a >> 13) & 1u);
    return static_cast<uint16_t>(sign | (r >> 13));
}

float fp16_to_float_soft(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    if (e == 0) {
        const float v = static_cast<float>(m) * (1.0f / 16777216.0f);  // exact: m * 2^-24
        return sign ? -v : v;
    }
    if (e == 31) return from_bits(sign | 0x7f800000u | (m << 13));
    return from_bits(sign | ((e + 112u) << 23) | (m << 13));
}

namespace {
constexpr long long kParallel = 1LL << 16;

#if defined(__AVX2__) && defined(NN_F16C) && !defined(NN_REAL_DOUBLE)
#define NN_PREC_AVX2 1
// 8 values at a time, the same rounding as float_to_bf16.
inline __m128i bf16x8(const float* src) {
    const __m256i u = _mm256_castps_si256(_mm256_loadu_ps(src));
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i r = _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb));
    const __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff)),
                                           _mm256_set1_epi32(0x7f800000));
    const __m256i q = _mm256_or_si256(u, _mm256_set1_epi32(0x00400000));
    const __m256i h = _mm256_srli_epi32(_mm256_blendv_epi8(r, q, nan), 16);
    const __m256i packed = _mm256_packus_epi32(h, h);  // per 128-bit lane: h0..h3 h0..h3 | h4..h7 h4..h7
    return _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0)));
}
#endif
}  // namespace

void to_half(uint16_t* dst, const real* src, size_t n, Precision p) {
    if (p != Precision::bf16 && p != Precision::fp16) throw std::invalid_argument("to_half: format must be bf16 or fp16");
    const long long N = static_cast<long long>(n), blocks = N / 8;
#pragma omp parallel for schedule(static) if (N >= kParallel)
    for (long long k = 0; k < blocks; ++k) {
        const long long i = k * 8;
#ifdef NN_PREC_AVX2
        const __m128i h = p == Precision::bf16 ? bf16x8(src + i) : _mm256_cvtps_ph(_mm256_loadu_ps(src + i), 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
#else
        for (long long j = i; j < i + 8; ++j)
            dst[j] = p == Precision::bf16 ? float_to_bf16(static_cast<float>(src[j]))
                                          : float_to_fp16(static_cast<float>(src[j]));
#endif
    }
    for (long long j = blocks * 8; j < N; ++j)
        dst[j] = p == Precision::bf16 ? float_to_bf16(static_cast<float>(src[j])) : float_to_fp16(static_cast<float>(src[j]));
}

void from_half(real* dst, const uint16_t* src, size_t n, Precision p) {
    if (p != Precision::bf16 && p != Precision::fp16)
        throw std::invalid_argument("from_half: format must be bf16 or fp16");
    const long long N = static_cast<long long>(n), blocks = N / 8;
#pragma omp parallel for schedule(static) if (N >= kParallel)
    for (long long k = 0; k < blocks; ++k) {
        const long long i = k * 8;
#ifdef NN_PREC_AVX2
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256 f = p == Precision::bf16 ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16))
                                              : _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, f);
#else
        for (long long j = i; j < i + 8; ++j)
            dst[j] = static_cast<real>(p == Precision::bf16 ? bf16_to_float(src[j]) : fp16_to_float(src[j]));
#endif
    }
    for (long long j = blocks * 8; j < N; ++j)
        dst[j] = static_cast<real>(p == Precision::bf16 ? bf16_to_float(src[j]) : fp16_to_float(src[j]));
}

void round_to(real* x, size_t n, Precision p) {
    const long long N = static_cast<long long>(n);
    if (p == Precision::bf16) {
#pragma omp parallel for schedule(static) if (N >= kParallel)
        for (long long i = 0; i < N; ++i) x[i] = static_cast<real>(bf16_to_float(float_to_bf16(static_cast<float>(x[i]))));
    } else if (p == Precision::fp16) {
#pragma omp parallel for schedule(static) if (N >= kParallel)
        for (long long i = 0; i < N; ++i) x[i] = static_cast<real>(fp16_to_float(float_to_fp16(static_cast<float>(x[i]))));
    }
}

namespace {
std::atomic<int>& precision_setting() {
    static std::atomic<int> p([] {
        const char* e = std::getenv("NN_PRECISION");
        return static_cast<int>(e && *e ? parse_precision(e) : Precision::fp32);
    }());
    return p;
}
}  // namespace

void set_matmul_precision(Precision p) { precision_setting().store(static_cast<int>(p)); }
Precision matmul_precision() { return static_cast<Precision>(precision_setting().load()); }

// --- HalfTensor ----------------------------------------------------------

HalfTensor::~HalfTensor() { free_device(); }

void HalfTensor::free_device() {
#ifdef NN_USE_CUDA
    if (dev_) ops::cuda_detail::device_free(dev_, n_ * sizeof(uint16_t));
#endif
    dev_ = nullptr;
}

void HalfTensor::clear() {
    free_device();
    decltype(host_)().swap(host_);
    shape_.clear();
    n_ = 0;
}

void HalfTensor::assign(const Tensor& src, Precision p, bool on_device) {
    if (p == Precision::fp32) throw std::invalid_argument("HalfTensor: format must be bf16 or fp16");
    const size_t n = src.size();
    if (n != n_ || on_device != (dev_ != nullptr)) clear();
    shape_ = src.shape();
    n_ = n;
    fmt_ = p;
    if (on_device) {
#if defined(NN_USE_CUDA) && !defined(NN_REAL_DOUBLE)
        if (!dev_ && n_) dev_ = ops::cuda_detail::device_alloc(n_ * sizeof(uint16_t));
        cudak::to_half(static_cast<uint16_t*>(dev_), src.device_read(), n_, p == Precision::bf16 ? 1 : 2);
#else
        throw std::runtime_error("HalfTensor: no GPU in this build");
#endif
    } else {
        if (host_.size() != n_) {
            decltype(host_) fresh(n_);
            host_.swap(fresh);
        }
        to_half(host_.data(), src.data(), n_, p);
    }
}

Tensor HalfTensor::expand() const {
    Tensor t(shape_);
    if (dev_ && host_.size() != n_) {
#ifdef NN_USE_CUDA
        std::vector<uint16_t> tmp(n_);
        ops::cuda_detail::copy_to_host(tmp.data(), dev_, n_ * sizeof(uint16_t));
        from_half(t.data(), tmp.data(), n_, fmt_);
#endif
    } else {
        from_half(t.data(), host_.data(), n_, fmt_);
    }
    return t;
}

const uint16_t* HalfTensor::host() {
    if (host_.size() != n_) {
        decltype(host_) fresh(n_);
        host_.swap(fresh);
#ifdef NN_USE_CUDA
        if (dev_) ops::cuda_detail::copy_to_host(host_.data(), dev_, n_ * sizeof(uint16_t));
#endif
    }
    return host_.data();
}

const void* HalfTensor::device() {
#ifdef NN_USE_CUDA
    if (!dev_ && n_) {
        dev_ = ops::cuda_detail::device_alloc(n_ * sizeof(uint16_t));
        ops::cuda_detail::copy_to_device(dev_, host_.data(), n_ * sizeof(uint16_t));
    }
    return dev_;
#else
    throw std::runtime_error("HalfTensor: no GPU in this build");
#endif
}

}  // namespace nn
