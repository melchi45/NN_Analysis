// Mixed precision: 16-bit storage for the matrix products of Linear layers.
//
// With set_matmul_precision(bf16) or (fp16), a Linear layer rounds its input
// and its weights to the 16-bit format before the product, keeps the rounded
// input (half the memory of a float copy) for backward, and rounds the
// incoming gradient before the two backward products. Every product still
// accumulates in float, and the weights, their gradients and the optimizer
// state stay float ("master weights"), as in Micikevicius et al. (2018).
//
//   bf16: 8 exponent bits like float, 7 stored mantissa bits; the same range
//         as float, about 3 significant decimal digits.
//   fp16: 5 exponent bits, 10 mantissa bits; largest value 65504, smallest
//         normal 2^-14, subnormals down to 2^-24. Small gradients underflow
//         to 0, so training scales the loss (LossScaler in nn/optim.h).
//
// Rounding is to nearest, ties to even, in software on the CPU and with the
// CUDA intrinsics on the GPU, which give the same bits for every finite value
// and infinity. With real = double (gradient-check builds), values pass through
// float first.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "nn/tensor.h"

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#endif

namespace nn {

enum class Precision { fp32, bf16, fp16 };

const char* precision_name(Precision p);           // "fp32", "bf16", "fp16"
Precision parse_precision(const std::string& s);   // throws std::invalid_argument

// One value (inline: the CPU matrix products convert while they pack their
// operands). fp16 uses the F16C instructions where the build targets them
// (every AVX2 CPU has them), which round the same way.
inline uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);  // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest, ties to even (overflow gives infinity)
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_float(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// The portable fp16 conversions (always compiled; the tests compare them
// with the F16C ones).
uint16_t float_to_fp16_soft(float f);
float fp16_to_float_soft(uint16_t h);

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#define NN_F16C 1
inline uint16_t float_to_fp16(float f) {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0));  // 0: to nearest even
}
inline float fp16_to_float(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
#else
inline uint16_t float_to_fp16(float f) { return float_to_fp16_soft(f); }
inline float fp16_to_float(uint16_t h) { return fp16_to_float_soft(h); }
#endif

// Arrays (p is bf16 or fp16), in parallel for large n.
void to_half(uint16_t* dst, const real* src, size_t n, Precision p);
void from_half(real* dst, const uint16_t* src, size_t n, Precision p);
// x = the nearest value of format p, in place (x stays a float array).
void round_to(real* x, size_t n, Precision p);

// Format of the Linear layers' matrix products, for the whole program.
// Default fp32 (no rounding); the environment variable NN_PRECISION sets the
// start value.
void set_matmul_precision(Precision p);
Precision matmul_precision();

// A tensor stored as 16-bit values, on the host or (CUDA builds) on the GPU.
// Linear keeps its input and its weights in this form between forward and
// backward. Not copyable: it is a cache that belongs to one layer.
class HalfTensor {
public:
    HalfTensor() = default;
    ~HalfTensor();
    HalfTensor(const HalfTensor&) = delete;
    HalfTensor& operator=(const HalfTensor&) = delete;

    // Rounds src to format p (bf16 or fp16). on_device: convert and keep the
    // result on the GPU (src is uploaded first if it has no GPU copy);
    // otherwise on the host (src is downloaded first if needed).
    void assign(const Tensor& src, Precision p, bool on_device);
    void clear();

    const std::vector<int>& shape() const { return shape_; }
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    int cols() const { return shape_.empty() ? 0 : shape_.back(); }
    int rows() const { return cols() ? static_cast<int>(n_ / cols()) : 0; }
    Precision format() const { return fmt_; }
    bool on_device() const { return dev_ != nullptr; }

    // The rounded values as a host float tensor (downloads from the GPU if
    // that is where they are).
    Tensor expand() const;
    // Host copy of the 16-bit values; downloads a GPU copy first.
    const uint16_t* host();
    // GPU copy of the 16-bit values; uploads a host copy first.
    const void* device();

private:
    void free_device();

    std::vector<int> shape_;
    size_t n_ = 0;
    Precision fmt_ = Precision::bf16;
    std::vector<uint16_t, detail::PoolAllocator<uint16_t>> host_;  // empty while the values are on the GPU
    void* dev_ = nullptr;
};

}  // namespace nn
