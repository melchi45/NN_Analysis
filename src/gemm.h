// Cache-blocked matrix multiplication for the CPU path (internal header).
//
//   C[M x N] += A[M x K] * B[K x N]
//
// A and B are read through strides, so one routine serves all three products
// of a linear layer without transposing anything first:
//   element (i, p) of A is A[i * rsa + p * csa], element (p, j) of B is
//   B[p * rsb + j * csb]; C is row-major with leading dimension ldc.
//
// The layout follows Goto and van de Geijn (2008) and BLIS: B is packed into
// K-by-NR panels and A into MR-by-K panels that stay in cache, and a small
// register-blocked micro-kernel multiplies one MR x NR tile at a time. Every
// element of C is summed in the same order whatever the number of threads, so
// results are reproducible run to run.
#pragma once

#include "nn/tensor.h"

namespace nn {
namespace gemm {

void gemm(int M, int N, int K, const real* A, long long rsa, long long csa, const real* B, long long rsb,
          long long csb, real* C, long long ldc);

// Mixed precision (nn/precision.h): the same product with operands stored in
// 16 bits.
// The values are converted while the panels are packed, so the micro-kernel
// and the order of the sums are the same as in gemm(): the result is the
// float product of the converted values, bit for bit.
enum class Elem { f32, bf16, fp16 };
// f32 operands are const real*, bf16 / fp16 operands const uint16_t*.
void gemm_ex(int M, int N, int K, const void* A, Elem ea, long long rsa, long long csa, const void* B, Elem eb,
             long long rsb, long long csb, real* C, long long ldc);

// Name of the micro-kernel in use, for nn_bench and backend_info().
const char* kernel_name();

}  // namespace gemm
}  // namespace nn
