#include "gemm.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "nn/precision.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && !defined(NN_REAL_DOUBLE)
#include <immintrin.h>
#define NN_GEMM_AVX2 1
#endif

namespace nn {
namespace gemm {

namespace {

#ifdef NN_GEMM_AVX2
// 6 x 16 tile: 12 accumulator registers of 8 floats, 2 for a row of B and one
// broadcast of A, out of the 16 AVX2 registers (the BLIS Haswell kernel).
constexpr int MR = 6;
constexpr int NR = 16;
#else
// Plain C++ that compilers vectorize with SSE2 or NEON; small enough that the
// 4 x 8 accumulators stay in registers with 16 vector registers.
constexpr int MR = 4;
constexpr int NR = 8;
#endif

// Cache blocking: a KC x NR panel of B (16 KB) stays in L1 while the
// micro-kernel walks down an MC x KC block of A (96 KB) in L2.
constexpr int KC = 256;
constexpr int MC = 96;  // multiple of MR for both kernels
constexpr int NC = 4096;
// Widest C block one task owns: tasks are MC x NT tiles of C. With few rows
// (decoding) the tiles get narrower, down to NR, so that every thread has one.
constexpr int NT = 256;  // multiple of NR for both kernels
// Products with fewer rows skip the packing (few_rows below); the result is
// the same bits either way, so this is only a speed choice.
constexpr int kFewRows = 16;
// Below this M*N*K the threads cost more than they save.
constexpr long long kParallelWork = 1LL << 17;

static_assert(MC % MR == 0 && NT % NR == 0, "block sizes must be multiples of the tile");

#ifdef NN_GEMM_AVX2
void kernel(int kc, const float* A, const float* B, float* C, long long ldc) {
    float* c0 = C;
    float* c1 = C + ldc;
    float* c2 = C + 2 * ldc;
    float* c3 = C + 3 * ldc;
    float* c4 = C + 4 * ldc;
    float* c5 = C + 5 * ldc;
    __m256 c00 = _mm256_loadu_ps(c0), c01 = _mm256_loadu_ps(c0 + 8);
    __m256 c10 = _mm256_loadu_ps(c1), c11 = _mm256_loadu_ps(c1 + 8);
    __m256 c20 = _mm256_loadu_ps(c2), c21 = _mm256_loadu_ps(c2 + 8);
    __m256 c30 = _mm256_loadu_ps(c3), c31 = _mm256_loadu_ps(c3 + 8);
    __m256 c40 = _mm256_loadu_ps(c4), c41 = _mm256_loadu_ps(c4 + 8);
    __m256 c50 = _mm256_loadu_ps(c5), c51 = _mm256_loadu_ps(c5 + 8);
    for (int p = 0; p < kc; ++p) {
        const __m256 b0 = _mm256_loadu_ps(B);
        const __m256 b1 = _mm256_loadu_ps(B + 8);
        __m256 a = _mm256_broadcast_ss(A);
        c00 = _mm256_fmadd_ps(a, b0, c00);
        c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(A + 1);
        c10 = _mm256_fmadd_ps(a, b0, c10);
        c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(A + 2);
        c20 = _mm256_fmadd_ps(a, b0, c20);
        c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(A + 3);
        c30 = _mm256_fmadd_ps(a, b0, c30);
        c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(A + 4);
        c40 = _mm256_fmadd_ps(a, b0, c40);
        c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(A + 5);
        c50 = _mm256_fmadd_ps(a, b0, c50);
        c51 = _mm256_fmadd_ps(a, b1, c51);
        A += MR;
        B += NR;
    }
    _mm256_storeu_ps(c0, c00), _mm256_storeu_ps(c0 + 8, c01);
    _mm256_storeu_ps(c1, c10), _mm256_storeu_ps(c1 + 8, c11);
    _mm256_storeu_ps(c2, c20), _mm256_storeu_ps(c2 + 8, c21);
    _mm256_storeu_ps(c3, c30), _mm256_storeu_ps(c3 + 8, c31);
    _mm256_storeu_ps(c4, c40), _mm256_storeu_ps(c4 + 8, c41);
    _mm256_storeu_ps(c5, c50), _mm256_storeu_ps(c5 + 8, c51);
}
#else
void kernel(int kc, const real* A, const real* B, real* C, long long ldc) {
    real c[MR][NR];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) c[i][j] = C[i * ldc + j];
    for (int p = 0; p < kc; ++p) {
        for (int i = 0; i < MR; ++i) {
            const real a = A[i];
            for (int j = 0; j < NR; ++j) c[i][j] += a * B[j];
        }
        A += MR;
        B += NR;
    }
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) C[i * ldc + j] = c[i][j];
}
#endif

// Operand readers: element i of an operand, converted to real. The packing
// and few-rows code below read every operand through one of these.
struct LdF {
    const real* p;
    real operator[](long long i) const { return p[i]; }
    LdF off(long long k) const { return {p + k}; }
};
struct LdBF {
    const uint16_t* p;
    real operator[](long long i) const { return static_cast<real>(bf16_to_float(p[i])); }
    LdBF off(long long k) const { return {p + k}; }
};
struct LdHF {
    const uint16_t* p;
    real operator[](long long i) const { return static_cast<real>(fp16_to_float(p[i])); }
    LdHF off(long long k) const { return {p + k}; }
};
// One tile; a partial tile at the right or bottom edge goes through a padded copy.
void tile(int kc, const real* A, const real* B, real* C, long long ldc, int mr, int nr) {
    if (mr == MR && nr == NR) {
        kernel(kc, A, B, C, ldc);
        return;
    }
    real t[MR * NR] = {};
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nr; ++j) t[i * NR + j] = C[i * ldc + j];
    kernel(kc, A, B, t, NR);
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nr; ++j) C[i * ldc + j] = t[i * NR + j];
}

// n values src[0], src[stride], ... converted into out. Runs of 16-bit
// values that lie next to each other are converted 8 at a time.
template <class L>
inline void load_run(real* out, L src, long long stride, int n) {
    for (int i = 0; i < n; ++i) out[i] = src[i * stride];
}
#ifdef NN_GEMM_AVX2
inline void load_run(real* out, LdBF src, long long stride, int n) {
    int i = 0;
    if (stride == 1)
        for (; i + 8 <= n; i += 8) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p + i));
            _mm256_storeu_ps(out + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)));
        }
    for (; i < n; ++i) out[i] = src[i * stride];
}
#ifdef NN_F16C
inline void load_run(real* out, LdHF src, long long stride, int n) {
    int i = 0;
    if (stride == 1)
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p + i))));
    for (; i < n; ++i) out[i] = src[i * stride];
}
#endif
#endif

// B[pc.., jc + jp*NR ..] -> panel jp: kc rows of NR values, zero-padded.
template <class L>
void pack_b_panel(real* dst, L B, long long rsb, long long csb, int kc, int nr) {
    if (csb == 1) {
        for (int p = 0; p < kc; ++p) {
            const L src = B.off(p * rsb);
            real* d = dst + p * NR;
            load_run(d, src, 1, nr);
            for (int j = nr; j < NR; ++j) d[j] = 0;
        }
    } else {
        for (int j = 0; j < NR; ++j) {
            if (j < nr) {
                const L src = B.off(j * csb);
                if constexpr (std::is_same<L, LdF>::value) {
                    for (int p = 0; p < kc; ++p) dst[p * NR + j] = src[p * rsb];
                } else {
                    real run[KC];
                    load_run(run, src, rsb, kc);
                    for (int p = 0; p < kc; ++p) dst[p * NR + j] = run[p];
                }
            } else {
                for (int p = 0; p < kc; ++p) dst[p * NR + j] = 0;
            }
        }
    }
}

// A[ic + ip*MR .., pc..] -> panel ip: kc columns of MR values, zero-padded.
template <class L>
void pack_a_panel(real* dst, L A, long long rsa, long long csa, int kc, int mr) {
    if (rsa == 1) {
        for (int p = 0; p < kc; ++p) {
            const L src = A.off(p * csa);
            real* d = dst + p * MR;
            load_run(d, src, 1, mr);
            for (int i = mr; i < MR; ++i) d[i] = 0;
        }
    } else {
        for (int i = 0; i < MR; ++i) {
            if (i < mr) {
                const L src = A.off(i * rsa);
                if constexpr (std::is_same<L, LdF>::value) {
                    for (int p = 0; p < kc; ++p) dst[p * MR + i] = src[p * csa];
                } else {
                    real run[KC];
                    load_run(run, src, csa, kc);
                    for (int p = 0; p < kc; ++p) dst[p * MR + i] = run[p];
                }
            } else {
                for (int p = 0; p < kc; ++p) dst[p * MR + i] = 0;
            }
        }
    }
}

std::vector<real>& b_buffer() {
    thread_local std::vector<real> buf;
    return buf;
}

std::vector<real>& a_buffer() {
    thread_local std::vector<real> buf;
    return buf;
}

// A few rows (decoding: one row per sequence). Packing B would copy the whole
// matrix for a handful of products, so B is read where it is. Every element
// of C is still the same chain c = c + a_p * b_p for p = 0, 1, ..., K-1 as in
// the packed kernel (fused multiply-adds with AVX2), so a row gives the same
// bits as it would in a large product.
#ifdef NN_GEMM_AVX2
inline float fma1(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

// r[q] = element q of each of the 8 rows: an 8 x 8 transpose.
inline void transpose8(__m256 r[8]) {
    const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20);
    r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20);
    r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    r[4] = _mm256_permute2f128_ps(u0, u4, 0x31);
    r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[6] = _mm256_permute2f128_ps(u2, u6, 0x31);
    r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

// Columns j0 .. j0+7 of row i of C.
void few_rows_block8(int K, const float* Ai, long long csa, const float* B, long long rsb, long long csb, float* c,
                     int j0) {
    __m256 acc = _mm256_loadu_ps(c + j0);
    if (csb == 1) {
        const float* b = B + j0;
        for (int p = 0; p < K; ++p) acc = _mm256_fmadd_ps(_mm256_set1_ps(Ai[p * csa]), _mm256_loadu_ps(b + p * rsb), acc);
    } else if (rsb == 1) {
        const float* b = B + j0 * csb;
        int p = 0;
        for (; p + 8 <= K; p += 8) {
            __m256 r[8];
            for (int q = 0; q < 8; ++q) r[q] = _mm256_loadu_ps(b + q * csb + p);
            transpose8(r);
            for (int q = 0; q < 8; ++q) acc = _mm256_fmadd_ps(_mm256_set1_ps(Ai[(p + q) * csa]), r[q], acc);
        }
        for (; p < K; ++p) {
            const __m256 v = _mm256_setr_ps(b[p], b[csb + p], b[2 * csb + p], b[3 * csb + p], b[4 * csb + p],
                                            b[5 * csb + p], b[6 * csb + p], b[7 * csb + p]);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(Ai[p * csa]), v, acc);
        }
    } else {
        for (int p = 0; p < K; ++p) {
            const float* b = B + p * rsb + j0 * csb;
            const __m256 v = _mm256_setr_ps(b[0], b[csb], b[2 * csb], b[3 * csb], b[4 * csb], b[5 * csb], b[6 * csb],
                                            b[7 * csb]);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(Ai[p * csa]), v, acc);
        }
    }
    _mm256_storeu_ps(c + j0, acc);
}
#endif

void few_rows(int M, int N, int K, const real* A, long long rsa, long long csa, const real* B, long long rsb,
              long long csb, real* C, long long ldc, bool par) {
    (void)par;
    constexpr int W = 64;  // columns per task
    const int tasks = (N + W - 1) / W;
#pragma omp parallel for schedule(static) if (par)
    for (int t = 0; t < tasks; ++t) {
        const int j0 = t * W, j1 = std::min(N, j0 + W);
        for (int i = 0; i < M; ++i) {
            const real* Ai = A + i * rsa;
            real* c = C + i * ldc;
            int j = j0;
#ifdef NN_GEMM_AVX2
            for (; j + 8 <= j1; j += 8) few_rows_block8(K, Ai, csa, B, rsb, csb, c, j);
            for (; j < j1; ++j) {
                float s = c[j];
                for (int p = 0; p < K; ++p) s = fma1(Ai[p * csa], B[p * rsb + j * csb], s);
                c[j] = s;
            }
#else
            // 8 columns at a time: 8 independent chains, each in the order p = 0, 1, ...
            for (; j + 8 <= j1; j += 8) {
                real acc[8];
                for (int q = 0; q < 8; ++q) acc[q] = c[j + q];
                for (int p = 0; p < K; ++p) {
                    const real a = Ai[p * csa];
                    const real* b = B + p * rsb + j * csb;
                    for (int q = 0; q < 8; ++q) acc[q] += a * b[q * csb];
                }
                for (int q = 0; q < 8; ++q) c[j + q] = acc[q];
            }
            for (; j < j1; ++j) {
                real s = c[j];
                for (int p = 0; p < K; ++p) s += Ai[p * csa] * B[p * rsb + j * csb];
                c[j] = s;
            }
#endif
        }
    }
}

// Few rows with converted operands: A (M x K, small) and each task's block of
// B columns are converted into float scratch first, then multiplied by the
// float code above, which gives the same chains, so the same bits.
template <class LA, class LB>
void few_rows_conv(int M, int N, int K, LA A, long long rsa, long long csa, LB B, long long rsb, long long csb,
                   real* C, long long ldc, bool par) {
    (void)par;
    std::vector<real> a(static_cast<size_t>(M) * K);
    for (int i = 0; i < M; ++i)
        for (int p = 0; p < K; ++p) a[static_cast<size_t>(i) * K + p] = A[i * rsa + p * csa];
    constexpr int W = 64;  // columns per task, as in few_rows
    const int tasks = (N + W - 1) / W;
#pragma omp parallel for schedule(static) if (par)
    for (int t = 0; t < tasks; ++t) {
        const int j0 = t * W, w = std::min(N, j0 + W) - j0;
        std::vector<real>& b = b_buffer();
        b.resize(static_cast<size_t>(K) * w);
        // Converted in the order B lies in memory (8 at a time when it is
        // contiguous), and kept in that orientation.
        if (rsb == 1) {  // column j of B is contiguous (W in y = x W^T)
            for (int j = 0; j < w; ++j) load_run(b.data() + static_cast<size_t>(j) * K, B.off((j0 + j) * csb), 1, K);
            few_rows(M, w, K, a.data(), K, 1, b.data(), 1, K, C + j0, ldc, false);
        } else {
            for (int p = 0; p < K; ++p) load_run(b.data() + static_cast<size_t>(p) * w, B.off(p * rsb + j0 * csb), csb, w);
            few_rows(M, w, K, a.data(), K, 1, b.data(), w, 1, C + j0, ldc, false);
        }
    }
}

template <class LA, class LB>
void gemm_t(int M, int N, int K, LA A, long long rsa, long long csa, LB B, long long rsb, long long csb, real* C,
            long long ldc);

}  // namespace

const char* kernel_name() {
#ifdef NN_GEMM_AVX2
    return "AVX2+FMA 6x16";
#elif defined(NN_REAL_DOUBLE)
    return "generic 4x8 (double)";
#else
    return "generic 4x8";
#endif
}

void gemm(int M, int N, int K, const real* A, long long rsa, long long csa, const real* B, long long rsb,
          long long csb, real* C, long long ldc) {
    gemm_t(M, N, K, LdF{A}, rsa, csa, LdF{B}, rsb, csb, C, ldc);
}

namespace {

template <class LA>
void gemm_b(int M, int N, int K, LA A, long long rsa, long long csa, const void* B, Elem eb, long long rsb,
            long long csb, real* C, long long ldc) {
    switch (eb) {
        case Elem::f32: return gemm_t(M, N, K, A, rsa, csa, LdF{static_cast<const real*>(B)}, rsb, csb, C, ldc);
        case Elem::bf16: return gemm_t(M, N, K, A, rsa, csa, LdBF{static_cast<const uint16_t*>(B)}, rsb, csb, C, ldc);
        case Elem::fp16: return gemm_t(M, N, K, A, rsa, csa, LdHF{static_cast<const uint16_t*>(B)}, rsb, csb, C, ldc);
    }
    throw std::invalid_argument("gemm_ex: unknown operand format");
}

template <class LA, class LB>
void gemm_t(int M, int N, int K, LA A, long long rsa, long long csa, LB B, long long rsb, long long csb, real* C,
            long long ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool par = static_cast<long long>(M) * N * K >= kParallelWork;
    (void)par;
    if (M < kFewRows) {
        if constexpr (std::is_same<LA, LdF>::value && std::is_same<LB, LdF>::value)
            few_rows(M, N, K, A.p, rsa, csa, B.p, rsb, csb, C, ldc, par);
        else
            few_rows_conv(M, N, K, A, rsa, csa, B, rsb, csb, C, ldc, par);
        return;
    }
    std::vector<real>& bp = b_buffer();
    for (int jc = 0; jc < N; jc += NC) {
        const int nc = std::min(NC, N - jc);
        const int npanels = (nc + NR - 1) / NR;
        // The K blocks are added in order, so each element of C sees the same
        // sequence of additions whatever the threads do.
        for (int pc = 0; pc < K; pc += KC) {
            const int kc = std::min(KC, K - pc);
            bp.resize(static_cast<size_t>(npanels) * kc * NR);
            real* bpd = bp.data();
            const LB Bblock = B.off(pc * rsb + jc * csb);
#pragma omp parallel for schedule(static) if (par)
            for (int jp = 0; jp < npanels; ++jp)
                pack_b_panel(bpd + static_cast<size_t>(jp) * kc * NR, Bblock.off(static_cast<long long>(jp) * NR * csb),
                             rsb, csb, kc, std::min(NR, nc - jp * NR));

            const int mtiles = (M + MC - 1) / MC;
            int nt = NT;
#ifdef _OPENMP
            while (nt > NR && static_cast<long long>(mtiles) * ((nc + nt - 1) / nt) < 2LL * omp_get_max_threads())
                nt /= 2;
#endif
            const int ntiles = (nc + nt - 1) / nt;
            const LA Ablock = A.off(pc * csa);
#pragma omp parallel for schedule(dynamic) if (par)
            for (int t = 0; t < mtiles * ntiles; ++t) {
                const int ic = (t / ntiles) * MC;
                const int jt = (t % ntiles) * nt;
                const int mc = std::min(MC, M - ic);
                const int mpanels = (mc + MR - 1) / MR;
                std::vector<real>& ap = a_buffer();
                ap.resize(static_cast<size_t>(mpanels) * kc * MR);
                for (int ip = 0; ip < mpanels; ++ip)
                    pack_a_panel(ap.data() + static_cast<size_t>(ip) * kc * MR,
                                 Ablock.off(static_cast<long long>(ic + ip * MR) * rsa), rsa, csa, kc,
                                 std::min(MR, mc - ip * MR));
                const int jend = std::min(jt + nt, nc);
                for (int jr = jt; jr < jend; jr += NR) {
                    const real* bpanel = bpd + static_cast<size_t>(jr / NR) * kc * NR;
                    for (int ir = 0; ir < mc; ir += MR) {
                        tile(kc, ap.data() + static_cast<size_t>(ir / MR) * kc * MR, bpanel,
                             C + static_cast<long long>(ic + ir) * ldc + jc + jr, ldc, std::min(MR, mc - ir),
                             std::min(NR, nc - jr));
                    }
                }
            }
        }
    }
}

}  // namespace

void gemm_ex(int M, int N, int K, const void* A, Elem ea, long long rsa, long long csa, const void* B, Elem eb,
             long long rsb, long long csb, real* C, long long ldc) {
    switch (ea) {
        case Elem::f32: return gemm_b(M, N, K, LdF{static_cast<const real*>(A)}, rsa, csa, B, eb, rsb, csb, C, ldc);
        case Elem::bf16: return gemm_b(M, N, K, LdBF{static_cast<const uint16_t*>(A)}, rsa, csa, B, eb, rsb, csb, C, ldc);
        case Elem::fp16: return gemm_b(M, N, K, LdHF{static_cast<const uint16_t*>(A)}, rsa, csa, B, eb, rsb, csb, C, ldc);
    }
    throw std::invalid_argument("gemm_ex: unknown operand format");
}

}  // namespace gemm
}  // namespace nn
