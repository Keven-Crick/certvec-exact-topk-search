// certvec: dense kernels (blocked inner products, symmetric eigensolver, INT8 x INT16 dot).
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "base.hpp"

namespace cv {

// ---- FP32 matrix product: out[i * ldo + j] = <A_i, B_j> ----------------------------------------------------------------
// A tile keeps NA x NB sums, NA values of A and one of B in registers; the full tile uses all that the machine has. between() is called
// after every tile, so that the caller can fetch what comes next while the CPU multiplies.
#if CV_AVX2
inline constexpr int TILE_A = 3, TILE_B = 4;   // 16 vector registers
#else
inline constexpr int TILE_A = 4, TILE_B = 6;   // 32 vector registers
#endif
template <int NA, int NB> inline void ip_tile(const float* const* a, const float* const* b, int D, float* out, size_t ldo) {
  int d = 0;
#if CV_AVX2
  __m256 s[NA][NB], x[NA];
  repeat<NA>([&](auto i) CV_FLAT { repeat<NB>([&](auto j) CV_FLAT { s[i][j] = _mm256_setzero_ps(); }); });
  for (; d + 8 <= D; d += 8) {
    repeat<NA>([&](auto i) CV_FLAT { x[i] = _mm256_loadu_ps(a[i] + d); });
    repeat<NB>([&](auto j) CV_FLAT { const __m256 y = _mm256_loadu_ps(b[j] + d); repeat<NA>([&](auto i) CV_FLAT { s[i][j] = _mm256_fmadd_ps(x[i], y, s[i][j]); }); CV_STEP; });
  }
#else
  float32x4_t s[NA][NB], x[NA];
  repeat<NA>([&](auto i) CV_FLAT { repeat<NB>([&](auto j) CV_FLAT { s[i][j] = vdupq_n_f32(0); }); });
  for (; d + 4 <= D; d += 4) {
    repeat<NA>([&](auto i) CV_FLAT { x[i] = vld1q_f32(a[i] + d); });
    repeat<NB>([&](auto j) CV_FLAT { const float32x4_t y = vld1q_f32(b[j] + d); repeat<NA>([&](auto i) CV_FLAT { s[i][j] = vfmaq_f32(s[i][j], x[i], y); }); CV_STEP; });
  }
#endif
  repeat<NA>([&](auto i) CV_FLAT { repeat<NB>([&](auto j) CV_FLAT {
#if CV_AVX2
    float r = hsum(s[i][j]);
#else
    float r = vaddvq_f32(s[i][j]);
#endif
    for (int e = d; e < D; ++e) r += a[i][e] * b[j][e];
    out[size_t(i) * ldo + size_t(j)] = r;
  }); });
}
template <int NA, class F = Nothing> inline void ip_row(const float* const* a, const float* B, int nb, int D, float* out, size_t ldo, F between = {}) {
  int j = 0; const float* b[TILE_B];
  for (; j + TILE_B <= nb; j += TILE_B) { for (int k = 0; k < TILE_B; ++k) b[k] = B + size_t(j + k) * D; ip_tile<NA, TILE_B>(a, b, D, out + j, ldo); between(); }
  for (; j < nb; ++j) { b[0] = B + size_t(j) * D; ip_tile<NA, 1>(a, b, D, out + j, ldo); between(); }
}
// all inner products of a small block that fits the L2 cache
template <class F = Nothing> inline void ip_block(const float* A, int na, const float* B, int nb, int D, float* out, size_t ldo, F between = {}) {
  int i = 0; const float* a[TILE_A];
  for (; i + TILE_A <= na; i += TILE_A) { for (int k = 0; k < TILE_A; ++k) a[k] = A + size_t(i + k) * D; ip_row<TILE_A>(a, B, nb, D, out + i * ldo, ldo, between); }
  for (; i < na; ++i) { a[0] = A + size_t(i) * D; ip_row<1>(a, B, nb, D, out + i * ldo, ldo, between); }
}

// <a, b> in FP64
inline double dot_dd(const double* a, const double* b, int n) {
#if CV_AVX2
  __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0; int i = 0;
  for (; i + 16 <= n; i += 16) { s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0); s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
    s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8), s2); s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), s3); }
  double r = hsum(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
#else
  float64x2_t s[8];
  repeat<8>([&](auto k) CV_FLAT { s[k] = vdupq_n_f64(0); });
  int i = 0;
  for (; i + 16 <= n; i += 16) repeat<8>([&](auto k) CV_FLAT { s[k] = vfmaq_f64(s[k], vld1q_f64(a + i + 2 * k), vld1q_f64(b + i + 2 * k)); });
  double r = 0; for (auto& x : s) r += vaddvq_f64(x);
#endif
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}
// <w, q> with w FP32 rows and q FP64
inline double dot_fd(const float* w, const double* q, int n) {
#if CV_AVX2
  __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0; int i = 0;
  for (; i + 16 <= n; i += 16) { s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + i)), _mm256_loadu_pd(q + i), s0); s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + i + 4)), _mm256_loadu_pd(q + i + 4), s1);
    s2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + i + 8)), _mm256_loadu_pd(q + i + 8), s2); s3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + i + 12)), _mm256_loadu_pd(q + i + 12), s3); }
  double r = hsum(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
#else
  float64x2_t s[8];
  repeat<8>([&](auto k) CV_FLAT { s[k] = vdupq_n_f64(0); });
  int i = 0;
  for (; i + 16 <= n; i += 16) repeat<4>([&](auto k) CV_FLAT {
    const float32x4_t x = vld1q_f32(w + i + 4 * k);
    s[2 * k] = vfmaq_f64(s[2 * k], vcvt_f64_f32(vget_low_f32(x)), vld1q_f64(q + i + 4 * k));
    s[2 * k + 1] = vfmaq_f64(s[2 * k + 1], vcvt_high_f64_f32(x), vld1q_f64(q + i + 4 * k + 2));
    CV_STEP;
  });
  double r = 0; for (auto& x : s) r += vaddvq_f64(x);
#endif
  for (; i < n; ++i) r += double(w[i]) * q[i];
  return r;
}

// ---- FP64 product: out[i][r] += <W_r, q_i> for R rows of FP32 numbers and n vectors q_i --------------------------------------
// Blocks of FD_PART coordinates keep 16 vectors in the L1 cache. For D = 4096 a sum has fewer roundings than in dot_fd: at most 128 in
// its register, 3 at the end of a block and one per block.
#if CV_AVX2
inline constexpr int FD_ROWS = 3, FD_PART = 128;   // 16 vector registers
#else
inline constexpr int FD_ROWS = 4, FD_PART = 256;   // 32 vector registers
#endif
template <int R> inline void fd_tile(const float* W, size_t D, const double* const* q, size_t d0, size_t d1, double* const* out, size_t r0) {
  constexpr int Q = 4;
  size_t d = d0;
#if CV_AVX2
  __m256d s[R][Q];
  repeat<R>([&](auto r) CV_FLAT { repeat<Q>([&](auto i) CV_FLAT { s[r][i] = _mm256_setzero_pd(); }); });
  for (; d + 4 <= d1; d += 4) repeat<R>([&](auto r) CV_FLAT {
    const __m256d w = _mm256_cvtps_pd(_mm_loadu_ps(W + size_t(r) * D + d));
    repeat<Q>([&](auto i) CV_FLAT { s[r][i] = _mm256_fmadd_pd(w, _mm256_loadu_pd(q[i] + d), s[r][i]); });
    CV_STEP;
  });
  const auto total = [](__m256d v) { return hsum(v); };
#else
  float64x2_t s[R][Q];
  repeat<R>([&](auto r) CV_FLAT { repeat<Q>([&](auto i) CV_FLAT { s[r][i] = vdupq_n_f64(0); }); });
  for (; d + 2 <= d1; d += 2) {
    float64x2_t x[Q];
    repeat<Q>([&](auto i) CV_FLAT { x[i] = vld1q_f64(q[i] + d); });
    repeat<R>([&](auto r) CV_FLAT { const float64x2_t w = vcvt_f64_f32(vld1_f32(W + size_t(r) * D + d)); repeat<Q>([&](auto i) CV_FLAT { s[r][i] = vfmaq_f64(s[r][i], w, x[i]); }); CV_STEP; });
  }
  const auto total = [](float64x2_t v) { return vaddvq_f64(v); };
#endif
  repeat<R>([&](auto r) CV_FLAT { repeat<Q>([&](auto i) CV_FLAT {
    double t = total(s[r][i]);
    for (size_t e = d; e < d1; ++e) t += double(W[size_t(r) * D + e]) * q[i][e];
    out[i][r0 + size_t(r)] += t;
  }); });
}
inline void product_fd(const float* W, int R, int D, const double* const* q, int n, double* const* out) {
  const int m = n / 4 * 4;
  for (int i = m; i < n; ++i) for (int r = 0; r < R; ++r) out[i][r] += dot_fd(W + size_t(r) * size_t(D), q[i], D);
  for (int d = 0; d < D && m; d += FD_PART) {
    const size_t a = size_t(d), b = size_t(std::min(D, d + FD_PART));
    int r = 0;
    for (; r + FD_ROWS <= R; r += FD_ROWS) for (int i = 0; i < m; i += 4) fd_tile<FD_ROWS>(W + size_t(r) * size_t(D), size_t(D), q + i, a, b, out + i, size_t(r));
    for (; r < R; ++r) for (int i = 0; i < m; i += 4) fd_tile<1>(W + size_t(r) * size_t(D), size_t(D), q + i, a, b, out + i, size_t(r));
  }
}

// ---- symmetric eigenproblem: Householder tridiagonalisation + implicit QL. A (n x n, destroyed) -> rows of V are
// eigenvectors, w descending. Accuracy only affects speed of the search, never its correctness.
inline void eigh(std::vector<double>& A, int n, std::vector<double>& w, std::vector<double>& V, int threads) {
  std::vector<double> d(n), e(n, 0.0), beta(n, 0.0), p(n), Hv(size_t(n) * n, 0.0);
  auto axpy = [](double a, const double* x, double* y, int m) { for (int i = 0; i < m; ++i) y[i] += a * x[i]; };
  for (int k = 0; k + 2 < n; ++k) {
    double* v = &Hv[size_t(k) * n]; double nn = 0; for (int i = k + 1; i < n; ++i) { v[i] = A[size_t(k) * n + i]; nn += v[i] * v[i]; }
    double al = std::sqrt(nn); if (al == 0) { e[k] = 0; continue; }
    if (v[k + 1] > 0) al = -al;
    e[k] = al; v[k + 1] -= al; double vv = 0; for (int i = k + 1; i < n; ++i) vv += v[i] * v[i]; beta[k] = 2 / vv;
    int m = n - k - 1;
    parallel_for(m, m > 256 ? threads : 1, 64, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) p[k + 1 + i] = beta[k] * dot_dd(&A[(k + 1 + i) * n + k + 1], v + k + 1, m); });
    double pv = dot_dd(&p[k + 1], v + k + 1, m) * beta[k] / 2; for (int i = k + 1; i < n; ++i) p[i] -= pv * v[i];
    parallel_for(m, m > 256 ? threads : 1, 64, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) { double* r = &A[(k + 1 + i) * n + k + 1]; const double vi = v[k + 1 + i], pi = p[k + 1 + i]; const double *vp = v + k + 1, *pp = &p[k + 1]; for (int j = 0; j < m; ++j) r[j] -= vi * pp[j] + pi * vp[j]; } });
  }
  for (int i = 0; i < n; ++i) d[i] = A[size_t(i) * n + i];
  if (n > 1) e[n - 2] = A[size_t(n - 2) * n + n - 1];
  // Zt = Q^T, rows are columns of Q = H_0 H_1 ... ; build Q^T by applying reflectors to the identity from the last one
  std::vector<double> Z(size_t(n) * n, 0.0); for (int i = 0; i < n; ++i) Z[size_t(i) * n + i] = 1;
  for (int k = n - 3; k >= 0; --k) { if (beta[k] == 0) continue; const double* v = &Hv[size_t(k) * n]; int m = n - k - 1;   // Q[k+1:,k+1:] = H Q ; stored transposed: each row r of Zt: r -= beta (r.v) v
    parallel_for(m, m > 256 ? threads : 1, 64, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) { double* r = &Z[(k + 1 + i) * n + k + 1]; axpy(-beta[k] * dot_dd(r, v + k + 1, m), v + k + 1, r, m); } }); }
  for (int l = 0; l < n; ++l) for (int it = 0; it < 60; ++it) {
    int m = l; for (; m < n - 1; ++m) { double dd = std::fabs(d[m]) + std::fabs(d[m + 1]); if (std::fabs(e[m]) <= 1e-15 * dd) break; }
    if (m == l) break;
    double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.0); g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r)); double s = 1, c = 1, q = 0; int i = m - 1;
    for (; i >= l; --i) { double f = s * e[i], b = c * e[i]; r = std::hypot(f, g); e[i + 1] = r; if (r == 0) { d[i + 1] -= q; e[m] = 0; break; }
      s = f / r; c = g / r; g = d[i + 1] - q; r = (d[i] - g) * s + 2 * c * b; q = s * r; d[i + 1] = g + q; g = c * r - b;
      double *z0 = &Z[size_t(i) * n], *z1 = z0 + n; for (int k = 0; k < n; ++k) { double t = z1[k]; z1[k] = s * z0[k] + c * t; z0[k] = c * z0[k] - s * t; } }
    if (r == 0 && i >= l) continue;
    d[l] -= q; e[l] = g; e[m] = 0;
  }
  std::vector<int> o(n); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return d[a] > d[b]; });
  w.resize(n); V.resize(size_t(n) * n); for (int i = 0; i < n; ++i) { w[i] = d[o[i]]; std::memcpy(&V[size_t(i) * n], &Z[size_t(o[i]) * n], n * sizeof(double)); }
}

// ---- exact integer dot of INT8 codes and an INT16 query; n is a multiple of 32, n <= 4096 ---------------------------
// |a_i| <= 32000, |b_i| <= 127: every 32-bit lane receives at most n/8 products (< 2^31 for n <= 4096).
inline i64 dot_i8i16(const i8* b, const i16* a, int n) {
#if CV_AVX2
  __m256i s0 = _mm256_setzero_si256(), s1 = s0;
  for (int i = 0; i < n; i += 32) {
    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(b + i))), _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i))));
    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(b + i + 16))), _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16))));
  }
  __m256i t = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(s0)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(s0, 1)));
  t = _mm256_add_epi64(t, _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(s1)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(s1, 1))));
  __m128i u = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)); return _mm_cvtsi128_si64(u) + _mm_extract_epi64(u, 1);
#else
  int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
  for (int i = 0; i < n; i += 16) { int8x16_t c = vld1q_s8(b + i); int16x8_t l = vmovl_s8(vget_low_s8(c)), h = vmovl_high_s8(c), x = vld1q_s16(a + i), y = vld1q_s16(a + i + 8);
    s0 = vmlal_s16(s0, vget_low_s16(l), vget_low_s16(x)); s1 = vmlal_high_s16(s1, l, x); s2 = vmlal_s16(s2, vget_low_s16(h), vget_low_s16(y)); s3 = vmlal_high_s16(s3, h, y); }
  return vaddlvq_s32(s0) + vaddlvq_s32(s1) + vaddlvq_s32(s2) + vaddlvq_s32(s3);
#endif
}

}  // namespace cv
