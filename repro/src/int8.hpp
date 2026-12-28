// certvec: INT8 matrix product, exact in 32-bit integers, and the test of its results against a bound.
// SPDX-License-Identifier: Apache-2.0
//
// Rows are packed in groups of eight; all queries of a group share that cost. Products per instruction: 32 with i8mm (SMMLA),
// 16 with dotprod (SDOT), 32 with AVX2 (VPMADDUBSW, which needs one more instruction to add up). An FP32 multiply-add does 4 on
// Arm and 8 on AVX2.
#pragma once
#include "base.hpp"

namespace cv {

// Queries of one group, laid out for the kernel. Every entry has to satisfy |a| <= MAX.
struct Queries8 {
#if CV_AVX2
  static constexpr int MAX = 64, TILE = 6;    // 2 * 255 * 64 = 32640: the sum of two products never saturates 16 bits
#else
  static constexpr int MAX = 127, TILE = 8;
#endif
  static constexpr double LIMIT = 127.0 * 127;   // |product| <= LIMIT * n
  int n = 0, rows = 0;                        // coordinates, a multiple of 32; queries, rounded up to a multiple of TILE
  ABuf<i8> a;
#if CV_AVX2
  std::vector<u16> start;                     // per query and group of 16 coordinates: first value of a 16-bit sum (tile_i8)
#endif

  void reset(int queries, int coordinates) {
    n = coordinates;
    rows = (queries + TILE - 1) / TILE * TILE;
    const size_t need = size_t(rows) * size_t(n);
    if (a.size() < need) a.resize(need);
    std::memset(a.data(), 0, need);
#if CV_AVX2
    start.assign(need / 16, 0);
#endif
  }
  size_t turns() const { return size_t(rows / TILE); }   // calls of then() in product_i8
  // The group of coordinate d: every 32 coordinates have two groups, with the first or the last two of every four.
  static size_t group(int d) { return size_t(d / 32 * 2 + d / 2 % 2); }
  // Entry d of query i.
  void set(int i, int d, i8 v) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    a[size_t(i / 2) * 2 * size_t(n) + size_t(d / 8) * 16 + size_t(i & 1) * 8 + size_t(d & 7)] = v;   // two queries interleaved, eight at a time
#else
    a[size_t(i) * size_t(n) + size_t(d)] = v;
#endif
#if CV_AVX2
    u16& s = start[size_t(i) * size_t(n) / 16 + group(d)];
    s = u16(s - 128 * v);                     // the kernel uses code + 128
#endif
  }
};

// Smallest unit of a query for which the sums of the AVX2 kernel fit 16 bits; the other kernels have no such limit. weight(d) is what
// coordinate d contributes per code step, a_d is weight(d) / unit, rounded. norm[g] is at least the norm of the codes of group g in
// every row. Then for every row
//   |Sum_g a_d c_d|  <=  |a| |c|  <=  (|weight| / unit + 2) norm[g]  <=  32700.
template <class W> inline double least_unit([[maybe_unused]] int n, [[maybe_unused]] W weight, [[maybe_unused]] const std::vector<float>& norm) {
  double unit = 0;
#if CV_AVX2
  double w2[256] = {};
  for (int d = 0; d < n; ++d) { const double w = weight(d); w2[Queries8::group(d)] += w * w; }
  for (size_t g = 0; g < size_t(n) / 16; ++g) unit = std::max(unit, std::sqrt(w2[g]) * double(norm[g]) / (32700 - 2 * double(norm[g])));
#endif
  return unit;
}

// pack_i8 packs eight rows of n coordinates. tile_i8 multiplies TILE queries, from query i0 on, by eight packed rows.
#if CV_AVX2

// A register holds four coordinates of each of the eight rows, as code + 128.
inline void pack_i8(const i8* b, size_t stride, int n, i8* o) {
  const __m256i flip = _mm256_set1_epi8(-128);
  for (int d = 0; d < n; d += 32, o += 256) {
    __m256i r[8], t[8], q[8];
    repeat<8>([&](auto j) CV_FLAT { r[j] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + size_t(j) * stride + d)), flip); });
    repeat<4>([&](auto j) CV_FLAT { t[2 * j] = _mm256_unpacklo_epi32(r[2 * j], r[2 * j + 1]); t[2 * j + 1] = _mm256_unpackhi_epi32(r[2 * j], r[2 * j + 1]); });
    repeat<2>([&](auto h) CV_FLAT { repeat<2>([&](auto j) CV_FLAT {
      q[4 * h + 2 * j] = _mm256_unpacklo_epi64(t[4 * h + j], t[4 * h + j + 2]);
      q[4 * h + 2 * j + 1] = _mm256_unpackhi_epi64(t[4 * h + j], t[4 * h + j + 2]);
    }); });
    repeat<4>([&](auto j) CV_FLAT {
      _mm256_store_si256(reinterpret_cast<__m256i*>(o + 32 * j), _mm256_permute2x128_si256(q[j], q[j + 4], 0x20));
      _mm256_store_si256(reinterpret_cast<__m256i*>(o + 32 * j + 128), _mm256_permute2x128_si256(q[j], q[j + 4], 0x31));
    });
  }
}

// A 16-bit sum collects one group of 16 coordinates. It starts at -128 Sum a, which takes back the 128 that were added to the codes. On
// the way it may run over: that does no harm modulo 2^16, as long as the final value Sum a c fits, and least_unit() sees to that.
// Then the sums move to 32 bits.
inline void tile_i8(const Queries8& A, size_t i0, const i8* b, i32* out, size_t ldo) {
  constexpr int Q = Queries8::TILE;
  const int n = A.n;
  const i8* a = &A.a[i0 * size_t(n)];
  const u16* start = &A.start[i0 * size_t(n) / 16];
  const __m256i one = _mm256_set1_epi16(1);
  const auto four = [](const void* p) CV_FLAT { i32 x; std::memcpy(&x, p, 4); return _mm256_set1_epi32(x); };
  __m256i sum[Q];
  repeat<Q>([&](auto i) CV_FLAT { sum[i] = _mm256_setzero_si256(); });
  for (int d0 = 0; d0 < n; d0 += 32) {
    __m256i s[Q];
    repeat<Q>([&](auto i) CV_FLAT { s[i] = four(start + (i * n + d0) / 16); });
    for (int d = d0; d < d0 + 32; d += 4) {
      const __m256i y = _mm256_load_si256(reinterpret_cast<const __m256i*>(b + 8 * d));
      repeat<Q>([&](auto i) CV_FLAT {
        s[i] = _mm256_add_epi16(s[i], _mm256_maddubs_epi16(y, four(a + i * n + d)));
        asm("" : "+x"(s[i]));   // finish this one first; otherwise GCC collects six products and spills
      });
    }
    repeat<Q>([&](auto i) CV_FLAT { sum[i] = _mm256_add_epi32(sum[i], _mm256_madd_epi16(s[i], one)); });
  }
  repeat<Q>([&](auto i) CV_FLAT { _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + size_t(i) * ldo), sum[i]); });
}

#elif defined(__ARM_FEATURE_MATMUL_INT8)

// Rows interleaved in pairs, eight coordinates at a time.
inline void pack_i8(const i8* b, size_t stride, int n, i8* o) {
  for (size_t j = 0; j < 8; j += 2, o += 2 * n) for (int d = 0; d < n; d += 16) {
    const int64x2_t x = vreinterpretq_s64_s8(vld1q_s8(b + j * stride + d)), y = vreinterpretq_s64_s8(vld1q_s8(b + (j + 1) * stride + d));
    vst1q_s8(o + 2 * d, vreinterpretq_s8_s64(vzip1q_s64(x, y)));
    vst1q_s8(o + 2 * d + 16, vreinterpretq_s8_s64(vzip2q_s64(x, y)));
  }
}

// Every sum register holds a 2 x 2 block.
inline void tile_i8(const Queries8& A, size_t i0, const i8* b, i32* out, size_t ldo) {
  const int n = A.n;
  const i8* a = &A.a[i0 * size_t(n)];
  int32x4_t s[4][4];
  int8x16_t x[4];
  repeat<4>([&](auto i) CV_FLAT { repeat<4>([&](auto j) CV_FLAT { s[i][j] = vdupq_n_s32(0); }); });
  const size_t w = 2 * size_t(n);
  for (size_t d = 0; d < w; d += 16) {
    repeat<4>([&](auto i) CV_FLAT { x[i] = vld1q_s8(a + size_t(i) * w + d); });
    repeat<4>([&](auto j) CV_FLAT { const int8x16_t y = vld1q_s8(b + size_t(j) * w + d); repeat<4>([&](auto i) CV_FLAT { s[i][j] = vmmlaq_s32(s[i][j], x[i], y); }); CV_STEP; });
  }
  repeat<4>([&](auto i) CV_FLAT { repeat<2>([&](auto j) CV_FLAT {
    const int64x2_t p = vreinterpretq_s64_s32(s[i][2 * j]), q = vreinterpretq_s64_s32(s[i][2 * j + 1]);
    vst1q_s32(out + size_t(2 * i) * ldo + 4 * j, vreinterpretq_s32_s64(vzip1q_s64(p, q)));
    vst1q_s32(out + size_t(2 * i + 1) * ldo + 4 * j, vreinterpretq_s32_s64(vzip2q_s64(p, q)));
  }); });
}

#else

// A pair of registers holds four coordinates of each of the eight rows.
inline void pack_i8(const i8* b, size_t stride, int n, i8* o) {
  for (int d = 0; d < n; d += 16, o += 128) repeat<2>([&](auto h) CV_FLAT {
    int32x4_t r[4];
    repeat<4>([&](auto j) CV_FLAT { r[j] = vreinterpretq_s32_s8(vld1q_s8(b + size_t(4 * h + j) * stride + d)); });
    const int32x4_t t0 = vzip1q_s32(r[0], r[2]), t1 = vzip2q_s32(r[0], r[2]), t2 = vzip1q_s32(r[1], r[3]), t3 = vzip2q_s32(r[1], r[3]);
    vst1q_s8(o + 16 * h, vreinterpretq_s8_s32(vzip1q_s32(t0, t2)));
    vst1q_s8(o + 16 * h + 32, vreinterpretq_s8_s32(vzip2q_s32(t0, t2)));
    vst1q_s8(o + 16 * h + 64, vreinterpretq_s8_s32(vzip1q_s32(t1, t3)));
    vst1q_s8(o + 16 * h + 96, vreinterpretq_s8_s32(vzip2q_s32(t1, t3)));
  });
}

inline void tile_i8(const Queries8& A, size_t i0, const i8* b, i32* out, size_t ldo) {
  const int n = A.n;
  const i8* a = &A.a[i0 * size_t(n)];
  int32x4_t s[8][2];
  int8x16_t x[8];
  repeat<8>([&](auto i) CV_FLAT { s[i][0] = s[i][1] = vdupq_n_s32(0); });
  for (int d = 0; d < n; d += 16, b += 128) {
    repeat<8>([&](auto i) CV_FLAT { x[i] = vld1q_s8(a + i * n + d); });
    repeat<4>([&](auto e) CV_FLAT {
      const int8x16_t y0 = vld1q_s8(b + 32 * e), y1 = vld1q_s8(b + 32 * e + 16);
      repeat<8>([&](auto i) CV_FLAT { s[i][0] = vdotq_laneq_s32(s[i][0], y0, x[i], decltype(e)::value); s[i][1] = vdotq_laneq_s32(s[i][1], y1, x[i], decltype(e)::value); });
      CV_STEP;
    });
  }
  repeat<8>([&](auto i) CV_FLAT { vst1q_s32(out + size_t(i) * ldo, s[i][0]); vst1q_s32(out + size_t(i) * ldo + 4, s[i][1]); });
}

#endif

// So many packed rows of n coordinates stay in the L1 cache.
inline int packed_rows(int n) { return std::max(8, 24576 / n / 8 * 8); }

// Products of all queries of A with nb rows of b, whose entries are from -127 to 127. n has to be a multiple of 32 and at most 4096, and on
// AVX2 the queries have to respect least_unit(). TILE queries take their turn at a time: out[i * ldo + j] = Sum_d a_{q+i}[d] b_j[d] for
// i < TILE and j < nb, then then(q) is called, and after that the next queries use the same out. So it stays in the L1 cache, and so do the
// rows if there are no more than packed_rows(n). Rows are computed in groups of eight: b has to be readable, and out writable, up to nb
// rounded up to 8.
template <class F> inline void product_i8(const Queries8& A, const i8* b, size_t stride, int nb, i32* out, size_t ldo, F then) {
  const size_t n = size_t(A.n), rows = (size_t(nb) + 7) / 8 * 8;
  static thread_local ABuf<i8> pack;
  if (pack.size() < rows * n) pack.resize(rows * n);
  for (size_t j = 0; j < rows; j += 8) pack_i8(b + j * stride, stride, A.n, &pack[j * n]);
  for (size_t q = 0; q < size_t(A.rows); q += size_t(Queries8::TILE)) {
    for (size_t j = 0; j < rows; j += 8) tile_i8(A, q, &pack[j * n], out + j, ldo);
    then(int(q));
  }
}

// Writes every j < n with r[j] + rho[0] e[0][j] + ... + rho[K-1] e[K-1][j] >= tau to out, ascending, and returns their number. The sum
// is evaluated in FP32 and must not overflow. For K <= 3 it is within 4.1 * 2^-24 of the exact one, relative to |r[j]| +
// Sum |rho e[j]|; the caller lowers tau accordingly. r and e have to be readable up to n rounded up to 16.
template <int K> inline int at_least(const i32* r, const float* const* e, const float* rho, int n, float tau, int* out) {
  int found = 0;
#if CV_AVX2
  const __m256 t = _mm256_set1_ps(tau);
  __m256 p[K];
  repeat<K>([&](auto k) CV_FLAT { p[k] = _mm256_set1_ps(rho[k]); });
  for (int j = 0; j < n; j += 8) {
    __m256 v = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + j)));
    repeat<K>([&](auto k) CV_FLAT { v = _mm256_fmadd_ps(p[k], _mm256_loadu_ps(e[k] + j), v); });
    unsigned m = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(v, t, _CMP_GE_OQ)));
    if (n - j < 8) m &= (1u << (n - j)) - 1;
    for (; m; m &= m - 1) out[found++] = j + __builtin_ctz(m);
  }
#else
  const float32x4_t t = vdupq_n_f32(tau);
  const auto test = [&](int i) CV_FLAT {
    float32x4_t v = vcvtq_f32_s32(vld1q_s32(r + i));
    repeat<K>([&](auto k) CV_FLAT { v = vfmaq_n_f32(v, vld1q_f32(e[k] + i), rho[k]); });
    return vreinterpretq_u16_u32(vcgeq_f32(v, t));
  };
  for (int j = 0; j < n; j += 16) {
    const uint16x8_t a = vuzp1q_u16(test(j), test(j + 4)), b = vuzp1q_u16(test(j + 8), test(j + 12));
    const uint8x8_t c = vshrn_n_u16(vreinterpretq_u16_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b))), 4);   // four bits per row
    u64 m = vget_lane_u64(vreinterpret_u64_u8(c), 0) & 0x8888888888888888ull;
    if (n - j < 16) m &= (u64(1) << (4 * (n - j))) - 1;
    for (; m; m &= m - 1) out[found++] = j + (__builtin_ctzll(m) >> 2);
  }
#endif
  return found;
}

}  // namespace cv
