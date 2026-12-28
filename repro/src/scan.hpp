// certvec: certified table scan over blocks of 32 vectors, for one query.
// SPDX-License-Identifier: Apache-2.0
//
// Byte v of a 32-byte row holds two 4-bit codes of vector v; two rows form a quad of four codes. A code table has 16 entries
// of 8 bits. The four entries that a quad selects are combined with rounding-up averages,
//     a + b + c + d  <=  4 avg(avg(a, b), avg(c, d))  <=  a + b + c + d + 4,
// so every sum stays an upper bound. Norm tables have 16-bit entries, stored as low and high bytes. Low bytes are averaged
// like codes, high bytes are added exactly. The value of a vector is 4 Q + 256 H, with Q the averaged quads and H the high
// bytes. The choice of the unit (search.hpp) guarantees that no value exceeds 65535, so 16-bit arithmetic is exact.
#pragma once
#include "base.hpp"

namespace cv {

#if CV_AVX2

// e = Sum(q_even + 256 q_odd) mod 2^16, o = Sum q_odd, for the averaged quads q of even and odd vectors
struct Acc { __m256i e, o; };
struct Nibbles { __m256i n[4]; };

inline Nibbles unpack(const u8* c) {
  const __m256i m = _mm256_set1_epi8(15), x = _mm256_load_si256(reinterpret_cast<const __m256i*>(c)), y = _mm256_load_si256(reinterpret_cast<const __m256i*>(c + 32));
  return {{_mm256_and_si256(x, m), _mm256_and_si256(_mm256_srli_epi16(x, 4), m), _mm256_and_si256(y, m), _mm256_and_si256(_mm256_srli_epi16(y, 4), m)}};
}
inline __m256i look(const u8* t, __m256i n) { return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t))), n); }
inline __m256i average(const u8* t, const Nibbles& x) { return _mm256_avg_epu8(_mm256_avg_epu8(look(t, x.n[0]), look(t + 16, x.n[1])), _mm256_avg_epu8(look(t + 32, x.n[2]), look(t + 48, x.n[3]))); }

// Adds nq quads of code tables. fresh: starts from zero.
inline void scan_codes(const u8* c, const u8* t, int nq, Acc& A, bool fresh) {
  __m256i e = fresh ? _mm256_setzero_si256() : A.e, o = fresh ? _mm256_setzero_si256() : A.o;
  for (int i = 0; i < nq; ++i, c += 64, t += 64) { const __m256i r = average(t, unpack(c)); e = _mm256_add_epi16(e, r); o = _mm256_add_epi16(o, _mm256_srli_epi16(r, 8)); }
  A.e = e;
  A.o = o;
}

// Values after nq quads of norm codes: a holds vectors 0-7 and 16-23, b holds 8-15 and 24-31.
inline void add_norms(const Acc& A, const u8* c, const u8* lo, const u8* hi, int nq, __m256i& a, __m256i& b) {
  __m256i e = A.e, o = A.o, h = _mm256_setzero_si256();
  for (int i = 0; i < nq; ++i, c += 64, lo += 64, hi += 64) {
    const Nibbles x = unpack(c);
    const __m256i r = average(lo, x);
    e = _mm256_add_epi16(e, r);
    o = _mm256_add_epi16(o, _mm256_srli_epi16(r, 8));
    h = _mm256_add_epi8(h, _mm256_add_epi8(_mm256_add_epi8(look(hi, x.n[0]), look(hi + 16, x.n[1])), _mm256_add_epi8(look(hi + 32, x.n[2]), look(hi + 48, x.n[3]))));
  }
  const __m256i ev = _mm256_sub_epi16(e, _mm256_slli_epi16(o, 8)), z = _mm256_setzero_si256();
  a = _mm256_add_epi16(_mm256_slli_epi16(_mm256_unpacklo_epi16(ev, o), 2), _mm256_unpacklo_epi8(z, h));
  b = _mm256_add_epi16(_mm256_slli_epi16(_mm256_unpackhi_epi16(ev, o), 2), _mm256_unpackhi_epi8(z, h));
}
// Bit v is set iff the value of vector v is at least tau.
inline u32 norm_mask(const Acc& A, const u8* c, const u8* lo, const u8* hi, int nq, u16 tau) {
  __m256i a, b;
  add_norms(A, c, lo, hi, nq, a, b);
  const __m256i t = _mm256_set1_epi16(static_cast<short>(tau));
  return static_cast<u32>(_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(_mm256_max_epu16(a, t), a), _mm256_cmpeq_epi16(_mm256_max_epu16(b, t), b))));
}
inline void norm_values(const Acc& A, const u8* c, const u8* lo, const u8* hi, int nq, u16* out) {   // for tests
  __m256i a, b;
  add_norms(A, c, lo, hi, nq, a, b);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permute2x128_si256(a, b, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), _mm256_permute2x128_si256(a, b, 0x31));
}

#else

struct Acc { uint16x8_t q[4]; };   // averaged quads in vector order
struct Nibbles { uint8x16_t n[2][4]; };

inline Nibbles unpack(const u8* c) {
  const uint8x16_t m = vdupq_n_u8(15);
  const uint8x16x4_t x = vld1q_u8_x4(c);
  return {{{vandq_u8(x.val[0], m), vshrq_n_u8(x.val[0], 4), vandq_u8(x.val[2], m), vshrq_n_u8(x.val[2], 4)}, {vandq_u8(x.val[1], m), vshrq_n_u8(x.val[1], 4), vandq_u8(x.val[3], m), vshrq_n_u8(x.val[3], 4)}}};
}
inline uint8x16_t average(const uint8x16x4_t& t, const uint8x16_t* n) { return vrhaddq_u8(vrhaddq_u8(vqtbl1q_u8(t.val[0], n[0]), vqtbl1q_u8(t.val[1], n[1])), vrhaddq_u8(vqtbl1q_u8(t.val[2], n[2]), vqtbl1q_u8(t.val[3], n[3]))); }
inline uint8x16_t total(const uint8x16x4_t& t, const uint8x16_t* n) { return vaddq_u8(vaddq_u8(vqtbl1q_u8(t.val[0], n[0]), vqtbl1q_u8(t.val[1], n[1])), vaddq_u8(vqtbl1q_u8(t.val[2], n[2]), vqtbl1q_u8(t.val[3], n[3]))); }
CV_FLAT inline void widen(uint16x8_t* q, const uint8x16x4_t& t, const Nibbles& x) {
  repeat<2>([&](auto s) CV_FLAT { const uint8x16_t r = average(t, x.n[s]); q[2 * s] = vaddw_u8(q[2 * s], vget_low_u8(r)); q[2 * s + 1] = vaddw_high_u8(q[2 * s + 1], r); });
}

inline void scan_codes(const u8* c, const u8* t, int nq, Acc& A, bool fresh) {
  uint16x8_t q[4];
  repeat<4>([&](auto j) CV_FLAT { q[j] = fresh ? vdupq_n_u16(0) : A.q[j]; });
  for (int i = 0; i < nq; ++i, c += 64, t += 64) widen(q, vld1q_u8_x4(t), unpack(c));
  repeat<4>([&](auto j) CV_FLAT { A.q[j] = q[j]; });
}

CV_FLAT inline void add_norms(const Acc& A, const u8* c, const u8* lo, const u8* hi, int nq, uint16x8_t* v) {   // values in vector order
  uint8x16_t h[2] = {vdupq_n_u8(0), vdupq_n_u8(0)};
  repeat<4>([&](auto j) CV_FLAT { v[j] = A.q[j]; });
  for (int i = 0; i < nq; ++i, c += 64, lo += 64, hi += 64) {
    const Nibbles x = unpack(c);
    widen(v, vld1q_u8_x4(lo), x);
    const uint8x16x4_t t = vld1q_u8_x4(hi);
    repeat<2>([&](auto s) CV_FLAT { h[s] = vaddq_u8(h[s], total(t, x.n[s])); });
  }
  repeat<2>([&](auto s) CV_FLAT { v[2 * s] = vaddq_u16(vshlq_n_u16(v[2 * s], 2), vshll_n_u8(vget_low_u8(h[s]), 8)); v[2 * s + 1] = vaddq_u16(vshlq_n_u16(v[2 * s + 1], 2), vshll_high_n_u8(h[s], 8)); });
}
inline u32 norm_mask(const Acc& A, const u8* c, const u8* lo, const u8* hi, int nq, u16 tau) {
  uint16x8_t v[4];
  add_norms(A, c, lo, hi, nq, v);
  const uint16x8_t t = vdupq_n_u16(tau);
  static const uint8_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t w = vld1q_u8(bits);
  const uint8x16_t x = vandq_u8(vcombine_u8(vmovn_u16(vcgeq_u16(v[0], t)), vmovn_u16(vcgeq_u16(v[1], t))), w), y = vandq_u8(vcombine_u8(vmovn_u16(vcgeq_u16(v[2], t)), vmovn_u16(vcgeq_u16(v[3], t))), w);
  uint8x16_t z = vpaddq_u8(x, y);
  z = vpaddq_u8(z, z);
  z = vpaddq_u8(z, z);
  return vgetq_lane_u32(vreinterpretq_u32_u8(z), 0);
}
inline void norm_values(const Acc& A, const u8* c, const u8* lo, const u8* hi, int nq, u16* out) { uint16x8_t v[4]; add_norms(A, c, lo, hi, nq, v); for (int j = 0; j < 4; ++j) vst1q_u16(out + 8 * j, v[j]); }

#endif

}  // namespace cv
