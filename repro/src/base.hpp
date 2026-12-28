// certvec: certified exact top-k inner-product search. Common helpers.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <sys/mman.h>
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define CV_AVX2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define CV_NEON 1
#else
#error "certvec needs AVX2+FMA+F16C or AArch64 NEON"
#endif

namespace cv {

using i8 = int8_t; using u8 = uint8_t; using i16 = int16_t; using u16 = uint16_t;
using i32 = int32_t; using u32 = uint32_t; using i64 = int64_t; using u64 = uint64_t;

// repeat<N>(f) calls f(0), ..., f(N - 1) with the index as a compile-time constant. A loop over an array of vector registers
// would do the same, but GCC 13 then often keeps the array on the stack and stores all of it in every step.
#define CV_FLAT __attribute__((always_inline))
template <int N, class F> CV_FLAT inline void repeat(F f) {
  [&]<int... i>(std::integer_sequence<int, i...>) CV_FLAT { (f(std::integral_constant<int, i>()), ...); }(std::make_integer_sequence<int, N>());
}

// No instruction moves across this point. Without it GCC loads all inputs of a step first and runs out of vector registers.
#define CV_STEP asm volatile("" : :)

// Asks for the cache lines that hold bytes a to b behind p. LEVEL 3: for the L1 cache, 2: for the L2 cache.
template <int LEVEL> inline void fetch(const void* p, size_t a, size_t b) { for (a = a / 64 * 64; a < b; a += 64) __builtin_prefetch(static_cast<const char*>(p) + a, 0, LEVEL); }

struct Nothing { void operator()() const {} };

inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 64-byte aligned buffer; large ones ask for huge pages (used for baselines and engine alike).
template <class T> class ABuf {
  T* p_ = nullptr; size_t n_ = 0;
 public:
  ABuf() = default;
  explicit ABuf(size_t n) { resize(n); }
  ABuf(const ABuf&) = delete; ABuf& operator=(const ABuf&) = delete;
  ABuf(ABuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
  ABuf& operator=(ABuf&& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); return *this; }
  ~ABuf() { std::free(p_); }
  void resize(size_t n) {
    std::free(p_); p_ = nullptr; n_ = n;
    if (!n) return;
    const size_t big = size_t(2) << 20, raw = n * sizeof(T) + 64;   // 64 spare bytes for vector over-reads
    const size_t al = raw >= big ? big : 64, bytes = (raw + al - 1) / al * al;
    p_ = static_cast<T*>(std::aligned_alloc(al, bytes));
    if (!p_) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
    if (al == big) (void)madvise(p_, bytes, MADV_HUGEPAGE);
#endif
    std::memset(static_cast<void*>(p_), 0, bytes);
  }
  T* data() { return p_; } const T* data() const { return p_; }
  T& operator[](size_t i) { return p_[i]; } const T& operator[](size_t i) const { return p_[i]; }
  size_t size() const { return n_; } size_t bytes() const { return n_ * sizeof(T); }
};

inline void parallel_for(size_t n, int threads, size_t grain, const std::function<void(size_t, size_t, int)>& f) {
  if (threads <= 1 || n <= grain) { f(0, n, 0); return; }
  std::atomic<size_t> next{0}; std::vector<std::thread> th; std::exception_ptr err; std::atomic<bool> bad{false};
  for (int t = 0; t < threads; ++t) th.emplace_back([&, t] {
    try { for (;;) { size_t a = next.fetch_add(grain); if (a >= n) break; f(a, std::min(n, a + grain), t); } }
    catch (...) { if (!bad.exchange(true)) err = std::current_exception(); }
  });
  for (auto& x : th) x.join();
  if (err) std::rethrow_exception(err);
}

// xoshiro256** seeded by splitmix64: integer-only, identical on every ISA
struct Rng {
  u64 s[4];
  explicit Rng(u64 seed) { for (auto& x : s) { seed += 0x9e3779b97f4a7c15ull; u64 z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; x = z ^ (z >> 31); } }
  static u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
  u64 next() { u64 r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
  u64 below(u64 n) { return static_cast<u64>((static_cast<unsigned __int128>(next()) * n) >> 64); }
  // near-Gaussian with integer arithmetic only: sum of 8 uniform 20-bit integers, unit variance
  float gauss() { i64 a = 0; for (int i = 0; i < 4; ++i) { u64 r = next(); a += i64(r & 0xfffff) + i64((r >> 20) & 0xfffff); } return float(double(a - 4 * 1048575) * (1.0 / 856143.6)); }
};

// ---- dot products -------------------------------------------------------------------------------------------
#if CV_AVX2
inline float hsum(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a))); }
inline double hsum(__m256d v) { __m128d a = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1)); return _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a))); }
#endif

// FP32 dot, 8 vector accumulators.
inline float dot_f32(const float* a, const float* b, int n) {
#if CV_AVX2
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0; int i = 0;
  for (; i + 64 <= n; i += 64) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0); s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2); s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    s4 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 32), _mm256_loadu_ps(b + i + 32), s4); s5 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 40), _mm256_loadu_ps(b + i + 40), s5);
    s6 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 48), _mm256_loadu_ps(b + i + 48), s6); s7 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 56), _mm256_loadu_ps(b + i + 56), s7);
  }
  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float r = hsum(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)), _mm256_add_ps(_mm256_add_ps(s4, s5), _mm256_add_ps(s6, s7))));
#else
  float32x4_t s[8];
  repeat<8>([&](auto k) CV_FLAT { s[k] = vdupq_n_f32(0); });
  int i = 0;
  for (; i + 32 <= n; i += 32) repeat<8>([&](auto k) CV_FLAT { s[k] = vfmaq_f32(s[k], vld1q_f32(a + i + 4 * k), vld1q_f32(b + i + 4 * k)); });
  for (; i + 4 <= n; i += 4) s[0] = vfmaq_f32(s[0], vld1q_f32(a + i), vld1q_f32(b + i));
  float r = vaddvq_f32(vaddq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])), vaddq_f32(vaddq_f32(s[4], s[5]), vaddq_f32(s[6], s[7]))));
#endif
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}
// Rigorous a-priori constant c with |fl(dot) - dot| <= c * ||a|| ||b||. The longest addition chain is n/32+8 (NEON) or
// n/64+15 (AVX2); every step rounds once (u = 2^-24), and Sum|a_i b_i| <= ||a|| ||b||. The factor 1.01 covers (1+u)^m.
inline double dot_f32_err(int n) { return 1.01 * (n / 32 + 24) * 0x1p-24; }

// FP64 dot of FP32 vectors. Products of two FP32 numbers are exact in FP64, so only the additions round.
inline double dot_f64(const float* a, const float* b, int n) {
#if CV_AVX2
  __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0; int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)), _mm256_cvtps_pd(_mm_loadu_ps(b + i)), s0);
    s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 4)), _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4)), s1);
    s2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 8)), _mm256_cvtps_pd(_mm_loadu_ps(b + i + 8)), s2);
    s3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 12)), _mm256_cvtps_pd(_mm_loadu_ps(b + i + 12)), s3);
  }
  double r = hsum(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
#else
  float64x2_t s[8];
  repeat<8>([&](auto k) CV_FLAT { s[k] = vdupq_n_f64(0); });
  int i = 0;
  for (; i + 16 <= n; i += 16) repeat<4>([&](auto k) CV_FLAT {
    const float32x4_t x = vld1q_f32(a + i + 4 * k), y = vld1q_f32(b + i + 4 * k);
    s[2 * k] = vfmaq_f64(s[2 * k], vcvt_f64_f32(vget_low_f32(x)), vcvt_f64_f32(vget_low_f32(y)));
    s[2 * k + 1] = vfmaq_f64(s[2 * k + 1], vcvt_high_f64_f32(x), vcvt_high_f64_f32(y));
  });
  double r = vaddvq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3])), vaddq_f64(vaddq_f64(s[4], s[5]), vaddq_f64(s[6], s[7]))));
#endif
  for (; i < n; ++i) r += double(a[i]) * double(b[i]);
  return r;
}
inline double dot_f64_err(int n) { return 1.01 * (n / 16 + 24) * 0x1p-53; }   // relative to ||a|| ||b||

// upper bound on the Euclidean norm of an FP32 vector
inline double norm_up(const float* a, int n) { double s = 0; for (int i = 0; i < n; ++i) s += double(a[i]) * a[i]; return std::sqrt(s) * (1 + 4.0 * (n + 8) * 0x1p-53); }
// smallest float >= v (v finite)
inline float up_f32(double v) { float f = static_cast<float>(v); return double(f) >= v ? f : std::nextafterf(f, std::numeric_limits<float>::infinity()); }

// ---- exact arithmetic: a 640-bit two's complement fixed-point number holding Sum a_i b_i for FP32 inputs --------
// Every product of two finite FP32 numbers is m * 2^e with |m| < 2^48 and e >= -298, so units of 2^-298 are exact.
// Largest magnitude < 2^256, times 2^24 terms: 256 + 24 + 298 = 578 < 639 bits.
struct Exact {
  static constexpr int L = 10; u64 w[L] = {};
  static void split(float f, i64& m, int& e) { u32 b; std::memcpy(&b, &f, 4); int x = (b >> 23) & 255; i64 k = b & 0x7fffff; if (x == 255) throw std::domain_error("non-finite input"); if (x) { k |= 0x800000; e = x - 150; } else e = -149; m = (b >> 31) ? -k : k; }
  void add(float a, float b) {
    i64 ma, mb; int ea, eb; split(a, ma, ea); split(b, mb, eb); i64 m = ma * mb; if (!m) return;
    int s = ea + eb + 298, q = s >> 6, r = s & 63; bool neg = m < 0; u64 a0 = neg ? u64(-m) : u64(m);
    u64 v[2] = {a0 << r, r ? a0 >> (64 - r) : 0}; unsigned __int128 c = 0;
    if (!neg) { for (int i = q; i < L; ++i) { c += static_cast<unsigned __int128>(w[i]) + (i - q < 2 ? v[i - q] : 0); w[i] = u64(c); c >>= 64; if (i - q >= 1 && !c) break; } }
    else { u64 br = 0; for (int i = q; i < L; ++i) { u64 y = i - q < 2 ? v[i - q] : 0; unsigned __int128 d = static_cast<unsigned __int128>(w[i]) - y - br; w[i] = u64(d); br = (d >> 64) ? 1 : 0; if (i - q >= 1 && !br) break; } }
  }
  static Exact dot(const float* a, const float* b, int n) { Exact x; for (int i = 0; i < n; ++i) x.add(a[i], b[i]); return x; }
  bool neg() const { return w[L - 1] >> 63; }
  // three-way comparison of signed values
  friend int cmp(const Exact& a, const Exact& b) { if (a.neg() != b.neg()) return a.neg() ? -1 : 1; for (int i = L - 1; i >= 0; --i) if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1; return 0; }
  u64 hash(u64 h) const { for (u64 x : w) { h ^= x; h *= 0x100000001b3ull; h ^= h >> 29; } return h; }
  double approx() const { Exact t = *this; bool n = neg(); if (n) { unsigned __int128 c = 1; for (auto& x : t.w) { c += static_cast<unsigned __int128>(~x); x = u64(c); c >>= 64; } } double r = 0; for (int i = L - 1; i >= 0; --i) r += std::ldexp(double(t.w[i]), 64 * i - 298); return n ? -r : r; }
};

struct Hit { u32 id; double lo, hi; };   // certified interval lo <= <q,x> <= hi

// Running certified top-k. theta() is a lower bound on the k-th best exact score among everything offered so far.
class TopK {
  int k_ = 0; size_t lim_ = 0; std::vector<double> lo_; std::vector<Hit> c_; double th_ = -std::numeric_limits<double>::infinity();
 public:
  void reset(int k) { k_ = k; lim_ = size_t(8 * k + 64); lo_.clear(); c_.clear(); th_ = -std::numeric_limits<double>::infinity(); }
  double theta() const { return th_; }
  void offer(u32 id, double lo, double hi) {
    if (hi < th_) return;
    c_.push_back({id, lo, hi});
    if (static_cast<int>(lo_.size()) < k_ || lo > lo_.back()) {
      lo_.insert(std::upper_bound(lo_.begin(), lo_.end(), lo, std::greater<double>()), lo);
      if (static_cast<int>(lo_.size()) > k_) lo_.pop_back();
      if (static_cast<int>(lo_.size()) == k_) th_ = lo_.back();
    }
    if (c_.size() > lim_) { prune(); lim_ = std::max(size_t(8 * k_ + 64), 2 * c_.size()); }   // amortised, also when everything ties
  }
  void prune() { c_.erase(std::remove_if(c_.begin(), c_.end(), [&](const Hit& h) { return h.hi < th_; }), c_.end()); }
  // Final answer ordered by (exact score desc, id asc). Overlapping intervals are resolved with exact arithmetic.
  // exact_ties = false exists for a negative control only.
  int finish(const float* q, const float* X, int D, std::vector<Hit>& out, std::vector<Exact>* ex = nullptr, bool exact_ties = true) {
    prune(); auto& c = c_; std::sort(c.begin(), c.end(), [](const Hit& a, const Hit& b) { return a.hi != b.hi ? a.hi > b.hi : a.id < b.id; });
    int amb = 0; for (size_t i = 1; i < c.size() && i <= size_t(k_); ++i) if (c[i].hi >= c[i - 1].lo) ++amb;
    std::vector<Exact> e;
    if ((amb && exact_ties) || ex) {
      std::vector<std::pair<Exact, Hit>> v; v.reserve(c.size()); for (auto& h : c) v.push_back({Exact::dot(q, X + size_t(h.id) * D, D), h});
      std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { int r = cmp(a.first, b.first); return r ? r > 0 : a.second.id < b.second.id; });
      for (size_t i = 0; i < v.size(); ++i) { c[i] = v[i].second; e.push_back(v[i].first); }
    }
    if (c.size() > size_t(k_)) c.resize(k_);
    if (ex) { e.resize(c.size()); *ex = e; }
    out = c; return amb;
  }
};

}  // namespace cv
