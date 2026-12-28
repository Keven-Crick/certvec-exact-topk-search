// certvec: comparison methods. Every method here except the ones marked approximate returns the same certified exact
// top-k as the engine: low-precision scores are used with an error bound and near-threshold candidates are re-scored.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "blas.hpp"
#include "int8.hpp"
#include "search.hpp"
namespace cv {

// Keeps the k best FP32 scores; everything within 2 err of the k-th is re-scored in FP64 at the end.
class Shortlist {
  int k_; float err2_; std::vector<float> top_; std::vector<std::pair<float, u32>> c_; float cut_ = -std::numeric_limits<float>::infinity(); size_t lim_;
 public:
  Shortlist(int k, double err) : k_(k), err2_(up_f32(2.0000002 * err)), lim_(size_t(8 * k + 64)) {}
  float cut() const { return cut_; }
  void offer(float s, u32 i) {
    if (!(s >= cut_)) return;
    c_.push_back({s, i});
    if (int(top_.size()) < k_ || s > top_.back()) { top_.insert(std::upper_bound(top_.begin(), top_.end(), s, std::greater<float>()), s); if (int(top_.size()) > k_) top_.pop_back(); if (int(top_.size()) == k_) { cut_ = std::nextafterf(top_.back() - err2_, -std::numeric_limits<float>::infinity()); } }
    if (c_.size() > lim_) { c_.erase(std::remove_if(c_.begin(), c_.end(), [&](const auto& p) { return p.first < cut_; }), c_.end()); lim_ = std::max(size_t(8 * k_ + 64), 2 * c_.size()); }
  }
  void finish(const float* q, const float* X, int D, double err64, std::vector<Hit>& out) {
    TopK t; t.reset(k_); for (auto& p : c_) if (p.first >= cut_) { const double v = dot_f64(q, X + size_t(p.second) * D, D); t.offer(p.second, v - err64, v + err64); } t.finish(q, X, D, out);
  }
};

// (a1) single-query FP32 scan, register blocked, software prefetch
inline void scan_f32(const float* X, int N, int D, double xmax, const float* q, int k, std::vector<Hit>& out) {
  const double qn = norm_up(q, D); Shortlist s(k, dot_f32_err(D) * qn * xmax); const float* a[1] = {q}; const float* b[TILE_B]; float r[TILE_B]; int i = 0; const size_t ahead = 4096;
  for (; i + TILE_B <= N; i += TILE_B) { const float* x = X + size_t(i) * D; for (int j = 0; j < TILE_B; ++j) b[j] = x + size_t(j) * D; for (size_t p = 0; p < size_t(TILE_B) * D * 4; p += 64) __builtin_prefetch(reinterpret_cast<const char*>(x) + ahead + p); ip_tile<1, TILE_B>(a, b, D, r, TILE_B); for (int j = 0; j < TILE_B; ++j) if (r[j] >= s.cut()) s.offer(r[j], u32(i + j)); }
  for (; i < N; ++i) s.offer(dot_f32(q, X + size_t(i) * D, D), u32(i));
  s.finish(q, X, D, dot_f64_err(D) * qn * xmax, out);
}

// (a2) FP16 copy of the corpus: half the memory traffic; the conversion error enters the certificate
struct Half { ABuf<u16> h; double e = 0; };
inline void make_half(const float* X, int N, int D, int T, Half& o) {
  o.h.resize(size_t(N) * D); std::vector<double> m(std::max(1, T), 0.0);
  parallel_for(N, T, 1024, [&](size_t a, size_t b, int t) { for (size_t i = a; i < b; ++i) { const float* x = X + i * D; u16* h = &o.h[i * D]; double s = 0; for (int d = 0; d < D; ++d) {
#if CV_AVX2
    h[d] = u16(_cvtss_sh(x[d], 0)); const float y = _cvtsh_ss(h[d]);
#else
    float16x4_t v = vcvt_f16_f32(vdupq_n_f32(x[d])); h[d] = vget_lane_u16(vreinterpret_u16_f16(v), 0); const float y = vgetq_lane_f32(vcvt_f32_f16(v), 0);
#endif
    const double f = double(x[d]) - y; s += f * f; } m[t] = std::max(m[t], s); } });
  o.e = std::sqrt(*std::max_element(m.begin(), m.end())) * (1 + 1e-12);
}
inline float dot_f16(const float* q, const u16* h, int n) {
  int i = 0;
#if CV_AVX2
  __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; ++k) s[k] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + i + 8 * k))), _mm256_loadu_ps(q + i + 8 * k), s[k]);
  float r = hsum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]))); for (; i < n; ++i) r += q[i] * _cvtsh_ss(h[i]);
#else
  float32x4_t s[8]; for (auto& x : s) x = vdupq_n_f32(0);
  for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; ++k) { float16x8_t x = vreinterpretq_f16_u16(vld1q_u16(h + i + 8 * k)); s[2 * k] = vfmaq_f32(s[2 * k], vcvt_f32_f16(vget_low_f16(x)), vld1q_f32(q + i + 8 * k)); s[2 * k + 1] = vfmaq_f32(s[2 * k + 1], vcvt_high_f32_f16(x), vld1q_f32(q + i + 8 * k + 4)); }
  float r = 0; for (auto& x : s) r += vaddvq_f32(x); for (; i < n; ++i) r += q[i] * vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h[i]))), 0);
#endif
  return r;
}
inline void scan_f16(const Half& H, const float* X, int N, int D, double xmax, const float* q, int k, std::vector<Hit>& out) {
  const double qn = norm_up(q, D); Shortlist s(k, dot_f32_err(D) * qn * (xmax + H.e) + qn * H.e);
  for (int i = 0; i < N; ++i) { const u16* h = &H.h[size_t(i) * D]; for (size_t p = 0; p < size_t(D) * 2; p += 64) __builtin_prefetch(reinterpret_cast<const char*>(h) + 4096 + p); const float r = dot_f16(q, h, D); if (r >= s.cut()) s.offer(r, u32(i)); }
  s.finish(q, X, D, dot_f64_err(D) * qn * xmax, out);
}

// (a3) many queries at once: cache-blocked FP32 matrix product with the kernels of this package or with a BLAS library
inline void gemm_f32(const float* X, int N, int D, double xmax, const float* Q, int nq, int k, std::vector<std::vector<Hit>>& out, int threads, const Blas* blas = nullptr) {
  const int group = queries_per_task(nq, threads), nb = blas ? 1024 : std::max(TILE_B, int(131072 / (size_t(D) * 4)) / TILE_B * TILE_B);   // own kernels: rows that fit the L2 cache
  const double err = blas ? Blas::error(D) : dot_f32_err(D);
  out.assign(size_t(nq), {});
  parallel_for(size_t(nq), threads, size_t(group), [&](size_t a, size_t b, int) {
    std::vector<float> ip(size_t(group) * size_t(nb));
    for (size_t g = a; g < b; g += size_t(group)) {
      const int m = int(std::min(size_t(group), b - g));
      const float* q = Q + g * size_t(D);
      std::vector<Shortlist> s;
      std::vector<double> qn;
      for (int i = 0; i < m; ++i) { qn.push_back(norm_up(q + size_t(i) * size_t(D), D)); s.emplace_back(k, err * qn.back() * xmax); }
      for (int j = 0; j < N; j += nb) {
        const int c = std::min(nb, N - j);
        const float* x = X + size_t(j) * size_t(D);
        if (blas) blas->product(q, m, x, c, D, ip.data(), size_t(nb));
        else {
          const size_t lines = size_t(std::min(nb, N - j - c)) * size_t(D) / 16, tiles = size_t((m + TILE_A - 1) / TILE_A) * size_t((c + TILE_B - 1) / TILE_B), share = (lines + tiles - 1) / tiles;   // of the next block
          size_t u = 0;
          ip_block(q, m, x, c, D, ip.data(), size_t(nb), [&] { const size_t v = std::min(lines, u + share); fetch<2>(x + size_t(c) * size_t(D), u * 64, v * 64); u = v; });
        }
        for (int i = 0; i < m; ++i) {
          const float *r = &ip[size_t(i) * size_t(nb)], cut = s[size_t(i)].cut();
          int e = 0;
#if CV_AVX2
          const __m256 vc = _mm256_set1_ps(cut);
          for (; e + 8 <= c; e += 8) for (unsigned mk = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(r + e), vc, _CMP_GE_OQ))); mk; mk &= mk - 1) { const int t = e + __builtin_ctz(mk); s[size_t(i)].offer(r[t], u32(j + t)); }
#else
          const float32x4_t vc = vdupq_n_f32(cut);
          for (; e + 8 <= c; e += 8) if (vmaxvq_u32(vorrq_u32(vcgeq_f32(vld1q_f32(r + e), vc), vcgeq_f32(vld1q_f32(r + e + 4), vc)))) for (int t = e; t < e + 8; ++t) if (r[t] >= cut) s[size_t(i)].offer(r[t], u32(j + t));
#endif
          for (; e < c; ++e) if (r[e] >= cut) s[size_t(i)].offer(r[e], u32(j + e));
        }
      }
      for (int i = 0; i < m; ++i) s[size_t(i)].finish(q + size_t(i) * size_t(D), X, D, dot_f64_err(D) * qn[size_t(i)] * xmax, out[g + size_t(i)]);
    }
  });
}

// (a4) INT8 copy of the corpus in the original coordinates, like a VA-file: x = mu + s c + f with |f| stored per row. Rows whose
// bound reaches the threshold are scored exactly. One query at a time it uses the query in 16 bits; many queries at once are
// an INT8 matrix product.
class Int8Screen {
  int N_ = 0, D_ = 0, Dp_ = 0;
  const float* X_ = nullptr;
  double xmax_ = 0, mu_norm_ = 0, ymax_ = 0;
  double sum_max_ = 0, norm_max_ = 0, err_max_ = 0;   // over all rows: Sum |c|, |c|, |f|
  std::vector<float> mu_, step_, err_, group_norm_;
  ABuf<i8> c_;

 public:
  void build(const Index& ix, int T) {
    N_ = ix.N; D_ = ix.D; Dp_ = (ix.D + 31) / 32 * 32; X_ = ix.X; xmax_ = ix.xmax; mu_ = ix.mu; mu_norm_ = ix.mu_norm; ymax_ = ix.ymax;
    const size_t D = size_t(D_), Dp = size_t(Dp_), sample = std::min(size_t(N_), size_t(65536));
    step_.assign(Dp, 1.0f);
    err_.assign(size_t(N_) + 16, 0.0f);   // at_least reads up to 15 more
    c_.resize((size_t(N_) + 8) * Dp);   // the matrix product reads rows in groups of eight
    parallel_for(D, T, 8, [&](size_t a, size_t b, int) {
      std::vector<float> v(sample);
      for (size_t d = a; d < b; ++d) {
        for (size_t i = 0; i < sample; ++i) v[i] = std::fabs(X_[i * size_t(N_) / sample * D + d] - mu_[d]);
        const size_t h = size_t(double(sample) * 0.9995);
        std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(h), v.end());
        step_[d] = std::max(v[h] * 1.05f / 127.0f, 1e-30f);
      }
    });
    std::vector<double> s1(size_t(std::max(1, T)), 0.0), s2 = s1, s3 = s1;
    std::vector<std::vector<double>> s4(s1.size(), std::vector<double>(Dp / 16, 0.0));
    parallel_for(size_t(N_), T, 1024, [&](size_t a, size_t b, int t) {
      std::vector<double> g2(Dp / 16);
      for (size_t i = a; i < b; ++i) {
        std::fill(g2.begin(), g2.end(), 0.0);
        double f2 = 0, sum = 0, sq = 0;
        for (size_t d = 0; d < D; ++d) {
          const double y = double(X_[i * D + d]) - mu_[d], q = std::min(127.0, std::max(-127.0, std::nearbyint(y / step_[d]))), f = y - q * double(step_[d]);
          c_[i * Dp + d] = i8(q);
          f2 += f * f;
          sum += std::fabs(q);
          sq += q * q;
          g2[Queries8::group(int(d))] += q * q;
        }
        for (size_t g = 0; g < g2.size(); ++g) s4[size_t(t)][g] = std::max(s4[size_t(t)][g], g2[g]);
        err_[i] = up_f32(std::sqrt(f2) * (1 + 1e-12) + 1e-14 * ymax_);
        s1[size_t(t)] = std::max(s1[size_t(t)], sum);
        s2[size_t(t)] = std::max(s2[size_t(t)], sq);
        s3[size_t(t)] = std::max(s3[size_t(t)], double(err_[i]));
      }
    });
    sum_max_ = *std::max_element(s1.begin(), s1.end());
    norm_max_ = std::sqrt(*std::max_element(s2.begin(), s2.end())) * (1 + 1e-12);
    err_max_ = *std::max_element(s3.begin(), s3.end());
    group_norm_.assign(Dp / 16, 0.0f);
    for (const auto& v : s4) for (size_t g = 0; g < v.size(); ++g) group_norm_[g] = std::max(group_norm_[g], up_f32(std::sqrt(v[g])));
  }

  struct Q { ABuf<i16> a; TopK t; };
  void search(const float* q, int k, std::vector<Hit>& out, Q& s) const {
    const size_t D = size_t(D_), Dp = size_t(Dp_);
    const double qn = norm_up(q, D_), e64 = dot_f64_err(D_) * qn * xmax_;
    double m = 0;
    for (size_t d = 0; d < D; ++d) m = std::max(m, std::fabs(double(q[d]) * step_[d]));
    const double unit = m > 0 ? m / 32000 : 1;
    if (s.a.size() < Dp) s.a.resize(Dp);
    for (size_t d = 0; d < Dp; ++d) s.a[d] = d < D ? i16(std::nearbyint(double(q[d]) * step_[d] / unit)) : i16(0);
    const double base = dot_f64(q, mu_.data(), D_) + 1e-12 * qn * (mu_norm_ + ymax_) + 0.5001 * unit * sum_max_;
    s.t.reset(std::min(k, N_));
    for (size_t i = 0; i < size_t(N_); ++i) {
      const i8* r = &c_[i * Dp];
      __builtin_prefetch(r + 2048);
      __builtin_prefetch(r + 2112);
      if (base + unit * double(dot_i8i16(r, s.a.data(), Dp_)) + qn * err_[i] < s.t.theta()) continue;
      const double v = dot_f64(q, X_ + i * D, D_);
      s.t.offer(u32(i), v - e64, v + e64);
    }
    s.t.finish(q, X_, D_, out);
  }

  // The query in steps of `unit`: q_d s_d = unit a_d + g_d. Then
  //   <q,x> = <q,mu> + unit <a,c> + <g,c> + <q,f>  <=  <q,mu> + unit <a,c> + |g| max|c| + |q| |f|.
  void batch(const float* Qs, int nq, int k, std::vector<std::vector<Hit>>& out, int threads) const {
    struct Group { const float* q; double qn, base, unit, e64, margin, theta; float rho, tau; TopK t; };
    constexpr int most = 512;
    const int group = queries_per_task(nq, threads), nb = std::min(most, packed_rows(Dp_));
    const size_t D = size_t(D_), Dp = size_t(Dp_);
    out.assign(size_t(nq), {});
    parallel_for(size_t(nq), threads, size_t(group), [&](size_t a, size_t b, int) {
      alignas(64) i32 ip[Queries8::TILE * most] = {};
      int hit[most];
      std::vector<Group> s(static_cast<size_t>(group));
      Queries8 A;
      for (size_t g = a; g < b; g += size_t(group)) {
        const int m = int(std::min(size_t(group), b - g));
        A.reset(m, Dp_);
        for (int i = 0; i < m; ++i) {
          Group& x = s[size_t(i)];
          x.q = Qs + (g + size_t(i)) * D;
          x.qn = norm_up(x.q, D_);
          x.e64 = dot_f64_err(D_) * x.qn * xmax_;
          double top = 0, g2 = 0, w2 = 0;
          for (size_t d = 0; d < D; ++d) top = std::max(top, std::fabs(double(x.q[d]) * step_[d]));
          x.unit = std::max(top / Queries8::MAX, least_unit(Dp_, [&](int d) { return d < D_ ? double(x.q[d]) * step_[size_t(d)] : 0.0; }, group_norm_));
          if (!(x.unit > 0)) x.unit = 1;
          for (size_t d = 0; d < D; ++d) {
            const double w = double(x.q[d]) * step_[d], v = std::nearbyint(w / x.unit), e = w - x.unit * v;
            A.set(i, int(d), i8(v));
            g2 += e * e;
            w2 += w * w;
          }
          x.base = dot_f64(x.q, mu_.data(), D_) + 1e-12 * x.qn * (mu_norm_ + ymax_) + (std::sqrt(g2) * (1 + 1e-12) + 1e-14 * std::sqrt(w2)) * norm_max_;
          x.rho = up_f32(x.qn / x.unit);
          x.margin = 4e-7 * (Queries8::LIMIT * double(Dp_) + double(x.rho) * err_max_);   // FP32 rounding in at_least
          x.t.reset(std::min(k, N_));
          x.theta = x.t.theta();
          x.tau = -std::numeric_limits<float>::infinity();
        }
        for (int j = 0; j < N_; j += nb) {
          const int c = std::min(nb, N_ - j);
          const size_t lines = size_t(std::min(nb, N_ - j - c)) * Dp / 64, share = (lines + A.turns() - 1) / A.turns();   // of the next block
          const float* const err = &err_[size_t(j)];
          size_t u = 0;
          product_i8(A, &c_[size_t(j) * Dp], Dp, c, ip, size_t(most), [&](int q) {
            for (int i = q; i < std::min(q + Queries8::TILE, m); ++i) {
              Group& x = s[size_t(i)];
              if (x.t.theta() != x.theta) { x.theta = x.t.theta(); x.tau = float((x.theta - x.base) / x.unit - x.margin); }
              const int hits = at_least<1>(ip + (i - q) * most, &err, &x.rho, c, x.tau, hit);
              for (int t = 0; t < hits; ++t) {
                const double v = dot_f64(x.q, X_ + size_t(j + hit[t]) * D, D_);
                x.t.offer(u32(j + hit[t]), v - x.e64, v + x.e64);
              }
            }
            const size_t v = std::min(lines, u + share);
            fetch<2>(&c_[size_t(j + c) * Dp], u * 64, v * 64);
            u = v;
          });
        }
        for (int i = 0; i < m; ++i) s[size_t(i)].t.finish(s[size_t(i)].q, X_, D_, out[g + size_t(i)]);
      }
    });
  }
};

// (b) exact inverted file with the triangle inequality, and (c) progressive Cauchy-Schwarz pruning on rotated FP32
// coordinates (FEXIPRO's SVD step / Panorama's level bound). Both use the engine's own lists, list order and thresholds.
struct ListBaseline {
  const Index* ix = nullptr; int D = 0, P = 0; ABuf<float> XL; std::vector<u32> pos, ids; std::vector<float> al, rp; std::vector<double> cn; ABuf<float> cen;   // list-ordered vectors, x = al * c/|c| + r, |r| = rp
  std::vector<int> cut; ABuf<float> ZL, tn;   // rotated coordinates in list order, tail norm after every cut
  // triangle: what ivf_ti needs; cauchy: what progressive needs. Each holds its own copy of the corpus.
  void build(const Index& i, int T, bool triangle, bool cauchy) {
    ix = &i; D = i.D; P = i.P; const int nl = i.nlist; pos.assign(nl + 1, 0); for (int l = 0; l < nl; ++l) pos[l + 1] = pos[l] + i.lsize[l]; ids.resize(i.N); XL.resize(triangle ? size_t(i.N) * D : 0); al.resize(i.N); rp.resize(i.N); cen.resize(size_t(nl) * D); cn.resize(nl);
    cut.clear(); for (int c = 32; c < P; c = c < 128 ? c * 2 : c + 128) cut.push_back(c); cut.push_back(P); const int nc = int(cut.size()); ZL.resize(cauchy ? size_t(i.N) * P : 0); tn.resize(cauchy ? size_t(i.N) * nc : 0);
    parallel_for(nl, T, 1, [&](size_t a, size_t b, int) { std::vector<double> y(D), z(P); for (size_t l = a; l < b; ++l) { const u32 n = i.lsize[l]; std::vector<double> m(D, 0.0); const size_t p0 = size_t(i.lstart[l]) * 32; for (u32 v = 0; v < n; ++v) { const float* x = i.X + size_t(i.id[p0 + v]) * D; for (int d = 0; d < D; ++d) m[d] += x[d]; } double s = 0; for (int d = 0; d < D; ++d) { cen[l * D + d] = float(n ? m[d] / n : 0); s += double(cen[l * D + d]) * cen[l * D + d]; } cn[l] = std::sqrt(s);
      std::vector<std::pair<double, u32>> o(n); for (u32 v = 0; v < n; ++v) { const float* x = i.X + size_t(i.id[p0 + v]) * D; const double p = cn[l] > 0 ? dot_f64(x, &cen[l * D], D) / cn[l] : 0, q = dot_f64(x, x, D); o[v] = {std::sqrt(std::max(0.0, q - p * p + 1e-12 * q)), i.id[p0 + v]}; } std::sort(o.begin(), o.end(), [](const auto& x, const auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
      for (u32 v = 0; v < n; ++v) { const size_t t = pos[l] + v; const float* x = i.X + size_t(o[v].second) * D; ids[t] = o[v].second; if (triangle) std::memcpy(&XL[t * D], x, size_t(D) * 4); al[t] = float(cn[l] > 0 ? dot_f64(x, &cen[l * D], D) / cn[l] : 0); rp[t] = up_f32(o[v].first * (1 + 1e-6) + 1e-7 * i.xmax);
        if (!cauchy) continue;
        double yy = 0, zz = 0; for (int d = 0; d < D; ++d) { y[d] = double(x[d]) - i.mu[d]; yy += y[d] * y[d]; } for (int k = 0; k < P; ++k) { z[k] = dot_fd(&i.W[size_t(k) * D], y.data(), D); zz += z[k] * z[k]; ZL[t * P + k] = float(z[k]); } double r = std::max(0.0, yy * (1 + 1e-12) - zz * (1 - 1e-12) * (1 - i.eta)); int e = P; for (int c = nc - 1; c >= 0; --c) { for (; e > cut[c]; --e) r += z[e - 1] * z[e - 1]; tn[t * nc + c] = up_f32(std::sqrt(r) * (1 + 1e-7) + 1e-7 * i.ymax); } } } });
  }
  struct S { TopK t; std::vector<u32> o; std::vector<double> b, u; std::vector<float> uf; u64 full = 0, dims = 0; };
  void order(const float* q, S& s, bool rot) const { const int nl = ix->nlist; s.b.resize(nl); if (rot) { std::vector<double> qd(q, q + D); s.u.resize(P); s.uf.resize(P); for (int k = 0; k < P; ++k) { s.u[k] = dot_fd(&ix->W[size_t(k) * D], qd.data(), D); s.uf[k] = float(s.u[k]); } for (int l = 0; l < nl; ++l) s.b[l] = dot_fd(&ix->G[size_t(l) * P], s.u.data(), P); } else for (int l = 0; l < nl; ++l) s.b[l] = dot_f64(q, &cen[size_t(l) * D], D); s.o.resize(nl); std::iota(s.o.begin(), s.o.end(), 0u); std::sort(s.o.begin(), s.o.end(), [&](u32 a, u32 b) { return s.b[a] != s.b[b] ? s.b[a] > s.b[b] : a < b; }); }
  void ivf_ti(const float* q, int k, std::vector<Hit>& out, S& s) const {
    const double qn = norm_up(q, D), e64 = dot_f64_err(D) * qn * ix->xmax, e32 = dot_f32_err(D) * qn * ix->xmax; s.t.reset(std::min(k, ix->N)); order(q, s, false);
    for (u32 l : s.o) { const u32 a = pos[l], b = pos[l + 1]; if (a == b) continue; const double c = cn[l] > 0 ? s.b[l] / cn[l] : 0, qp = std::sqrt(std::max(0.0, qn * qn - c * c * (1 - 1e-12))) + 1e-7 * qn, sl = 1e-6 * qn * ix->xmax;
      for (u32 t = a; t < b; ++t) { if (c * al[t] + qp * rp[t] + sl < s.t.theta()) continue; ++s.full; const float v = dot_f32(q, &XL[size_t(t) * D], D); if (double(v) + e32 >= s.t.theta()) { const double w = dot_f64(q, &XL[size_t(t) * D], D); s.t.offer(ids[t], w - e64, w + e64); } } }
    s.t.finish(q, ix->X, D, out);
  }
  void progressive(const float* q, int k, std::vector<Hit>& out, S& s) const {
    const double qn = norm_up(q, D), e64 = dot_f64_err(D) * qn * ix->xmax; s.t.reset(std::min(k, ix->N)); order(q, s, true); const int nc = int(cut.size()); double uu = 0; for (double v : s.u) uu += v * v; double r = std::max(0.0, qn * qn * (1 + 1e-12) - uu * (1 - 1e-12) * (1 - ix->eta)); std::vector<double> qt(nc); int e = P; for (int c = nc - 1; c >= 0; --c) { for (; e > cut[c]; --e) r += s.u[e - 1] * s.u[e - 1]; qt[c] = std::sqrt(r) * (1 + 1e-7) + 1e-7 * qn; }
    const double base = dot_f64(q, ix->mu.data(), D) + (1.01 * ix->eta + 1e-6 + dot_f32_err(P)) * qn * (ix->ymax + ix->mu_norm);
    for (u32 l : s.o) for (u32 t = pos[l]; t < pos[l + 1]; ++t) { const float* z = &ZL[size_t(t) * P]; const float* w = &tn[size_t(t) * nc]; double p = 0; int d = 0, c = 0; for (; c < nc; ++c) { p += dot_f32(s.uf.data() + d, z + d, cut[c] - d); s.dims += u64(cut[c] - d); d = cut[c]; if (base + p + qt[c] * w[c] < s.t.theta()) break; } if (c == nc) { ++s.full; const u32 id = ids[t]; const double x = dot_f64(q, ix->X + size_t(id) * D, D); s.t.offer(id, x - e64, x + e64); } }
    s.t.finish(q, ix->X, D, out);
  }
};
}  // namespace cv
