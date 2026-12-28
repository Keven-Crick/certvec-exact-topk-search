// certvec: index structure and construction.
// SPDX-License-Identifier: Apache-2.0
//
// Contract. For finite FP32 vectors with norms below 1e17 and any finite FP32 query, search() and search_batch() (search.hpp) return
// the k vectors with the largest exact real inner product <q,x>, ties broken by the smaller id. A vector is skipped only when a
// certified upper bound on <q,x> is strictly below a certified lower bound on the k-th best exact score, so no true result can be
// lost. The argument is written out in SOUNDNESS.md and proved for exact arithmetic in lean/.
#pragma once
#include "int8.hpp"
#include "kernels.hpp"

namespace cv {

struct BuildOpt {
  int nlist = 0;                            // inverted lists (0: automatic, a power of two near N/500)
  int rot = 0;                              // rotated coordinates to keep (0: automatic)
  std::vector<int> nib;                     // 4-bit codes per progressive level, multiples of 4 (empty: automatic)
  int nb = 4;                               // residual-norm blocks per level, multiple of 4
  int head = 0;                             // length of the first part of the INT8 rows, a multiple of 32 (0: automatic)
  int threads = 1;
  u64 seed = 1;
  int train = 65536;                        // training sample
};

// One progressive code level. Codes of all levels add up to the reconstruction; every level has its own set of
// residual-norm cells, so the scan may stop after any level.
struct Level {
  int M = 0, NB = 0;                        // code nibbles, norm nibbles
  std::vector<int> g, at, dim;              // group size; offset into dim (and 16 * offset into book); dimensions
  std::vector<float> book;                  // for every coded dimension 16 values (one per codeword)
  std::vector<float> freq;                  // M x 16: how often each code occurs in the training sample
  std::vector<int> blk;                     // norm block of each rotated coordinate; entry P is the tail
  std::vector<float> lev;                   // NB x 16 ascending upper edges of the norm cells
  size_t stride = 0;                        // bytes per block of 32 vectors
  ABuf<u8> code;
};

class Index {
 public:
  static constexpr u32 NOID = 0xffffffffu;
  static constexpr double EPS = 1e-10;      // rounding allowance of the FP64 rotation, relative to ||y|| (D <= 4096)
  static constexpr int HDR = 32;            // bytes of row header: F, T1, T2 as FP32

  int N = 0, D = 0;                         // vectors, dimensions
  int P = 0, Pp = 0;                        // rotated coordinates that are kept; the same rounded up to a multiple of 32
  int nlist = 0;
  int c1 = 0;                               // length of the first part of the INT8 rows, a multiple of 32
  int heavy = 0;                            // coordinate of that part with the largest weight (usually the corpus mean)
  const float* X = nullptr;                 // original vectors, not owned
  std::vector<float> mu;                    // corpus mean
  double mu_norm = 0, xmax = 0, ymax = 0;   // upper bounds: ||mu||, max ||x||, max ||x - mu||
  double eta = 0;                           // >= Frobenius norm of W W^T - I
  double b1max = 0;                         // max over rows of Sum |INT8 code|
  double head_norm = 0;                     // max over rows of the norm of the first c1 codes without the heavy one
  std::vector<float> group_norm;            // the same for every group of 16 of them (Queries8::group in int8.hpp)
  ABuf<float> W;                            // P x D rotation, nearly orthonormal rows
  ABuf<float> G;                            // nlist x P list centres in rotated coordinates
  std::vector<u32> lstart, lsize;           // first block, number of vectors per list
  ABuf<u32> id;                             // position -> original id
  std::vector<Level> lv;
  std::vector<float> s8;                    // INT8 step per rotated coordinate
  size_t rstride = 0;
  ABuf<u8> rows;                            // per position: header, Pp INT8 codes of the list residual
  std::vector<double> lamx, lamq;           // mean energies of residuals and queries (entry P: tail)
  double build_s = 0;

  size_t code_bytes() const { size_t s = 0; for (auto& l : lv) s += l.code.bytes(); return s; }
  size_t row_bytes() const { return rows.bytes(); }
  size_t aux_bytes() const { return W.bytes() + G.bytes() + id.bytes(); }

  void build(const float* X_, int N_, int D_, const BuildOpt& o);

  // Bit allocation. Codes of 4 bits are given to groups of 1..16 coordinates so that the certified slack
  // Sum_i sqrt(E[q_i^2] E[e_i^2]) is minimal (not the mean squared error). v is sorted in descending order.
  static std::vector<int> allocate(const std::vector<double>& v, int M) {
    static const int gs[5] = {1, 2, 4, 8, 16};
    static const double dl[5] = {0.0115, 0.118, 0.345, 0.585, 0.765};   // relative distortion of 16 codewords
    const int n = int(v.size());
    std::vector<double> cv(n + 1, 0.0), f(n + 1, 1e300), nf;
    for (int i = 0; i < n; ++i) cv[i + 1] = cv[i] + v[i];
    std::vector<std::vector<u8>> ch(M, std::vector<u8>(n + 1, 0));
    f[0] = 0;
    for (int m = 0; m < M; ++m) {
      nf.assign(n + 1, 1e300);
      for (int t = 0; t < 5; ++t) for (int i = gs[t]; i <= n; ++i) {
        const double c = f[i - gs[t]] + (cv[i] - cv[i - gs[t]]) * std::sqrt(dl[t]);
        if (c < nf[i]) { nf[i] = c; ch[m][i] = u8(gs[t]); }
      }
      f.swap(nf);
    }
    int b = -1; double best = 1e299;
    for (int i = 0; i <= n; ++i) if (f[i] < 1e299 && f[i] + cv[n] - cv[i] < best) { best = f[i] + cv[n] - cv[i]; b = i; }
    std::vector<int> r;
    if (b < 0) return r;
    for (int m = M - 1; m >= 0; --m) { const int g = ch[m][b]; r.push_back(g); b -= g; }
    std::reverse(r.begin(), r.end());
    return r;
  }

  // Norm blocks: coordinates sorted by E[e^2]/E[q^2], then the contiguous partition that minimises Sum_b sqrt(Q_b E_b).
  static std::vector<int> partition(const std::vector<double>& q, const std::vector<double>& e, int NB) {
    const int n = int(q.size());
    std::vector<int> od(n); std::iota(od.begin(), od.end(), 0);
    std::stable_sort(od.begin(), od.end(), [&](int a, int b) { return e[a] * q[b] < e[b] * q[a]; });
    std::vector<double> cq(n + 1, 0.0), ce(n + 1, 0.0), f(n + 1, 1e300), nf;
    for (int i = 0; i < n; ++i) { cq[i + 1] = cq[i] + q[od[i]]; ce[i + 1] = ce[i] + e[od[i]]; }
    std::vector<std::vector<int>> ch(NB, std::vector<int>(n + 1, 0));
    f[0] = 0;
    for (int b = 0; b < NB; ++b) {
      nf.assign(n + 1, 1e300); if (f[0] < 1e299) nf[0] = f[0];   // empty blocks are allowed
      for (int j = 1; j <= n; ++j) for (int i = 0; i <= j; ++i) {
        const double c = f[i] + std::sqrt((cq[j] - cq[i]) * (ce[j] - ce[i]));
        if (c < nf[j]) { nf[j] = c; ch[b][j] = i; }
      }
      f.swap(nf);
    }
    std::vector<int> blk(n); int hi = n;
    for (int b = NB - 1; b >= 0; --b) { const int lo = hi ? ch[b][hi] : 0; for (int i = lo; i < hi; ++i) blk[od[i]] = b; hi = lo; }
    return blk;
  }

  // 16 ascending upper edges with the smallest mean overshoot; the last edge is the maximum of v.
  static void norm_levels(std::vector<float>& v, float* lev) {
    std::sort(v.begin(), v.end());
    const int B = 256; const size_t n = v.size();
    std::vector<double> x(B), f(B + 1, 1e300), nf;
    for (int i = 0; i < B; ++i) x[i] = v[std::max<size_t>(1, n * size_t(i + 1) / B) - 1];
    std::vector<std::vector<int>> ch(16, std::vector<int>(B + 1, 0));
    f[0] = 0;
    for (int b = 0; b < 16; ++b) {
      nf.assign(B + 1, 1e300);
      for (int j = 1; j <= B; ++j) for (int i = 0; i < j; ++i) { const double c = f[i] + (j - i) * x[j - 1]; if (c < nf[j]) { nf[j] = c; ch[b][j] = i; } }
      f.swap(nf);
    }
    int j = B;
    for (int b = 15; b >= 0; --b) { lev[b] = float(x[j - 1]); j = ch[b][j]; }
  }

  // 16 codewords for n points of dimension g (points stored contiguously); book[d*16 + k]
  static void kmeans16(const std::vector<float>& z, int n, int g, float* book, Rng& rng) {
    if (g == 1) {   // one-dimensional Lloyd iteration on sorted data
      std::vector<float> v(z.begin(), z.begin() + n); std::sort(v.begin(), v.end());
      std::vector<double> c(n + 1, 0.0); for (int i = 0; i < n; ++i) c[i + 1] = c[i] + v[i];
      double m[16]; for (int k = 0; k < 16; ++k) m[k] = v[size_t(n) * (2 * k + 1) / 32];
      for (int it = 0; it < 60; ++it) {
        int a = 0;
        for (int k = 0; k < 16; ++k) {
          const int b = k == 15 ? n : int(std::upper_bound(v.begin() + a, v.end(), float((m[k] + m[k + 1]) / 2)) - v.begin());
          if (b > a) m[k] = (c[b] - c[a]) / (b - a);
          a = std::max(a, b);
        }
      }
      for (int k = 0; k < 16; ++k) book[k] = float(m[k]);
      return;
    }
    for (int k = 0; k < 16; ++k) { const float* p = &z[rng.below(n) * g]; for (int d = 0; d < g; ++d) book[d * 16 + k] = p[d]; }
    for (int it = 0; it < 16; ++it) {
      double s[16][16] = {}; int cnt[16] = {}; float worst = -1; int wi = 0;
      for (int i = 0; i < n; ++i) {
        const float* p = &z[size_t(i) * g]; float dist; const int b = nearest(p, book, g, dist);
        ++cnt[b]; for (int d = 0; d < g; ++d) s[b][d] += p[d];
        if (dist > worst) { worst = dist; wi = i; }
      }
      for (int k = 0; k < 16; ++k) for (int d = 0; d < g; ++d) book[d * 16 + k] = cnt[k] ? float(s[k][d] / cnt[k]) : z[size_t(wi) * g + d];
    }
  }
  static int nearest(const float* p, const float* book, int g, float& dist) {
    float ds[16] = {};
    for (int d = 0; d < g; ++d) for (int k = 0; k < 16; ++k) { const float t = p[d] - book[d * 16 + k]; ds[k] += t * t; }
    int b = 0; for (int k = 1; k < 16; ++k) if (ds[k] < ds[b]) b = k;
    dist = ds[b]; return b;
  }

  // subtract the chosen codewords of one level from the residual r (FP64), optionally report the codes
  static void encode_level(const Level& L, double* r, u8* out) {
    float p[16];
    for (int j = 0; j < L.M; ++j) {
      const int g = L.g[j], a = L.at[j]; const float* book = &L.book[size_t(a) * 16];
      for (int d = 0; d < g; ++d) p[d] = float(r[L.dim[a + d]]);
      float dist; const int b = nearest(p, book, g, dist);
      for (int d = 0; d < g; ++d) r[L.dim[a + d]] -= double(book[d * 16 + b]);
      if (out) out[j] = u8(b);
    }
  }

 private:
  using Vec = std::vector<double>;
  void make_rotation(const ABuf<float>& R, const ABuf<float>& Y, int n, const BuildOpt& o);
  void certify_rotation(int T);
  void rotate(const std::vector<u32>& m, Vec& z, Vec& y2) const;
  static void mini_clusters(const float* z, int n, int d, int stride, std::vector<u32>& order, Rng& rng);
  void train_level(Level& L, int M, int NB, Vec& Z, int n, double tail, u64 seed, int T) const;
  void choose_head(const Vec& Z, const Vec& tails, int n, const std::vector<int>& tl, const std::vector<int>& tp, int fixed, int T);
  void encode_list(int l, int nn, ABuf<float>& en, double& ym, double& b1, double& hn, Vec& gn);
};

inline void Index::build(const float* X_, int N_, int D_, const BuildOpt& o) {
  const double t0 = now();
  X = X_; N = N_; D = D_;
  if (N < 1 || D < 4 || D > 4096) throw std::invalid_argument("certvec: need N >= 1 and 4 <= D <= 4096");
  if (o.nb < 4 || o.nb > 64 || (o.nb & 3)) throw std::invalid_argument("certvec: norm blocks per level must be a multiple of 4");
  if (o.head < 0 || (o.head & 31)) throw std::invalid_argument("certvec: the first part of the rows must be a multiple of 32");
  std::vector<int> nib = o.nib; if (nib.empty()) nib = D <= 512 ? std::vector<int>{96, 32, 32, 32} : std::vector<int>{96, 64, 64, 64};
  { size_t tables = 0; for (int M : nib) tables += size_t(std::max(M, 0)) + size_t(o.nb); if (nib.size() > 8 || tables > 4096) throw std::invalid_argument("certvec: need 1 to 8 levels and at most 4096 code tables"); }
  const int T = std::max(1, o.threads); Rng rng(o.seed);

  // Input validation, mean, largest norm.
  std::vector<std::vector<double>> sm(T, std::vector<double>(D, 0.0)); std::vector<double> mx(T, 0.0); std::atomic<bool> bad{false};
  parallel_for(N, T, 4096, [&](size_t a, size_t b, int t) {
    for (size_t i = a; i < b; ++i) { const float* x = X + i * D; double s = 0; for (int d = 0; d < D; ++d) { const double v = x[d]; s += v * v; sm[t][d] += v; } if (!std::isfinite(s)) bad = true; mx[t] = std::max(mx[t], s); }
  });
  if (bad) throw std::domain_error("certvec: the corpus contains a non-finite value");
  mu.assign(D, 0.0f); for (int d = 0; d < D; ++d) { double s = 0; for (auto& v : sm) s += v[d]; mu[d] = float(s / N); }
  mu_norm = norm_up(mu.data(), D); xmax = std::sqrt(*std::max_element(mx.begin(), mx.end())) * (1 + 1e-12) + 1e-300;
  if (!(xmax < 1e17)) throw std::domain_error("certvec: vector norms of 1e17 and above are not supported");   // the training sums squares in FP32: at most 1024 (4 xmax)^2

  // Centred training sample.
  const int ns = std::min(N, std::max(16, o.train));
  ABuf<float> S(size_t(ns) * D);
  { std::vector<u32> pick(ns); for (int i = 0; i < ns; ++i) pick[i] = u32(u64(i) * u64(N) / u64(ns));
    parallel_for(ns, T, 512, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) for (int d = 0; d < D; ++d) S[i * D + d] = X[size_t(pick[i]) * D + d] - mu[d]; }); }

  // Inverted lists: k-means in the original space. Rounding is irrelevant here, any assignment is sound.
  nlist = o.nlist; if (nlist <= 0) { nlist = 1; while (nlist * 2 <= N / 500 && nlist < 65536) nlist *= 2; }
  nlist = std::min(nlist, std::max(1, ns / 8));
  ABuf<float> C(size_t(nlist) * D); std::vector<float> cn(nlist);
  auto assign = [&](const float* A, size_t n, bool centre, std::vector<u32>& out) {
    for (int j = 0; j < nlist; ++j) cn[j] = 0.5f * dot_f32(&C[size_t(j) * D], &C[size_t(j) * D], D);
    out.assign(n, 0); if (nlist == 1) return;
    parallel_for(n, T, 96, [&](size_t a, size_t b, int) {
      std::vector<float> tmp, ip((b - a) * nlist); const float* Y = A + a * D;
      if (centre) { tmp.resize((b - a) * D); for (size_t i = a; i < b; ++i) for (int d = 0; d < D; ++d) tmp[(i - a) * D + d] = A[i * D + d] - mu[d]; Y = tmp.data(); }
      for (int j = 0; j < nlist; j += 24) ip_block(Y, int(b - a), &C[size_t(j) * D], std::min(24, nlist - j), D, &ip[j], nlist);
      for (size_t i = 0; i < b - a; ++i) { const float* r = &ip[i * nlist]; int bj = 0; float bv = -std::numeric_limits<float>::infinity(); for (int j = 0; j < nlist; ++j) if (r[j] - cn[j] > bv) { bv = r[j] - cn[j]; bj = j; } out[a + i] = u32(bj); }
    });
  };
  std::vector<u32> as(ns, 0);
  if (nlist > 1) {
    std::vector<u32> p(ns); std::iota(p.begin(), p.end(), 0u);
    for (int i = 0; i < nlist; ++i) { std::swap(p[i], p[i + rng.below(ns - i)]); std::memcpy(&C[size_t(i) * D], &S[size_t(p[i]) * D], D * sizeof(float)); }
    std::vector<double> cs; std::vector<u32> cc;
    for (int it = 0; it < 10; ++it) {
      assign(S.data(), ns, false, as); cs.assign(size_t(nlist) * D, 0.0); cc.assign(nlist, 0);
      for (int i = 0; i < ns; ++i) { ++cc[as[i]]; double* r = &cs[size_t(as[i]) * D]; const float* s = &S[size_t(i) * D]; for (int d = 0; d < D; ++d) r[d] += s[d]; }
      for (int j = 0; j < nlist; ++j) { if (cc[j]) for (int d = 0; d < D; ++d) C[size_t(j) * D + d] = float(cs[size_t(j) * D + d] / cc[j]); else std::memcpy(&C[size_t(j) * D], &S[size_t(rng.below(ns)) * D], D * sizeof(float)); }
    }
  }

  S = ABuf<float>();

  // Assignment of the whole corpus and list layout.
  std::vector<u32> al; assign(X, N, true, al);
  lsize.assign(nlist, 0); for (u32 a : al) ++lsize[a];
  lstart.assign(nlist + 1, 0); for (int l = 0; l < nlist; ++l) lstart[l + 1] = lstart[l] + (lsize[l] + 31) / 32;
  std::vector<std::vector<u32>> mem(nlist); for (int l = 0; l < nlist; ++l) mem[l].reserve(lsize[l]);
  for (int i = 0; i < N; ++i) mem[al[i]].push_back(u32(i));

  // Training lists: complete lists, so that residuals are taken to the final list means.
  std::vector<int> tl; int nt = 0;
  { std::vector<int> p(nlist); std::iota(p.begin(), p.end(), 0); for (int i = 0; i < nlist && nt < ns; ++i) { std::swap(p[i], p[i + int(rng.below(nlist - i))]); if (lsize[p[i]]) { tl.push_back(p[i]); nt += int(lsize[p[i]]); } } }
  std::vector<int> tp(tl.size() + 1, 0); for (size_t i = 0; i < tl.size(); ++i) tp[i + 1] = tp[i] + int(lsize[tl[i]]);
  { ABuf<float> Y(size_t(nt) * D), R(size_t(nt) * D);   // centred vectors and their residuals to the list means
    parallel_for(tl.size(), T, 1, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) {
      const auto& m = mem[tl[i]]; const int n = int(m.size()); float* y = &Y[size_t(tp[i]) * D]; float* r = &R[size_t(tp[i]) * D]; std::vector<double> mean(D, 0.0);
      for (int v = 0; v < n; ++v) for (int d = 0; d < D; ++d) { const float t = X[size_t(m[v]) * D + d] - mu[d]; y[size_t(v) * D + d] = t; mean[d] += t; }
      for (int v = 0; v < n; ++v) for (int d = 0; d < D; ++d) r[size_t(v) * D + d] = float(y[size_t(v) * D + d] - mean[d] / n); } });
    make_rotation(R, Y, nt, o); }

  // Pass 1: rotate every list, keep its centre, place similar vectors in the same block of 32.
  const size_t nbk = lstart[nlist]; id.resize(nbk * 32); std::fill(id.data(), id.data() + nbk * 32, NOID); G.resize(size_t(nlist) * P);
  parallel_for(nlist, T, 1, [&](size_t la, size_t lb, int) { for (size_t l = la; l < lb; ++l) {
    const auto& m = mem[l]; const int n = int(m.size()); if (!n) continue; Vec z, y2; rotate(m, z, y2); float* g = &G[l * P];
    for (int k = 0; k < P; ++k) { double s = 0; for (int i = 0; i < n; ++i) s += z[size_t(i) * P + k]; g[k] = float(s / n); }
    const int pd = std::min(P, 160); std::vector<float> zf(size_t(n) * pd); for (int i = 0; i < n; ++i) for (int k = 0; k < pd; ++k) zf[size_t(i) * pd + k] = float(z[size_t(i) * P + k] - g[k]);
    std::vector<u32> od; Rng rg(o.seed * 31 + l); mini_clusters(zf.data(), n, pd, pd, od, rg);
    for (int s = 0; s < n; ++s) id[size_t(lstart[l]) * 32 + s] = m[od[s]]; } });

  // Vector codes: every level is trained on what the previous ones leave.
  rstride = (HDR + size_t(Pp) + 63) / 64 * 64; lv.clear();
  { Vec Z(size_t(nt) * P), tails(nt); double tail = 0;   // residuals; squared norms of what the kept coordinates miss, and their mean
    parallel_for(tl.size(), T, 1, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) { const int l = tl[i], n = int(lsize[l]); const u32* q = &id[size_t(lstart[l]) * 32]; std::vector<u32> m(q, q + n); Vec z, y2; rotate(m, z, y2); for (int v = 0; v < n; ++v) { double zz = 0; for (int k = 0; k < P; ++k) { zz += z[size_t(v) * P + k] * z[size_t(v) * P + k]; Z[size_t(tp[i] + v) * P + k] = z[size_t(v) * P + k] - G[size_t(l) * P + k]; } tails[size_t(tp[i] + v)] = std::max(0.0, y2[v] - zz); } } });
    for (double v : tails) tail += v / nt;
    s8.assign(Pp, 1.0f);   // INT8 steps; rare outliers saturate and are covered by the stored error norm
    parallel_for(P, T, 4, [&](size_t a, size_t b, int) { std::vector<float> v(nt); for (size_t k = a; k < b; ++k) { for (int i = 0; i < nt; ++i) v[i] = float(std::fabs(Z[size_t(i) * P + k])); const size_t h = std::min<size_t>(nt - 1, size_t(nt * 0.9995)); std::nth_element(v.begin(), v.begin() + h, v.end()); s8[k] = std::max(v[h] * 1.05f / 127.0f, 1e-30f); } });
    choose_head(Z, tails, nt, tl, tp, o.head, T);
    for (int M : nib) { Level L; train_level(L, M, o.nb, Z, nt, tail, o.seed * 1000003 + lv.size() * 4099, T); lv.push_back(std::move(L)); } }

  // Pass 2: encode the corpus.
  rows.resize(nbk * 32 * rstride); int nn = 0; for (auto& L : lv) { L.code.resize(nbk * L.stride); nn += L.NB; }
  ABuf<float> en(nbk * 32 * nn); std::vector<double> ym(T, 0.0), b1(T, 0.0), hn(T, 0.0); std::vector<Vec> gn(T, Vec(c1 / 16, 0.0));
  parallel_for(nlist, T, 1, [&](size_t a, size_t b, int t) { for (size_t l = a; l < b; ++l) encode_list(int(l), nn, en, ym[t], b1[t], hn[t], gn[t]); });
  ymax = *std::max_element(ym.begin(), ym.end()); b1max = *std::max_element(b1.begin(), b1.end());
  head_norm = std::sqrt(*std::max_element(hn.begin(), hn.end())) * (1 + 1e-12);
  group_norm.assign(c1 / 16, 0.0f); for (const Vec& v : gn) for (size_t g = 0; g < v.size(); ++g) group_norm[g] = std::max(group_norm[g], up_f32(std::sqrt(v[g])));

  // Residual-norm cells: upper edges and 4-bit codes.
  int off = 0;
  for (auto& L : lv) {
    L.lev.assign(size_t(L.NB) * 16, 0.0f);
    parallel_for(L.NB, T, 1, [&](size_t a, size_t b, int) { for (size_t q = a; q < b; ++q) { std::vector<float> v; v.reserve(N); for (size_t p = 0; p < nbk * 32; ++p) if (id[p] != NOID) v.push_back(en[p * nn + off + q]); norm_levels(v, &L.lev[q * 16]); } });
    parallel_for(nbk, T, 256, [&](size_t a, size_t b, int) {
      for (size_t k = a; k < b; ++k) { u8* c = &L.code[k * L.stride + size_t(L.M) / 2 * 32];
        for (int q = 0; q < L.NB; ++q) for (int v = 0; v < 32; ++v) { const size_t p = k * 32 + v; if (id[p] == NOID) continue; const float e = en[p * nn + off + q]; int n = 0; while (n < 15 && L.lev[q * 16 + n] < e) ++n; c[(q / 2) * 32 + v] |= u8(n << (4 * (q & 1))); } } });
    off += L.NB;
  }
  build_s = now() - t0;
}

// Codebooks of one level. Z (n x P residuals) is replaced by the residuals after this level.
inline void Index::train_level(Level& L, int M, int NB, Vec& Z, int n, double tail, u64 seed, int T) const {
  if (M < 4 || (M & 3)) throw std::invalid_argument("certvec: nibbles per level must be a multiple of 4");
  auto energy = [&](Vec& e) { e.assign(P + 1, 0.0); std::vector<Vec> a(T, Vec(P, 0.0)); parallel_for(n, T, 1024, [&](size_t p, size_t q, int t) { for (size_t i = p; i < q; ++i) for (int k = 0; k < P; ++k) a[t][k] += Z[i * P + k] * Z[i * P + k]; }); for (auto& v : a) for (int k = 0; k < P; ++k) e[k] += v[k] / n; for (int k = 0; k < P; ++k) e[k] += 1e-30; e[P] = tail + 1e-30; };
  Vec e2; energy(e2); std::vector<int> od(P); std::iota(od.begin(), od.end(), 0);
  std::stable_sort(od.begin(), od.end(), [&](int a, int b) { return e2[a] * lamq[a] > e2[b] * lamq[b]; });
  Vec v(P); for (int k = 0; k < P; ++k) v[k] = std::sqrt(e2[od[k]] * lamq[od[k]]);
  L.g = allocate(v, std::min(M, P & ~3)); L.M = int(L.g.size()); if (L.M == 0) throw std::invalid_argument("certvec: dimension too small for the requested codes");
  int at = 0; for (int g : L.g) { L.at.push_back(at); for (int d = 0; d < g; ++d) L.dim.push_back(od[at + d]); at += g; } L.book.assign(size_t(at) * 16, 0.0f); const int ng = std::min(n, 24576);
  parallel_for(L.M, T, 1, [&](size_t a, size_t b, int) { for (size_t j = a; j < b; ++j) { Rng r(seed + j); const int g = L.g[j]; std::vector<float> t(size_t(ng) * g); for (int i = 0; i < ng; ++i) { const size_t s = size_t(i) * n / ng; for (int d = 0; d < g; ++d) t[size_t(i) * g + d] = float(Z[s * P + L.dim[L.at[j] + d]]); } kmeans16(t, ng, g, &L.book[size_t(L.at[j]) * 16], r); } });
  std::vector<std::vector<u32>> cnt(T, std::vector<u32>(size_t(L.M) * 16, 0));
  parallel_for(n, T, 256, [&](size_t a, size_t b, int t) { std::vector<u8> cd(L.M); for (size_t i = a; i < b; ++i) { encode_level(L, &Z[i * P], cd.data()); for (int j = 0; j < L.M; ++j) ++cnt[t][size_t(j) * 16 + cd[j]]; } });
  L.freq.assign(size_t(L.M) * 16, 0.0f); for (const auto& c : cnt) for (size_t j = 0; j < c.size(); ++j) L.freq[j] += float(c[j]) / float(n);
  L.NB = NB; L.stride = size_t(L.M + NB) / 2 * 32; energy(e2); L.blk = partition(lamq, e2, NB);
}

// z = W (x - mu) in FP64 for the listed vectors, y2 = ||x - mu||^2
inline void Index::rotate(const std::vector<u32>& m, Vec& z, Vec& y2) const {
  const size_t n = m.size(); z.resize(n * P); y2.resize(n); Vec y(size_t(16) * D);
  for (size_t a = 0; a < n; a += 16) { const size_t b = std::min(n, a + 16);
    for (size_t i = a; i < b; ++i) { const float* x = X + size_t(m[i]) * D; double s = 0; double* r = &y[(i - a) * D]; for (int d = 0; d < D; ++d) { r[d] = double(x[d]) - mu[d]; s += r[d] * r[d]; } y2[i] = s; }
    for (int k = 0; k < P; ++k) { const float* w = &W[size_t(k) * D]; for (size_t i = a; i < b; ++i) z[i * P + k] = dot_fd(w, &y[(i - a) * D], D); } }
}

// Order n points so that consecutive runs of 32 are compact: recursive bisection, then balanced nearest-centre passes.
inline void Index::mini_clusters(const float* z, int n, int d, int stride, std::vector<u32>& od, Rng& rng) {
  od.resize(n); std::iota(od.begin(), od.end(), 0u); if (n <= 32) return;
  std::vector<std::pair<int, int>> todo{{0, n}}; std::vector<double> v(d), mean(d), w(d); std::vector<std::pair<double, u32>> pr;
  while (!todo.empty()) { auto [a, b] = todo.back(); todo.pop_back(); const int m = b - a; if (m <= 32) continue;
    std::fill(mean.begin(), mean.end(), 0.0); for (int i = a; i < b; ++i) for (int k = 0; k < d; ++k) mean[k] += z[size_t(od[i]) * stride + k]; for (auto& t : mean) t /= m;
    for (auto& t : v) t = rng.gauss();
    for (int it = 0; it < 5; ++it) { std::fill(w.begin(), w.end(), 0.0); for (int i = a; i < b; ++i) { const float* p = z + size_t(od[i]) * stride; double s = 0; for (int k = 0; k < d; ++k) s += (p[k] - mean[k]) * v[k]; for (int k = 0; k < d; ++k) w[k] += s * (p[k] - mean[k]); } double nn = 0; for (double t : w) nn += t * t; if (!(nn > 0)) break; nn = 1 / std::sqrt(nn); for (int k = 0; k < d; ++k) v[k] = w[k] * nn; }
    pr.resize(m); for (int i = a; i < b; ++i) { const float* p = z + size_t(od[i]) * stride; double s = 0; for (int k = 0; k < d; ++k) s += p[k] * v[k]; pr[i - a] = {s, od[i]}; }
    const int h = ((m + 31) / 32 + 1) / 2 * 32; std::nth_element(pr.begin(), pr.begin() + h, pr.end()); for (int i = 0; i < m; ++i) od[a + i] = pr[i].second; todo.push_back({a, a + h}); todo.push_back({a + h, b}); }
  const int B = (n + 31) / 32; std::vector<float> c(size_t(B) * d), ds(size_t(n) * B); std::vector<int> lab(n), left(B); std::vector<std::pair<float, u32>> reg(n);
  for (int i = 0; i < n; ++i) lab[od[i]] = i / 32;
  for (int it = 0; it < 8; ++it) {
    std::vector<double> s(size_t(B) * d, 0.0); std::vector<int> cnt(B, 0); for (int i = 0; i < n; ++i) { ++cnt[lab[i]]; double* r = &s[size_t(lab[i]) * d]; for (int k = 0; k < d; ++k) r[k] += z[size_t(i) * stride + k]; }
    std::vector<float> h(B); for (int b = 0; b < B; ++b) { for (int k = 0; k < d; ++k) c[size_t(b) * d + k] = float(s[size_t(b) * d + k] / cnt[b]); h[b] = 0.5f * dot_f32(&c[size_t(b) * d], &c[size_t(b) * d], d); }
    for (int i = 0; i < n; ++i) { float* r = &ds[size_t(i) * B]; const float* a[1] = {z + size_t(i) * stride}; ip_row<1>(a, c.data(), B, d, r, B); float m1 = 1e38f, m2 = 1e38f; for (int b = 0; b < B; ++b) { r[b] = h[b] - r[b]; if (r[b] < m1) { m2 = m1; m1 = r[b]; } else if (r[b] < m2) m2 = r[b]; } reg[i] = {m1 - m2, u32(i)}; }
    std::sort(reg.begin(), reg.end()); for (int b = 0; b < B; ++b) left[b] = b + 1 == B ? n - 32 * (B - 1) : 32;
    int moved = 0; for (auto& [x, i] : reg) { (void)x; const float* r = &ds[size_t(i) * B]; int bb = -1; float bv = 1e38f; for (int b = 0; b < B; ++b) if (left[b] && r[b] < bv) { bv = r[b]; bb = b; } if (bb < 0) for (int b = 0; b < B && bb < 0; ++b) if (left[b]) bb = b; --left[bb]; moved += lab[i] != bb; lab[i] = bb; }
    if (moved * 100 < n) break;
  }
  std::vector<int> at(B); for (int b = 0; b < B; ++b) at[b] = b * 32; for (int i = 0; i < n; ++i) od[at[lab[i]]++] = u32(i);
}

// Rotation: the mean direction, then the principal axes of the list residuals in its complement, ordered by the
// certificate value sqrt(E[q_k^2] E[e_k^2]). The corpus serves as a stand-in for the query distribution.
inline void Index::make_rotation(const ABuf<float>& R, const ABuf<float>& Y, int n, const BuildOpt& o) {
  const int T = std::max(1, o.threads);
  Vec u0(D, 0.0); { double m2 = 0; for (float v : mu) m2 += double(v) * v; if (m2 > 0) for (int d = 0; d < D; ++d) u0[d] = mu[d] / std::sqrt(m2); else u0[0] = 1; }
  Vec A(size_t(D) * D, 0.0), w, V;
  { ABuf<float> Rt(size_t(D) * n);   // transposed residuals without their part along the mean
    parallel_for(n, T, 512, [&](size_t a, size_t b, int) { for (size_t i = a; i < b; ++i) { const float* r = &R[i * D]; double p = 0; for (int d = 0; d < D; ++d) p += r[d] * u0[d]; for (int d = 0; d < D; ++d) Rt[size_t(d) * n + i] = float(r[d] - p * u0[d]); } });
    parallel_for((D + 31) / 32, T, 1, [&](size_t a, size_t b, int) { for (size_t bi = a; bi < b; ++bi) { const int i0 = int(bi) * 32, i1 = std::min(D, i0 + 32); for (int s = 0; s < n; s += 1024) { const int m = std::min(1024, n - s); for (int j0 = 0; j0 < i1; j0 += 32) for (int i = i0; i < i1; ++i) for (int j = j0; j < std::min(j0 + 32, i + 1); ++j) A[size_t(i) * D + j] += dot_f32(&Rt[size_t(i) * n + s], &Rt[size_t(j) * n + s], m); } } }); }
  for (int i = 0; i < D; ++i) for (int j = 0; j < i; ++j) A[size_t(j) * D + i] = A[size_t(i) * D + j];
  for (auto& v : A) v /= n;
  eigh(A, D, w, V, T);
  // orthonormal basis B: u0 first, then the eigenvectors (one that collapses onto the previous ones is replaced)
  Vec B(size_t(D) * D); std::memcpy(B.data(), u0.data(), D * sizeof(double)); if (D > 1) std::memcpy(B.data() + D, V.data(), size_t(D - 1) * D * sizeof(double));
  Rng rng(o.seed ^ 0x5bd1e995u);
  for (int pass = 0; pass < 2; ++pass) for (int i = 0; i < D; ++i) for (int tries = 0;; ++tries) {
    double* r = &B[size_t(i) * D]; Vec cf(i); const double n0 = std::sqrt(dot_dd(r, r, D));
    parallel_for(i, i > 128 ? T : 1, 32, [&](size_t a, size_t b, int) { for (size_t j = a; j < b; ++j) cf[j] = dot_dd(r, &B[j * D], D); });
    for (int j = 0; j < i; ++j) { const double *q = &B[size_t(j) * D], c = cf[j]; for (int d = 0; d < D; ++d) r[d] -= c * q[d]; }
    const double nn = std::sqrt(dot_dd(r, r, D));
    if (nn > 0.3 * n0 && nn > 0) { for (int d = 0; d < D; ++d) r[d] /= nn; break; }
    if (nn > 1e-6 * n0 && nn > 0 && tries < 8) { for (int d = 0; d < D; ++d) r[d] /= nn; continue; }
    if (tries > 16) throw std::runtime_error("certvec: could not build an orthonormal basis");
    for (int d = 0; d < D; ++d) r[d] = rng.gauss();
  }
  // energies along the basis
  const int nt = std::min(n, 8192); Vec lx(D, 1e-30), lq(D, 1e-30), mw(D), md(mu.begin(), mu.end());
  for (int k = 0; k < D; ++k) mw[k] = dot_dd(&B[size_t(k) * D], md.data(), D);
  std::vector<Vec> ax(T, Vec(D, 0.0)), aq = ax;
  parallel_for(nt, T, 64, [&](size_t a, size_t b, int t) { Vec r(D), f(D); for (size_t i = a; i < b; ++i) { const size_t s = i * n / nt; for (int d = 0; d < D; ++d) { f[d] = Y[s * D + d]; r[d] = R[s * D + d]; } for (int k = 0; k < D; ++k) { const double x = dot_dd(&B[size_t(k) * D], r.data(), D), q = dot_dd(&B[size_t(k) * D], f.data(), D) + mw[k]; ax[t][k] += x * x; aq[t][k] += q * q; } } });
  for (int t = 0; t < T; ++t) for (int k = 0; k < D; ++k) { lx[k] += ax[t][k] / nt; lq[k] += aq[t][k] / nt; }
  std::vector<int> od(D); std::iota(od.begin(), od.end(), 0); std::stable_sort(od.begin(), od.end(), [&](int a, int b) { return lx[a] * lq[a] > lx[b] * lq[b]; });
  double tot = 0; for (int k = 0; k < D; ++k) tot += std::sqrt(lx[k] * lq[k]);
  if (o.rot > 0) P = std::min(D, o.rot);
  else { double c = 0; int k = 0; while (k < D && tot - c > 0.02 * tot) { c += std::sqrt(lx[od[k]] * lq[od[k]]); ++k; } P = std::min(D, std::max(32, (k + 31) / 32 * 32)); }
  Pp = (P + 31) / 32 * 32; W.resize(size_t(P) * D); lamx.assign(P + 1, 0.0); lamq.assign(P + 1, 0.0);
  for (int k = 0; k < D; ++k) { const int s = od[k]; if (k < P) { for (int d = 0; d < D; ++d) W[size_t(k) * D + d] = float(B[size_t(s) * D + d]); lamx[k] = lx[s]; lamq[k] = lq[s]; } else { lamx[P] += lx[s]; lamq[P] += lq[s]; } }
  lamx[P] += 1e-30; lamq[P] += 1e-30;
  certify_rotation(T);
}

// eta >= Frobenius norm of W W^T - I. FP64 products of FP32 numbers are exact; the additive term covers the sums.
inline void Index::certify_rotation(int T) {
  std::vector<double> s(T, 0.0);
  parallel_for(P, T, 4, [&](size_t a, size_t b, int t) { for (size_t i = a; i < b; ++i) for (size_t j = 0; j <= i; ++j) { const double v = dot_f64(&W[i * D], &W[j * D], D) - (i == j); s[t] += (i == j ? 1 : 2) * v * v; } });
  double f = 0; for (double v : s) f += v;
  eta = std::sqrt(f) * (1 + 1e-9) + P * 1e-12;
  if (!(eta < 1e-3)) throw std::runtime_error("certvec: the rotation is not orthonormal");
}

// Length of the first part of the INT8 rows: the one with the lowest expected cost per vector. A vector that this part cannot exclude costs
// as much as LEFT products of the matrix product, plus LEFT_EACH for every coordinate that is left (measured). Vectors of the training lists
// serve as queries, their tenth best neighbour inside these lists is the threshold. The bound is that of Searcher::head with typical
// values for its allowances. Z holds the residuals of the training lists, tails the squared norms of what the kept coordinates miss. Any
// choice is sound.
#if defined(__ARM_FEATURE_MATMUL_INT8)
inline constexpr double LEFT = 4000, LEFT_EACH = 10;
#else
inline constexpr double LEFT = 2600, LEFT_EACH = 3.5;
#endif
inline void Index::choose_head(const Vec& Z, const Vec& tails, int n, const std::vector<int>& tl, const std::vector<int>& tp, int fixed, int T) {
  const int nq = std::min(n, 64), step = std::max(1, n / 8192), parts = Pp / 32;
  std::vector<int> list(n), hv(parts + 1, 0); std::vector<u32> name(n);
  for (size_t i = 0; i < tl.size(); ++i) for (int v = tp[i]; v < tp[i + 1]; ++v) { list[v] = tl[i]; name[v] = id[size_t(lstart[tl[i]]) * 32 + size_t(v - tp[i])]; }
  // for a first part of 32 j coordinates: its heavy one, and the largest norm of the other codes; the norm of the rounding errors of a row
  double most = -1, err = 0;
  for (int k = 0; k < P; ++k) { const double w = lamq[k] * s8[k] * s8[k]; hv[k / 32 + 1] = w > most ? k : k % 32 ? hv[k / 32 + 1] : hv[k / 32]; most = std::max(most, w); err += double(s8[k]) * s8[k] / 12; }
  Vec cn(parts + 1, 0.0); err = std::sqrt(err);
  for (int v = 0; v < n; v += step) { const double* z = &Z[size_t(v) * P]; double s = 0; for (int k = 0; k < P; ++k) { const double c = z[k] / s8[k]; s += c * c; if (k % 32 == 31 || k + 1 == P) { const int j = k / 32 + 1; const double h = z[hv[j]] / s8[hv[j]]; cn[j] = std::max(cn[j], s - h * h); } } }
  std::vector<Vec> left(T, Vec(parts + 1, 0.0));   // vectors that 32 j coordinates cannot exclude
  parallel_for(nq, T, 1, [&](size_t a, size_t b, int t) { for (size_t i = a; i < b; ++i) {
    const float* q = X + size_t(name[i * size_t(n) / size_t(nq)]) * D;
    Vec u(P), rest(parts + 1, 0.0), more(parts + 1, 0.0); std::vector<float> s(n);
    double qq = dot_f64(q, q, D), uu = 0;
    for (int k = 0; k < P; ++k) { u[k] = dot_f32(&W[size_t(k) * D], q, D); uu += u[k] * u[k]; if (k % 32 == 31 || k + 1 == P) rest[k / 32 + 1] = uu; }
    for (int j = 1; j <= parts; ++j) {   // rest: squared norm of the query outside the first part; more: rounding of the query and of the row
      double top = 0; for (int k = 0; k < std::min(P, 32 * j); ++k) if (k != hv[j]) top = std::max(top, std::fabs(u[k] * s8[k]));
      more[j] = top / Queries8::MAX * std::sqrt(32 * j / 12.0 * cn[j]) + std::sqrt(rest[j]) * err;
      rest[j] = std::max(0.0, qq - rest[j]);
    }
    for (int v = 0; v < n; ++v) s[v] = dot_f32(q, X + size_t(name[v]) * D, D);
    std::vector<float> best = s; const size_t k = size_t(std::min(n, 11)) - 1;   // the query itself is one of them
    std::nth_element(best.begin(), best.begin() + std::ptrdiff_t(k), best.end(), std::greater<float>());
    const double mean = dot_f64(q, mu.data(), D), th = best[k];
    for (int v = 0; v < n; v += step) {
      const double* z = &Z[size_t(v) * P]; const float* g = &G[size_t(list[v]) * P];
      double r2 = tails[v], x = mean; for (int c = 0; c < P; ++c) { r2 += z[c] * z[c]; x += u[c] * g[c]; }
      for (int j = 1; j <= parts; ++j) {
        for (int c = 32 * j - 32; c < std::min(P, 32 * j); ++c) { x += u[c] * z[c]; r2 -= z[c] * z[c]; }
        left[t][j] += x + more[j] + std::sqrt(rest[j] * std::max(0.0, r2)) >= th;
      }
    } } });
  const double rows_seen = double(nq) * ((n + step - 1) / step); double least = 1e300;
  for (int j = 1; j <= parts; ++j) { double m = 0; for (const auto& x : left) m += x[j]; const double cost = 32 * j + (LEFT + LEFT_EACH * (Pp - 32 * j)) * m / rows_seen; if (cost < least) { least = cost; c1 = 32 * j; } }
  if (fixed) c1 = std::min(fixed, Pp);
  heavy = hv[c1 / 32];
}

inline void Index::encode_list(int l, int nn, ABuf<float>& en, double& ym, double& b1, double& hn, Vec& gn) {
  const int n = int(lsize[l]); if (!n) return;
  const size_t p0 = size_t(lstart[l]) * 32; std::vector<u32> m(&id[p0], &id[p0] + n); Vec z, y2; rotate(m, z, y2);
  const float* g = &G[size_t(l) * P]; Vec r(P), e(P), g2(gn.size()); std::vector<u8> cd(4096);
  for (int s = 0; s < n; ++s) {
    const size_t p = p0 + size_t(s);
    const double yn = std::sqrt(y2[s]) * (1 + 1e-12); double zz = 0; ym = std::max(ym, yn);
    for (int k = 0; k < P; ++k) { const double v = z[size_t(s) * P + k]; zz += v * v; r[k] = e[k] = v - double(g[k]); }
    // what the kept coordinates miss: ||y - W^T z||^2 <= ||y||^2 - (1 - eta) ||z||^2, with rounding allowances
    const double tl = std::sqrt(std::max(0.0, y2[s] * (1 + 1e-12) - zz * (1 - 1e-12) * (1 - eta))) * (1 + 1e-12) + EPS * yn;
    int off = 0;
    for (auto& L : lv) {
      encode_level(L, e.data(), cd.data()); u8* c = &L.code[(p / 32) * L.stride];
      for (int j = 0; j < L.M; ++j) c[size_t(j / 2) * 32 + (p & 31)] |= u8(cd[j] << (4 * (j & 1)));
      double t[64] = {}; for (int k = 0; k < P; ++k) t[L.blk[k]] += e[k] * e[k]; t[L.blk[P]] += tl * tl;
      for (int q = 0; q < L.NB; ++q) en[p * nn + off + q] = up_f32(std::sqrt(t[q]) * (1 + 1e-12) + EPS * yn);
      off += L.NB;
    }
    // INT8 row of the residual to the list centre; saturation is covered by the stored error norm F
    u8* row = &rows[p * rstride]; float h[3]; i8* c8 = reinterpret_cast<i8*>(row + HDR); double f2 = 0, t1 = tl * tl, a1 = 0, h2 = 0; std::fill(g2.begin(), g2.end(), 0.0);
    for (int k = 0; k < P; ++k) { double q = std::nearbyint(r[k] / s8[k]); q = std::min(127.0, std::max(-127.0, q)); c8[k] = i8(q); const double f = r[k] - q * double(s8[k]); f2 += f * f; a1 += std::fabs(q); if (k >= c1) t1 += r[k] * r[k]; else if (k != heavy) { h2 += q * q; g2[Queries8::group(k)] += q * q; } }
    h[0] = up_f32(std::sqrt(f2) * (1 + 1e-12) + EPS * yn); h[1] = up_f32(std::sqrt(t1) * (1 + 1e-12) + EPS * yn); h[2] = up_f32(tl); std::memcpy(row, h, sizeof h); b1 = std::max(b1, a1); hn = std::max(hn, h2); for (size_t j = 0; j < g2.size(); ++j) gn[j] = std::max(gn[j], g2[j]);
  }
}

}  // namespace cv
