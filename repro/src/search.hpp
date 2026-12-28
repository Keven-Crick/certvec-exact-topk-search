// certvec: certified exact query.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "index.hpp"
#include "int8.hpp"
#include "scan.hpp"

namespace cv {

// blocks: table scan only. products: rows times queries in the matrix product. survivors: vectors that the table scan or the matrix
// product could not exclude.
struct Stats {
  u64 queries = 0, lists = 0, blocks[8] = {}, products = 0, survivors = 0, row1 = 0, row2 = 0, exact = 0, ambiguous = 0;
  void add(const Stats& o) {
    queries += o.queries; lists += o.lists; products += o.products; survivors += o.survivors; row1 += o.row1; row2 += o.row2; exact += o.exact; ambiguous += o.ambiguous;
    for (int i = 0; i < 8; ++i) blocks[i] += o.blocks[i];
  }
};

// Deliberate defects for the negative controls (verify.cpp): each one removes a single safeguard. Always None otherwise.
enum class Defect {
  None,
  TablesDown,     // table entries rounded down instead of up
  ClipTop,        // code tables cut off at the top instead of raised at the bottom
  NoNorms,        // residual norms left out of the scan bound
  UnitQuery,      // the query is assumed to have norm 1
  FloatTies,      // order and ties taken from FP64 scores
  WrongCentre,    // list centre bound too low
  NoTail,         // coordinates that are not kept are ignored
  NoRowError,     // quantisation error of the INT8 row ignored
  NoQueryError,   // rounding of the query to INT8 ignored (matrix product)
  SmallUnit,      // unit of the INT8 query without its lower limit: the FP32 test can overflow
  HighTheta       // threshold 0.1 % above the certified one
};

// Everything that depends on one query. Reused between queries to avoid allocations.
struct Query {
  const float* q = nullptr;
  int k = 0;
  Defect defect = Defect::None;
  double qn = 0, q_tail = 0, exact_err = 0;   // |q|, norm of what the kept coordinates miss, error of the FP64 score
  double base0 = 0;                           // <q, mu> and the allowances that do not depend on the list
  std::vector<double> q64, u, base;           // query in FP64; rotated query; per list the certified part <q, mu + centre>
  double unit = 1;                            // one step of the scan value
  std::vector<double> off;                    // per level: what has to be added to unit * value
  ABuf<u8> tab;                               // per level: M code tables, NB norm tables (low bytes), NB norm tables (high)
  std::vector<size_t> at;                     // start of every level in tab
  ABuf<i16> a8;                               // INT8 stage: query in steps of sigma
  double sigma = 0, un = 0, un1 = 0, tail1 = 0, rslack = 0;
  TopK top;
  std::vector<u32> order, first;              // lists by centre bound; lists that were scanned first, ascending
};

// Vectors that could not be excluded so far wait in small queues while their cache lines are fetched: first part of the INT8 row,
// rest of it, exact score.
struct Waiting {
  struct First { Query* s; u32 pos, list; };
  struct Rest { Query* s; double part; u32 pos; };   // part: <q, mu + centre> and the products of the first part of the row
  struct Last { Query* s; u32 pos; };
  static constexpr int Q1 = 64, Q2 = 32, Q3 = 8;
  First q1[Q1];
  Rest q2[Q2];
  Last q3[Q3];
  int n1 = 0, n2 = 0, n3 = 0;
};

// Queries that share one pass over the corpus. With several threads the queries are split evenly, so that no thread is idle.
inline int queries_per_task(int nq, int threads) { return threads > 1 ? std::clamp((nq + threads - 1) / threads, 12, 96) : 96; }

class Searcher {
 public:
  explicit Searcher(const Index& ix) : ix_(ix) {
    for (const Level& lv : ix.lv) { codes_ += lv.M; norms_ += lv.NB; freq_.insert(freq_.end(), lv.freq.begin(), lv.freq.end()); }
  }
  const Index& index() const { return ix_; }

  // Exact top k of one query. The time goes into reading memory, so the 4-bit codes are scanned first.
  void search(const float* q, int k, std::vector<Hit>& out, Query& s, Stats* st = nullptr) const {
    Stats local;
    Stats& t = st ? *st : local;
    Waiting w;
    prepare(q, 1, k, &s);
    tables(s);
    seed(s, true, w, t);
    flush(w, t);
    size_t f = 0;
    for (int l = 0; l < ix_.nlist; ++l) {
      if (f < s.first.size() && s.first[f] == u32(l)) { ++f; continue; }
      scan_list(s, l, w, t);
    }
    flush(w, t);
    finish(s, out, t);
  }

  // Exact top k of many queries. A group of queries shares one pass over the corpus, so the time goes into arithmetic, and an
  // INT8 matrix product over the first part of the rows takes the place of the codes. threads > 1 splits the queries.
  void search_batch(const float* Q, int nq, int k, std::vector<std::vector<Hit>>& out, int threads, Stats* st = nullptr, int group = 0, Defect defect = Defect::None) const {
    out.assign(size_t(nq), {});
    if (group < 1) group = queries_per_task(nq, threads);
    std::vector<Stats> ts(size_t(std::max(1, threads)));
    parallel_for(size_t(nq), threads, size_t(group), [&](size_t a, size_t b, int t) {
      static thread_local std::vector<Query> qs;
      if (qs.size() < size_t(group)) qs.resize(size_t(group));
      for (size_t g = a; g < b; g += size_t(group)) {
        const int m = int(std::min(size_t(group), b - g));
        for (int i = 0; i < m; ++i) qs[size_t(i)].defect = defect;
        for (int i = 0; i < m; i += 16) prepare(Q + (g + size_t(i)) * size_t(ix_.D), std::min(16, m - i), k, &qs[size_t(i)]);
        Waiting w;
        for (int i = 0; i < m; ++i) seed(qs[size_t(i)], false, w, ts[size_t(t)]);
        flush(w, ts[size_t(t)]);
        product_pass(qs.data(), m, ts[size_t(t)]);
        for (int i = 0; i < m; ++i) finish(qs[size_t(i)], out[g + size_t(i)], ts[size_t(t)]);
      }
    });
    if (st) for (const Stats& x : ts) st->add(x);
  }

  // Everything that depends on the queries but not on single vectors, for n queries at once: the rotation and the list centres
  // are then read from memory only once.
  void prepare(const float* q, int n, int k, Query* s) const {
    const Index& ix = ix_;
    const size_t D = size_t(ix.D), P = size_t(ix.P), lists = size_t(ix.nlist);
    if (k < 1) throw std::invalid_argument("certvec: k must be positive");
    for (int i = 0; i < n; ++i) {
      Query& x = s[i];
      x.q = q + size_t(i) * D;
      x.k = std::min(k, ix.N);
      x.top.reset(x.k);
      x.qn = norm_up(x.q, ix.D);
      if (!std::isfinite(x.qn)) throw std::domain_error("certvec: the query contains a non-finite value");
      if (x.defect == Defect::UnitQuery) x.qn = 1;
      x.q64.assign(x.q, x.q + D);
      x.u.assign(P, 0.0);
      x.base.assign(lists, 0.0);
    }
    std::vector<const double*> in(static_cast<size_t>(n));
    std::vector<double*> to(static_cast<size_t>(n));
    for (size_t i = 0; i < size_t(n); ++i) { in[i] = s[i].q64.data(); to[i] = s[i].u.data(); }
    product_fd(ix.W.data(), ix.P, ix.D, in.data(), n, to.data());
    for (int i = 0; i < n; ++i) {
      Query& x = s[i];
      double uu = 0;
      for (double v : x.u) uu += v * v;
      x.un = std::sqrt(uu) * (1 + 1e-12);
      // what the kept coordinates miss: |q - W^T u|^2 <= |q|^2 - (1 - eta) |u|^2
      x.q_tail = std::sqrt(std::max(0.0, x.qn * x.qn * (1 + 1e-12) - uu * (1 - 1e-12) * (1 - ix.eta))) * (1 + 1e-12) + Index::EPS * x.qn;
      // allowance for the rotation (eta) and for every FP64 rounding outside the tables (SOUNDNESS.md, section 5)
      const double slack = (1.01 * ix.eta + 4 * Index::EPS) * x.qn * ix.ymax + 2 * Index::EPS * x.qn * (ix.ymax + ix.mu_norm);
      x.base0 = dot_f64(x.q, ix.mu.data(), ix.D) + slack - (x.defect == Defect::WrongCentre ? 0.05 * x.un * ix.ymax : 0.0);
      x.exact_err = dot_f64_err(ix.D) * x.qn * ix.xmax;
    }
    for (size_t i = 0; i < size_t(n); ++i) { in[i] = s[i].u.data(); to[i] = s[i].base.data(); }
    product_fd(ix.G.data(), ix.nlist, ix.P, in.data(), n, to.data());
    for (int i = 0; i < n; ++i) { for (double& b : s[i].base) b += s[i].base0; rows(s[i]); }
  }

  // Scan value of position p after level L, computed with the scan's own kernels (tests).
  u16 level_value(const Query& s, size_t p, int L) const {
    Acc a{};
    for (int i = 0; i <= L; ++i) { const Level& lv = ix_.lv[size_t(i)]; scan_codes(&lv.code[p / 32 * lv.stride], &s.tab[s.at[size_t(i)]], lv.M / 4, a, i == 0); }
    const Level& lv = ix_.lv[size_t(L)];
    const u8* lo = &s.tab[s.at[size_t(L)] + size_t(lv.M) * 16];
    u16 v[32];
    norm_values(a, &lv.code[p / 32 * lv.stride + size_t(lv.M) * 16], lo, lo + size_t(lv.NB) * 16, lv.NB / 4, v);
    return v[p & 31];
  }

 private:
  friend struct Probe;   // tests
  const Index& ix_;
  int codes_ = 0, norms_ = 0;    // tables over all levels
  std::vector<float> freq_;      // code frequencies of all code tables

  static void extremes(const double* v, double& low, double& high) {   // of 16 values, four at a time
    double l[4], h[4];
    for (int e = 0; e < 4; ++e) l[e] = h[e] = v[e];
    for (int c = 4; c < 16; c += 4) for (int e = 0; e < 4; ++e) { l[e] = std::min(l[e], v[c + e]); h[e] = std::max(h[e], v[c + e]); }
    low = std::min(std::min(l[0], l[1]), std::min(l[2], l[3]));
    high = std::max(std::max(h[0], h[1]), std::max(h[2], h[3]));
  }

  // Turns 16 real values v[c] into integers t[c] >= 0 and an offset o such that o + unit * t[c] >= v[c] - 1.1e-7 * unit and
  // t[c] <= (max v - min v) / unit + 1. The minimum is taken out before scaling, so the scaled values stay small and their
  // rounding stays below the allowance however large v is. Returns the largest entry.
  static i32 quantise(const double* v, double unit, i32* t, double& o, bool down) {
    double low, high;
    extremes(v, low, high);
    const double inv = 1 / unit;
    const auto entry = [&](double x) { return i32(down ? std::floor(x - 0.25) : std::ceil(x - 1e-7)); };
    for (int c = 0; c < 16; ++c) t[c] = std::max(0, entry((v[c] - low) * inv));
    o = low;
    return entry((high - low) * inv);
  }

  // Unit of the scan. A smaller unit rounds less, but code tables have 8 bits: entries more than 252 units below the largest
  // one are raised. The unit minimises the expected sum of both losses for vectors near the threshold, whose codes follow
  // the training frequencies tilted by exp(lambda v). This choice only affects speed. Every unit that passes the 16-bit
  // budget is sound: a value is at most Sum over code tables (min(range / unit, 252) + 2) + the largest over levels of Sum
  // over norm tables (range / unit + 2); one step each for rounding up and one for averaging.
  double choose_unit(const std::vector<double>& v, const std::vector<double>& high, const std::vector<double>& range) const {
    const int T = codes_ + norms_;
    double widest = 0, sum = 0, norm_sum = 0;
    for (int j = 0; j < codes_; ++j) { widest = std::max(widest, range[size_t(j)]); sum += range[size_t(j)]; }
    { size_t j = size_t(codes_); for (const Level& lv : ix_.lv) { double n = 0; for (int b = 0; b < lv.NB; ++b) n += range[j++]; norm_sum = std::max(norm_sum, n); } }
    const double limit = 65500.0 - 2.0 * T;
    const double start = std::max({widest / 252, (sum + norm_sum) / limit, 1e-280});
    double var = 0;   // of the level 0 score over the corpus
    for (int j = 0; j < ix_.lv[0].M; ++j) { const double* r = &v[size_t(j) * 16]; const float* f = &freq_[size_t(j) * 16]; double m = 0, s = 0; for (int c = 0; c < 16; ++c) { m += f[c] * r[c]; s += f[c] * r[c] * r[c]; } var += std::max(0.0, s - m * m); }
    if (!(widest > 0) || !(var > 0)) return start;
    const double lambda = 3 / std::sqrt(var);
    // (1 + x / 64)^64 is close enough to exp(x) for x <= 0 and needs no library call
    const auto tilt = [&](double x) { x = std::max(0.0, 1 + lambda * x / 64); for (int i = 0; i < 6; ++i) x *= x; return x; };
    static thread_local std::vector<int> order;
    static thread_local std::vector<double> w;   // tilted frequencies of the tables that are clipped so far
    order.resize(size_t(codes_));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return range[size_t(a)] > range[size_t(b)]; });
    w.clear();
    double best = start, least = 0.95 * T * start, rest = sum;
    int clipped = 0, worse = 0;
    for (double unit = start * 0.9; unit > start / 64 && worse < 3; unit *= 0.9) {
      while (clipped < codes_ && range[size_t(order[size_t(clipped)])] > 252 * unit) {
        const size_t j = size_t(order[size_t(clipped++)]);
        double z = 0, t[16];
        for (size_t c = 0; c < 16; ++c) t[c] = double(freq_[j * 16 + c]) * tilt(v[j * 16 + c] - high[j]);
        for (double x : t) z += x;
        for (int c = 0; c < 16; ++c) w.push_back(z > 0 ? t[c] / z : 0.0);
        rest -= range[j];
      }
      if ((rest + norm_sum) / unit + 252.0 * clipped > limit) break;
      double part[4] = {0.95 * T * unit, 0, 0, 0};   // four sums, so that the loop can use vector instructions
      for (size_t i = 0; i < size_t(clipped); ++i) {
        const size_t j = size_t(order[i]);
        const double floor = high[j] - 252 * unit;
        for (size_t c = 0; c < 16; c += 4) for (size_t e = 0; e < 4; ++e) part[e] += w[i * 16 + c + e] * std::max(0.0, floor - v[j * 16 + c + e]);
      }
      const double loss = (part[0] + part[1]) + (part[2] + part[3]);
      if (loss < least) { least = loss; best = unit; worse = 0; } else ++worse;
    }
    return best;
  }

  void tables(Query& s) const {
    const Index& ix = ix_;
    const size_t nl = ix.lv.size(), T = size_t(codes_ + norms_);
    static thread_local std::vector<double> v, high, range;   // real values: all code tables, then all norm tables
    v.resize(T * 16);
    high.resize(T);
    range.resize(T);
    double* o = v.data();
    for (const Level& lv : ix.lv) for (int j = 0; j < lv.M; ++j, o += 16) {
      double t[16] = {};
      const int a = lv.at[size_t(j)];
      for (int d = 0; d < lv.g[size_t(j)]; ++d) { const double x = s.u[size_t(lv.dim[size_t(a + d)])]; const float* b = &lv.book[size_t(a + d) * 16]; for (int c = 0; c < 16; ++c) t[c] += x * b[c]; }
      std::memcpy(o, t, sizeof t);
    }
    for (const Level& lv : ix.lv) {
      double q2[64] = {};
      for (int k = 0; k < ix.P; ++k) q2[lv.blk[size_t(k)]] += s.u[size_t(k)] * s.u[size_t(k)];
      if (s.defect != Defect::NoTail) q2[lv.blk[size_t(ix.P)]] += s.q_tail * s.q_tail;
      for (int b = 0; b < lv.NB; ++b, o += 16) { const double n = s.defect == Defect::NoNorms ? 0.0 : std::sqrt(q2[b]) * (1 + 1e-12); for (int c = 0; c < 16; ++c) o[c] = n * lv.lev[size_t(b) * 16 + size_t(c)]; }
    }
    for (size_t j = 0; j < T; ++j) { double low; extremes(&v[j * 16], low, high[j]); range[j] = high[j] - low; }
    s.unit = choose_unit(v, high, range);
    // integer tables
    s.at.resize(nl);
    s.off.assign(nl, 0.0);
    size_t bytes = 0;
    for (size_t L = 0; L < nl; ++L) { s.at[L] = bytes; bytes += size_t(ix.lv[L].M + 2 * ix.lv[L].NB) * 16; bytes = (bytes + 63) / 64 * 64; }
    if (s.tab.size() < bytes) s.tab.resize(bytes);
    const bool down = s.defect == Defect::TablesDown;
    size_t j = 0, b = size_t(codes_);
    double run = 0;
    for (size_t L = 0; L < nl; ++L) {
      const Level& lv = ix.lv[L];
      u8* t = &s.tab[s.at[L]];
      double norms = 0, at = 0;
      i32 e[16];
      for (int i = 0; i < lv.M; ++i, ++j, t += 16) {
        double x[16];
        const double span = 252 * s.unit;
        for (size_t c = 0; c < 16; ++c) x[c] = s.defect == Defect::ClipTop ? std::min(v[j * 16 + c], high[j] - range[j] + span) : std::max(v[j * 16 + c], high[j] - span);
        if (quantise(x, s.unit, e, at, down) > 255) throw std::logic_error("certvec: code table entry out of range");
        for (int c = 0; c < 16; ++c) t[c] = u8(e[c]);
        run += at;
      }
      for (int i = 0; i < lv.NB; ++i, ++b, t += 16) {
        if (quantise(&v[b * 16], s.unit, e, at, down) > 65535) throw std::logic_error("certvec: norm table entry out of range");
        for (int c = 0; c < 16; ++c) { t[c] = u8(e[c]); t[size_t(lv.NB) * 16 + size_t(c)] = u8(e[c] >> 8); }
        norms += at;
      }
      s.off[L] = run + norms + 2e-7 * double(T + 8) * s.unit;   // the last term covers the rounding allowance of every table
    }
  }

  // INT8 stage: the query in INT16 steps of sigma; |u s8 - sigma a| <= sigma / 2 in every coordinate.
  void rows(Query& s) const {
    const Index& ix = ix_;
    if (s.a8.size() < size_t(ix.Pp)) s.a8.resize(size_t(ix.Pp));
    double m = 0, head = 0, rest = 0;
    for (int k = 0; k < ix.P; ++k) { const double x = s.u[size_t(k)]; m = std::max(m, std::fabs(x * ix.s8[size_t(k)])); (k < ix.c1 ? head : rest) += x * x; }
    s.sigma = m > 0 ? m / 32000 : 1;
    for (int k = 0; k < ix.Pp; ++k) s.a8[size_t(k)] = k < ix.P ? i16(std::nearbyint(s.u[size_t(k)] * ix.s8[size_t(k)] / s.sigma)) : i16(0);
    s.un1 = std::sqrt(head) * (1 + 1e-12);
    s.tail1 = std::sqrt(rest + s.q_tail * s.q_tail) * (1 + 1e-12);
    s.rslack = 0.5001 * s.sigma * ix.b1max;
    if (s.defect == Defect::NoRowError) s.un = s.un1 = 0;
  }
  const u8* row(size_t p) const { return &ix_.rows[p * ix_.rstride]; }
  const float* vector(size_t p) const { return ix_.X + size_t(ix_.id[p]) * size_t(ix_.D); }
  size_t part() const { return size_t(Index::HDR + ix_.c1); }   // bytes of a row up to the end of its first part
  const i8* row_codes(const u8* r) const { return reinterpret_cast<const i8*>(r + Index::HDR); }
  // Bound for a whole row: part as in Waiting::Rest, products of the coordinates that are not in it, header of the row.
  double row_bound(const Query& s, double part, i64 dot, const float* h) const { return part + s.rslack + s.sigma * double(dot) + s.un * h[0] + (s.defect == Defect::NoTail ? 0.0 : s.q_tail * h[2]); }
  bool row_passes(const Waiting::Rest& e) const {
    const Index& ix = ix_;
    const u8* r = row(e.pos);
    float h[3];
    std::memcpy(h, r, sizeof h);
    const i64 dot = ix.Pp > ix.c1 ? dot_i8i16(row_codes(r) + ix.c1, e.s->a8.data() + ix.c1, ix.Pp - ix.c1) : 0;
    return row_bound(*e.s, e.part, dot, h) >= e.s->top.theta();
  }
  // The same for the first part alone: the norms of the header cover the rest of the row.
  double first_part(const Query& s, u32 l, const u8* r) const { return s.base[l] + s.sigma * double(dot_i8i16(row_codes(r), s.a8.data(), ix_.c1)); }
  double first_bound(const Query& s, double part, const u8* r) const { float h[2]; std::memcpy(h, r, sizeof h); return part + s.rslack + s.un1 * h[0] + s.tail1 * h[1]; }

  void push(Query& s, size_t p, int l, Waiting& w, Stats& st) const {
    fetch<3>(row(p), 0, part());
    w.q1[w.n1++] = {&s, u32(p), u32(l)};
    if (w.n1 == Waiting::Q1) drain1(w, st);
  }
  void push_rest(Query& s, size_t p, double part_sum, Waiting& w, Stats& st) const {
    fetch<3>(row(p), 0, 1);
    fetch<3>(row(p), part(), ix_.rstride);
    w.q2[w.n2++] = {&s, part_sum, u32(p)};
    if (w.n2 == Waiting::Q2) drain2(w, st);
  }
  void drain1(Waiting& w, Stats& st) const {
    const int n = w.n1;
    w.n1 = 0;
    st.row1 += u64(n);
    for (int i = 0; i < n; ++i) {
      const Waiting::First e = w.q1[i];
      const double sum = first_part(*e.s, e.list, row(e.pos));
      if (first_bound(*e.s, sum, row(e.pos)) >= e.s->top.theta()) push_rest(*e.s, e.pos, sum, w, st);
    }
  }
  void drain2(Waiting& w, Stats& st) const {
    const int n = w.n2;
    w.n2 = 0;
    st.row2 += u64(n);
    for (int i = 0; i < n; ++i) {
      if (!row_passes(w.q2[i])) continue;
      fetch<3>(vector(w.q2[i].pos), 0, 512);
      w.q3[w.n3++] = {w.q2[i].s, w.q2[i].pos};
      if (w.n3 == Waiting::Q3) drain3(w, st);
    }
  }
  void drain3(Waiting& w, Stats& st) const { const int n = w.n3; w.n3 = 0; for (int i = 0; i < n; ++i) exact(*w.q3[i].s, w.q3[i].pos, st); }
  void flush(Waiting& w, Stats& st) const { drain1(w, st); drain2(w, st); drain3(w, st); }
  void exact(Query& s, size_t p, Stats& st) const {
    ++st.exact;
    const double v = dot_f64(s.q, vector(p), ix_.D);
    s.top.offer(ix_.id[p], s.defect == Defect::HighTheta ? v + 1e-3 * std::fabs(v) : v - s.exact_err, v + s.exact_err);
  }
  void finish(Query& s, std::vector<Hit>& out, Stats& st) const {
    st.ambiguous += u64(s.top.finish(s.q, ix_.X, ix_.D, out, nullptr, s.defect != Defect::FloatTies));
    ++st.queries;
  }

  // The lists with the best centres come first. Every vector of the nearest ones gets an estimate from the first part of its row,
  // and the k best are scored. That gives everything after them a useful threshold. codes: then scan the codes of some more lists.
  void seed(Query& s, bool codes, Waiting& w, Stats& st) const {
    const Index& ix = ix_;
    const int m = std::min(ix.nlist, 16);
    s.order.resize(size_t(ix.nlist));
    std::iota(s.order.begin(), s.order.end(), 0u);
    std::partial_sort(s.order.begin(), s.order.begin() + m, s.order.end(), [&](u32 a, u32 b) { return s.base[a] != s.base[b] ? s.base[a] > s.base[b] : a < b; });
    static thread_local std::vector<std::pair<double, u32>> e;
    e.clear();
    s.first.clear();
    int j = 0;
    for (; j < m && e.size() < size_t(s.k) + 32; ++j) {
      const u32 l = s.order[size_t(j)];
      const size_t p0 = size_t(ix.lstart[l]) * 32;
      for (size_t p = p0; p < p0 + ix.lsize[l]; ++p) {
        fetch<3>(row(p) + 8 * ix.rstride, 0, part());
        e.push_back({first_part(s, l, row(p)), u32(p)});
      }
      st.row1 += ix.lsize[l];
      ++st.lists;
      s.first.push_back(l);
    }
    const size_t k = std::min(e.size(), size_t(s.k));
    std::partial_sort(e.begin(), e.begin() + std::ptrdiff_t(k), e.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    for (size_t i = 0; i < k; ++i) fetch<3>(vector(e[i].second), 0, 512);
    for (size_t i = 0; i < k; ++i) exact(s, e[i].second, st);
    for (size_t i = k; i < e.size(); ++i) if (first_bound(s, e[i].first, row(e[i].second)) >= s.top.theta()) push_rest(s, e[i].second, e[i].first, w, st);
    for (; codes && j < std::min(m, 8); ++j) { scan_list(s, int(s.order[size_t(j)]), w, st); s.first.push_back(s.order[size_t(j)]); }
    std::sort(s.first.begin(), s.first.end());
  }

  // Smallest value that a vector with a bound of at least theta can have. 0: nothing can be skipped, 65536: everything can.
  u32 threshold(const Query& s, int l, size_t L) const {
    const double th = s.top.theta();
    if (!(th > -std::numeric_limits<double>::infinity())) return 0;
    const double x = (th - s.base[size_t(l)] - s.off[L]) / s.unit - 1e-6;
    return x <= 0 ? 0 : x > 65535 ? 65536 : u32(std::ceil(x));
  }

  // Table scan of list l.
  void scan_list(Query& s, int l, Waiting& w, Stats& st) const {
    constexpr u32 CHUNK = 128;   // blocks
    alignas(64) Acc acc[CHUNK];
    u32 mask[CHUNK], tau[8];
    u16 act[CHUNK];
    const u32 b1 = ix_.lstart[size_t(l) + 1];
    ++st.lists;
    for (u32 c0 = ix_.lstart[size_t(l)]; c0 < b1; c0 += CHUNK) {
      const u32 nb = std::min(CHUNK, b1 - c0);
      int deepest = -1;
      bool open = true;
      for (size_t L = 0; L < ix_.lv.size(); ++L) { tau[L] = threshold(s, l, L); open &= tau[L] <= 65535; if (tau[L]) deepest = int(L); }
      if (!open) continue;   // the whole chunk is excluded
      for (u32 i = 0; i < nb; ++i) { mask[i] = ~0u; act[i] = u16(i); }
      if (c0 + nb == b1 && (ix_.lsize[size_t(l)] & 31)) mask[nb - 1] = (1u << (ix_.lsize[size_t(l)] & 31)) - 1;
      // After each level the blocks that still hold a possible result are collected without branches, so their next codes can
      // be prefetched exactly.
      u32 n = nb;
      for (int L = 0; L <= deepest && n; ++L) {
        const Level& lv = ix_.lv[size_t(L)];
        const u8* t = &s.tab[s.at[size_t(L)]];
        const size_t norm_at = size_t(lv.M) * 16;
        u32 k = 0;
        st.blocks[L] += n;
        for (u32 j = 0; j < n; ++j) {
          if (L && j + 3 < n) { const char* f = reinterpret_cast<const char*>(&lv.code[size_t(c0 + act[j + 3]) * lv.stride]); for (size_t q = 0; q < lv.stride; q += 64) __builtin_prefetch(f + q); }
          const u32 i = act[j];
          const u8* c = &lv.code[size_t(c0 + i) * lv.stride];
          scan_codes(c, t, lv.M / 4, acc[i], L == 0);
          if (tau[L]) mask[i] &= norm_mask(acc[i], c + norm_at, t + norm_at, t + norm_at + size_t(lv.NB) * 16, lv.NB / 4, u16(tau[L]));
          act[k] = u16(i);
          k += mask[i] != 0;
        }
        n = k;
      }
      for (u32 j = 0; j < n; ++j) {
        const size_t p = size_t(c0 + act[j]) * 32;
        u32 m = mask[act[j]];
        st.survivors += u64(__builtin_popcount(m));
        for (; m; m &= m - 1) push(s, p + size_t(__builtin_ctz(m)), l, w, st);
      }
    }
  }

  // The query side of the matrix product. h is the heavy coordinate. For all others u_k s_k = unit a_k + g_k, so
  //   Sum_{k < c1} u_k s_k c_k  <=  unit <a, c> + u_h s_h c_h + |g| max|c|.
  // A row can only be skipped if  <a, c> + rho_0 |f| + rho_1 |rest| + rho_2 c_h < (theta - base - slack) / unit.
  struct Head {
    double unit = 1, slack = 0, heavy = 0;   // slack = |g| max|c|, heavy = u_h s_h
    double margin = 0;                       // FP32 rounding of the test, in units (SOUNDNESS.md, section 5)
    float rho[3] = {};
  };
  Head head(const Query& s, int i, Queries8& A) const {
    const Index& ix = ix_;
    Head h;
    const auto weight = [&](int k) { return s.u[size_t(k)] * double(ix.s8[size_t(k)]); };
    const int n = std::min(ix.c1, ix.P);
    double top = 0, g2 = 0, w2 = 0;
    for (int k = 0; k < n; ++k) if (k != ix.heavy) top = std::max(top, std::fabs(weight(k)));
    h.heavy = weight(ix.heavy);
    // Every unit is sound as long as the FP32 test does not overflow: inf - inf and inf * 0 are NaN, and such a row would be dropped.
    // If the query is almost exactly the heavy coordinate, top says nothing about the other terms of the test. This limit keeps
    // their sum below 1e36.
    const double load = (1 + 2.5 * ix.ymax) * (s.un1 + s.tail1) + 128 * std::fabs(h.heavy);
    h.unit = std::max(top / Queries8::MAX, s.defect == Defect::SmallUnit ? 0.0 : 1e-36 * load);
    h.unit = std::max(h.unit, least_unit(ix.c1, [&](int k) { return k < n && k != ix.heavy ? weight(k) : 0.0; }, ix.group_norm));
    if (!(h.unit > 0)) h.unit = 1;
    for (int k = 0; k < n; ++k) if (k != ix.heavy) {
      const double w = weight(k), a = std::nearbyint(w / h.unit), g = w - h.unit * a;
      A.set(i, k, i8(a));
      g2 += g * g;
      w2 += w * w;
    }
    if (s.defect != Defect::NoQueryError) h.slack = (std::sqrt(g2) * (1 + 1e-12) + 1e-14 * std::sqrt(w2)) * ix.head_norm;
    h.rho[0] = up_f32(s.un1 / h.unit);
    h.rho[1] = up_f32(s.tail1 / h.unit);
    h.rho[2] = float(h.heavy / h.unit);
    h.margin = 4e-7 * (Queries8::LIMIT * ix.c1 + 2.5 * ix.ymax * (double(h.rho[0]) + double(h.rho[1])) + 127 * std::fabs(double(h.rho[2])));
    return h;
  }
  static float head_tau(const Head& h, double base, double theta) { return float((theta - base - h.slack) / h.unit - h.margin); }

  static constexpr int ROWS = 128;   // at most, in one block
  struct Rows { float err[ROWS] = {}, rest[ROWS] = {}, heavy[ROWS] = {}; };   // what the test needs of every row besides the products
  void headers(size_t p, int n, Rows& w) const {
    for (int j = 0; j < n; ++j) {
      const u8* r = row(p + size_t(j));
      float h[2];
      std::memcpy(h, r, sizeof h);
      w.err[j] = h[0];
      w.rest[j] = h[1];
      w.heavy[j] = float(row_codes(r)[ix_.heavy]);
    }
  }

  // All lists times all queries, in blocks of rows. Memory is read while the CPU multiplies: after every turn the product of a block asks
  // for a share of what is needed next. These are the vectors that have to be scored, the rest of the rows that passed in the block before,
  // and the next block.
  void product_pass(Query* s, int m, Stats& st) const {
    const Index& ix = ix_;
    static thread_local Queries8 A;
    A.reset(m, ix.c1);
    // What the pass needs of every query, packed closely: the queries themselves are spread over a megabyte.
    struct Side { Head h; double theta; size_t seeded; float tau; bool skip; };
    std::vector<Side> side;
    for (int i = 0; i < m; ++i) side.push_back({head(s[i], i, A), s[i].top.theta(), 0, 0, false});
    std::vector<double> base(size_t(ix.nlist) * size_t(m));
    for (size_t i = 0; i < size_t(m); ++i) for (size_t l = 0; l < size_t(ix.nlist); ++l) base[l * size_t(m) + i] = s[i].base[l];
    std::vector<Waiting::Rest> now, rest;   // rows that passed in this block, in the block before
    std::vector<Waiting::Last> last;        // and with their whole row in the block before that
    const auto settle = [&] {
      for (const Waiting::Last& x : last) exact(*x.s, x.pos, st);
      last.clear();
      for (const Waiting::Rest& x : rest) if (row_passes(x)) last.push_back({x.s, x.pos});
      st.row2 += rest.size();
      rest.clear();
      rest.swap(now);
    };
    Rows w;
    alignas(64) i32 ip[Queries8::TILE * ROWS] = {};
    int hit[ROWS];
    const float* const e[3] = {w.err, w.rest, w.heavy};
    const int block = std::min(ROWS, packed_rows(ix.c1));
    const auto filled = [&](int l) { while (l < ix.nlist && !ix.lsize[size_t(l)]) ++l; return l; };   // the first list from l on that isn't empty
    const auto rows_at = [&](int l, int r) { return l < ix.nlist ? std::min(block, int(ix.lsize[size_t(l)]) - r) : 0; };
    u64 scored = st.exact;
    for (int l = filled(0), r = 0; l < ix.nlist;) {
      const int n = rows_at(l, r);
      const bool same = r + n < int(ix.lsize[size_t(l)]);
      const int l2 = same ? l : filled(l + 1), r2 = same ? r + n : 0;
      const size_t p = size_t(ix.lstart[size_t(l)]) * 32 + size_t(r), p2 = size_t(ix.lstart[size_t(l2)]) * 32 + size_t(r2);
      const double* g = &base[size_t(l) * size_t(m)];
      if (r == 0) {
        const bool fresh = st.exact != scored;
        scored = st.exact;
        for (int i = 0; i < m; ++i) {
          Side& y = side[size_t(i)];
          const std::vector<u32>& first = s[i].first;
          if (fresh) y.theta = s[i].top.theta();
          while (y.seeded < first.size() && first[y.seeded] < u32(l)) ++y.seeded;
          y.skip = y.seeded < first.size() && first[y.seeded] == u32(l);   // searched before the pass
          y.tau = head_tau(y.h, g[i], y.theta);
        }
      }
      headers(p, n, w);
      const size_t a = last.size(), b = a + rest.size(), c = b + size_t(rows_at(l2, r2)), share = (c + A.turns() - 1) / A.turns();
      size_t u = 0;
      product_i8(A, row_codes(row(p)), ix.rstride, n, ip, ROWS, [&](int q) {
        for (int i = q; i < std::min(q + Queries8::TILE, m); ++i) {
          const Side& y = side[size_t(i)];
          if (y.skip) continue;
          const i32* x = ip + (i - q) * ROWS;
          const int hits = at_least<3>(x, e, y.h.rho, n, y.tau, hit);
          st.survivors += u64(hits);
          st.products += u64(n);
          for (int t = 0; t < hits; ++t) now.push_back({&s[i], g[i] + y.h.slack + y.h.unit * double(x[hit[t]]) + y.h.heavy * double(w.heavy[hit[t]]), u32(p + size_t(hit[t]))});
        }
        for (const size_t v = std::min(c, u + share); u < v; ++u) {
          if (u < a) fetch<2>(vector(last[u].pos), 0, size_t(ix.D) * sizeof(float));
          else if (u < b) fetch<2>(row(rest[u - a].pos), part(), ix.rstride);
          else fetch<2>(row(p2 + u - b), 0, part());
        }
      });
      settle();
      l = l2;
      r = r2;
    }
    settle();
    settle();
    st.lists += u64(m) * u64(ix.nlist);
  }
};

}  // namespace cv
