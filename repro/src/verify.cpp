// certvec: verification. Exit 0 only if every check passes.
//   verify small                          synthetic corpora against an exact-arithmetic oracle, deliberate defects, bad input
//   verify large DIR CORPUS N NQ THREADS LISTS INDEX   one corpus by name and a stored index (build.cpp): every exact method gives
//                                         the same answer. LISTS = 0 leaves out the two inverted-file baselines, which hold two
//                                         more copies of the corpus
// The digest covers ids and exact scores of the engine's answers, so it has to be the same on every machine.
// SPDX-License-Identifier: Apache-2.0
#include "baselines.hpp"
#include "data.hpp"
#include "store.hpp"
#include <set>

using namespace cv;
using Answers = std::vector<std::vector<Hit>>;
using Scored = std::pair<Exact, u32>;

static int failures = 0;
static u64 products = 0;   // rows times queries that went through the matrix product of the engine
static u64 digest = 1469598103934665603ull;

static void expect(bool ok, const std::string& what) {
  std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  std::fflush(stdout);
  failures += !ok;
}

// The answer by definition: every score in exact arithmetic, best first, ties by id.
static std::vector<Scored> oracle(const float* q, const Data& d, int k) {
  std::vector<Scored> v(static_cast<size_t>(d.N));
  for (int i = 0; i < d.N; ++i) v[size_t(i)] = {Exact::dot(q, &d.X[size_t(i) * d.D], d.D), u32(i)};
  const size_t n = std::min(size_t(k), v.size());
  std::partial_sort(v.begin(), v.begin() + std::ptrdiff_t(n), v.end(), [](const Scored& a, const Scored& b) { const int c = cmp(a.first, b.first); return c ? c > 0 : a.second < b.second; });
  v.resize(n);
  return v;
}

static int wrong(const Answers& a, const Answers& b) {
  int n = std::abs(int(a.size()) - int(b.size()));
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += a[i].size() != b[i].size() || !std::equal(a[i].begin(), a[i].end(), b[i].begin(), [](const Hit& x, const Hit& y) { return x.id == y.id; });
  return n;
}

static void add_digest(const Data& d, const Answers& a) {
  for (size_t i = 0; i < a.size(); ++i) for (const Hit& h : a[i]) { digest = (digest ^ h.id) * 0x100000001b3ull; digest = Exact::dot(&d.Q[i * size_t(d.D)], &d.X[size_t(h.id) * d.D], d.D).hash(digest); }
}

template <class F> static Answers each(const Data& d, int nq, F f) {
  Answers a(static_cast<size_t>(nq));
  for (int i = 0; i < nq; ++i) f(&d.Q[size_t(i) * d.D], a[size_t(i)]);
  return a;
}

static BuildOpt options(std::vector<int> nib, int nlist, int rot = 0) {
  BuildOpt o;
  o.nib = std::move(nib);
  o.nlist = nlist;
  o.rot = rot;
  o.threads = 2;
  return o;
}

// Every method that claims to be exact, on one synthetic corpus, against the oracle.
static void exact_on(const std::string& kind, int N, int D, int k, const BuildOpt& o) {
  const Data d = synth(kind, N, D, 5, u64(N) * 31 + u64(D));
  Answers want(static_cast<size_t>(d.nq)), a;
  for (int i = 0; i < d.nq; ++i) for (const Scored& s : oracle(&d.Q[size_t(i) * D], d, k)) want[size_t(i)].push_back({s.second, 0, 0});
  std::string bad;
  auto judge = [&](const char* name) { if (const int w = wrong(a, want)) bad += std::string("  ") + name + ": " + std::to_string(w) + " wrong"; };
  Index ix;
  ix.build(d.X.data(), N, D, o);
  const Searcher se(ix);
  Query s;
  a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { se.search(q, k, h, s); });
  judge("engine");
  add_digest(d, a);
  Stats st;
  se.search_batch(d.Q.data(), d.nq, k, a, 1, &st);
  judge("engine, batch");
  if (N > 1000) {   // the lists with the best centres are searched first, one by one; only many lists leave work for the matrix product
    BuildOpt many = o;
    many.nlist = 60;
    Index iy;
    iy.build(d.X.data(), N, D, many);
    const Searcher sy(iy);
    a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { sy.search(q, k, h, s); });
    judge("engine, 60 lists");
    sy.search_batch(d.Q.data(), d.nq, k, a, 1, &st);
    judge("engine, 60 lists, batch");
    sy.search_batch(d.Q.data(), d.nq, k, a, 3, &st, 2);
    judge("engine, 60 lists, batch on three threads");
  }
  products += st.products;
  gemm_f32(d.X.data(), N, D, ix.xmax, d.Q.data(), d.nq, k, a, 1);
  judge("dense product");
  a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { scan_f32(d.X.data(), N, D, ix.xmax, q, k, h); });
  judge("FP32 scan");
  Half half;
  make_half(d.X.data(), N, D, 2, half);
  if (std::isfinite(half.e)) {   // otherwise the corpus leaves the FP16 range
    a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { scan_f16(half, d.X.data(), N, D, ix.xmax, q, k, h); });
    judge("FP16 scan");
  }
  Int8Screen i8s;
  i8s.build(ix, 2);
  Int8Screen::Q iq;
  a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { i8s.search(q, k, h, iq); });
  judge("INT8 screen");
  i8s.batch(d.Q.data(), d.nq, k, a, 1);
  judge("INT8 screen, batch");
  ListBaseline lists;
  lists.build(ix, 2, true, true);
  ListBaseline::S ls;
  a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { lists.ivf_ti(q, k, h, ls); });
  judge("inverted file with triangle inequality");
  a = each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { lists.progressive(q, k, h, ls); });
  judge("progressive Cauchy-Schwarz");
  expect(bad.empty(), "exact: " + kind + " N " + std::to_string(N) + " D " + std::to_string(D) + " k " + std::to_string(k) + bad);
}

// The INT8 matrix product against plain integer arithmetic, and the threshold test against its definition. Three kinds of data: random
// numbers; all products at their largest with the same sign, the worst case for 16-bit sums; the same with random signs.
static void int8_kernels() {
  Rng r(5);
  int cases = 0, wrong_products = 0, broken = 0;
  for (int n : {32, 96, 384, 1536, 4096}) for (int queries : {1, 3, 8, 11}) for (int rows : {1, 7, 8, 30}) for (int kind = 0; kind < 3; ++kind) {
    const size_t w = size_t(n), stride = w + (kind == 1 ? 32 : 0), ldo = 32;
    std::vector<double> weight(size_t(queries) * w);
    std::vector<i8> b(32 * stride, 0);
    std::vector<i32> out(size_t(Queries8::TILE) * ldo, 0);
    for (double& v : weight) v = kind == 0 ? double(r.gauss()) : kind == 1 ? 1.0 : r.below(2) ? 1.0 : -1.0;
    for (i8& v : b) v = i8(kind == 0 ? int(r.below(255)) - 127 : kind == 1 ? 127 : r.below(2) ? 127 : -127);
    std::vector<float> norm(w / 16, 0.0f);
    for (size_t j = 0; j < 32; ++j) {
      std::vector<double> s(w / 16, 0.0);
      for (int d = 0; d < n; ++d) { const double c = b[j * stride + size_t(d)]; s[Queries8::group(d)] += c * c; }
      for (size_t g = 0; g < s.size(); ++g) norm[g] = std::max(norm[g], up_f32(std::sqrt(s[g])));
    }
    for (bool limit : {true, false}) {
      std::vector<int> a(size_t(queries) * w);
      Queries8 A;
      A.reset(queries, n);
      for (int i = 0; i < queries; ++i) {
        const double* u = &weight[size_t(i) * w];
        double top = 0;
        for (size_t d = 0; d < w; ++d) top = std::max(top, std::fabs(u[d]));
        const double unit = std::max(top / Queries8::MAX, limit ? least_unit(n, [&](int d) { return u[d]; }, norm) : 0.0);
        for (int d = 0; d < n; ++d) { const int v = int(std::nearbyint(u[d] / unit)); a[size_t(i) * w + size_t(d)] = v; A.set(i, d, i8(v)); }
      }
      product_i8(A, b.data(), stride, rows, out.data(), ldo, [&](int q) { for (int i = q; i < std::min(q + Queries8::TILE, queries); ++i) for (int j = 0; j < rows; ++j) {
        i64 s = 0;
        for (size_t d = 0; d < w; ++d) s += i64(a[size_t(i) * w + d]) * b[size_t(j) * stride + d];
        const bool differs = s != out[size_t(i - q) * ldo + size_t(j)];
        if (limit) { ++cases; wrong_products += differs; } else broken += differs;
      } });
    }
  }
  expect(wrong_products == 0, "INT8 matrix product equals integer arithmetic: " + std::to_string(cases) + " products, " + std::to_string(wrong_products) + " wrong");
#if CV_AVX2
  expect(broken > 0, "control, 16-bit sums without the limit for the unit: " + std::to_string(broken) + " of " + std::to_string(cases) + " products wrong");
#else
  expect(broken == 0, "INT8 matrix product needs no limit for the unit on this machine: " + std::to_string(broken) + " wrong");
#endif
  int tested = 0, missed = 0, extra = 0;
  const i64 most = i64(Queries8::LIMIT) * 4096;
  for (int n : {1, 7, 8, 9, 64, 100}) for (int t = 0; t < 200; ++t) {
    std::vector<i32> v(static_cast<size_t>(n + 15) / 16 * 16);
    std::vector<float> e[3];
    for (i32& x : v) x = i32(r.below(2 * u64(most))) - i32(most);
    for (auto& x : e) for (size_t j = 0; j < v.size(); ++j) x.push_back(std::fabs(r.gauss()));
    const float* const p[3] = {e[0].data(), e[1].data(), e[2].data()};
    const float rho[3] = {float(r.below(1u << 26)), float(r.below(1u << 24)), float(r.below(1u << 25)) - float(1 << 24)}, tau = float(i64(r.below(2 * u64(most))) - most);
    const double slack = 4e-7 * (double(most) + 5.0 * (double(rho[0]) + double(rho[1]) + std::fabs(double(rho[2]))));   // the margin of Searcher::head
    std::vector<char> got(v.size(), 0);
    int hit[100];
    for (int h = 0, hits = at_least<3>(v.data(), p, rho, n, tau, hit); h < hits; ++h) ++got[size_t(hit[h])];
    for (size_t j = 0; j < size_t(n); ++j) {
      double x = double(v[j]);
      for (size_t k = 0; k < 3; ++k) x += double(rho[k]) * double(e[k][j]);
      ++tested;
      missed += x >= double(tau) + slack && got[j] != 1;
      extra += (x < double(tau) - slack && got[j] != 0) || got[j] > 1;
    }
    for (size_t j = size_t(n); j < got.size(); ++j) extra += got[j] != 0;
  }
  expect(missed + extra == 0, "threshold test within its margin: " + std::to_string(tested) + " values, " + std::to_string(missed) + " missed, " + std::to_string(extra) + " extra");
}

// Each defect removes one safeguard. The intact engine has to be right on the same data, the broken one has to lose results.
static void controls() {
  struct Control { Defect defect; bool batch; const char* what; const char* kind; int N, D, nq; float scale; BuildOpt o; };
  const Control list[] = {
    {Defect::TablesDown, false, "table entries rounded down", "onehot", 1536, 64, 4, 1, options({32, 16}, 4)},
    {Defect::ClipTop, false, "code tables cut off at the top", "giants", 20000, 64, 20, 1, options({32, 16}, 8)},
    {Defect::NoNorms, false, "residual norms left out", "gauss", 4000, 64, 20, 1, options({16}, 4)},
    {Defect::UnitQuery, false, "query of norm 100 treated as a unit vector", "gauss", 4000, 128, 20, 100, options({32}, 4, 32)},
    {Defect::FloatTies, false, "order and ties taken from FP64 scores", "permuted", 1024, 64, 4, 1, options({32}, 2)},
    {Defect::WrongCentre, false, "list centre bound too low", "clustered", 4000, 64, 20, 1, options({32, 16}, 16)},
    {Defect::NoTail, false, "coordinates that are not kept are ignored", "gauss", 4000, 128, 20, 1, options({32}, 4, 32)},
    {Defect::NoRowError, false, "INT8 row error ignored", "giants", 20000, 64, 20, 1, options({64, 32}, 8)},
    {Defect::HighTheta, false, "threshold 0.1 % too high", "gauss", 4000, 64, 20, 1, options({32, 16}, 4)},
    {Defect::NoRowError, true, "INT8 row error ignored", "giants", 20000, 64, 20, 1, options({16}, 40)},
    {Defect::WrongCentre, true, "list centre bound too low", "clustered", 4000, 64, 20, 1, options({16}, 40)},
    {Defect::NoTail, true, "coordinates that are not kept are ignored", "gauss", 4000, 128, 20, 1, options({16}, 40, 32)},
    {Defect::HighTheta, true, "threshold 0.1 % too high", "gauss", 4000, 64, 20, 1, options({16}, 40)},
    {Defect::SmallUnit, true, "unit of the INT8 query without its lower limit", "axis", 4000, 64, 20, 1, options({32, 16}, 60)},
  };
  for (const Control& c : list) {
    Data d = synth(c.kind, c.N, c.D, c.nq, 17);
    for (size_t i = 0; i < size_t(c.nq) * c.D; ++i) d.Q[i] *= c.scale;
    Index ix;
    ix.build(d.X.data(), c.N, c.D, c.o);
    const Searcher se(ix);
    Answers want;
    gemm_f32(d.X.data(), c.N, c.D, ix.xmax, d.Q.data(), c.nq, 10, want, 1);
    Query s;
    auto run = [&](Defect x) {
      Answers a;
      if (c.batch) se.search_batch(d.Q.data(), c.nq, 10, a, 1, nullptr, 0, x);
      else { s.defect = x; a = each(d, c.nq, [&](const float* q, std::vector<Hit>& h) { se.search(q, 10, h, s); }); }
      return wrong(a, want);
    };
    const int intact = run(Defect::None), broken = run(c.defect);
    expect(intact == 0 && broken > 0, std::string("control, ") + (c.batch ? "many queries: " : "one query: ") + c.what + ": " + std::to_string(broken) + " of " + std::to_string(c.nq) + " answers wrong, intact engine " + std::to_string(intact));
  }
}

// The largest and the smallest numbers that the contract allows, against exact arithmetic. The FP32 methods cannot take part. The
// queries of "axis" are the heavy coordinate and nothing else: without the lower limit of the unit the test of the matrix product
// overflows.
static void extremes() {
  struct Case { const char* kind; int x, q; };
  for (const Case& c : {Case{"axis", 33, 106}, Case{"gauss", 56, 100}, Case{"gauss", 56, -140}, Case{"gauss", -140, 100}, Case{"gauss", -140, -140}}) {
    const bool axis = std::string(c.kind) == "axis";
    Data d = synth(c.kind, 4000, 64, 6, 1);
    for (size_t i = 0; i < size_t(d.N) * size_t(d.D); ++i) d.X[i] = std::ldexp(d.X[i], c.x);
    for (size_t i = 0; i < size_t(d.nq) * size_t(d.D); ++i) d.Q[i] = axis && i % size_t(d.D) ? 0.0f : std::ldexp(d.Q[i], c.q);
    Answers want(static_cast<size_t>(d.nq)), many;
    for (int i = 0; i < d.nq; ++i) for (const Scored& s : oracle(&d.Q[size_t(i) * d.D], d, 10)) want[size_t(i)].push_back({s.second, 0, 0});
    Index ix;
    ix.build(d.X.data(), d.N, d.D, options({32, 16}, 60));
    const Searcher se(ix);
    Query s;
    int bad = wrong(each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { se.search(q, 10, h, s); }), want);
    se.search_batch(d.Q.data(), d.nq, 10, many, 1);
    bad += wrong(many, want);
    add_digest(d, many);
    std::string what = std::string("extremes: ") + c.kind + ", vectors times 2^" + std::to_string(c.x) + ", queries times 2^" + std::to_string(c.q) + ": " + std::to_string(bad) + " wrong";
    int lost = 1;
    if (axis) {
      se.search_batch(d.Q.data(), d.nq, 10, many, 1, nullptr, 0, Defect::SmallUnit);
      lost = wrong(many, want);
      what += "; control, unit without its lower limit: " + std::to_string(lost) + " of " + std::to_string(d.nq) + " answers wrong";
    }
    expect(bad == 0 && lost > 0, what);
  }
}

// Input outside the contract is refused, never answered.
static void refusals() {
  auto refuses = [](const std::string& what, const std::function<void()>& f) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    expect(threw, "refuses " + what);
  };
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  auto build = [](int at, float v, const std::function<void(BuildOpt&)>& change) {
    Data d = synth("gauss", 200, 16, 1, 3);
    if (at >= 0) d.X[size_t(at)] = v;
    BuildOpt o = options({8}, 1);
    change(o);
    Index ix;
    ix.build(d.X.data(), d.N, d.D, o);
  };
  const auto keep = [](BuildOpt&) {};
  refuses("NaN in the corpus", [&] { build(37, nan, keep); });
  refuses("infinity in the corpus", [&] { build(3199, -inf, keep); });
  refuses("a norm of 1e17 and above", [&] { build(5, 2e17f, keep); });
  refuses("three norm blocks", [&] { build(-1, 0, [](BuildOpt& o) { o.nb = 3; }); });
  refuses("a first part of 40 coordinates", [&] { build(-1, 0, [](BuildOpt& o) { o.head = 40; }); });
  refuses("a code length that is not a multiple of 4", [&] { build(-1, 0, [](BuildOpt& o) { o.nib = {6}; }); });
  refuses("nine levels", [&] { build(-1, 0, [](BuildOpt& o) { o.nib.assign(9, 4); }); });
  refuses("a level without codes", [&] { build(-1, 0, [](BuildOpt& o) { o.nib = {8, 0}; }); });
  const Data d = synth("gauss", 200, 16, 1, 3);
  refuses("an empty corpus", [&] { Index ix; ix.build(d.X.data(), 0, 16, options({8}, 1)); });
  refuses("three dimensions", [&] { Index ix; ix.build(d.X.data(), 200, 3, options({8}, 1)); });
  refuses("4097 dimensions", [&] { const std::vector<float> x(4097, 1.0f); Index ix; ix.build(x.data(), 1, 4097, options({8}, 1)); });
  Index ix;
  ix.build(d.X.data(), d.N, d.D, options({8}, 1));
  const Searcher se(ix);
  Query s;
  std::vector<Hit> h;
  std::vector<float> q(16, 1.0f);
  refuses("k = 0", [&] { se.search(q.data(), 0, h, s); });
  q[9] = nan;
  refuses("NaN in the query", [&] { se.search(q.data(), 5, h, s); });
  q[9] = inf;
  refuses("infinity in the query", [&] { se.search(q.data(), 5, h, s); });
  q.assign(16, 0.0f);
  se.search(q.data(), 3, h, s);
  expect(h.size() == 3 && h[0].id == 0 && h[1].id == 1 && h[2].id == 2, "a zero query ties everything: ids 0, 1, 2");
}

// A stored index gives the same answers, and nothing but the intact file for the same vectors is accepted.
static void storage() {
  const char* path = "verify-index.tmp";
  Data d = synth("clustered", 700, 24, 20, 5);
  Index a;
  a.build(d.X.data(), d.N, d.D, options({8, 8}, 4));
  Store::save(a, path, 2);
  std::vector<char> good;
  {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error("cannot read the stored index");
    for (int c; (c = std::fgetc(f)) != EOF;) good.push_back(char(c));
    std::fclose(f);
  }
  auto put = [&](const std::vector<char>& bytes) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f || (!bytes.empty() && std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size())) throw std::runtime_error("cannot write the test file");
    std::fclose(f);
  };
  auto refused = [&] { Index b; try { Store::load(b, path, d.X.data(), d.N, d.D, 2); } catch (const std::exception&) { return true; } return false; };
  Index b;
  Store::load(b, path, d.X.data(), d.N, d.D, 2);
  const Searcher sa(a), sb(b);
  Query s;
  auto answers = [&](const Searcher& se) { return each(d, d.nq, [&](const float* q, std::vector<Hit>& h) { se.search(q, 10, h, s); }); };
  expect(wrong(answers(sa), answers(sb)) == 0, "a stored index gives the same answers");
  int tried = 0, accepted = 0;
  for (size_t i = 0; i < good.size(); i += 53) { std::vector<char> bad = good; bad[i] = char(bad[i] ^ (1 << (i % 8))); put(bad); ++tried; accepted += !refused(); }
  expect(tried > 300 && accepted == 0, "refuses an index file with one flipped bit: " + std::to_string(tried) + " tried, " + std::to_string(accepted) + " accepted");
  tried = accepted = 0;
  for (size_t n : {size_t(0), size_t(7), size_t(8), size_t(40), good.size() / 2, good.size() - 8, good.size() - 1}) { put({good.begin(), good.begin() + std::ptrdiff_t(n)}); ++tried; accepted += !refused(); }
  { std::vector<char> bad = good; bad.push_back(0); put(bad); ++tried; accepted += !refused(); }
  expect(accepted == 0, "refuses a truncated or extended index file: " + std::to_string(tried) + " tried, " + std::to_string(accepted) + " accepted");
  put(good);
  expect(!refused(), "accepts the restored file");
  d.X[size_t(d.N) * size_t(d.D) - 1] = std::nextafterf(d.X[size_t(d.N) * size_t(d.D) - 1], 9.0f);
  expect(refused(), "refuses the index when one vector component changed by one unit in the last place");
  std::remove(path);
}

static void small() {
  int8_kernels();
  for (const char* kind : {"gauss", "clustered", "ties", "copies", "permuted", "onehot", "wild"}) for (int D : {32, 100, 256}) exact_on(kind, 1536, D, 10, options({32, 16}, 4));
  for (const char* kind : {"clustered", "ties"}) for (int k : {1, 100}) exact_on(kind, 1536, 64, k, options({64, 32, 32}, 8));
  for (int N : {1, 2, 31, 32, 33, 65, 127}) exact_on("clustered", N, 40, 10, options({16, 16}, 2));
  for (int D : {4, 5, 7, 12}) exact_on("gauss", 700, D, 10, options({32, 16}, 4));
  exact_on("gauss", 1536, 128, 10, options({32, 16}, 4, 32));   // three quarters of the coordinates are not kept
  exact_on("axis", 4000, 64, 10, options({32, 16}, 4));
  extremes();
  expect(products > 100000, "the matrix product of the engine was used: " + std::to_string(products) + " rows times queries");
  controls();
  refusals();
  storage();
}

static void large(const std::string& dir, const std::string& name, int N, int nq, int T, bool with_lists, const std::string& index) {
  const Data d = corpus(dir, name, N, nq);
  const int k = 10, few = std::min(d.nq, 40);
  Index ix;
  Store::load(ix, index, d.X.data(), d.N, d.D, T);
  const Searcher se(ix);
  Stats st;
  Answers dense, a;
  gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), d.nq, k, dense, T);
  se.search_batch(d.Q.data(), d.nq, k, a, T, &st);
  add_digest(d, a);
  expect(wrong(a, dense) == 0, name + ": engine equals the dense product on " + std::to_string(d.nq) + " queries");
  const Answers head(dense.begin(), dense.begin() + few);
  const std::string on = " on " + std::to_string(few) + " queries";
  Query s;
  expect(wrong(each(d, few, [&](const float* q, std::vector<Hit>& h) { se.search(q, k, h, s); }), head) == 0, name + ": engine, one query at a time," + on);
  expect(wrong(each(d, few, [&](const float* q, std::vector<Hit>& h) { scan_f32(d.X.data(), d.N, d.D, ix.xmax, q, k, h); }), head) == 0, name + ": FP32 scan" + on);
  { Half half; make_half(d.X.data(), d.N, d.D, T, half); expect(wrong(each(d, few, [&](const float* q, std::vector<Hit>& h) { scan_f16(half, d.X.data(), d.N, d.D, ix.xmax, q, k, h); }), head) == 0, name + ": FP16 scan" + on); }
  { Int8Screen x; x.build(ix, T); Int8Screen::Q iq; Answers all; x.batch(d.Q.data(), d.nq, k, all, T); expect(wrong(all, dense) == 0, name + ": INT8 matrix product on " + std::to_string(d.nq) + " queries"); expect(wrong(each(d, few, [&](const float* q, std::vector<Hit>& h) { x.search(q, k, h, iq); }), head) == 0, name + ": INT8 screen" + on); }
  if (with_lists) { ListBaseline x; x.build(ix, T, true, true); ListBaseline::S ls;
    expect(wrong(each(d, few, [&](const float* q, std::vector<Hit>& h) { x.ivf_ti(q, k, h, ls); }), head) == 0, name + ": inverted file with triangle inequality" + on);
    expect(wrong(each(d, few, [&](const float* q, std::vector<Hit>& h) { x.progressive(q, k, h, ls); }), head) == 0, name + ": progressive Cauchy-Schwarz" + on); }
  const auto src = sources().find(name);
  if (src != sources().end() && src->second.n_off && d.N == src->second.N) {   // published lists come from FP32 scores: compare sets and report, near-ties may differ
    std::vector<i64> ids(size_t(d.nq) * 100);
    const int fd = open((dir + "/" + src->second.file).c_str(), O_RDONLY);
    if (fd < 0 || pread(fd, ids.data(), ids.size() * 8, off_t(src->second.n_off)) != ssize_t(ids.size() * 8)) throw std::runtime_error("cannot read the published neighbours");
    close(fd);
    int differ = 0;
    for (int i = 0; i < d.nq; ++i) { std::set<i64> p(&ids[size_t(i) * 100], &ids[size_t(i) * 100] + k); for (const Hit& h : dense[size_t(i)]) if (!p.count(h.id)) { ++differ; break; } }
    std::printf("info %s: top-10 set differs from the published FP32 list for %d of %d queries\n", name.c_str(), differ, d.nq);
  }
  std::printf("info %s: P %d, lists %d, survivors %.3f %%, exact scores per query %.1f, ambiguous %llu\n", name.c_str(), ix.P, ix.nlist, 100.0 * double(st.survivors) / d.nq / d.N, double(st.exact) / d.nq, static_cast<unsigned long long>(st.ambiguous));
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "small" && argc == 2) small();
  else if (mode == "large" && argc == 9) large(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]), std::atoi(argv[7]) != 0, argv[8]);
  else { std::fprintf(stderr, "usage: verify small | verify large DIR CORPUS N NQ THREADS LISTS INDEX\n"); return 2; }
  std::printf("digest %016llx\n%s\n", static_cast<unsigned long long>(digest), failures ? "FAIL" : "PASS");
  return failures != 0;
}
