// certvec: timing against other exact methods on one corpus.
// usage: bench DIR CORPUS N THREADS ROUNDS CONFIG BLAS CELL...
//   CORPUS   a name from data.hpp, or a synthetic one such as gauss:384 (isotropic) or clustered:384
//   THREADS  for everything that is not timed
//   CONFIG   see config.hpp, or @FILE for an index that was stored by build.cpp
//   BLAS     a library with cblas_sgemm, limited to one thread by its environment variable, or -
//   CELL     single:K:QUERIES[:METHODS]          one query at a time on one thread
//            batch:K:QUERIES:THREADS[:METHODS]   all queries in one call
//   METHODS  single: f FP32 scan, h FP16 scan, i INT8 screen, t inverted file with triangle inequality, c progressive
//            Cauchy-Schwarz.  batch: m FP32 matrix product with the kernels of this package, b the same with BLAS, i INT8
//            matrix product as a screen.  By default all that are possible.
// Every method returns the certified exact top k, and every answer of every round is compared. In each round all methods run
// once, in rotating order, and the ratio method / engine is taken within the round. The interval covers the median ratio with
// at least 98 %: smallest to largest for 7 to 10 rounds, second smallest to second largest for 11 and more. A cell has a
// winner only if the interval excludes 1; otherwise it is undecided.
// SPDX-License-Identifier: Apache-2.0
#include "baselines.hpp"
#include "config.hpp"
#include "data.hpp"
#include "store.hpp"

using namespace cv;
using Answers = std::vector<std::vector<Hit>>;

struct Method { std::string name; std::function<void(Answers&)> run; std::vector<double> ms; };
struct Cell { bool single; int k, queries, threads; std::string methods; };

static bool same(const Answers& a, const Answers& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) if (a[i].size() != b[i].size() || !std::equal(a[i].begin(), a[i].end(), b[i].begin(), [](const Hit& x, const Hit& y) { return x.id == y.id; })) return false;
  return true;
}

static Cell parse_cell(const std::string& text, bool blas) {
  const std::vector<std::string> f = split(text, ':');
  const bool single = f.at(0) == "single";
  if (!single && f[0] != "batch") throw std::invalid_argument("unknown cell " + text);
  const size_t at = single ? 3 : 4;
  Cell c{single, std::stoi(f.at(1)), std::stoi(f.at(2)), single ? 1 : std::stoi(f.at(3)), f.size() > at ? f[at] : single ? "fhitc" : blas ? "mbi" : "mi"};
  if (c.k < 1 || c.queries < 1 || c.threads < 1 || c.methods.find_first_not_of(single ? "fhitc" : blas ? "mbi" : "mi") != std::string::npos) throw std::invalid_argument("bad cell " + text);
  return c;
}

int main(int argc, char** argv) {
  if (argc < 9) { std::fprintf(stderr, "usage: bench DIR CORPUS N THREADS ROUNDS CONFIG BLAS CELL...\n"); return 2; }
  const std::string name = argv[2], config = argv[6];
  const int n = std::atoi(argv[3]), T = std::atoi(argv[4]), rounds = std::max(7, std::atoi(argv[5]));
  const std::unique_ptr<Blas> blas(std::string(argv[7]) == "-" ? nullptr : new Blas(argv[7]));
  std::vector<Cell> cells;
  for (int a = 8; a < argc; ++a) cells.push_back(parse_cell(argv[a], blas != nullptr));
  int most = 0;
  for (const Cell& c : cells) most = std::max(most, c.queries);

  const Data d = corpus(argv[1], name, n, most);
  Index ix;
  if (config[0] == '@') Store::load(ix, config.substr(1), d.X.data(), d.N, d.D, T);
  else { Config c = parse_config(config); c.o.threads = T; ix.build(d.X.data(), d.N, d.D, c.o); }
  const Searcher se(ix);
  Int8Screen i8s;
  Half half;
  ListBaseline lists;
  std::string built;   // what these three hold: only what the current cell needs, to save memory
  std::string shape;
  for (const Level& lv : ix.lv) shape += (shape.empty() ? "" : ",") + std::to_string(lv.M);
  std::printf("{\"index\": {\"corpus\": \"%s\", \"N\": %d, \"D\": %d, \"codes\": \"%s\", \"head\": %d, \"P\": %d, \"nlist\": %d, \"stored\": %s, \"build_s\": %.1f, \"vectors_mb\": %.1f, \"codes_mb\": %.1f, \"rows_mb\": %.1f, \"other_mb\": %.1f}}\n",
              name.c_str(), d.N, d.D, shape.c_str(), ix.c1, ix.P, ix.nlist, config[0] == '@' ? "true" : "false", ix.build_s, double(d.X.bytes()) / 1e6, double(ix.code_bytes()) / 1e6, double(ix.row_bytes()) / 1e6, double(ix.aux_bytes()) / 1e6);

  int wrong = 0;
  for (const Cell& c : cells) {
    const int k = c.k, nq = std::min(c.queries, d.nq);
    const auto has = [&](char x) { return c.methods.find(x) != std::string::npos; };
    auto each = [&](auto g) { return [&d, nq, g](Answers& out) mutable { out.resize(size_t(nq)); for (int i = 0; i < nq; ++i) g(&d.Q[size_t(i) * size_t(d.D)], out[size_t(i)]); }; };
    Query q;
    Int8Screen::Q iq;
    ListBaseline::S ls;
    Stats st;
    std::vector<Method> m;
    if (c.single) {
      m.push_back({"engine", each([&](const float* x, std::vector<Hit>& h) { se.search(x, k, h, q, &st); }), {}});
      if (has('f')) m.push_back({"FP32 scan", each([&](const float* x, std::vector<Hit>& h) { scan_f32(d.X.data(), d.N, d.D, ix.xmax, x, k, h); }), {}});
      if (has('h')) m.push_back({"FP16 scan", each([&](const float* x, std::vector<Hit>& h) { scan_f16(half, d.X.data(), d.N, d.D, ix.xmax, x, k, h); }), {}});
      if (has('i')) m.push_back({"INT8 screen", each([&](const float* x, std::vector<Hit>& h) { i8s.search(x, k, h, iq); }), {}});
      if (has('t')) m.push_back({"inverted file, triangle inequality", each([&](const float* x, std::vector<Hit>& h) { lists.ivf_ti(x, k, h, ls); }), {}});
      if (has('c')) m.push_back({"progressive Cauchy-Schwarz", each([&](const float* x, std::vector<Hit>& h) { lists.progressive(x, k, h, ls); }), {}});
    } else {
      m.push_back({"engine", [&](Answers& out) { se.search_batch(d.Q.data(), nq, k, out, c.threads, &st); }, {}});
      if (has('m')) m.push_back({"FP32 matrix product", [&](Answers& out) { gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), nq, k, out, c.threads); }, {}});
      if (has('b')) m.push_back({"FP32 matrix product, BLAS", [&](Answers& out) { gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), nq, k, out, c.threads, blas.get()); }, {}});
      if (has('i')) m.push_back({"INT8 matrix product", [&](Answers& out) { i8s.batch(d.Q.data(), nq, k, out, c.threads); }, {}});
    }
    Answers want, got;
    pin(0);
    for (const char* part : {"i", "h", "tc"}) {
      std::string now_needed;
      for (const char* x = part; *x; ++x) if (has(*x)) now_needed += *x;
      std::string there;
      for (const char* x = part; *x; ++x) if (built.find(*x) != std::string::npos) there += *x;
      if (now_needed == there) continue;
      for (char x : there) built.erase(built.find(x), 1);
      built += now_needed;
      if (*part == 'i') { i8s = Int8Screen(); if (!now_needed.empty()) i8s.build(ix, T); }
      if (*part == 'h') { half = Half(); if (!now_needed.empty()) make_half(d.X.data(), d.N, d.D, T, half); }
      if (*part == 't') { lists = ListBaseline(); if (!now_needed.empty()) lists.build(ix, T, has('t'), has('c')); }
    }
    gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), nq, k, want, T);
    pin(c.threads);
    m[0].run(got);   // one untimed pass so that buffers exist
    st = Stats();
    int bad = !same(got, want);
    for (int r = 0; r < rounds; ++r) for (size_t j = 0; j < m.size(); ++j) {
      Method& x = m[(j + size_t(r)) % m.size()];
      const double t = now();
      x.run(got);
      x.ms.push_back((now() - t) / nq * 1e3);
      bad += !same(got, want);
    }
    wrong += bad;
    std::printf("{\"cell\": {\"corpus\": \"%s\", \"N\": %d, \"D\": %d, \"mode\": \"%s\", \"k\": %d, \"queries\": %d, \"threads\": %d, \"rounds\": %d, \"wrong\": %d, \"engine_ms\": %.4f, \"blocks\": [", name.c_str(), d.N, d.D, c.single ? "single" : "batch", k, nq, c.threads, rounds, bad, median(m[0].ms));
    const double qs = double(st.queries);
    for (size_t L = 0; c.single && L < ix.lv.size(); ++L) std::printf("%s%.4f", L ? ", " : "", double(st.blocks[L]) / qs / double(ix.lstart.back()));
    std::printf("], \"survivors_pct\": %.4f, \"exact_scores\": %.1f, \"against\": [", 100 * double(st.survivors) / qs / d.N, double(st.exact) / qs);
    const size_t trim = rounds >= 11;
    for (size_t j = 1; j < m.size(); ++j) {
      std::vector<double> ratio;
      for (size_t r = 0; r < size_t(rounds); ++r) ratio.push_back(m[j].ms[r] / m[0].ms[r]);
      std::sort(ratio.begin(), ratio.end());
      const double lo = ratio[trim], hi = ratio[ratio.size() - 1 - trim];
      std::printf("%s{\"method\": \"%s\", \"ms\": %.4f, \"over_engine\": [%.3f, %.3f, %.3f], \"winner\": \"%s\"}", j > 1 ? ", " : "", m[j].name.c_str(), median(m[j].ms), median(ratio), lo, hi, lo > 1 ? "engine" : hi < 1 ? "baseline" : "undecided");
    }
    std::printf("]}}\n");
    std::fflush(stdout);
  }
  return wrong != 0;
}
