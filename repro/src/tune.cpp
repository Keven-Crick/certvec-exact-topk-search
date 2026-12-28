// certvec: builds several index configurations on one real corpus and times each against the dense matrix product, one
// thread. Every round runs baseline, batch and single-query mode back to back; ratios are taken within a round.
// usage: tune DIR CORPUS N NQ BUILD_THREADS ROUNDS CONFIG...
// CONFIG: see config.hpp
// SPDX-License-Identifier: Apache-2.0
#include "baselines.hpp"
#include "config.hpp"
#include "data.hpp"

using namespace cv;

static int wrong(const std::vector<std::vector<Hit>>& a, const std::vector<std::vector<Hit>>& b) {
  int n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += a[i].size() != b[i].size() || !std::equal(a[i].begin(), a[i].end(), b[i].begin(), [](const Hit& x, const Hit& y) { return x.id == y.id; });
  return n;
}

int main(int argc, char** argv) {
  if (argc < 8) { std::fprintf(stderr, "usage: tune DIR CORPUS N NQ BUILD_THREADS ROUNDS CONFIG...\n"); return 2; }
  const std::string name = argv[2];
  const int nq = std::atoi(argv[4]), threads = std::atoi(argv[5]), rounds = std::max(1, std::atoi(argv[6])), k = 10;
  const Data d = corpus(argv[1], name, std::atoi(argv[3]), nq);
  std::vector<std::vector<Hit>> ref;
  int all_wrong = 0;
  for (int a = 7; a < argc; ++a) {
    Config c = parse_config(argv[a]);
    c.o.threads = threads;
    Index ix;
    pin(0);
    ix.build(d.X.data(), d.N, d.D, c.o);
    pin(1);
    const Searcher se(ix);
    Query q;
    Stats st;
    std::vector<std::vector<Hit>> dense, batch, single(d.nq);
    std::vector<double> tg, tb, ts, rb, rs;
    int bad = 0;
    for (int r = 0; r < rounds; ++r) {
      const double t0 = now();
      gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), d.nq, k, dense, 1);
      const double t1 = now();
      se.search_batch(d.Q.data(), d.nq, k, batch, 1);
      const double t2 = now();
      st = Stats();
      for (int i = 0; i < d.nq; ++i) se.search(&d.Q[size_t(i) * d.D], k, single[i], q, &st);
      const double t3 = now();
      if (ref.empty()) ref = dense;
      bad += wrong(ref, dense) + wrong(ref, batch) + wrong(ref, single);
      tg.push_back((t1 - t0) / d.nq * 1e3); tb.push_back((t2 - t1) / d.nq * 1e3); ts.push_back((t3 - t2) / d.nq * 1e3);
      rb.push_back((t1 - t0) / (t2 - t1)); rs.push_back((t1 - t0) / (t3 - t2));
    }
    all_wrong += bad;
    const double n = double(st.queries);
    std::printf("{\"config\": \"%s\", \"corpus\": \"%s\", \"N\": %d, \"D\": %d, \"queries\": %d, \"P\": %d, \"head\": %d, \"nlist\": %d, \"build_s\": %.1f, \"code_mb\": %.1f, \"row_mb\": %.1f, \"wrong\": %d, ", argv[a], name.c_str(), d.N, d.D, d.nq, ix.P, ix.c1, ix.nlist, ix.build_s, double(ix.code_bytes()) / 1e6, double(ix.row_bytes()) / 1e6, bad);
    std::printf("\"dense_ms\": %.3f, \"batch_ms\": %.3f, \"single_ms\": %.3f, \"dense_over_batch\": [%.2f, %.2f, %.2f], \"dense_over_single\": [%.2f, %.2f, %.2f], \"blocks\": [", median(tg), median(tb), median(ts), median(rb), *std::min_element(rb.begin(), rb.end()), *std::max_element(rb.begin(), rb.end()), median(rs), *std::min_element(rs.begin(), rs.end()), *std::max_element(rs.begin(), rs.end()));
    for (size_t L = 0; L < ix.lv.size(); ++L) std::printf("%s%.3f", L ? ", " : "", double(st.blocks[L]) / n / double(ix.lstart.back()));
    std::printf("], \"survivors_pct\": %.3f, \"row1\": %.0f, \"row2\": %.0f, \"exact\": %.1f, \"ambiguous\": %.3f}\n", 100 * double(st.survivors) / n / d.N, double(st.row1) / n, double(st.row2) / n, double(st.exact) / n, double(st.ambiguous) / n);
    std::fflush(stdout);
  }
  return all_wrong != 0;
}
