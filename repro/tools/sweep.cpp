// certvec: the program behind the unpaired Arm timing in recorded_results/runs/arm-sweep-cortex-x925.json.
// g++ -std=c++20 -O3 -march=armv8.2-a+dotprod+i8mm -ffp-contract=off -pthread -I ../src sweep.cpp -o sweep
// SPDX-License-Identifier: Apache-2.0
//
// Experiment: batch time on one thread as a function of the length of the first part of the INT8 rows. The index is built once; for every
// length only the rows are encoded again.
// usage: sweep DIR CORPUS N NQ THREADS HEAD:HEAD:...
#include "base.hpp"
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>
#define private public   // encode_list
#include "baselines.hpp"
#include "config.hpp"
#include "data.hpp"
#undef private
using namespace cv;

static void set_head(Index& ix, int c1, int T) {
  ix.c1 = c1;
  double most = -1;
  for (int k = 0; k < std::min(ix.P, c1); ++k) { const double w = ix.lamq[size_t(k)] * ix.s8[size_t(k)] * ix.s8[size_t(k)]; if (w > most) { most = w; ix.heavy = k; } }
  int nn = 0;
  for (const Level& L : ix.lv) nn += L.NB;
  ABuf<float> en(size_t(ix.lstart.back()) * 32 * size_t(nn));
  std::vector<double> ym(size_t(T), 0.0), b1 = ym, hn = ym;
  std::vector<std::vector<double>> gn(size_t(T), std::vector<double>(size_t(c1 / 16), 0.0));
  parallel_for(size_t(ix.nlist), T, 1, [&](size_t a, size_t b, int t) { for (size_t l = a; l < b; ++l) ix.encode_list(int(l), nn, en, ym[size_t(t)], b1[size_t(t)], hn[size_t(t)], gn[size_t(t)]); });
  ix.head_norm = std::sqrt(*std::max_element(hn.begin(), hn.end())) * (1 + 1e-12);
  ix.group_norm.assign(size_t(c1 / 16), 0.0f);
  for (const auto& v : gn) for (size_t g = 0; g < v.size(); ++g) ix.group_norm[g] = std::max(ix.group_norm[g], up_f32(std::sqrt(v[g])));
}

int main(int argc, char** argv) {
  if (argc != 7) return 2;
  const int T = std::atoi(argv[5]);
  const Data d = corpus(argv[1], argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
  BuildOpt o;
  o.threads = T;
  Index ix;
  ix.build(d.X.data(), d.N, d.D, o);
  Int8Screen i8s;
  i8s.build(ix, T);
  std::vector<std::vector<Hit>> want, got;
  const auto times = [&](int rounds, auto f) { std::vector<double> v; for (int r = 0; r < rounds; ++r) { const double t = now(); f(); v.push_back((now() - t) / d.nq * 1e3); } return std::pair(median(v), *std::min_element(v.begin(), v.end())); };
  pin(1);
  const auto f = times(5, [&] { gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), d.nq, 10, want, 1); });
  const auto i = times(5, [&] { i8s.batch(d.Q.data(), d.nq, 10, got, 1); });
  std::printf("%s N %d D %d P %d nlist %d, chosen %d, built in %.0f s; median (best) ms: FP32 product %.3f (%.3f), INT8 product %.3f (%.3f)\n", argv[2], d.N, d.D, ix.P, ix.nlist, ix.c1, ix.build_s, f.first, f.second, i.first, i.second);
  const Searcher se(ix);
  for (const std::string& h : split(argv[6], ':')) {
    pin(0);
    set_head(ix, std::stoi(h), T);
    pin(1);
    Stats st;
    se.search_batch(d.Q.data(), d.nq, 10, got, 1, &st);
    int bad = 0;
    for (size_t a = 0; a < want.size(); ++a) for (size_t b = 0; b < want[a].size(); ++b) bad += want[a][b].id != got[a][b].id;
    const auto e = times(9, [&] { se.search_batch(d.Q.data(), d.nq, 10, got, 1); });
    std::printf("  head %4d: %.4f (%.4f) ms, survivors %.0f, exact %.1f, wrong %d\n", ix.c1, e.first, e.second, double(st.survivors) / d.nq, double(st.exact) / d.nq, bad);
    std::fflush(stdout);
    if (bad) return 1;
  }
}
