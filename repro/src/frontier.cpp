// certvec: recall and time of APPROXIMATE search next to the exact engine. An inverted file that visits only some lists and
// an HNSW graph can both miss results. How many they miss is what this program measures; the engine misses none.
// usage: frontier graph DIR CORPUS N THREADS M EF_CONSTRUCTION FILE         builds and stores a graph with hnswlib 0.9.0
//        frontier time DIR CORPUS N THREADS ROUNDS QUERIES K INDEX GRAPH    one query at a time on one thread; with GRAPH = -
//                                                                            the inverted file, otherwise that graph
// All methods use the same FP32 kernel. In each round every method runs once, in rotating order. The ratio method / engine is
// taken within a round; the interval is the second smallest to the second largest ratio.
// SPDX-License-Identifier: Apache-2.0
#include "baselines.hpp"
#include "config.hpp"
#include "data.hpp"
#include "store.hpp"
#include <hnswlib/hnswlib.h>

using namespace cv;
using Ids = std::vector<std::vector<u32>>;

class Product : public hnswlib::SpaceInterface<float> {
  size_t d_;
  static float distance(const void* a, const void* b, const void* d) { return 1.0f - dot_f32(static_cast<const float*>(a), static_cast<const float*>(b), int(*static_cast<const size_t*>(d))); }

 public:
  explicit Product(int d) : d_(size_t(d)) {}
  size_t get_data_size() override { return d_ * sizeof(float); }
  hnswlib::DISTFUNC<float> get_dist_func() override { return distance; }
  void* get_dist_func_param() override { return &d_; }
};

// Inverted file over the engine's own lists with FP32 vectors stored list by list. Visits the `probes` lists whose centres have
// the largest inner product with the query.
class Ivf {
  const int D_, lists_;
  std::vector<u32> from_, id_;
  ABuf<float> centre_, vec_;
  std::vector<std::pair<float, u32>> order_, best_;

 public:
  Ivf(const Index& ix, int threads) : D_(ix.D), lists_(ix.nlist), from_(size_t(ix.nlist) + 1, 0), id_(size_t(ix.N)), centre_(size_t(ix.nlist) * size_t(ix.D)), vec_(size_t(ix.N) * size_t(ix.D)) {
    const size_t D = size_t(D_);
    for (size_t l = 0; l < size_t(lists_); ++l) from_[l + 1] = from_[l] + ix.lsize[l];
    parallel_for(size_t(lists_), threads, 1, [&](size_t a, size_t b, int) {
      for (size_t l = a; l < b; ++l) {
        std::vector<double> sum(D, 0.0);
        for (u32 i = 0; i < ix.lsize[l]; ++i) {
          const size_t t = from_[l] + i;
          id_[t] = ix.id[size_t(ix.lstart[l]) * 32 + i];
          std::memcpy(&vec_[t * D], ix.X + size_t(id_[t]) * D, D * sizeof(float));
          for (size_t d = 0; d < D; ++d) sum[d] += double(vec_[t * D + d]);
        }
        for (size_t d = 0; d < D; ++d) centre_[l * D + d] = ix.lsize[l] ? float(sum[d] / ix.lsize[l]) : 0.0f;
      }
    });
  }
  void search(const float* q, int k, int probes, std::vector<u32>& out) {
    const size_t D = size_t(D_);
    order_.clear();
    for (size_t l = 0; l < size_t(lists_); ++l) order_.push_back({-dot_f32(q, &centre_[l * D], D_), u32(l)});
    const auto n = std::ptrdiff_t(std::min(probes, lists_));
    std::partial_sort(order_.begin(), order_.begin() + n, order_.end());
    best_.clear();
    float cut = -std::numeric_limits<float>::infinity();
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      const size_t l = order_[size_t(i)].second;
      for (size_t t = from_[l]; t < from_[l + 1]; ++t) {
        const char* ahead = reinterpret_cast<const char*>(&vec_[t * D]) + 4096;
        for (size_t p = 0; p < D * sizeof(float); p += 64) __builtin_prefetch(ahead + p);
        const float s = dot_f32(q, &vec_[t * D], D_);
        if (s <= cut) continue;
        best_.insert(std::upper_bound(best_.begin(), best_.end(), std::pair<float, u32>{s, id_[t]}, std::greater<>()), {s, id_[t]});
        if (best_.size() > size_t(k)) best_.pop_back();
        if (best_.size() == size_t(k)) cut = best_.back().first;
      }
    }
    out.clear();
    for (const auto& b : best_) out.push_back(b.second);
  }
};

static int graph(char** a) {
  const Data d = corpus(a[0], a[1], std::atoi(a[2]), 1);
  const int threads = std::atoi(a[3]), M = std::atoi(a[4]), ef = std::atoi(a[5]);
  Product space(d.D);
  const double t = now();
  hnswlib::HierarchicalNSW<float> g(&space, size_t(d.N), size_t(M), size_t(ef));
  parallel_for(size_t(d.N), threads, 64, [&](size_t b, size_t e, int) { for (size_t i = b; i < e; ++i) g.addPoint(&d.X[i * size_t(d.D)], i); });
  const double s = now() - t;
  g.saveIndex(a[6]);
  std::printf("{\"corpus\": \"%s\", \"N\": %d, \"D\": %d, \"M\": %d, \"ef_construction\": %d, \"threads\": %d, \"build_s\": %.1f}\n", a[1], d.N, d.D, M, ef, threads, s);
  return 0;
}

struct Method { std::string name, setting; bool certified; std::function<void(Ids&)> run; std::vector<double> ms; double recall = 0, complete = 0; };

static int timing(char** a) {
  const int threads = std::atoi(a[3]), rounds = std::max(5, std::atoi(a[4])), k = std::atoi(a[6]);
  const Data d = corpus(a[0], a[1], std::atoi(a[2]), std::atoi(a[5]));
  const size_t D = size_t(d.D), nq = size_t(d.nq);
  Index ix;
  Store::load(ix, a[7], d.X.data(), d.N, d.D, threads);
  const Searcher se(ix);
  Product space(d.D);
  std::unique_ptr<Ivf> ivf;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> g;
  if (std::string(a[8]) == "-") ivf = std::make_unique<Ivf>(ix, threads);
  else g = std::make_unique<hnswlib::HierarchicalNSW<float>>(&space, a[8]);
  if (g && g->cur_element_count != size_t(d.N)) throw std::runtime_error("the graph was built for another corpus");

  std::vector<std::vector<Hit>> want;
  gemm_f32(d.X.data(), d.N, d.D, ix.xmax, d.Q.data(), d.nq, k, want, threads);
  std::vector<Method> m;
  Query q;
  std::vector<Hit> h;
  auto each = [&](auto f) { return [&d, nq, D, f](Ids& out) mutable { out.resize(nq); for (size_t i = 0; i < nq; ++i) f(&d.Q[i * D], out[i]); }; };
  m.push_back({"certvec", "exact", true, each([&](const float* x, std::vector<u32>& out) { se.search(x, k, h, q); out.clear(); for (const Hit& t : h) out.push_back(t.id); }), {}});
  if (ivf) for (int probes = 1; probes <= std::min(512, ix.nlist); probes *= 2) m.push_back({"inverted file", "probes " + std::to_string(probes), false, each([&, probes](const float* x, std::vector<u32>& out) { ivf->search(x, k, probes, out); }), {}});
  if (g) for (int ef = std::max(10, k); ef <= 2560; ef *= 2) m.push_back({"HNSW", "ef " + std::to_string(ef), false, each([&, ef](const float* x, std::vector<u32>& out) { g->setEf(size_t(ef)); out.clear(); for (auto r = g->searchKnn(x, size_t(k)); !r.empty(); r.pop()) out.push_back(u32(r.top().second)); }), {}});

  int bad = 0;
  Ids got;
  pin(1);
  for (Method& x : m) {   // answers do not change between rounds; this pass also warms the buffers
    x.run(got);
    size_t right = 0, full = 0;
    for (size_t i = 0; i < nq; ++i) {
      const float* qi = &d.Q[i * D];
      const std::vector<Hit>& w = want[i];
      const double last = dot_f64(qi, &d.X[size_t(w.back().id) * D], d.D);   // a vector that ties with the last one is right too
      size_t n = 0;
      for (u32 id : got[i]) n += std::any_of(w.begin(), w.end(), [&](const Hit& t) { return t.id == id; }) || dot_f64(qi, &d.X[size_t(id) * D], d.D) >= last;
      right += n;
      full += n >= w.size();
      if (x.certified) for (size_t j = 0; j < w.size(); ++j) bad += j >= got[i].size() || got[i][j] != w[j].id;
    }
    x.recall = double(right) / double(nq * size_t(std::min(k, d.N)));
    x.complete = double(full) / double(nq);
  }
  for (int r = 0; r < rounds; ++r) for (size_t j = 0; j < m.size(); ++j) {
    Method& x = m[(j + size_t(r)) % m.size()];
    const double t = now();
    x.run(got);
    x.ms.push_back((now() - t) / double(nq) * 1e3);
  }
  for (const Method& x : m) {
    std::vector<double> ratio;
    for (size_t r = 0; r < size_t(rounds); ++r) ratio.push_back(x.ms[r] / m[0].ms[r]);
    std::sort(ratio.begin(), ratio.end());
    std::printf("{\"point\": {\"corpus\": \"%s\", \"N\": %d, \"D\": %d, \"k\": %d, \"queries\": %d, \"rounds\": %d, \"method\": \"%s\", \"setting\": \"%s\", \"certified\": %s, \"recall\": %.5f, \"complete_answers\": %.4f, \"ms\": %.4f, \"over_engine\": [%.3f, %.3f, %.3f]}}\n",
                a[1], d.N, d.D, k, d.nq, rounds, x.name.c_str(), x.setting.c_str(), x.certified ? "true" : "false", x.recall, x.complete, median(x.ms), median(ratio), ratio[1], ratio[ratio.size() - 2]);
  }
  return bad != 0;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "graph" && argc == 9) return graph(argv + 2);
  if (mode == "time" && argc == 11) return timing(argv + 2);
  std::fprintf(stderr, "usage: frontier graph DIR CORPUS N THREADS M EF_CONSTRUCTION FILE\n       frontier time DIR CORPUS N THREADS ROUNDS QUERIES K INDEX GRAPH\n");
  return 2;
}
