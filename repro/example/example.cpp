// certvec: smallest complete use. Exact top 3 of random vectors, many queries at once and one at a time.
// SPDX-License-Identifier: Apache-2.0
// g++ -std=c++20 -O3 -march=x86-64-v3 -ffp-contract=off -pthread -I ../src example.cpp -o example      (Arm: -march=armv8.2-a+dotprod+i8mm)
#include "search.hpp"
#include "store.hpp"
#include <random>

int main() {
  const int count = 20000, dims = 256, nq = 4, k = 3, threads = 4;
  std::mt19937 gen(1);
  std::normal_distribution<float> gauss;
  std::vector<float> vectors(size_t(count) * dims), queries(size_t(nq) * dims);
  for (float& x : vectors) x = gauss(gen);
  for (float& x : queries) x = gauss(gen);

  cv::BuildOpt options;
  options.threads = threads;
  cv::Index index;
  index.build(vectors.data(), count, dims, options);   // the vectors stay with the caller and have to outlive the index
  const cv::Searcher searcher(index);

  std::vector<std::vector<cv::Hit>> answers;           // many queries at once: the faster way
  searcher.search_batch(queries.data(), nq, k, answers, threads);

  cv::Query buffers;                                   // one query; the buffers can be used again for the next
  std::vector<cv::Hit> hits;
  searcher.search(queries.data(), k, hits, buffers);

  for (const cv::Hit& h : hits) std::printf("vector %u, score between %.17g and %.17g\n", h.id, h.lo, h.hi);
  bool same = hits.size() == answers[0].size();
  for (size_t i = 0; same && i < hits.size(); ++i) same = hits[i].id == answers[0][i].id;
  std::puts(same ? "both ways agree" : "DIFFERENT");

  cv::Store::save(index, "example.cvx", threads);
  cv::Index again;
  cv::Store::load(again, "example.cvx", vectors.data(), count, dims, threads);   // refuses a damaged file and other vectors
  std::remove("example.cvx");
  return same ? 0 : 1;
}
