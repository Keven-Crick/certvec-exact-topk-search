// certvec: builds an index for one corpus and stores it, so that timed runs only have to load it.
// usage: build DIR CORPUS N THREADS CONFIG FILE       (CONFIG: see config.hpp)
// SPDX-License-Identifier: Apache-2.0
#include "config.hpp"
#include "data.hpp"
#include "store.hpp"

using namespace cv;

int main(int argc, char** argv) {
  if (argc != 7) { std::fprintf(stderr, "usage: build DIR CORPUS N THREADS CONFIG FILE\n"); return 2; }
  const std::string name = argv[2];
  const int threads = std::atoi(argv[4]);
  const Data d = corpus(argv[1], name, std::atoi(argv[3]), 1);
  Config c = parse_config(argv[5]);
  c.o.threads = threads;
  Index ix, back;
  ix.build(d.X.data(), d.N, d.D, c.o);
  Store::save(ix, argv[6], threads);
  Store::load(back, argv[6], d.X.data(), d.N, d.D, threads);
  std::printf("{\"corpus\": \"%s\", \"N\": %d, \"D\": %d, \"config\": \"%s\", \"head\": %d, \"P\": %d, \"nlist\": %d, \"threads\": %d, \"build_s\": %.1f, \"vectors_mb\": %.1f, \"codes_mb\": %.1f, \"rows_mb\": %.1f, \"other_mb\": %.1f}\n",
              name.c_str(), back.N, back.D, argv[5], back.c1, back.P, back.nlist, threads, back.build_s, double(d.X.bytes()) / 1e6, double(back.code_bytes()) / 1e6, double(back.row_bytes()) / 1e6, double(back.aux_bytes()) / 1e6);
}
