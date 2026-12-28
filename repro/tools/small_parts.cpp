// certvec: the small checks of src/verify.cpp in parts that can run side by side. verify_all.py uses it to save time.
// usage: small_parts list            the numbers of all parts, in the order of small() in verify.cpp
//        small_parts NUMBER DIGEST   runs one part; DIGEST is the digest of all parts before it
//
// The checks are the functions of verify.cpp, which is included as it is; only the list of calls stands here again. Every part prints
// the digest after it. If each part starts with the digest that the one before ends with, the last digest is that of `verify small`.
// SPDX-License-Identifier: Apache-2.0
#define main static verify_main
#include "../src/verify.cpp"
#undef main

static std::vector<std::function<void()>> parts() {
  std::vector<std::function<void()>> all = {int8_kernels};
  const auto corpus = [&](const char* kind, int N, int D, int k, BuildOpt o) { all.push_back([=] { exact_on(kind, N, D, k, o); }); };
  for (const char* kind : {"gauss", "clustered", "ties", "copies", "permuted", "onehot", "wild"}) for (int D : {32, 100, 256}) corpus(kind, 1536, D, 10, options({32, 16}, 4));
  for (const char* kind : {"clustered", "ties"}) for (int k : {1, 100}) corpus(kind, 1536, 64, k, options({64, 32, 32}, 8));
  for (int N : {1, 2, 31, 32, 33, 65, 127}) corpus("clustered", N, 40, 10, options({16, 16}, 2));
  for (int D : {4, 5, 7, 12}) corpus("gauss", 700, D, 10, options({32, 16}, 4));
  corpus("gauss", 1536, 128, 10, options({32, 16}, 4, 32));
  corpus("axis", 4000, 64, 10, options({32, 16}, 4));
  for (void (*f)() : {extremes, controls, refusals, storage}) all.push_back(f);
  return all;
}

int main(int argc, char** argv) {
  const std::vector<std::function<void()>> all = parts();
  if (argc == 2 && std::string(argv[1]) == "list") {
    for (size_t i = 0; i < all.size(); ++i) std::printf("%zu\n", i);
    return 0;
  }
  if (argc != 3 || size_t(std::atoi(argv[1])) >= all.size()) { std::fprintf(stderr, "usage: small_parts list | small_parts NUMBER DIGEST\n"); return 2; }
  digest = std::stoull(argv[2], nullptr, 16);
  all[size_t(std::atoi(argv[1]))]();
  std::printf("products %llu\ndigest %016llx\n%s\n", static_cast<unsigned long long>(products), static_cast<unsigned long long>(digest), failures ? "FAIL" : "PASS");
  return failures != 0;
}
