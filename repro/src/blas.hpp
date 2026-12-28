// certvec: a BLAS library that is loaded at run time, as a baseline. Nothing in the engine needs it.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "base.hpp"
#include <dlfcn.h>

namespace cv {

class Blas {
  using Int32 = void (*)(int, int, int, int, int, int, float, const float*, int, const float*, int, float, float*, int);
  using Int64 = void (*)(int, int, int, i64, i64, i64, float, const float*, i64, const float*, i64, float, float*, i64);
  Int32 f32_ = nullptr;
  Int64 f64_ = nullptr;

 public:
  explicit Blas(const std::string& path) {
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) throw std::runtime_error(std::string("cannot load the BLAS library: ") + dlerror());
    f32_ = reinterpret_cast<Int32>(dlsym(h, "cblas_sgemm"));
    for (const char* name : {"scipy_cblas_sgemm64_", "cblas_sgemm64_"}) if (!f32_ && !f64_) f64_ = reinterpret_cast<Int64>(dlsym(h, name));
    if (!f32_ && !f64_) throw std::runtime_error("no cblas_sgemm in " + path);
  }
  // out[i * ldo + j] = <A_i, B_j>. The library has to be limited to one thread; the callers use several themselves.
  void product(const float* A, int na, const float* B, int nb, int D, float* out, size_t ldo) const {
    constexpr int ROWS = 101, PLAIN = 111, TRANSPOSED = 112;
    if (f32_) f32_(ROWS, PLAIN, TRANSPOSED, na, nb, D, 1.0f, A, D, B, D, 0.0f, out, int(ldo));
    else f64_(ROWS, PLAIN, TRANSPOSED, na, nb, D, 1.0f, A, D, B, D, 0.0f, out, i64(ldo));
  }
  // |fl(dot) - dot| <= c |a| |b| for any order of the additions: every product passes through at most D of them.
  static double error(int D) { return 1.01 * (D + 8) * 0x1p-24; }
};

}  // namespace cv
