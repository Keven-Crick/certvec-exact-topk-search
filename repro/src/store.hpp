// certvec: an index on disk.
// SPDX-License-Identifier: Apache-2.0
//
// The file holds everything except the vectors, a fingerprint of the vectors it was built for and a fingerprint of itself.
// load() refuses a file that is truncated, extended, changed, of another version or built for other vectors. An index that
// does not belong to its vectors would lose results without any sign of it. Little-endian; the same file works on x86-64 and
// AArch64.
#pragma once
#include "index.hpp"
#include <type_traits>

namespace cv {

// For a fixed w this is a bijection of h, and for a fixed h a bijection of w. In a chain of such steps a change of one word
// therefore always changes the result.
inline u64 stir(u64 h, u64 w) {
  h = (h ^ w) * 0x9e3779b97f4a7c15ull;
  return h ^ (h >> 32);
}

// 64-bit fingerprint of n bytes. It protects against accidents, not against somebody who builds a collision on purpose.
inline u64 fingerprint(const void* data, size_t n, int threads) {
  constexpr size_t BLOCK = size_t(1) << 20;
  const char* p = static_cast<const char*>(data);
  std::vector<u64> part((n + BLOCK - 1) / BLOCK);
  parallel_for(part.size(), threads, 4, [&](size_t a, size_t b, int) {
    for (size_t i = a; i < b; ++i) {
      const char* s = p + i * BLOCK;
      const size_t bytes = std::min(BLOCK, n - i * BLOCK), whole = bytes / 32;
      u64 h[4] = {1, 2, 3, 4}, w[4];
      for (size_t k = 0; k < whole; ++k) { std::memcpy(w, s + 32 * k, 32); for (int j = 0; j < 4; ++j) h[j] = stir(h[j], w[j]); }
      std::memset(w, 0, sizeof w);
      std::memcpy(w, s + 32 * whole, bytes - 32 * whole);
      for (int j = 0; j < 4; ++j) h[j] = stir(h[j], w[j]);
      part[i] = stir(stir(stir(h[0], h[1]), h[2]), h[3]);
    }
  });
  u64 r = stir(5, n);
  for (u64 x : part) r = stir(r, x);
  return r;
}

class Store {
 public:
  static void save(const Index& ix, const std::string& path, int threads) {
    const std::string part = path + ".part";
    {
      Store s(part, true, threads);
      u64 corpus = fingerprint(ix.X, size_t(ix.N) * size_t(ix.D) * sizeof(float), threads);
      s.value(corpus);
      s.fields(const_cast<Index&>(ix));   // only read when saving
      const u64 h = s.hash_;
      s.raw(const_cast<u64*>(&h), sizeof h);
      if (std::fflush(s.file_.get()) != 0) throw std::runtime_error("certvec: cannot write " + part);
    }
    if (std::rename(part.c_str(), path.c_str()) != 0) throw std::runtime_error("certvec: cannot create " + path);
  }

  // X has to hold the same N x D vectors as at build time. It is not copied and has to outlive the index. out changes only if
  // everything is in order.
  static void load(Index& out, const std::string& path, const float* X, int N, int D, int threads) {
    Store s(path, false, threads);
    Index ix;
    u64 corpus = 0, h = 0;
    s.value(corpus);
    s.fields(ix);
    const u64 want = s.hash_;
    s.raw(&h, sizeof h);
    if (h != want || s.left_ != 0) throw std::runtime_error("certvec: " + path + " is damaged");
    if (ix.N != N || ix.D != D || corpus != fingerprint(X, size_t(N) * size_t(D) * sizeof(float), threads)) throw std::runtime_error("certvec: " + path + " was built for other vectors");
    ix.X = X;
    out = std::move(ix);
  }

 private:
  struct Close { void operator()(std::FILE* f) const { std::fclose(f); } };
  std::unique_ptr<std::FILE, Close> file_;
  const bool save_;
  const int threads_;
  size_t left_ = 0;   // bytes of the file that are not read yet
  u64 hash_ = 1;

  Store(const std::string& path, bool save, int threads) : file_(std::fopen(path.c_str(), save ? "wb" : "rb")), save_(save), threads_(threads) {
    if (!file_) throw std::runtime_error("certvec: cannot open " + path);
    if (!save_) {
      if (std::fseek(file_.get(), 0, SEEK_END) != 0) throw std::runtime_error("certvec: cannot read " + path);
      left_ = size_t(std::ftell(file_.get()));
      std::rewind(file_.get());
    }
    char magic[8] = {'C', 'E', 'R', 'T', 'V', 'E', 'C', '3'}, have[8];
    std::memcpy(have, magic, 8);
    raw(have, 8);
    if (std::memcmp(have, magic, 8) != 0) throw std::runtime_error("certvec: " + path + " is not an index of this version");
  }

  void raw(void* p, size_t n) {
    if (save_) {
      if (std::fwrite(p, 1, n, file_.get()) != n) throw std::runtime_error("certvec: cannot write the index");
    } else {
      if (n > left_ || std::fread(p, 1, n, file_.get()) != n) throw std::runtime_error("certvec: the index file is too short");
      left_ -= n;
    }
    hash_ = stir(hash_, fingerprint(p, n, threads_));
  }
  template <class T> void value(T& x) {
    static_assert(std::is_arithmetic_v<T>);
    raw(&x, sizeof x);
  }
  template <class V> void array(V& v) {
    u64 n = v.size();
    value(n);
    if (!save_) {
      if (n > left_ / sizeof(v[0])) throw std::runtime_error("certvec: the index file is damaged");
      v.resize(size_t(n));
    }
    if (n) raw(v.data(), size_t(n) * sizeof(v[0]));
  }
  void fields(Index& ix) {
    value(ix.N); value(ix.D); value(ix.P); value(ix.Pp); value(ix.nlist); value(ix.c1); value(ix.heavy);
    value(ix.mu_norm); value(ix.xmax); value(ix.ymax); value(ix.eta); value(ix.b1max); value(ix.head_norm); value(ix.build_s);
    array(ix.mu); array(ix.W); array(ix.G); array(ix.lstart); array(ix.lsize); array(ix.id); array(ix.s8); array(ix.group_norm);
    u64 stride = ix.rstride, levels = ix.lv.size();
    value(stride); value(levels);
    if (levels > 8) throw std::runtime_error("certvec: the index file is damaged");
    if (!save_) { ix.rstride = size_t(stride); ix.lv.clear(); ix.lv.resize(size_t(levels)); }
    array(ix.rows);
    for (Level& lv : ix.lv) {
      u64 bytes = lv.stride;
      value(lv.M); value(lv.NB); value(bytes);
      if (!save_) lv.stride = size_t(bytes);
      array(lv.g); array(lv.at); array(lv.dim); array(lv.book); array(lv.freq); array(lv.blk); array(lv.lev); array(lv.code);
    }
  }
};

}  // namespace cv
