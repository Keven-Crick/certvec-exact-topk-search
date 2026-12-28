// certvec: corpora. Real embeddings are read from contiguous arrays inside pinned files; synthetic ones use integer-only
// random numbers, so every ISA sees the same bits.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "base.hpp"
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <unistd.h>
namespace cv {
struct Data { std::string name; int N = 0, D = 0, nq = 0; ABuf<float> X, Q; };
struct Source { const char* file; const char* sha256; int N, D, nq; u64 x_off, q_off, n_off; };   // n_off: published top-100 ids (int64), 0 if none
inline const std::map<std::string, Source>& sources() {
  static const std::map<std::string, Source> m = {
    {"minilm384", {"yahoo-minilm-384-normalized.hdf5", "8b0519850249d7ea4aea258eb43ae837dca1bb2f7a85ee0a5145afdb699c4136", 677305, 384, 1000, 6144, 1040346624, 1041884672}},
    {"nomic768", {"arxiv-nomic-768-normalized.hdf5", "8be0993b978b0d0ef023d21d878251a5ed09e058adb25994553c08388d37d414", 1344643, 768, 1000, 6144, 4130749440, 4133823488}},
    {"mxbai1024", {"agnews-mxbai-1024-euclidean.hdf5", "acb2712c1717e1309e316c20701e534bc4d3015917e6b7667baed2b3592218d0", 769382, 1024, 1000, 6144, 3151394816, 0}},
    {"ada1536", {"ada002-dbpedia-999000x1536.f32", "4ea01bd18fd101377b574a57b71616a65e05f46892e6a964521b7449e160c19d", 999000, 1536, 1000, 0, 6137856000, 0}},
  };
  return m;
}
inline void read_floats(int fd, u64 off, float* dst, size_t n) { char* p = reinterpret_cast<char*>(dst); size_t left = n * 4; while (left) { ssize_t r = pread(fd, p, std::min<size_t>(left, size_t(1) << 28), off_t(off)); if (r <= 0) throw std::runtime_error("certvec: short read"); p += r; off += u64(r); left -= size_t(r); } }
inline Data load_raw(const std::string& path, const std::string& name, int N, int D, int nq, u64 xo, u64 qo) {
  Data d; d.name = name; d.N = N; d.D = D; d.nq = nq; int fd = open(path.c_str(), O_RDONLY); if (fd < 0) throw std::runtime_error("certvec: cannot open " + path);
  d.X.resize(size_t(N) * D); d.Q.resize(size_t(nq) * D); read_floats(fd, xo, d.X.data(), size_t(N) * D); read_floats(fd, qo, d.Q.data(), size_t(nq) * D); close(fd); return d;
}
// kinds: gauss (isotropic, normalised), clustered (unit-norm mixture), ties (few distinct vectors), copies (whole blocks of
// one vector: the centre codes carry the score; use N = 256 m), permuted (the same numbers in another order: every score
// ties exactly although FP64 sums differ), onehot (16 distinct vectors in different lists, all tied), giants (eight
// vectors 20 times as long, which saturate the INT8 rows; use N >= 20000), wild (norms over 12 decades), axis (the mean and every
// query are the first axis, the queries with one more entry between 0 and 1e-30; use N = 4000)
inline Data synth(const std::string& kind, int N, int D, int nq, u64 seed) {
  Data d; d.name = kind; d.N = N; d.D = D; d.nq = nq; d.X.resize(size_t(N) * D); d.Q.resize(size_t(nq) * D); Rng r(seed);
  auto unit = [&](float* v) { double s = 0; for (int i = 0; i < D; ++i) s += double(v[i]) * v[i]; const float f = s > 0 ? float(1 / std::sqrt(s)) : 0.0f; for (int i = 0; i < D; ++i) v[i] *= f; };
  auto gauss = [&](float* v) { for (int i = 0; i < D; ++i) v[i] = r.gauss(); };
  if (kind == "gauss") { for (int i = 0; i < N; ++i) { gauss(&d.X[size_t(i) * D]); unit(&d.X[size_t(i) * D]); } for (int i = 0; i < nq; ++i) { gauss(&d.Q[size_t(i) * D]); unit(&d.Q[size_t(i) * D]); } }
  else if (kind == "clustered") { const int c = 64; std::vector<float> m(size_t(c) * D); for (int i = 0; i < c; ++i) gauss(&m[size_t(i) * D]); auto mk = [&](float* v) { const float* b = &m[r.below(c) * D]; for (int i = 0; i < D; ++i) v[i] = b[i] + 0.7f * r.gauss(); unit(v); }; for (int i = 0; i < N; ++i) mk(&d.X[size_t(i) * D]); for (int i = 0; i < nq; ++i) mk(&d.Q[size_t(i) * D]); }
  else if (kind == "ties") { std::vector<float> m(size_t(8) * D); for (float& v : m) v = float(int(r.below(7)) - 3); for (int i = 0; i < N; ++i) std::memcpy(&d.X[size_t(i) * D], &m[r.below(8) * D], D * 4); for (int i = 0; i < nq; ++i) for (int k = 0; k < D; ++k) d.Q[size_t(i) * D + k] = float(int(r.below(5)) - 2); }
  else if (kind == "copies") { std::vector<float> m(size_t(8) * D); for (float& v : m) v = float(int(r.below(7)) - 3); for (int i = 0; i < N; ++i) std::memcpy(&d.X[size_t(i) * D], &m[size_t(i / 32 % 8) * D], size_t(D) * 4); for (int i = 0; i < nq; ++i) for (int k = 0; k < D; ++k) d.Q[size_t(i) * D + k] = float(int(r.below(5)) - 2); }
  else if (kind == "permuted") { std::vector<float> m(D); for (float& v : m) { const float g = r.gauss(); const int e = int(r.below(41)) - 20; v = std::ldexp(g, e); } for (int i = 0; i < N; ++i) { float* v = &d.X[size_t(i) * D]; std::memcpy(v, m.data(), size_t(D) * 4); for (int k = D - 1; k > 0; --k) std::swap(v[k], v[r.below(u64(k) + 1)]); } for (int i = 0; i < nq; ++i) for (int k = 0; k < D; ++k) d.Q[size_t(i) * D + k] = float(i + 1); }
  else if (kind == "onehot") { for (int i = 0; i < N; ++i) for (int k = 0; k < D; ++k) d.X[size_t(i) * D + k] = k == i % 16 * D / 16 ? 4.0f : 1.0f; for (int i = 0; i < nq; ++i) for (int k = 0; k < D; ++k) d.Q[size_t(i) * D + k] = float(i + 1); }
  else if (kind == "giants") { for (int i = 0; i < N; ++i) { float* v = &d.X[size_t(i) * D]; gauss(v); if (i % (N / 8) == N / 16) for (int k = 0; k < D; ++k) v[k] *= 20.0f; } for (int i = 0; i < nq; ++i) gauss(&d.Q[size_t(i) * D]); }
  else if (kind == "wild") { auto mk = [&](float* v) { gauss(v); const float f = std::ldexp(1.0f, int(r.below(41)) - 20); for (int i = 0; i < D; ++i) v[i] *= f; }; for (int i = 0; i < N; ++i) mk(&d.X[size_t(i) * D]); for (int i = 0; i < nq; ++i) mk(&d.Q[size_t(i) * D]); }
  else if (kind == "axis") { for (int i = 0; i < N; i += 4) { const float a = i == 2000 || i == 2800 ? 0.625f : 0.5f; for (int k = 1; k < D; ++k) { const float v = 0.02f * r.gauss(); for (int j = 0; j < 4; ++j) d.X[size_t(i + j) * D + k] = j % 2 ? -v : v; } for (int j = 0; j < 4; ++j) d.X[size_t(i + j) * D] = j < 2 ? 1 + a : 1 - a; } const float tiny[] = {0.0f, 1e-37f, 1e-30f, 1e-40f, 1e-36f}; for (int i = 0; i < nq; ++i) { d.Q[size_t(i) * D] = i % 2 ? 1.0f : -1.0f; d.Q[size_t(i) * D + 1 + i % (D - 1)] = tiny[i % 5]; } }
  else throw std::invalid_argument("certvec: unknown synthetic corpus " + kind);
  return d;
}
// A corpus by name: one of sources(), read from its file in dir, or KIND:D for a synthetic one. The vectors do not depend on nq.
inline Data corpus(const std::string& dir, const std::string& name, int N, int nq) {
  const size_t colon = name.find(':');
  if (colon != std::string::npos) return synth(name.substr(0, colon), N, std::stoi(name.substr(colon + 1)), nq, 7);
  const auto s = sources().find(name);
  if (s == sources().end()) throw std::invalid_argument("unknown corpus " + name);
  const Source& f = s->second;
  return load_raw(dir + "/" + f.file, name, std::min(N, f.N), f.D, std::min(nq, f.nq), f.x_off, f.q_off);
}
}  // namespace cv
