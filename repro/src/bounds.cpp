// certvec: bound check. For every vector and every code level this recomputes the packed scan value with plain integer
// arithmetic and checks that the SIMD value is identical, that no sum exceeds 16 bits, and that the resulting upper bound is
// not below the exact inner product. For every query it also checks that the worst possible combination of codes would still
// fit 16 bits. The same for the INT8 rows and the matrix product: products equal plain integer arithmetic, no bound is below the
// exact score, and a row is reported when its own score is the threshold. Half of the queries are corpus vectors, the case with
// the least slack.
// SPDX-License-Identifier: Apache-2.0
#include "data.hpp"
#include "search.hpp"

namespace cv {

struct Count { u64 checked = 0, differs = 0, overflow = 0, below = 0, clipped = 0, worst = 0; };

struct Probe {
  static u32 nibble(const u8* c, int j, u32 v) { return (c[size_t(j / 2) * 32 + v] >> (4 * (j & 1))) & 15u; }
  static u32 avg(u32 a, u32 b) { return (a + b + 1) / 2; }

  // Rounded-up averages of n groups of four entries of 8-bit tables.
  static u64 averages(const u8* c, const u8* t, int n, u32 v) {
    u64 r = 0;
    for (int i = 0; i < n; ++i) {
      u32 a[4];
      for (int j = 0; j < 4; ++j) a[j] = t[size_t(4 * i + j) * 16 + nibble(c, 4 * i + j, v)];
      r += avg(avg(a[0], a[1]), avg(a[2], a[3]));
    }
    return r;
  }

  // Largest value that any combination of codes could give with the tables of this query.
  static u64 worst_case(const Index& ix, const Query& s) {
    u64 codes = 0, worst = 0;
    for (size_t L = 0; L < ix.lv.size(); ++L) {
      const Level& lv = ix.lv[L];
      const u8 *t = &s.tab[s.at[L]], *lo = t + size_t(lv.M) * 16, *hi = lo + size_t(lv.NB) * 16;
      u64 norms = 0;
      for (int j = 0; j < lv.M; ++j) codes += u64(*std::max_element(t + size_t(j) * 16, t + size_t(j) * 16 + 16)) + 1;   // + 1: averages
      for (int j = 0; j < lv.NB; ++j) { u64 m = 0; for (size_t c = size_t(j) * 16; c < size_t(j) * 16 + 16; ++c) m = std::max(m, u64(lo[c]) + 256u * u64(hi[c])); norms += m + 1; }
      worst = std::max(worst, codes + norms);
    }
    return worst;
  }

  static Count run(const Index& ix, const float* Q, int nq, Defect defect) {
    const Searcher se(ix);
    Count n;
    Query s;
    s.defect = defect;
    for (int qi = 0; qi < nq; ++qi) {
      const float* q = Q + size_t(qi) * size_t(ix.D);
      se.prepare(q, 1, 10, &s);
      se.tables(s);
      const u64 worst = worst_case(ix, s);
      n.worst = std::max(n.worst, worst);
      n.overflow += worst > 65535;
      for (size_t L = 0, at = 0; L < ix.lv.size(); at += size_t(ix.lv[L++].M)) for (int j = 0; j < ix.lv[L].M; ++j) {   // tables where the clip was active
        double lo = 1e300, hi = -1e300;
        for (int c = 0; c < 16; ++c) { double x = 0; for (int g = 0; g < ix.lv[L].g[size_t(j)]; ++g) x += s.u[size_t(ix.lv[L].dim[size_t(ix.lv[L].at[size_t(j)] + g)])] * ix.lv[L].book[size_t(ix.lv[L].at[size_t(j)] + g) * 16 + size_t(c)]; lo = std::min(lo, x); hi = std::max(hi, x); }
        n.clipped += hi - lo > 252.5 * s.unit;
      }
      for (int l = 0; l < ix.nlist; ++l) for (u32 i = 0; i < ix.lsize[size_t(l)]; ++i) {
        const size_t p = size_t(ix.lstart[size_t(l)]) * 32 + i;
        const u32 v = i & 31;
        const double exact = dot_f64(q, ix.X + size_t(ix.id[p]) * size_t(ix.D), ix.D) - s.exact_err;   // lower bound of <q,x>
        u64 sum = 0;
        for (size_t L = 0; L < ix.lv.size(); ++L) {
          const Level& lv = ix.lv[L];
          const u8 *c = &lv.code[p / 32 * lv.stride], *nc = c + size_t(lv.M) * 16;
          const u8 *t = &s.tab[s.at[L]], *lo = t + size_t(lv.M) * 16, *hi = lo + size_t(lv.NB) * 16;
          sum += averages(c, t, lv.M / 4, v);
          u64 high = 0;
          for (int j = 0; j < lv.NB; ++j) high += hi[size_t(j) * 16 + nibble(nc, j, v)];
          const u64 value = 4 * (sum + averages(nc, lo, lv.NB / 4, v)) + 256 * high;
          const u16 simd = se.level_value(s, p, int(L));
          ++n.checked;
          n.overflow += value > 65535;
          n.differs += value != simd;
          n.below += s.base[size_t(l)] + s.off[L] + s.unit * double(simd) < exact;
        }
      }
    }
    return n;
  }

  static Count rows(const Index& ix, const float* Q, int nq, Defect defect) {
    const Searcher se(ix);
    Count n;
    std::vector<Query> s(static_cast<size_t>(nq));
    for (Query& x : s) x.defect = defect;
    se.prepare(Q, nq, 10, s.data());
    Queries8 A;
    A.reset(nq, ix.c1);
    std::vector<Searcher::Head> h;
    for (int i = 0; i < nq; ++i) h.push_back(se.head(s[size_t(i)], i, A));
    Searcher::Rows w;
    std::vector<i32> all(size_t(Queries8::TILE) * Searcher::ROWS);
    const float* const e[3] = {w.err, w.rest, w.heavy};
    for (int l = 0; l < ix.nlist; ++l) for (int r = 0; r < int(ix.lsize[size_t(l)]); r += Searcher::ROWS) {
      const size_t p0 = size_t(ix.lstart[size_t(l)]) * 32 + size_t(r);
      const int m = std::min(Searcher::ROWS, int(ix.lsize[size_t(l)]) - r);
      se.headers(p0, m, w);
      product_i8(A, se.row_codes(se.row(p0)), ix.rstride, m, all.data(), Searcher::ROWS, [&](int turn) { for (int i = turn; i < std::min(turn + Queries8::TILE, nq); ++i) for (int j = 0; j < m; ++j) {
        const Query& x = s[size_t(i)];
        const Searcher::Head& y = h[size_t(i)];
        const size_t p = p0 + size_t(j);
        const i8* c = se.row_codes(se.row(p));
        const i32* ip = &all[size_t(i - turn) * Searcher::ROWS];
        const double exact = dot_f64(x.q, ix.X + size_t(ix.id[p]) * size_t(ix.D), ix.D) - x.exact_err;
        float g[3];
        std::memcpy(g, &ix.rows[p * ix.rstride], sizeof g);
        i64 plain = 0, wide1 = 0, wide2 = 0;
        for (int k = 0; k < ix.P; ++k) {
          if (k < ix.c1 && k != ix.heavy) plain += i64(std::nearbyint(x.u[size_t(k)] * double(ix.s8[size_t(k)]) / y.unit)) * c[k];
          (k < ix.c1 ? wide1 : wide2) += i64(x.a8[size_t(k)]) * c[k];
        }
        ++n.checked;
        n.differs += plain != ip[j];
        n.differs += wide1 != dot_i8i16(c, x.a8.data(), ix.c1) || wide1 + wide2 != dot_i8i16(c, x.a8.data(), ix.Pp);
        const double base = x.base[size_t(l)];
        n.below += base + y.slack + y.unit * (double(plain) + double(y.rho[0]) * double(w.err[j]) + double(y.rho[1]) * double(w.rest[j]) + double(y.rho[2]) * double(w.heavy[j])) < exact;
        n.below += base + x.rslack + x.sigma * double(wide1) + x.un1 * double(g[0]) + x.tail1 * double(g[1]) < exact;
        n.below += se.row_bound(x, base, wide1 + wide2, g) < exact;
        n.below += se.row_bound(x, base + y.slack + y.unit * double(plain) + y.heavy * double(w.heavy[j]), wide2, g) < exact;
        int hit[Searcher::ROWS];
        const int hits = at_least<3>(ip, e, y.rho, m, Searcher::head_tau(y, base, exact), hit);
        n.below += std::find(hit, hit + hits, j) == hit + hits;
      } });
    }
    return n;
  }
};

}  // namespace cv

int main() {
  using namespace cv;
  int failed = 0;
  u64 clipped = 0;
  auto report = [&](const std::string& what, const Count& n, bool defect) {
    const bool ok = defect ? n.below > 0 : n.differs + n.overflow + n.below == 0;
    failed += !ok;
    if (!defect) clipped += n.clipped;
    using U = unsigned long long;
    std::printf("%-4s %-46s checked %7llu differs %llu overflow %llu below %llu clipped tables %llu worst case %llu\n", ok ? "ok" : "FAIL", what.c_str(), U(n.checked), U(n.differs), U(n.overflow), U(n.below), U(n.clipped), U(n.worst));
  };
  const std::vector<int> layouts[] = {{32, 16}, {16}, {96, 64, 64, 64}};   // the last one has many tables: the 16-bit budget matters
  for (const std::string kind : {"gauss", "clustered", "ties", "copies", "giants", "wild"}) for (int D : {48, 100, 256}) {
    Data d = synth(kind, 2560, D, 6, 11);
    for (int i = 0; i < 3; ++i) std::memcpy(&d.Q[size_t(i) * size_t(D)], &d.X[size_t(i) * 701 * size_t(D)], size_t(D) * sizeof(float));
    for (const std::vector<int>& nib : layouts) {
      BuildOpt o;
      o.nib = nib;
      o.nlist = 4;
      o.threads = 2;
      Index ix;
      ix.build(d.X.data(), d.N, D, o);
      const std::string name = kind + ":" + std::to_string(D) + " levels " + std::to_string(nib.size()) + " codes " + std::to_string(nib[0]);
      report(name, Probe::run(ix, d.Q.data(), d.nq, Defect::None), false);
      // The check itself must notice unsound tables where the bound is tight.
      if (kind == "ties" && nib.size() == 4) report(name + " DEFECT tables down", Probe::run(ix, d.Q.data(), d.nq, Defect::TablesDown), true);
      if (kind == "gauss" && D == 256) report(name + " DEFECT norms left out", Probe::run(ix, d.Q.data(), d.nq, Defect::NoNorms), true);
      if (nib.size() > 1) continue;   // the rows do not depend on the codes
      const std::string row = kind + ":" + std::to_string(D) + " INT8 rows, first part " + std::to_string(ix.c1);
      report(row, Probe::rows(ix, d.Q.data(), d.nq, Defect::None), false);
      if (kind == "ties") report(row + " DEFECT row error ignored", Probe::rows(ix, d.Q.data(), d.nq, Defect::NoRowError), true);
    }
  }
  {   // in four dimensions the other allowances are small enough for the rounding of the query to show
    const Data d = synth("gauss", 2560, 4, 6, 11);
    BuildOpt o;
    o.nib = {4};
    o.nlist = 4;
    Index ix;
    ix.build(d.X.data(), d.N, d.D, o);
    report("gauss:4 INT8 rows", Probe::rows(ix, d.Q.data(), d.nq, Defect::None), false);
    report("gauss:4 INT8 rows DEFECT query rounding ignored", Probe::rows(ix, d.Q.data(), d.nq, Defect::NoQueryError), true);
  }
  if (!clipped) { std::printf("FAIL no table was ever clipped, so clipping was not tested\n"); ++failed; }
  std::printf("%s\n", failed ? "FAIL" : "PASS");
  return failed != 0;
}
