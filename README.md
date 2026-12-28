Copyright (c) 2026 Keven Crick (kevencrick@icloud.com, ORCID 0009-0005-1705-5205) · SPDX-License-Identifier: Apache-2.0

# CertVec-Exact: Certified Exact Top-k Dense Inner-Product Search on Commodity CPUs

- **Author:** Keven Crick (`kevencrick@icloud.com`, ORCID `0009-0005-1705-5205`, Independent Researcher)
- **Repository:** `certvec-exact-topk-search` (`https://github.com/Keven-Crick/certvec-exact-topk-search`)
- **Version:** `1.0.0` (`2026-12-28`)
- **Version DOI:** `10.5281/zenodo.25722317` (`https://doi.org/10.5281/zenodo.25722317`)
- **Concept DOI:** `10.5281/zenodo.25722316` (`https://doi.org/10.5281/zenodo.25722316`)
- **License:** Apache-2.0

## Contribution Category

- **[x] Rediscovery + Extension + [x] Formalization + [x] Independent Verification:**
  - **Rediscovery + Extension:** Header-only, zero-dependency C++20 exact maximum inner-product search (MIPS) engine (`repro/src/`) for commodity AVX2 (`x86_64`) and NEON / NEON-`i8mm` (`aarch64`) CPUs without Intel AMX or GPUs. Joins list-centered PCA rotation with explicit Frobenius Gram-error bounds (`||W W^T - I||_F <= eta < 1e-3`, no exact-orthonormality assumption), progressive rounded-up 4-bit SIMD lookup-table scans (`VPAVGB` / `VRHADD`, split 16-bit norm tables, bottom-clipped 8-bit code tables, 16-bit wrap-free budget), overflow-free batched INT8 prefix matrix products (per-query Cauchy-Schwarz 16-bit AVX2 unit floor, zero sparse outlier matrix), and 640-bit two's-complement fixed-point exact tie resolution (units of `2^-298`).
  - **Formalization:** `366` public pure-`Init` Lean `4.37.0` theorems (`136` new in `CertVec.*` plus `230` shared verbatim; `packages = []`, zero Mathlib, zero `sorry`, zero custom axioms, zero `native_decide`, standard axioms `propext`, `Classical.choice`, `Quot.sound` only) proving `certvec_exact` over exact ordered-field arithmetic for both search paths, arbitrary scan orders, stale thresholds, and ties.
  - **Independent Verification:** Bit-identical dual-ISA (`x86_64` and `aarch64`) exactness digests across all `12` shared rows (`11` corpora up to `677,305` vectors plus the small checks), single-ISA `aarch64` exactness up to `1,344,643` vectors, `-O3` and AddressSanitizer/UBSan builds across three CPUs, `15` cross-ISA (`16` on AVX2) safeguard-removal controls, `4` `bounds.cpp` controls, `1,325` index-tamper rejections, `11` Lean kernel counterexamples, `36/36` Lean single-mutation rejections, dual-ISA `lake env leanchecker -v --fresh Audit` replay, and separate `x86_64` second-kernel `nanoda` replay.
  - **Original Discovery:** None claimed, and no claim of priority is made. Paywalled literature archives (including MathSciNet, zbMATH, and full IEEE Xplore / ACM DL holdings), patent databases, and unindexed private repositories were not exhaustively searched.
  - **Compounding Leverage:** Demonstrates that exact batched top-k retrieval on real text embeddings can run `5.31x-8.67x` faster than tuned OpenBLAS `sgemm` on ordinary AVX2 CPUs, while supplying reusable pure-core Lean 4 building blocks for non-orthonormal Gram-error projection bounds, rounded-up SIMD nibble-LUT scans, and order-independent pruned top-k scans with stale thresholds.

## Headline Results (AMD EPYC 7B12, AVX2, 11 Rotating Paired Rounds)

Every answer returned by `certvec` in every recorded run was exact (`0` wrong answers). All speedup factors below are **within-round paired medians** (`time_other / time_certvec` taken inside each of 11 rotating rounds, with exact `>= 98%` sign-test confidence intervals excluding `1`), not quotients of marginal column medians.

### Batched Exact Search on Real Embeddings (`k = 10`, 96 queries, 1 thread, largest timed corpora)

| Embeddings | Vectors | `certvec` (ms/q) | FP32 product, ours | OpenBLAS `sgemm` | INT8 product, all coords |
|---|---:|---:|---|---|---|
| MiniLM (384-d) | 677,305 | **1.54** | 6.49 (`4.14x`, 3.89-4.27) | 8.24 (`5.31x`, 5.00-5.40) | 2.49 (`1.61x`, 1.53-1.65) |
| nomic (768-d) | 400,000 | **1.18** | 7.16 (`6.10x`, 5.99-6.23) | 8.78 (`7.47x`, 7.28-7.53) | 3.01 (`2.54x`, 2.50-2.60) |
| mxbai (1,024-d) | 300,000 | **1.01** | 8.05 (`7.97x`, 7.78-8.13) | 8.74 (`8.67x`, 8.43-8.81) | 2.93 (`2.92x`, 2.86-2.98) |
| ada-002 (1,536-d) | 200,000 | **1.03** | 8.17 (`7.87x`, 7.44-8.01) | 8.76 (`8.38x`, 7.94-8.54) | 5.33 (`5.14x`, 4.76-5.28) |

- **All real-embedding cells:** `certvec` wins **44 of 44** paired real-embedding comparisons (`24/24` batched across `k = 1, 10, 100` on 1 thread and `k = 10` on 16 threads; `20/20` single-query across `8` queries on the largest timed sizes and `16` queries on the 100k sizes).
- **Smallest leads on real embeddings:** `1.20x` (`1.16-1.23`) batched vs. full-coordinate INT8 product on MiniLM 100,000 (`k = 10`, 1 thread); `2.16x` (`2.00-2.37`) single-query vs. INT8 screen on ada-002 100,000 (`3.40x-17.81x` vs. progressive FP32 Cauchy-Schwarz across all real single-query sizes; `3.31-5.00 ms` on the largest timed sizes).
- **16-thread / 960-query configuration (`k = 10` only):** `0.14-0.26 ms/query` on the largest timed sizes (`5.87x-7.67x` lower latency than the separate 96-query / 1-thread configuration; unpaired, both batch size and thread count change, not an isolated thread-count speedup).
- **Pruning efficiency and RAM overhead:** At `k = 10` on real embeddings, `certvec` reads only `41.9-120.5` (`42-121`) FP32 vectors per query, excluding `>= 99.88%` (`> 99.8%`) of vectors, with `19.1%-33.1%` (`19%-33%`) static index RAM overhead alongside raw FP32 vectors.

### Where Another Method Is Faster (Mandatory Loss and Trade-Off Regimes)

1. **Isotropic random vectors (5 exact losses + 1 undecided):** With no spectral decay, unrotated full-coordinate INT8 baselines are up to **1.9x faster**: `1.83 ms` vs. `3.56 ms` (`0.52x`, 1t batch, 1,536-d, where lead over FP32 shrinks to `1.17x`), `0.30 ms` vs. `0.54 ms` (`0.55x`, 16t batch, 1,536-d), `6.77 ms` vs. `10.2 ms` (`0.67x`, 1t single, 384-d), `12.6 ms` vs. `16.0 ms` (`0.79x`, 1t single, 1,536-d), `0.78 ms` vs. `0.90 ms` (`0.87x`, 1t batch, 384-d), and `0.90x` (`0.86-1.04`, undecided, 16t batch, 384-d).
2. **64 tight clusters, single query (1 exact loss):** Plain inverted file with the triangle inequality is **1.5x faster** (`0.57 ms` vs. `0.85 ms`, paired ratio `0.67x`, `0.63-0.72`).
3. **Approximate search when misses are tolerated (MiniLM 677,305, single query, 1t, `k = 10`, 7 rotating rounds over 100 queries, `87.5%` nominal sign-test coverage):** `hnswlib v0.9.0` takes **`0.87 ms`** at `99.20%` recall (`ef = 160`) and **`2.83 ms`** at `100.00%` uncertified observed recall (`ef = 640`) versus `certvec`'s **`4.30-4.47 ms`** guaranteed exact. An uncertified FP32 inverted file reached `100%` observed recall on these 100 queries at 512 probes (`38.2 ms`, `certified: false`).
4. **Unpaired Arm timing (no speed winner claimed):** On one Cortex-X925 core (NEON + `i8mm`), one sequential sweep recorded `0.20-0.31 ms/query` (`6.6x-12.2x` vs. FP32 product, `1.15x-2.60x` vs. INT8 product, `0` wrong answers) on 100k-200k real embeddings. Because methods did not take turns in paired rounds, no Arm speed winner is claimed.

## Three-Tier Verification Boundary and the Earlier FP32 NaN Catch

1. **Tier 1 (Machine-Checked Algebra, `repro/lean/`):** `366` public pure-`Init` Lean `4.37.0` theorems (`136` new + `230` shared) establish `certvec_exact` over **exact arithmetic in any linearly ordered field**. Does **not** cover FP64/FP32 rounding or overflow, C++20/AVX2/NEON codegen, AVX2 modulo-`2^16` width, 640-bit tie-breaking, or speed. Dual-ISA `lake env leanchecker -v --fresh Audit` passed on both the pre-comment-edit reference archive (`x86_64` `56.477 s` / `aarch64` `123.818 s`, digest `5612d822...`) and the exact archived `repro/lean/` tree (`x86_64` AMD EPYC 7B12 `204.927 s` / `aarch64` Arm Cortex-X4 + Cortex-A720 `64.609 s`, digest `84f3caab...`), with bit-identical stdout SHA-256 `65db9919...` and pinned `Init: b169f478...`, plus separate `x86_64`-only `nanoda_bin 0.4.31` replay (`5,258` public-closure and `63,576` whole-env declarations, `0` errors), `11` kernel counterexamples, `example_exact`, and `36/36` mutation rejections.
2. **Tier 2 (Empirical Dual-ISA C++20 Tests, `repro/src/`):** `-O3` + ASan/UBSan parity across 3 CPUs (digest `52dc959f4f18d7f2`), `12` dual-ISA shared exactness rows (11 corpora up to `677,305` vectors + small checks) plus `3` `aarch64`-only full-scale corpora (`769,382`, `999,000`, `1,344,643` vectors, due to the 32 GB `x86_64` RAM ceiling), 640-bit tie resolution exercised on real corpora (`77` overlapping adjacent FP64 interval boundaries summed across the 1,000 queries in mxbai 769k, `27` in 300k, `14` in 100k, `6` in MiniLM 677k, `1` in 100k), `15` (`16` on AVX2) safeguard-removal controls, `4` `bounds.cpp` controls, `1,325` index-tamper rejections, and `17/17` `verify_all.py` fault rejections.
3. **Tier 3 (Written IEEE-754 Analysis, `repro/SOUNDNESS.md` Section 5):** Analytical FP64/FP32 rounding and overflow bounds for `D, P <= 4096`, `<= 4096` tables, `-ffp-contract=off` (paper proof only, not mechanized in Flocq/VCFloat2/Lean).

**Real bug caught across the Tier-1/Tier-3 boundary:** Hand-auditing an earlier revision against the Tier-1 Lean hypotheses exposed a valid axis-aligned heavy-coordinate query where an unboundedly small INT8 query unit `w` caused the FP32 matrix-product test to overflow to `inf - inf = NaN`, silently dropping true rows (`20/20` answers wrong and `96/200` true top-10 results lost in the primary catch; independently confirmed `9-11/20` wrong and `47-54/200` lost across four seeds). Release v1.0.0 adds `w >= 1e-36 * load` in `Searcher::head`, giving `0/20` wrong across all seeds and permanently wiring both the `axis` regression and `SmallUnit` negative controls into `verify.cpp`.

## Offline Reproducibility (`repro/`, 97 Files, 1,000,636 Bytes)

The `repro/` archive contains `97` files (`96` manifest-listed files plus `SHA256SUMS`, `1,000,636` bytes total). On Linux (`x86_64` with AVX2 or `aarch64`) with Python 3.12+ and GCC 13+, run offline against a read-only copy:

```bash
cd repro
python3 -I -B verify_all.py                  # ~1 min CPU: checksums, 81 C++ checks, 23 runs, Lean static audit, 17/17 fault controls
python3 -I -B verify.py                      # full -O3 + ASan/UBSan src/check.sh and example/example.cpp
python3 -I -B verify.py --with-lean          # adds Lean 4.37.0 build, leanchecker -v --fresh Audit, 36/36 mutations (--toolchain DIR optional)
```

## Archival Disclosures and Third-Party Attributions

- **Third-party code:** `repro/src/third_party/hnswlib` is `hnswlib v0.9.0` (commit `d9b3608c83d83b46c96e25088cb1d729b29dcfe9`, Apache-2.0, used only by `frontier.cpp`), with `7` added lines and `8` changed preprocessor conditions in `hnswalg.h` enabling AArch64 prefetches (no change on `x86_64`).
- **Lean archive notes:** One comment line in `repro/lean/RLCore/Prelude.lean:8` was generalized to refer to modules of this package (`lean4export 3.1.0` hashes are byte-identical before and after; see `repro/source_edits.json`). Module and namespace `IVFPQCert` is retained unchanged to preserve exported Lean declarations.
- **Dataset fetcher note:** `repro/tools/fetch.py` downloads all four public corpora (`VIBE` CC-BY-4.0; `KShivendu/dbpedia-entities-openai-1M` MIT, `doi:10.57967/hf/6768`; models MiniLM, nomic-embed-text-v1.5, mxbai-embed-large-v1 under Apache-2.0). The `ada-002` branch of `fetch.py` has not been run end-to-end since its last edit; its output is checked against pinned SHA-256 `4ea01bd18fd101377b574a57b71616a65e05f46892e6a964521b7449e160c19d`.
- **Static contract:** Indexes are built once (no incremental insert/delete) and reject `D` outside `[4, 4096]`, non-finite FP32 inputs, or vector norms `>= 1e17`.

## Closest Prior Art

Key contemporaneous and foundational works credited in `main.tex` and `references.bib` include Puello Fuentes and Namrud (2026, `doi:10.5281/zenodo.24386755`, Concept `24096815`), KatoANN (Cho and Kim 2026, `arXiv:2610.27508v4`), CABANA (Kim et al. 2025, `doi:10.1109/LCA.2025.3596970`), Zhao's CertEx / Lychee / Zarc / CertK (2026, `arXiv:2610.21325v3`, `2610.30697v1`, `doi:10.5281/zenodo.23674584`, `arXiv:2612.31652v1`), Kurz's Cert4 (2026, `doi:10.5281/zenodo.25538545`, Concept `25538544`), Panorama (Schlomer, Nayar, Ramani et al. 2026, `arXiv:2510.00566v4`), FEXIPRO (Li et al., ACM SIGMOD 2017, `doi:10.1145/3035918.3064009`), LEMP (Teflioudi et al., SIGMOD 2015 / TODS 2017), Abuzaid et al. (ICDE 2019), PQ Fast Scan / Quicker ADC (Andre et al. 2015-2021), FBGEMM (Khudia et al. 2021), A2Q (Colbert et al. 2023), VA-file (Weber, Schek, Blott, VLDB 1998), and OpenBLAS.
