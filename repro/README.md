# CertVec-Exact

Exact top-k search by inner product on ordinary CPUs, for embeddings with a few hundred to a few thousand dimensions. It returns the true answer, not an approximation: the k vectors with the largest exact inner products, best first, ties by the smaller id. Most vectors are excluded by an upper bound that cannot be below their true score. The rest is scored exactly. What this rests on, and where the proof ends, is said below.

Version 1.0.0, by Keven Crick, Apache-2.0. C++20, headers only, no dependencies; AVX2 on x86-64, NEON on AArch64. This folder holds the engine, a proof of its argument in Lean 4, the recorded results, and programs that check all of it offline.

| Contribution | What |
|---|---|
| Rediscovery + Extension | The engine. Exact search with proven bounds, a PCA rotation, 8-bit rows and batched INT8 matrix products are known; it joins them on CPUs without a matrix unit. |
| Formalization | 366 theorems in Lean 4.37.0 with nothing but its core library. |
| Independent Verification | The same answers, bit by bit, wherever x86-64 and AArch64 ran the same data; sanitizers; runs in which one safeguard is removed. |
| Original Discovery | None claimed, and no priority claim. |

What others can build on: exact search on real embeddings for less than the cost of a dense matrix product; and proved parts for other pruned scans (a rotation that is not exactly orthonormal, sums of rounded-up bytes, thresholds that are out of date).

## Results

Every answer of certvec in every run was exact.

**Many queries at once.** Real embeddings, k = 10, 96 queries on one thread of an AMD EPYC 7B12 with AVX2. Milliseconds per query, medians of 11 rounds. The factor in brackets is the time of the other method divided by the time of certvec, taken within each round, and then the median of the 11 factors. It is not the quotient of the two times in the row, and can differ from it a little.

| Embeddings | Vectors | certvec | FP32 product, ours | FP32 product, OpenBLAS | INT8 product with error bound |
|---|---|---|---|---|---|
| MiniLM, 384 dimensions | 677,305 | **1.54** | 6.49 (4.1x) | 8.24 (5.3x) | 2.49 (1.6x) |
| nomic, 768 dimensions | 400,000 | **1.18** | 7.16 (6.1x) | 8.78 (7.5x) | 3.01 (2.5x) |
| mxbai, 1,024 dimensions | 300,000 | **1.01** | 8.05 (8.0x) | 8.74 (8.7x) | 2.93 (2.9x) |
| ada-002, 1,536 dimensions | 200,000 | **1.03** | 8.17 (7.9x) | 8.76 (8.4x) | 5.33 (5.1x) |

certvec was the fastest exact method in all 24 comparisons of this kind on real embeddings (k = 1, 10 and 100; 1 and 16 threads). The smallest lead of all is a factor of 1.20, over the INT8 product with 100,000 MiniLM vectors. The margin also shrinks as k grows: for k = 100 certvec is 1.3 to 5.2 times as fast as the INT8 product and 2.9 to 4.6 times as fast as our FP32 product.

**One query at a time.** On the same four corpora it takes 3.31 to 5.00 ms per query, k = 10, one thread. That is 5.0 to 7.6 times as fast as the next best exact method, an INT8 scan with error bounds, and 16.5 to 21.6 times as fast as an FP32 scan. With only 100,000 vectors the lead is smaller; the smallest is 2.2 (INT8 scan, ada-002). It won all 20 comparisons on real embeddings.

**Where another method is faster.** Isotropic random vectors have no structure that a bound could use, and an INT8 product that skips nothing wins there. With 1,536 dimensions certvec is then only 1.2 times as fast as the FP32 product. On tight clusters, one query at a time, an inverted file with the triangle inequality wins. These are all cases:

| Data | Mode, k = 10 | Faster exact method | its ms | certvec, ms | times as fast |
|---|---|---|---|---|---|
| isotropic, 1,536 dimensions, 100,000 vectors | many queries at once, 1 thread | INT8 product | 1.83 | 3.56 | 1.9 |
| isotropic, 1,536 dimensions, 100,000 vectors | many queries at once, 16 threads | INT8 product | 0.30 | 0.54 | 1.8 |
| isotropic, 384 dimensions, 200,000 vectors | one query at a time, 1 thread | INT8 screen | 6.77 | 10.2 | 1.5 |
| 64 clusters, 384 dimensions, 200,000 vectors | one query at a time, 1 thread | IVF, triangle inequality | 0.57 | 0.85 | 1.5 |
| isotropic, 1,536 dimensions, 100,000 vectors | one query at a time, 1 thread | INT8 screen | 12.6 | 16.0 | 1.3 |
| isotropic, 384 dimensions, 200,000 vectors | many queries at once, 1 thread | INT8 product | 0.78 | 0.90 | 1.1 |

One more is undecided: isotropic, 384 dimensions, 16 threads, where the interval of the factor over the INT8 product is 0.86 to 1.04.

Approximate search is faster if it may miss results. On 677,305 MiniLM vectors, one query at a time, HNSW takes 0.87 ms for a recall of 99.2 %, certvec 4.30 to 4.47 ms for a guaranteed 100 %. HNSW found every result of these 100 queries at 2.83 ms (ef 640), and an inverted file (IVF) reached 100 % observed recall on them at 512 probes (38.2 ms). Both rank in FP32 and are not certified, so this says nothing about other queries.

**Arm.** On one Cortex-X925 core certvec took 0.20 to 0.31 ms per query on 100,000 to 200,000 real embeddings, 6.6 to 12.2 times as fast as our FP32 product. This is one measurement in which the methods did not take turns, so it names no winner.

**Why it is fast.** With k = 10 on real embeddings, only 42 to 121 vectors per query are scored with their FP32 coordinates. More than 99.8 % are excluded without reading them. The index takes 19 to 33 % of the size of the vectors, in addition to them.

Every measured case, with the interval of its factor, is in `recorded_results/tables.md` and in the CSV files next to it.

## Use

```cpp
#include "search.hpp"
#include "store.hpp"

cv::BuildOpt options;
options.threads = 8;
cv::Index index;
index.build(vectors, count, dims, options);           // float[count * dims], row by row; has to outlive the index
const cv::Searcher searcher(index);

std::vector<std::vector<cv::Hit>> answers;            // many queries at once: the faster way
searcher.search_batch(queries, nq, k, answers, 8);

cv::Query buffers;                                    // one query
std::vector<cv::Hit> hits;
searcher.search(query, k, hits, buffers);             // hits[i].id; the exact score lies in [hits[i].lo, hits[i].hi]

cv::Store::save(index, "my.cvx", 8);                  // later: cv::Store::load(index, "my.cvx", vectors, count, dims, 8)
```

Compile with `-std=c++20 -O3 -ffp-contract=off -pthread` and `-march=x86-64-v3`, or on Arm `-march=armv8.2-a+dotprod+i8mm` (without `+i8mm` on older cores). `example/example.cpp` is a complete program.

- For cosine similarity, normalise the vectors first. The order is then exact for the normalised FP32 vectors that you store.
- Input outside the contract is refused with an exception: values that are not finite, vectors with a norm of 1e17 or more, fewer than 4 or more than 4096 dimensions. So is an index file that is damaged or belongs to other vectors.
- The index is built once. Adding or removing vectors means building it again.

## Check it

```
python3 -I -B verify_all.py                                   # about a minute of processor time
python3 -I -B verify.py                                       # all C++ checks, with -O3 and with sanitizers: about ten minutes on a free machine
python3 -I -B verify.py --with-lean                           # and the Lean proofs; --toolchain DIR for an unpacked Lean 4.37.0
```

Both programs need Linux, Python 3.12 or later and GCC 13 or later, work without a network, write nothing into this folder and also run on a read-only copy.

- `verify_all.py` compares all checksums, shows that `src/` is byte for byte the source archive of the recorded runs, compiles the engine, compares every exact method with 640-bit integer arithmetic on 8 kinds of synthetic data and the engine at both ends of the number range, and demands the recorded digest `52dc959f4f18d7f2`. It makes the tables and CSV files again from the recorded runs, checks the Lean sources and their receipt without running Lean, and shows that copies of this folder with one fault each are refused.
- `verify.py` runs `src/check.sh`, the full check of the recorded runs. With `--with-lean` it builds the proofs, compares the axioms of every theorem with the receipt, replays everything with `leanchecker -v --fresh`, and demands that 36 changed statements, a false theorem and a damaged file are refused.

## Why the answer can be trusted, and how far

Three layers, each with its limit:

1. **Proof.** `lean/` proves the argument for exact arithmetic and for all inputs: `certvec_exact` says that the search returns the same ids in the same order as sorting all exact scores, whatever the lists and codes are, in whatever order the vectors are tested, and with thresholds that are out of date. It asks only that the stored and computed numbers satisfy the inequalities listed in `lean/README.md`. 366 public theorems, 136 of them about certvec and 230 on ordered fields, vectors and Cauchy-Schwarz; no dependency, no `sorry`, only the axioms `propext`, `Classical.choice` and `Quot.sound`. 11 small counterexamples, evaluated by the kernel, show what is lost without each safeguard. `leanchecker --fresh`, which replays every declaration down to those of Lean's own `Init` in the kernel, passed on x86-64 and on AArch64. In a separate replay, on x86-64 only, a second kernel, nanoda, accepted the public theorems and all they use, 5,258 declarations.
2. **Tests of the C++ code.** Every bound is compared with exact integers, and every answer with exact arithmetic or with a certified dense product. Whatever ran on both x86-64 and AArch64 has equal digests over ids and exact scores: the small checks and 11 of the 14 corpora, the largest with 677,305 vectors. The other three, with 769,382, 999,000 and 1,344,643 vectors, ran on AArch64 only. Each corpus has 1,000 queries. 15 runs with one safeguard removed each lose results, so the tests do notice such errors.
3. **Analysis of rounding.** `SOUNDNESS.md`, section 5, has a limit for every rounding step in FP64 and FP32 and the allowance for it in the code. This part is on paper.

The proof does not cover rounding and overflow, the C++ code, the SIMD kernels, the compiler, the 640-bit comparison of overlapping scores, or speed.

That limit is real. While an earlier revision was read against the assumptions of the theorem, an input turned up on which it lost true results: a query that is almost exactly one coordinate axis made the unit of the INT8 query so small that an FP32 test overflowed, infinity minus infinity gave NaN, and rows with NaN were dropped. On the first test program 20 of 20 answers were wrong and 96 of 200 true results were lost. The search of one query at a time was not affected, and neither was the proof, which says nothing about FP32. The unit now has a lower limit (`head` in `src/search.hpp`), and both the input and a run without the limit are part of the tests.

## Files

| Path | Content |
|---|---|
| `src/` | The engine: `search.hpp` and `store.hpp` are what a program includes. `verify.cpp`, `bounds.cpp`, `check.sh` are its tests, `bench.cpp`, `tune.cpp`, `frontier.cpp`, `build.cpp` the timing programs, `baselines.hpp`, `blas.hpp` the other methods |
| `example/` | The smallest complete use |
| `SOUNDNESS.md` | The whole argument, with every rounding allowance |
| `lean/` | The proofs. `README.md` says what is proved, what is assumed, where in the code each assumption is met, and what is not covered; `CONTRACT.md` has the statements that had to be proved; `THEOREMS.md` all 136 theorems about certvec with one line each |
| `lean_verification_receipt.json`, `lean_mutants.json` | What the Lean runs reported; the 36 changed statements |
| `recorded_results/` | The 23 recorded runs, `tables.md` and five CSV files made from them |
| `tools/` | `certvec_job.py` made the recorded runs, `fetch.py` downloads the embeddings, `report.py` and `summary_csv.py` write the tables, `pack_src.py` packs `src/` for `certvec_job.py`, `sweep.cpp` is the Arm timing |
| `source_edits.json` | How these files relate to those of the recorded runs: every edited line, and the change to hnswlib |
| `verify_all.py`, `verify.py`, `SHA256SUMS` | The checks |

## Run the measurements again

```
cd tools
python3 fetch.py data                      # the four embedding sets, 14.5 GB, with fixed checksums
python3 pack_src.py src.tar                # prints the SHA-256 that certvec_job.py wants as tar_sha256
python3 certvec_job.py ...                 # the arguments of every run are in recorded_results/runs; DATA stands for the folder of fetch.py
```

`fetch.py` builds the ada-002 set itself. That part has not been run from start to end since its last change; the fixed checksum would show a mistake.

| Name | Vectors, dimensions | Texts and publisher | Embedding model |
|---|---|---|---|
| MiniLM | 677,305 x 384 | Yahoo Answers, in the VIBE benchmark (CC-BY-4.0) | all-MiniLM-L6-v2 (Apache-2.0) |
| nomic | 1,344,643 x 768 | arXiv abstracts, in VIBE (CC-BY-4.0) | nomic-embed-text-v1.5 (Apache-2.0) |
| mxbai | 769,382 x 1,024 | AG News, in VIBE (CC-BY-4.0) | mxbai-embed-large-v1 (Apache-2.0) |
| ada-002 | 999,000 x 1,536 | DBpedia entities, `KShivendu/dbpedia-entities-openai-1M` (MIT), doi:10.57967/hf/6768 | OpenAI text-embedding-ada-002 |

The embeddings belong to their publishers and are not part of this package.

## Third-party code

`src/third_party/hnswlib` is [hnswlib](https://github.com/nmslib/hnswlib) 0.9.0, commit `d9b3608c83d83b46c96e25088cb1d729b29dcfe9`, Apache-2.0, with its licence. Only the comparison with approximate search uses it. One file is changed: in `hnswalg.h` the prefetches that upstream has on x86 are switched on for AArch64 as well, by seven added lines and eight changed preprocessor conditions, so that a comparison on Arm would be fair. On x86-64, where the recorded comparison ran, nothing changes.

## Closest work

- E. J. Puello Fuentes and Z. Namrud, *Calibrated, Certified Pruning for Partitioned Vector Search*, 2026, doi:10.5281/zenodo.24386755: certified exact Euclidean search on CPUs from an 8-bit PCA head, one query at a time, with a Lean proof on top of Mathlib. In their measurements it does not beat a dense product.
- S. Cho and G. Kim, *KatoANN*, 2026, arXiv:2610.27508: batched INT8 matrix products over rotated prefixes on CPUs with Intel AMX; approximate.
- D. Zhao, *CertEx*, *Lychee*, *Zarc*, 2026, arXiv:2610.21325, arXiv:2610.30697, doi:10.5281/zenodo.23674584: a certificate inside a half-precision matrix product on GPUs.
- J. Kurz, *Cert4*, 2026, doi:10.5281/zenodo.25538545: 4-bit codes with certified bounds on GPUs, Lean proofs without Mathlib.
- A. Schlomer, A. K. Nayar, V. Ramani et al., *Panorama*, 2026, arXiv:2510.00566; H. Li et al., *FEXIPRO*, SIGMOD 2017, doi:10.1145/3035918.3064009; C. Teflioudi et al., *LEMP*, SIGMOD 2015, doi:10.1145/2723372.2747647: exact pruning with Cauchy-Schwarz bounds.
- F. Abuzaid et al., *To Index or Not to Index*, ICDE 2019, doi:10.1109/ICDE.2019.00114: why a dense product is the baseline to beat.
- D. Khudia et al., *FBGEMM*, 2021, arXiv:2101.05615; I. Colbert et al., *A2Q*, ICCV 2023, doi:10.1109/ICCV51070.2023.01558: 16-bit sums in INT8 products.
- F. André, A.-M. Kermarrec, N. Le Scouarnec, *PQ Fast Scan*, PVLDB 2015, doi:10.14778/2856318.2856324, and *Quicker ADC*, TPAMI 2021, doi:10.1109/TPAMI.2019.2952606: 4-bit tables in SIMD registers.
- R. Weber, H.-J. Schek, S. Blott, *VA-file*, VLDB 1998: scan of quantised vectors with bounds, then exact refinement.
- Y. A. Malkov and D. A. Yashunin, *HNSW*, TPAMI 2020, doi:10.1109/TPAMI.2018.2889473.

This list is not complete, and patents, paywalled archives and code without a paper were not searched exhaustively.

## Limits

- Paired timing exists for x86-64 only, on one processor, and with 16 threads for k = 10 only. The machine has 32 GB of memory, so the timed corpora have at most 677,305 vectors; larger ones were checked for exactness, on Arm only.
- The machine of the timed runs was not empty: other processes used 0.0 to 2.1 of its cores in the median. Methods took turns in every round, and the intervals show what is left of the noise.
- The index is static, and it is stored in addition to the FP32 vectors.
