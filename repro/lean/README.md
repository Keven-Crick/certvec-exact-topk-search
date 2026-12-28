Copyright (c) 2026 Keven Crick · SPDX-License-Identifier: Apache-2.0

# CertVec never loses a true result: the proof

CertVec finds the `k` largest inner products of a query with `N` stored vectors. It skips most vectors because an upper bound of their score is already too low. This Lean package proves, in exact arithmetic, that skipping never changes the answer: the returned list has the same ids in the same order as sorting all `N` exact scores, with ties decided by the smaller id.

Lean 4.37.0 with `Init` only. No `sorry`, no added axioms, no `native_decide`. The package has 136 theorems of its own. Another 230, on ordered fields, vectors and Cauchy-Schwarz, are in three files that it shares with earlier work of the same author.

The package refers to three things in this repository. The paths start one level up:

| File | SHA-256 |
|---|---|
| `lean/CONTRACT.md`, the statements that had to be proved | `1ebd47f236e011acaf1770d1e9a7c0ad13404864dbc133332695849b22b6ba52` |
| `SOUNDNESS.md`, the argument in words | `6b12e4011e00e34cbcf280e3e494360fe140d83af124dc6062bc2170e65d72a9` |
| `src/`, the C++ sources, packed by `tools/pack_src.py` | `37b41dd1ebb37dadceaf4f6ccc95bd6c2f5d64152822f3899160cc3b5395dced` |

## What is proved

The main theorem is `certvec_exact` in `CertVec/Main.lean`. Take any index and any query whose numbers satisfy the inequalities listed under "What is assumed", and any scan. The scan may visit the vectors in any order, test each of them at any levels, use thresholds that are already out of date, and interleave all of this. The returned list is then exactly the answer. Nothing is assumed about how good the lists, codebooks and codes are: a badly trained index is slow, not wrong.

There are two ways through the index, and this one theorem covers both. A single query reads 4-bit codes. The queries of a group share an INT8 matrix product.

| No. | Theorem | In words |
|--:|---|---|
| 1 | `rotation_identity` | The score in rotated coordinates, with an exact term for everything the rotation gets wrong. Holds for every matrix `W`. |
| 2 | `gram_error_sq` | The term for `W Wᵀ` not being the identity is at most its Frobenius norm times the two vector norms. |
| 3 | `tail_normSq` | The exact squared norm of what the kept coordinates miss of a vector. |
| 4 | `tail_normSq_le` | The bound of it that the engine stores. |
| 5 | `rotation_bound`, `rotation_bound_stored` | The score is at most the inner product in kept coordinates, plus tails, plus Gram error. The second form uses `1.01 eta abs(q) abs(y)`, as the engine does. |
| 6 | `block_cs` | Cauchy-Schwarz block by block, with the tail inside one of the blocks. |
| 7 | `edge_mono` | Rounding the stored norms up keeps the bound. |
| 8 | `level_bound` | A valid bound after any number of code levels: one part per list, one value per code, one value per norm block. |
| 9 | `quad_upper`, `quad_slack` | Four times the rounded-up average of averages is at least the sum of four entries, and at most 4 more. |
| 10 | `quad_split_upper`, `quad_split_slack` | The same for two-byte entries of which only the low bytes are averaged. |
| 11 | `quads_upper`, `quads_slack`, `quads_upper8`, `quads_slack8` | The same for lists of quads, with two-byte and with one-byte entries. |
| 12 | `table_sound`, `tables_sound` | If every table entry is rounded up, the selected entries bound the selected values, over one level and over several. |
| 13 | `clip_sound`, `clip_entry_le` | Raising low values keeps every bound. With the floor `max - 252 delta` no entry exceeds 253, so it fits one byte. |
| 14 | `no_wrap` | Within the budget every sum is below 65536, so the 16-bit sum is the true sum. |
| 15 | `skip_sound` | `V < tau` means that the score is strictly below the threshold. |
| 16 | `query_rounding` | Rounding the query to 16-bit integers costs at most `sigma / 2` times the sum of the absolute codes. |
| 17 | `row_bound`, `row_head_bound` | The bound from the whole INT8 row, and the bound from its first part. |
| 18 | `skip_not_in_topk` | A vector whose bound is strictly below a threshold that `k` scored vectors reach is not in the answer. |
| 19 | `tie_kept` | A vector that ties with the `k`-th best is never skipped. |
| 20 | `theta_mono` | The threshold never decreases. |
| 21 | `scan_exact` | Every scan keeps the whole answer, and the best `k` of what it keeps are the answer, in the same order. |
| 22 | `certvec_exact` | All of it chained, from the stored numbers to the returned list. |
| 23 | `query8_rounding` | Rounding the query to INT8 costs at most the norm of what it leaves times the norm of the codes. The heaviest coordinate stays exact. |
| 24 | `score_le_product` | The bound from the matrix product, which reads only the first part of a row. |
| 25 | `score_le_mixed` | The bound from the whole row, with the first part taken from the matrix product. |
| 26 | `certvec_exact` | The same theorem as 22: a scan may use the tests 24 and 25 as well. |

Four more theorems close gaps between these statements and the engine:

- `table_of_ceil`: rounding up on a shifted grid, as `quantise` does, gives tables with the two properties that 12 to 14 ask for.
- `tau_of_ceil`: the integer threshold as the engine rounds it satisfies the condition of 15.
- `finish_exact`: when the score intervals do not overlap, the engine skips the exact comparison and still returns the same list.
- `example_exact`: a small index, query and scan satisfy all assumptions of 26 at once, so the assumptions do not contradict each other. The scan uses every kind of test, and four of the five vectors are really skipped.

## The tests of the model and of the engine

| Test in the model | What it reads | In `src/` |
|---|---|---|
| `level` | 4-bit codes and stored norms up to one level | `scan_list`, `norm_mask` |
| `head` | First part of the INT8 row, query in 16 bits | `first_bound` |
| `row` | The whole row, query in 16 bits | `row_bound` |
| `product` | First part of the row, query in 8 bits | `product_pass`, `at_least` |
| `mixed` | The whole row, its first part taken from the matrix product | `row_bound` |
| `interval` | The FP64 score | `TopK` |

A single query uses `level`, `head`, `row` and `interval`. A query of a group uses `head` and `row` for the lists with the best centres, then `product`, `mixed` and `interval`. The theorem allows any mixture.

## What is assumed

The theorem is about numbers. Each stored or computed number has to satisfy an inequality, and all of these are written out in the statement of `certvec_exact`. The last column says where the C++ sources make that number. This was compared by reading the code and is not a proof.

| Assumption | Name in the theorem | In `src/` |
|---|---|---|
| `eta` is at least the Frobenius norm of `W Wᵀ - 1`, and at most 1/101 | `hE`, `heta1` | `certify_rotation`, which refuses 1/1000 and more |
| Norms of the query and of all `x - mu` are not understated | `hqn`, `hyn` | `prepare`, `encode_list` |
| Tails are not understated: `tail² >= abs(y)² - (1 - eta) abs(z)²` | `hqt`, `hyt` | `prepare`, `encode_list` |
| The part per list contains mean, Gram error and the centre of the right list | `hbase` | `prepare` |
| Block norms of query and residual are not understated, and stored edges are not below them | `hnq`, `hnx`, `hedge` | `tables`, `encode_list`, `build` |
| Code tables are clipped from below. Offset plus unit times entry is not below the value, and no entry is more than one above the range of its table in units | `hcode`, `hcodeR`, `hnorm`, `hnormR` | `tables`, `quantise` |
| The offsets of all tables in use are added | `hoff` | `tables` |
| The unit passes the 16-bit budget | `budget` | `choose_unit` |
| INT8 rows: error, second part and tail are not understated | `hrow`, `hrest`, `htail` | `encode_list` |
| The query in 16-bit integers is off by at most half a step per coordinate, and the allowance covers that | `hint16`, `hslack` | `rows` |
| Norms of the rotated query are not understated: whole, first part, second part with tail | `hrot`, `hhead`, `hrestq` | `prepare`, `rows` |
| The heavy coordinate is in the first part of the row, and the norm of the first codes without it is not understated | `hheavy`, `hcodes` | `choose_head`, `encode_list`, `build` |
| The norm of what rounding to INT8 leaves of the query is not understated, and the allowance is at least that times the norm of the codes | `hint8`, `hslack8` | `head` |
| FP64 scores are right within the stated error | `hfp` | `exact` |
| The scan tests and scores only existing vectors, at existing levels, scores none twice, and in the end has scored or skipped every one | `tested`, `atLevel`, `items`, `once`, `complete` | `seed`, `scan_list`, `product_pass`, `flush` |
| Every threshold was, at that moment or earlier, at most the `k`-th largest lower end of the scores so far, and `tau` is rounded up from it | `threshold`, `htau` | `TopK`, `threshold`, `product_pass` |

A group never computes tables, and a single query never gets an INT8 version. The theorem therefore asks for the tables only if the scan reads codes, and for the INT8 query only if the scan uses the matrix product.

## What is not covered

- **Rounding in FP64 and FP32.** The theorem speaks about exact numbers. Rounding is harmless as long as the rounded numbers still satisfy the inequalities above. That they do is the analysis in section 5 of `SOUNDNESS.md`, which is on paper only. All tests in real numbers are exact comparisons here. The engine makes them in FP64, and the test of the matrix product in FP32.
- **Overflow in the FP32 test of the matrix product.** Infinity minus infinity and infinity times zero are not numbers, and the engine drops a row whose test gives that. An earlier revision did so for queries with almost no weight outside the heavy coordinate, about 1e-36 of it or less, and lost true results. This came up when it was compared with the assumptions above. The engine now keeps the unit of the INT8 query so large that the other terms of the test stay below 1e36, and `verify.cpp` has such queries among its tests.
- **The C++ code itself**, the compiler and the SIMD kernels. That a 16-bit register holds the value `packed` of the model is checked by `bounds.cpp`, on examples. The recorded runs of these tests are `recorded_results/runs/check-*.json`.
- **The width of the INT8 sums.** They are integers of any size here. The engine keeps them in 32 bits, and on AVX2 it first sums 16 products modulo 2^16. That is exact because `least_unit` chooses the unit so that no finished sum leaves 16 bits. The calculation is at the end of section 4 of `SOUNDNESS.md`, on paper only.
- **The 640-bit comparison** of overlapping scores. The model compares exact scores directly.
- **Speed**, and how the unit, the lists and the codes are chosen.

## Counterexamples

Each one drops a single safeguard, with small numbers that can be followed by hand. The kernel evaluates the package's own scan and finds that it returns the wrong vector, that it returns the right one with the safeguard in place, and which one is right by definition.

| Dropped safeguard | Theorem in `CertVec/Controls.lean` |
|---|---|
| Averages rounded down | `averages_down_loses` |
| `V <= tau` instead of `V < tau`, which loses a tie | `tie_skipped_loses` |
| Tail left out | `tail_left_out_loses` |
| Gram error left out, with `W = 1.0001` | `gram_error_left_out_loses` |
| Entries clipped at the top instead of raised at the bottom | `clipped_at_top_loses` |
| Budget ignored, so that the sum wraps from 65536 to 0 | `budget_ignored_loses` |
| Residual norm rounded down | `norm_rounded_down_loses` |
| Threshold taken from upper ends | `theta_from_upper_ends_loses` |
| Table entry rounded down | `entry_rounded_down_loses` |
| Centre of another list | `wrong_centre_loses` |
| Rounding of the query to INT8 left out | `int8_rounding_left_out_loses` |

## Differences from `CONTRACT.md`

No statement turned out to be false. These points are stated more precisely than in the contract:

- **11** has a version for one-byte entries. It needs entries of at most 255, which is what 13 provides.
- **14** states the budget for every level separately instead of taking the largest level.
- **18 to 21**: the `k` scored vectors behind a threshold are different vectors of the corpus. `scan_exact` also says what a complete scan is: nothing is scored twice, and at the end every vector was scored or skipped.
- **22** asks for the condition on `tau` only where `tau` is not 0. The engine uses 0 for "nothing can be skipped", and there the inequality of 15 can fail.
- **22 and 26** are one theorem. It demands the numbers that only one way through the index needs only of scans that use this way.
- **5 and 10** have one more theorem each than the contract asks for: the bound as the engine stores it, and the slack of split entries.

## Checks

```bash
python3 -I -B ../verify.py --with-lean --skip-cpp        # --toolchain DIR for an unpacked Lean 4.37.0
```

The program needs Lean 4.37.0 and about 2 GB of memory, and works in a temporary copy. It

- builds everything with warnings as errors,
- prints the axioms of all 366 public theorems, allows only `propext`, `Classical.choice` and `Quot.sound`, and compares them with the receipt,
- replays all declarations, those of `Init` included, with `leanchecker -v --fresh Audit`,
- requires `leanchecker` to refuse a false theorem that was added with the kernel switched off, and a damaged file,
- makes the 36 changes in `lean_mutants.json`, one at a time, and requires an error in the named module. Each change makes a statement false, so none can pass because a statement happens to stay true,
- requires an unchanged copy, and two copies with one more true theorem, to pass the same procedure.

Without Lean, `../verify_all.py` checks that every statement and every counterexample of `CONTRACT.md` has its theorem, that `Audit.lean` names all 366, and that the receipt belongs to these files. The runs on x86-64 and AArch64 are in `lean_verification_receipt.json`.

## Files

| File | Content |
|---|---|
| `CertVec/Arith.lean` | Arithmetic over ordered fields, sums, Cauchy-Schwarz with numbers instead of norms |
| `CertVec/Rotation.lean`, `Levels.lean`, `Scan.lean`, `Row.lean`, `TopK.lean`, `Exact.lean` | Statements 1 to 5, 6 to 8, 9 to 15, 16, 17 and 23, 18 to 20, 21 |
| `CertVec/Engine.lean`, `Main.lean` | The model of the engine with statements 24 and 25, and statements 22 and 26 |
| `CertVec/Controls.lean`, `Example.lean` | Counterexamples, and the example that meets all assumptions |
| `RLCore/`, `FeatureSplit/`, `IVFPQCert/` | The three shared files: lists and conditions, ordered fields, vectors and Cauchy-Schwarz. Only a part of the last one is used here |
| `CONTRACT.md` | The statements that had to be proved |
| `THEOREMS.md` | All 136 theorems about certvec with one line each |
| `Audit.lean` | Prints the axioms of every public theorem |
