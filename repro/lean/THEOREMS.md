Copyright (c) 2026 Keven Crick · SPDX-License-Identifier: Apache-2.0

# All 136 theorems of the package CertVec

Bold names are the statements and counterexamples of `CONTRACT.md`. The others are steps towards them. All names are in the namespace `CertVec`.

## Rotation

- **`rotation_identity`** (1): the score in rotated coordinates, with an exact term for everything the rotation gets wrong.
- **`gram_error_sq`** (2): `(uᵀEz)² <= |E|² |u|² |z|²` for every matrix `E`.
- **`tail_normSq`** (3): the exact squared norm of what the kept coordinates miss of a vector.
- **`tail_normSq_le`** (4): it is at most `|y|² - (1 - eta) |z|²`.
- **`rotation_bound`** (5): score <= inner product in kept coordinates + tails + `eta |u| |z|`.
- **`rotation_bound_stored`** (5): the same with `1.01 eta |q| |y|`, as the engine computes it.
- `dot_rotateBack`: `<x, Wᵀv> = <Wx, v>`.
- `dot_rotateBack_both`: `<Wᵀu, Wᵀz> = <u, z> + uᵀEz`.
- `bilinear_self_le`: `zᵀEz <= eta |z|²`.
- `rotation_bound_of_slack`: the rotation bound with any bound of the Gram error put in.
- `neg_bilinear_le`: bounds `-uᵀEz` by a number whose square is large enough.
- `rotate_normSq_le`: `|Wx|² <= 1.01 |x|²` for `eta <= 1/101`.

## Levels

- **`block_cs`** (6): Cauchy-Schwarz block by block, with the tail inside one of the blocks.
- **`edge_mono`** (7): rounding the stored norms up keeps the bound.
- **`level_bound`** (8): a valid bound after any number of code levels.
- `level_bound_of_rotation`: the same on top of any bound of the score in kept coordinates; 22 uses this form.
- `dot_decode`: the inner product with a decoded vector is a sum of one table value per code.
- `dot_levels`: the inner product with a sum over levels is the sum over levels.

## Scan

- **`quad_upper`** (9): four times the rounded-up average of averages is at least the sum of four entries.
- **`quad_slack`** (9): and at most 4 more.
- **`quad_split_upper`**, **`quad_split_slack`** (10): the same for entries `low + 256 high` with only the low bytes averaged.
- **`quads_upper`**, **`quads_slack`** (11): the same for lists of quads with two-byte entries.
- **`quads_upper8`**, **`quads_slack8`** (11): the same for lists of quads with one-byte entries.
- **`table_sound`** (12): entries rounded up for every code bound the sum of the selected values.
- **`tables_sound`** (12): the same over several levels.
- **`clip_sound`** (13): raising low values to any floor keeps every upper bound.
- **`clip_entry_le`** (13): with the floor `max - 252 delta` no entry exceeds 253.
- **`no_wrap`** (14): within the budget every sum is below 65536, so the 16-bit sum is the true sum.
- **`skip_sound`** (15): `V < tau` means that the score is strictly below the threshold.
- `table_of_ceil`: rounding up on a shifted grid gives tables with the two properties that 12 to 14 ask for.
- `tau_of_ceil`: the threshold as the engine rounds it satisfies the condition of 15.
- `high_byte_cut`: storing the high byte in 8 bits does not change a sum modulo 65536.
- `quads_length`: `4 n` tables make `n` quads.
- `quads_total`: the quads have the same sum as the entries.
- `scanSum_upper`: the value of a vector is at least the sum of its entries.
- `scanSum_slack`: and at most one more per table.
- `sumNat_add_one`: adding 1 to each of `n` terms adds `n`.
- `le_greatest`, `greatest_le`: the greatest of `n + 1` numbers is an upper bound, and the least one.
- `le_maxOf`, `maxOf_le`: the same for the 16 values of a table.
- `minOf_le`, `le_minOf`: the mirror image for the least value.
- `rangeOf_nonneg`: the range of a table is not negative.
- `rangeOf_clip_le`: after clipping the range is at most the old one and at most `252 delta`.
- `rangeOf_clip_div_le`: the same in units of `delta`, as it stands in the budget.

## Row

- **`query_rounding`** (16): rounding the query to 16-bit integers costs at most `sigma/2` times the sum of the absolute codes.
- **`row_bound`** (17): the bound from the whole INT8 row.
- **`row_head_bound`** (17): the bound from its first part, with Cauchy-Schwarz for the rest.
- **`query8_rounding`** (23): with the query in 8 bits, rounding costs at most the norm of what it leaves times the norm of the codes; the heavy coordinate stays exact.
- `query_rounding_part`: 16 for any part of the coordinates.
- `part_cost_le`: rounding a part of the query costs no more than rounding all of it.
- `row_bound_of_codes`: the bound from the whole row, given any bound of what the codes contribute.
- `row_head_bound_of_codes`: the same for the first part of the row.
- `mul_le_mul_fabs`: `x c <= b |c|` if `|x| <= b`.
- `fOfInt_sumInt`: an integer sum is the same sum in the field.
- `dot_split`: an inner product is that of the first parts plus that of the rests.
- `normSq_headPart_le`: the first part of a vector is not longer than the vector.

## TopK

- **`skip_not_in_topk`** (18): a vector bounded strictly below a threshold that `k` scored vectors reach is not in the answer.
- **`tie_kept`** (19): a vector that ties with the `k`-th best is never skipped.
- **`theta_mono`** (20): the threshold exists from the `k`-th scored vector on and never decreases.
- `le_theta_iff`: a number is at most the threshold if and only if `k` lower ends reach it.
- `theta_witnesses`: a threshold comes with `k` different scored vectors that reach it.
- `theta_isSome`: the threshold exists once `k` vectors are scored.
- `length_of_theta`: if it exists, `k` vectors are scored.
- `best_unique`: a sorted list of the right length that beats everything left out is the answer.
- `best_beats_rest`: everything in the answer beats everything that is not.
- `not_mem_topk_of_beaten`: a vector that `k` others beat is not in the answer.
- `best_pairwise`, `best_length`, `best_subset`: the best `k` are in order, `min k n` many, and from the given list.
- `mem_topk_lt`: the answer has only existing vectors.
- `Beats.trans`, `Beats.asymm`, `Beats.total`: "greater score, then smaller id" is a strict total order.
- `insertBy_perm`, `sortBy_perm`: sorting keeps the entries.
- `insertBy_pairwise`, `sortBy_pairwise`: sorting puts them in order.
- `sorted_pairwise`: sorting by score and id gives a list in which each entry beats all later ones.
- `sorted_desc`: sorting numbers gives a descending list.
- `nodup_of_pairwise`: a list in this order has no vector twice.
- `le_getElem_iff`: place `n` of a descending list is at least `t` if and only if `n + 1` entries are.

## Exact

- **`scan_exact`** (21): every scan keeps the whole answer, and the best `k` of what it keeps are the answer, in order.
- `finish_exact`: when the score intervals do not overlap, skipping the exact comparison gives the same list.
- `separated_beats`: why: vectors with separated intervals are already in the right order.
- `best_of_superset`: leaving out vectors that are not in the answer does not change it.
- `skipped_by_test`: every skipped vector was dropped by one of the tests.
- `scored_grows`, `scored_before`: scoring only adds vectors.
- `mem_kept`: kept means scored and not skipped.

## Engine and Main

- **`certvec_exact`** (22 and 26): the search returns exactly the `k` best vectors, same ids in the same order, ties included, for both ways through the index.
- **`score_le_product`** (24): the bound that the matrix product gives is not below the score.
- **`score_le_mixed`** (25): neither is the bound from the whole row with its first part taken from the matrix product.
- `head_le_product`: the part that 24 and 25 share: the first codes contribute at most what the matrix product says.
- `score_le_level`: the packed 16-bit value after any level stands for an upper bound of the score.
- `score_le_head`: so does the test on the first part of the INT8 row.
- `score_le_row`: and the test on the whole row.

## Controls

- **`averages_down_loses`**: averages rounded down.
- **`tie_skipped_loses`**: `V <= tau` instead of `V < tau`.
- **`tail_left_out_loses`**: tail left out.
- **`gram_error_left_out_loses`**: Gram error left out.
- **`clipped_at_top_loses`**: table entries clipped at the top.
- **`budget_ignored_loses`**: budget ignored, the 16-bit sum wraps to 0.
- **`norm_rounded_down_loses`**: residual norm rounded down.
- **`theta_from_upper_ends_loses`**: threshold taken from upper ends.
- **`entry_rounded_down_loses`**: table entry rounded down.
- **`wrong_centre_loses`**: centre of another list.
- **`int8_rounding_left_out_loses`**: rounding of the query to 8 bits left out.

## Example

- `example_exact`: one index, query and scan satisfy all assumptions of 26 at once.
- `example_run`: that scan drops four of five vectors, by four different tests, and returns the right one.
- `example_uses_both`: it reads the codes and uses the matrix product, so no assumption is empty.
- `threshold_of_check`: a computable check of the assumption on thresholds.
- `fOfNat_eq_num`: natural numbers as fractions, so that the kernel need not count to 65535.

## Arith

- `dot_le_mul`: `<u, v> <= a b` if `a` and `b` are at least the norms.
- `dot_add_le_mul`: the same for vectors with one more entry.
- `le_mul_of_sq_le`: from squares to numbers, without a square root.
- `sumFinF_comm`: two sums may be exchanged.
- `sumFinF_single`: a sum with a single term that is not zero.
- `fOfNat_two`, `fOfNat_le`, `fOfNat_lt`, `lt_of_fOfNat_lt`: natural numbers in the field are ordered as usual.
- `fOfNat_sumNat`: a sum of natural numbers is the same sum in the field.
- `sumTo_zero`, `sumTo_succ`, `sumTo_le`, `sumTo_congr`, `sumTo_nonneg`, `sumTo_add`, `sumTo_mul_left`: rules for sums.
- `le_sumTo`, `sumTo_mono`: one term, or the first terms, of a sum of non-negative numbers are at most the sum.
