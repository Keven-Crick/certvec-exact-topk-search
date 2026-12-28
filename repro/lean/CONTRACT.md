# What the Lean package has to prove

Lean 4.37.0, `Init` only. `SOUNDNESS.md` (one folder up) is the argument in words; the numbers below are the statements. Geometry is over `[LinOrdField a]` from `FeatureSplit.OrderedField`, scan integers are `Nat`/`Int`. There are no square roots: a norm enters as a number n >= 0 with |v|^2 <= n^2. Names are suggestions, the mathematical content is not. If a statement is false or needs another hypothesis, that is a finding about the engine: report it instead of weakening the statement.

## Rotation (section 1)

W : Fin P -> Fin D -> a, u = W q, z = W y, E i j = Sum_d W i d * W j d - (if i = j then 1 else 0).

1. `rotation_identity`: dot q y = dot u z + dot (q - W^T u) (y - W^T z) - Sum_ij u i * E i j * z j
2. `gram_error_sq`: (Sum_ij u i * E i j * z j)^2 <= (Sum_ij (E i j)^2) * normSq u * normSq z
3. `tail_normSq`: normSq (y - W^T z) = normSq y - normSq z + Sum_ij z i * E i j * z j
4. `tail_normSq_le`: 0 <= eta and Sum_ij (E i j)^2 <= eta^2 imply normSq (y - W^T z) <= normSq y - (1 - eta) * normSq z
5. `rotation_bound`: for tq, ty, nu, nz >= 0 whose squares bound the two tails, normSq u and normSq z: dot q y <= dot u z + tq * ty + eta * nu * nz

## Levels (section 2)

6. `block_cs`: blk : Fin P -> Fin B, tail block b0, nq nx >= 0 with (nq b)^2 >= Sum_{k, blk k = b} (u k)^2 + (if b = b0 then tq^2 else 0), the same for nx and e, ty: dot u e + tq * ty <= Sum_b nq b * nx b
7. `edge_mono`: rounding every nx b up keeps the bound
8. `level_bound`: with z = g + Sum_{i < n} c i + e n, for every number of levels n, the score is at most A + Sum of code tables + Sum of norm tables (uses 5 to 7)

## Scan integers (section 3)

9. avg2 a b = (a + b + 1) / 2. `quad_upper`: a+b+c+d <= 4 * avg2 (avg2 a b) (avg2 c d). `quad_slack`: that is <= a+b+c+d+4
10. `quad_split_upper`: the same for tables t = low + 256 * high where only the low bytes are averaged and the high bytes are added exactly
11. `quads_upper`, `quads_slack`: lists of quads
12. `table_sound`: o + delta * t c >= v c for every code c gives the bound for the selected codes, summed over all tables
13. `clip_sound`: replacing v c by max (v c) f for any floor f keeps every upper bound; with f = max v - 252 * delta every entry of the table is at most 253, if entries are at most one unit above the range of their table (section 3.2)
14. `no_wrap`: under the budget of section 3.4, and with entries as in 13, the sum is below 65536, so the 16-bit sum equals the true sum
15. `skip_sound`: score <= A + delta * V, delta > 0, delta * (tau - 1) < theta - A, V < tau imply score < theta

## INT8 row (section 4)

16. `query_rounding`: |u k * s k - sigma * a k| <= sigma / 2 for all k implies Sum u k * s k * c k <= sigma * Sum a k * c k + sigma / 2 * Sum |c k|
17. `row_bound` and `row_head_bound`: the full row and the first half with a Cauchy-Schwarz rest

## Many queries (section 4)

A group of queries does not use the codes of section 2. A matrix product gives the first part of every INT8 row, with the query rounded to INT8. h < headLen is the heavy coordinate, K = {k < headLen, k /= h}, a8 the INT8 query, w its unit, c the row of an item.

23. `query8_rounding`: for G, C >= 0 with Sum_{k in K} (u k * s k - w * a8 k)^2 <= G^2 and Sum_{k in K} (c k)^2 <= C^2: Sum_{k < headLen} u k * s k * c k <= w * Sum_{k in K} a8 k * c k + u h * s h * c h + G * C
24. `score_le_product`, the test of the matrix product. With G * C <= slack8: score <= base + slack8 + w * Sum_{k in K} a8 k * c k + u h * s h * c h + headNorm * rowErr + restNorm * rowRest
25. `score_le_mixed`, the test of the whole row for items that pass 24: score <= base + slack8 + w * Sum_{k in K} a8 k * c k + u h * s h * c h + rowSlack + sigma * Sum_{k >= headLen} int16 k * c k + rotNorm * rowErr + tail * rowTail
26. `certvec_exact` (22) with these two as further kinds of test, so that one theorem covers both ways through the index

## Top k

Items are 0 .. N-1 with exact scores s. i beats j when s j < s i, or s i = s j and i < j. topk is the ordered list of the first k items.

18. `skip_not_in_topk`: s x <= ub, ub < theta, and k distinct scored items with lower ends >= theta (lower end <= score) imply x is not in topk
19. `tie_kept`: an item whose score equals the k-th best score is never skipped
20. `theta_mono`: theta does not decrease while items are scored
21. `scan_exact`: for every scan order, every choice of levels at which items are tested, and every threshold sequence that is valid when it is used, the kept items contain topk, and the best k of the kept items under exact comparison are exactly topk, same ids in the same order
22. `certvec_exact`: 1 to 21 chained for one query, from the stored quantities to topk

## Controls: concrete numbers, checked by the kernel, where dropping a safeguard loses a true result

- averages rounded down
- skip on V <= tau instead of V < tau (loses a tie)
- tail left out
- Gram error E left out
- table entries clipped at the top (min v 253) instead of raised at the bottom
- budget ignored: the 16-bit sum wraps and a true result is skipped
- residual norm rounded down
- theta taken from upper ends instead of lower ends
- table entry rounded down
- centre of another list
- rounding of the query to INT8 left out (slack8 = 0)
