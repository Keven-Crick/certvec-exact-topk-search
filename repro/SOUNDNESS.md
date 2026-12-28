# Why certvec cannot lose a true result

**Contract.** The corpus (4 <= D <= 4096, every norm below 1e17) and the query q are finite FP32 vectors. `search` returns the k ids with the largest exact real inner products <q,x>, ordered by score descending, then id ascending. Sections 1 to 4 are about exact real numbers. Section 5 covers rounding.

**Two ways through the index.** One query reads 4-bit codes first (sections 2 and 3), because its time goes into reading memory. A group of queries shares one pass over the INT8 rows (section 4), because its time goes into arithmetic. Both use the same rule, the same rows and the same end.

**Rule.** A vector is skipped only when an upper bound of its score is strictly below theta, and theta is never above the k-th best exact score. A skipped vector is therefore strictly worse than k others and cannot belong to the answer, not even in a tie.

## 1. From the score to the kept coordinates

Write x = mu + y. W is the stored P x D matrix, E = W W^T - I, |E|_F <= eta < 1e-3, u = W q, z = W y. For every matrix W, without any inverse,

    <q,x> = <q,mu> + <u,z> + <q - W^T u, y - W^T z> - u^T E z

- |u^T E z| <= eta |u| |z| <= 1.01 eta |q| |y|
- |y - W^T z|^2 = |y|^2 - |z|^2 + z^T E z <= |y|^2 - (1 - eta) |z|^2 =: t(y)^2, and the same for q

The stored W is not exactly orthonormal and does not have to be. The build computes eta and refuses to continue if it is not below 1e-3.

## 2. Codes and residual norms

z = g + c_0 + ... + c_L + e_L: list centre, codewords of levels 0 to L, and what they leave. The kept coordinates are divided into blocks, and one block also holds the tail. Cauchy-Schwarz inside every block gives

    <u,e_L> + t(q) t(y) <= Sum_B n_B(q) n_B(y)

n_B(y) is rounded up to one of 16 stored edges. Hence for every level L

    <q,x> <= <q,mu> + 1.01 eta |q| max|y| + <u,g> + Sum_{i<=L} <u,c_i> + Sum_B n_B(q) edge_B

Each level gives a valid bound of its own, so the scan may stop after any of them.

## 3. Integers of the table scan

Every query-dependent term except <u,g> is one of 16 values selected by a 4-bit code. delta is the unit of the scan; any delta that passes item 4 is sound.

1. **Clipping.** Code tables have 8 bits. Values below max v - 252 delta are raised to that number. Raising a value keeps the bound.
2. **Tables.** A value v becomes an integer t >= 0 with o + delta t >= v - 1.1e-7 delta and t <= (range after clipping) / delta + 1. That is at most 253 for code tables. Norm tables have 16 bits.
3. **Averages.** With avg(a,b) = floor((a + b + 1) / 2): a+b+c+d <= 4 avg(avg(a,b), avg(c,d)) <= a+b+c+d+4. A 16-bit entry is stored as t = low + 256 high; only low bytes are averaged, high bytes are added exactly.
4. **No overflow.** The sum V after any level is at most Sum over code tables (min(range / delta, 252) + 2) + the largest over levels of Sum over norm tables (range / delta + 2). delta is chosen so that this is at most 65535, so the 16-bit sums are exact.
5. **Skip** if and only if V < tau with tau = ceil((theta - A) / delta - 1e-6), where A collects everything that is not in V. Then V <= tau - 1 < (theta - A) / delta, so <q,x> <= A + delta V < theta.

## 4. INT8 rows and exact scores

Every vector has an INT8 row: z - g = s c + f with a step s_k per coordinate and stored |f| <= F. It is used in two parts, the first c1 coordinates and the others. A stored norm R bounds the other coordinates of z - g together with the tail, so by Cauchy-Schwarz the first part alone gives a bound too:

    <u,z - g> + t(q) t(y) <= Sum_{k<c1} u_k s_k c_k + |u_first| F + |(u_other, t(q))| R

**One query.** Survivors of the scan are checked against the first part, then against the whole row, where t(q) t(y) takes the place of R. The query is rounded to INT16 in steps of sigma, which costs at most sigma/2 Sum|c_k|.

**Many queries.** An INT8 matrix product computes the first part for every row. One coordinate h has by far the largest weight (usually the direction of the mean) and stays in floating point. The others are rounded to INT8 in steps of w, u_k s_k = w a_k + r_k. Any w > 0 is sound. C bounds the norm of c without h over all rows:

    Sum_{k<c1} u_k s_k c_k <= w Sum a_k c_k + u_h s_h c_h + |r| C

Rows that pass keep this sum. The other coordinates are added with the INT16 query, and the whole row is tested once more.

All products are exact: 127 * 127 * 4096 < 2^31. On AVX2 most additions happen in 16 bits, which takes two more conditions.

- The instruction multiplies two pairs and adds them. The codes of the query stay within 64, so this is at most 2 * 255 * 64 = 32640 and never saturates.
- Then 16 coordinates are summed modulo 2^16. The result is exact if the true sum fits 16 bits, whatever happens on the way. By Cauchy-Schwarz it is at most |a| |c| over these 16 coordinates. The build stores the largest |c| of every such group over all rows, and w is chosen large enough that (|u s| / w + 2) |c| <= 32700. The 2 covers the rounding of a.

What is left is scored in FP64 with a certified interval [v - r, v + r]. theta is the k-th largest lower end so far. Candidates whose upper end is below theta are dropped. If intervals of possible results overlap, the scores are compared as 640-bit integers: every product of two FP32 numbers is a multiple of 2^-298. Order and ties are therefore exact.

## 5. Rounding

u = 2^-53. All limits hold for D, P <= 4096 and at most 4096 tables. Each line gives the largest possible error, then what the code allows for it.

- **Rotated vectors z and u, computed in FP64:** 2.1e-12 |y| and 2.1e-12 |q|. Allowed: 1e-10 |y| in every stored norm, 1e-10 |q| in t(q), and 4e-10 |q| max|y| in A.
- **<q,mu>:** 3.2e-14 |q| |mu|. Allowed: 2e-10 |q| (|mu| + max|y|).
- **Table offsets, all other sums in A, and theta - A:** 6e-11 |q| max|y| + 1e-15 |q| |mu|. Allowed: covered by the two lines above.
- **One table entry:** 1.0002e-7 delta. Allowed: 2e-7 delta per table.
- **Sums of squares behind a norm:** 4.6e-13 relative. Allowed: a factor 1 + 1e-12 on every norm.
- **Norms stored in FP32:** no error in the unsafe direction, because they are rounded up.
- **Test of the matrix product in FP32:** 3.6e-7 M, for five roundings on the left side and one of the threshold. M is the largest value that the left side can reach. Allowed: 4e-7 M. Nothing overflows: w is at least 1e-36 of the other terms of the test, so M is at most 6.7e7 + 1e36. Without this limit inf - inf or inf * 0 could give NaN, and a row whose sum is NaN would be lost.
- **Remainders r of the query in INT8:** 1e-15 of the weights u_k s_k. Allowed: 1e-14.
- **FP64 score:** (D/16 + 24) u |q| |x|. Allowed: 1.01 times that, as r in section 4.

eta contains P * 1e-12, which outweighs the rounding of |z|^2 inside t(y).

Lists, rotation, codebooks and steps are found with FP32 arithmetic. That can make them worse but never unsound: whatever comes out is taken as it is, and every stored bound is then computed from it in FP64. The limit of 1e17 for the norms keeps the squares in this part finite.

## 6. What is checked, and how

- **Lean 4** (`lean/`): sections 1 to 4 over exact arithmetic, for all inputs.
- **`bounds.cpp`**: for every vector and level, the SIMD scan value equals plain integer arithmetic, no sum overflows and no bound is below the exact score. The same for the INT8 rows and the matrix product. Deliberate defects have to be noticed.
- **`verify.cpp`**: the answers equal those of exact arithmetic on eight kinds of synthetic data and at both ends of the number range, and those of the dense product on real embeddings. Fifteen runs with a deliberate defect each lose results.
- **Not machine-checked:** the rounding limits in section 5, the C++ itself and the compiler. Those rest on the analysis above and on the tests.
