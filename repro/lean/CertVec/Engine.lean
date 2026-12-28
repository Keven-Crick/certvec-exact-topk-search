-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Levels
import CertVec.Scan
import CertVec.Row
import CertVec.Exact

/-!
# CertVec.Engine (statements 24 and 25, and the model for 22 and 26)

The engine for one query, in exact arithmetic: the numbers it stores, the numbers it computes from them, its six tests and the
list it returns. A single query uses the tests `level`, `head`, `row` and `interval`; a query of a group uses `product`, `mixed` and
`interval`. The two structures hold data and no assumptions; everything that has to be true of the data is a hypothesis of the
theorems. Shown here: each test compares the threshold with an upper bound of the exact score. A name in backquotes after a comma
is the name in the C++ sources.
-/

namespace CertVec

open FeatureSplit IVFPQCert

/-- The index. `D` dimensions, `P` of them kept after the rotation, `4 nb` blocks of residual norms per level. Items are numbered
from 0. A code has 4 bits. -/
structure Index (α : Type) (D P nb : Nat) where
  /-- number of vectors -/
  N : Nat
  /-- the vectors, `X` -/
  x : Nat → Fin D → α
  /-- corpus mean, `mu` -/
  mu : Fin D → α
  /-- rotation, `W` -/
  W : Fin P → Fin D → α
  /-- bound of the Frobenius norm of `W Wᵀ - 1`, `eta` -/
  eta : α
  /-- bound of every `|x - mu|`, `ymax` -/
  ymax : α
  /-- bound of what the kept coordinates miss of `x j - mu`, `tl` -/
  tail : Nat → α
  /-- the list that holds item `j` -/
  list : Nat → Nat
  /-- centre of every list in kept coordinates, `G` -/
  centre : Nat → Fin P → α
  /-- number of levels -/
  levels : Nat
  /-- level `i` has `4 (quadsAt i)` codes per item -/
  quadsAt : Nat → Nat
  /-- codewords: level, table, code -/
  book : Nat → Nat → Fin 16 → Fin P → α
  /-- `code j i a`: code `a` of item `j` at level `i` -/
  code : Nat → Nat → Nat → Fin 16
  /-- the norm block of every kept coordinate at a level, `blk` -/
  blk : Nat → Fin P → Fin (4 * nb)
  /-- the norm block that also holds the tail, `blk[P]` -/
  tailBlk : Nat → Fin (4 * nb)
  /-- `resNorm j L b`: bound of the norm of what the levels up to `L` leave of item `j` on block `b`, `en` -/
  resNorm : Nat → Nat → Nat → α
  /-- the 16 stored edges of every norm block, `lev` -/
  edge : Nat → Nat → Fin 16 → α
  /-- `edgeCode j L b`: the edge stored for `resNorm j L b` -/
  edgeCode : Nat → Nat → Nat → Fin 16
  /-- INT8 step per kept coordinate, `s8` -/
  step : Fin P → α
  /-- INT8 row of every item, `c8` -/
  row : Nat → Fin P → Int
  /-- number of codes in the first part of a row, `c1` -/
  headLen : Nat
  /-- the coordinate of the first part that stays exact in the matrix product, `heavy` -/
  heavy : Fin P
  /-- bound of the norm of the first part of every row without the heavy code, `head_norm` -/
  codeNorm : α
  /-- row header: bound of the INT8 error, `h[0]` -/
  rowErr : Nat → α
  /-- row header: bound of the second part of `z - g` together with the tail, `h[1]` -/
  rowRest : Nat → α
  /-- row header: the tail once more, rounded up, `h[2]` -/
  rowTail : Nat → α

/-- What is computed for one query before the scan. -/
structure Query (α : Type) (D P : Nat) where
  /-- the query -/
  q : Fin D → α
  /-- number of results wanted -/
  k : Nat
  /-- bound of `|q|`, `qn` -/
  norm : α
  /-- bound of what the kept coordinates miss of `q`, `q_tail` -/
  tail : α
  /-- bound of the norm of the rotated query on every norm block of a level, `n` in `tables` -/
  blockNorm : Nat → Nat → α
  /-- per list: what the bound has without any code, `base` -/
  base : Nat → α
  /-- per level: the offsets of all tables in use, `off` -/
  off : Nat → α
  /-- unit of the scan, `unit` -/
  δ : α
  /-- entries of the code tables, by level and table, `tab` -/
  codeTable : Nat → Nat → Fin 16 → Nat
  /-- offsets of the code tables -/
  codeOff : Nat → Nat → α
  /-- entries of the norm tables, by level and block, `tab` -/
  normTable : Nat → Nat → Fin 16 → Nat
  /-- offsets of the norm tables -/
  normOff : Nat → Nat → α
  /-- `tau l L θ`: the integer threshold made from `θ` for list `l` and level `L`, `threshold`; 0 if nothing can be skipped -/
  tau : Nat → Nat → α → Nat
  /-- the rotated query as 16-bit integers, `a8` -/
  int16 : Fin P → Int
  /-- their step, `sigma` -/
  σ : α
  /-- bound of the cost of rounding the query, `rslack` -/
  rowSlack : α
  /-- bound of the norm of the rotated query, `un` -/
  rotNorm : α
  /-- the same for its first `headLen` coordinates, `un1` -/
  headNorm : α
  /-- the same for the other coordinates together with the tail, `tail1` -/
  restNorm : α
  /-- the rotated query as 8-bit integers for the matrix product; the heavy one is not used -/
  int8 : Fin P → Int
  /-- their unit, `Head.unit` -/
  w : α
  /-- bound of the norm of what this rounding leaves of the first part of the query, the heavy coordinate left out -/
  int8Err : α
  /-- bound of the cost of rounding to 8 bits, `Head.slack` -/
  slack8 : α
  /-- FP64 score of every item, `v` -/
  fp64 : Nat → α
  /-- bound of its error, `exact_err` -/
  err : α

/-- The value of item `j` after level `L` as the 16-bit registers hold it. -/
def packed {α : Type} {D P nb : Nat} (ix : Index α D P nb) (s : Query α D P) (j L : Nat) : Nat :=
  scanSum ix.quadsAt (fun i a => s.codeTable i a (ix.code j i a)) nb (fun b => s.normTable L b (ix.edgeCode j L b)) L % 65536

variable {α : Type} [LinOrdField α] {D P nb : Nat}

/-- The exact score. -/
def score (ix : Index α D P nb) (s : Query α D P) (j : Nat) : α := dotF D s.q (ix.x j)

/-- `y = x j - mu`. -/
def centred (ix : Index α D P nb) (j : Nat) : Fin D → α := fun d => ix.x j d - ix.mu d

/-- What the list centre and the codes of the first `n` levels leave of the rotated vector. -/
def residual (ix : Index α D P nb) (j n : Nat) : Fin P → α := fun k =>
  rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - sumTo n fun i => decode (4 * ix.quadsAt i) (ix.book i) (ix.code j i) k

/-- The 16 values of a code table: the inner products of the rotated query with the codewords. -/
def codeValue (ix : Index α D P nb) (s : Query α D P) (i a : Nat) : Fin 16 → α := fun c => dotF P (rotate ix.W s.q) (ix.book i a c)

/-- The 16 values of a norm table: the norm of the query on the block times the stored edges. -/
def normValue (ix : Index α D P nb) (s : Query α D P) (L b : Nat) : Fin 16 → α := fun c => s.blockNorm L b * ix.edge L b c

/-- Upper bound from the first part of the INT8 row. -/
def headBound (ix : Index α D P nb) (s : Query α D P) (j : Nat) : α :=
  s.base (ix.list j) + s.rowSlack + s.σ * fOfInt (sumInt P fun k => if k.val < ix.headLen then s.int16 k * ix.row j k else 0)
    + s.headNorm * ix.rowErr j + s.restNorm * ix.rowRest j

/-- Upper bound from the whole INT8 row. -/
def rowBound (ix : Index α D P nb) (s : Query α D P) (j : Nat) : α :=
  s.base (ix.list j) + s.rowSlack + s.σ * fOfInt (sumInt P fun k => s.int16 k * ix.row j k)
    + s.rotNorm * ix.rowErr j + s.tail * ix.rowTail j

/-- What the first codes of the row contribute according to the matrix product: the products with the query in 8 bits, the heavy
coordinate exactly, and the cost of rounding. -/
def productPart (ix : Index α D P nb) (s : Query α D P) (j : Nat) : α :=
  s.slack8 + s.w * fOfInt (sumInt P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then s.int8 k * ix.row j k else 0)
    + rotate ix.W s.q ix.heavy * ix.step ix.heavy * fOfInt (ix.row j ix.heavy)

/-- Upper bound from the matrix product. The other codes of the row are not read. -/
def productBound (ix : Index α D P nb) (s : Query α D P) (j : Nat) : α :=
  s.base (ix.list j) + productPart ix s j + s.headNorm * ix.rowErr j + s.restNorm * ix.rowRest j

/-- Upper bound from the whole row, where the first part is taken from the matrix product and the query of the second part has 16 bits. -/
def mixedBound (ix : Index α D P nb) (s : Query α D P) (j : Nat) : α :=
  s.base (ix.list j) + productPart ix s j + s.rowSlack
    + s.σ * fOfInt (sumInt P fun k => if ix.headLen ≤ k.val then s.int16 k * ix.row j k else 0)
    + s.rotNorm * ix.rowErr j + s.tail * ix.rowTail j

/-- The tests of the engine: the packed value after a level, the first part of the INT8 row, the whole row, the matrix product, the
whole row after the matrix product, and the upper end of the score interval. -/
inductive Test where
  | level (L : Nat)
  | head
  | row
  | product
  | mixed
  | interval

/-- The upper bound that a test stands for. -/
def upper (ix : Index α D P nb) (s : Query α D P) (j : Nat) : Test → α
  | .level L => s.base (ix.list j) + s.off L + s.δ * fOfNat (packed ix s j L)
  | .head => headBound ix s j
  | .row => rowBound ix s j
  | .product => productBound ix s j
  | .mixed => mixedBound ix s j
  | .interval => s.fp64 j + s.err

section

variable [DecidableLE α]

/-- When a test drops item `j`. The scan compares integers, the other tests compare the bound itself. -/
def skips (ix : Index α D P nb) (s : Query α D P) (j : Nat) : Test → α → Bool
  | .level L, θ => decide (packed ix s j L < s.tau (ix.list j) L θ)
  | .head, θ => decide (headBound ix s j < θ)
  | .row, θ => decide (rowBound ix s j < θ)
  | .product, θ => decide (productBound ix s j < θ)
  | .mixed, θ => decide (mixedBound ix s j < θ)
  | .interval, θ => decide (s.fp64 j + s.err < θ)

/-- The returned list: the scan, then the end of the search on what it kept. -/
def search (ix : Index α D P nb) (s : Query α D P) (steps : List (Step Test α)) : List Nat :=
  finish s.k (score ix s) (fun j => s.fp64 j - s.err) (fun j => s.fp64 j + s.err) (run (skips ix s) steps).kept

end

/-! ## Every test uses an upper bound of the score

`rot` is the bound of the score in kept coordinates (statement 5) and `slack` the part of it that stands for the Gram error. -/

/-- The packed value after level `L`, back in real numbers, is not below the score. -/
theorem score_le_level (ix : Index α D P nb) (s : Query α D P) (j L : Nat) (hL : L < ix.levels) {slack : α}
    (rot : dotF D s.q (centred ix j) ≤
      dotF P (rotate ix.W s.q) (rotate ix.W (centred ix j)) + s.tail * ix.tail j + slack)
    (hbase : dotF D s.q ix.mu + slack + dotF P (rotate ix.W s.q) (ix.centre (ix.list j)) ≤ s.base (ix.list j))
    (hnq0 : ∀ b, b < 4 * nb → 0 ≤ s.blockNorm L b)
    (hnq : ∀ b : Fin (4 * nb), (sumFinF P fun k => if ix.blk L k = b then rotate ix.W s.q k * rotate ix.W s.q k else 0)
      + (if b = ix.tailBlk L then s.tail * s.tail else 0) ≤ s.blockNorm L b.val * s.blockNorm L b.val)
    (hnx0 : ∀ b, b < 4 * nb → 0 ≤ ix.resNorm j L b)
    (hnx : ∀ b : Fin (4 * nb), (sumFinF P fun k => if ix.blk L k = b then residual ix j (L + 1) k * residual ix j (L + 1) k else 0)
      + (if b = ix.tailBlk L then ix.tail j * ix.tail j else 0) ≤ ix.resNorm j L b.val * ix.resNorm j L b.val)
    (hedge : ∀ b, b < 4 * nb → ix.resNorm j L b ≤ ix.edge L b (ix.edgeCode j L b))
    (hδ : 0 < s.δ)
    (hcode : ∀ i, i < ix.levels → ∀ a, a < 4 * ix.quadsAt i → ∀ c,
      clip s.δ (codeValue ix s i a) c ≤ s.codeOff i a + s.δ * fOfNat (s.codeTable i a c))
    (hcodeR : ∀ i, i < ix.levels → ∀ a, a < 4 * ix.quadsAt i → ∀ c,
      fOfNat (s.codeTable i a c) ≤ rangeOf (clip s.δ (codeValue ix s i a)) / s.δ + 1)
    (hnorm : ∀ i, i < ix.levels → ∀ b, b < 4 * nb → ∀ c,
      normValue ix s i b c ≤ s.normOff i b + s.δ * fOfNat (s.normTable i b c))
    (hnormR : ∀ i, i < ix.levels → ∀ b, b < 4 * nb → ∀ c,
      fOfNat (s.normTable i b c) ≤ rangeOf (normValue ix s i b) / s.δ + 1)
    (hoff : (sumTo (L + 1) fun i => sumTo (4 * ix.quadsAt i) (s.codeOff i)) + sumTo (4 * nb) (s.normOff L) ≤ s.off L)
    (budget : ∀ L, L < ix.levels →
      (sumTo ix.levels fun i => sumTo (4 * ix.quadsAt i) fun a => fmin (rangeOf (codeValue ix s i a) / s.δ) (fOfNat 252) + fOfNat 2)
        + (sumTo (4 * nb) fun b => rangeOf (normValue ix s L b) / s.δ + fOfNat 2) ≤ fOfNat 65535) :
    score ix s j ≤ upper ix s j (.level L) := by
  -- the bound in real numbers
  have real := level_bound_of_rotation (L + 1) s.q ix.mu (ix.x j) (rotate ix.W s.q) (rotate ix.W (centred ix j)) (ix.centre (ix.list j))
    rot (fun i => 4 * ix.quadsAt i) ix.book (ix.code j) (residual ix j (L + 1)) (fun k => by unfold residual; grind)
    (ix.blk L) (ix.tailBlk L) (fun b => s.blockNorm L b.val) (fun b => ix.resNorm j L b.val)
    (fun b => ix.edge L b.val (ix.edgeCode j L b.val)) (fun b => hnq0 b.val b.isLt) (fun b => hnx0 b.val b.isLt) hnq hnx
    fun b => hedge b.val b.isLt
  -- the same with table entries
  have codes := tables_sound (L + 1) (fun i => 4 * ix.quadsAt i) (codeValue ix s) s.codeOff s.codeTable
    (fun i hi a ha => clip_sound (codeValue ix s i a) _ _ _ (hcode i (by omega) a ha)) (ix.code j)
  have norms := table_sound (4 * nb) (normValue ix s L) (s.normOff L) (s.normTable L) (hnorm L hL) (ix.edgeCode j L)
  -- the same with what the scan adds, which fits 16 bits
  have fits := (no_wrap hδ ix.levels ix.quadsAt nb (codeValue ix s) s.codeTable hcodeR (normValue ix s) s.normTable hnormR budget L hL
    (ix.code j) (ix.edgeCode j L)).2
  have sums := fOfNat_le (α := α) (scanSum_upper ix.quadsAt (fun i a => s.codeTable i a (ix.code j i a)) nb
    (fun b => s.normTable L b (ix.edgeCode j L b)) L fun i hi a ha =>
      Nat.lt_of_le_of_lt (clip_entry_le (codeValue ix s i a) hδ (s.codeTable i a) (hcodeR i (by omega) a ha) _) (by omega))
  rw [← fits, fOfNat_add] at sums
  have scaled := fmul_le_mul_of_nonneg_left sums (fle_of_lt hδ)
  unfold codeValue at codes
  unfold normValue at norms
  unfold score upper packed
  unfold sumTo at *
  grind

/-- The bound from the first part of the INT8 row is not below the score. -/
theorem score_le_head (ix : Index α D P nb) (s : Query α D P) (j : Nat) {slack : α}
    (rot : dotF D s.q (centred ix j) ≤
      dotF P (rotate ix.W s.q) (rotate ix.W (centred ix j)) + s.tail * ix.tail j + slack)
    (hbase : dotF D s.q ix.mu + slack + dotF P (rotate ix.W s.q) (ix.centre (ix.list j)) ≤ s.base (ix.list j))
    (hrow0 : 0 ≤ ix.rowErr j)
    (hrow : normSqF P (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k))
      ≤ ix.rowErr j * ix.rowErr j)
    (hrest0 : 0 ≤ ix.rowRest j)
    (hrest : (sumFinF P fun k => if k.val < ix.headLen then 0 else (rotate ix.W (centred ix j) k - ix.centre (ix.list j) k)
      * (rotate ix.W (centred ix j) k - ix.centre (ix.list j) k)) + ix.tail j * ix.tail j ≤ ix.rowRest j * ix.rowRest j)
    (hint16 : ∀ k, fabs (rotate ix.W s.q k * ix.step k - s.σ * fOfInt (s.int16 k)) ≤ s.σ / fOfNat 2)
    (hslack : s.σ / fOfNat 2 * (sumFinF P fun k => fabs (fOfInt (ix.row j k))) ≤ s.rowSlack)
    (hhead0 : 0 ≤ s.headNorm)
    (hhead : (sumFinF P fun k => if k.val < ix.headLen then rotate ix.W s.q k * rotate ix.W s.q k else 0) ≤ s.headNorm * s.headNorm)
    (hrestq0 : 0 ≤ s.restNorm)
    (hrestq : (sumFinF P fun k => if k.val < ix.headLen then 0 else rotate ix.W s.q k * rotate ix.W s.q k) + s.tail * s.tail
      ≤ s.restNorm * s.restNorm) :
    score ix s j ≤ upper ix s j .head := by
  have h1 := row_head_bound ix.headLen s.q ix.mu (ix.x j) (rotate ix.W s.q) (rotate ix.W (centred ix j)) (ix.centre (ix.list j)) ix.step
    (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k)) s.int16 (ix.row j)
    rot (fun k => by grind) hint16 hhead0 hrow0 hrestq0 hrest0 hhead hrow hrestq hrest
  have h2 := part_cost_le (fun k => k.val < ix.headLen) (ix.row j) (fle_trans (fabs_nonneg _) (hint16 ix.heavy))
  unfold score upper headBound
  grind

/-- The bound from the whole INT8 row is not below the score. -/
theorem score_le_row (ix : Index α D P nb) (s : Query α D P) (j : Nat) {slack : α}
    (rot : dotF D s.q (centred ix j) ≤
      dotF P (rotate ix.W s.q) (rotate ix.W (centred ix j)) + s.tail * ix.tail j + slack)
    (hbase : dotF D s.q ix.mu + slack + dotF P (rotate ix.W s.q) (ix.centre (ix.list j)) ≤ s.base (ix.list j))
    (hqt0 : 0 ≤ s.tail) (htail : ix.tail j ≤ ix.rowTail j)
    (hrow0 : 0 ≤ ix.rowErr j)
    (hrow : normSqF P (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k))
      ≤ ix.rowErr j * ix.rowErr j)
    (hint16 : ∀ k, fabs (rotate ix.W s.q k * ix.step k - s.σ * fOfInt (s.int16 k)) ≤ s.σ / fOfNat 2)
    (hslack : s.σ / fOfNat 2 * (sumFinF P fun k => fabs (fOfInt (ix.row j k))) ≤ s.rowSlack)
    (hrot0 : 0 ≤ s.rotNorm) (hrot : normSqF P (rotate ix.W s.q) ≤ s.rotNorm * s.rotNorm) :
    score ix s j ≤ upper ix s j .row := by
  have h1 := row_bound s.q ix.mu (ix.x j) (rotate ix.W s.q) (rotate ix.W (centred ix j)) (ix.centre (ix.list j)) ix.step
    (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k)) s.int16 (ix.row j)
    rot (fun k => by grind) hint16 hrot0 hrow0 hrot hrow
  have h2 := fmul_le_mul_of_nonneg_left htail hqt0
  unfold score upper rowBound
  grind

/-- What the first codes of the row contribute is not above what the matrix product says. -/
theorem head_le_product (ix : Index α D P nb) (s : Query α D P) (j : Nat) (hheavy : ix.heavy.val < ix.headLen)
    (hcodes0 : 0 ≤ ix.codeNorm)
    (hcodes : (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then fOfInt (ix.row j k) * fOfInt (ix.row j k) else 0)
      ≤ ix.codeNorm * ix.codeNorm)
    (hint80 : 0 ≤ s.int8Err)
    (hint8 : (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k))
      * (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k)) else 0) ≤ s.int8Err * s.int8Err)
    (hslack8 : s.int8Err * ix.codeNorm ≤ s.slack8) :
    (sumFinF P fun k => if k.val < ix.headLen then rotate ix.W s.q k * ix.step k * fOfInt (ix.row j k) else 0) ≤ productPart ix s j := by
  have h1 := query8_rounding ix.headLen ix.heavy hheavy (rotate ix.W s.q) ix.step (fun k => fOfInt (s.int8 k)) (fun k => fOfInt (ix.row j k))
    hint80 hcodes0 hint8 hcodes
  have h2 : fOfInt (sumInt P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then s.int8 k * ix.row j k else 0) =
      sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then fOfInt (s.int8 k) * fOfInt (α := α) (ix.row j k) else 0 := by
    rw [fOfInt_sumInt]
    exact sumFinF_congr P fun k => by split; exact fOfInt_mul _ _; rfl
  unfold productPart
  rw [h2]
  grind

/-- **24.** The bound from the matrix product is not below the score. -/
theorem score_le_product (ix : Index α D P nb) (s : Query α D P) (j : Nat) {slack : α}
    (rot : dotF D s.q (centred ix j) ≤
      dotF P (rotate ix.W s.q) (rotate ix.W (centred ix j)) + s.tail * ix.tail j + slack)
    (hbase : dotF D s.q ix.mu + slack + dotF P (rotate ix.W s.q) (ix.centre (ix.list j)) ≤ s.base (ix.list j))
    (hrow0 : 0 ≤ ix.rowErr j)
    (hrow : normSqF P (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k))
      ≤ ix.rowErr j * ix.rowErr j)
    (hrest0 : 0 ≤ ix.rowRest j)
    (hrest : (sumFinF P fun k => if k.val < ix.headLen then 0 else (rotate ix.W (centred ix j) k - ix.centre (ix.list j) k)
      * (rotate ix.W (centred ix j) k - ix.centre (ix.list j) k)) + ix.tail j * ix.tail j ≤ ix.rowRest j * ix.rowRest j)
    (hheavy : ix.heavy.val < ix.headLen)
    (hcodes0 : 0 ≤ ix.codeNorm)
    (hcodes : (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then fOfInt (ix.row j k) * fOfInt (ix.row j k) else 0)
      ≤ ix.codeNorm * ix.codeNorm)
    (hint80 : 0 ≤ s.int8Err)
    (hint8 : (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k))
      * (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k)) else 0) ≤ s.int8Err * s.int8Err)
    (hslack8 : s.int8Err * ix.codeNorm ≤ s.slack8)
    (hhead0 : 0 ≤ s.headNorm)
    (hhead : (sumFinF P fun k => if k.val < ix.headLen then rotate ix.W s.q k * rotate ix.W s.q k else 0) ≤ s.headNorm * s.headNorm)
    (hrestq0 : 0 ≤ s.restNorm)
    (hrestq : (sumFinF P fun k => if k.val < ix.headLen then 0 else rotate ix.W s.q k * rotate ix.W s.q k) + s.tail * s.tail
      ≤ s.restNorm * s.restNorm) :
    score ix s j ≤ upper ix s j .product := by
  have h1 := row_head_bound_of_codes ix.headLen s.q ix.mu (ix.x j) (rotate ix.W s.q) (rotate ix.W (centred ix j)) (ix.centre (ix.list j))
    ix.step (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k)) (fun k => fOfInt (ix.row j k))
    rot (fun k => by grind) (head_le_product ix s j hheavy hcodes0 hcodes hint80 hint8 hslack8)
    hhead0 hrow0 hrestq0 hrest0 hhead hrow hrestq hrest
  unfold score upper productBound
  grind

/-- **25.** The bound from the whole row, its first part taken from the matrix product, is not below the score. -/
theorem score_le_mixed (ix : Index α D P nb) (s : Query α D P) (j : Nat) {slack : α}
    (rot : dotF D s.q (centred ix j) ≤
      dotF P (rotate ix.W s.q) (rotate ix.W (centred ix j)) + s.tail * ix.tail j + slack)
    (hbase : dotF D s.q ix.mu + slack + dotF P (rotate ix.W s.q) (ix.centre (ix.list j)) ≤ s.base (ix.list j))
    (hqt0 : 0 ≤ s.tail) (htail : ix.tail j ≤ ix.rowTail j)
    (hrow0 : 0 ≤ ix.rowErr j)
    (hrow : normSqF P (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k))
      ≤ ix.rowErr j * ix.rowErr j)
    (hheavy : ix.heavy.val < ix.headLen)
    (hcodes0 : 0 ≤ ix.codeNorm)
    (hcodes : (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then fOfInt (ix.row j k) * fOfInt (ix.row j k) else 0)
      ≤ ix.codeNorm * ix.codeNorm)
    (hint80 : 0 ≤ s.int8Err)
    (hint8 : (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k))
      * (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k)) else 0) ≤ s.int8Err * s.int8Err)
    (hslack8 : s.int8Err * ix.codeNorm ≤ s.slack8)
    (hint16 : ∀ k, fabs (rotate ix.W s.q k * ix.step k - s.σ * fOfInt (s.int16 k)) ≤ s.σ / fOfNat 2)
    (hslack : s.σ / fOfNat 2 * (sumFinF P fun k => fabs (fOfInt (ix.row j k))) ≤ s.rowSlack)
    (hrot0 : 0 ≤ s.rotNorm) (hrot : normSqF P (rotate ix.W s.q) ≤ s.rotNorm * s.rotNorm) :
    score ix s j ≤ upper ix s j .mixed := by
  -- the first codes with the query in 8 bits, the others with the query in 16 bits
  have parts : (sumFinF P fun k => rotate ix.W s.q k * ix.step k * fOfInt (ix.row j k)) =
      (sumFinF P fun k => if k.val < ix.headLen then rotate ix.W s.q k * ix.step k * fOfInt (ix.row j k) else 0)
        + sumFinF P fun k => if ix.headLen ≤ k.val then rotate ix.W s.q k * ix.step k * fOfInt (ix.row j k) else 0 := by
    rw [← sumFinF_add]
    refine sumFinF_congr P fun k => ?_
    by_cases hk : k.val < ix.headLen
    · simp only [hk, Nat.not_le.mpr hk, ↓reduceIte, fadd_zero]
    · simp only [hk, Nat.not_lt.mp hk, ↓reduceIte, fzero_add]
  have first := head_le_product ix s j hheavy hcodes0 hcodes hint80 hint8 hslack8
  have second := query_rounding_part (fun k => ix.headLen ≤ k.val) (rotate ix.W s.q) ix.step s.int16 (ix.row j) hint16
  have cost := part_cost_le (fun k => ix.headLen ≤ k.val) (ix.row j) (fle_trans (fabs_nonneg _) (hint16 ix.heavy))
  have codes : (sumFinF P fun k => rotate ix.W s.q k * ix.step k * fOfInt (ix.row j k)) ≤ productPart ix s j
      + (s.σ * fOfInt (sumInt P fun k => if ix.headLen ≤ k.val then s.int16 k * ix.row j k else 0) + s.rowSlack) := by
    rw [parts]; grind
  have h1 := row_bound_of_codes s.q ix.mu (ix.x j) (rotate ix.W s.q) (rotate ix.W (centred ix j)) (ix.centre (ix.list j)) ix.step
    (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k)) (fun k => fOfInt (ix.row j k))
    rot (fun k => by grind) codes hrot0 hrow0 hrot hrow
  have h2 := fmul_le_mul_of_nonneg_left htail hqt0
  unfold score upper mixedBound
  grind

end CertVec
