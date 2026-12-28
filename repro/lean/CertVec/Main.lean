-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Engine

/-!
# CertVec.Main (statements 22 and 26)

`certvec_exact`: from the stored numbers to the returned list. Nothing is assumed about how the index was trained, which lists or
codes were chosen or how good they are. The hypotheses say what each stored or computed number has to satisfy, and what a scan is.

There are two ways through the index. A single query reads the 4-bit codes, a query of a group uses the matrix product. What only one
of them needs is demanded only of scans that use it (`ReadsCodes`, `UsesProduct`), so the theorem holds for each way by itself.
-/

namespace CertVec

open FeatureSplit IVFPQCert

variable {α : Type} [LinOrdField α] {D P nb : Nat}

/-- The scan reads the 4-bit codes. -/
def ReadsCodes {α : Type} (steps : List (Step Test α)) : Prop := ∃ j L θ, Step.test j (.level L) θ ∈ steps

/-- The scan uses the INT8 matrix product. -/
def UsesProduct {α : Type} (steps : List (Step Test α)) : Prop :=
  ∃ j θ, Step.test j .product θ ∈ steps ∨ Step.test j .mixed θ ∈ steps

/-- **22 and 26.** The search returns exactly the `k` best items: the same ids in the same order as sorting all `N` exact scores, ties
included. The tests may be those of a single query, those of a query in a group, or a mixture. -/
theorem certvec_exact [DecidableLE α] (ix : Index α D P nb) (s : Query α D P) (steps : List (Step Test α))
    -- The rotation. `eta` bounds the Frobenius norm of `W Wᵀ - 1`; the engine demands `eta < 1/1000`, `1/101` is enough here.
    (heta : 0 ≤ ix.eta) (heta1 : fOfNat 101 * ix.eta ≤ 1)
    (hE : (sumFinF P fun i => sumFinF P fun j => gramError ix.W i j * gramError ix.W i j) ≤ ix.eta * ix.eta)
    -- Bounds of the norms of the query and of all `x j - mu`.
    (hqn0 : 0 ≤ s.norm) (hqn : normSqF D s.q ≤ s.norm * s.norm)
    (hyn0 : 0 ≤ ix.ymax) (hyn : ∀ j, j < ix.N → normSqF D (centred ix j) ≤ ix.ymax * ix.ymax)
    -- The tails are made from the norms before and after the rotation.
    (hqt0 : 0 ≤ s.tail) (hqt : normSqF D s.q - (1 - ix.eta) * normSqF P (rotate ix.W s.q) ≤ s.tail * s.tail)
    (hyt0 : ∀ j, j < ix.N → 0 ≤ ix.tail j)
    (hyt : ∀ j, j < ix.N →
      normSqF D (centred ix j) - (1 - ix.eta) * normSqF P (rotate ix.W (centred ix j)) ≤ ix.tail j * ix.tail j)
    -- What every bound has without a code: mean, Gram error and the centre of the list that holds the item.
    (hbase : ∀ j, j < ix.N → dotF D s.q ix.mu + fOfNat 101 / fOfNat 100 * ix.eta * s.norm * ix.ymax
      + dotF P (rotate ix.W s.q) (ix.centre (ix.list j)) ≤ s.base (ix.list j))
    -- Norms of the query and of what the codes leave, block by block; one block also holds the tail. Edges are rounded up.
    (hnq0 : ReadsCodes steps → ∀ L, L < ix.levels → ∀ b, b < 4 * nb → 0 ≤ s.blockNorm L b)
    (hnq : ReadsCodes steps → ∀ L, L < ix.levels → ∀ b : Fin (4 * nb),
      (sumFinF P fun k => if ix.blk L k = b then rotate ix.W s.q k * rotate ix.W s.q k else 0)
        + (if b = ix.tailBlk L then s.tail * s.tail else 0) ≤ s.blockNorm L b.val * s.blockNorm L b.val)
    (hnx0 : ∀ j, j < ix.N → ∀ L, L < ix.levels → ∀ b, b < 4 * nb → 0 ≤ ix.resNorm j L b)
    (hnx : ∀ j, j < ix.N → ∀ L, L < ix.levels → ∀ b : Fin (4 * nb),
      (sumFinF P fun k => if ix.blk L k = b then residual ix j (L + 1) k * residual ix j (L + 1) k else 0)
        + (if b = ix.tailBlk L then ix.tail j * ix.tail j else 0) ≤ ix.resNorm j L b.val * ix.resNorm j L b.val)
    (hedge : ∀ j, j < ix.N → ∀ L, L < ix.levels → ∀ b, b < 4 * nb → ix.resNorm j L b ≤ ix.edge L b (ix.edgeCode j L b))
    -- Tables. Entries are rounded up and at most one unit above the range of the table; code tables are clipped before.
    (hδ : ReadsCodes steps → 0 < s.δ)
    (hcode : ReadsCodes steps → ∀ i, i < ix.levels → ∀ a, a < 4 * ix.quadsAt i → ∀ c,
      clip s.δ (codeValue ix s i a) c ≤ s.codeOff i a + s.δ * fOfNat (s.codeTable i a c))
    (hcodeR : ReadsCodes steps → ∀ i, i < ix.levels → ∀ a, a < 4 * ix.quadsAt i → ∀ c,
      fOfNat (s.codeTable i a c) ≤ rangeOf (clip s.δ (codeValue ix s i a)) / s.δ + 1)
    (hnorm : ReadsCodes steps → ∀ i, i < ix.levels → ∀ b, b < 4 * nb → ∀ c,
      normValue ix s i b c ≤ s.normOff i b + s.δ * fOfNat (s.normTable i b c))
    (hnormR : ReadsCodes steps → ∀ i, i < ix.levels → ∀ b, b < 4 * nb → ∀ c,
      fOfNat (s.normTable i b c) ≤ rangeOf (normValue ix s i b) / s.δ + 1)
    (hoff : ReadsCodes steps → ∀ L, L < ix.levels →
      (sumTo (L + 1) fun i => sumTo (4 * ix.quadsAt i) (s.codeOff i)) + sumTo (4 * nb) (s.normOff L) ≤ s.off L)
    -- The budget of 16 bits.
    (budget : ReadsCodes steps → ∀ L, L < ix.levels →
      (sumTo ix.levels fun i => sumTo (4 * ix.quadsAt i) fun a => fmin (rangeOf (codeValue ix s i a) / s.δ) (fOfNat 252) + fOfNat 2)
        + (sumTo (4 * nb) fun b => rangeOf (normValue ix s L b) / s.δ + fOfNat 2) ≤ fOfNat 65535)
    -- The INT8 rows and the query in 16-bit integers.
    (hrow0 : ∀ j, j < ix.N → 0 ≤ ix.rowErr j)
    (hrow : ∀ j, j < ix.N →
      normSqF P (fun k => rotate ix.W (centred ix j) k - ix.centre (ix.list j) k - ix.step k * fOfInt (ix.row j k))
        ≤ ix.rowErr j * ix.rowErr j)
    (hrest0 : ∀ j, j < ix.N → 0 ≤ ix.rowRest j)
    (hrest : ∀ j, j < ix.N →
      (sumFinF P fun k => if k.val < ix.headLen then 0 else (rotate ix.W (centred ix j) k - ix.centre (ix.list j) k)
        * (rotate ix.W (centred ix j) k - ix.centre (ix.list j) k)) + ix.tail j * ix.tail j ≤ ix.rowRest j * ix.rowRest j)
    (htail : ∀ j, j < ix.N → ix.tail j ≤ ix.rowTail j)
    (hint16 : ∀ k, fabs (rotate ix.W s.q k * ix.step k - s.σ * fOfInt (s.int16 k)) ≤ s.σ / fOfNat 2)
    (hslack : ∀ j, j < ix.N → s.σ / fOfNat 2 * (sumFinF P fun k => fabs (fOfInt (ix.row j k))) ≤ s.rowSlack)
    (hrot0 : 0 ≤ s.rotNorm) (hrot : normSqF P (rotate ix.W s.q) ≤ s.rotNorm * s.rotNorm)
    (hhead0 : 0 ≤ s.headNorm)
    (hhead : (sumFinF P fun k => if k.val < ix.headLen then rotate ix.W s.q k * rotate ix.W s.q k else 0) ≤ s.headNorm * s.headNorm)
    (hrestq0 : 0 ≤ s.restNorm)
    (hrestq : (sumFinF P fun k => if k.val < ix.headLen then 0 else rotate ix.W s.q k * rotate ix.W s.q k) + s.tail * s.tail
      ≤ s.restNorm * s.restNorm)
    -- The matrix product, with the query in 8-bit integers. The heavy coordinate belongs to the first part and stays exact.
    (hheavy : ix.heavy.val < ix.headLen)
    (hcodes0 : 0 ≤ ix.codeNorm)
    (hcodes : ∀ j, j < ix.N →
      (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then fOfInt (ix.row j k) * fOfInt (ix.row j k) else 0)
        ≤ ix.codeNorm * ix.codeNorm)
    (hint80 : UsesProduct steps → 0 ≤ s.int8Err)
    (hint8 : UsesProduct steps →
      (sumFinF P fun k => if k.val < ix.headLen ∧ k ≠ ix.heavy then (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k))
        * (rotate ix.W s.q k * ix.step k - s.w * fOfInt (s.int8 k)) else 0) ≤ s.int8Err * s.int8Err)
    (hslack8 : UsesProduct steps → s.int8Err * ix.codeNorm ≤ s.slack8)
    -- The FP64 scores with their error.
    (hfp : ∀ j, j < ix.N → fabs (s.fp64 j - score ix s j) ≤ s.err)
    -- The scan: any list of tests and scorings. Only items are tested and scored, and only at levels that exist.
    (tested : ∀ j t θ, .test j t θ ∈ steps → j < ix.N)
    (atLevel : ∀ j L θ, .test j (.level L) θ ∈ steps → L < ix.levels)
    (items : ∀ j ∈ (run (skips ix s) steps).scored, j < ix.N)
    -- No item is scored twice, and in the end every item was scored or skipped.
    (once : (run (skips ix s) steps).scored.Nodup)
    (complete : ∀ j, j < ix.N → j ∈ (run (skips ix s) steps).scored ∨ j ∈ (run (skips ix s) steps).skipped)
    -- The threshold of a test was read at that moment or at any earlier one: it is at most the `k`-th largest lower end then.
    (threshold : ∀ before j t θ after, steps = before ++ .test j t θ :: after → ∃ earlier since, before = earlier ++ since ∧
      ∃ now, theta s.k (fun a => s.fp64 a - s.err) (run (skips ix s) earlier).scored = some now ∧ θ ≤ now)
    -- Its integer form, where it is used and not 0.
    (htau : ∀ j L θ, .test j (.level L) θ ∈ steps → 0 < s.tau (ix.list j) L θ →
      s.δ * (fOfNat (s.tau (ix.list j) L θ) - 1) < θ - (s.base (ix.list j) + s.off L)) :
    search ix s steps = topk s.k (score ix s) ix.N := by
  have rot : ∀ j, j < ix.N → dotF D s.q (centred ix j) ≤ dotF P (rotate ix.W s.q) (rotate ix.W (centred ix j)) + s.tail * ix.tail j
      + fOfNat 101 / fOfNat 100 * ix.eta * s.norm * ix.ymax := fun j hj =>
    rotation_bound_stored ix.W s.q (centred ix j) heta heta1 hE hqt0 (hyt0 j hj) hqn0 hyn0
      (fle_trans (tail_normSq_le ix.W s.q heta hE) hqt) (fle_trans (tail_normSq_le ix.W (centred ix j) heta hE) (hyt j hj)) hqn (hyn j hj)
  have interval : ∀ j, j < ix.N → s.fp64 j - s.err ≤ score ix s j ∧ score ix s j ≤ s.fp64 j + s.err := fun j hj => by
    have h := hfp j hj
    have h1 := fle_trans (fle_fabs _) h
    have h2 := fle_trans (fneg_le_fabs _) h
    constructor <;> grind
  -- every test compares with an upper bound of the score
  have bound : ∀ j t θ, .test j t θ ∈ steps → score ix s j ≤ upper ix s j t := fun j t θ hmem => by
    have hj := tested j t θ hmem
    cases t with
    | level L =>
      have hL := atLevel j L θ hmem
      have reads : ReadsCodes steps := ⟨j, L, θ, hmem⟩
      exact score_le_level ix s j L hL (rot j hj) (hbase j hj) (hnq0 reads L hL) (hnq reads L hL) (hnx0 j hj L hL) (hnx j hj L hL)
        (hedge j hj L hL) (hδ reads) (hcode reads) (hcodeR reads) (hnorm reads) (hnormR reads) (hoff reads L hL) (budget reads)
    | head =>
      exact score_le_head ix s j (rot j hj) (hbase j hj) (hrow0 j hj) (hrow j hj) (hrest0 j hj) (hrest j hj) hint16 (hslack j hj)
        hhead0 hhead hrestq0 hrestq
    | row =>
      exact score_le_row ix s j (rot j hj) (hbase j hj) hqt0 (htail j hj) (hrow0 j hj) (hrow j hj) hint16 (hslack j hj) hrot0 hrot
    | product =>
      have uses : UsesProduct steps := ⟨j, θ, Or.inl hmem⟩
      exact score_le_product ix s j (rot j hj) (hbase j hj) (hrow0 j hj) (hrow j hj) (hrest0 j hj) (hrest j hj) hheavy hcodes0
        (hcodes j hj) (hint80 uses) (hint8 uses) (hslack8 uses) hhead0 hhead hrestq0 hrestq
    | mixed =>
      have uses : UsesProduct steps := ⟨j, θ, Or.inr hmem⟩
      exact score_le_mixed ix s j (rot j hj) (hbase j hj) hqt0 (htail j hj) (hrow0 j hj) (hrow j hj) hheavy hcodes0 (hcodes j hj)
        (hint80 uses) (hint8 uses) (hslack8 uses) hint16 (hslack j hj) hrot0 hrot
    | interval => exact (interval j hj).2
  -- and drops an item only if that bound is strictly below the threshold
  have strict : ∀ j t θ, .test j t θ ∈ steps → skips ix s j t θ = true → upper ix s j t < θ := fun j t θ hmem hskip => by
    cases t with
    | level L =>
      have hV := of_decide_eq_true hskip
      exact skip_sound (fle_refl _) (hδ ⟨j, L, θ, hmem⟩) (htau j L θ hmem (Nat.lt_of_le_of_lt (Nat.zero_le _) hV)) hV
    | head => exact of_decide_eq_true hskip
    | row => exact of_decide_eq_true hskip
    | product => exact of_decide_eq_true hskip
    | mixed => exact of_decide_eq_true hskip
    | interval => exact of_decide_eq_true hskip
  -- an older threshold is still reached by `k` different scored items
  have valid : ∀ before j t θ after, steps = before ++ .test j t θ :: after →
      ∃ w : List Nat, w.Nodup ∧ w.length = s.k ∧ ∀ a ∈ w, a ∈ (run (skips ix s) before).scored ∧ θ ≤ s.fp64 a - s.err := by
    intro before j t θ after hs
    obtain ⟨earlier, since, hb, now, hnow, hθ⟩ := threshold before j t θ after hs
    obtain ⟨new, hnew⟩ := scored_before (skips ix s) earlier since
    obtain ⟨later, hlater, hmono⟩ := theta_mono hnow new
    obtain ⟨rest, hrest⟩ := scored_before (skips ix s) before (.test j t θ :: after)
    have hnodup : (run (skips ix s) before).scored.Nodup := by
      rw [hs, hrest] at once
      exact (List.nodup_append.mp once).2.1
    rw [← hnew, ← hb] at hlater
    exact theta_witnesses hlater (fle_trans hθ hmono) hnodup
  have exact_scan := scan_exact (score ix s) (fun j => s.fp64 j - s.err) (upper ix s) (skips ix s) steps bound strict
    (fun j hj => (interval j hj).1) valid once items complete
  exact (finish_exact s.k (once.filter _) fun j hj => interval j (items j (mem_kept.mp hj).1)).trans exact_scan.2

end CertVec
