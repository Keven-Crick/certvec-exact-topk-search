-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Main
import CertVec.Controls

/-!
# CertVec.Example (the hypotheses can be met)

`certvec_exact` has many hypotheses. Here is an index with a query that satisfies all of them at once, so they do not contradict
each other. Five vectors of four dimensions, three kept coordinates, two of them in the first part of the row, a rotation that is not
exact (`W 0 0 = 1.0001`), tails, two lists, two levels with clipped code tables, INT8 rows, the query in 16 and in 8 bits, FP64 scores
with an error, and rounding wherever the engine rounds.

A real scan uses the tests of one way through the index. This one uses all six, so no hypothesis is empty. The packed value drops
item 1, the matrix product item 3, the whole row after the matrix product item 4, and the score interval item 0. Item 2 is returned.
-/

namespace CertVec

open FeatureSplit IVFPQCert

/-- `n / 10000`. -/
def dec (n : Int) : Q := num n 9999

def exIndex : Index Q 4 3 1 where
  N := 5
  x := fun j d => num (([[12, 0, 0, 0], [2, 0, 0, 0], [18, 2, 2, 2], [6, 2, 0, 0], [10, 0, -3, 0]].getD j []).getD d.val 0) 1
  mu := vec [1, 0, 0, 0]
  W := fun i d => if i.val = d.val then (if d.val = 0 then dec 10001 else 1) else 0
  eta := dec 10
  ymax := num 9
  tail := fun j => dec ([2000, 0, 11000, 1000, 2000].getD j 0)
  list := fun j => [0, 1, 0, 1, 0].getD j 0
  centre := fun l k => if l = 0 ∧ k.val = 0 then num 6 else 0
  levels := 2
  quadsAt := fun _ => 1
  book := fun i a c k => if a = 0 ∧ k.val = 0 then num (if i = 0 then (c.val : Int) - 8 else c.val) else 0
  code := fun j i a => if a = 0 then (if i = 0 then [7, 8, 9, 10, 6] else [0, 0, 1, 0, 0]).getD j 0 else 0
  blk := fun _ k => if k.val = 0 then ⟨0, by decide⟩ else ⟨2, by decide⟩
  tailBlk := fun _ => ⟨1, by decide⟩
  resNorm := fun j L b =>
    if b = 0 then dec ((if L = 0 then [5, 0, 10008, 2, 4] else [5, 0, 8, 2, 4]).getD j 0)
    else if b = 1 then dec ([2000, 0, 11000, 1000, 2000].getD j 0)
    else if b = 2 then dec ([0, 0, 14143, 10000, 15000].getD j 0) else 0
  edge := fun _ _ c => num c.val 7
  edgeCode := fun j L b =>
    if b = 0 then (if L = 0 then [1, 0, 9, 1, 1] else [1, 0, 1, 1, 1]).getD j 0
    else if b = 1 then [2, 0, 9, 1, 2].getD j 0 else if b = 2 then [0, 0, 12, 8, 12].getD j 0 else 0
  step := fun _ => dec 1000
  row := fun j k => ([[-10, 0, 0], [0, 0, 0], [20, 10, 10], [20, 10, 0], [-20, 0, -15]].getD j []).getD k.val 0
  headLen := 2
  heavy := ⟨0, by decide⟩
  codeNorm := num 10
  rowErr := fun _ => dec 10
  rowRest := fun j => dec ([2000, 0, 15000, 1000, 16000].getD j 0)
  rowTail := fun j => dec ([2000, 0, 11000, 1000, 2000].getD j 0)

def exQuery : Query Q 4 3 where
  q := fun d => num ([2, 1, 1, 2].getD d.val 0) 1
  k := 1
  norm := dec 16000
  tail := dec 11000
  blockNorm := fun _ b => if b < 3 then dec 11000 else 0
  base := fun l => if l = 0 then dec 71000 else dec 11000
  off := fun L => if L = 0 then dec (-55993) else dec (-31978)
  δ := num 1 19
  codeTable := fun _ a c => if a = 0 then 20 * c.val - 48 else 0
  codeOff := fun i a => if a = 0 then (if i = 0 then dec (-55993) else dec 24015) else 0
  normTable := fun _ b c => if b < 3 then (11 * c.val + 3) / 4 else 0
  normOff := fun _ _ => 0
  tau := fun l L θ => if θ = dec 59990 then (if l = 0 then (if L = 0 then 90 else 42) else (if L = 0 then 210 else 162)) else 0
  int16 := fun k => [10, 5, 5].getD k.val 0
  σ := dec 100
  rowSlack := dec 2000
  rotNorm := dec 13000
  headNorm := dec 12000
  restNorm := dec 13000
  int8 := fun k => [0, 2, 0].getD k.val 0
  w := dec 200
  int8Err := dec 100
  slack8 := dec 1000
  fp64 := fun j => num ([24, 4, 44, 14, 17].getD j 0) 3
  err := dec 10

/-- Item 0 is scored: 6 with an error of at most 0.001, so the threshold becomes 5.999. First come the tests of a single query, then
those of a query in a group. Item 2 passes all of them and is scored, and the threshold rises to 10.999. -/
def exSteps : List (Step Test Q) :=
  [.score 0, .test 1 (.level 0) (dec 59990), .test 2 (.level 0) (dec 59990), .test 2 (.level 1) (dec 59990), .test 2 .head (dec 59990),
    .test 2 .row (dec 59990), .test 2 .product (dec 59990), .test 3 .product (dec 59990), .test 4 .product (dec 59990),
    .test 2 .mixed (dec 59990), .test 4 .mixed (dec 59990), .test 2 .interval (dec 59990), .score 2, .test 0 .interval (dec 109990)]

/-- What the scan does: items 1, 3, 4 and 0 are dropped, in this order. -/
theorem example_run :
    (run (skips exIndex exQuery) exSteps).skipped = [0, 4, 3, 1] ∧ (run (skips exIndex exQuery) exSteps).scored = [2, 0] ∧
      search exIndex exQuery exSteps = [2] := by decide +kernel

/-- The scan uses both ways, so the hypotheses that depend on that are really needed. -/
theorem example_uses_both : ReadsCodes exSteps ∧ UsesProduct exSteps :=
  ⟨⟨1, 0, dec 59990, by simp [exSteps]⟩, ⟨3, dec 59990, Or.inl (by simp [exSteps])⟩⟩

/-- Checks one step of a given scan: a test uses a threshold that `theta` had at that moment or before. -/
def thresholdOk {ι : Type} (skip : Nat → ι → Q → Bool) (k : Nat) (lo : Nat → Q) (steps : List (Step ι Q)) (n : Nat) : Bool :=
  match steps[n]? with
  | some (.test _ _ θ) => (List.range (n + 1)).any fun m =>
      match theta k lo (run skip (steps.take m)).scored with
      | some now => decide (θ ≤ now)
      | none => false
  | _ => true

theorem threshold_of_check {ι : Type} {skip : Nat → ι → Q → Bool} {k : Nat} {lo : Nat → Q} {steps : List (Step ι Q)}
    (h : ∀ n, n < steps.length → thresholdOk skip k lo steps n = true) :
    ∀ before j t θ after, steps = before ++ .test j t θ :: after → ∃ earlier since, before = earlier ++ since ∧
      ∃ now, theta k lo (run skip earlier).scored = some now ∧ θ ≤ now := by
  intro before j t θ after hs
  have h1 := h before.length (by simp [hs])
  have h2 : steps[before.length]? = some (.test j t θ) := by simp [hs]
  simp only [thresholdOk, h2] at h1
  obtain ⟨m, hm, h3⟩ := List.any_eq_true.mp h1
  have hm := List.mem_range.mp hm
  refine ⟨steps.take m, before.drop m, ?_, ?_⟩
  · rw [hs, List.take_append_of_le_length (by omega), List.take_append_drop]
  · cases hn : theta k lo (run skip (steps.take m)).scored with
    | none => simp [hn] at h3
    | some now => exact ⟨now, rfl, by simpa [hn] using h3⟩

/-- Natural numbers in `Q` as fractions, so that the kernel need not count up to 65535. -/
theorem fOfNat_eq_num (n : Nat) : fOfNat n = num n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show fOfNat n + 1 = num (n + 1)
    rw [ih]
    refine Quot.sound ?_
    show ((n : Int) * 1 + 1 * 1) * 1 = ((n : Int) + 1) * 1
    omega

/-- **All hypotheses of `certvec_exact` hold for this index, this query and this scan.** -/
theorem example_exact : search exIndex exQuery exSteps = topk exQuery.k (score exIndex exQuery) exIndex.N := by
  apply certvec_exact exIndex exQuery exSteps
  case tested => intro j t θ h; simp [exSteps] at h; show j < 5; omega
  case atLevel => intro j L θ h; simp [exSteps] at h; show L < 2; omega
  case threshold => exact threshold_of_check (by decide +kernel)
  case htau =>
    intro j L θ h _
    simp [exSteps] at h
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> decide +kernel
  case budget => intro _; rw [fOfNat_eq_num 65535]; decide +kernel
  all_goals first | decide +kernel | (intro _; decide +kernel)

end CertVec
