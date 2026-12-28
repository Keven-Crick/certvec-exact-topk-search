-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Engine

/-!
# CertVec.Controls (the eleven counterexamples)

Each safeguard is dropped once, with concrete numbers, and a true result is lost. All of them are evaluated by the kernel over the
exact rationals `Q`. One result is wanted from two items. Item `a` is scored first and sets the threshold, then item `b` is tested.
Every theorem first checks that its numbers fit together, and ends with the same three facts:

1. without the safeguard the scan returns the wrong item,
2. with it the scan returns the right one,
3. which item is the right one, by definition (`topk`).

Scan, threshold and final comparison are those of the package (`run`, `theta`, `best`), and so are averages, tables and rotation.
Vectors are centred already (`mu = 0`), and the unit of the scan is 1 unless stated otherwise.
-/

namespace CertVec

open FeatureSplit IVFPQCert

/-- Comparison of two rationals by cross multiplication. -/
instance instDecidableLEQ : DecidableLE Q := fun x y =>
  Quot.recOnSubsingleton (motive := fun x => Decidable (LE.le (α := Q) x y)) x fun a =>
    Quot.recOnSubsingleton (motive := fun y => Decidable (LE.le (α := Q) (Quot.mk qEq a) y)) y fun b =>
      inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))

/-- The rational number `n / (d + 1)`; `num n` is the integer `n`. -/
def num (n : Int) (d : Nat := 0) : Q := Q.mk n (d + 1) (Nat.succ_pos d)

/-- A vector from its entries. -/
def vec {D : Nat} (l : List Int) : Fin D → Q := fun d => num (l.getD d.val 0)

/-- The scan of two items for one result. `s` are the exact scores, `lo` the numbers that the threshold is taken from. Item `a` is
scored; item `b` is tested with the rule `skip` against that threshold and scored if it stays. -/
def answer (s lo : Nat → Q) (a b : Nat) (skip : Q → Bool) : List Nat :=
  match theta 1 lo [a] with
  | none => best 1 s [a, b]
  | some θ => best 1 s (run (fun _ (_ : Unit) θ => skip θ) [.score a, .test b () θ, .score b]).kept

/-- The rule of the tests in real numbers. -/
def below (ub θ : Q) : Bool := decide (ub < θ)

/-! ## The integers of the scan

Four dimensions, all of them kept, `q = (1, 1, 1, 1)`, and one code table per coordinate. The rule is `V < τ` with a `τ` that
statement 15 allows: `δ (τ - 1) < θ - A`. -/

def ones : Fin 4 → Q := vec [1, 1, 1, 1]

/-- Average of two numbers, rounded down. -/
def avgDown (a b : Nat) : Nat := (a + b) / 2

/-- **Averages rounded down.** `x 0 = (1, 0, 0, 0)`, `x 1 = (1, 0, 1, 0)`, table entries equal to the coordinates. The value of item 1
is 0 instead of 4, its score is 2, the threshold 1. -/
theorem averages_down_loses :
    let s : Nat → Q := fun j => dotF 4 ones (if j = 0 then vec [1, 0, 0, 0] else vec [1, 0, 1, 0])
    s 1 = num 1 * fOfNat (Quad.total ⟨1, 0, 1, 0⟩) ∧ num 1 * (fOfNat 1 - 1) < s 0 - 0 ∧
    answer s s 0 1 (fun _ => decide (4 * avgDown (avgDown 1 0) (avgDown 1 0) < 1)) = [0] ∧
    answer s s 0 1 (fun _ => decide (Quad.value8 ⟨1, 0, 1, 0⟩ < 1)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-- **`V <= τ` instead of `V < τ`.** Both items are `(1, 1, 1, 1)` with score 4, item 1 is scored first. The value of item 0 is 4 and
equals `τ`. Item 0 has the smaller id, so it is the answer. -/
theorem tie_skipped_loses :
    let s : Nat → Q := fun _ => dotF 4 ones ones
    s 0 = num 1 * fOfNat (Quad.total ⟨1, 1, 1, 1⟩) ∧ num 1 * (fOfNat 4 - 1) < s 1 - 0 ∧
    answer s s 1 0 (fun _ => decide (Quad.value8 ⟨1, 1, 1, 1⟩ ≤ 4)) = [1] ∧
    answer s s 1 0 (fun _ => decide (Quad.value8 ⟨1, 1, 1, 1⟩ < 4)) = [0] ∧
    topk 1 s 2 = [0] := by decide

/-- **Table entries rounded down.** `x 0 = (5, 0, 0, 0)`, `x 1 = (3/2, 3/2, 3/2, 3/2)`: score 6, but with entries 1 instead of 2 the
value is 4, below the threshold 5. -/
theorem entry_rounded_down_loses :
    let s : Nat → Q := fun j => dotF 4 ones (if j = 0 then vec [5, 0, 0, 0] else fun _ => num 3 1)
    num 3 1 ≤ num 1 * fOfNat 2 ∧ ¬num 3 1 ≤ num 1 * fOfNat 1 ∧ num 1 * (fOfNat 5 - 1) < s 0 - 0 ∧
    answer s s 0 1 (fun _ => decide (Quad.value8 ⟨1, 1, 1, 1⟩ < 5)) = [0] ∧
    answer s s 0 1 (fun _ => decide (Quad.value8 ⟨2, 2, 2, 2⟩ < 5)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-- The values of a code table with a range of more than 252 units: 0 for code 0 and 300 for the others. -/
def wideTable : Fin 16 → Q := fun c => if c.val = 0 then num 0 else num 300

/-- **Entries clipped at the top.** The first coordinate has the table `wideTable`; `x 0 = (260, 0, 0, 0)`, `x 1 = (300, 0, 0, 0)`. If
300 is cut to 253, the value of item 1 is 256, below the threshold 260. Raising the low values to 48 instead gives the entry 252
with the offset 48, and the bound is 300. -/
theorem clipped_at_top_loses :
    let s : Nat → Q := fun j => dotF 4 ones (if j = 0 then vec [260, 0, 0, 0] else vec [300, 0, 0, 0])
    s 1 = wideTable 1 ∧ num 1 * (fOfNat 260 - 1) < s 0 - 0 ∧ num 1 * (fOfNat 212 - 1) < s 0 - num 48 ∧
    clip (num 1) wideTable 0 = num 48 ∧ clip (num 1) wideTable 1 = num 48 + num 1 * fOfNat 252 ∧
    answer s s 0 1 (fun _ => decide (Quad.value8 ⟨min 300 253, 0, 0, 0⟩ < 260)) = [0] ∧
    answer s s 0 1 (fun _ => decide (Quad.value8 ⟨252, 0, 0, 0⟩ < 212)) = [1] ∧
    topk 1 s 2 = [1] := by decide +kernel

/-- **Budget ignored.** No codes, one norm block per coordinate, norms of the query 1. `x 0 = (1, 0, 0, 0)`, `x 1` has 16384 in every
coordinate. With the unit 1 the four norm tables need `4 (16384 + 2) = 65544` and the 16-bit sum of item 1 wraps from 65536 to 0.
With the unit 2 they need `4 (8192 + 2)`, and the sum is 32768. -/
theorem budget_ignored_loses :
    let s : Nat → Q := fun j => dotF 4 ones (if j = 0 then vec [1, 0, 0, 0] else fun _ => num 16384)
    let V : Nat → Nat := fun entry => scanSum (fun _ => 0) (fun _ _ => 0) 1 (fun _ => entry) 0 % 65536
    s 1 = num 1 * num (4 * 16384) ∧ s 1 = num 2 * num (4 * 8192) ∧ ¬4 * (16384 + 2) ≤ 65535 ∧ 4 * (8192 + 2) ≤ 65535 ∧
    num 1 * (fOfNat 1 - 1) < s 0 - 0 ∧ num 2 * (fOfNat 1 - 1) < s 0 - 0 ∧
    answer s s 0 1 (fun _ => decide (V 16384 < 1)) = [0] ∧
    answer s s 0 1 (fun _ => decide (V 8192 < 1)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-! ## The bound in real numbers -/

/-- One kept coordinate of two, and one of one. -/
def keepFirst : Fin 1 → Fin 2 → Q := fun _ => vec [1, 0]
def scale (w : Q) : Fin 1 → Fin 1 → Q := fun _ _ => w

/-- **Tail left out.** The rotation keeps the first of two coordinates. `q = (1, 1)`, `x 0 = (1, 0)`, `x 1 = (0, 2)`. All of `x 1` lies in
the coordinate that is not kept. -/
theorem tail_left_out_loses :
    let q : Fin 2 → Q := vec [1, 1]
    let x : Nat → Fin 2 → Q := fun j => if j = 0 then vec [1, 0] else vec [0, 2]
    let s : Nat → Q := fun j => dotF 2 q (x j)
    let noTail : Q := dotF 1 (rotate keepFirst q) (rotate keepFirst (x 1))
    normSqF 2 (missed keepFirst q) = num 1 * num 1 ∧ normSqF 2 (missed keepFirst (x 1)) = num 2 * num 2 ∧
    answer s s 0 1 (below noTail) = [0] ∧
    answer s s 0 1 (below (noTail + num 1 * num 2)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-- **Gram error left out.** One dimension, `W = 1.0001`, so `E = 0.00020001`, well within what the engine accepts. `q = 1`,
`x 0 = -1.0001`, `x 1 = -1`. The tails are bounded correctly by `E`; only the slack `eta |W q| |W x|` is missing. -/
theorem gram_error_left_out_loses :
    let W := scale (num 10001 9999)
    let E := num 20001 99999999
    let q : Fin 1 → Q := vec [1]
    let x : Nat → Fin 1 → Q := fun j _ => if j = 0 then num (-10001) 9999 else num (-1)
    let s : Nat → Q := fun j => dotF 1 q (x j)
    let noSlack : Q := dotF 1 (rotate W q) (rotate W (x 1)) + E * E
    gramError W 0 0 = E ∧ num 1000 * E < 1 ∧ normSqF 1 (missed W q) = E * E ∧ normSqF 1 (missed W (x 1)) = E * E ∧
    answer s s 0 1 (below noSlack) = [0] ∧
    answer s s 0 1 (below (noSlack + E * num 10001 9999 * num 10001 9999)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-- **Residual norm rounded down.** One dimension, `W = 1`, `q = 1`, list centre 0, no codes. `x 0 = 3/2`, `x 1 = 2`, so the codes leave a
residual of norm 2. The stored edges next to it are 1 and 3. -/
theorem norm_rounded_down_loses :
    let q : Fin 1 → Q := vec [1]
    let x : Nat → Fin 1 → Q := fun j _ => if j = 0 then num 3 1 else num 2
    let s : Nat → Q := fun j => dotF 1 q (x j)
    normSqF 1 (rotate (scale 1) (x 1)) = num 2 * num 2 ∧
    answer s s 0 1 (below (num 1 * num 1)) = [0] ∧
    answer s s 0 1 (below (num 1 * num 3)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-- **Centre of another list.** One dimension, `W = 1`, `q = 1`. Item 0 is 5 in list 0 with centre 0, item 1 is 10 in list 1 with centre 10.
The codes leave nothing of item 1. -/
theorem wrong_centre_loses :
    let q : Fin 1 → Q := vec [1]
    let x : Nat → Fin 1 → Q := fun j _ => if j = 0 then num 5 else num 10
    let centre : Nat → Fin 1 → Q := fun l _ => if l = 0 then num 0 else num 10
    let s : Nat → Q := fun j => dotF 1 q (x j)
    let bound : Nat → Q := fun l => dotF 1 (rotate (scale 1) q) (centre l)
    (∀ k, rotate (scale 1) (x 1) k - centre 1 k = 0) ∧
    answer s s 0 1 (below (bound 0)) = [0] ∧
    answer s s 0 1 (below (bound 1)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-! ## The matrix product -/

/-- **Rounding to 8 bits left out.** Two coordinates, both kept and both in the first part of the row, `W = 1` and steps 1, so the rows
are the vectors. Coordinate 0 is the heavy one. `q = (9/4, 5/4)`, `x 0 = (3, 0)`, `x 1 = (1, 4)`. With the unit 1 the query has 1 in
place of 5/4. The product gives 25/4 for item 1, whose score is 29/4, and the threshold is 27/4. What is missing is `G C`, with
`G = 1/4` for the query and `C = 4` for the rows. -/
theorem int8_rounding_left_out_loses :
    let q : Fin 2 → Q := fun k => if k.val = 0 then num 9 3 else num 5 3
    let row : Nat → Fin 2 → Int := fun j k => (if j = 0 then [3, 0] else [1, 4]).getD k.val 0
    let int8 : Fin 2 → Int := fun _ => 1
    let s : Nat → Q := fun j => dotF 2 q fun k => fOfInt (row j k)
    let noSlack : Q := num 1 * fOfInt (sumInt 2 fun k => if k.val < 2 ∧ k ≠ 0 then int8 k * row 1 k else 0) + q 0 * fOfInt (row 1 0)
    (sumFinF 2 fun k => if k.val < 2 ∧ k ≠ 0 then (q k - num 1 * fOfInt (int8 k)) * (q k - num 1 * fOfInt (int8 k)) else 0)
      = num 1 3 * num 1 3 ∧
    (sumFinF 2 fun k => if k.val < 2 ∧ k ≠ 0 then fOfInt (row 1 k) * fOfInt (row 1 k) else 0) = num 4 * num 4 ∧
    answer s s 0 1 (below noSlack) = [0] ∧
    answer s s 0 1 (below (noSlack + num 1 3 * num 4)) = [1] ∧
    topk 1 s 2 = [1] := by decide

/-! ## The threshold -/

/-- **Threshold from the upper ends.** Exact scores 1 and 2. The FP64 score of item 0 is 3/2 with an error of at most 3/2, so its interval
is `[0, 3]`. The bound of item 1 is its score. -/
theorem theta_from_upper_ends_loses :
    let s : Nat → Q := fun j => if j = 0 then num 1 else num 2
    let lo : Nat → Q := fun _ => num 3 1 - num 3 1
    let hi : Nat → Q := fun _ => num 3 1 + num 3 1
    lo 0 ≤ s 0 ∧ s 0 ≤ hi 0 ∧
    answer s hi 0 1 (below (s 1)) = [0] ∧
    answer s lo 0 1 (below (s 1)) = [1] ∧
    topk 1 s 2 = [1] := by decide

end CertVec
