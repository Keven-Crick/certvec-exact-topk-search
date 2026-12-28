-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import Init
import IVFPQCert.GeometryAndRaBitQBounds

/-!
# CertVec.Arith

Tools for the rest of the package. The ordered field is `FeatureSplit.LinOrdField`, vectors, sums and Cauchy-Schwarz are
those of `IVFPQCert`; both files are copied unchanged. Added here:

* the instances that let `grind` do ring and linear arithmetic over every `LinOrdField`,
* sums over the first `n` natural numbers, with values in the field (`sumTo`) or in `Nat` (`sumNat`),
* Cauchy-Schwarz in the form used by the engine: norms enter as numbers `a >= 0` with `|v|^2 <= a^2`.
-/

namespace CertVec

open FeatureSplit IVFPQCert

variable {α : Type} [LinOrdField α]

/-! ## `grind` for ordered fields -/

/-- Powers, needed only because `grind` wants every ring to have them. -/
def fpow (a : α) : Nat → α
  | 0 => 1
  | n + 1 => fpow a n * a

instance instGrindCommRing : Lean.Grind.CommRing α where
  natCast := ⟨fOfNat⟩
  ofNat := fun n => match n with
    | 0 => ⟨LinOrdField.zero⟩
    | 1 => ⟨LinOrdField.one⟩
    | n + 2 => ⟨fOfNat (n + 2)⟩
  nsmul := ⟨fun n a => fOfNat n * a⟩
  npow := ⟨fpow⟩
  intCast := ⟨fOfInt⟩
  zsmul := ⟨fun z a => fOfInt z * a⟩
  add_zero := fadd_zero
  add_comm := fadd_comm
  add_assoc := fadd_assoc
  mul_assoc := fmul_assoc
  mul_one := fmul_one
  one_mul := fone_mul
  left_distrib := fleft_distrib
  right_distrib := fright_distrib
  zero_mul := fzero_mul
  mul_zero := fmul_zero
  mul_comm := fmul_comm
  pow_zero := fun _ => rfl
  pow_succ := fun _ _ => rfl
  ofNat_succ := fun n => match n with
    | 0 => (fzero_add (1 : α)).symm
    | 1 => congrArg (· + (1 : α)) (fzero_add (1 : α))
    | _ + 2 => rfl
  ofNat_eq_natCast := fun n => match n with
    | 0 => rfl
    | 1 => (fzero_add (1 : α)).symm
    | _ + 2 => rfl
  nsmul_eq_natCast_mul := fun _ _ => rfl
  neg_add_cancel := fneg_add_cancel
  sub_eq_add_neg := fsub_eq_add_neg
  neg_zsmul := fun i a => by
    show fOfInt (-i) * a = -(fOfInt i * a)
    rw [fOfInt_neg, fneg_mul]
  zsmul_natCast_eq_nsmul := fun _ _ => rfl
  intCast_ofNat := fun n => match n with
    | 0 => rfl
    | 1 => fzero_add (1 : α)
    | _ + 2 => rfl
  intCast_neg := fOfInt_neg

instance instGrindLinearOrder : Std.IsLinearOrder α where
  le_refl := fle_refl
  le_trans := fun _ _ _ => fle_trans
  le_antisymm := fun _ _ => fle_antisymm
  le_total := fle_total

instance instGrindOrderLT : Std.LawfulOrderLT α where
  lt_iff := flt_iff

instance instGrindOrderedRing : Lean.Grind.OrderedRing α where
  add_le_left_iff := fun c => ⟨fun h => fadd_le_add_right h c, fun h => by
    have := fadd_le_add_right h (-c)
    rwa [fadd_assoc, fadd_assoc, fadd_neg_cancel, fadd_zero, fadd_zero] at this⟩
  zero_lt_one := fzero_lt_one
  mul_lt_mul_of_pos_left := fmul_lt_mul_of_pos_left
  mul_lt_mul_of_pos_right := fmul_lt_mul_of_pos_right

/-! ## Natural numbers in the field -/

theorem fOfNat_two : fOfNat (α := α) 2 = 1 + 1 := by
  rw [fOfNat_add 1 1, fOfNat_one]

theorem fOfNat_le {a b : Nat} (h : a ≤ b) : fOfNat (α := α) a ≤ fOfNat b :=
  fOfInt_le (Int.ofNat_le.mpr h)

theorem fOfNat_lt {a b : Nat} (h : a < b) : fOfNat (α := α) a < fOfNat b :=
  fOfInt_lt (Int.ofNat_lt.mpr h)

theorem lt_of_fOfNat_lt {a b : Nat} (h : fOfNat (α := α) a < fOfNat b) : a < b :=
  Nat.lt_of_not_le fun hle => fnot_lt_of_le (fOfNat_le hle) h

/-! ## Sums -/

/-- `f 0 + ... + f (n - 1)` in the field. -/
def sumTo (n : Nat) (f : Nat → α) : α := sumFinF n fun i => f i.val

/-- `f 0 + ... + f (n - 1)` in `Nat`. -/
def sumNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumNat n f + f n

theorem sumTo_zero (f : Nat → α) : sumTo 0 f = 0 := rfl

theorem sumTo_succ (n : Nat) (f : Nat → α) : sumTo (n + 1) f = sumTo n f + f n := rfl

theorem sumTo_le {n : Nat} {f g : Nat → α} (h : ∀ i, i < n → f i ≤ g i) : sumTo n f ≤ sumTo n g :=
  sumFinF_le_sumFinF n fun i => h i.val i.isLt

theorem sumTo_congr {n : Nat} {f g : Nat → α} (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g :=
  sumFinF_congr n fun i => h i.val i.isLt

theorem sumTo_nonneg {n : Nat} {f : Nat → α} (h : ∀ i, i < n → 0 ≤ f i) : 0 ≤ sumTo n f :=
  sumFinF_nonneg n fun i => h i.val i.isLt

theorem sumTo_add (n : Nat) (f g : Nat → α) : sumTo n (fun i => f i + g i) = sumTo n f + sumTo n g :=
  sumFinF_add n _ _

theorem sumTo_mul_left (n : Nat) (c : α) (f : Nat → α) : sumTo n (fun i => c * f i) = c * sumTo n f :=
  sumFinF_mul_left n c _

/-- One term of a sum of numbers `>= 0` is at most the sum. -/
theorem le_sumTo {n i : Nat} {f : Nat → α} (h : ∀ i, i < n → 0 ≤ f i) (hi : i < n) : f i ≤ sumTo n f := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [sumTo_succ]
    have h0 := h n (Nat.lt_succ_self n)
    have hs : 0 ≤ sumTo n f := sumTo_nonneg fun i hi => h i (by omega)
    by_cases hin : i = n
    · subst hin; grind
    · have := ih (fun i hi => h i (by omega)) (by omega); grind

/-- The first terms of a sum of numbers `>= 0` are at most the sum. -/
theorem sumTo_mono {m n : Nat} {f : Nat → α} (h : ∀ i, i < n → 0 ≤ f i) (hmn : m ≤ n) : sumTo m f ≤ sumTo n f := by
  induction n with
  | zero => rw [Nat.le_zero.mp hmn]; exact fle_refl _
  | succ n ih =>
    by_cases hm : m = n + 1
    · rw [hm]; exact fle_refl _
    · have h1 := ih (fun i hi => h i (by omega)) (by omega)
      have h2 := h n (Nat.lt_succ_self n)
      rw [sumTo_succ]; grind

theorem fOfNat_sumNat (n : Nat) (f : Nat → Nat) : fOfNat (sumNat n f) = sumTo n fun i => fOfNat (α := α) (f i) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumTo_succ, ← ih, ← fOfNat_add]; rfl

/-- Two sums may be exchanged. -/
theorem sumFinF_comm (m n : Nat) (f : Fin m → Fin n → α) :
    sumFinF m (fun i => sumFinF n fun j => f i j) = sumFinF n fun j => sumFinF m fun i => f i j := by
  induction m with
  | zero => exact (sumFinF_zero_fn n).symm
  | succ m ih => rw [sumFinF_succ, ih fun i j => f ⟨i.val, by omega⟩ j, ← sumFinF_add]; rfl

/-- A sum in which only the term `i` is not zero. -/
theorem sumFinF_single (n : Nat) (i : Fin n) (f : Fin n → α) :
    sumFinF n (fun j => if i = j then f j else 0) = f i := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    rw [sumFinF_succ]
    by_cases h : i.val = n
    · have hi : i = ⟨n, by omega⟩ := Fin.ext h
      have hz : sumFinF n (fun j => if i = ⟨j.val, by omega⟩ then f ⟨j.val, by omega⟩ else 0) = 0 := by
        refine (sumFinF_congr n fun j => ?_).trans (sumFinF_zero_fn n)
        have : ¬i = ⟨j.val, by omega⟩ := fun hj => by
          have := congrArg Fin.val hj
          have := j.isLt
          simp only at *
          omega
        simp only [this, ↓reduceIte]
      rw [hz, fzero_add]
      simp only [← hi, ↓reduceIte]
    · have hlast : ¬i = ⟨n, by omega⟩ := fun hi => h (congrArg Fin.val hi)
      have hrest := ih ⟨i.val, by omega⟩ fun j => f ⟨j.val, by omega⟩
      simp only [Fin.ext_iff] at hrest hlast ⊢
      simp only [hlast, ↓reduceIte, fadd_zero]
      exact hrest

/-! ## Cauchy-Schwarz with numbers in place of norms -/

/-- From squares to numbers, without a square root. -/
theorem le_mul_of_sq_le {x A B a b : α} (h : x * x ≤ A * B) (hA : A ≤ a * a) (hB : B ≤ b * b) (hB0 : 0 ≤ B)
    (ha : 0 ≤ a) (hb : 0 ≤ b) : x ≤ a * b := by
  refine fle_of_sq_le_sq (fmul_nonneg ha hb) ?_
  have h1 : A * B ≤ a * a * B := fmul_le_mul_of_nonneg_right hA hB0
  have h2 : a * a * B ≤ a * a * (b * b) := fmul_le_mul_of_nonneg_left hB (fmul_nonneg ha ha)
  grind

/-- `<u, v> <= a b` if `a` and `b` bound the norms. -/
theorem dot_le_mul (d : Nat) {u v : Fin d → α} {a b : α} (hu : normSqF d u ≤ a * a) (hv : normSqF d v ≤ b * b)
    (ha : 0 ≤ a) (hb : 0 ≤ b) : dotF d u v ≤ a * b :=
  le_mul_of_sq_le (cauchy_schwarz_sq d u v) hu hv (normSqF_nonneg d v) ha hb

/-- The same for vectors with one more entry, `s` and `t`. -/
theorem dot_add_le_mul (d : Nat) {u v : Fin d → α} {s t a b : α} (hu : normSqF d u + s * s ≤ a * a)
    (hv : normSqF d v + t * t ≤ b * b) (ha : 0 ≤ a) (hb : 0 ≤ b) : dotF d u v + s * t ≤ a * b := by
  let ext (w : Fin d → α) (r : α) : Fin (d + 1) → α := fun i => if h : i.val < d then w ⟨i.val, h⟩ else r
  have split (w w' : Fin d → α) (r r' : α) : dotF (d + 1) (ext w r) (ext w' r') = dotF d w w' + r * r' := by
    unfold dotF
    rw [sumFinF_succ]
    refine RLCore.congrArg₂ (· + ·) (sumFinF_congr d fun i => ?_) ?_
    · simp only [ext, i.isLt, ↓reduceDIte]
    · simp only [ext, Nat.lt_irrefl, ↓reduceDIte]
  rw [← split]
  refine dot_le_mul (d + 1) ?_ ?_ ha hb
  · unfold normSqF; rw [split]; exact hu
  · unfold normSqF; rw [split]; exact hv

end CertVec
