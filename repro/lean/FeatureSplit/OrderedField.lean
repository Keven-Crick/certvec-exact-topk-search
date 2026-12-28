-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import Init

/-!
# FeatureSplit.OrderedField

Self-contained pure-`Init` Lean 4.37.0 linearly ordered field abstraction (`LinOrdField`),
ring/order/max/min/positive-part/absolute-value algebra, exact rational embedding `fOfRat`
into every linearly ordered field, and a concrete exact rational instance `LinOrdField Q`
built via `Quot` over cross-multiplied integer pairs (`Int × {d : Nat // 0 < d}`).

Zero Mathlib, zero `simp`, zero `sorry`, zero custom axioms.
-/

namespace FeatureSplit

/-- Minimal linearly ordered field with a total `fmax` operation.
Every theorem proved over `[LinOrdField α]` holds simultaneously over `ℝ`, `ℚ`,
and the concrete quotient rational type `Q` below. -/
class LinOrdField (α : Type) where
  zero : α
  one : α
  add : α → α → α
  neg : α → α
  mul : α → α → α
  inv : α → α
  le : α → α → Prop
  lt : α → α → Prop
  fmax : α → α → α
  add_assoc : ∀ (a b c : α), add (add a b) c = add a (add b c)
  add_comm : ∀ (a b : α), add a b = add b a
  zero_add : ∀ (a : α), add zero a = a
  add_neg_cancel : ∀ (a : α), add a (neg a) = zero
  mul_assoc : ∀ (a b c : α), mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ (a b : α), mul a b = mul b a
  one_mul : ∀ (a : α), mul one a = a
  left_distrib : ∀ (a b c : α), mul a (add b c) = add (mul a b) (mul a c)
  zero_lt_one : lt zero one
  mul_inv_cancel : ∀ (a : α), a ≠ zero → mul a (inv a) = one
  le_refl : ∀ (a : α), le a a
  le_trans : ∀ (a b c : α), le a b → le b c → le a c
  le_antisymm : ∀ (a b : α), le a b → le b a → a = b
  le_total : ∀ (a b : α), le a b ∨ le b a
  lt_iff_le_not_le : ∀ (a b : α), lt a b ↔ (le a b ∧ ¬ le b a)
  add_le_add_left : ∀ (a b c : α), le a b → le (add c a) (add c b)
  mul_nonneg : ∀ (a b : α), le zero a → le zero b → le zero (mul a b)
  le_fmax_left : ∀ (a b : α), le a (fmax a b)
  le_fmax_right : ∀ (a b : α), le b (fmax a b)
  fmax_le : ∀ (a b c : α), le a c → le b c → le (fmax a b) c

instance instAddLinOrdField {α : Type} [LinOrdField α] : Add α := ⟨LinOrdField.add⟩
instance instNegLinOrdField {α : Type} [LinOrdField α] : Neg α := ⟨LinOrdField.neg⟩
instance instSubLinOrdField {α : Type} [LinOrdField α] : Sub α :=
  ⟨fun a b => LinOrdField.add a (LinOrdField.neg b)⟩
instance instMulLinOrdField {α : Type} [LinOrdField α] : Mul α := ⟨LinOrdField.mul⟩
instance instDivLinOrdField {α : Type} [LinOrdField α] : Div α :=
  ⟨fun a b => LinOrdField.mul a (LinOrdField.inv b)⟩
instance instLELinOrdField {α : Type} [LinOrdField α] : LE α := ⟨LinOrdField.le⟩
instance instLTLinOrdField {α : Type} [LinOrdField α] : LT α := ⟨LinOrdField.lt⟩
instance instOfNat0LinOrdField {α : Type} [LinOrdField α] : OfNat α 0 := ⟨LinOrdField.zero⟩
instance instOfNat1LinOrdField {α : Type} [LinOrdField α] : OfNat α 1 := ⟨LinOrdField.one⟩

section FieldAlgebra

variable {α : Type} [LinOrdField α]

/-! ## 1. Ring and Field Identities -/

theorem fadd_assoc (a b c : α) : (a + b) + c = a + (b + c) := LinOrdField.add_assoc a b c
theorem fadd_comm (a b : α) : a + b = b + a := LinOrdField.add_comm a b
theorem fzero_add (a : α) : (0 : α) + a = a := LinOrdField.zero_add a
theorem fadd_neg_cancel (a : α) : a + (-a) = (0 : α) := LinOrdField.add_neg_cancel a
theorem fmul_assoc (a b c : α) : (a * b) * c = a * (b * c) := LinOrdField.mul_assoc a b c
theorem fmul_comm (a b : α) : a * b = b * a := LinOrdField.mul_comm a b
theorem fone_mul (a : α) : (1 : α) * a = a := LinOrdField.one_mul a
theorem fleft_distrib (a b c : α) : a * (b + c) = a * b + a * c := LinOrdField.left_distrib a b c
theorem fzero_lt_one : (0 : α) < (1 : α) := LinOrdField.zero_lt_one
theorem fmul_inv_cancel {a : α} (ha : a ≠ (0 : α)) : a * LinOrdField.inv a = (1 : α) :=
  LinOrdField.mul_inv_cancel a ha

theorem fadd_zero (a : α) : a + (0 : α) = a := by
  rw [fadd_comm, fzero_add]

theorem fneg_add_cancel (a : α) : (-a) + a = (0 : α) := by
  rw [fadd_comm, fadd_neg_cancel]

theorem fsub_eq_add_neg (a b : α) : a - b = a + (-b) := rfl

theorem fsub_self (a : α) : a - a = (0 : α) := fadd_neg_cancel a

theorem fadd_sub_cancel (a b : α) : (a + b) - b = a := by
  rw [fsub_eq_add_neg, fadd_assoc, fadd_neg_cancel, fadd_zero]

theorem fsub_add_cancel (a b : α) : (a - b) + b = a := by
  rw [fsub_eq_add_neg, fadd_assoc, fneg_add_cancel, fadd_zero]

theorem fadd_right_comm (a b c : α) : (a + b) + c = (a + c) + b := by
  rw [fadd_assoc, fadd_comm b c, ← fadd_assoc]

theorem fadd_left_comm (a b c : α) : a + (b + c) = b + (a + c) := by
  rw [← fadd_assoc, fadd_comm a b, fadd_assoc]

theorem fadd_right_cancel {a b c : α} (h : a + c = b + c) : a = b := by
  calc
    a = (a + c) - c := (fadd_sub_cancel a c).symm
    _ = (b + c) - c := by rw [h]
    _ = b := fadd_sub_cancel b c

theorem fadd_left_cancel {a b c : α} (h : c + a = c + b) : a = b := by
  rw [fadd_comm c a, fadd_comm c b] at h
  exact fadd_right_cancel h

theorem fneg_eq_of_add_eq_zero {a b : α} (h : a + b = (0 : α)) : -a = b := by
  have h1 : a + (-a) = a + b := by rw [fadd_neg_cancel, h]
  exact fadd_left_cancel h1

theorem fneg_zero : -(0 : α) = (0 : α) :=
  fneg_eq_of_add_eq_zero (fzero_add (0 : α))

theorem fneg_neg (a : α) : -(-a) = a :=
  fneg_eq_of_add_eq_zero (fneg_add_cancel a)

theorem fneg_add (a b : α) : -(a + b) = (-a) + (-b) := by
  apply fneg_eq_of_add_eq_zero
  calc
    (a + b) + ((-a) + (-b)) = (a + (-a)) + (b + (-b)) := by
      rw [fadd_assoc, fadd_left_comm b (-a) (-b), ← fadd_assoc]
    _ = (0 : α) + (0 : α) := by rw [fadd_neg_cancel, fadd_neg_cancel]
    _ = (0 : α) := fzero_add (0 : α)

theorem fneg_sub (a b : α) : -(a - b) = b - a := by
  rw [fsub_eq_add_neg, fneg_add, fneg_neg, fadd_comm, ← fsub_eq_add_neg]

theorem fsub_zero (a : α) : a - (0 : α) = a := by
  rw [fsub_eq_add_neg, fneg_zero, fadd_zero]

theorem fzero_sub (a : α) : (0 : α) - a = -a := by
  rw [fsub_eq_add_neg, fzero_add]

theorem fmul_one (a : α) : a * (1 : α) = a := by
  rw [fmul_comm, fone_mul]

theorem fright_distrib (a b c : α) : (a + b) * c = a * c + b * c := by
  rw [fmul_comm, fleft_distrib, fmul_comm c a, fmul_comm c b]

theorem fmul_right_comm (a b c : α) : (a * b) * c = (a * c) * b := by
  rw [fmul_assoc, fmul_comm b c, ← fmul_assoc]

theorem fmul_left_comm (a b c : α) : a * (b * c) = b * (a * c) := by
  rw [← fmul_assoc, fmul_comm a b, fmul_assoc]

theorem fmul_zero (a : α) : a * (0 : α) = (0 : α) := by
  have h : a * (0 : α) + a * (0 : α) = a * (0 : α) + (0 : α) := by
    rw [← fleft_distrib, fadd_zero, fadd_zero]
  exact fadd_left_cancel h

theorem fzero_mul (a : α) : (0 : α) * a = (0 : α) := by
  rw [fmul_comm, fmul_zero]

theorem fmul_neg (a b : α) : a * (-b) = -(a * b) := by
  symm
  apply fneg_eq_of_add_eq_zero
  rw [← fleft_distrib, fadd_neg_cancel, fmul_zero]

theorem fneg_mul (a b : α) : (-a) * b = -(a * b) := by
  rw [fmul_comm, fmul_neg, fmul_comm]

theorem fneg_mul_neg (a b : α) : (-a) * (-b) = a * b := by
  rw [fneg_mul, fmul_neg, fneg_neg]

theorem fmul_sub (a b c : α) : a * (b - c) = a * b - a * c := by
  rw [fsub_eq_add_neg, fleft_distrib, fmul_neg, ← fsub_eq_add_neg]

theorem fsub_mul (a b c : α) : (a - b) * c = a * c - b * c := by
  rw [fsub_eq_add_neg, fright_distrib, fneg_mul, ← fsub_eq_add_neg]

theorem fdiv_eq_mul_inv (a b : α) : a / b = a * LinOrdField.inv b := rfl

theorem finv_mul_cancel {a : α} (ha : a ≠ (0 : α)) : LinOrdField.inv a * a = (1 : α) := by
  rw [fmul_comm, fmul_inv_cancel ha]

theorem fdiv_mul_cancel (a : α) {b : α} (hb : b ≠ (0 : α)) : (a / b) * b = a := by
  rw [fdiv_eq_mul_inv, fmul_assoc, finv_mul_cancel hb, fmul_one]

theorem fmul_div_cancel (a : α) {b : α} (hb : b ≠ (0 : α)) : (a * b) / b = a := by
  rw [fdiv_eq_mul_inv, fmul_assoc, fmul_inv_cancel hb, fmul_one]

theorem fdiv_self {a : α} (ha : a ≠ (0 : α)) : a / a = (1 : α) :=
  fmul_inv_cancel ha

theorem fzero_div (a : α) : (0 : α) / a = (0 : α) := fzero_mul (LinOrdField.inv a)

theorem fadd_div (a b c : α) : (a + b) / c = a / c + b / c :=
  fright_distrib a b (LinOrdField.inv c)

theorem fsub_div (a b c : α) : (a - b) / c = a / c - b / c :=
  fsub_mul a b (LinOrdField.inv c)

theorem fmul_div_assoc (a b c : α) : a * (b / c) = (a * b) / c :=
  (fmul_assoc a b (LinOrdField.inv c)).symm

theorem fneg_div (a b : α) : (-a) / b = -(a / b) :=
  fneg_mul a (LinOrdField.inv b)

theorem fmul_right_cancel {a b c : α} (hc : c ≠ (0 : α)) (h : a * c = b * c) : a = b := by
  calc
    a = (a * c) / c := (fmul_div_cancel a hc).symm
    _ = (b * c) / c := by rw [h]
    _ = b := fmul_div_cancel b hc

theorem finv_mul {a b : α} (ha : a ≠ (0 : α)) (hb : b ≠ (0 : α)) :
    LinOrdField.inv (a * b) = LinOrdField.inv a * LinOrdField.inv b := by
  have hab : a * b ≠ (0 : α) := by
    intro h0
    have h1 : (1 : α) = (0 : α) := by
      calc
        (1 : α) = (1 : α) * (1 : α) := (fmul_one (1 : α)).symm
        _ = (a * LinOrdField.inv a) * (b * LinOrdField.inv b) := by
          rw [fmul_inv_cancel ha, fmul_inv_cancel hb]
        _ = (a * b) * (LinOrdField.inv a * LinOrdField.inv b) := by
          rw [fmul_assoc, fmul_left_comm (LinOrdField.inv a) b (LinOrdField.inv b), ← fmul_assoc]
        _ = (0 : α) * (LinOrdField.inv a * LinOrdField.inv b) := by rw [h0]
        _ = (0 : α) := fzero_mul _
    have hlt := (LinOrdField.lt_iff_le_not_le (0 : α) (1 : α)).mp fzero_lt_one
    rw [h1] at hlt
    exact hlt.2 (LinOrdField.le_refl (0 : α))
  apply fmul_right_cancel hab
  rw [finv_mul_cancel hab]
  calc
    (1 : α) = (1 : α) * (1 : α) := (fmul_one (1 : α)).symm
    _ = (LinOrdField.inv a * a) * (LinOrdField.inv b * b) := by
      rw [finv_mul_cancel ha, finv_mul_cancel hb]
    _ = (LinOrdField.inv a * LinOrdField.inv b) * (a * b) := by
      rw [fmul_assoc, fmul_left_comm a (LinOrdField.inv b) b, ← fmul_assoc]

theorem fdiv_mul_div (a c : α) {b d : α} (hb : b ≠ (0 : α)) (hd : d ≠ (0 : α)) :
    (a / b) * (c / d) = (a * c) / (b * d) := by
  rw [fdiv_eq_mul_inv, fdiv_eq_mul_inv, fdiv_eq_mul_inv, finv_mul hb hd]
  rw [fmul_assoc, fmul_left_comm (LinOrdField.inv b) c (LinOrdField.inv d), ← fmul_assoc]

/-! ## 2. Linear Order and Monotonicity -/

theorem fle_refl (a : α) : a ≤ a := LinOrdField.le_refl a
theorem fle_trans {a b c : α} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := LinOrdField.le_trans a b c h1 h2
theorem fle_antisymm {a b : α} (h1 : a ≤ b) (h2 : b ≤ a) : a = b := LinOrdField.le_antisymm a b h1 h2
theorem fle_total (a b : α) : a ≤ b ∨ b ≤ a := LinOrdField.le_total a b
theorem flt_iff (a b : α) : a < b ↔ (a ≤ b ∧ ¬ b ≤ a) := LinOrdField.lt_iff_le_not_le a b

theorem fle_of_lt {a b : α} (h : a < b) : a ≤ b := ((flt_iff a b).mp h).1
theorem fnot_le_of_lt {a b : α} (h : a < b) : ¬ b ≤ a := ((flt_iff a b).mp h).2

theorem fnot_lt_of_le {a b : α} (h : a ≤ b) : ¬ b < a := by
  intro hlt
  exact fnot_le_of_lt hlt h

theorem flt_irrefl (a : α) : ¬ a < a :=
  fnot_lt_of_le (fle_refl a)

theorem fne_of_lt {a b : α} (h : a < b) : a ≠ b := by
  intro heq
  rw [heq] at h
  exact flt_irrefl b h

theorem fne_of_gt {a b : α} (h : b < a) : a ≠ b :=
  fun heq => fne_of_lt h heq.symm

theorem flt_of_le_of_lt {a b c : α} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [flt_iff]
  refine ⟨fle_trans h1 (fle_of_lt h2), ?_⟩
  intro hca
  exact fnot_le_of_lt h2 (fle_trans hca h1)

theorem flt_of_lt_of_le {a b c : α} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rw [flt_iff]
  refine ⟨fle_trans (fle_of_lt h1) h2, ?_⟩
  intro hca
  exact fnot_le_of_lt h1 (fle_trans h2 hca)

theorem flt_trans {a b c : α} (h1 : a < b) (h2 : b < c) : a < c :=
  flt_of_lt_of_le h1 (fle_of_lt h2)

theorem fzero_le_one : (0 : α) ≤ (1 : α) := fle_of_lt fzero_lt_one
theorem fone_ne_zero : (1 : α) ≠ (0 : α) := fne_of_gt fzero_lt_one

theorem fdiv_one (a : α) : a / (1 : α) = a := by
  have hinv : LinOrdField.inv (1 : α) = (1 : α) := by
    calc
      LinOrdField.inv (1 : α) = (1 : α) * LinOrdField.inv (1 : α) := (fone_mul _).symm
      _ = (1 : α) := fmul_inv_cancel fone_ne_zero
  rw [fdiv_eq_mul_inv, hinv, fmul_one]

theorem fadd_le_add_left {a b : α} (h : a ≤ b) (c : α) : c + a ≤ c + b :=
  LinOrdField.add_le_add_left a b c h

theorem fadd_le_add_right {a b : α} (h : a ≤ b) (c : α) : a + c ≤ b + c := by
  rw [fadd_comm a c, fadd_comm b c]
  exact fadd_le_add_left h c

theorem fadd_le_add {a b c d : α} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  fle_trans (fadd_le_add_right h1 c) (fadd_le_add_left h2 b)

theorem fadd_lt_add_left {a b : α} (h : a < b) (c : α) : c + a < c + b := by
  rw [flt_iff]
  refine ⟨fadd_le_add_left (fle_of_lt h) c, ?_⟩
  intro hle
  have hba : b ≤ a := by
    have h1 := fadd_le_add_left hle (-c)
    rw [← fadd_assoc, ← fadd_assoc, fneg_add_cancel, fzero_add, fzero_add] at h1
    exact h1
  exact fnot_le_of_lt h hba

theorem fadd_lt_add_right {a b : α} (h : a < b) (c : α) : a + c < b + c := by
  rw [fadd_comm a c, fadd_comm b c]
  exact fadd_lt_add_left h c

theorem fadd_lt_add {a b c d : α} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  flt_trans (fadd_lt_add_right h1 c) (fadd_lt_add_left h2 b)

theorem fsub_le_sub_right {a b : α} (h : a ≤ b) (c : α) : a - c ≤ b - c :=
  fadd_le_add_right h (-c)

theorem fsub_nonneg_of_le {a b : α} (h : a ≤ b) : (0 : α) ≤ b - a := by
  have h1 := fadd_le_add_right h (-a)
  rw [fadd_neg_cancel] at h1
  exact h1

theorem fle_of_sub_nonneg {a b : α} (h : (0 : α) ≤ b - a) : a ≤ b := by
  have h1 := fadd_le_add_right h a
  rw [fzero_add, fsub_add_cancel] at h1
  exact h1

theorem fsub_pos_of_lt {a b : α} (h : a < b) : (0 : α) < b - a := by
  have h1 := fadd_lt_add_right h (-a)
  rw [fadd_neg_cancel] at h1
  exact h1

theorem flt_of_sub_pos {a b : α} (h : (0 : α) < b - a) : a < b := by
  have h1 := fadd_lt_add_right h a
  rw [fzero_add, fsub_add_cancel] at h1
  exact h1

theorem fneg_le_neg {a b : α} (h : a ≤ b) : -b ≤ -a := by
  apply fle_of_sub_nonneg
  rw [fsub_eq_add_neg, fneg_neg, fadd_comm]
  exact fsub_nonneg_of_le h

theorem fneg_nonneg_of_nonpos {a : α} (h : a ≤ (0 : α)) : (0 : α) ≤ -a := by
  have h1 := fneg_le_neg h
  rw [fneg_zero] at h1
  exact h1

theorem fneg_nonpos_of_nonneg {a : α} (h : (0 : α) ≤ a) : -a ≤ (0 : α) := by
  have h1 := fneg_le_neg h
  rw [fneg_zero] at h1
  exact h1

theorem fsub_le_sub {a b c d : α} (h1 : a ≤ b) (h2 : d ≤ c) : a - c ≤ b - d :=
  fadd_le_add h1 (fneg_le_neg h2)

theorem fmul_nonneg {a b : α} (ha : (0 : α) ≤ a) (hb : (0 : α) ≤ b) : (0 : α) ≤ a * b :=
  LinOrdField.mul_nonneg a b ha hb

theorem fmul_pos {a b : α} (ha : (0 : α) < a) (hb : (0 : α) < b) : (0 : α) < a * b := by
  rw [flt_iff]
  refine ⟨fmul_nonneg (fle_of_lt ha) (fle_of_lt hb), ?_⟩
  intro hle
  have h0 : a * b = (0 : α) := fle_antisymm hle (fmul_nonneg (fle_of_lt ha) (fle_of_lt hb))
  have ha0 : a ≠ (0 : α) := fne_of_gt ha
  have hb0 : b ≠ (0 : α) := fne_of_gt hb
  have h10 : (1 : α) = (0 : α) := by
    calc
      (1 : α) = (1 : α) * (1 : α) := (fmul_one (1 : α)).symm
      _ = (a * LinOrdField.inv a) * (b * LinOrdField.inv b) := by
        rw [fmul_inv_cancel ha0, fmul_inv_cancel hb0]
      _ = (a * b) * (LinOrdField.inv a * LinOrdField.inv b) := by
        rw [fmul_assoc, fmul_left_comm (LinOrdField.inv a) b (LinOrdField.inv b), ← fmul_assoc]
      _ = (0 : α) * (LinOrdField.inv a * LinOrdField.inv b) := by rw [h0]
      _ = (0 : α) := fzero_mul _
  have hlt := fzero_lt_one (α := α)
  rw [h10] at hlt
  exact flt_irrefl (0 : α) hlt

theorem fmul_le_mul_of_nonneg_left {a b c : α} (h : a ≤ b) (hc : (0 : α) ≤ c) : c * a ≤ c * b := by
  apply fle_of_sub_nonneg
  rw [← fmul_sub]
  exact fmul_nonneg hc (fsub_nonneg_of_le h)

theorem fmul_le_mul_of_nonneg_right {a b c : α} (h : a ≤ b) (hc : (0 : α) ≤ c) : a * c ≤ b * c := by
  rw [fmul_comm a c, fmul_comm b c]
  exact fmul_le_mul_of_nonneg_left h hc

theorem fmul_lt_mul_of_pos_left {a b c : α} (h : a < b) (hc : (0 : α) < c) : c * a < c * b := by
  apply flt_of_sub_pos
  rw [← fmul_sub]
  exact fmul_pos hc (fsub_pos_of_lt h)

theorem fmul_lt_mul_of_pos_right {a b c : α} (h : a < b) (hc : (0 : α) < c) : a * c < b * c := by
  rw [fmul_comm a c, fmul_comm b c]
  exact fmul_lt_mul_of_pos_left h hc

theorem finv_pos {a : α} (ha : (0 : α) < a) : (0 : α) < LinOrdField.inv a := by
  have ha0 : a ≠ (0 : α) := fne_of_gt ha
  cases fle_total (0 : α) (LinOrdField.inv a) with
  | inl hge =>
    rw [flt_iff]
    refine ⟨hge, ?_⟩
    intro hle
    have h0 : LinOrdField.inv a = (0 : α) := fle_antisymm hle hge
    have h1 : (1 : α) = (0 : α) := by
      calc
        (1 : α) = a * LinOrdField.inv a := (fmul_inv_cancel ha0).symm
        _ = a * (0 : α) := by rw [h0]
        _ = (0 : α) := fmul_zero a
    have hlt := fzero_lt_one (α := α)
    rw [h1] at hlt
    exact flt_irrefl (0 : α) hlt
  | inr hle =>
    have hneg : (0 : α) ≤ -(LinOrdField.inv a) := fneg_nonneg_of_nonpos hle
    have hprod : (0 : α) ≤ a * (-(LinOrdField.inv a)) := fmul_nonneg (fle_of_lt ha) hneg
    rw [fmul_neg, fmul_inv_cancel ha0] at hprod
    have h10 : (1 : α) ≤ (0 : α) := by
      have h2 := fadd_le_add_right hprod (1 : α)
      rw [fzero_add, fneg_add_cancel] at h2
      exact h2
    exact False.elim (fnot_le_of_lt fzero_lt_one h10)

theorem fle_of_mul_le_mul_right {a b c : α} (h : a * c ≤ b * c) (hc : (0 : α) < c) : a ≤ b := by
  have h1 := fmul_le_mul_of_nonneg_right h (fle_of_lt (finv_pos hc))
  have hc0 : c ≠ (0 : α) := fne_of_gt hc
  rw [fmul_assoc, fmul_assoc, fmul_inv_cancel hc0, fmul_one, fmul_one] at h1
  exact h1

theorem fle_of_mul_le_mul_left {a b c : α} (h : c * a ≤ c * b) (hc : (0 : α) < c) : a ≤ b := by
  rw [fmul_comm c a, fmul_comm c b] at h
  exact fle_of_mul_le_mul_right h hc

theorem flt_of_mul_lt_mul_right {a b c : α} (h : a * c < b * c) (hc : (0 : α) < c) : a < b := by
  have h1 := fmul_lt_mul_of_pos_right h (finv_pos hc)
  have hc0 : c ≠ (0 : α) := fne_of_gt hc
  rw [fmul_assoc, fmul_assoc, fmul_inv_cancel hc0, fmul_one, fmul_one] at h1
  exact h1

theorem flt_of_mul_lt_mul_left {a b c : α} (h : c * a < c * b) (hc : (0 : α) < c) : a < b := by
  rw [fmul_comm c a, fmul_comm c b] at h
  exact flt_of_mul_lt_mul_right h hc

theorem fdiv_nonneg {a b : α} (ha : (0 : α) ≤ a) (hb : (0 : α) < b) : (0 : α) ≤ a / b :=
  fmul_nonneg ha (fle_of_lt (finv_pos hb))

theorem fdiv_pos {a b : α} (ha : (0 : α) < a) (hb : (0 : α) < b) : (0 : α) < a / b :=
  fmul_pos ha (finv_pos hb)

theorem fdiv_le_of_le_mul {a b c : α} (hb : (0 : α) < b) (h : a ≤ c * b) : a / b ≤ c := by
  refine fle_of_mul_le_mul_right ?_ hb
  rw [fdiv_mul_cancel a (fne_of_gt hb)]
  exact h

theorem fle_div_of_mul_le {a b c : α} (hb : (0 : α) < b) (h : c * b ≤ a) : c ≤ a / b := by
  refine fle_of_mul_le_mul_right ?_ hb
  rw [fdiv_mul_cancel a (fne_of_gt hb)]
  exact h

theorem fdiv_lt_of_lt_mul {a b c : α} (hb : (0 : α) < b) (h : a < c * b) : a / b < c := by
  refine flt_of_mul_lt_mul_right ?_ hb
  rw [fdiv_mul_cancel a (fne_of_gt hb)]
  exact h

theorem flt_div_of_mul_lt {a b c : α} (hb : (0 : α) < b) (h : c * b < a) : c < a / b := by
  refine flt_of_mul_lt_mul_right ?_ hb
  rw [fdiv_mul_cancel a (fne_of_gt hb)]
  exact h

theorem fdiv_le_div_of_nonneg_right {a b c : α} (h : a ≤ b) (hc : (0 : α) < c) :
    a / c ≤ b / c :=
  fmul_le_mul_of_nonneg_right h (fle_of_lt (finv_pos hc))

theorem fdiv_le_div_of_nonneg_left {a b c : α} (ha : (0 : α) ≤ a) (hb : (0 : α) < b) (hbc : b ≤ c) :
    a / c ≤ a / b := by
  have hc : (0 : α) < c := flt_of_lt_of_le hb hbc
  apply fdiv_le_of_le_mul hc
  have h1 : a ≤ (a / b) * b := by
    rw [fdiv_mul_cancel a (fne_of_gt hb)]
    exact fle_refl a
  exact fle_trans h1 (fmul_le_mul_of_nonneg_left hbc (fdiv_nonneg ha hb))

theorem fsq_nonneg (a : α) : (0 : α) ≤ a * a := by
  cases fle_total (0 : α) a with
  | inl h => exact fmul_nonneg h h
  | inr h =>
    have hn : (0 : α) ≤ -a := fneg_nonneg_of_nonpos h
    have h2 : (0 : α) ≤ (-a) * (-a) := fmul_nonneg hn hn
    rw [fneg_mul_neg] at h2
    exact h2

/-! ## 3. Max, Min, Positive Part, and Absolute Value -/

def fmax (a b : α) : α := LinOrdField.fmax a b
def fmin (a b : α) : α := -(fmax (-a) (-b))
def posPart (a : α) : α := fmax a (0 : α)
def fabs (a : α) : α := fmax a (-a)

theorem fle_fmax_left (a b : α) : a ≤ fmax a b := LinOrdField.le_fmax_left a b
theorem fle_fmax_right (a b : α) : b ≤ fmax a b := LinOrdField.le_fmax_right a b
theorem fmax_le {a b c : α} (h1 : a ≤ c) (h2 : b ≤ c) : fmax a b ≤ c :=
  LinOrdField.fmax_le a b c h1 h2

theorem fmax_comm (a b : α) : fmax a b = fmax b a :=
  fle_antisymm
    (fmax_le (fle_fmax_right b a) (fle_fmax_left b a))
    (fmax_le (fle_fmax_right a b) (fle_fmax_left a b))

theorem fmax_eq_left {a b : α} (h : b ≤ a) : fmax a b = a :=
  fle_antisymm (fmax_le (fle_refl a) h) (fle_fmax_left a b)

theorem fmax_eq_right {a b : α} (h : a ≤ b) : fmax a b = b :=
  fle_antisymm (fmax_le h (fle_refl b)) (fle_fmax_right a b)

theorem fmin_le_left (a b : α) : fmin a b ≤ a := by
  have h := fneg_le_neg (fle_fmax_left (-a) (-b))
  rw [fneg_neg] at h
  exact h

theorem fmin_le_right (a b : α) : fmin a b ≤ b := by
  have h := fneg_le_neg (fle_fmax_right (-a) (-b))
  rw [fneg_neg] at h
  exact h

theorem fle_fmin {a b c : α} (h1 : c ≤ a) (h2 : c ≤ b) : c ≤ fmin a b := by
  have h := fneg_le_neg (fmax_le (fneg_le_neg h1) (fneg_le_neg h2))
  rw [fneg_neg] at h
  exact h

theorem fmin_eq_left {a b : α} (h : a ≤ b) : fmin a b = a :=
  fle_antisymm (fmin_le_left a b) (fle_fmin (fle_refl a) h)

theorem fmin_eq_right {a b : α} (h : b ≤ a) : fmin a b = b :=
  fle_antisymm (fmin_le_right a b) (fle_fmin h (fle_refl b))

theorem posPart_nonneg (a : α) : (0 : α) ≤ posPart a := fle_fmax_right a (0 : α)
theorem fle_posPart (a : α) : a ≤ posPart a := fle_fmax_left a (0 : α)
theorem posPart_le {a c : α} (h1 : a ≤ c) (h2 : (0 : α) ≤ c) : posPart a ≤ c := fmax_le h1 h2

theorem posPart_eq_self {a : α} (h : (0 : α) ≤ a) : posPart a = a := fmax_eq_left h
theorem posPart_eq_zero {a : α} (h : a ≤ (0 : α)) : posPart a = (0 : α) := fmax_eq_right h

theorem posPart_mono {a b : α} (h : a ≤ b) : posPart a ≤ posPart b :=
  posPart_le (fle_trans h (fle_posPart b)) (posPart_nonneg b)

theorem posPart_mul_nonneg {k a : α} (hk : (0 : α) ≤ k) :
    k * posPart a = posPart (k * a) := by
  cases fle_total (0 : α) a with
  | inl ha =>
    rw [posPart_eq_self ha, posPart_eq_self (fmul_nonneg hk ha)]
  | inr ha =>
    have hka : k * a ≤ (0 : α) := by
      have h1 := fmul_le_mul_of_nonneg_left ha hk
      rw [fmul_zero] at h1
      exact h1
    rw [posPart_eq_zero ha, fmul_zero, posPart_eq_zero hka]

theorem fle_fabs (a : α) : a ≤ fabs a := fle_fmax_left a (-a)
theorem fneg_le_fabs (a : α) : -a ≤ fabs a := fle_fmax_right a (-a)

theorem fabs_le {a c : α} (h1 : a ≤ c) (h2 : -a ≤ c) : fabs a ≤ c := fmax_le h1 h2

theorem fabs_nonneg (a : α) : (0 : α) ≤ fabs a := by
  cases fle_total (0 : α) a with
  | inl h => exact fle_trans h (fle_fabs a)
  | inr h => exact fle_trans (fneg_nonneg_of_nonpos h) (fneg_le_fabs a)

theorem fabs_eq_self {a : α} (h : (0 : α) ≤ a) : fabs a = a :=
  fmax_eq_left (fle_trans (fneg_nonpos_of_nonneg h) h)

theorem fabs_eq_neg {a : α} (h : a ≤ (0 : α)) : fabs a = -a :=
  fmax_eq_right (fle_trans h (fneg_nonneg_of_nonpos h))

theorem fabs_neg (a : α) : fabs (-a) = fabs a := by
  unfold fabs
  rw [fneg_neg, fmax_comm]

theorem fabs_sub_comm (a b : α) : fabs (a - b) = fabs (b - a) := by
  rw [← fneg_sub a b, fabs_neg]

theorem fabs_add_le (a b : α) : fabs (a + b) ≤ fabs a + fabs b := by
  apply fabs_le
  · exact fadd_le_add (fle_fabs a) (fle_fabs b)
  · rw [fneg_add]
    exact fadd_le_add (fneg_le_fabs a) (fneg_le_fabs b)

/-! ## 4. Exact Natural, Integer, and Rational Embedding -/

def fOfNat : Nat → α
  | 0 => (0 : α)
  | n + 1 => fOfNat n + (1 : α)

theorem fOfNat_zero : fOfNat (α := α) 0 = (0 : α) := rfl

theorem fOfNat_one : fOfNat (α := α) 1 = (1 : α) := fzero_add (1 : α)

theorem fOfNat_add (a b : Nat) : fOfNat (α := α) (a + b) = fOfNat a + fOfNat b := by
  induction b with
  | zero =>
    show fOfNat a = fOfNat a + (0 : α)
    exact (fadd_zero (fOfNat a)).symm
  | succ b ih =>
    have hstep : a + (b + 1) = (a + b) + 1 := Nat.add_assoc a b 1
    rw [hstep]
    show fOfNat (a + b) + (1 : α) = fOfNat a + (fOfNat b + (1 : α))
    rw [ih, fadd_assoc]

theorem fOfNat_mul (a b : Nat) : fOfNat (α := α) (a * b) = fOfNat a * fOfNat b := by
  induction b with
  | zero =>
    have h0 : a * 0 = 0 := Nat.mul_zero a
    rw [h0]
    show (0 : α) = fOfNat a * (0 : α)
    exact (fmul_zero (fOfNat a)).symm
  | succ b ih =>
    have hstep : a * (b + 1) = a * b + a := Nat.mul_succ a b
    rw [hstep, fOfNat_add, ih]
    show fOfNat a * fOfNat b + fOfNat a = fOfNat a * (fOfNat b + (1 : α))
    rw [fleft_distrib, fmul_one]

theorem fOfNat_nonneg (n : Nat) : (0 : α) ≤ fOfNat n := by
  induction n with
  | zero => exact fle_refl (0 : α)
  | succ n ih =>
    show (0 : α) ≤ fOfNat n + (1 : α)
    have h1 := fadd_le_add ih fzero_le_one
    rw [fzero_add] at h1
    exact h1

theorem fOfNat_pos {n : Nat} (hn : 0 < n) : (0 : α) < fOfNat n := by
  cases n with
  | zero => exact False.elim (by omega)
  | succ m =>
    show (0 : α) < fOfNat m + (1 : α)
    have h1 := flt_of_le_of_lt (fadd_le_add_right (fOfNat_nonneg m) (0 : α))
      (fadd_lt_add_left fzero_lt_one (fOfNat m))
    rw [fadd_zero] at h1
    exact h1

theorem fOfNat_ne_zero {n : Nat} (hn : 0 < n) : fOfNat (α := α) n ≠ (0 : α) :=
  fne_of_gt (fOfNat_pos hn)

def fOfInt (z : Int) : α :=
  match z with
  | Int.ofNat n => fOfNat n
  | Int.negSucc n => -(fOfNat (n + 1))

theorem fOfInt_ofNat (n : Nat) : fOfInt (α := α) (n : Int) = fOfNat n := rfl

theorem fOfInt_zero : fOfInt (α := α) 0 = (0 : α) := rfl

theorem fOfInt_one : fOfInt (α := α) 1 = (1 : α) := fOfNat_one

theorem fOfInt_neg (z : Int) : fOfInt (α := α) (-z) = -(fOfInt z) := by
  cases z with
  | ofNat n =>
    cases n with
    | zero =>
      show fOfNat 0 = -(fOfNat 0)
      exact fneg_zero.symm
    | succ m =>
      show -(fOfNat (m + 1)) = -(fOfNat (m + 1))
      rfl
  | negSucc n =>
    show fOfNat (n + 1) = -(-(fOfNat (n + 1)))
    exact (fneg_neg (fOfNat (n + 1))).symm

private theorem fOfNat_sub_eq {a b : Nat} (h : b ≤ a) :
    fOfNat (α := α) (a - b) = fOfNat a - fOfNat b := by
  have heq : (a - b) + b = a := Nat.sub_add_cancel h
  have h1 : fOfNat (α := α) (a - b) + fOfNat b = fOfNat a := by
    rw [← fOfNat_add, heq]
  calc
    fOfNat (α := α) (a - b) = (fOfNat (a - b) + fOfNat b) - fOfNat b :=
      (fadd_sub_cancel _ _).symm
    _ = fOfNat a - fOfNat b := by rw [h1]

private theorem fOfInt_add_nat_neg (a b : Nat) :
    fOfInt (α := α) ((a : Int) + -(b : Int)) = fOfNat a - fOfNat b := by
  cases Nat.le_total b a with
  | inl hba =>
    have h1 : (a : Int) + -(b : Int) = ((a - b : Nat) : Int) := by omega
    rw [h1, fOfInt_ofNat]
    exact fOfNat_sub_eq hba
  | inr hab =>
    cases Nat.eq_or_lt_of_le hab with
    | inl heq =>
      rw [heq]
      have h0 : (b : Int) + -(b : Int) = (0 : Int) := by omega
      rw [h0, fOfInt_zero, fsub_self]
    | inr hlt =>
      have hk : (a : Int) + -(b : Int) = -(((b - a : Nat) : Int)) := by omega
      rw [hk, fOfInt_neg, fOfInt_ofNat, fOfNat_sub_eq (Nat.le_of_lt hlt), fneg_sub]

theorem fOfInt_add (a b : Int) : fOfInt (α := α) (a + b) = fOfInt a + fOfInt b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      change fOfInt ((m : Int) + (n : Int)) = fOfInt (m : Int) + fOfInt (n : Int)
      have h : (m : Int) + (n : Int) = ((m + n : Nat) : Int) := by omega
      rw [h, fOfInt_ofNat, fOfInt_ofNat, fOfInt_ofNat]
      exact fOfNat_add m n
    | negSucc n =>
      change fOfInt ((m : Int) + Int.negSucc n) = fOfInt (m : Int) + fOfInt (Int.negSucc n)
      have h : Int.negSucc n = -(((n + 1 : Nat) : Int)) := rfl
      rw [h, fOfInt_neg, fOfInt_ofNat, fOfInt_ofNat, ← fsub_eq_add_neg]
      exact fOfInt_add_nat_neg m (n + 1)
  | negSucc m =>
    cases b with
    | ofNat n =>
      change fOfInt (Int.negSucc m + (n : Int)) = fOfInt (Int.negSucc m) + fOfInt (n : Int)
      have h : Int.negSucc m = -(((m + 1 : Nat) : Int)) := rfl
      rw [h, Int.add_comm, fOfInt_neg, fOfInt_ofNat, fOfInt_ofNat, fadd_comm, ← fsub_eq_add_neg]
      exact fOfInt_add_nat_neg n (m + 1)
    | negSucc n =>
      have h1 : Int.negSucc m = -(((m + 1 : Nat) : Int)) := rfl
      have h2 : Int.negSucc n = -(((n + 1 : Nat) : Int)) := rfl
      have h3 : -(((m + 1 : Nat) : Int)) + -(((n + 1 : Nat) : Int)) =
          -((((m + 1) + (n + 1) : Nat) : Int)) := by omega
      rw [h1, h2, h3, fOfInt_neg, fOfInt_neg, fOfInt_neg,
          fOfInt_ofNat, fOfInt_ofNat, fOfInt_ofNat, fOfNat_add, fneg_add]

theorem fOfInt_sub (a b : Int) : fOfInt (α := α) (a - b) = fOfInt a - fOfInt b := by
  have h : a - b = a + (-b) := by omega
  rw [h, fOfInt_add, fOfInt_neg, fsub_eq_add_neg]

theorem fOfInt_mul (a b : Int) : fOfInt (α := α) (a * b) = fOfInt a * fOfInt b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      change fOfInt ((m : Int) * (n : Int)) = fOfInt (m : Int) * fOfInt (n : Int)
      have h : (m : Int) * (n : Int) = ((m * n : Nat) : Int) := (Int.natCast_mul m n).symm
      rw [h, fOfInt_ofNat, fOfInt_ofNat, fOfInt_ofNat]
      exact fOfNat_mul m n
    | negSucc n =>
      change fOfInt ((m : Int) * Int.negSucc n) = fOfInt (m : Int) * fOfInt (Int.negSucc n)
      have h : Int.negSucc n = -(((n + 1 : Nat) : Int)) := rfl
      rw [h, Int.mul_neg, fOfInt_neg, fOfInt_neg, fOfInt_ofNat, fOfInt_ofNat]
      have hm : (m : Int) * ((n + 1 : Nat) : Int) = ((m * (n + 1) : Nat) : Int) :=
        (Int.natCast_mul m (n + 1)).symm
      rw [hm, fOfInt_ofNat, fOfNat_mul, fmul_neg]
  | negSucc m =>
    cases b with
    | ofNat n =>
      change fOfInt (Int.negSucc m * (n : Int)) = fOfInt (Int.negSucc m) * fOfInt (n : Int)
      have h : Int.negSucc m = -(((m + 1 : Nat) : Int)) := rfl
      rw [h, Int.neg_mul, fOfInt_neg, fOfInt_neg, fOfInt_ofNat, fOfInt_ofNat]
      have hm : ((m + 1 : Nat) : Int) * (n : Int) = (((m + 1) * n : Nat) : Int) :=
        (Int.natCast_mul (m + 1) n).symm
      rw [hm, fOfInt_ofNat, fOfNat_mul, fneg_mul]
    | negSucc n =>
      have h1 : Int.negSucc m = -(((m + 1 : Nat) : Int)) := rfl
      have h2 : Int.negSucc n = -(((n + 1 : Nat) : Int)) := rfl
      rw [h1, h2, Int.neg_mul, Int.mul_neg, Int.neg_neg, fOfInt_neg, fOfInt_neg,
          fOfInt_ofNat, fOfInt_ofNat]
      have hm : ((m + 1 : Nat) : Int) * ((n + 1 : Nat) : Int) =
          (((m + 1) * (n + 1) : Nat) : Int) := (Int.natCast_mul (m + 1) (n + 1)).symm
      rw [hm, fOfInt_ofNat, fOfNat_mul, fneg_mul_neg]

theorem fOfInt_nonneg {z : Int} (hz : (0 : Int) ≤ z) : (0 : α) ≤ fOfInt z := by
  cases z with
  | ofNat n => exact fOfNat_nonneg n
  | negSucc _ => exact False.elim (by omega)

theorem fOfInt_pos {z : Int} (hz : (0 : Int) < z) : (0 : α) < fOfInt z := by
  cases z with
  | ofNat n =>
    change (0 : Int) < (n : Int) at hz
    exact fOfNat_pos (by omega)
  | negSucc _ => exact False.elim (by omega)

theorem fOfInt_le {a b : Int} (h : a ≤ b) : fOfInt (α := α) a ≤ fOfInt b := by
  apply fle_of_sub_nonneg
  rw [← fOfInt_sub]
  exact fOfInt_nonneg (by omega)

theorem fOfInt_lt {a b : Int} (h : a < b) : fOfInt (α := α) a < fOfInt b := by
  apply flt_of_sub_pos
  rw [← fOfInt_sub]
  exact fOfInt_pos (by omega)

/-- Exact rational embedding `z / d` into any linearly ordered field `α`. -/
def fOfRat (z : Int) (d : Nat) : α := fOfInt z / fOfNat d

theorem fOfRat_zero (d : Nat) : fOfRat (α := α) 0 d = (0 : α) := by
  unfold fOfRat
  rw [fOfInt_zero, fzero_div]

theorem fOfRat_one : fOfRat (α := α) 1 1 = (1 : α) := by
  unfold fOfRat
  rw [fOfInt_one, fOfNat_one, fdiv_one]

theorem fOfRat_ofInt (z : Int) : fOfRat (α := α) z 1 = fOfInt z := by
  unfold fOfRat
  rw [fOfNat_one, fdiv_one]

theorem fOfRat_eq {a c : Int} {b d : Nat} (hb : 0 < b) (hd : 0 < d)
    (h : a * (d : Int) = c * (b : Int)) :
    fOfRat (α := α) a b = fOfRat (α := α) c d := by
  unfold fOfRat
  have hbd : fOfNat (α := α) b * fOfNat (α := α) d ≠ (0 : α) :=
    fne_of_gt (fmul_pos (fOfNat_pos hb) (fOfNat_pos hd))
  apply fmul_right_cancel hbd
  have hleft : (fOfInt a / fOfNat b) * (fOfNat b * fOfNat d) = fOfInt (α := α) (a * (d : Int)) := by
    rw [← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hb), fOfInt_mul, fOfInt_ofNat]
  have hright : (fOfInt c / fOfNat d) * (fOfNat b * fOfNat d) = fOfInt (α := α) (c * (b : Int)) := by
    rw [fmul_comm (fOfNat b) (fOfNat d), ← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hd),
        fOfInt_mul, fOfInt_ofNat]
  rw [hleft, hright, h]

theorem fOfRat_le {a c : Int} {b d : Nat} (hb : 0 < b) (hd : 0 < d)
    (h : a * (d : Int) ≤ c * (b : Int)) :
    fOfRat (α := α) a b ≤ fOfRat (α := α) c d := by
  unfold fOfRat
  have hbd : (0 : α) < fOfNat b * fOfNat d := fmul_pos (fOfNat_pos hb) (fOfNat_pos hd)
  refine fle_of_mul_le_mul_right ?_ hbd
  have hleft : (fOfInt a / fOfNat b) * (fOfNat b * fOfNat d) = fOfInt (α := α) (a * (d : Int)) := by
    rw [← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hb), fOfInt_mul, fOfInt_ofNat]
  have hright : (fOfInt c / fOfNat d) * (fOfNat b * fOfNat d) = fOfInt (α := α) (c * (b : Int)) := by
    rw [fmul_comm (fOfNat b) (fOfNat d), ← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hd),
        fOfInt_mul, fOfInt_ofNat]
  rw [hleft, hright]
  exact fOfInt_le h

theorem fOfRat_lt {a c : Int} {b d : Nat} (hb : 0 < b) (hd : 0 < d)
    (h : a * (d : Int) < c * (b : Int)) :
    fOfRat (α := α) a b < fOfRat (α := α) c d := by
  unfold fOfRat
  have hbd : (0 : α) < fOfNat b * fOfNat d := fmul_pos (fOfNat_pos hb) (fOfNat_pos hd)
  refine flt_of_mul_lt_mul_right ?_ hbd
  have hleft : (fOfInt a / fOfNat b) * (fOfNat b * fOfNat d) = fOfInt (α := α) (a * (d : Int)) := by
    rw [← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hb), fOfInt_mul, fOfInt_ofNat]
  have hright : (fOfInt c / fOfNat d) * (fOfNat b * fOfNat d) = fOfInt (α := α) (c * (b : Int)) := by
    rw [fmul_comm (fOfNat b) (fOfNat d), ← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hd),
        fOfInt_mul, fOfInt_ofNat]
  rw [hleft, hright]
  exact fOfInt_lt h

theorem fOfRat_neg (a : Int) (b : Nat) :
    -(fOfRat (α := α) a b) = fOfRat (α := α) (-a) b := by
  unfold fOfRat
  rw [fOfInt_neg, fneg_div]

theorem fOfRat_add {a c : Int} {b d : Nat} (hb : 0 < b) (hd : 0 < d) :
    fOfRat (α := α) a b + fOfRat (α := α) c d =
      fOfRat (α := α) (a * (d : Int) + c * (b : Int)) (b * d) := by
  unfold fOfRat
  have hbd_nat : 0 < b * d := Nat.mul_pos hb hd
  have hbd : fOfNat (α := α) (b * d) ≠ (0 : α) := fOfNat_ne_zero hbd_nat
  apply fmul_right_cancel hbd
  rw [fdiv_mul_cancel _ hbd, fOfNat_mul, fright_distrib]
  have h1 : (fOfInt a / fOfNat b) * (fOfNat b * fOfNat d) = fOfInt (α := α) (a * (d : Int)) := by
    rw [← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hb), fOfInt_mul, fOfInt_ofNat]
  have h2 : (fOfInt c / fOfNat d) * (fOfNat b * fOfNat d) = fOfInt (α := α) (c * (b : Int)) := by
    rw [fmul_comm (fOfNat b) (fOfNat d), ← fmul_assoc, fdiv_mul_cancel _ (fOfNat_ne_zero hd),
        fOfInt_mul, fOfInt_ofNat]
  rw [h1, h2, ← fOfInt_add]

theorem fOfRat_sub {a c : Int} {b d : Nat} (hb : 0 < b) (hd : 0 < d) :
    fOfRat (α := α) a b - fOfRat (α := α) c d =
      fOfRat (α := α) (a * (d : Int) - c * (b : Int)) (b * d) := by
  rw [fsub_eq_add_neg, fOfRat_neg, fOfRat_add hb hd]
  have h : a * (d : Int) + (-c) * (b : Int) = a * (d : Int) - c * (b : Int) := by
    rw [Int.neg_mul]; omega
  rw [h]

theorem fOfRat_mul {a c : Int} {b d : Nat} (hb : 0 < b) (hd : 0 < d) :
    fOfRat (α := α) a b * fOfRat (α := α) c d =
      fOfRat (α := α) (a * c) (b * d) := by
  unfold fOfRat
  rw [fdiv_mul_div _ _ (fOfNat_ne_zero hb) (fOfNat_ne_zero hd), fOfInt_mul, fOfNat_mul]

theorem fOfRat_pos {a : Int} {b : Nat} (ha : (0 : Int) < a) (hb : 0 < b) :
    (0 : α) < fOfRat a b := by
  rw [← fOfRat_zero 1]
  refine fOfRat_lt (by omega) hb ?_
  rw [Int.zero_mul, Int.natCast_one, Int.mul_one]
  exact ha

theorem fOfRat_nonneg {a : Int} {b : Nat} (ha : (0 : Int) ≤ a) (hb : 0 < b) :
    (0 : α) ≤ fOfRat a b := by
  rw [← fOfRat_zero 1]
  refine fOfRat_le (by omega) hb ?_
  rw [Int.zero_mul, Int.natCast_one, Int.mul_one]
  exact ha

end FieldAlgebra

/-! ## 5. Concrete Exact Rational Instance `LinOrdField Q` -/

/-- Unreduced integer-pair rational `num / den` with `0 < den`. -/
structure QRaw where
  num : Int
  den : Nat
  den_pos : 0 < den

/-- Semantic rational equivalence via exact integer cross-multiplication. -/
def qEq (a b : QRaw) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

/-- Concrete exact rational field `Q := Quot qEq`. -/
def Q : Type := Quot qEq

/-- Construct an element of `Q` from integer numerator and positive natural denominator. -/
def Q.mk (n : Int) (d : Nat) (hd : 0 < d) : Q := Quot.mk qEq ⟨n, d, hd⟩

private theorem if_true_eq {β : Type} {c : Prop} [d : Decidable c] {t e : β} (h : c) :
    (if c then t else e) = t := by
  cases d with
  | isTrue _ => rfl
  | isFalse hn => exact False.elim (hn h)

private theorem if_false_eq {β : Type} {c : Prop} [d : Decidable c] {t e : β} (h : ¬ c) :
    (if c then t else e) = e := by
  cases d with
  | isTrue ht => exact False.elim (h ht)
  | isFalse _ => rfl

private theorem qraw_den_pos (a : QRaw) : (0 : Int) < (a.den : Int) := by
  have h := a.den_pos
  omega

private theorem int_eq_of_mul_right {x y z : Int} (hz : (0 : Int) < z) (h : x * z = y * z) :
    x = y := by
  have h1 : x ≤ y := Int.le_of_mul_le_mul_right (by omega) hz
  have h2 : y ≤ x := Int.le_of_mul_le_mul_right (by omega) hz
  omega

private theorem qEq_refl (a : QRaw) : qEq a a := rfl

private theorem qEq_symm {a b : QRaw} (h : qEq a b) : qEq b a := h.symm

private theorem qEq_trans {a b c : QRaw} (h1 : qEq a b) (h2 : qEq b c) : qEq a c := by
  unfold qEq at h1 h2 ⊢
  apply int_eq_of_mul_right (qraw_den_pos b)
  calc
    a.num * (c.den : Int) * (b.den : Int) = (a.num * (b.den : Int)) * (c.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (c.den : Int) (b.den : Int), ← Int.mul_assoc]
    _ = (b.num * (a.den : Int)) * (c.den : Int) := by rw [h1]
    _ = (b.num * (c.den : Int)) * (a.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc]
    _ = (c.num * (b.den : Int)) * (a.den : Int) := by rw [h2]
    _ = c.num * (a.den : Int) * (b.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (a.den : Int), ← Int.mul_assoc]

private def qZeroRaw : QRaw := ⟨0, 1, by omega⟩
private def qOneRaw : QRaw := ⟨1, 1, by omega⟩

private def qNegRaw (a : QRaw) : QRaw := ⟨-a.num, a.den, a.den_pos⟩

private def qAddRaw (a b : QRaw) : QRaw :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def qMulRaw (a b : QRaw) : QRaw :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def qInvRaw (a : QRaw) : QRaw :=
  match a.num with
  | Int.ofNat 0 => qZeroRaw
  | Int.ofNat (k + 1) => ⟨(a.den : Int), k + 1, Nat.succ_pos k⟩
  | Int.negSucc k => ⟨-(a.den : Int), k + 1, Nat.succ_pos k⟩

private def qLeRaw (a b : QRaw) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

private def qLtRaw (a b : QRaw) : Prop :=
  a.num * (b.den : Int) < b.num * (a.den : Int)

private def qMaxRaw (a b : QRaw) : QRaw :=
  if a.num * (b.den : Int) ≤ b.num * (a.den : Int) then b else a

private def qLift₂Q (f : QRaw → QRaw → Q)
    (h₁ : ∀ (a₁ a₂ b : QRaw), qEq a₁ a₂ → f a₁ b = f a₂ b)
    (h₂ : ∀ (a b₁ b₂ : QRaw), qEq b₁ b₂ → f a b₁ = f a b₂) : Q → Q → Q :=
  Quot.lift
    (fun a => Quot.lift (fun b => f a b) (fun b₁ b₂ hb => h₂ a b₁ b₂ hb))
    (fun a₁ a₂ ha => funext (fun q =>
      Quot.ind (β := fun q =>
        Quot.lift (fun b => f a₁ b) (fun b₁ b₂ hb => h₂ a₁ b₁ b₂ hb) q =
        Quot.lift (fun b => f a₂ b) (fun b₁ b₂ hb => h₂ a₂ b₁ b₂ hb) q)
        (fun b => h₁ a₁ a₂ b ha) q))

private def qLift₂Prop (f : QRaw → QRaw → Prop)
    (h₁ : ∀ (a₁ a₂ b : QRaw), qEq a₁ a₂ → f a₁ b = f a₂ b)
    (h₂ : ∀ (a b₁ b₂ : QRaw), qEq b₁ b₂ → f a b₁ = f a b₂) : Q → Q → Prop :=
  Quot.lift
    (fun a => Quot.lift (fun b => f a b) (fun b₁ b₂ hb => h₂ a b₁ b₂ hb))
    (fun a₁ a₂ ha => funext (fun q =>
      Quot.ind (β := fun q =>
        Quot.lift (fun b => f a₁ b) (fun b₁ b₂ hb => h₂ a₁ b₁ b₂ hb) q =
        Quot.lift (fun b => f a₂ b) (fun b₁ b₂ hb => h₂ a₂ b₁ b₂ hb) q)
        (fun b => h₁ a₁ a₂ b ha) q))

private theorem q_ind1 {P : Q → Prop} (h : ∀ (a : QRaw), P (Quot.mk qEq a)) (x : Q) : P x :=
  Quot.ind h x

private theorem q_ind2 {P : Q → Q → Prop}
    (h : ∀ (a b : QRaw), P (Quot.mk qEq a) (Quot.mk qEq b)) (x y : Q) : P x y :=
  Quot.ind (β := fun x => P x y)
    (fun a => Quot.ind (β := fun y => P (Quot.mk qEq a) y) (fun b => h a b) y) x

private theorem q_ind3 {P : Q → Q → Q → Prop}
    (h : ∀ (a b c : QRaw), P (Quot.mk qEq a) (Quot.mk qEq b) (Quot.mk qEq c))
    (x y z : Q) : P x y z :=
  Quot.ind (β := fun x => P x y z)
    (fun a => Quot.ind (β := fun y => P (Quot.mk qEq a) y z)
      (fun b => Quot.ind (β := fun z => P (Quot.mk qEq a) (Quot.mk qEq b) z)
        (fun c => h a b c) z) y) x

private theorem qAddRaw_resp_left (a₁ a₂ b : QRaw) (ha : qEq a₁ a₂) :
    qEq (qAddRaw a₁ b) (qAddRaw a₂ b) := by
  unfold qEq at ha
  unfold qEq qAddRaw
  rw [Int.natCast_mul, Int.natCast_mul, Int.add_mul, Int.add_mul]
  have h1 : a₁.num * (b.den : Int) * ((a₂.den : Int) * (b.den : Int)) =
      a₂.num * (b.den : Int) * ((a₁.den : Int) * (b.den : Int)) := by
    calc
      a₁.num * (b.den : Int) * ((a₂.den : Int) * (b.den : Int))
          = (a₁.num * (a₂.den : Int)) * ((b.den : Int) * (b.den : Int)) := by
            rw [Int.mul_assoc, ← Int.mul_assoc (b.den : Int) (a₂.den : Int) (b.den : Int),
                Int.mul_comm (b.den : Int) (a₂.den : Int), Int.mul_assoc (a₂.den : Int),
                ← Int.mul_assoc]
      _ = (a₂.num * (a₁.den : Int)) * ((b.den : Int) * (b.den : Int)) := by rw [ha]
      _ = a₂.num * (b.den : Int) * ((a₁.den : Int) * (b.den : Int)) :=
            (by rw [Int.mul_assoc, ← Int.mul_assoc (b.den : Int) (a₁.den : Int) (b.den : Int),
                    Int.mul_comm (b.den : Int) (a₁.den : Int), Int.mul_assoc (a₁.den : Int),
                    ← Int.mul_assoc] :
              a₂.num * (b.den : Int) * ((a₁.den : Int) * (b.den : Int)) =
                (a₂.num * (a₁.den : Int)) * ((b.den : Int) * (b.den : Int))).symm
  have h2 : b.num * (a₁.den : Int) * ((a₂.den : Int) * (b.den : Int)) =
      b.num * (a₂.den : Int) * ((a₁.den : Int) * (b.den : Int)) := by
    rw [Int.mul_assoc, Int.mul_assoc, ← Int.mul_assoc (a₁.den : Int) (a₂.den : Int) (b.den : Int),
        Int.mul_comm (a₁.den : Int) (a₂.den : Int), Int.mul_assoc (a₂.den : Int)]
  rw [h1, h2]

private theorem qAddRaw_comm (a b : QRaw) : qEq (qAddRaw a b) (qAddRaw b a) := by
  unfold qEq qAddRaw
  rw [Int.natCast_mul, Int.natCast_mul, Int.add_comm, Int.mul_comm (b.den : Int) (a.den : Int)]

private theorem qAddRaw_resp_right (a b₁ b₂ : QRaw) (hb : qEq b₁ b₂) :
    qEq (qAddRaw a b₁) (qAddRaw a b₂) :=
  qEq_trans (qAddRaw_comm a b₁) (qEq_trans (qAddRaw_resp_left b₁ b₂ a hb) (qAddRaw_comm b₂ a))

private theorem qMulRaw_resp_left (a₁ a₂ b : QRaw) (ha : qEq a₁ a₂) :
    qEq (qMulRaw a₁ b) (qMulRaw a₂ b) := by
  unfold qEq at ha
  unfold qEq qMulRaw
  rw [Int.natCast_mul, Int.natCast_mul]
  calc
    a₁.num * b.num * ((a₂.den : Int) * (b.den : Int))
        = (a₁.num * (a₂.den : Int)) * (b.num * (b.den : Int)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc b.num (a₂.den : Int) (b.den : Int),
              Int.mul_comm b.num (a₂.den : Int), Int.mul_assoc (a₂.den : Int), ← Int.mul_assoc]
    _ = (a₂.num * (a₁.den : Int)) * (b.num * (b.den : Int)) := by rw [ha]
    _ = a₂.num * b.num * ((a₁.den : Int) * (b.den : Int)) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (a₁.den : Int) b.num (b.den : Int),
              Int.mul_comm (a₁.den : Int) b.num, Int.mul_assoc b.num, ← Int.mul_assoc]

private theorem qMulRaw_comm (a b : QRaw) : qEq (qMulRaw a b) (qMulRaw b a) := by
  unfold qEq qMulRaw
  rw [Int.natCast_mul, Int.natCast_mul, Int.mul_comm a.num b.num,
      Int.mul_comm (b.den : Int) (a.den : Int)]

private theorem qMulRaw_resp_right (a b₁ b₂ : QRaw) (hb : qEq b₁ b₂) :
    qEq (qMulRaw a b₁) (qMulRaw a b₂) :=
  qEq_trans (qMulRaw_comm a b₁) (qEq_trans (qMulRaw_resp_left b₁ b₂ a hb) (qMulRaw_comm b₂ a))

private theorem qNegRaw_resp (a₁ a₂ : QRaw) (ha : qEq a₁ a₂) :
    qEq (qNegRaw a₁) (qNegRaw a₂) := by
  unfold qEq at ha
  unfold qEq qNegRaw
  rw [Int.neg_mul, Int.neg_mul, ha]

private theorem qInvRaw_resp (a b : QRaw) (hab : qEq a b) :
    qEq (qInvRaw a) (qInvRaw b) := by
  unfold qEq at hab
  have had := qraw_den_pos a
  have hbd := qraw_den_pos b
  unfold qInvRaw qEq
  cases ha : a.num with
  | ofNat m =>
    cases m with
    | zero =>
      rw [ha] at hab
      have h0 : (0 : Int) = b.num * (a.den : Int) := by
        calc
          (0 : Int) = (0 : Int) * (b.den : Int) := (Int.zero_mul _).symm
          _ = b.num * (a.den : Int) := hab
      have hb0 : b.num = (0 : Int) :=
        (int_eq_of_mul_right had (by rw [Int.zero_mul]; exact h0)).symm
      rw [hb0]
    | succ m =>
      have ha' : a.num = ((m + 1 : Nat) : Int) := ha
      rw [ha'] at hab
      have hpos : (0 : Int) < b.num * (a.den : Int) := by
        rw [← hab]
        exact Int.mul_pos (by omega) hbd
      cases hb : b.num with
      | ofNat n =>
        cases n with
        | zero =>
          have hb' : b.num = (0 : Int) := hb
          rw [hb', Int.zero_mul] at hpos
          exact False.elim (by omega)
        | succ n =>
          have hb' : b.num = ((n + 1 : Nat) : Int) := hb
          rw [hb'] at hab
          show (a.den : Int) * ((n + 1 : Nat) : Int) = (b.den : Int) * ((m + 1 : Nat) : Int)
          rw [Int.mul_comm (a.den : Int), Int.mul_comm (b.den : Int)]
          exact hab.symm
      | negSucc n =>
        rw [hb] at hpos
        have hneg : Int.negSucc n * (a.den : Int) ≤ (0 : Int) := by
          have hn : Int.negSucc n ≤ (0 : Int) := by omega
          have hmul := Int.mul_le_mul_of_nonneg_right hn (by omega : (0 : Int) ≤ (a.den : Int))
          rw [Int.zero_mul] at hmul
          exact hmul
        exact False.elim (by omega)
  | negSucc m =>
    rw [ha] at hab
    have hneg_l : Int.negSucc m * (b.den : Int) < (0 : Int) := by
      have hm : Int.negSucc m < (0 : Int) := by omega
      have hmul := Int.mul_lt_mul_of_pos_right hm hbd
      rw [Int.zero_mul] at hmul
      exact hmul
    have hneg_r : b.num * (a.den : Int) < (0 : Int) := by rw [← hab]; exact hneg_l
    cases hb : b.num with
    | ofNat n =>
      have hb' : b.num = (n : Int) := hb
      rw [hb'] at hneg_r
      have hnn : (0 : Int) ≤ (n : Int) * (a.den : Int) :=
        Int.mul_nonneg (by omega) (by omega)
      exact False.elim (by omega)
    | negSucc n =>
      rw [hb] at hab
      show (-(a.den : Int)) * ((n + 1 : Nat) : Int) = (-(b.den : Int)) * ((m + 1 : Nat) : Int)
      have hm1 : Int.negSucc m = -((m + 1 : Nat) : Int) := by omega
      have hn1 : Int.negSucc n = -((n + 1 : Nat) : Int) := by omega
      rw [hm1, hn1, Int.neg_mul, Int.neg_mul] at hab
      rw [Int.neg_mul, Int.neg_mul, Int.mul_comm (a.den : Int), Int.mul_comm (b.den : Int)]
      exact hab.symm

private theorem qLeRaw_resp_left_imp {a₁ a₂ b : QRaw} (ha : qEq a₁ a₂) (hle : qLeRaw a₁ b) :
    qLeRaw a₂ b := by
  unfold qEq at ha
  unfold qLeRaw at hle ⊢
  refine Int.le_of_mul_le_mul_right ?_ (qraw_den_pos a₁)
  have h1 : a₂.num * (b.den : Int) * (a₁.den : Int) = a₁.num * (b.den : Int) * (a₂.den : Int) := by
    calc
      a₂.num * (b.den : Int) * (a₁.den : Int) = (a₂.num * (a₁.den : Int)) * (b.den : Int) := by
        rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (a₁.den : Int), ← Int.mul_assoc]
      _ = (a₁.num * (a₂.den : Int)) * (b.den : Int) := by rw [← ha]
      _ = a₁.num * (b.den : Int) * (a₂.den : Int) := by
        rw [Int.mul_assoc, Int.mul_comm (a₂.den : Int) (b.den : Int), ← Int.mul_assoc]
  have h2 : b.num * (a₂.den : Int) * (a₁.den : Int) = b.num * (a₁.den : Int) * (a₂.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (a₂.den : Int) (a₁.den : Int), ← Int.mul_assoc]
  rw [h1, h2]
  exact Int.mul_le_mul_of_nonneg_right hle (by have h := qraw_den_pos a₂; omega)

private theorem qLeRaw_resp_right_imp {a b₁ b₂ : QRaw} (hb : qEq b₁ b₂) (hle : qLeRaw a b₁) :
    qLeRaw a b₂ := by
  unfold qEq at hb
  unfold qLeRaw at hle ⊢
  refine Int.le_of_mul_le_mul_right ?_ (qraw_den_pos b₁)
  have h1 : a.num * (b₂.den : Int) * (b₁.den : Int) = a.num * (b₁.den : Int) * (b₂.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (b₂.den : Int) (b₁.den : Int), ← Int.mul_assoc]
  have h2 : b₂.num * (a.den : Int) * (b₁.den : Int) = b₁.num * (a.den : Int) * (b₂.den : Int) := by
    calc
      b₂.num * (a.den : Int) * (b₁.den : Int) = (b₂.num * (b₁.den : Int)) * (a.den : Int) := by
        rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (b₁.den : Int), ← Int.mul_assoc]
      _ = (b₁.num * (b₂.den : Int)) * (a.den : Int) := by rw [← hb]
      _ = b₁.num * (a.den : Int) * (b₂.den : Int) := by
        rw [Int.mul_assoc, Int.mul_comm (b₂.den : Int) (a.den : Int), ← Int.mul_assoc]
  rw [h1, h2]
  exact Int.mul_le_mul_of_nonneg_right hle (by have h := qraw_den_pos b₂; omega)

private theorem qLeRaw_resp_left (a₁ a₂ b : QRaw) (ha : qEq a₁ a₂) :
    qLeRaw a₁ b = qLeRaw a₂ b :=
  propext ⟨qLeRaw_resp_left_imp ha, qLeRaw_resp_left_imp (qEq_symm ha)⟩

private theorem qLeRaw_resp_right (a b₁ b₂ : QRaw) (hb : qEq b₁ b₂) :
    qLeRaw a b₁ = qLeRaw a b₂ :=
  propext ⟨qLeRaw_resp_right_imp hb, qLeRaw_resp_right_imp (qEq_symm hb)⟩

private theorem qLtRaw_iff (a b : QRaw) : qLtRaw a b ↔ (qLeRaw a b ∧ ¬ qLeRaw b a) := by
  unfold qLtRaw qLeRaw
  omega

private theorem qLtRaw_resp_left (a₁ a₂ b : QRaw) (ha : qEq a₁ a₂) :
    qLtRaw a₁ b = qLtRaw a₂ b := by
  apply propext
  rw [qLtRaw_iff, qLtRaw_iff, qLeRaw_resp_left a₁ a₂ b ha, qLeRaw_resp_right b a₁ a₂ ha]

private theorem qLtRaw_resp_right (a b₁ b₂ : QRaw) (hb : qEq b₁ b₂) :
    qLtRaw a b₁ = qLtRaw a b₂ := by
  apply propext
  rw [qLtRaw_iff, qLtRaw_iff, qLeRaw_resp_right a b₁ b₂ hb, qLeRaw_resp_left b₁ b₂ a hb]

private theorem qMaxRaw_resp_left (a₁ a₂ b : QRaw) (ha : qEq a₁ a₂) :
    qEq (qMaxRaw a₁ b) (qMaxRaw a₂ b) := by
  unfold qMaxRaw
  have heq : (a₁.num * (b.den : Int) ≤ b.num * (a₁.den : Int)) =
      (a₂.num * (b.den : Int) ≤ b.num * (a₂.den : Int)) := qLeRaw_resp_left a₁ a₂ b ha
  by_cases h1 : a₁.num * (b.den : Int) ≤ b.num * (a₁.den : Int)
  · have h2 : a₂.num * (b.den : Int) ≤ b.num * (a₂.den : Int) := by rw [← heq]; exact h1
    rw [if_true_eq h1, if_true_eq h2]
    exact qEq_refl b
  · have h2 : ¬ (a₂.num * (b.den : Int) ≤ b.num * (a₂.den : Int)) := by rw [← heq]; exact h1
    rw [if_false_eq h1, if_false_eq h2]
    exact ha

private theorem qMaxRaw_resp_right (a b₁ b₂ : QRaw) (hb : qEq b₁ b₂) :
    qEq (qMaxRaw a b₁) (qMaxRaw a b₂) := by
  unfold qMaxRaw
  have heq : (a.num * (b₁.den : Int) ≤ b₁.num * (a.den : Int)) =
      (a.num * (b₂.den : Int) ≤ b₂.num * (a.den : Int)) := qLeRaw_resp_right a b₁ b₂ hb
  by_cases h1 : a.num * (b₁.den : Int) ≤ b₁.num * (a.den : Int)
  · have h2 : a.num * (b₂.den : Int) ≤ b₂.num * (a.den : Int) := by rw [← heq]; exact h1
    rw [if_true_eq h1, if_true_eq h2]
    exact hb
  · have h2 : ¬ (a.num * (b₂.den : Int) ≤ b₂.num * (a.den : Int)) := by rw [← heq]; exact h1
    rw [if_false_eq h1, if_false_eq h2]
    exact qEq_refl a

private def qAdd : Q → Q → Q :=
  qLift₂Q (fun a b => Quot.mk qEq (qAddRaw a b))
    (fun a₁ a₂ b ha => Quot.sound (qAddRaw_resp_left a₁ a₂ b ha))
    (fun a b₁ b₂ hb => Quot.sound (qAddRaw_resp_right a b₁ b₂ hb))

private def qNeg : Q → Q :=
  Quot.lift (fun a => Quot.mk qEq (qNegRaw a))
    (fun a₁ a₂ ha => Quot.sound (qNegRaw_resp a₁ a₂ ha))

private def qMul : Q → Q → Q :=
  qLift₂Q (fun a b => Quot.mk qEq (qMulRaw a b))
    (fun a₁ a₂ b ha => Quot.sound (qMulRaw_resp_left a₁ a₂ b ha))
    (fun a b₁ b₂ hb => Quot.sound (qMulRaw_resp_right a b₁ b₂ hb))

private def qInv : Q → Q :=
  Quot.lift (fun a => Quot.mk qEq (qInvRaw a))
    (fun a₁ a₂ ha => Quot.sound (qInvRaw_resp a₁ a₂ ha))

private def qLe : Q → Q → Prop :=
  qLift₂Prop qLeRaw qLeRaw_resp_left qLeRaw_resp_right

private def qLt : Q → Q → Prop :=
  qLift₂Prop qLtRaw qLtRaw_resp_left qLtRaw_resp_right

private def qMax : Q → Q → Q :=
  qLift₂Q (fun a b => Quot.mk qEq (qMaxRaw a b))
    (fun a₁ a₂ b ha => Quot.sound (qMaxRaw_resp_left a₁ a₂ b ha))
    (fun a b₁ b₂ hb => Quot.sound (qMaxRaw_resp_right a b₁ b₂ hb))

private theorem qAdd_assoc_raw (a b c : QRaw) :
    qEq (qAddRaw (qAddRaw a b) c) (qAddRaw a (qAddRaw b c)) := by
  unfold qEq qAddRaw
  have hd : (((a.den * b.den) * c.den : Nat) : Int) = ((a.den * (b.den * c.den) : Nat) : Int) := by
    rw [Nat.mul_assoc]
  rw [hd]
  congr 1
  rw [Int.natCast_mul, Int.natCast_mul, Int.add_mul, Int.add_mul]
  have h1 : a.num * (b.den : Int) * (c.den : Int) =
      a.num * ((b.den : Int) * (c.den : Int)) := Int.mul_assoc _ _ _
  have h2 : b.num * (a.den : Int) * (c.den : Int) =
      b.num * (c.den : Int) * (a.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc]
  have h3 : c.num * ((a.den : Int) * (b.den : Int)) =
      c.num * (b.den : Int) * (a.den : Int) := by
    rw [Int.mul_comm (a.den : Int) (b.den : Int), ← Int.mul_assoc]
  rw [h1, h2, h3, Int.add_assoc]

private theorem qLeft_distrib_raw (a b c : QRaw) :
    qEq (qMulRaw a (qAddRaw b c)) (qAddRaw (qMulRaw a b) (qMulRaw a c)) := by
  unfold qEq qMulRaw qAddRaw
  have hcab : ((a.den * b.den : Nat) : Int) = (a.den : Int) * (b.den : Int) := Int.natCast_mul _ _
  have hcac : ((a.den * c.den : Nat) : Int) = (a.den : Int) * (c.den : Int) := Int.natCast_mul _ _
  have hcbc : ((b.den * c.den : Nat) : Int) = (b.den : Int) * (c.den : Int) := Int.natCast_mul _ _
  have hcl : (((a.den * b.den) * (a.den * c.den) : Nat) : Int) =
      ((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int)) := by
    rw [Int.natCast_mul, hcab, hcac]
  have hcr : ((a.den * (b.den * c.den) : Nat) : Int) =
      (a.den : Int) * ((b.den : Int) * (c.den : Int)) := by
    rw [Int.natCast_mul, hcbc]
  rw [hcl, hcr, hcab, hcac, Int.mul_add, Int.add_mul, Int.add_mul]
  have h1 : a.num * (b.num * (c.den : Int)) *
        (((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int))) =
      a.num * b.num * ((a.den : Int) * (c.den : Int)) *
        ((a.den : Int) * ((b.den : Int) * (c.den : Int))) := by
    calc
      a.num * (b.num * (c.den : Int)) *
          (((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int)))
          = (a.num * b.num) * ((c.den : Int) *
              (((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int)))) := by
            rw [← Int.mul_assoc a.num b.num (c.den : Int), Int.mul_assoc]
      _ = (a.num * b.num) * (((a.den : Int) * (c.den : Int)) *
              ((a.den : Int) * ((b.den : Int) * (c.den : Int)))) := by
            congr 1
            rw [Int.mul_comm (c.den : Int),
                Int.mul_comm ((a.den : Int) * (b.den : Int)) ((a.den : Int) * (c.den : Int)),
                Int.mul_assoc ((a.den : Int) * (c.den : Int)),
                Int.mul_assoc (a.den : Int) (b.den : Int) (c.den : Int)]
      _ = a.num * b.num * ((a.den : Int) * (c.den : Int)) *
            ((a.den : Int) * ((b.den : Int) * (c.den : Int))) := by
            rw [← Int.mul_assoc]
  have h2 : a.num * (c.num * (b.den : Int)) *
        (((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int))) =
      a.num * c.num * ((a.den : Int) * (b.den : Int)) *
        ((a.den : Int) * ((b.den : Int) * (c.den : Int))) := by
    calc
      a.num * (c.num * (b.den : Int)) *
          (((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int)))
          = (a.num * c.num) * ((b.den : Int) *
              (((a.den : Int) * (b.den : Int)) * ((a.den : Int) * (c.den : Int)))) := by
            rw [← Int.mul_assoc a.num c.num (b.den : Int), Int.mul_assoc]
      _ = (a.num * c.num) * (((a.den : Int) * (b.den : Int)) *
              ((a.den : Int) * ((b.den : Int) * (c.den : Int)))) := by
            congr 1
            rw [Int.mul_comm (b.den : Int),
                Int.mul_assoc ((a.den : Int) * (b.den : Int)),
                Int.mul_assoc (a.den : Int) (c.den : Int) (b.den : Int),
                Int.mul_comm (c.den : Int) (b.den : Int)]
      _ = a.num * c.num * ((a.den : Int) * (b.den : Int)) *
            ((a.den : Int) * ((b.den : Int) * (c.den : Int))) := by
            rw [← Int.mul_assoc]
  rw [h1, h2]

/-- Concrete `LinOrdField` instance on exact quotient rationals `Q`. -/
instance instLinOrdFieldQ : LinOrdField Q where
  zero := Quot.mk qEq qZeroRaw
  one := Quot.mk qEq qOneRaw
  add := qAdd
  neg := qNeg
  mul := qMul
  inv := qInv
  le := qLe
  lt := qLt
  fmax := qMax
  add_assoc := q_ind3 (fun a b c => Quot.sound (qAdd_assoc_raw a b c))
  add_comm := q_ind2 (fun a b => Quot.sound (qAddRaw_comm a b))
  zero_add := q_ind1 (fun a => Quot.sound (by
    unfold qEq qAddRaw qZeroRaw
    rw [Int.zero_mul, Int.zero_add, Int.natCast_one, Int.mul_one, Int.natCast_mul,
        Int.natCast_one, Int.one_mul]))
  add_neg_cancel := q_ind1 (fun a => Quot.sound (by
    show (a.num * (a.den : Int) + (-a.num) * (a.den : Int)) * ((1 : Nat) : Int) =
      (0 : Int) * ((a.den * a.den : Nat) : Int)
    rw [Int.neg_mul, Int.natCast_one, Int.mul_one, Int.zero_mul]
    omega))
  mul_assoc := q_ind3 (fun a b c => Quot.sound (by
    unfold qEq qMulRaw
    rw [Int.natCast_mul, Int.natCast_mul, Int.natCast_mul, Int.natCast_mul,
        Int.mul_assoc a.num, Int.mul_assoc (a.den : Int)]))
  mul_comm := q_ind2 (fun a b => Quot.sound (qMulRaw_comm a b))
  one_mul := q_ind1 (fun a => Quot.sound (by
    unfold qEq qMulRaw qOneRaw
    rw [Int.one_mul, Int.natCast_mul, Int.natCast_one, Int.one_mul]))
  left_distrib := q_ind3 (fun a b c => Quot.sound (qLeft_distrib_raw a b c))
  zero_lt_one := by
    show (0 : Int) * ((1 : Nat) : Int) < (1 : Int) * ((1 : Nat) : Int)
    decide
  mul_inv_cancel := q_ind1 (fun a hne => by
    have ha0 : a.num ≠ (0 : Int) := by
      intro h0
      apply hne
      apply Quot.sound
      unfold qEq qZeroRaw
      rw [h0, Int.zero_mul, Int.zero_mul]
    apply Quot.sound
    unfold qEq qMulRaw qInvRaw qOneRaw
    cases ha : a.num with
    | ofNat m =>
      cases m with
      | zero => exact False.elim (ha0 ha)
      | succ m =>
        show ((m + 1 : Nat) : Int) * (a.den : Int) * (1 : Int) =
          (1 : Int) * ((a.den * (m + 1) : Nat) : Int)
        rw [Int.mul_one, Int.one_mul, Int.natCast_mul, Int.mul_comm]
    | negSucc m =>
      show Int.negSucc m * (-(a.den : Int)) * (1 : Int) =
        (1 : Int) * ((a.den * (m + 1) : Nat) : Int)
      have hm : Int.negSucc m = -((m + 1 : Nat) : Int) := by omega
      rw [hm, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_one, Int.one_mul,
          Int.natCast_mul, Int.mul_comm])
  le_refl := q_ind1 (fun a => Int.le_refl _)
  le_trans := q_ind3 (fun a b c h1 h2 => by
    change qLeRaw a b at h1
    change qLeRaw b c at h2
    show qLeRaw a c
    unfold qLeRaw at h1 h2 ⊢
    refine Int.le_of_mul_le_mul_right ?_ (qraw_den_pos b)
    have hc0 : (0 : Int) ≤ (c.den : Int) := by have h := qraw_den_pos c; omega
    have ha0 : (0 : Int) ≤ (a.den : Int) := by have h := qraw_den_pos a; omega
    have h1' := Int.mul_le_mul_of_nonneg_right h1 hc0
    have h2' := Int.mul_le_mul_of_nonneg_right h2 ha0
    have ha : a.num * (c.den : Int) * (b.den : Int) = a.num * (b.den : Int) * (c.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (c.den : Int) (b.den : Int), ← Int.mul_assoc]
    have hb : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc]
    have hc : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (a.den : Int), ← Int.mul_assoc]
    rw [ha]
    rw [hb] at h1'
    rw [hc] at h2'
    exact Int.le_trans h1' h2')
  le_antisymm := q_ind2 (fun a b h1 h2 => by
    change qLeRaw a b at h1
    change qLeRaw b a at h2
    apply Quot.sound
    unfold qEq
    unfold qLeRaw at h1 h2
    omega)
  le_total := q_ind2 (fun a b => by
    show qLeRaw a b ∨ qLeRaw b a
    unfold qLeRaw
    omega)
  lt_iff_le_not_le := q_ind2 (fun a b => qLtRaw_iff a b)
  add_le_add_left := q_ind3 (fun a b c h => by
    change qLeRaw a b at h
    show qLeRaw (qAddRaw c a) (qAddRaw c b)
    unfold qLeRaw at h
    unfold qLeRaw qAddRaw
    rw [Int.natCast_mul, Int.natCast_mul, Int.add_mul, Int.add_mul]
    have hc_eq : c.num * (a.den : Int) * ((c.den : Int) * (b.den : Int)) =
        c.num * (b.den : Int) * ((c.den : Int) * (a.den : Int)) := by
      rw [Int.mul_assoc, Int.mul_assoc,
          ← Int.mul_assoc (a.den : Int) (c.den : Int) (b.den : Int),
          Int.mul_comm (a.den : Int) (c.den : Int), Int.mul_assoc (c.den : Int),
          Int.mul_comm (a.den : Int) (b.den : Int),
          ← Int.mul_assoc (c.den : Int) (b.den : Int) (a.den : Int),
          Int.mul_comm (c.den : Int) (b.den : Int), Int.mul_assoc (b.den : Int)]
    have hcd : (0 : Int) ≤ (c.den : Int) * (c.den : Int) :=
      Int.mul_nonneg (by have hc := qraw_den_pos c; omega) (by have hc := qraw_den_pos c; omega)
    have hmul := Int.mul_le_mul_of_nonneg_right h hcd
    have hL : a.num * (c.den : Int) * ((c.den : Int) * (b.den : Int)) =
        a.num * (b.den : Int) * ((c.den : Int) * (c.den : Int)) := by
      rw [Int.mul_assoc, Int.mul_assoc,
          ← Int.mul_assoc (c.den : Int) (c.den : Int) (b.den : Int),
          Int.mul_comm ((c.den : Int) * (c.den : Int)) (b.den : Int)]
    have hR : b.num * (c.den : Int) * ((c.den : Int) * (a.den : Int)) =
        b.num * (a.den : Int) * ((c.den : Int) * (c.den : Int)) := by
      rw [Int.mul_assoc, Int.mul_assoc,
          ← Int.mul_assoc (c.den : Int) (c.den : Int) (a.den : Int),
          Int.mul_comm ((c.den : Int) * (c.den : Int)) (a.den : Int)]
    rw [hc_eq, hL, hR]
    omega)
  mul_nonneg := q_ind2 (fun a b ha hb => by
    change qLeRaw qZeroRaw a at ha
    change qLeRaw qZeroRaw b at hb
    show qLeRaw qZeroRaw (qMulRaw a b)
    unfold qLeRaw qZeroRaw at ha hb
    unfold qLeRaw qZeroRaw qMulRaw
    rw [Int.zero_mul, Int.natCast_one, Int.mul_one] at ha hb ⊢
    exact Int.mul_nonneg ha hb)
  le_fmax_left := q_ind2 (fun a b => by
    show qLeRaw a (qMaxRaw a b)
    unfold qMaxRaw
    by_cases h : a.num * (b.den : Int) ≤ b.num * (a.den : Int)
    · rw [if_true_eq h]; exact h
    · rw [if_false_eq h]; exact Int.le_refl _)
  le_fmax_right := q_ind2 (fun a b => by
    show qLeRaw b (qMaxRaw a b)
    unfold qMaxRaw
    by_cases h : a.num * (b.den : Int) ≤ b.num * (a.den : Int)
    · rw [if_true_eq h]; exact Int.le_refl _
    · rw [if_false_eq h]; unfold qLeRaw; omega)
  fmax_le := q_ind3 (fun a b c ha hb => by
    change qLeRaw a c at ha
    change qLeRaw b c at hb
    show qLeRaw (qMaxRaw a b) c
    unfold qMaxRaw
    by_cases h : a.num * (b.den : Int) ≤ b.num * (a.den : Int)
    · rw [if_true_eq h]; exact hb
    · rw [if_false_eq h]; exact ha)

end FeatureSplit
