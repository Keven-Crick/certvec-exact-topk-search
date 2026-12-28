-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import Init
import RLCore.Prelude
import FeatureSplit.OrderedField

/-!
# IVFPQCert.GeometryAndRaBitQBounds

Exact square-root-free linearly ordered-field vector geometry and certified retrieval
pruning inequalities over every `[LinOrdField α]`:
1. Finite-sum, inner-product (`dotF`), squared-norm (`normSqF`), and squared-distance
   (`distSqF`) algebra, plus exact Cauchy–Schwarz (`cauchy_schwarz_sq`) and orthogonal
   projection Pythagorean decomposition (`dotF_q_perp_eq_zero`, `normSqF_eq_proj_add_perp`).
2. Landmark 1 — Square-root-free `IVF` cluster pruning (`ivf_cluster_exact_prune_sq`),
   `PQ`/`ADC` residual pruning (`pq_adc_exact_prune_sq`, `pq_adc_exact_prune_sq_strict`),
   and query-adaptive weighted subspace `PQ` Cauchy–Schwarz (`pq_subspace_weighted_cs_sq`).
3. Landmark 2 — `RaBitQ` orthogonal-projection Pythagorean tightening
   (`rabitq_exact_pythagorean_bound`), strict dominance over unprojected Cauchy–Schwarz
   (`rabitq_strictly_tighter_than_unprojected`), division-free cleared-denominator pruning
   (`rabitq_exact_prune_cleared`), and zero-slack parallel sharpness.
4. Landmark 3 — Square-root-free squared reverse-triangle `L_2` `k`-NN pruning
   (`l2_reverse_triangle_sq_prune`) and squared triangle upper bounds
   (`l2_triangle_sq_upper_bound`, `l2_triangle_sq_exact_upper`).

Zero Mathlib, zero `simp`, zero `sorry`, zero custom axioms.
-/

namespace IVFPQCert

open FeatureSplit

section Geometry

variable {α : Type} [LinOrdField α]

/-! ## 1. Ordered-Field Square Comparison Helpers and Finite Sums -/

theorem fsq_sub_sq (a b : α) : a * a - b * b = (a - b) * (a + b) := by
  rw [fsub_mul, fleft_distrib, fleft_distrib, fmul_comm b a]
  rw [fsub_eq_add_neg (a * a + a * b), fneg_add, fadd_assoc,
      ← fadd_assoc (a * b) (-(a * b)) (-(b * b)), fadd_neg_cancel, fzero_add,
      ← fsub_eq_add_neg]

theorem fsq_add_two_mul (a b : α) :
    (a + b) * (a + b) = a * a + fOfNat 2 * (a * b) + b * b := by
  have h2 : fOfNat (α := α) 2 = (1 : α) + (1 : α) := by
    change ((0 : α) + (1 : α)) + (1 : α) = (1 : α) + (1 : α)
    rw [fzero_add]
  rw [fright_distrib, fleft_distrib, fleft_distrib, fmul_comm b a, h2, fright_distrib,
      fone_mul, fadd_assoc, ← fadd_assoc (a * b) (a * b) (b * b), fadd_assoc (a * a)]

theorem fsq_sub_two_mul (a b : α) :
    (a - b) * (a - b) = a * a - fOfNat 2 * (a * b) + b * b := by
  rw [fsub_eq_add_neg, fsq_add_two_mul, fmul_neg, fmul_neg, fneg_mul_neg, ← fsub_eq_add_neg]

theorem fsq_pos_of_ne_zero {a : α} (ha : a ≠ (0 : α)) : (0 : α) < a * a := by
  cases fle_total (0 : α) a with
  | inl h0 =>
    have hlt : (0 : α) < a := by
      rw [flt_iff]
      refine ⟨h0, ?_⟩
      intro hle
      exact ha (fle_antisymm hle h0)
    exact fmul_pos hlt hlt
  | inr h0 =>
    have hlt : (0 : α) < -a := by
      rw [flt_iff]
      refine ⟨fneg_nonneg_of_nonpos h0, ?_⟩
      intro hle
      have hna0 : -a = (0 : α) := fle_antisymm hle (fneg_nonneg_of_nonpos h0)
      have ha0 : a = (0 : α) := by
        rw [← fneg_neg a, hna0, fneg_zero]
      exact ha ha0
    have hp := fmul_pos hlt hlt
    rw [fneg_mul_neg] at hp
    exact hp

theorem feq_zero_of_sq_eq_zero {a : α} (h : a * a = (0 : α)) : a = (0 : α) := by
  cases fle_total (0 : α) a with
  | inl h0 =>
    cases fle_total a (0 : α) with
    | inl h1 => exact fle_antisymm h1 h0
    | inr _ =>
      have hne : a ≠ (0 : α) → False := fun hne => by
        have hp := fsq_pos_of_ne_zero hne
        rw [h] at hp
        exact flt_irrefl (0 : α) hp
      cases fle_total a (0 : α) with
      | inl h1 => exact fle_antisymm h1 h0
      | inr _ =>
        exact Classical.byContradiction hne
  | inr _ =>
    exact Classical.byContradiction (fun hne => by
      have hp := fsq_pos_of_ne_zero hne
      rw [h] at hp
      exact flt_irrefl (0 : α) hp)

theorem fle_of_sq_le_sq {a b : α} (hb : (0 : α) ≤ b) (hsq : a * a ≤ b * b) : a ≤ b := by
  cases fle_total a b with
  | inl hab => exact hab
  | inr hba =>
    cases fle_total a b with
    | inl hab => exact hab
    | inr _ =>
      have hlt_or : a = b ∨ b < a := by
        cases fle_total a b with
        | inl h1 => exact Or.inl (fle_antisymm h1 hba)
        | inr _ =>
          exact Classical.byCases
            (fun heq : a = b => Or.inl heq)
            (fun hne : a ≠ b => Or.inr (by
              rw [flt_iff]
              exact ⟨hba, fun hle => hne (fle_antisymm hle hba)⟩))
      cases hlt_or with
      | inl heq => rw [heq]; exact fle_refl b
      | inr hlt =>
        have hpos1 : (0 : α) < a - b := fsub_pos_of_lt hlt
        have ha_pos : (0 : α) < a := flt_of_le_of_lt hb hlt
        have hpos2 : (0 : α) < a + b := by
          have h1 := fadd_lt_add_right ha_pos b
          rw [fzero_add] at h1
          exact flt_of_le_of_lt hb h1
        have hprod : (0 : α) < a * a - b * b := by
          rw [fsq_sub_sq]
          exact fmul_pos hpos1 hpos2
        exact False.elim (fnot_lt_of_le hsq (flt_of_sub_pos hprod))

theorem flt_of_sq_lt_sq {a b : α} (hb : (0 : α) ≤ b) (hsq : a * a < b * b) : a < b := by
  rw [flt_iff]
  refine ⟨fle_of_sq_le_sq hb (fle_of_lt hsq), ?_⟩
  intro hba
  have ha : (0 : α) ≤ a := fle_trans hb hba
  have h1 : (0 : α) ≤ a - b := fsub_nonneg_of_le hba
  have h2 : (0 : α) ≤ a + b := by
    have hadd := fadd_le_add ha hb
    rw [fzero_add] at hadd
    exact hadd
  have hprod : (0 : α) ≤ a * a - b * b := by
    rw [fsq_sub_sq]
    exact fmul_nonneg h1 h2
  exact fnot_le_of_lt hsq (fle_of_sub_nonneg hprod)

/-- Finite sum over `Fin n` in any linearly ordered field `α`. -/
def sumFinF : (n : Nat) → (Fin n → α) → α
  | 0, _ => (0 : α)
  | n + 1, f => sumFinF n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩

theorem sumFinF_zero (f : Fin 0 → α) : sumFinF 0 f = (0 : α) := rfl

theorem sumFinF_succ (n : Nat) (f : Fin (n + 1) → α) :
    sumFinF (n + 1) f = sumFinF n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩ := rfl

theorem sumFinF_congr (n : Nat) {f g : Fin n → α} (h : ∀ i : Fin n, f i = g i) :
    sumFinF n f = sumFinF n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumFinF_succ, sumFinF_succ, h ⟨n, by omega⟩]
    rw [ih (fun i => h ⟨i.val, by omega⟩)]

theorem sumFinF_zero_fn (n : Nat) : sumFinF n (fun _ : Fin n => (0 : α)) = (0 : α) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumFinF_succ, ih, fadd_zero]

theorem sumFinF_add (n : Nat) (f g : Fin n → α) :
    sumFinF n (fun i => f i + g i) = sumFinF n f + sumFinF n g := by
  induction n with
  | zero => exact (fzero_add (0 : α)).symm
  | succ n ih =>
    rw [sumFinF_succ, sumFinF_succ, sumFinF_succ, ih]
    rw [fadd_assoc, fadd_left_comm (sumFinF n (fun i => g ⟨i.val, by omega⟩)) (f ⟨n, by omega⟩),
        ← fadd_assoc, ← fadd_assoc, fadd_assoc (sumFinF n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩)]

theorem sumFinF_sub (n : Nat) (f g : Fin n → α) :
    sumFinF n (fun i => f i - g i) = sumFinF n f - sumFinF n g := by
  induction n with
  | zero => exact (fsub_self (0 : α)).symm
  | succ n ih =>
    rw [sumFinF_succ, sumFinF_succ, sumFinF_succ, ih]
    rw [fsub_eq_add_neg, fsub_eq_add_neg, fsub_eq_add_neg, fneg_add]
    rw [fadd_assoc, fadd_left_comm (-(sumFinF n (fun i => g ⟨i.val, by omega⟩))) (f ⟨n, by omega⟩),
        ← fadd_assoc, ← fadd_assoc,
        fadd_assoc (sumFinF n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩)]

theorem sumFinF_mul_left (n : Nat) (c : α) (f : Fin n → α) :
    sumFinF n (fun i => c * f i) = c * sumFinF n f := by
  induction n with
  | zero => exact (fmul_zero c).symm
  | succ n ih =>
    rw [sumFinF_succ, sumFinF_succ, ih, fleft_distrib]

theorem sumFinF_mul_right (n : Nat) (f : Fin n → α) (c : α) :
    sumFinF n (fun i => f i * c) = sumFinF n f * c := by
  induction n with
  | zero => exact (fzero_mul c).symm
  | succ n ih =>
    rw [sumFinF_succ, sumFinF_succ, ih, fright_distrib]

theorem sumFinF_nonneg (n : Nat) {f : Fin n → α} (hf : ∀ i : Fin n, (0 : α) ≤ f i) :
    (0 : α) ≤ sumFinF n f := by
  induction n with
  | zero => exact fle_refl (0 : α)
  | succ n ih =>
    rw [sumFinF_succ]
    have h1 := ih (fun i => hf ⟨i.val, by omega⟩)
    have h2 := fadd_le_add h1 (hf ⟨n, by omega⟩)
    rw [fzero_add] at h2
    exact h2

theorem sumFinF_le_sumFinF (n : Nat) {f g : Fin n → α} (h : ∀ i : Fin n, f i ≤ g i) :
    sumFinF n f ≤ sumFinF n g := by
  induction n with
  | zero => exact fle_refl (0 : α)
  | succ n ih =>
    rw [sumFinF_succ, sumFinF_succ]
    exact fadd_le_add (ih (fun i => h ⟨i.val, by omega⟩)) (h ⟨n, by omega⟩)

theorem sumFinF_eq_zero_of_nonneg (n : Nat) {f : Fin n → α}
    (hnn : ∀ i : Fin n, (0 : α) ≤ f i) (h0 : sumFinF n f = (0 : α)) :
    ∀ i : Fin n, f i = (0 : α) := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    rw [sumFinF_succ] at h0
    have hs_nn : (0 : α) ≤ sumFinF n (fun i => f ⟨i.val, by omega⟩) :=
      sumFinF_nonneg n (fun i => hnn ⟨i.val, by omega⟩)
    have hl_nn : (0 : α) ≤ f ⟨n, by omega⟩ := hnn ⟨n, by omega⟩
    have hl_le : f ⟨n, by omega⟩ ≤ (0 : α) := by
      have h1 := fadd_le_add_right hs_nn (f ⟨n, by omega⟩)
      rw [fzero_add, h0] at h1
      exact h1
    have hl_eq : f ⟨n, by omega⟩ = (0 : α) := fle_antisymm hl_le hl_nn
    have hs_eq : sumFinF n (fun i => f ⟨i.val, by omega⟩) = (0 : α) := by
      rw [hl_eq, fadd_zero] at h0
      exact h0
    have hprev := ih (fun i => hnn ⟨i.val, by omega⟩) hs_eq
    intro i
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ i.isLt) with
    | inl heq =>
      have hi : i = ⟨n, by omega⟩ := Fin.ext heq
      rw [hi]
      exact hl_eq
    | inr hlt =>
      exact hprev ⟨i.val, hlt⟩

/-! ## 2. Inner Product, Squared Norm, Cauchy–Schwarz, and Orthogonal Projection -/

/-- Exact finite-dimensional inner product over `[LinOrdField α]`. -/
def dotF (d : Nat) (u v : Fin d → α) : α :=
  sumFinF d (fun i => u i * v i)

/-- Exact squared Euclidean norm `‖u‖² = ⟨u, u⟩`. -/
def normSqF (d : Nat) (u : Fin d → α) : α :=
  dotF d u u

/-- Exact squared Euclidean distance `‖u - v‖²`. -/
def distSqF (d : Nat) (u v : Fin d → α) : α :=
  normSqF d (fun i => u i - v i)

theorem dotF_comm (d : Nat) (u v : Fin d → α) : dotF d u v = dotF d v u :=
  sumFinF_congr d (fun i => fmul_comm (u i) (v i))

theorem dotF_add_left (d : Nat) (u v w : Fin d → α) :
    dotF d (fun i => u i + v i) w = dotF d u w + dotF d v w := by
  unfold dotF
  rw [← sumFinF_add]
  exact sumFinF_congr d (fun i => fright_distrib (u i) (v i) (w i))

theorem dotF_add_right (d : Nat) (u v w : Fin d → α) :
    dotF d u (fun i => v i + w i) = dotF d u v + dotF d u w := by
  rw [dotF_comm, dotF_add_left, dotF_comm d v u, dotF_comm d w u]

theorem dotF_sub_left (d : Nat) (u v w : Fin d → α) :
    dotF d (fun i => u i - v i) w = dotF d u w - dotF d v w := by
  unfold dotF
  rw [← sumFinF_sub]
  exact sumFinF_congr d (fun i => fsub_mul (u i) (v i) (w i))

theorem dotF_sub_right (d : Nat) (u v w : Fin d → α) :
    dotF d u (fun i => v i - w i) = dotF d u v - dotF d u w := by
  rw [dotF_comm, dotF_sub_left, dotF_comm d v u, dotF_comm d w u]

theorem dotF_smul_left (d : Nat) (c : α) (u v : Fin d → α) :
    dotF d (fun i => c * u i) v = c * dotF d u v := by
  unfold dotF
  rw [← sumFinF_mul_left]
  exact sumFinF_congr d (fun i => fmul_assoc c (u i) (v i))

theorem dotF_smul_right (d : Nat) (c : α) (u v : Fin d → α) :
    dotF d u (fun i => c * v i) = c * dotF d u v := by
  rw [dotF_comm, dotF_smul_left, dotF_comm]

theorem normSqF_nonneg (d : Nat) (u : Fin d → α) : (0 : α) ≤ normSqF d u :=
  sumFinF_nonneg d (fun i => fsq_nonneg (u i))

theorem distSqF_nonneg (d : Nat) (u v : Fin d → α) : (0 : α) ≤ distSqF d u v :=
  normSqF_nonneg d (fun i => u i - v i)

theorem distSqF_comm (d : Nat) (u v : Fin d → α) : distSqF d u v = distSqF d v u := by
  unfold distSqF normSqF dotF
  refine sumFinF_congr d (fun i => ?_)
  dsimp only
  rw [← fneg_sub (v i) (u i), fneg_mul_neg]

theorem distSqF_self (d : Nat) (u : Fin d → α) : distSqF d u u = (0 : α) := by
  unfold distSqF normSqF dotF
  rw [← sumFinF_zero_fn (α := α) d]
  refine sumFinF_congr d (fun i => ?_)
  dsimp only
  rw [fsub_self, fmul_zero]

theorem normSqF_eq_zero_imp (d : Nat) {u : Fin d → α} (h : normSqF d u = (0 : α)) :
    ∀ i : Fin d, u i = (0 : α) := by
  have hsq := sumFinF_eq_zero_of_nonneg d (fun i => fsq_nonneg (u i)) h
  intro i
  exact feq_zero_of_sq_eq_zero (hsq i)

theorem dotF_eq_zero_of_normSqF_eq_zero (d : Nat) {u : Fin d → α}
    (h : normSqF d u = (0 : α)) (v : Fin d → α) : dotF d u v = (0 : α) := by
  have hu := normSqF_eq_zero_imp d h
  unfold dotF
  rw [← sumFinF_zero_fn (α := α) d]
  refine sumFinF_congr d (fun i => ?_)
  rw [hu i, fzero_mul]

theorem normSqF_add (d : Nat) (u v : Fin d → α) :
    normSqF d (fun i => u i + v i) = normSqF d u + fOfNat 2 * dotF d u v + normSqF d v := by
  have h2 : fOfNat (α := α) 2 = (1 : α) + (1 : α) := by
    change ((0 : α) + (1 : α)) + (1 : α) = (1 : α) + (1 : α)
    rw [fzero_add]
  unfold normSqF
  rw [dotF_add_left, dotF_add_right, dotF_add_right, dotF_comm d v u, h2, fright_distrib,
      fone_mul, fadd_assoc, ← fadd_assoc (dotF d u v) (dotF d u v) (dotF d v v),
      fadd_assoc (dotF d u u)]

theorem normSqF_sub (d : Nat) (u v : Fin d → α) :
    normSqF d (fun i => u i - v i) = normSqF d u - fOfNat 2 * dotF d u v + normSqF d v := by
  have h2 : fOfNat (α := α) 2 = (1 : α) + (1 : α) := by
    change ((0 : α) + (1 : α)) + (1 : α) = (1 : α) + (1 : α)
    rw [fzero_add]
  unfold normSqF
  rw [dotF_sub_left, dotF_sub_right, dotF_sub_right, dotF_comm d v u, h2, fright_distrib, fone_mul]
  rw [fsub_eq_add_neg, fsub_eq_add_neg, fsub_eq_add_neg, fsub_eq_add_neg, fneg_add, fneg_neg,
      fneg_add]
  rw [fadd_assoc, fadd_assoc (dotF d u u), ← fadd_assoc (-(dotF d u v)) (-(dotF d u v))]

theorem normSqF_smul (d : Nat) (c : α) (u : Fin d → α) :
    normSqF d (fun i => c * u i) = (c * c) * normSqF d u := by
  unfold normSqF
  rw [dotF_smul_left, dotF_smul_right, fmul_assoc]

/-- Exact square-root-free Cauchy–Schwarz inequality over every `[LinOrdField α]`. -/
theorem cauchy_schwarz_sq (d : Nat) (u v : Fin d → α) :
    dotF d u v * dotF d u v ≤ normSqF d u * normSqF d v := by
  have hu_nn : (0 : α) ≤ normSqF d u := normSqF_nonneg d u
  cases Classical.em (normSqF d u = (0 : α)) with
  | inl hu0 =>
    rw [dotF_eq_zero_of_normSqF_eq_zero d hu0 v, hu0, fzero_mul, fzero_mul]
    exact fle_refl (0 : α)
  | inr hune =>
    have hu_pos : (0 : α) < normSqF d u := by
      rw [flt_iff]
      exact ⟨hu_nn, fun hle => hune (fle_antisymm hle hu_nn)⟩
    have hw_nn : (0 : α) ≤ normSqF d (fun i => normSqF d u * v i - dotF d u v * u i) :=
      normSqF_nonneg d _
    rw [normSqF_sub, normSqF_smul, normSqF_smul, dotF_smul_left, dotF_smul_right,
        dotF_comm d v u] at hw_nn
    have h2 : fOfNat (α := α) 2 = (1 : α) + (1 : α) := by
      change ((0 : α) + (1 : α)) + (1 : α) = (1 : α) + (1 : α)
      rw [fzero_add]
    have hmid :
        (normSqF d u * normSqF d u) * normSqF d v -
          fOfNat 2 * (normSqF d u * (dotF d u v * dotF d u v)) +
          (dotF d u v * dotF d u v) * normSqF d u =
        normSqF d u * (normSqF d u * normSqF d v - dotF d u v * dotF d u v) := by
      rw [h2, fright_distrib, fone_mul, fmul_sub, fmul_assoc,
          fmul_comm (dotF d u v * dotF d u v) (normSqF d u)]
      rw [fsub_eq_add_neg, fneg_add, fadd_assoc,
          fadd_assoc (-(normSqF d u * (dotF d u v * dotF d u v))),
          fneg_add_cancel, fadd_zero, ← fsub_eq_add_neg]
    rw [hmid] at hw_nn
    have hdiff : (0 : α) ≤ normSqF d u * normSqF d v - dotF d u v * dotF d u v := by
      refine fle_of_mul_le_mul_left ?_ hu_pos
      rw [fmul_zero]
      exact hw_nn
    exact fle_of_sub_nonneg hdiff

/-- Orthogonal projection of `v` onto nonzero direction `q`. -/
def projF (d : Nat) (q v : Fin d → α) : Fin d → α :=
  fun i => (dotF d q v / normSqF d q) * q i

/-- Orthogonal residual `v - proj_q(v)`. -/
def perpF (d : Nat) (q v : Fin d → α) : Fin d → α :=
  fun i => v i - projF d q v i

theorem ortho_proj_decomp (d : Nat) (q v : Fin d → α) (i : Fin d) :
    v i = projF d q v i + perpF d q v i := by
  unfold perpF
  rw [fadd_comm, fsub_add_cancel]

theorem dotF_q_perp_eq_zero (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    (v : Fin d → α) : dotF d q (perpF d q v) = (0 : α) := by
  unfold perpF projF
  rw [dotF_sub_right, dotF_smul_right]
  change dotF d q v - (dotF d q v / normSqF d q) * normSqF d q = (0 : α)
  rw [fdiv_mul_cancel _ (fne_of_gt hq), fsub_self]

theorem dotF_proj_perp_eq_zero (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    (u v : Fin d → α) : dotF d (projF d q u) (perpF d q v) = (0 : α) := by
  unfold projF
  rw [dotF_smul_left, dotF_q_perp_eq_zero d hq v, fmul_zero]

theorem ortho_proj_normSq_exact (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    (v : Fin d → α) :
    normSqF d (projF d q v) = (dotF d q v * dotF d q v) / normSqF d q := by
  unfold projF
  rw [normSqF_smul, fdiv_mul_div _ _ (fne_of_gt hq) (fne_of_gt hq)]
  rw [fdiv_eq_mul_inv, finv_mul (fne_of_gt hq) (fne_of_gt hq)]
  rw [fmul_assoc (dotF d q v * dotF d q v), fmul_assoc (LinOrdField.inv (normSqF d q)),
      finv_mul_cancel (fne_of_gt hq), fmul_one, ← fdiv_eq_mul_inv]

/-- Exact Pythagorean norm-squared identity `‖v‖² = ⟨q, v⟩² / ‖q‖² + ‖v_⊥‖²`. -/
theorem normSqF_eq_proj_add_perp (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    (v : Fin d → α) :
    normSqF d v = (dotF d q v * dotF d q v) / normSqF d q + normSqF d (perpF d q v) := by
  have hv : normSqF d v = normSqF d (fun i => projF d q v i + perpF d q v i) := by
    unfold normSqF dotF
    refine sumFinF_congr d (fun i => ?_)
    dsimp only
    rw [← ortho_proj_decomp d q v i]
  rw [hv, normSqF_add, ortho_proj_normSq_exact d hq v, dotF_proj_perp_eq_zero d hq v v,
      fmul_zero, fadd_zero]

theorem normSqF_perp_le (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    (v : Fin d → α) : normSqF d (perpF d q v) ≤ normSqF d v := by
  rw [normSqF_eq_proj_add_perp d hq v]
  have hproj : (0 : α) ≤ (dotF d q v * dotF d q v) / normSqF d q :=
    fdiv_nonneg (fsq_nonneg _) hq
  have h1 := fadd_le_add_right hproj (normSqF d (perpF d q v))
  rw [fzero_add] at h1
  exact h1

theorem normSqF_perp_lt_of_dot_ne_zero (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    {v : Fin d → α} (hd : dotF d q v ≠ (0 : α)) :
    normSqF d (perpF d q v) < normSqF d v := by
  rw [normSqF_eq_proj_add_perp d hq v]
  have hproj : (0 : α) < (dotF d q v * dotF d q v) / normSqF d q :=
    fdiv_pos (fsq_pos_of_ne_zero hd) hq
  have h1 := fadd_lt_add_right hproj (normSqF d (perpF d q v))
  rw [fzero_add] at h1
  exact h1

theorem mul_normSqF_perp_eq (d : Nat) {q : Fin d → α} (hq : (0 : α) < normSqF d q)
    (v : Fin d → α) :
    normSqF d q * normSqF d (perpF d q v) =
      normSqF d q * normSqF d v - dotF d q v * dotF d q v := by
  have hpy := normSqF_eq_proj_add_perp d hq v
  have hmul : normSqF d q * normSqF d v =
      dotF d q v * dotF d q v + normSqF d q * normSqF d (perpF d q v) := by
    calc
      normSqF d q * normSqF d v
          = normSqF d q * ((dotF d q v * dotF d q v) / normSqF d q + normSqF d (perpF d q v)) := by
            rw [← hpy]
      _ = normSqF d q * ((dotF d q v * dotF d q v) / normSqF d q) +
            normSqF d q * normSqF d (perpF d q v) := fleft_distrib _ _ _
      _ = dotF d q v * dotF d q v + normSqF d q * normSqF d (perpF d q v) := by
            rw [fmul_comm (normSqF d q) ((dotF d q v * dotF d q v) / normSqF d q),
                fdiv_mul_cancel _ (fne_of_gt hq)]
  rw [hmul, fadd_comm, fadd_sub_cancel]

/-! ## 3. Landmark 1 — Square-Root-Free `IVF` Cluster & `PQ`/`ADC` Residual Pruning -/

/-- Exact square-root-free `PQ`/`ADC` residual pruning (non-strict bound `≤ τ`). -/
theorem pq_adc_exact_prune_sq (d : Nat) (u x x_hat : Fin d → α) {R2 τ : α}
    (hres : distSqF d x x_hat ≤ R2)
    (hlt : dotF d u x_hat < τ)
    (hcert : normSqF d u * R2 ≤ (τ - dotF d u x_hat) * (τ - dotF d u x_hat)) :
    dotF d u x ≤ τ := by
  have hdiff : dotF d u x - dotF d u x_hat = dotF d u (fun i => x i - x_hat i) :=
    (dotF_sub_right d u x x_hat).symm
  have hcs : (dotF d u x - dotF d u x_hat) * (dotF d u x - dotF d u x_hat) ≤
      normSqF d u * R2 := by
    rw [hdiff]
    exact fle_trans (cauchy_schwarz_sq d u (fun i => x i - x_hat i))
      (fmul_le_mul_of_nonneg_left hres (normSqF_nonneg d u))
  have hsq : (dotF d u x - dotF d u x_hat) * (dotF d u x - dotF d u x_hat) ≤
      (τ - dotF d u x_hat) * (τ - dotF d u x_hat) := fle_trans hcs hcert
  have hmargin : (0 : α) ≤ τ - dotF d u x_hat := fle_of_lt (fsub_pos_of_lt hlt)
  have hle := fle_of_sq_le_sq hmargin hsq
  have hadd := fadd_le_add_right hle (dotF d u x_hat)
  rw [fsub_add_cancel, fsub_add_cancel] at hadd
  exact hadd

/-- Exact square-root-free `PQ`/`ADC` residual pruning (strict bound `< τ`). -/
theorem pq_adc_exact_prune_sq_strict (d : Nat) (u x x_hat : Fin d → α) {R2 τ : α}
    (hres : distSqF d x x_hat ≤ R2)
    (hlt : dotF d u x_hat < τ)
    (hcert : normSqF d u * R2 < (τ - dotF d u x_hat) * (τ - dotF d u x_hat)) :
    dotF d u x < τ := by
  have hdiff : dotF d u x - dotF d u x_hat = dotF d u (fun i => x i - x_hat i) :=
    (dotF_sub_right d u x x_hat).symm
  have hcs : (dotF d u x - dotF d u x_hat) * (dotF d u x - dotF d u x_hat) ≤
      normSqF d u * R2 := by
    rw [hdiff]
    exact fle_trans (cauchy_schwarz_sq d u (fun i => x i - x_hat i))
      (fmul_le_mul_of_nonneg_left hres (normSqF_nonneg d u))
  have hsq : (dotF d u x - dotF d u x_hat) * (dotF d u x - dotF d u x_hat) <
      (τ - dotF d u x_hat) * (τ - dotF d u x_hat) := flt_of_le_of_lt hcs hcert
  have hmargin : (0 : α) ≤ τ - dotF d u x_hat := fle_of_lt (fsub_pos_of_lt hlt)
  have hlt' := flt_of_sq_lt_sq hmargin hsq
  have hadd := fadd_lt_add_right hlt' (dotF d u x_hat)
  rw [fsub_add_cancel, fsub_add_cancel] at hadd
  exact hadd

/-- Exact `O(1)` `IVF` cluster pruning: skips every vector `x` in the `R_C`-ball around `c`. -/
theorem ivf_cluster_exact_prune_sq (d : Nat) (u c : Fin d → α) {R2 τ : α}
    (hlt : dotF d u c < τ)
    (hcert : normSqF d u * R2 < (τ - dotF d u c) * (τ - dotF d u c)) :
    ∀ x : Fin d → α, distSqF d x c ≤ R2 → dotF d u x < τ :=
  fun x hx => pq_adc_exact_prune_sq_strict d u x c hx hlt hcert

/-- Exact `IVF` cluster pruning specialized to a finite cluster list `xs : Fin N → Fin d → α`. -/
theorem ivf_cluster_fin_prune_sq (d N : Nat) (u c : Fin d → α) (xs : Fin N → Fin d → α)
    {R2 τ : α}
    (hball : ∀ j : Fin N, distSqF d (xs j) c ≤ R2)
    (hlt : dotF d u c < τ)
    (hcert : normSqF d u * R2 < (τ - dotF d u c) * (τ - dotF d u c)) :
    ∀ j : Fin N, dotF d u (xs j) < τ :=
  fun j => ivf_cluster_exact_prune_sq d u c hlt hcert (xs j) (hball j)

/-- Query-adaptive weighted subspace `PQ` Cauchy–Schwarz inequality over `M` disjoint subspaces
with positive weights `w m > 0`, strictly tightening uniform-radius bounds on skewed queries. -/
theorem pq_subspace_weighted_cs_sq (M dSub : Nat)
    (u δ : Fin M → Fin dSub → α) (R2 w : Fin M → α)
    (hres : ∀ m : Fin M, normSqF dSub (δ m) ≤ R2 m)
    (hw : ∀ m : Fin M, (0 : α) < w m) :
    sumFinF M (fun m => dotF dSub (u m) (δ m)) *
      sumFinF M (fun m => dotF dSub (u m) (δ m)) ≤
    sumFinF M (fun m => w m * normSqF dSub (u m)) *
      sumFinF M (fun m => R2 m / w m) := by
  let A : α := sumFinF M (fun m => w m * normSqF dSub (u m))
  let B : α := sumFinF M (fun m => R2 m / w m)
  let S : α := sumFinF M (fun m => dotF dSub (u m) (δ m))
  have hA_nn : (0 : α) ≤ A :=
    sumFinF_nonneg M (fun m => fmul_nonneg (fle_of_lt (hw m)) (normSqF_nonneg dSub (u m)))
  have hB_nn : (0 : α) ≤ B :=
    sumFinF_nonneg M (fun m =>
      fdiv_nonneg (fle_trans (normSqF_nonneg dSub (δ m)) (hres m)) (hw m))
  cases Classical.em (A = (0 : α)) with
  | inl hA0 =>
    have hterms := sumFinF_eq_zero_of_nonneg M
      (fun m => fmul_nonneg (fle_of_lt (hw m)) (normSqF_nonneg dSub (u m))) hA0
    have hS0 : S = (0 : α) := by
      change sumFinF M (fun m => dotF dSub (u m) (δ m)) = (0 : α)
      rw [← sumFinF_zero_fn (α := α) M]
      refine sumFinF_congr M (fun m => ?_)
      have hwm := hterms m
      have hun0 : normSqF dSub (u m) = (0 : α) := by
        apply fmul_right_cancel (fne_of_gt (hw m))
        rw [fmul_comm, hwm, fzero_mul]
      exact dotF_eq_zero_of_normSqF_eq_zero dSub hun0 (δ m)
    change S * S ≤ A * B
    rw [hS0, hA0, fzero_mul, fzero_mul]
    exact fle_refl (0 : α)
  | inr hAne =>
    have hA_pos : (0 : α) < A := by
      rw [flt_iff]
      exact ⟨hA_nn, fun hle => hAne (fle_antisymm hle hA_nn)⟩
    let t : α := S / A
    have hquad_term : ∀ m : Fin M,
        (0 : α) ≤ (t * t) * (w m * normSqF dSub (u m)) -
          fOfNat 2 * t * dotF dSub (u m) (δ m) + R2 m / w m := by
      intro m
      have hwm := hw m
      have hwm_ne := fne_of_gt hwm
      have hnn : (0 : α) ≤
          normSqF dSub (fun i => (t * w m) * u m i - δ m i) / w m :=
        fdiv_nonneg (normSqF_nonneg dSub _) hwm
      rw [normSqF_sub, normSqF_smul, dotF_smul_left, fadd_div, fsub_div] at hnn
      have h1 : ((t * w m) * (t * w m)) * normSqF dSub (u m) / w m =
          (t * t) * (w m * normSqF dSub (u m)) := by
        have hre : ((t * w m) * (t * w m)) * normSqF dSub (u m) =
            ((t * t) * (w m * normSqF dSub (u m))) * w m := by
          rw [fmul_assoc t (w m), fmul_left_comm (w m) t (w m), ← fmul_assoc t t,
              fmul_assoc (t * t) (w m * w m), fmul_assoc (w m) (w m),
              fmul_comm (w m) (normSqF dSub (u m)), ← fmul_assoc (w m) (normSqF dSub (u m)) (w m),
              ← fmul_assoc (t * t), fmul_comm (normSqF dSub (u m)) (w m)]
        rw [hre, fmul_div_cancel _ hwm_ne]
      have h2 : fOfNat 2 * ((t * w m) * dotF dSub (u m) (δ m)) / w m =
          fOfNat 2 * t * dotF dSub (u m) (δ m) := by
        have hre : fOfNat 2 * ((t * w m) * dotF dSub (u m) (δ m)) =
            (fOfNat 2 * t * dotF dSub (u m) (δ m)) * w m := by
          rw [fmul_assoc t (w m), fmul_comm (w m) (dotF dSub (u m) (δ m)),
              ← fmul_assoc t (dotF dSub (u m) (δ m)) (w m), ← fmul_assoc (fOfNat 2),
              ← fmul_assoc (fOfNat 2) t]
        rw [hre, fmul_div_cancel _ hwm_ne]
      rw [h1, h2] at hnn
      have h3 : normSqF dSub (δ m) / w m ≤ R2 m / w m :=
        fdiv_le_div_of_nonneg_right (hres m) hwm
      exact fle_trans hnn (fadd_le_add_left h3 _)
    have hsum_nn : (0 : α) ≤
        sumFinF M (fun m => (t * t) * (w m * normSqF dSub (u m)) -
          fOfNat 2 * t * dotF dSub (u m) (δ m) + R2 m / w m) :=
      sumFinF_nonneg M hquad_term
    rw [sumFinF_add, sumFinF_sub, sumFinF_mul_left, sumFinF_mul_left] at hsum_nn
    have hval : (t * t) * A - fOfNat 2 * t * S + B = B - (S * S) / A := by
      have h2 : fOfNat (α := α) 2 = (1 : α) + (1 : α) := by
        change ((0 : α) + (1 : α)) + (1 : α) = (1 : α) + (1 : α)
        rw [fzero_add]
      have ht1 : (t * t) * A = (S * S) / A := by
        show ((S / A) * (S / A)) * A = (S * S) / A
        rw [fmul_assoc (S / A), fdiv_mul_cancel S (fne_of_gt hA_pos),
            fmul_comm (S / A) S, fmul_div_assoc]
      have ht2 : fOfNat 2 * t * S = (S * S) / A + (S * S) / A := by
        show fOfNat 2 * (S / A) * S = (S * S) / A + (S * S) / A
        rw [h2, fright_distrib, fone_mul, fright_distrib, fmul_comm (S / A) S, fmul_div_assoc]
      rw [ht1, ht2]
      rw [fsub_eq_add_neg, fneg_add, ← fadd_assoc, fadd_neg_cancel, fzero_add, fadd_comm,
          ← fsub_eq_add_neg]
    change (0 : α) ≤ (t * t) * A - fOfNat 2 * t * S + B at hsum_nn
    rw [hval] at hsum_nn
    have hdiv_le : (S * S) / A ≤ B := fle_of_sub_nonneg hsum_nn
    have hmul_le := fmul_le_mul_of_nonneg_right hdiv_le (fle_of_lt hA_pos)
    rw [fdiv_mul_cancel _ (fne_of_gt hA_pos), fmul_comm B A] at hmul_le
    exact hmul_le

/-- Query-adaptive weighted subspace `PQ` pruning certificate. -/
theorem pq_subspace_weighted_prune_sq (M dSub : Nat)
    (u δ : Fin M → Fin dSub → α) (R2 w : Fin M → α) {s_hat τ : α}
    (hres : ∀ m : Fin M, normSqF dSub (δ m) ≤ R2 m)
    (hw : ∀ m : Fin M, (0 : α) < w m)
    (hlt : s_hat < τ)
    (hcert : sumFinF M (fun m => w m * normSqF dSub (u m)) *
        sumFinF M (fun m => R2 m / w m) < (τ - s_hat) * (τ - s_hat)) :
    s_hat + sumFinF M (fun m => dotF dSub (u m) (δ m)) < τ := by
  have hsq := flt_of_le_of_lt (pq_subspace_weighted_cs_sq M dSub u δ R2 w hres hw) hcert
  have hlt' := flt_of_sq_lt_sq (fle_of_lt (fsub_pos_of_lt hlt)) hsq
  have hadd := fadd_lt_add_left hlt' s_hat
  rw [fadd_comm s_hat (τ - s_hat), fsub_add_cancel] at hadd
  exact hadd

/-! ## 4. Landmark 2 — `RaBitQ` Orthogonal-Projection Pythagorean Tightening -/

/-- Exact `RaBitQ` projected inner-product estimate `⟨u, c⟩ + ⟨u, q⟩ ⟨r, q⟩ / ‖q‖²`. -/
def rabitqEst (d : Nat) (u c r q : Fin d → α) : α :=
  dotF d u c + (dotF d u q * dotF d r q) / normSqF d q

/-- Exact orthogonal residual identity: `⟨u, x⟩ - s_rabitq = ⟨u_⊥, r_⊥⟩`. -/
theorem rabitq_residual_decomp (d : Nat) (u c x q : Fin d → α)
    (hq : (0 : α) < normSqF d q) :
    dotF d u x - rabitqEst d u c (fun i => x i - c i) q =
      dotF d (perpF d q u) (perpF d q (fun i => x i - c i)) := by
  let r : Fin d → α := fun i => x i - c i
  have hux : dotF d u x = dotF d u c + dotF d u r := by
    have hx : dotF d u x = dotF d u (fun i => c i + r i) := by
      unfold dotF
      refine sumFinF_congr d (fun i => ?_)
      dsimp only [r]
      rw [fadd_comm (c i), fsub_add_cancel]
    rw [hx, dotF_add_right]
  have hur : dotF d u r =
      (dotF d u q * dotF d r q) / normSqF d q + dotF d (perpF d q u) (perpF d q r) := by
    have hu_eq : dotF d u r =
        dotF d (fun i => projF d q u i + perpF d q u i)
               (fun i => projF d q r i + perpF d q r i) := by
      unfold dotF
      refine sumFinF_congr d (fun i => ?_)
      dsimp only
      rw [← ortho_proj_decomp d q u i, ← ortho_proj_decomp d q r i]
    rw [hu_eq, dotF_add_left, dotF_add_right, dotF_add_right]
    rw [dotF_proj_perp_eq_zero d hq u r, dotF_comm d (perpF d q u) (projF d q r),
        dotF_proj_perp_eq_zero d hq r u, fadd_zero, fzero_add]
    have hproj : dotF d (projF d q u) (projF d q r) =
        (dotF d u q * dotF d r q) / normSqF d q := by
      unfold projF
      rw [dotF_smul_left, dotF_smul_right, dotF_comm d q u, dotF_comm d q r]
      change (dotF d u q / normSqF d q) * ((dotF d r q / normSqF d q) * normSqF d q) =
        (dotF d u q * dotF d r q) / normSqF d q
      rw [fdiv_mul_cancel _ (fne_of_gt hq), fdiv_eq_mul_inv, fdiv_eq_mul_inv,
          fmul_right_comm (dotF d u q) (LinOrdField.inv (normSqF d q)) (dotF d r q)]
    rw [hproj]
  unfold rabitqEst
  change dotF d u x - (dotF d u c + (dotF d u q * dotF d r q) / normSqF d q) =
    dotF d (perpF d q u) (perpF d q r)
  rw [hux, hur, ← fadd_assoc, fadd_comm (dotF d u c + (dotF d u q * dotF d r q) / normSqF d q),
      fadd_sub_cancel]

/-- Exact `RaBitQ` Pythagorean error bound `(⟨u, x⟩ - s_rabitq)² ≤ ‖u_⊥‖² ‖r_⊥‖²`. -/
theorem rabitq_exact_pythagorean_bound (d : Nat) (u c x q : Fin d → α)
    (hq : (0 : α) < normSqF d q) :
    (dotF d u x - rabitqEst d u c (fun i => x i - c i) q) *
      (dotF d u x - rabitqEst d u c (fun i => x i - c i) q) ≤
    normSqF d (perpF d q u) * normSqF d (perpF d q (fun i => x i - c i)) := by
  rw [rabitq_residual_decomp d u c x q hq]
  exact cauchy_schwarz_sq d (perpF d q u) (perpF d q (fun i => x i - c i))

/-- Strict tightening: whenever `⟨q, u⟩ ≠ 0` and `‖r_⊥‖² > 0`, `RaBitQ` orthogonal projection
strictly beats unprojected Cauchy–Schwarz (`‖u_⊥‖² ‖r_⊥‖² < ‖u‖² ‖r_⊥‖²`). -/
theorem rabitq_strictly_tighter_than_unprojected (d : Nat) (u r q : Fin d → α)
    (hq : (0 : α) < normSqF d q)
    (huq : dotF d q u ≠ (0 : α))
    (hrperp : (0 : α) < normSqF d (perpF d q r)) :
    normSqF d (perpF d q u) * normSqF d (perpF d q r) <
      normSqF d u * normSqF d (perpF d q r) :=
  fmul_lt_mul_of_pos_right (normSqF_perp_lt_of_dot_ne_zero d hq huq) hrperp

/-- Division-free cleared-denominator `RaBitQ` exact pruning theorem (ZERO division!). -/
theorem rabitq_exact_prune_cleared (d : Nat) (u c x q : Fin d → α) {U2 R2 τ : α}
    (hq : (0 : α) < normSqF d q)
    (hu2 : normSqF d u ≤ U2)
    (hr2 : distSqF d x c ≤ R2)
    (hmargin : (0 : α) < normSqF d q * (τ - dotF d u c) -
      dotF d u q * dotF d (fun i => x i - c i) q)
    (hcert :
      (normSqF d q * U2 - dotF d u q * dotF d u q) *
        (normSqF d q * R2 - dotF d (fun i => x i - c i) q * dotF d (fun i => x i - c i) q) <
      (normSqF d q * (τ - dotF d u c) - dotF d u q * dotF d (fun i => x i - c i) q) *
        (normSqF d q * (τ - dotF d u c) - dotF d u q * dotF d (fun i => x i - c i) q)) :
    dotF d u x < τ := by
  let r : Fin d → α := fun i => x i - c i
  let Q2 : α := normSqF d q
  let Uq : α := dotF d u q
  let Rq : α := dotF d r q
  let Uc : α := dotF d u c
  have hQ2_pos : (0 : α) < Q2 := hq
  have hQ2_ne : Q2 ≠ (0 : α) := fne_of_gt hQ2_pos
  have hmul_err : Q2 * (dotF d u x - rabitqEst d u c r q) = Q2 * (dotF d u x - Uc) - Uq * Rq := by
    unfold rabitqEst
    change Q2 * (dotF d u x - (Uc + (Uq * Rq) / Q2)) = Q2 * (dotF d u x - Uc) - Uq * Rq
    rw [fmul_sub, fleft_distrib, fmul_comm Q2 ((Uq * Rq) / Q2), fdiv_mul_cancel _ hQ2_ne,
        fmul_sub, fsub_eq_add_neg (Q2 * dotF d u x), fneg_add, ← fadd_assoc,
        ← fsub_eq_add_neg, ← fsub_eq_add_neg]
  have hpy := rabitq_exact_pythagorean_bound d u c x q hq
  have hsq_scaled :
      (Q2 * (dotF d u x - Uc) - Uq * Rq) * (Q2 * (dotF d u x - Uc) - Uq * Rq) ≤
      (Q2 * normSqF d (perpF d q u)) * (Q2 * normSqF d (perpF d q r)) := by
    have hL : (Q2 * (dotF d u x - Uc) - Uq * Rq) * (Q2 * (dotF d u x - Uc) - Uq * Rq) =
        (Q2 * Q2) * ((dotF d u x - rabitqEst d u c r q) * (dotF d u x - rabitqEst d u c r q)) := by
      rw [← hmul_err, fmul_assoc Q2, fmul_left_comm (dotF d u x - rabitqEst d u c r q) Q2,
          ← fmul_assoc Q2 Q2]
    have hR : (Q2 * normSqF d (perpF d q u)) * (Q2 * normSqF d (perpF d q r)) =
        (Q2 * Q2) * (normSqF d (perpF d q u) * normSqF d (perpF d q r)) := by
      rw [fmul_assoc Q2, fmul_left_comm (normSqF d (perpF d q u)) Q2, ← fmul_assoc Q2 Q2]
    rw [hL, hR]
    exact fmul_le_mul_of_nonneg_left hpy (fsq_nonneg Q2)
  have hPu_eq : Q2 * normSqF d (perpF d q u) = Q2 * normSqF d u - Uq * Uq := by
    have h := mul_normSqF_perp_eq d hq u
    rw [dotF_comm d q u] at h
    exact h
  have hPr_eq : Q2 * normSqF d (perpF d q r) = Q2 * normSqF d r - Rq * Rq := by
    have h := mul_normSqF_perp_eq d hq r
    rw [dotF_comm d q r] at h
    exact h
  have hPu_nn : (0 : α) ≤ Q2 * normSqF d u - Uq * Uq := by
    rw [← hPu_eq]
    exact fmul_nonneg (fle_of_lt hQ2_pos) (normSqF_nonneg d _)
  have hPr_nn : (0 : α) ≤ Q2 * normSqF d r - Rq * Rq := by
    rw [← hPr_eq]
    exact fmul_nonneg (fle_of_lt hQ2_pos) (normSqF_nonneg d _)
  have hPu_le : Q2 * normSqF d u - Uq * Uq ≤ Q2 * U2 - Uq * Uq :=
    fsub_le_sub_right (fmul_le_mul_of_nonneg_left hu2 (fle_of_lt hQ2_pos)) _
  have hPr_le : Q2 * normSqF d r - Rq * Rq ≤ Q2 * R2 - Rq * Rq :=
    fsub_le_sub_right (fmul_le_mul_of_nonneg_left hr2 (fle_of_lt hQ2_pos)) _
  have hprod_le :
      (Q2 * normSqF d u - Uq * Uq) * (Q2 * normSqF d r - Rq * Rq) ≤
      (Q2 * U2 - Uq * Uq) * (Q2 * R2 - Rq * Rq) :=
    fle_trans (fmul_le_mul_of_nonneg_right hPu_le hPr_nn)
      (fmul_le_mul_of_nonneg_left hPr_le (fle_trans hPu_nn hPu_le))
  rw [hPu_eq, hPr_eq] at hsq_scaled
  have hlt_sq := flt_of_le_of_lt (fle_trans hsq_scaled hprod_le) hcert
  have hlt_lin := flt_of_sq_lt_sq (fle_of_lt hmargin) hlt_sq
  have h1 := fadd_lt_add_right hlt_lin (Uq * Rq)
  rw [fsub_add_cancel, fsub_add_cancel] at h1
  have h2 := flt_of_mul_lt_mul_left h1 hQ2_pos
  have h3 := fadd_lt_add_right h2 Uc
  rw [fsub_add_cancel, fsub_add_cancel] at h3
  exact h3

/-- Exact zero-slack sharpness: when residual `x - c` is parallel to `q`, `perpF = 0` and
`⟨u, x⟩ = s_rabitq` identically. -/
theorem rabitq_parallel_exact_zero_slack (d : Nat) (u c x q : Fin d → α) (lam : α)
    (hq : (0 : α) < normSqF d q)
    (hpar : ∀ i : Fin d, x i - c i = lam * q i) :
    normSqF d (perpF d q (fun i => x i - c i)) = (0 : α) ∧
      dotF d u x = rabitqEst d u c (fun i => x i - c i) q := by
  let r : Fin d → α := fun i => x i - c i
  have hdot : dotF d q r = lam * normSqF d q := by
    have hr : dotF d q r = dotF d q (fun i => lam * q i) := by
      unfold dotF
      refine sumFinF_congr d (fun i => ?_)
      dsimp only [r]
      rw [hpar i]
    rw [hr, dotF_smul_right]
    rfl
  have hperp_zero : ∀ i : Fin d, perpF d q r i = (0 : α) := by
    intro i
    unfold perpF projF
    rw [hdot, fmul_div_cancel lam (fne_of_gt hq)]
    change x i - c i - lam * q i = (0 : α)
    rw [hpar i, fsub_self]
  have hnorm0 : normSqF d (perpF d q r) = (0 : α) := by
    unfold normSqF dotF
    rw [← sumFinF_zero_fn (α := α) d]
    refine sumFinF_congr d (fun i => ?_)
    rw [hperp_zero i, fmul_zero]
  have hdiff0 : dotF d u x - rabitqEst d u c r q = (0 : α) := by
    rw [rabitq_residual_decomp d u c x q hq, dotF_comm]
    exact dotF_eq_zero_of_normSqF_eq_zero d hnorm0 (perpF d q u)
  have heq : dotF d u x = rabitqEst d u c r q := by
    calc
      dotF d u x = (dotF d u x - rabitqEst d u c r q) + rabitqEst d u c r q :=
        (fsub_add_cancel _ _).symm
      _ = (0 : α) + rabitqEst d u c r q := by rw [hdiff0]
      _ = rabitqEst d u c r q := fzero_add _
  exact ⟨hnorm0, heq⟩

/-! ## 5. Landmark 3 — Square-Root-Free Squared Reverse-Triangle `L_2` `k`-NN Pruning -/

/-- Exact square-root-free squared reverse-triangle `L_2` `k`-NN pruning theorem:
`distSqF d x c ≤ R2`, `0 ≤ D2`, `D2 + R2 < distSqF d u c`, and
`4 * D2 * R2 < (distSqF d u c - D2 - R2)²` imply `D2 < distSqF d u x` (ZERO `sqrt`!). -/
theorem l2_reverse_triangle_sq_prune (d : Nat) (u c x : Fin d → α) {R2 D2 : α}
    (hr : distSqF d x c ≤ R2)
    (hD : (0 : α) ≤ D2)
    (hguard : D2 + R2 < distSqF d u c)
    (hsq : fOfNat 4 * D2 * R2 <
      (distSqF d u c - D2 - R2) * (distSqF d u c - D2 - R2)) :
    D2 < distSqF d u x := by
  let a : Fin d → α := fun i => u i - x i
  let b : Fin d → α := fun i => x i - c i
  have huc : distSqF d u c = distSqF d u x + fOfNat 2 * dotF d a b + distSqF d x c := by
    have hsum : distSqF d u c = normSqF d (fun i => a i + b i) := by
      unfold distSqF normSqF dotF
      refine sumFinF_congr d (fun i => ?_)
      dsimp only [a, b]
      have h1 : u i - c i = (u i - x i) + (x i - c i) := by
        rw [fsub_eq_add_neg (u i) (x i), fsub_eq_add_neg (x i) (c i), fadd_assoc,
            ← fadd_assoc (-(x i)) (x i) (-(c i)), fneg_add_cancel, fzero_add, ← fsub_eq_add_neg]
      rw [h1]
    rw [hsum, normSqF_add]
    rfl
  have hdiff : distSqF d u c - distSqF d u x - distSqF d x c = fOfNat 2 * dotF d a b := by
    rw [huc, fadd_right_comm (distSqF d u x) (fOfNat 2 * dotF d a b) (distSqF d x c),
        fsub_eq_add_neg (distSqF d u x + distSqF d x c + fOfNat 2 * dotF d a b),
        fadd_comm (distSqF d u x + distSqF d x c) (fOfNat 2 * dotF d a b),
        fadd_assoc (fOfNat 2 * dotF d a b),
        fadd_comm (distSqF d u x) (distSqF d x c),
        fadd_assoc (distSqF d x c), fadd_neg_cancel, fadd_zero, fadd_sub_cancel]
  have h4 : fOfNat (α := α) 2 * fOfNat (α := α) 2 = fOfNat 4 := (fOfNat_mul 2 2).symm
  have hcs4 : (distSqF d u c - distSqF d u x - distSqF d x c) *
      (distSqF d u c - distSqF d u x - distSqF d x c) ≤
      fOfNat 4 * distSqF d u x * distSqF d x c := by
    rw [hdiff, fmul_assoc (fOfNat 2), fmul_left_comm (dotF d a b) (fOfNat 2),
        ← fmul_assoc (fOfNat 2) (fOfNat 2), h4, fmul_assoc (fOfNat 4)]
    exact fmul_le_mul_of_nonneg_left (cauchy_schwarz_sq d a b) (fOfNat_nonneg 4)
  cases fle_total (distSqF d u x) D2 with
  | inr hge =>
    cases Classical.em (D2 = distSqF d u x) with
    | inl heq =>
      have hux_le : distSqF d u x ≤ D2 := by rw [← heq]; exact fle_refl D2
      have hsum_le : distSqF d u x + distSqF d x c ≤ D2 + R2 := fadd_le_add hux_le hr
      have hpos : (0 : α) ≤ distSqF d u c - D2 - R2 := by
        have h1 : (0 : α) ≤ distSqF d u c - (D2 + R2) := fle_of_lt (fsub_pos_of_lt hguard)
        rw [fsub_eq_add_neg (distSqF d u c) (D2 + R2), fneg_add, ← fadd_assoc,
            ← fsub_eq_add_neg, ← fsub_eq_add_neg] at h1
        exact h1
      have hmargin_le : distSqF d u c - D2 - R2 ≤ distSqF d u c - distSqF d u x - distSqF d x c := by
        have h1 : distSqF d u c - (D2 + R2) ≤ distSqF d u c - (distSqF d u x + distSqF d x c) :=
          fsub_le_sub (fle_refl _) hsum_le
        rw [fsub_eq_add_neg (distSqF d u c) (D2 + R2), fneg_add, ← fadd_assoc,
            ← fsub_eq_add_neg, ← fsub_eq_add_neg,
            fsub_eq_add_neg (distSqF d u c) (distSqF d u x + distSqF d x c), fneg_add,
            ← fadd_assoc, ← fsub_eq_add_neg, ← fsub_eq_add_neg] at h1
        exact h1
      have hsq_le : (distSqF d u c - D2 - R2) * (distSqF d u c - D2 - R2) ≤
          (distSqF d u c - distSqF d u x - distSqF d x c) *
            (distSqF d u c - distSqF d u x - distSqF d x c) :=
        fle_trans (fmul_le_mul_of_nonneg_right hmargin_le hpos)
          (fmul_le_mul_of_nonneg_left hmargin_le (fle_trans hpos hmargin_le))
      have hprod_le : fOfNat 4 * distSqF d u x * distSqF d x c ≤ fOfNat 4 * D2 * R2 := by
        have h1 : fOfNat 4 * distSqF d u x ≤ fOfNat 4 * D2 :=
          fmul_le_mul_of_nonneg_left hux_le (fOfNat_nonneg 4)
        exact fle_trans (fmul_le_mul_of_nonneg_right h1 (distSqF_nonneg d x c))
          (fmul_le_mul_of_nonneg_left hr (fmul_nonneg (fOfNat_nonneg 4) hD))
      exact False.elim (fnot_le_of_lt hsq (fle_trans hsq_le (fle_trans hcs4 hprod_le)))
    | inr hne =>
      rw [flt_iff]
      exact ⟨hge, fun hle => hne (fle_antisymm hge hle)⟩
  | inl hux_le =>
    have hsum_le : distSqF d u x + distSqF d x c ≤ D2 + R2 := fadd_le_add hux_le hr
    have hpos : (0 : α) ≤ distSqF d u c - D2 - R2 := by
      have h1 : (0 : α) ≤ distSqF d u c - (D2 + R2) := fle_of_lt (fsub_pos_of_lt hguard)
      rw [fsub_eq_add_neg (distSqF d u c) (D2 + R2), fneg_add, ← fadd_assoc,
          ← fsub_eq_add_neg, ← fsub_eq_add_neg] at h1
      exact h1
    have hmargin_le : distSqF d u c - D2 - R2 ≤ distSqF d u c - distSqF d u x - distSqF d x c := by
      have h1 : distSqF d u c - (D2 + R2) ≤ distSqF d u c - (distSqF d u x + distSqF d x c) :=
        fsub_le_sub (fle_refl _) hsum_le
      rw [fsub_eq_add_neg (distSqF d u c) (D2 + R2), fneg_add, ← fadd_assoc,
          ← fsub_eq_add_neg, ← fsub_eq_add_neg,
          fsub_eq_add_neg (distSqF d u c) (distSqF d u x + distSqF d x c), fneg_add,
          ← fadd_assoc, ← fsub_eq_add_neg, ← fsub_eq_add_neg] at h1
      exact h1
    have hsq_le : (distSqF d u c - D2 - R2) * (distSqF d u c - D2 - R2) ≤
        (distSqF d u c - distSqF d u x - distSqF d x c) *
          (distSqF d u c - distSqF d u x - distSqF d x c) :=
      fle_trans (fmul_le_mul_of_nonneg_right hmargin_le hpos)
        (fmul_le_mul_of_nonneg_left hmargin_le (fle_trans hpos hmargin_le))
    have hprod_le : fOfNat 4 * distSqF d u x * distSqF d x c ≤ fOfNat 4 * D2 * R2 := by
      have h1 : fOfNat 4 * distSqF d u x ≤ fOfNat 4 * D2 :=
        fmul_le_mul_of_nonneg_left hux_le (fOfNat_nonneg 4)
      exact fle_trans (fmul_le_mul_of_nonneg_right h1 (distSqF_nonneg d x c))
        (fmul_le_mul_of_nonneg_left hr (fmul_nonneg (fOfNat_nonneg 4) hD))
    exact False.elim (fnot_le_of_lt hsq (fle_trans hsq_le (fle_trans hcs4 hprod_le)))

/-- Elementary squared triangle upper bound: `‖u - x‖² ≤ 2 (‖u - c‖² + ‖x - c‖²)`. -/
theorem l2_triangle_sq_upper_bound (d : Nat) (u c x : Fin d → α) :
    distSqF d u x ≤ fOfNat 2 * (distSqF d u c + distSqF d x c) := by
  let a : Fin d → α := fun i => u i - c i
  let b : Fin d → α := fun i => c i - x i
  have hux : distSqF d u x = normSqF d a + fOfNat 2 * dotF d a b + normSqF d b := by
    have hsum : distSqF d u x = normSqF d (fun i => a i + b i) := by
      unfold distSqF normSqF dotF
      refine sumFinF_congr d (fun i => ?_)
      dsimp only [a, b]
      have h1 : u i - x i = (u i - c i) + (c i - x i) := by
        rw [fsub_eq_add_neg (u i) (c i), fsub_eq_add_neg (c i) (x i), fadd_assoc,
            ← fadd_assoc (-(c i)) (c i) (-(x i)), fneg_add_cancel, fzero_add, ← fsub_eq_add_neg]
      rw [h1]
    rw [hsum, normSqF_add]
  have hnn : (0 : α) ≤ normSqF d a - fOfNat 2 * dotF d a b + normSqF d b := by
    rw [← normSqF_sub]
    exact normSqF_nonneg d _
  have h2ab : fOfNat 2 * dotF d a b ≤ normSqF d a + normSqF d b := by
    apply fle_of_sub_nonneg
    rw [fsub_eq_add_neg, fadd_right_comm (normSqF d a) (normSqF d b), ← fsub_eq_add_neg]
    exact hnn
  have h2 : fOfNat (α := α) 2 = (1 : α) + (1 : α) := by
    change ((0 : α) + (1 : α)) + (1 : α) = (1 : α) + (1 : α)
    rw [fzero_add]
  have hbc : normSqF d b = distSqF d x c := distSqF_comm d c x
  have hac : normSqF d a = distSqF d u c := rfl
  have hre2 : distSqF d u c + (distSqF d u c + distSqF d x c) + distSqF d x c =
      fOfNat 2 * (distSqF d u c + distSqF d x c) := by
    rw [h2, fright_distrib, fone_mul, fadd_assoc (distSqF d u c) (distSqF d u c + distSqF d x c) (distSqF d x c),
        fadd_left_comm (distSqF d u c) (distSqF d u c + distSqF d x c) (distSqF d x c),
        fadd_comm (distSqF d u c + distSqF d x c)]
  have hle' := fadd_le_add_right (fadd_le_add_left h2ab (distSqF d u c)) (distSqF d x c)
  rw [hbc, hac, hre2] at hle'
  rw [hux, hbc, hac]
  exact hle'

/-- Sharp algebraic squared triangle upper bound: `‖u - c‖² + R² ≤ D²` and
`4 ‖u - c‖² R² ≤ (D² - ‖u - c‖² - R²)²` imply `‖u - x‖² ≤ D²` (ZERO `sqrt`!). -/
theorem l2_triangle_sq_exact_upper (d : Nat) (u c x : Fin d → α) {R2 D2 : α}
    (hr : distSqF d x c ≤ R2)
    (hguard : distSqF d u c + R2 ≤ D2)
    (hsq : fOfNat 4 * distSqF d u c * R2 ≤
      (D2 - distSqF d u c - R2) * (D2 - distSqF d u c - R2)) :
    distSqF d u x ≤ D2 := by
  let a : Fin d → α := fun i => u i - c i
  let b : Fin d → α := fun i => c i - x i
  have hux : distSqF d u x = distSqF d u c + fOfNat 2 * dotF d a b + distSqF d x c := by
    have hsum : distSqF d u x = normSqF d (fun i => a i + b i) := by
      unfold distSqF normSqF dotF
      refine sumFinF_congr d (fun i => ?_)
      dsimp only [a, b]
      have h1 : u i - x i = (u i - c i) + (c i - x i) := by
        rw [fsub_eq_add_neg (u i) (c i), fsub_eq_add_neg (c i) (x i), fadd_assoc,
            ← fadd_assoc (-(c i)) (c i) (-(x i)), fneg_add_cancel, fzero_add, ← fsub_eq_add_neg]
      rw [h1]
    rw [hsum, normSqF_add]
    have hbc : normSqF d b = distSqF d x c := distSqF_comm d c x
    rw [hbc]
    rfl
  have h4 : fOfNat (α := α) 2 * fOfNat (α := α) 2 = fOfNat 4 := (fOfNat_mul 2 2).symm
  have hcs4 : (fOfNat 2 * dotF d a b) * (fOfNat 2 * dotF d a b) ≤
      fOfNat 4 * distSqF d u c * R2 := by
    rw [fmul_assoc (fOfNat 2), fmul_left_comm (dotF d a b) (fOfNat 2),
        ← fmul_assoc (fOfNat 2) (fOfNat 2), h4, fmul_assoc (fOfNat 4)]
    have hbc : normSqF d b = distSqF d x c := distSqF_comm d c x
    have h1 := cauchy_schwarz_sq d a b
    rw [hbc] at h1
    exact fmul_le_mul_of_nonneg_left
      (fle_trans h1 (fmul_le_mul_of_nonneg_left hr (distSqF_nonneg d u c)))
      (fOfNat_nonneg 4)
  have hmargin_nn : (0 : α) ≤ D2 - distSqF d u c - R2 := by
    have h1 := fsub_nonneg_of_le hguard
    rw [fsub_eq_add_neg D2 (distSqF d u c + R2), fneg_add, ← fadd_assoc,
        ← fsub_eq_add_neg, ← fsub_eq_add_neg] at h1
    exact h1
  have hlin := fle_of_sq_le_sq hmargin_nn (fle_trans hcs4 hsq)
  rw [hux]
  have hstep1 := fadd_le_add_left hlin (distSqF d u c)
  have hstep2 := fadd_le_add hstep1 hr
  have hcancel : distSqF d u c + (D2 - distSqF d u c - R2) + R2 = D2 := by
    rw [fadd_assoc (distSqF d u c) (D2 - distSqF d u c - R2) R2, fsub_add_cancel,
        fadd_comm (distSqF d u c), fsub_add_cancel]
  rw [hcancel] at hstep2
  exact hstep2

end Geometry

end IVFPQCert
