-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Rotation

/-!
# CertVec.Row (statements 16, 17 and 23)

The INT8 row of a vector: `z - g = s c + f` with a step `s k` per coordinate, codes `c k` of 8 bits and an error `f` of known norm.
The query is rounded to integers `a k`, so that the inner product of the two is an exact integer: to 16 bits in steps of `σ` for one
query, to 8 bits in steps of `w` for the matrix product of many queries.
-/

namespace CertVec

open FeatureSplit IVFPQCert

variable {α : Type} [LinOrdField α] {P D : Nat}

theorem mul_le_mul_fabs {x c b : α} (h : fabs x ≤ b) : x * c ≤ b * fabs c := by
  have h1 := fle_trans (fle_fabs x) h
  have h2 := fle_trans (fneg_le_fabs x) h
  cases fle_total 0 c with
  | inl hc => rw [fabs_eq_self hc]; exact fmul_le_mul_of_nonneg_right h1 hc
  | inr hc =>
    rw [fabs_eq_neg hc]
    have := fmul_le_mul_of_nonneg_right h2 (fneg_nonneg_of_nonpos hc)
    grind

/-- **16.** Rounding the query costs at most half a step times the sum of the `|c k|`. -/
theorem query_rounding (u s a c : Fin P → α) {σ : α} (h : ∀ k, fabs (u k * s k - σ * a k) ≤ σ / fOfNat 2) :
    (sumFinF P fun k => u k * s k * c k) ≤
      σ * (sumFinF P fun k => a k * c k) + σ / fOfNat 2 * sumFinF P fun k => fabs (c k) := by
  rw [← sumFinF_mul_left, ← sumFinF_mul_left, ← sumFinF_add]
  refine sumFinF_le_sumFinF P fun k => ?_
  have := mul_le_mul_fabs (c := c k) (h k)
  grind

/-- **23.** The query in 8 bits, for the first `m` codes of a row. The heavy coordinate `h` stays exact. For the others Cauchy-Schwarz
bounds the cost of rounding: `G` bounds the norm of what rounding leaves of the query, `C` the norm of the codes. -/
theorem query8_rounding (m : Nat) (h : Fin P) (hm : h.val < m) (u s a c : Fin P → α) {w G C : α} (hG : 0 ≤ G) (hC : 0 ≤ C)
    (hr : (sumFinF P fun k => if k.val < m ∧ k ≠ h then (u k * s k - w * a k) * (u k * s k - w * a k) else 0) ≤ G * G)
    (hc : (sumFinF P fun k => if k.val < m ∧ k ≠ h then c k * c k else 0) ≤ C * C) :
    (sumFinF P fun k => if k.val < m then u k * s k * c k else 0) ≤
      w * (sumFinF P fun k => if k.val < m ∧ k ≠ h then a k * c k else 0) + u h * s h * c h + G * C := by
  let light (v : Fin P → α) : Fin P → α := fun k => if k.val < m ∧ k ≠ h then v k else 0
  have sq (v : Fin P → α) : normSqF P (light v) = sumFinF P fun k => if k.val < m ∧ k ≠ h then v k * v k else 0 :=
    sumFinF_congr P fun k => by by_cases hk : k.val < m ∧ k ≠ h <;> simp only [light, hk, ↓reduceIte] <;> grind
  have h1 : dotF P (light fun k => u k * s k - w * a k) (light c) ≤ G * C :=
    dot_le_mul P (by rw [sq]; exact hr) (by rw [sq]; exact hc) hG hC
  have h2 : (sumFinF P fun k => if k.val < m then u k * s k * c k else 0) =
      w * (sumFinF P fun k => if k.val < m ∧ k ≠ h then a k * c k else 0) + u h * s h * c h
        + dotF P (light fun k => u k * s k - w * a k) (light c) := by
    unfold dotF
    rw [← sumFinF_mul_left, ← sumFinF_single P h fun k => u k * s k * c k, ← sumFinF_add, ← sumFinF_add]
    refine sumFinF_congr P fun k => ?_
    by_cases hk : k.val < m
    · by_cases hh : k = h
      · subst hh; simp only [light, hk, ne_eq, not_true_eq_false, and_false, ↓reduceIte]; grind
      · simp only [light, hk, hh, Ne.symm hh, ne_eq, not_false_eq_true, and_self, ↓reduceIte]; grind
    · have hh : ¬h = k := fun hh => hk (hh ▸ hm)
      simp only [light, hk, hh, false_and, ↓reduceIte]; grind
  rw [h2]
  grind

/-- Sum of integers. -/
def sumInt : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumInt n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩

theorem fOfInt_sumInt (n : Nat) (f : Fin n → Int) : fOfInt (sumInt n f) = sumFinF n fun i => fOfInt (α := α) (f i) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumFinF_succ, ← ih, ← fOfInt_add]; rfl

/-- **16** for a part `p` of the coordinates, with the sum of products as an integer. -/
theorem query_rounding_part (p : Fin P → Prop) [DecidablePred p] (u s : Fin P → α) (a c : Fin P → Int) {σ : α}
    (h : ∀ k, fabs (u k * s k - σ * fOfInt (a k)) ≤ σ / fOfNat 2) :
    (sumFinF P fun k => if p k then u k * s k * fOfInt (c k) else 0) ≤ σ * fOfInt (sumInt P fun k => if p k then a k * c k else 0)
      + σ / fOfNat 2 * sumFinF P fun k => if p k then fabs (fOfInt (c k)) else 0 := by
  rw [fOfInt_sumInt, ← sumFinF_mul_left, ← sumFinF_mul_left, ← sumFinF_add]
  refine sumFinF_le_sumFinF P fun k => ?_
  have := mul_le_mul_fabs (c := fOfInt (c k)) (h k)
  by_cases hk : p k <;> simp only [hk, ↓reduceIte, fOfInt_mul, fOfInt_zero] <;> grind

/-- Rounding a part of the query costs no more than rounding all of it. -/
theorem part_cost_le (p : Fin P → Prop) [DecidablePred p] (c : Fin P → Int) {e : α} (he : 0 ≤ e) :
    e * (sumFinF P fun k => if p k then fabs (fOfInt (c k)) else 0) ≤ e * sumFinF P fun k => fabs (fOfInt (c k)) := by
  refine fmul_le_mul_of_nonneg_left (sumFinF_le_sumFinF P fun k => ?_) he
  by_cases hk : p k <;> simp only [hk, ↓reduceIte]
  · exact fle_refl _
  · exact fabs_nonneg _

/-- The first `h` entries of a vector, zero after them. -/
def headPart (h : Nat) (v : Fin P → α) : Fin P → α := fun k => if k.val < h then v k else 0

/-- The entries from `h` on, zero before them. -/
def restPart (h : Nat) (v : Fin P → α) : Fin P → α := fun k => if k.val < h then 0 else v k

theorem dot_split (h : Nat) (u v : Fin P → α) :
    dotF P u v = dotF P (headPart h u) (headPart h v) + dotF P (restPart h u) (restPart h v) := by
  unfold dotF
  rw [← sumFinF_add]
  refine sumFinF_congr P fun k => ?_
  unfold headPart restPart
  by_cases hk : k.val < h <;> simp only [hk, ↓reduceIte] <;> grind

theorem normSq_headPart_le (h : Nat) (v : Fin P → α) : normSqF P (headPart h v) ≤ normSqF P v := by
  have h1 := dot_split h v v
  have h2 := normSqF_nonneg P (restPart h v)
  unfold normSqF at *
  grind

/-- A bound from the whole row. `H` is any bound of what the codes contribute, and `nu F` bounds what the error of the row does. -/
theorem row_bound_of_codes (q mu x : Fin D → α) (u z g s f c : Fin P → α) {tq ty slack nu F H : α}
    (rot : dotF D q (fun d => x d - mu d) ≤ dotF P u z + tq * ty + slack)
    (hf : ∀ k, z k - g k = s k * c k + f k)
    (codes : (sumFinF P fun k => u k * s k * c k) ≤ H)
    (hnu : 0 ≤ nu) (hF : 0 ≤ F) (hu : normSqF P u ≤ nu * nu) (hfn : normSqF P f ≤ F * F) :
    dotF D q x ≤ (dotF D q mu + slack + dotF P u g) + H + nu * F + tq * ty := by
  have h1 := dot_le_mul P hu hfn hnu hF
  have h2 : dotF P u z = dotF P u g + (sumFinF P fun k => u k * s k * c k) + dotF P u f := by
    unfold dotF
    rw [← sumFinF_add, ← sumFinF_add]
    exact sumFinF_congr P fun k => by have := hf k; grind
  rw [dotF_sub_right] at rot
  grind

/-- A bound from the first `h` codes of the row. `H` is any bound of what they contribute. The rest of `z - g`, together with the tail,
is bounded by Cauchy-Schwarz with a stored norm `R`. -/
theorem row_head_bound_of_codes (h : Nat) (q mu x : Fin D → α) (u z g s f c : Fin P → α) {tq ty slack nh F nr R H : α}
    (rot : dotF D q (fun d => x d - mu d) ≤ dotF P u z + tq * ty + slack)
    (hf : ∀ k, z k - g k = s k * c k + f k)
    (codes : (sumFinF P fun k => if k.val < h then u k * s k * c k else 0) ≤ H)
    (hnh : 0 ≤ nh) (hF : 0 ≤ F) (hnr : 0 ≤ nr) (hR : 0 ≤ R)
    (hu : (sumFinF P fun k => if k.val < h then u k * u k else 0) ≤ nh * nh) (hfn : normSqF P f ≤ F * F)
    (hur : (sumFinF P fun k => if k.val < h then 0 else u k * u k) + tq * tq ≤ nr * nr)
    (hzr : (sumFinF P fun k => if k.val < h then 0 else (z k - g k) * (z k - g k)) + ty * ty ≤ R * R) :
    dotF D q x ≤ (dotF D q mu + slack + dotF P u g) + H + nh * F + nr * R := by
  have sq_head (v : Fin P → α) : normSqF P (headPart h v) = sumFinF P fun k => if k.val < h then v k * v k else 0 :=
    sumFinF_congr P fun k => by unfold headPart; by_cases hk : k.val < h <;> simp only [hk, ↓reduceIte] <;> grind
  have sq_rest (v : Fin P → α) : normSqF P (restPart h v) = sumFinF P fun k => if k.val < h then 0 else v k * v k :=
    sumFinF_congr P fun k => by unfold restPart; by_cases hk : k.val < h <;> simp only [hk, ↓reduceIte] <;> grind
  have h1 : dotF P (headPart h u) (headPart h f) ≤ nh * F :=
    dot_le_mul P (by rw [sq_head]; exact hu) (fle_trans (normSq_headPart_le h f) hfn) hnh hF
  have h2 : dotF P (restPart h u) (restPart h fun k => z k - g k) + tq * ty ≤ nr * R :=
    dot_add_le_mul P (by rw [sq_rest]; exact hur) (by rw [sq_rest]; exact hzr) hnr hR
  have h3 : dotF P u z = dotF P u g + (sumFinF P fun k => if k.val < h then u k * s k * c k else 0)
      + dotF P (headPart h u) (headPart h f) + dotF P (restPart h u) (restPart h fun k => z k - g k) := by
    unfold dotF
    rw [← sumFinF_add, ← sumFinF_add, ← sumFinF_add]
    refine sumFinF_congr P fun k => ?_
    have := hf k
    unfold headPart restPart
    by_cases hk : k.val < h <;> simp only [hk, ↓reduceIte] <;> grind
  rw [dotF_sub_right] at rot
  grind

/-- **17.** The whole INT8 row. `rot` is the bound of the score in kept coordinates (statement 5). -/
theorem row_bound (q mu x : Fin D → α) (u z g s f : Fin P → α) (a c : Fin P → Int) {tq ty slack σ nu F : α}
    (rot : dotF D q (fun d => x d - mu d) ≤ dotF P u z + tq * ty + slack)
    (hf : ∀ k, z k - g k = s k * fOfInt (c k) + f k)
    (ha : ∀ k, fabs (u k * s k - σ * fOfInt (a k)) ≤ σ / fOfNat 2)
    (hnu : 0 ≤ nu) (hF : 0 ≤ F) (hu : normSqF P u ≤ nu * nu) (hfn : normSqF P f ≤ F * F) :
    dotF D q x ≤ (dotF D q mu + slack + dotF P u g) + σ * fOfInt (sumInt P fun k => a k * c k)
      + σ / fOfNat 2 * (sumFinF P fun k => fabs (fOfInt (c k))) + nu * F + tq * ty := by
  have codes := query_rounding u s (fun k => fOfInt (a k)) (fun k => fOfInt (c k)) ha
  have := row_bound_of_codes q mu x u z g s f (fun k => fOfInt (c k)) rot hf codes hnu hF hu hfn
  rw [fOfInt_sumInt, sumFinF_congr P fun k => fOfInt_mul (a k) (c k)]
  grind

/-- **17.** Only the first `h` codes of the row are read. -/
theorem row_head_bound (h : Nat) (q mu x : Fin D → α) (u z g s f : Fin P → α) (a c : Fin P → Int) {tq ty slack σ nh F nr R : α}
    (rot : dotF D q (fun d => x d - mu d) ≤ dotF P u z + tq * ty + slack)
    (hf : ∀ k, z k - g k = s k * fOfInt (c k) + f k)
    (ha : ∀ k, fabs (u k * s k - σ * fOfInt (a k)) ≤ σ / fOfNat 2)
    (hnh : 0 ≤ nh) (hF : 0 ≤ F) (hnr : 0 ≤ nr) (hR : 0 ≤ R)
    (hu : (sumFinF P fun k => if k.val < h then u k * u k else 0) ≤ nh * nh) (hfn : normSqF P f ≤ F * F)
    (hur : (sumFinF P fun k => if k.val < h then 0 else u k * u k) + tq * tq ≤ nr * nr)
    (hzr : (sumFinF P fun k => if k.val < h then 0 else (z k - g k) * (z k - g k)) + ty * ty ≤ R * R) :
    dotF D q x ≤ (dotF D q mu + slack + dotF P u g) + σ * fOfInt (sumInt P fun k => if k.val < h then a k * c k else 0)
      + σ / fOfNat 2 * (sumFinF P fun k => if k.val < h then fabs (fOfInt (c k)) else 0) + nh * F + nr * R := by
  have codes := query_rounding_part (fun k => k.val < h) u s a c ha
  have := row_head_bound_of_codes h q mu x u z g s f (fun k => fOfInt (c k)) rot hf codes hnh hF hnr hR hu hfn hur hzr
  grind

end CertVec
