-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Arith

/-!
# CertVec.Rotation (statements 1 to 5)

From the score to the kept coordinates. `W` is the stored `P x D` matrix. Its rows are only nearly orthonormal, so the error
`E = W Wᵀ - 1` is carried along instead of being assumed away. No inverse and no orthogonality of `W` is used anywhere.
-/

namespace CertVec

open FeatureSplit IVFPQCert

variable {α : Type} [LinOrdField α] {P D : Nat}

/-- `W x`. -/
def rotate (W : Fin P → Fin D → α) (x : Fin D → α) : Fin P → α := fun i => dotF D (W i) x

/-- `Wᵀ v`. -/
def rotateBack (W : Fin P → Fin D → α) (v : Fin P → α) : Fin D → α := fun d => sumFinF P fun i => W i d * v i

/-- What `Wᵀ W x` misses of `x`: the part of `x` outside the kept coordinates. -/
def missed (W : Fin P → Fin D → α) (x : Fin D → α) : Fin D → α := fun d => x d - rotateBack W (rotate W x) d

/-- `E i j = Sum_d W i d * W j d - (1 if i = j, else 0)`. -/
def gramError (W : Fin P → Fin D → α) (i j : Fin P) : α := dotF D (W i) (W j) - if i = j then 1 else 0

/-- `uᵀ E z = Sum_ij u i * E i j * z j`. -/
def bilinear (E : Fin P → Fin P → α) (u z : Fin P → α) : α := sumFinF P fun i => sumFinF P fun j => u i * E i j * z j

/-- `Sum_ij (E i j)^2`. -/
def sumSq (E : Fin P → Fin P → α) : α := sumFinF P fun i => sumFinF P fun j => E i j * E i j

/-- `<x, Wᵀ v> = <W x, v>`. -/
theorem dot_rotateBack (W : Fin P → Fin D → α) (x : Fin D → α) (v : Fin P → α) :
    dotF D x (rotateBack W v) = dotF P (rotate W x) v := by
  unfold dotF rotateBack rotate dotF
  rw [sumFinF_congr D fun d => (sumFinF_mul_left P (x d) fun i => W i d * v i).symm, sumFinF_comm]
  refine sumFinF_congr P fun i => ?_
  rw [← sumFinF_mul_right]
  exact sumFinF_congr D fun d => by grind

/-- `<Wᵀ u, Wᵀ z> = <u, z> + uᵀ E z`. -/
theorem dot_rotateBack_both (W : Fin P → Fin D → α) (u z : Fin P → α) :
    dotF D (rotateBack W u) (rotateBack W z) = dotF P u z + bilinear (gramError W) u z := by
  have rows (i : Fin P) : rotate W (rotateBack W z) i = z i + sumFinF P fun j => gramError W i j * z j := by
    show dotF D (W i) (rotateBack W z) = _
    rw [dot_rotateBack]
    have split (j : Fin P) : rotate W (W i) j * z j = (if i = j then z j else 0) + gramError W i j * z j := by
      have : rotate W (W i) j = dotF D (W i) (W j) := dotF_comm D _ _
      unfold gramError
      by_cases h : i = j
      · simp only [h, ↓reduceIte] at *; grind
      · simp only [h, ↓reduceIte] at *; grind
    unfold dotF
    rw [sumFinF_congr P split, sumFinF_add, sumFinF_single]
  rw [dotF_comm, dot_rotateBack, dotF_comm]
  unfold dotF bilinear
  rw [sumFinF_congr P fun i => (by rw [rows i, fleft_distrib] : u i * rotate W (rotateBack W z) i = _), sumFinF_add]
  refine congrArg (_ + ·) (sumFinF_congr P fun i => ?_)
  rw [← sumFinF_mul_left]
  exact sumFinF_congr P fun j => by grind

/-- **1.** The exact identity behind the rotation: `<q, y> = <u, z> + <q - Wᵀ u, y - Wᵀ z> - uᵀ E z` with `u = W q`, `z = W y`. -/
theorem rotation_identity (W : Fin P → Fin D → α) (q y : Fin D → α) :
    dotF D q y = dotF P (rotate W q) (rotate W y)
      + dotF D (fun d => q d - rotateBack W (rotate W q) d) (fun d => y d - rotateBack W (rotate W y) d)
      - sumFinF P (fun i => sumFinF P fun j => rotate W q i * gramError W i j * rotate W y j) := by
  have h1 := dot_rotateBack W q (rotate W y)
  have h2 := dot_rotateBack W y (rotate W q)
  have h3 := dot_rotateBack_both W (rotate W q) (rotate W y)
  unfold bilinear at h3
  rw [dotF_sub_left, dotF_sub_right, dotF_sub_right, dotF_comm D (rotateBack W (rotate W q)) y, h1, h2, h3,
    dotF_comm P (rotate W y) (rotate W q)]
  grind

/-- **2.** `(uᵀ E z)^2 <= |E|^2 |u|^2 |z|^2` for every matrix `E`. -/
theorem gram_error_sq (E : Fin P → Fin P → α) (u z : Fin P → α) :
    (sumFinF P fun i => sumFinF P fun j => u i * E i j * z j) * (sumFinF P fun i => sumFinF P fun j => u i * E i j * z j) ≤
      (sumFinF P fun i => sumFinF P fun j => E i j * E i j) * normSqF P u * normSqF P z := by
  have h : (sumFinF P fun i => sumFinF P fun j => u i * E i j * z j) = dotF P u fun i => dotF P (E i) z := by
    refine sumFinF_congr P fun i => ?_
    unfold dotF
    rw [← sumFinF_mul_left]
    exact sumFinF_congr P fun j => fmul_assoc _ _ _
  have rows : normSqF P (fun i => dotF P (E i) z) ≤ (sumFinF P fun i => sumFinF P fun j => E i j * E i j) * normSqF P z := by
    rw [← sumFinF_mul_right]
    exact sumFinF_le_sumFinF P fun i => cauchy_schwarz_sq P (E i) z
  rw [h]
  refine fle_trans (cauchy_schwarz_sq P u _) (fle_trans (fmul_le_mul_of_nonneg_left rows (normSqF_nonneg P u)) ?_)
  grind

/-- **3.** What the kept coordinates miss of `y`: `|y - Wᵀ z|^2 = |y|^2 - |z|^2 + zᵀ E z` with `z = W y`. -/
theorem tail_normSq (W : Fin P → Fin D → α) (y : Fin D → α) :
    normSqF D (fun d => y d - rotateBack W (rotate W y) d) = normSqF D y - normSqF P (rotate W y)
      + sumFinF P (fun i => sumFinF P fun j => rotate W y i * gramError W i j * rotate W y j) := by
  have h := rotation_identity W y y
  unfold normSqF
  grind

/-- `zᵀ E z <= eta |z|^2`. -/
theorem bilinear_self_le (E : Fin P → Fin P → α) (z : Fin P → α) {eta : α} (heta : 0 ≤ eta) (hE : sumSq E ≤ eta * eta) :
    bilinear E z z ≤ eta * normSqF P z := by
  have h := gram_error_sq E z z
  have hz := normSqF_nonneg P z
  refine fle_of_sq_le_sq (fmul_nonneg heta hz) (fle_trans h ?_)
  have := fmul_le_mul_of_nonneg_right hE (fmul_nonneg hz hz)
  unfold sumSq at this
  grind

/-- **4.** `|y - Wᵀ z|^2 <= |y|^2 - (1 - eta) |z|^2` if `Sum_ij (E i j)^2 <= eta^2`. -/
theorem tail_normSq_le (W : Fin P → Fin D → α) (y : Fin D → α) {eta : α} (heta : 0 ≤ eta)
    (hE : (sumFinF P fun i => sumFinF P fun j => gramError W i j * gramError W i j) ≤ eta * eta) :
    normSqF D (fun d => y d - rotateBack W (rotate W y) d) ≤ normSqF D y - (1 - eta) * normSqF P (rotate W y) := by
  have h1 := tail_normSq W y
  have h2 := bilinear_self_le (gramError W) (rotate W y) heta hE
  unfold bilinear at h2
  grind

/-- The rotation bound with any bound `slack` of `-uᵀ E z`. -/
theorem rotation_bound_of_slack (W : Fin P → Fin D → α) (q y : Fin D → α) {tq ty slack : α} (htq : 0 ≤ tq) (hty : 0 ≤ ty)
    (hq : normSqF D (fun d => q d - rotateBack W (rotate W q) d) ≤ tq * tq)
    (hy : normSqF D (fun d => y d - rotateBack W (rotate W y) d) ≤ ty * ty)
    (hs : -bilinear (gramError W) (rotate W q) (rotate W y) ≤ slack) :
    dotF D q y ≤ dotF P (rotate W q) (rotate W y) + tq * ty + slack := by
  have h1 := rotation_identity W q y
  have h2 := dot_le_mul D hq hy htq hty
  unfold bilinear at hs
  grind

/-- `-uᵀ E z` is small if a square that bounds its square is known. -/
theorem neg_bilinear_le (E : Fin P → Fin P → α) (u z : Fin P → α) {eta a b c : α} (hE : sumSq E ≤ eta * eta)
    (hu : normSqF P u ≤ a) (hz : normSqF P z ≤ b) (hc : 0 ≤ c) (h : eta * eta * a * b ≤ c * c) : -bilinear E u z ≤ c := by
  refine fle_of_sq_le_sq hc ?_
  have h1 := gram_error_sq E u z
  have h0u := normSqF_nonneg P u
  have h0z := normSqF_nonneg P z
  have h2 := fmul_le_mul_of_nonneg_right hE (fmul_nonneg h0u h0z)
  have h3 := fmul_le_mul_of_nonneg_left (fmul_le_mul_of_nonneg_right hu h0z) (fsq_nonneg eta)
  have h4 := fmul_le_mul_of_nonneg_left (fmul_le_mul_of_nonneg_left hz (fle_trans h0u hu)) (fsq_nonneg eta)
  unfold bilinear sumSq at *
  grind

/-- **5.** The score of `y` in kept coordinates. `tq` and `ty` bound what the kept coordinates miss of `q` and `y`, `nu` and `nz`
bound `|W q|` and `|W y|`. -/
theorem rotation_bound (W : Fin P → Fin D → α) (q y : Fin D → α) {eta tq ty nu nz : α} (heta : 0 ≤ eta)
    (hE : (sumFinF P fun i => sumFinF P fun j => gramError W i j * gramError W i j) ≤ eta * eta)
    (htq : 0 ≤ tq) (hty : 0 ≤ ty) (hnu : 0 ≤ nu) (hnz : 0 ≤ nz)
    (hq : normSqF D (fun d => q d - rotateBack W (rotate W q) d) ≤ tq * tq)
    (hy : normSqF D (fun d => y d - rotateBack W (rotate W y) d) ≤ ty * ty)
    (hu : normSqF P (rotate W q) ≤ nu * nu) (hz : normSqF P (rotate W y) ≤ nz * nz) :
    dotF D q y ≤ dotF P (rotate W q) (rotate W y) + tq * ty + eta * nu * nz :=
  rotation_bound_of_slack W q y htq hty hq hy
    (neg_bilinear_le _ _ _ hE hu hz (fmul_nonneg (fmul_nonneg heta hnu) hnz) (by grind))

/-- `|W x|^2 <= 1.01 |x|^2` as soon as `eta <= 1/101`; the engine refuses to run with `eta >= 1/1000`. -/
theorem rotate_normSq_le (W : Fin P → Fin D → α) (x : Fin D → α) {eta : α} (heta : 0 ≤ eta) (heta1 : fOfNat 101 * eta ≤ 1)
    (hE : (sumFinF P fun i => sumFinF P fun j => gramError W i j * gramError W i j) ≤ eta * eta) :
    fOfNat 100 * normSqF P (rotate W x) ≤ fOfNat 101 * normSqF D x := by
  have h1 := tail_normSq_le W x heta hE
  have h2 := normSqF_nonneg D fun d => x d - rotateBack W (rotate W x) d
  have h3 := fmul_le_mul_of_nonneg_right heta1 (normSqF_nonneg P (rotate W x))
  have h4 := fmul_le_mul_of_nonneg_left (fle_trans h2 h1) (fOfNat_nonneg (α := α) 101)
  have h5 : fOfNat (α := α) 101 = fOfNat 100 + 1 := rfl
  rw [h5] at h3 h4 ⊢
  grind

/-- **5, as the engine uses it.** With `eta <= 1/101` the error of the Gram matrix is at most `1.01 eta |q| |y|`, so the norms of the
rotated vectors are not needed. -/
theorem rotation_bound_stored (W : Fin P → Fin D → α) (q y : Fin D → α) {eta tq ty nq ny : α} (heta : 0 ≤ eta)
    (heta1 : fOfNat 101 * eta ≤ 1)
    (hE : (sumFinF P fun i => sumFinF P fun j => gramError W i j * gramError W i j) ≤ eta * eta)
    (htq : 0 ≤ tq) (hty : 0 ≤ ty) (hnq : 0 ≤ nq) (hny : 0 ≤ ny)
    (hq : normSqF D (fun d => q d - rotateBack W (rotate W q) d) ≤ tq * tq)
    (hy : normSqF D (fun d => y d - rotateBack W (rotate W y) d) ≤ ty * ty)
    (hqn : normSqF D q ≤ nq * nq) (hyn : normSqF D y ≤ ny * ny) :
    dotF D q y ≤ dotF P (rotate W q) (rotate W y) + tq * ty + fOfNat 101 / fOfNat 100 * eta * nq * ny := by
  have h100 : fOfNat (α := α) 100 ≠ 0 := fOfNat_ne_zero (by omega)
  have h100p : (0 : α) < fOfNat 100 := fOfNat_pos (by omega)
  have hr : fOfNat (α := α) 101 / fOfNat 100 * fOfNat 100 = fOfNat 101 := fdiv_mul_cancel _ h100
  have hr0 : (0 : α) ≤ fOfNat 101 / fOfNat 100 := fdiv_nonneg (fOfNat_nonneg _) h100p
  have scaled (n : α) (d : Fin D → α) (h : normSqF D d ≤ n * n) :
      normSqF P (rotate W d) ≤ fOfNat 101 / fOfNat 100 * (n * n) := by
    refine fle_of_mul_le_mul_left ?_ h100p
    have h1 := rotate_normSq_le W d heta heta1 hE
    have h2 := fmul_le_mul_of_nonneg_left h (fOfNat_nonneg (α := α) 101)
    rw [← hr] at h1 h2
    grind
  refine rotation_bound_of_slack W q y htq hty hq hy (neg_bilinear_le _ _ _ hE (scaled nq q hqn) (scaled ny y hyn) ?_ (by grind))
  exact fmul_nonneg (fmul_nonneg (fmul_nonneg hr0 heta) hnq) hny

end CertVec
