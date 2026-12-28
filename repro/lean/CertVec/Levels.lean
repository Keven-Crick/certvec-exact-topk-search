-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Rotation

/-!
# CertVec.Levels (statements 6 to 8)

A rotated vector is stored as list centre + codewords of the levels `0, 1, ...`. What `n` levels leave over is bounded block by
block with Cauchy-Schwarz, and one block also holds the tail that the kept coordinates miss. Every number of levels gives a bound
of its own, so a scan may stop after any of them.
-/

namespace CertVec

open FeatureSplit IVFPQCert

variable {α : Type} [LinOrdField α] {P D B : Nat}

/-- **6.** Cauchy-Schwarz inside every block. Coordinate `k` is in block `blk k`; block `b0` holds the tail as well. `nq b` and `nx b`
bound the norms of the two sides on block `b`. -/
theorem block_cs (blk : Fin P → Fin B) (b0 : Fin B) (u e : Fin P → α) (tq ty : α) (nq nx : Fin B → α)
    (hnq : ∀ b, 0 ≤ nq b) (hnx : ∀ b, 0 ≤ nx b)
    (hq : ∀ b, (sumFinF P fun k => if blk k = b then u k * u k else 0) + (if b = b0 then tq * tq else 0) ≤ nq b * nq b)
    (hx : ∀ b, (sumFinF P fun k => if blk k = b then e k * e k else 0) + (if b = b0 then ty * ty else 0) ≤ nx b * nx b) :
    dotF P u e + tq * ty ≤ sumFinF B fun b => nq b * nx b := by
  have keep (b : Fin B) (v w : Fin P → α) :
      dotF P (fun k => if blk k = b then v k else 0) (fun k => if blk k = b then w k else 0) =
        sumFinF P fun k => if blk k = b then v k * w k else 0 :=
    sumFinF_congr P fun k => by by_cases h : blk k = b <;> simp only [h, ↓reduceIte] <;> grind
  have tail (b : Fin B) (s t : α) : (if b = b0 then s else 0) * (if b = b0 then t else 0) = if b = b0 then s * t else 0 := by
    by_cases h : b = b0 <;> simp only [h, ↓reduceIte] <;> grind
  have each (b : Fin B) : (sumFinF P fun k => if blk k = b then u k * e k else 0) + (if b = b0 then tq * ty else 0) ≤ nq b * nx b := by
    rw [← keep b u e, ← tail b tq ty]
    refine dot_add_le_mul P ?_ ?_ (hnq b) (hnx b)
    · unfold normSqF; rw [keep, tail]; exact hq b
    · unfold normSqF; rw [keep, tail]; exact hx b
  have all := sumFinF_le_sumFinF B each
  rw [sumFinF_add, ← sumFinF_comm] at all
  have coords : (sumFinF P fun k => sumFinF B fun b => if blk k = b then u k * e k else 0) = dotF P u e :=
    sumFinF_congr P fun k => sumFinF_single B (blk k) fun _ => u k * e k
  have one : (sumFinF B fun b => if b = b0 then tq * ty else 0) = tq * ty := by
    refine (sumFinF_congr B fun b => ?_).trans (sumFinF_single B b0 fun _ => tq * ty)
    by_cases h : b = b0
    · simp only [h, ↓reduceIte]
    · have h' : ¬b0 = b := fun e => h e.symm
      simp only [h, h', ↓reduceIte]
  rwa [coords, one] at all

/-- **7.** Rounding the stored norms up keeps the bound. -/
theorem edge_mono (nq nx edge : Fin B → α) (hnq : ∀ b, 0 ≤ nq b) (h : ∀ b, nx b ≤ edge b) {s : α}
    (hs : s ≤ sumFinF B fun b => nq b * nx b) : s ≤ sumFinF B fun b => nq b * edge b :=
  fle_trans hs (sumFinF_le_sumFinF B fun b => fmul_le_mul_of_nonneg_left (h b) (hnq b))

/-- The vector that the codes of one level stand for: table `t` contributes its codeword number `code t`. -/
def decode (n : Nat) (book : Nat → Fin 16 → Fin P → α) (code : Nat → Fin 16) : Fin P → α := fun k => sumTo n fun t => book t (code t) k

/-- `<u, codeword>` can be looked up: it is the sum of one value per table. -/
theorem dot_decode (u : Fin P → α) (n : Nat) (book : Nat → Fin 16 → Fin P → α) (code : Nat → Fin 16) :
    dotF P u (decode n book code) = sumTo n fun t => dotF P u (book t (code t)) := by
  induction n with
  | zero =>
    refine (sumFinF_congr P fun k => ?_).trans (sumFinF_zero_fn P)
    exact fmul_zero _
  | succ n ih =>
    rw [sumTo_succ, ← ih, ← dotF_add_right]
    rfl

/-- The sum over levels goes through the inner product as well. -/
theorem dot_levels (u : Fin P → α) (n : Nat) (c : Nat → Fin P → α) :
    dotF P u (fun k => sumTo n fun i => c i k) = sumTo n fun i => dotF P u (c i) := by
  induction n with
  | zero =>
    refine (sumFinF_congr P fun k => ?_).trans (sumFinF_zero_fn P)
    exact fmul_zero _
  | succ n ih =>
    rw [sumTo_succ, ← ih, ← dotF_add_right]
    rfl

/-- The level bound on top of any bound `rot` of the score in kept coordinates. -/
theorem level_bound_of_rotation (n : Nat) (q mu x : Fin D → α) (u z g : Fin P → α) {tq ty slack : α}
    (rot : dotF D q (fun d => x d - mu d) ≤ dotF P u z + tq * ty + slack)
    (T : Nat → Nat) (book : Nat → Nat → Fin 16 → Fin P → α) (code : Nat → Nat → Fin 16) (e : Fin P → α)
    (hz : ∀ k, z k = g k + (sumTo n fun i => decode (T i) (book i) (code i) k) + e k)
    (blk : Fin P → Fin B) (b0 : Fin B) (nq nx edge : Fin B → α) (hnq : ∀ b, 0 ≤ nq b) (hnx : ∀ b, 0 ≤ nx b)
    (hq : ∀ b, (sumFinF P fun k => if blk k = b then u k * u k else 0) + (if b = b0 then tq * tq else 0) ≤ nq b * nq b)
    (hx : ∀ b, (sumFinF P fun k => if blk k = b then e k * e k else 0) + (if b = b0 then ty * ty else 0) ≤ nx b * nx b)
    (hedge : ∀ b, nx b ≤ edge b) :
    dotF D q x ≤ (dotF D q mu + slack + dotF P u g)
      + (sumTo n fun i => sumTo (T i) fun t => dotF P u (book i t (code i t)))
      + sumFinF B fun b => nq b * edge b := by
  have norms := edge_mono nq nx edge hnq hedge (block_cs blk b0 u e tq ty nq nx hnq hnx hq hx)
  have hu : dotF P u z = dotF P u g + dotF P u (fun k => sumTo n fun i => decode (T i) (book i) (code i) k) + dotF P u e := by
    rw [← dotF_add_right, ← dotF_add_right]
    exact sumFinF_congr P fun k => by rw [hz k]
  rw [dot_levels, sumTo_congr fun i _ => dot_decode u (T i) (book i) (code i)] at hu
  rw [dotF_sub_right] at rot
  grind

/-- **8.** The bound after `n` levels, for every `n`. The rotated vector is `z = g + c 0 + ... + c (n - 1) + e` with list centre `g` and
codewords `c i`, each given by codes of 4 bits. The score is at most a part `A` that is the same for the whole list, plus one value
per code, plus one value per block of residual norms. -/
theorem level_bound (n : Nat) (W : Fin P → Fin D → α) (q mu x : Fin D → α) {eta tq ty nu nz : α} (heta : 0 ≤ eta)
    (hE : (sumFinF P fun i => sumFinF P fun j => gramError W i j * gramError W i j) ≤ eta * eta)
    (htq : 0 ≤ tq) (hty : 0 ≤ ty) (hnu : 0 ≤ nu) (hnz : 0 ≤ nz)
    (hqt : normSqF D (fun d => q d - rotateBack W (rotate W q) d) ≤ tq * tq)
    (hyt : normSqF D (fun d => (x d - mu d) - rotateBack W (rotate W fun d => x d - mu d) d) ≤ ty * ty)
    (hu : normSqF P (rotate W q) ≤ nu * nu) (hzn : normSqF P (rotate W fun d => x d - mu d) ≤ nz * nz)
    (g : Fin P → α) (T : Nat → Nat) (book : Nat → Nat → Fin 16 → Fin P → α) (code : Nat → Nat → Fin 16) (e : Fin P → α)
    (hz : ∀ k, rotate W (fun d => x d - mu d) k = g k + (sumTo n fun i => decode (T i) (book i) (code i) k) + e k)
    (blk : Fin P → Fin B) (b0 : Fin B) (nq nx edge : Fin B → α) (hnq : ∀ b, 0 ≤ nq b) (hnx : ∀ b, 0 ≤ nx b)
    (hq : ∀ b, (sumFinF P fun k => if blk k = b then rotate W q k * rotate W q k else 0) + (if b = b0 then tq * tq else 0)
      ≤ nq b * nq b)
    (hx : ∀ b, (sumFinF P fun k => if blk k = b then e k * e k else 0) + (if b = b0 then ty * ty else 0) ≤ nx b * nx b)
    (hedge : ∀ b, nx b ≤ edge b) :
    dotF D q x ≤ (dotF D q mu + eta * nu * nz + dotF P (rotate W q) g)
      + (sumTo n fun i => sumTo (T i) fun t => dotF P (rotate W q) (book i t (code i t)))
      + sumFinF B fun b => nq b * edge b :=
  level_bound_of_rotation n q mu x (rotate W q) (rotate W fun d => x d - mu d) g
    (rotation_bound W q (fun d => x d - mu d) heta hE htq hty hnu hnz hqt hyt hu hzn)
    T book code e hz blk b0 nq nx edge hnq hnx hq hx hedge

end CertVec
