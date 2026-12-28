-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import Init

/-!
# RLCore.Prelude

Pure-`Init` Lean `4.37.0` foundational utilities shared by the modules of this package:
1. `congrArg₂` (two-argument congruence, absent from Lean `4.37.0` `Init`).
2. `ite_true_eq`, `ite_false_eq` (direct decidable `if` rewrites without `simp`).
3. Constructive duplicate-free list predicate `NoDup`, `eraseFirst`, `memB`, subset
   cardinality bound `noDup_length_le_of_subset`, `noDup_map`, `noDup_append`, and
   pigeonhole / finite-field element extraction `exists_mem_not_in_of_lt_length`.

Zero Mathlib, zero `simp`, zero `sorry`, zero custom axioms.
-/

namespace RLCore

universe u v w

/-! ## 1. Congruence and Decidable `if` Rewrites -/

/-- Two-argument congruence helper (absent from Lean `4.37.0` `Init`). -/
theorem congrArg₂ {α : Sort u} {β : Sort v} {γ : Sort w}
    (f : α → β → γ) {a₁ a₂ : α} {b₁ b₂ : β}
    (ha : a₁ = a₂) (hb : b₁ = b₂) : f a₁ b₁ = f a₂ b₂ := by
  cases ha
  cases hb
  rfl

/-- Direct rewrite of a decidable `if` whose condition holds, without `simp`. -/
theorem ite_true_eq {α : Sort u} {c : Prop} [d : Decidable c] {t e : α} (h : c) :
    (if c then t else e) = t := by
  cases d with
  | isTrue _ => rfl
  | isFalse hn => exact False.elim (hn h)

/-- Direct rewrite of a decidable `if` whose condition fails, without `simp`. -/
theorem ite_false_eq {α : Sort u} {c : Prop} [d : Decidable c] {t e : α} (h : ¬ c) :
    (if c then t else e) = e := by
  cases d with
  | isTrue ht => exact False.elim (h ht)
  | isFalse _ => rfl

/-! ## 2. Constructive Duplicate-Free Lists and Pigeonhole -/

/-- Inductive duplicate-free predicate on lists. -/
inductive NoDup {α : Type u} : List α → Prop where
  | nil : NoDup []
  | cons {x : α} {xs : List α} : x ∉ xs → NoDup xs → NoDup (x :: xs)

/-- Erase the first occurrence of `x` from a list. -/
def eraseFirst {α : Type u} [DecidableEq α] (x : α) : List α → List α
  | [] => []
  | y :: ys => if x = y then ys else y :: eraseFirst x ys

/-- Executable decidable list membership over `[DecidableEq α]`. -/
def memB {α : Type u} [DecidableEq α] (x : α) : List α → Bool
  | [] => false
  | y :: ys => if x = y then true else memB x ys

theorem memB_true_iff {α : Type u} [DecidableEq α] {x : α} {xs : List α} :
    memB x xs = true ↔ x ∈ xs := by
  induction xs with
  | nil =>
    exact Iff.intro (fun h => nomatch h) (fun h => nomatch h)
  | cons y ys ih =>
    unfold memB
    cases decEq x y with
    | isTrue hxy =>
      rw [ite_true_eq hxy]
      exact Iff.intro (fun _ => by rw [hxy]; exact List.Mem.head _) (fun _ => rfl)
    | isFalse hxy =>
      rw [ite_false_eq hxy]
      exact Iff.intro
        (fun h => List.Mem.tail _ (ih.mp h))
        (fun h =>
          match List.mem_cons.mp h with
          | Or.inl h' => False.elim (hxy h')
          | Or.inr h' => ih.mpr h')

theorem noDup_tail {α : Type u} {x : α} {xs : List α} (h : NoDup (x :: xs)) : NoDup xs := by
  cases h with
  | cons _ hxs => exact hxs

theorem eraseFirst_mem_of_ne {α : Type u} [DecidableEq α] {x y : α} {xs : List α}
    (hy : y ∈ xs) (hne : y ≠ x) : y ∈ eraseFirst x xs := by
  induction xs with
  | nil => cases hy
  | cons a as ih =>
    unfold eraseFirst
    cases decEq x a with
    | isTrue hxa =>
      rw [ite_true_eq hxa]
      cases List.mem_cons.mp hy with
      | inl hya => exact False.elim (hne (hya.trans hxa.symm))
      | inr hyas => exact hyas
    | isFalse hxa =>
      rw [ite_false_eq hxa]
      cases List.mem_cons.mp hy with
      | inl hya => rw [hya]; exact List.Mem.head _
      | inr hyas => exact List.Mem.tail _ (ih hyas)

theorem mem_of_mem_eraseFirst {α : Type u} [DecidableEq α] {x y : α} {xs : List α}
    (hy : y ∈ eraseFirst x xs) : y ∈ xs := by
  induction xs with
  | nil =>
    unfold eraseFirst at hy
    cases hy
  | cons a as ih =>
    unfold eraseFirst at hy
    cases decEq x a with
    | isTrue hxa =>
      rw [ite_true_eq hxa] at hy
      exact List.Mem.tail _ hy
    | isFalse hxa =>
      rw [ite_false_eq hxa] at hy
      cases List.mem_cons.mp hy with
      | inl hya => rw [hya]; exact List.Mem.head _
      | inr hyas => exact List.Mem.tail _ (ih hyas)

theorem noDup_eraseFirst {α : Type u} [DecidableEq α] {x : α} {xs : List α}
    (h : NoDup xs) : NoDup (eraseFirst x xs) := by
  induction h with
  | nil => exact NoDup.nil
  | @cons a as ha hnd ih =>
    unfold eraseFirst
    cases decEq x a with
    | isTrue hxa =>
      rw [ite_true_eq hxa]
      exact hnd
    | isFalse hxa =>
      rw [ite_false_eq hxa]
      exact NoDup.cons (fun hmem => ha (mem_of_mem_eraseFirst hmem)) ih

theorem length_eraseFirst_of_mem {α : Type u} [DecidableEq α] {x : α} {xs : List α}
    (hx : x ∈ xs) : (eraseFirst x xs).length + 1 = xs.length := by
  induction xs with
  | nil => cases hx
  | cons a as ih =>
    unfold eraseFirst
    cases decEq x a with
    | isTrue hxa =>
      rw [ite_true_eq hxa]
      rfl
    | isFalse hxa =>
      rw [ite_false_eq hxa]
      cases List.mem_cons.mp hx with
      | inl h' => exact False.elim (hxa h')
      | inr h' =>
        have hlen := ih h'
        change (eraseFirst x as).length + 1 + 1 = as.length + 1
        omega

theorem noDup_length_le_of_subset {α : Type u} [DecidableEq α] {xs ys : List α}
    (hnd : NoDup xs) (hsub : ∀ x, x ∈ xs → x ∈ ys) : xs.length ≤ ys.length := by
  induction hnd generalizing ys with
  | nil => exact Nat.zero_le _
  | @cons a as ha _ ih =>
    have hay : a ∈ ys := hsub a (List.Mem.head _)
    have hsub' : ∀ x, x ∈ as → x ∈ eraseFirst a ys := by
      intro x hx
      have hne : x ≠ a := fun hxa => ha (hxa ▸ hx)
      exact eraseFirst_mem_of_ne (hsub x (List.Mem.tail _ hx)) hne
    have hle : as.length ≤ (eraseFirst a ys).length := ih hsub'
    have hlen : (eraseFirst a ys).length + 1 = ys.length := length_eraseFirst_of_mem hay
    change as.length + 1 ≤ ys.length
    omega

theorem noDup_map {α : Type u} {β : Type v} {f : α → β} {xs : List α}
    (hinj : ∀ a b, f a = f b → a = b) (hnd : NoDup xs) : NoDup (xs.map f) := by
  induction hnd with
  | nil => exact NoDup.nil
  | @cons x xs hx _ ih =>
    apply NoDup.cons
    · intro hmem
      match List.mem_map.mp hmem with
      | ⟨y, hy, hfy⟩ =>
        have hEq : y = x := hinj y x hfy
        rw [hEq] at hy
        exact hx hy
    · exact ih

theorem noDup_append {α : Type u} {xs ys : List α}
    (hxs : NoDup xs) (hys : NoDup ys) (hdisj : ∀ x, x ∈ xs → x ∉ ys) :
    NoDup (xs ++ ys) := by
  induction hxs with
  | nil => exact hys
  | @cons a as ha _ ih =>
    apply NoDup.cons
    · intro hmem
      cases List.mem_append.mp hmem with
      | inl has => exact ha has
      | inr hays => exact hdisj a (List.Mem.head _) hays
    · exact ih (fun x hx => hdisj x (List.Mem.tail _ hx))

theorem exists_mem_not_in_of_lt_length {α : Type u} [DecidableEq α] {xs ys : List α}
    (hnd : NoDup ys) (hlt : xs.length < ys.length) : ∃ y, y ∈ ys ∧ y ∉ xs := by
  induction hnd generalizing xs with
  | nil =>
    exact False.elim (Nat.not_lt_zero xs.length hlt)
  | @cons a as ha _ ih =>
    cases hmem : memB a xs with
    | false =>
      have hna : a ∉ xs := fun hin =>
        let htrue : memB a xs = true := memB_true_iff.mpr hin
        Bool.noConfusion (hmem.symm.trans htrue)
      exact ⟨a, List.Mem.head _, hna⟩
    | true =>
      have hin : a ∈ xs := memB_true_iff.mp hmem
      have hlen : (eraseFirst a xs).length + 1 = xs.length := length_eraseFirst_of_mem hin
      have hlt' : (eraseFirst a xs).length < as.length := by
        change xs.length < as.length + 1 at hlt
        omega
      match ih hlt' with
      | ⟨y, hyas, hynot⟩ =>
        have hyne : y ≠ a := fun hya => ha (hya ▸ hyas)
        have hynotxs : y ∉ xs := fun hyxs => hynot (eraseFirst_mem_of_ne hyxs hyne)
        exact ⟨y, List.Mem.tail _ hyas, hynotxs⟩

end RLCore
