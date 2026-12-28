-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.TopK

/-!
# CertVec.Exact (statement 21)

A scan is a list of steps in any order. Each step tests one item at one level against the threshold in use at that moment, or
scores one item. Tests of different items may be interleaved in every way, a threshold may be older than the newest one, and an
item may be tested at any levels, several times or not at all.
-/

namespace CertVec

open FeatureSplit

/-- `test j i θ`: item `j` is tested at level `i` against the threshold `θ`. `score j`: item `j` is scored, and its lower end counts
for the threshold from then on. -/
inductive Step (ι α : Type) where
  | test (j : Nat) (i : ι) (θ : α)
  | score (j : Nat)

/-- The items scored and the items skipped so far. -/
structure Progress where
  scored : List Nat
  skipped : List Nat

/-- What is left for the exact comparison: scored and not skipped. -/
def Progress.kept (p : Progress) : List Nat := p.scored.filter fun j => !p.skipped.contains j

variable {ι α : Type}

/-- One step. `skip j i θ` says whether the test of item `j` at level `i` against `θ` drops the item. -/
def Progress.next (skip : Nat → ι → α → Bool) (p : Progress) : Step ι α → Progress
  | .test j i θ => if skip j i θ then ⟨p.scored, j :: p.skipped⟩ else p
  | .score j => ⟨j :: p.scored, p.skipped⟩

/-- The whole scan. -/
def run (skip : Nat → ι → α → Bool) (steps : List (Step ι α)) : Progress := steps.foldl (Progress.next skip) ⟨[], []⟩

theorem mem_kept {p : Progress} {j : Nat} : j ∈ p.kept ↔ j ∈ p.scored ∧ j ∉ p.skipped := by
  simp [Progress.kept]

/-- Scoring only adds items. -/
theorem scored_grows (skip : Nat → ι → α → Bool) (steps : List (Step ι α)) (p : Progress) :
    ∃ new, (steps.foldl (Progress.next skip) p).scored = new ++ p.scored := by
  induction steps generalizing p with
  | nil => exact ⟨[], rfl⟩
  | cons e steps ih =>
    obtain ⟨new, h⟩ := ih (p.next skip e)
    cases e with
    | test j i θ =>
      refine ⟨new, h.trans (congrArg (new ++ ·) ?_)⟩
      unfold Progress.next
      by_cases hs : skip j i θ = true <;> simp only [hs, ↓reduceIte, Bool.false_eq_true]
    | score j => exact ⟨new ++ [j], h.trans (List.append_assoc new [j] p.scored).symm⟩

theorem scored_before (skip : Nat → ι → α → Bool) (before after : List (Step ι α)) :
    ∃ new, (run skip (before ++ after)).scored = new ++ (run skip before).scored := by
  unfold run
  rw [List.foldl_append]
  exact scored_grows skip after _

/-- Every skipped item was dropped by one of the tests. -/
theorem skipped_by_test (skip : Nat → ι → α → Bool) (steps : List (Step ι α)) (p : Progress) {j : Nat}
    (h : j ∈ (steps.foldl (Progress.next skip) p).skipped) :
    j ∈ p.skipped ∨ ∃ before i θ after, steps = before ++ .test j i θ :: after ∧ skip j i θ = true := by
  induction steps generalizing p with
  | nil => exact Or.inl h
  | cons e steps ih =>
    cases ih (p.next skip e) h with
    | inr later =>
      obtain ⟨before, i, θ, after, hs, hskip⟩ := later
      exact Or.inr ⟨e :: before, i, θ, after, congrArg (e :: ·) hs, hskip⟩
    | inl now =>
      cases e with
      | score a => exact Or.inl now
      | test a i θ =>
        unfold Progress.next at now
        by_cases hs : skip a i θ = true <;> simp only [hs, ↓reduceIte, Bool.false_eq_true] at now
        · cases List.mem_cons.mp now with
          | inl hja => subst hja; exact Or.inr ⟨[], i, θ, steps, rfl, hs⟩
          | inr hp => exact Or.inl hp
        · exact Or.inl now

variable [LinOrdField α] [DecidableLE α]

/-- Leaving out items that are not in the answer does not change it. -/
theorem best_of_superset {k N : Nat} {s : Nat → α} {l : List Nat} (hl : l.Nodup) (hN : ∀ j ∈ l, j < N) (h : ∀ j ∈ topk k s N, j ∈ l) :
    best k s l = topk k s N := by
  have hlen : l.length ≤ N := by
    have := hl.length_le_of_subset fun j hj => List.mem_range.mpr (hN j hj)
    rwa [List.length_range] at this
  have hnodup : (topk k s N).Nodup := nodup_of_pairwise (best_pairwise k s List.nodup_range)
  have hsub := hnodup.length_le_of_subset h
  have htop : (topk k s N).length = min k N := by rw [topk, best_length, List.length_range]
  refine best_unique hl (best_pairwise k s List.nodup_range) h (by omega) fun a ha b hb hout => ?_
  exact best_beats_rest List.nodup_range ha (List.mem_range.mpr (hN b hb)) hout

/-- **21.** The scan is exact. `ub j i` is an upper bound of the score of item `j` for every level `i` at which `j` is tested (`hub`), and
a test drops `j` only if that bound is strictly below the threshold (`hskip`). A threshold is valid when it is used if the lower
ends of `k` different items scored before that moment reach it (`hθ`). No item is scored twice, only items are scored, and in the
end every item was scored or skipped. Then the kept items contain the answer, and the best `k` of them under exact comparison are
the answer: the same ids in the same order. -/
theorem scan_exact {k N : Nat} (s lo : Nat → α) (ub : Nat → ι → α) (skip : Nat → ι → α → Bool) (steps : List (Step ι α))
    (hub : ∀ j i θ, .test j i θ ∈ steps → s j ≤ ub j i)
    (hskip : ∀ j i θ, .test j i θ ∈ steps → skip j i θ = true → ub j i < θ)
    (hlo : ∀ j, j < N → lo j ≤ s j)
    (hθ : ∀ before j i θ after, steps = before ++ .test j i θ :: after →
      ∃ w : List Nat, w.Nodup ∧ w.length = k ∧ ∀ a ∈ w, a ∈ (run skip before).scored ∧ θ ≤ lo a)
    (once : (run skip steps).scored.Nodup)
    (items : ∀ j ∈ (run skip steps).scored, j < N)
    (complete : ∀ j, j < N → j ∈ (run skip steps).scored ∨ j ∈ (run skip steps).skipped) :
    (∀ j ∈ topk k s N, j ∈ (run skip steps).kept) ∧ best k s (run skip steps).kept = topk k s N := by
  have not_skipped : ∀ j ∈ topk k s N, j ∉ (run skip steps).skipped := by
    intro j hj hsk
    cases skipped_by_test skip steps ⟨[], []⟩ hsk with
    | inl h => exact nomatch h
    | inr h =>
      obtain ⟨before, i, θ, after, hs, hfire⟩ := h
      have hmem : Step.test j i θ ∈ steps := by rw [hs]; exact List.mem_append_right _ List.mem_cons_self
      obtain ⟨w, hw, hk, hwit⟩ := hθ before j i θ after hs
      obtain ⟨new, hnew⟩ := scored_before skip before (.test j i θ :: after)
      have hN : ∀ a ∈ w, a < N := fun a ha =>
        items a (by rw [hs, hnew]; exact List.mem_append_right _ (hwit a ha).1)
      exact skip_not_in_topk (hub j i θ hmem) (hskip j i θ hmem hfire) w hw hk hN (fun a ha => hlo a (hN a ha))
        (fun a ha => (hwit a ha).2) hj
  have kept : ∀ j ∈ topk k s N, j ∈ (run skip steps).kept := fun j hj =>
    mem_kept.mpr ⟨(complete j (mem_topk_lt hj)).resolve_right (not_skipped j hj), not_skipped j hj⟩
  exact ⟨kept, best_of_superset (once.filter _) (fun j hj => items j (mem_kept.mp hj).1) kept⟩

/-! ## The shortcut at the end

The engine sorts what is left by the upper ends of the score intervals. If each of the first `k` intervals lies strictly above the
next one, this is the order of the exact scores and no exact score is computed. Otherwise all are compared exactly. -/

/-- In the first `k` places every interval lies strictly above the next one. -/
def separated (lo hi : Nat → α) : Nat → List Nat → Bool
  | n + 1, a :: b :: l => decide (hi b < lo a) && separated lo hi n (b :: l)
  | _, _ => true

/-- The returned list. -/
def finish (k : Nat) (s lo hi : Nat → α) (l : List Nat) : List Nat :=
  let c := sortBy (Beats hi) l
  if separated lo hi k c then c.take k else best k s l

theorem separated_beats {s lo hi : Nat → α} (n : Nat) (l : List Nat) (hs : ∀ j ∈ l, lo j ≤ s j ∧ s j ≤ hi j)
    (sorted : l.Pairwise (Beats hi)) (h : separated lo hi n l = true) :
    (l.take n).Pairwise (Beats s) ∧ ∀ a ∈ l.take n, ∀ b ∈ l.drop n, Beats s a b := by
  have hi_le {a b : Nat} (h : Beats hi a b) : hi b ≤ hi a := by
    cases h with
    | inl h => exact fle_of_lt h
    | inr h => rw [h.1]; exact fle_refl _
  induction n generalizing l with
  | zero => exact ⟨List.Pairwise.nil, fun a ha => nomatch ha⟩
  | succ n ih =>
    match l with
    | [] => exact ⟨List.Pairwise.nil, fun a ha => nomatch ha⟩
    | [a] => exact ⟨by rw [List.take_succ_cons, List.take_nil]; exact List.pairwise_singleton _ _, fun _ _ b hb => by
        rw [List.drop_succ_cons, List.drop_nil] at hb; exact nomatch hb⟩
    | a :: b :: l =>
      have hsep := Bool.and_eq_true_iff.mp h
      have hab := of_decide_eq_true hsep.1
      have sorted' := List.pairwise_cons.mp sorted
      have rest := ih (b :: l) (fun j hj => hs j (List.mem_cons_of_mem a hj)) sorted'.2 hsep.2
      -- `a` lies strictly above everything after it
      have above : ∀ c ∈ b :: l, Beats s a c := fun c hc => by
        have h1 : hi c ≤ hi b := by
          cases List.mem_cons.mp hc with
          | inl hcb => rw [hcb]; exact fle_refl _
          | inr hcl => exact hi_le ((List.pairwise_cons.mp sorted'.2).1 c hcl)
        exact Or.inl (flt_of_le_of_lt (fle_trans (hs c (List.mem_cons_of_mem a hc)).2 h1)
          (flt_of_lt_of_le hab (hs a List.mem_cons_self).1))
      rw [List.take_succ_cons, List.drop_succ_cons]
      refine ⟨List.pairwise_cons.mpr ⟨fun c hc => above c (List.mem_of_mem_take hc), rest.1⟩, fun c hc d hd => ?_⟩
      cases List.mem_cons.mp hc with
      | inl hca => rw [hca]; exact above d (List.mem_of_mem_drop hd)
      | inr hct => exact rest.2 c hct d hd

/-- The shortcut returns the same list as the exact comparison. -/
theorem finish_exact (k : Nat) {s lo hi : Nat → α} {l : List Nat} (hl : l.Nodup) (hs : ∀ j ∈ l, lo j ≤ s j ∧ s j ≤ hi j) :
    finish k s lo hi l = best k s l := by
  unfold finish
  by_cases h : separated lo hi k (sortBy (Beats hi) l) = true <;> simp only [h, ↓reduceIte, Bool.false_eq_true]
  have perm := sortBy_perm (Beats hi) l
  have key := separated_beats k _ (fun j hj => hs j (perm.mem_iff.mp hj)) (sorted_pairwise hi hl) h
  refine (best_unique hl key.1 (fun a ha => perm.mem_iff.mp (List.mem_of_mem_take ha)) ?_ fun a ha b hb hout => ?_).symm
  · rw [List.length_take, perm.length_eq]
  · refine key.2 a ha b ?_
    have hmem : b ∈ (sortBy (Beats hi) l).take k ++ (sortBy (Beats hi) l).drop k := by
      rw [List.take_append_drop]; exact perm.mem_iff.mpr hb
    exact (List.mem_append.mp hmem).resolve_left hout

end CertVec
