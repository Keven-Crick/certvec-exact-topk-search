-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Arith

/-!
# CertVec.TopK (statements 18 to 21)

Items are numbered from 0, `s i` is the exact score of item `i`. The answer is the ordered list of the `k` best items: greater
score first, and on equal scores the smaller id. A scan tests items against a threshold `θ` and may skip them; what is left is
compared exactly. Shown here: whatever the order of the scan, and whichever tests it runs, the answer is the same list.
-/

namespace CertVec

open FeatureSplit

/-! ## Sorting by insertion -/

section Sorting

variable {β : Type} (R : β → β → Prop) [DecidableRel R]

/-- Puts `a` in front of the first entry that it comes before. -/
def insertBy (a : β) : List β → List β
  | [] => [a]
  | b :: l => if R a b then a :: b :: l else b :: insertBy a l

/-- The list in the order `R`. -/
def sortBy : List β → List β
  | [] => []
  | a :: l => insertBy R a (sortBy l)

theorem insertBy_perm (a : β) (l : List β) : (insertBy R a l).Perm (a :: l) := by
  induction l with
  | nil => exact List.Perm.refl _
  | cons b l ih =>
    unfold insertBy
    by_cases h : R a b <;> simp only [h, ↓reduceIte]
    · exact List.Perm.refl _
    · exact (ih.cons b).trans (List.Perm.swap a b l)

theorem sortBy_perm (l : List β) : (sortBy R l).Perm l := by
  induction l with
  | nil => exact List.Perm.refl _
  | cons a l ih => exact (insertBy_perm R a _).trans (ih.cons a)

theorem insertBy_pairwise (trans : ∀ a b c, R a b → R b c → R a c) (a : β) (l : List β) (h : ∀ b, b ∈ l → ¬R a b → R b a)
    (hl : l.Pairwise R) : (insertBy R a l).Pairwise R := by
  induction l with
  | nil => exact List.pairwise_singleton R a
  | cons b l ih =>
    have hb := List.pairwise_cons.mp hl
    unfold insertBy
    by_cases hab : R a b <;> simp only [hab, ↓reduceIte]
    · refine List.pairwise_cons.mpr ⟨fun c hc => ?_, hl⟩
      cases List.mem_cons.mp hc with
      | inl hcb => exact hcb ▸ hab
      | inr hcl => exact trans a b c hab (hb.1 c hcl)
    · refine List.pairwise_cons.mpr ⟨fun c hc => ?_, ih (fun c hc => h c (List.mem_cons_of_mem b hc)) hb.2⟩
      cases List.mem_cons.mp ((insertBy_perm R a l).mem_iff.mp hc) with
      | inl hca => exact hca ▸ h b List.mem_cons_self hab
      | inr hcl => exact hb.1 c hcl

theorem sortBy_pairwise (trans : ∀ a b c, R a b → R b c → R a c) (l : List β)
    (total : l.Pairwise fun a b => ¬R a b → R b a) : (sortBy R l).Pairwise R := by
  induction l with
  | nil => exact List.Pairwise.nil
  | cons a l ih =>
    have h := List.pairwise_cons.mp total
    exact insertBy_pairwise R trans a _ (fun b hb => h.1 b ((sortBy_perm R l).mem_iff.mp hb)) (ih h.2)

end Sorting

variable {α : Type} [LinOrdField α] [DecidableLE α]

instance instDecidableLTOfLE (a b : α) : Decidable (a < b) := decidable_of_iff _ (flt_iff a b).symm

instance instDecidableEqOfLE (a b : α) : Decidable (a = b) :=
  decidable_of_iff (a ≤ b ∧ b ≤ a) ⟨fun h => fle_antisymm h.1 h.2, fun h => h ▸ ⟨fle_refl a, fle_refl a⟩⟩

/-! ## The answer -/

/-- `i` beats `j`: greater score, or the same score and the smaller id. -/
def Beats (s : Nat → α) (i j : Nat) : Prop := s j < s i ∨ (s i = s j ∧ i < j)

instance (s : Nat → α) : DecidableRel (Beats s) := fun _ _ => inferInstanceAs (Decidable (_ ∨ _))

/-- The best `k` items of a list, best first. -/
def best (k : Nat) (s : Nat → α) (l : List Nat) : List Nat := (sortBy (Beats s) l).take k

/-- The answer by definition: the best `k` of all items `0, ..., N - 1`. -/
def topk (k : Nat) (s : Nat → α) (N : Nat) : List Nat := best k s (List.range N)

omit [DecidableLE α] in
theorem Beats.trans {s : Nat → α} {a b c : Nat} (h1 : Beats s a b) (h2 : Beats s b c) : Beats s a c := by
  unfold Beats at *
  rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2
  · exact Or.inl (flt_trans h2 h1)
  · exact Or.inl (h2.1 ▸ h1)
  · exact Or.inl (h1.1 ▸ h2)
  · exact Or.inr ⟨h1.1.trans h2.1, Nat.lt_trans h1.2 h2.2⟩

omit [DecidableLE α] in
theorem Beats.asymm {s : Nat → α} {a b : Nat} (h1 : Beats s a b) : ¬Beats s b a := by
  intro h2
  unfold Beats at *
  rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2
  · exact flt_irrefl _ (flt_trans h1 h2)
  · exact flt_irrefl _ (h2.1 ▸ h1)
  · exact flt_irrefl _ (h1.1 ▸ h2)
  · omega

omit [DecidableLE α] in
theorem Beats.total {s : Nat → α} {a b : Nat} (h : a ≠ b) (h1 : ¬Beats s a b) : Beats s b a := by
  unfold Beats at *
  cases fle_total (s a) (s b) with
  | inl hle =>
    by_cases heq : s a = s b
    · refine Or.inr ⟨heq.symm, ?_⟩
      have : ¬a < b := fun hlt => h1 (Or.inr ⟨heq, hlt⟩)
      omega
    · exact Or.inl ((flt_iff _ _).mpr ⟨hle, fun h' => heq (fle_antisymm hle h')⟩)
  | inr hle =>
    by_cases heq : s a = s b
    · refine Or.inr ⟨heq.symm, ?_⟩
      have : ¬a < b := fun hlt => h1 (Or.inr ⟨heq, hlt⟩)
      omega
    · exact absurd (Or.inl ((flt_iff _ _).mpr ⟨hle, fun h' => heq (fle_antisymm h' hle)⟩)) h1

theorem sorted_pairwise (s : Nat → α) {l : List Nat} (hl : l.Nodup) : (sortBy (Beats s) l).Pairwise (Beats s) :=
  sortBy_pairwise (Beats s) (fun _ _ _ => Beats.trans) l (hl.imp fun h => Beats.total h)

omit [DecidableLE α] in
theorem nodup_of_pairwise {s : Nat → α} {l : List Nat} (h : l.Pairwise (Beats s)) : l.Nodup :=
  h.imp fun hab heq => by subst heq; exact hab.asymm hab

theorem best_pairwise (k : Nat) (s : Nat → α) {l : List Nat} (hl : l.Nodup) : (best k s l).Pairwise (Beats s) :=
  (sorted_pairwise s hl).take

theorem best_length (k : Nat) (s : Nat → α) (l : List Nat) : (best k s l).length = min k l.length := by
  rw [best, List.length_take, (sortBy_perm _ l).length_eq]

theorem best_subset {k : Nat} {s : Nat → α} {l : List Nat} {a : Nat} (h : a ∈ best k s l) : a ∈ l :=
  (sortBy_perm _ l).mem_iff.mp (List.mem_of_mem_take h)

/-- Everything in the answer beats everything that is not. -/
theorem best_beats_rest {k : Nat} {s : Nat → α} {l : List Nat} (hl : l.Nodup) {a b : Nat} (ha : a ∈ best k s l) (hb : b ∈ l)
    (hb' : b ∉ best k s l) : Beats s a b := by
  have h := sorted_pairwise s hl
  rw [← List.take_append_drop k (sortBy (Beats s) l), List.pairwise_append] at h
  refine h.2.2 a ha b ?_
  have hmem : b ∈ (sortBy (Beats s) l).take k ++ (sortBy (Beats s) l).drop k := by
    rw [List.take_append_drop]; exact (sortBy_perm _ l).mem_iff.mpr hb
  exact (List.mem_append.mp hmem).resolve_left hb'

/-- These properties determine the answer: a sorted list of `min k n` items of `l`, each of which beats all items left out. -/
theorem best_unique {k : Nat} {s : Nat → α} {l t : List Nat} (hl : l.Nodup) (sorted : t.Pairwise (Beats s)) (sub : ∀ a ∈ t, a ∈ l)
    (len : t.length = min k l.length) (rest : ∀ a ∈ t, ∀ b ∈ l, b ∉ t → Beats s a b) : best k s l = t := by
  have hb := best_pairwise k s hl
  have nb := nodup_of_pairwise hb
  have nt := nodup_of_pairwise sorted
  have hlen : (best k s l).length = t.length := (best_length k s l).trans len.symm
  -- one list has an entry that the other has not only if this holds both ways, and then the two entries beat each other
  have swap {x y : List Nat} (nx : x.Nodup) (h : x.length = y.length) {a : Nat} (ha : a ∈ y) (hax : a ∉ x) : ∃ b, b ∈ x ∧ b ∉ y := by
    refine Classical.byContradiction fun hno => ?_
    have hsub : a :: x ⊆ y := fun c hc => by
      cases List.mem_cons.mp hc with
      | inl h => exact h ▸ ha
      | inr h => exact Classical.byContradiction fun hcy => hno ⟨c, h, hcy⟩
    have := (List.nodup_cons.mpr ⟨hax, nx⟩).length_le_of_subset hsub
    rw [List.length_cons] at this
    omega
  refine List.Perm.eq_of_pairwise (fun a b _ _ h1 h2 => absurd h2 h1.asymm) hb sorted
    ((List.perm_ext_iff_of_nodup nb nt).mpr fun a => ⟨fun ha => ?_, fun ha => ?_⟩)
  · refine Classical.byContradiction fun hat => ?_
    obtain ⟨b, hbt, hbb⟩ := swap nt hlen.symm ha hat
    exact (rest b hbt a (best_subset ha) hat).asymm (best_beats_rest hl ha (sub b hbt) hbb)
  · refine Classical.byContradiction fun hab => ?_
    obtain ⟨b, hbb, hbt⟩ := swap nb hlen ha hab
    exact (rest a ha b (best_subset hbb) hbt).asymm (best_beats_rest hl hbb (sub a ha) hab)

theorem mem_topk_lt {k N j : Nat} {s : Nat → α} (h : j ∈ topk k s N) : j < N := List.mem_range.mp (best_subset h)

/-- An item that `k` different items beat is not in the answer. -/
theorem not_mem_topk_of_beaten {k N x : Nat} {s : Nat → α} {w : List Nat} (hw : w.Nodup) (hk : w.length = k)
    (h : ∀ i ∈ w, i < N ∧ Beats s i x) : x ∉ topk k s N := by
  intro hx
  have hsub : x :: w ⊆ topk k s N := fun i hi => by
    cases List.mem_cons.mp hi with
    | inl hix => exact hix ▸ hx
    | inr hiw =>
      refine Classical.byContradiction fun hout => ?_
      exact (h i hiw).2.asymm (best_beats_rest List.nodup_range hx (List.mem_range.mpr (h i hiw).1) hout)
  have hxw : x ∉ w := fun hxw => (h x hxw).2.asymm (h x hxw).2
  have h1 := (List.nodup_cons.mpr ⟨hxw, hw⟩).length_le_of_subset hsub
  have h2 := best_length k s (List.range N)
  rw [List.length_cons] at h1
  unfold topk at h1
  omega

/-! ## Skipping -/

/-- **18.** An item may be skipped if an upper bound of its score is strictly below a threshold that the lower ends of `k` different
scored items reach. -/
theorem skip_not_in_topk {k N x : Nat} {s lo : Nat → α} {ub θ : α} (hub : s x ≤ ub) (hskip : ub < θ) (w : List Nat) (hw : w.Nodup)
    (hk : w.length = k) (hN : ∀ i ∈ w, i < N) (hlo : ∀ i ∈ w, lo i ≤ s i) (hθ : ∀ i ∈ w, θ ≤ lo i) : x ∉ topk k s N :=
  not_mem_topk_of_beaten hw hk fun i hi =>
    ⟨hN i hi, Or.inl (flt_of_le_of_lt hub (flt_of_lt_of_le hskip (fle_trans (hθ i hi) (hlo i hi))))⟩

/-- **19.** An item with the same score as the `k`-th best item `m` is never skipped. -/
theorem tie_kept {k N x m : Nat} {s lo : Nat → α} {ub θ : α} (hm : (topk k s N)[k - 1]? = some m) (tie : s x = s m) (hub : s x ≤ ub)
    (w : List Nat) (hw : w.Nodup) (hk : w.length = k) (hN : ∀ i ∈ w, i < N) (hlo : ∀ i ∈ w, lo i ≤ s i) (hθ : ∀ i ∈ w, θ ≤ lo i) :
    ¬ub < θ := fun hskip =>
  skip_not_in_topk (tie ▸ hub) hskip w hw hk hN hlo hθ (List.mem_of_getElem? hm)

/-! ## The threshold -/

/-- The `k`-th largest lower end of the scored items, nothing while fewer than `k` are scored. -/
def theta (k : Nat) (lo : Nat → α) (scored : List Nat) : Option α :=
  match k with
  | 0 => none
  | n + 1 => (sortBy (fun a b => b ≤ a) (scored.map lo))[n]?

/-- The number at place `n` of a list in descending order is at least `t` if and only if `n + 1` numbers are. -/
theorem le_getElem_iff {l : List α} (hl : l.Pairwise fun a b => b ≤ a) {n : Nat} (hn : n < l.length) (t : α) :
    t ≤ l[n] ↔ n + 1 ≤ l.countP fun a => decide (t ≤ a) := by
  have hp := List.pairwise_iff_getElem.mp hl
  constructor
  · intro h
    rw [← List.take_append_drop (n + 1) l, List.countP_append]
    have h1 : (l.take (n + 1)).countP (fun a => decide (t ≤ a)) = (l.take (n + 1)).length := by
      refine List.countP_eq_length.mpr fun a ha => ?_
      obtain ⟨i, hi, rfl⟩ := List.mem_take_iff_getElem.mp ha
      refine decide_eq_true ?_
      by_cases hin : i = n
      · subst hin; exact h
      · exact fle_trans h (hp i n (by omega) hn (by omega))
    rw [h1, List.length_take]
    omega
  · intro h
    refine Classical.byContradiction fun hnot => ?_
    rw [← List.take_append_drop n l, List.countP_append] at h
    have h1 : (l.drop n).countP (fun a => decide (t ≤ a)) = 0 := by
      refine List.countP_eq_zero.mpr fun a ha hta => ?_
      have hta := of_decide_eq_true hta
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
      rw [List.getElem_drop] at hta
      by_cases hi0 : i = 0
      · subst hi0; exact hnot hta
      · exact hnot (fle_trans hta (hp n (n + i) hn (by rw [List.length_drop] at hi; omega) (by omega)))
    have h2 := List.countP_le_length (p := fun a => decide (t ≤ a)) (l := l.take n)
    rw [List.length_take] at h2
    omega

theorem sorted_desc (l : List α) : (sortBy (fun a b => b ≤ a) l).Pairwise fun a b => b ≤ a :=
  sortBy_pairwise (fun a b => b ≤ a) (fun _ _ _ h1 h2 => fle_trans h2 h1) l
    (List.pairwise_of_forall fun a b h => (fle_total a b).resolve_right h)

/-- What `theta` says: `t` is at most the `k`-th largest lower end if and only if `k` lower ends are at least `t`. -/
theorem le_theta_iff {k : Nat} {lo : Nat → α} {scored : List Nat} {θ : α} (h : theta k lo scored = some θ) (t : α) :
    t ≤ θ ↔ k ≤ scored.countP fun i => decide (t ≤ lo i) := by
  cases k with
  | zero => exact nomatch h
  | succ n =>
    obtain ⟨hn, h⟩ := List.getElem?_eq_some_iff.mp h
    rw [← h, le_getElem_iff (sorted_desc _) hn, (sortBy_perm _ _).countP_eq, List.countP_map]
    rfl

theorem theta_isSome {k : Nat} (hk : 0 < k) (lo : Nat → α) {scored : List Nat} (h : k ≤ scored.length) : ∃ θ, theta k lo scored = some θ := by
  cases k with
  | zero => omega
  | succ n =>
    have hn : n < (sortBy (fun a b => b ≤ a) (scored.map lo)).length := by
      rw [(sortBy_perm _ _).length_eq, List.length_map]; omega
    exact ⟨_, List.getElem?_eq_getElem hn⟩

theorem length_of_theta {k : Nat} {lo : Nat → α} {scored : List Nat} {θ : α} (h : theta k lo scored = some θ) : 0 < k ∧ k ≤ scored.length := by
  cases k with
  | zero => exact nomatch h
  | succ n =>
    obtain ⟨hn, _⟩ := List.getElem?_eq_some_iff.mp h
    rw [(sortBy_perm _ _).length_eq, List.length_map] at hn
    omega

/-- **20.** The threshold exists from the `k`-th scored item on and never decreases when more items are scored. -/
theorem theta_mono {k : Nat} {lo : Nat → α} {scored : List Nat} {θ : α} (h : theta k lo scored = some θ) (new : List Nat) :
    ∃ θ', theta k lo (new ++ scored) = some θ' ∧ θ ≤ θ' := by
  obtain ⟨hk, hlen⟩ := length_of_theta h
  obtain ⟨θ', h'⟩ := theta_isSome hk lo (scored := new ++ scored) (by rw [List.length_append]; omega)
  refine ⟨θ', h', (le_theta_iff h' θ).mpr ?_⟩
  have := (le_theta_iff h θ).mp (fle_refl θ)
  rw [List.countP_append]
  omega

/-- A threshold that is at most `theta` is reached by the lower ends of `k` different scored items, as statement 18 wants it. -/
theorem theta_witnesses {k : Nat} {lo : Nat → α} {scored : List Nat} {t θ : α} (h : theta k lo scored = some t) (hθ : θ ≤ t)
    (once : scored.Nodup) : ∃ w : List Nat, w.Nodup ∧ w.length = k ∧ ∀ i ∈ w, i ∈ scored ∧ θ ≤ lo i := by
  refine ⟨(scored.filter fun i => decide (θ ≤ lo i)).take k, (once.filter _).take, ?_, fun i hi => ?_⟩
  · have := (le_theta_iff h θ).mp hθ
    rw [List.countP_eq_length_filter] at this
    rw [List.length_take]
    omega
  · have := List.mem_filter.mp (List.mem_of_mem_take hi)
    exact ⟨this.1, of_decide_eq_true this.2⟩

end CertVec
