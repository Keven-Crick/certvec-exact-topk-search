-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertVec.Arith

/-!
# CertVec.Scan (statements 9 to 15)

The integers of the scan. `δ` is its unit. Table entries, sums and thresholds are natural numbers, as in the 8-bit and 16-bit
registers. Code tables have entries of one byte. Norm tables have entries of two bytes, `low + 256 high`.
-/

namespace CertVec

open FeatureSplit IVFPQCert

variable {α : Type} [LinOrdField α]

/-! ## Averages -/

/-- Average of two numbers, rounded up (`_mm256_avg_epu8`, `vrhaddq_u8`). -/
def avg2 (a b : Nat) : Nat := (a + b + 1) / 2

/-- **9.** Four times the average of the averages is never below the sum. -/
theorem quad_upper (a b c d : Nat) : a + b + c + d ≤ 4 * avg2 (avg2 a b) (avg2 c d) := by
  unfold avg2; omega

/-- **9.** And it is at most 4 above it. -/
theorem quad_slack (a b c d : Nat) : 4 * avg2 (avg2 a b) (avg2 c d) ≤ a + b + c + d + 4 := by
  unfold avg2; omega

/-- **10.** Tables `t = low + 256 high`: only the low bytes are averaged, the high bytes are added exactly. -/
theorem quad_split_upper (a b c d ha hb hc hd : Nat) :
    (a + 256 * ha) + (b + 256 * hb) + (c + 256 * hc) + (d + 256 * hd) ≤
      4 * avg2 (avg2 a b) (avg2 c d) + 256 * (ha + hb + hc + hd) := by
  have := quad_upper a b c d; omega

/-- **10.** The high bytes cost nothing: the result is again at most 4 above the sum. -/
theorem quad_split_slack (a b c d ha hb hc hd : Nat) :
    4 * avg2 (avg2 a b) (avg2 c d) + 256 * (ha + hb + hc + hd) ≤
      (a + 256 * ha) + (b + 256 * hb) + (c + 256 * hc) + (d + 256 * hd) + 4 := by
  have := quad_slack a b c d; omega

/-- The entries that four tables hold for the codes of one vector. -/
structure Quad where
  a : Nat
  b : Nat
  c : Nat
  d : Nat

/-- The sum of the four entries. -/
def Quad.total (x : Quad) : Nat := x.a + x.b + x.c + x.d

/-- What the scan adds for four code tables. An entry is stored in one byte and there is no second table, so whatever an entry has
above 255 is lost. -/
def Quad.value8 (x : Quad) : Nat := 4 * avg2 (avg2 (x.a % 256) (x.b % 256)) (avg2 (x.c % 256) (x.d % 256))

/-- What the scan adds for four norm tables: the low bytes averaged, the high bytes, from a second table, added exactly. (Storing the
high byte in 8 bits changes nothing, because the sum is taken modulo 65536: `high_byte_cut`.) -/
def Quad.value16 (x : Quad) : Nat := x.value8 + 256 * (x.a / 256 + x.b / 256 + x.c / 256 + x.d / 256)

theorem high_byte_cut (h : Nat) : 256 * (h % 256) % 65536 = 256 * h % 65536 := by omega

/-- **11.** Any number of quads: the scan never adds less than the entries. -/
theorem quads_upper (l : List Quad) : (l.map Quad.total).sum ≤ (l.map Quad.value16).sum := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    have h := quad_split_upper (x.a % 256) (x.b % 256) (x.c % 256) (x.d % 256) (x.a / 256) (x.b / 256) (x.c / 256) (x.d / 256)
    simp only [List.map_cons, List.sum_cons, Quad.total, Quad.value16, Quad.value8] at *
    omega

/-- **11.** And at most 4 per quad more, which is one per table. -/
theorem quads_slack (l : List Quad) : (l.map Quad.value16).sum ≤ (l.map Quad.total).sum + 4 * l.length := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    have h := quad_split_slack (x.a % 256) (x.b % 256) (x.c % 256) (x.d % 256) (x.a / 256) (x.b / 256) (x.c / 256) (x.d / 256)
    simp only [List.map_cons, List.sum_cons, List.length_cons, Quad.total, Quad.value16, Quad.value8] at *
    omega

/-- **11.** One byte per entry is enough if no entry is above 255. -/
theorem quads_upper8 (l : List Quad) (h : ∀ x ∈ l, x.a < 256 ∧ x.b < 256 ∧ x.c < 256 ∧ x.d < 256) :
    (l.map Quad.total).sum ≤ (l.map Quad.value8).sum := by
  have same : l.map Quad.value8 = l.map Quad.value16 := List.map_congr_left fun x hx => by
    have := h x hx
    simp only [Quad.value16]
    omega
  rw [same]
  exact quads_upper l

/-- **11.** The slack of one-byte entries, whatever they are. -/
theorem quads_slack8 (l : List Quad) : (l.map Quad.value8).sum ≤ (l.map Quad.total).sum + 4 * l.length := by
  refine Nat.le_trans ?_ (quads_slack l)
  induction l with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, Quad.value16] at *
    omega

/-- Entries `t 0, ..., t (4 n - 1)` of `4 n` tables, four at a time. -/
def quads (n : Nat) (t : Nat → Nat) : List Quad :=
  (List.range n).map fun i => ⟨t (4 * i), t (4 * i + 1), t (4 * i + 2), t (4 * i + 3)⟩

theorem quads_length (n : Nat) (t : Nat → Nat) : (quads n t).length = n := by
  rw [quads, List.length_map, List.length_range]

theorem quads_total (n : Nat) (t : Nat → Nat) : ((quads n t).map Quad.total).sum = sumNat (4 * n) t := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have step : sumNat (4 * (n + 1)) t = sumNat (4 * n) t + t (4 * n) + t (4 * n + 1) + t (4 * n + 2) + t (4 * n + 3) := rfl
    rw [step, ← ih, quads, List.range_succ]
    simp only [List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Quad.total, quads]
    omega

/-! ## The value of a vector -/

/-- What the scan adds for the codes of the first `n` levels. Level `i` has `4 (m i)` tables, and `t i a` is the entry of table `a` for
the code of the vector. -/
def codeSum (m : Nat → Nat) (t : Nat → Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => codeSum m t n + ((quads (m n) (t n)).map Quad.value8).sum

/-- The value of a vector after level `L`: the code tables of the levels `0, ..., L`, then the `4 nb` norm tables of level `L` with
entries `w b`. -/
def scanSum (m : Nat → Nat) (t : Nat → Nat → Nat) (nb : Nat) (w : Nat → Nat) (L : Nat) : Nat :=
  codeSum m t (L + 1) + ((quads nb w).map Quad.value16).sum

/-- The value is never below the sum of the entries if the entries of the code tables fit one byte. -/
theorem scanSum_upper (m : Nat → Nat) (t : Nat → Nat → Nat) (nb : Nat) (w : Nat → Nat) (L : Nat)
    (ht : ∀ i, i < L + 1 → ∀ a, a < 4 * m i → t i a < 256) :
    (sumNat (L + 1) fun i => sumNat (4 * m i) (t i)) + sumNat (4 * nb) w ≤ scanSum m t nb w L := by
  have codes (n : Nat) (hn : n ≤ L + 1) : (sumNat n fun i => sumNat (4 * m i) (t i)) ≤ codeSum m t n := by
    induction n with
    | zero => exact Nat.le_refl _
    | succ n ih =>
      have h := quads_upper8 (quads (m n) (t n)) fun x hx => by
        obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hx
        have hi := List.mem_range.mp hi
        exact ⟨ht n hn _ (by omega), ht n hn _ (by omega), ht n hn _ (by omega), ht n hn _ (by omega)⟩
      rw [quads_total] at h
      exact Nat.add_le_add (ih (by omega)) h
  have norms := quads_upper (quads nb w)
  rw [quads_total] at norms
  exact Nat.add_le_add (codes (L + 1) (Nat.le_refl _)) norms

theorem sumNat_add_one (n : Nat) (t : Nat → Nat) : (sumNat n fun i => t i + 1) = sumNat n t + n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumNat] at *; omega

/-- And at most one more per table, whatever the entries are. -/
theorem scanSum_slack (m : Nat → Nat) (t : Nat → Nat → Nat) (nb : Nat) (w : Nat → Nat) (L : Nat) :
    scanSum m t nb w L ≤ (sumNat (L + 1) fun i => sumNat (4 * m i) fun a => t i a + 1) + sumNat (4 * nb) fun b => w b + 1 := by
  have codes (n : Nat) : codeSum m t n ≤ sumNat n fun i => sumNat (4 * m i) fun a => t i a + 1 := by
    induction n with
    | zero => exact Nat.le_refl _
    | succ n ih =>
      have h := quads_slack8 (quads (m n) (t n))
      rw [quads_total, quads_length, ← sumNat_add_one] at h
      exact Nat.add_le_add ih h
  have norms := quads_slack (quads nb w)
  rw [quads_total, quads_length, ← sumNat_add_one] at norms
  exact Nat.add_le_add (codes (L + 1)) norms

/-! ## Tables -/

/-- **12.** Every table `i` holds integers `t i c` with `o i + δ t i c >= v i c` for all 16 codes `c`. Then the selected entries, summed
over all tables, bound the selected values. -/
theorem table_sound (n : Nat) (v : Nat → Fin 16 → α) (o : Nat → α) (t : Nat → Fin 16 → Nat) {δ : α}
    (h : ∀ i, i < n → ∀ c, v i c ≤ o i + δ * fOfNat (t i c)) (code : Nat → Fin 16) :
    (sumTo n fun i => v i (code i)) ≤ sumTo n o + δ * fOfNat (sumNat n fun i => t i (code i)) := by
  rw [fOfNat_sumNat, ← sumTo_mul_left, ← sumTo_add]
  exact sumTo_le fun i hi => h i hi (code i)

/-- **12.** The same for the tables of several levels. -/
theorem tables_sound (n : Nat) (T : Nat → Nat) (v : Nat → Nat → Fin 16 → α) (o : Nat → Nat → α) (t : Nat → Nat → Fin 16 → Nat) {δ : α}
    (h : ∀ i, i < n → ∀ a, a < T i → ∀ c, v i a c ≤ o i a + δ * fOfNat (t i a c)) (code : Nat → Nat → Fin 16) :
    (sumTo n fun i => sumTo (T i) fun a => v i a (code i a)) ≤
      (sumTo n fun i => sumTo (T i) (o i)) + δ * fOfNat (sumNat n fun i => sumNat (T i) fun a => t i a (code i a)) := by
  rw [fOfNat_sumNat, ← sumTo_mul_left, ← sumTo_add]
  exact sumTo_le fun i hi => table_sound (T i) (v i) (o i) (t i) (h i hi) (code i)

/-- The greatest of `n + 1` numbers. -/
def greatest : (n : Nat) → (Fin (n + 1) → α) → α
  | 0, v => v ⟨0, by omega⟩
  | n + 1, v => fmax (greatest n fun i => v ⟨i.val, by omega⟩) (v ⟨n + 1, by omega⟩)

theorem le_greatest (n : Nat) (v : Fin (n + 1) → α) (i : Fin (n + 1)) : v i ≤ greatest n v := by
  induction n with
  | zero =>
    have : i = ⟨0, by omega⟩ := Fin.ext (by omega)
    rw [this]
    exact fle_refl _
  | succ n ih =>
    by_cases h : i.val = n + 1
    · have : i = ⟨n + 1, by omega⟩ := Fin.ext h
      rw [this]
      exact fle_fmax_right _ _
    · exact fle_trans (ih (fun i => v ⟨i.val, by omega⟩) ⟨i.val, by omega⟩) (fle_fmax_left _ _)

theorem greatest_le (n : Nat) (v : Fin (n + 1) → α) {b : α} (h : ∀ i, v i ≤ b) : greatest n v ≤ b := by
  induction n with
  | zero => exact h _
  | succ n ih => exact fmax_le (ih _ fun i => h _) (h _)

/-- The greatest and the least of the 16 values of a table, and their difference. -/
def maxOf (v : Fin 16 → α) : α := greatest 15 v
def minOf (v : Fin 16 → α) : α := -greatest 15 fun c => -v c
def rangeOf (v : Fin 16 → α) : α := maxOf v - minOf v

theorem le_maxOf (v : Fin 16 → α) (c : Fin 16) : v c ≤ maxOf v := le_greatest 15 v c

theorem maxOf_le (v : Fin 16 → α) {b : α} (h : ∀ c, v c ≤ b) : maxOf v ≤ b := greatest_le 15 v h

theorem minOf_le (v : Fin 16 → α) (c : Fin 16) : minOf v ≤ v c := by
  have := le_greatest 15 (fun c => -v c) c
  unfold minOf
  grind

theorem le_minOf (v : Fin 16 → α) {b : α} (h : ∀ c, b ≤ v c) : b ≤ minOf v := by
  have := greatest_le 15 (fun c => -v c) (b := -b) fun c => fneg_le_neg (h c)
  unfold minOf
  grind

theorem rangeOf_nonneg (v : Fin 16 → α) : 0 ≤ rangeOf v :=
  fsub_nonneg_of_le (fle_trans (minOf_le v 0) (le_maxOf v 0))

/-- The values of a code table before they are rounded: whatever lies more than `252 δ` below the greatest value is raised to that
level. -/
def clip (δ : α) (v : Fin 16 → α) : Fin 16 → α := fun c => fmax (v c) (maxOf v - fOfNat 252 * δ)

/-- **13.** Raising values to any floor `f` keeps every upper bound: a table that is right for the raised values is right for the values
themselves. -/
theorem clip_sound (v : Fin 16 → α) (f o : α) (t : Fin 16 → Nat) {δ : α} (h : ∀ c, fmax (v c) f ≤ o + δ * fOfNat (t c)) :
    ∀ c, v c ≤ o + δ * fOfNat (t c) := fun c => fle_trans (fle_fmax_left _ _) (h c)

/-- The range after clipping is the smaller one of the old range and `252 δ`. -/
theorem rangeOf_clip_le (v : Fin 16 → α) {δ : α} (hδ : 0 ≤ δ) : rangeOf (clip δ v) ≤ rangeOf v ∧ rangeOf (clip δ v) ≤ fOfNat 252 * δ := by
  have h0 : 0 ≤ fOfNat 252 * δ := fmul_nonneg (fOfNat_nonneg _) hδ
  have top : maxOf (clip δ v) ≤ maxOf v := maxOf_le _ fun c => fmax_le (le_maxOf v c) (by grind)
  have low : minOf v ≤ minOf (clip δ v) := le_minOf _ fun c => fle_trans (minOf_le v c) (fle_fmax_left _ _)
  have floor : maxOf v - fOfNat 252 * δ ≤ minOf (clip δ v) := le_minOf _ fun c => fle_fmax_right _ _
  unfold rangeOf
  constructor <;> grind

/-- The same in units of `δ`, as it stands in the budget. -/
theorem rangeOf_clip_div_le (v : Fin 16 → α) {δ : α} (hδ : 0 < δ) : rangeOf (clip δ v) / δ ≤ fmin (rangeOf v / δ) (fOfNat 252) := by
  have h := rangeOf_clip_le v (fle_of_lt hδ)
  exact fle_fmin (fdiv_le_div_of_nonneg_right h.1 hδ) (fdiv_le_of_le_mul hδ h.2)

/-- **13.** With the floor `max v - 252 δ` every entry is at most 253 and fits one byte. An entry is at most one unit above the range
of its table (`ht`), here the range after clipping. -/
theorem clip_entry_le (v : Fin 16 → α) {δ : α} (hδ : 0 < δ) (t : Fin 16 → Nat) (ht : ∀ c, fOfNat (t c) ≤ rangeOf (clip δ v) / δ + 1) :
    ∀ c, t c ≤ 253 := fun c => by
  have h1 := fle_trans (rangeOf_clip_div_le v hδ) (fmin_le_right _ _)
  have h2 := ht c
  have h3 : fOfNat (α := α) 254 = fOfNat 252 + 1 + 1 := rfl
  have h4 := fzero_lt_one (α := α)
  exact Nat.le_of_lt_succ (lt_of_fOfNat_lt (α := α) (by rw [h3]; grind))

/-- How such a table comes about (section 3.2). The values are counted in units of `δ` from the least one, on a grid that is shifted by
`φ`, and rounded up: `r c` is the integer with `x <= r c < x + 1` for `x = (v c - min v) / δ - φ`. The least of these integers, `r₀`, goes
into the offset. Then the entries `r c - r₀` satisfy both properties that the other statements ask for. -/
theorem table_of_ceil (v : Fin 16 → α) {δ φ : α} (hδ : 0 < δ) (r : Fin 16 → Int) (r₀ : Int) (first : ∃ c, r c = r₀) (least : ∀ c, r₀ ≤ r c)
    (up : ∀ c, (v c - minOf v) / δ - φ ≤ fOfInt (r c)) (near : ∀ c, fOfInt (r c) < (v c - minOf v) / δ - φ + 1) (c : Fin 16) :
    v c ≤ (minOf v + δ * (fOfInt r₀ + φ)) + δ * fOfNat (r c - r₀).toNat ∧ fOfNat (r c - r₀).toNat ≤ rangeOf v / δ + 1 := by
  have entry : fOfNat (α := α) (r c - r₀).toNat = fOfInt (r c) - fOfInt r₀ := by
    rw [← fOfInt_sub, ← fOfInt_ofNat, Int.toNat_of_nonneg (by have := least c; omega)]
  have cancel (c : Fin 16) : δ * ((v c - minOf v) / δ) = v c - minOf v := by
    rw [fmul_comm, fdiv_mul_cancel _ (fne_of_gt hδ)]
  rw [entry]
  constructor
  · have h := fmul_le_mul_of_nonneg_left (up c) (fle_of_lt hδ)
    have := cancel c
    grind
  · obtain ⟨c₀, hc₀⟩ := first
    have h1 := up c₀
    rw [hc₀] at h1
    have h2 := fdiv_nonneg (fsub_nonneg_of_le (minOf_le v c₀)) hδ
    have h3 : (v c - minOf v) / δ ≤ rangeOf v / δ := fdiv_le_div_of_nonneg_right (fsub_le_sub_right (le_maxOf v c) _) hδ
    have h4 := near c
    grind

/-! ## The 16-bit sum -/

/-- **14.** No 16-bit sum wraps. Level `i` has `4 (m i)` code tables with values `v i a` and entries `t i a`, and `4 nb` norm tables with
values `w i b` and entries `r i b`. Code tables are clipped, and an entry is at most one unit above the range of its table. If, in
units of `δ`, the ranges of all code tables, each cut at 252, and those of the norm tables of any one level add up to at most 65535
with two units more per table, then the value of every vector after every level is below 65536, so a 16-bit register holds the true
sum. One of the two units is for rounding the entries, the other for the averages. -/
theorem no_wrap {δ : α} (hδ : 0 < δ) (levels : Nat) (m : Nat → Nat) (nb : Nat)
    (v : Nat → Nat → Fin 16 → α) (t : Nat → Nat → Fin 16 → Nat)
    (ht : ∀ i, i < levels → ∀ a, a < 4 * m i → ∀ c, fOfNat (t i a c) ≤ rangeOf (clip δ (v i a)) / δ + 1)
    (w : Nat → Nat → Fin 16 → α) (r : Nat → Nat → Fin 16 → Nat)
    (hr : ∀ i, i < levels → ∀ b, b < 4 * nb → ∀ c, fOfNat (r i b c) ≤ rangeOf (w i b) / δ + 1)
    (budget : ∀ L, L < levels →
      (sumTo levels fun i => sumTo (4 * m i) fun a => fmin (rangeOf (v i a) / δ) (fOfNat 252) + fOfNat 2)
        + (sumTo (4 * nb) fun b => rangeOf (w L b) / δ + fOfNat 2) ≤ fOfNat 65535)
    (L : Nat) (hL : L < levels) (code : Nat → Nat → Fin 16) (edgeCode : Nat → Fin 16) :
    scanSum m (fun i a => t i a (code i a)) nb (fun b => r L b (edgeCode b)) L < 65536 ∧
      scanSum m (fun i a => t i a (code i a)) nb (fun b => r L b (edgeCode b)) L % 65536 =
        scanSum m (fun i a => t i a (code i a)) nb (fun b => r L b (edgeCode b)) L := by
  have two : fOfNat (α := α) 2 = 1 + 1 := fOfNat_two
  have slack := fOfNat_le (α := α) (scanSum_slack m (fun i a => t i a (code i a)) nb (fun b => r L b (edgeCode b)) L)
  rw [fOfNat_add, fOfNat_sumNat, fOfNat_sumNat, sumTo_congr fun i _ => fOfNat_sumNat (4 * m i) fun a => t i a (code i a) + 1] at slack
  -- every table stays within its share of the budget
  have code_share (i : Nat) (hi : i < levels) (a : Nat) (ha : a < 4 * m i) :
      fOfNat (t i a (code i a) + 1) ≤ fmin (rangeOf (v i a) / δ) (fOfNat 252) + fOfNat 2 := by
    have h1 := ht i hi a ha (code i a)
    have h2 := rangeOf_clip_div_le (v i a) hδ
    rw [fOfNat_add, fOfNat_one, two]
    grind
  have norm_share (b : Nat) (hb : b < 4 * nb) : fOfNat (r L b (edgeCode b) + 1) ≤ rangeOf (w L b) / δ + fOfNat 2 := by
    have h1 := hr L hL b hb (edgeCode b)
    rw [fOfNat_add, fOfNat_one, two]
    grind
  have share_nonneg (i : Nat) (_ : i < levels) :
      0 ≤ sumTo (4 * m i) fun a => fmin (rangeOf (v i a) / δ) (fOfNat 252) + fOfNat (α := α) 2 := sumTo_nonneg fun a _ => by
    have h1 : 0 ≤ fmin (rangeOf (v i a) / δ) (fOfNat 252) := fle_fmin (fdiv_nonneg (rangeOf_nonneg _) hδ) (fOfNat_nonneg _)
    have h2 := fOfNat_nonneg (α := α) 2
    grind
  have codes : (sumTo (L + 1) fun i => sumTo (4 * m i) fun a => fOfNat (α := α) (t i a (code i a) + 1)) ≤
      sumTo levels fun i => sumTo (4 * m i) fun a => fmin (rangeOf (v i a) / δ) (fOfNat 252) + fOfNat 2 :=
    fle_trans (sumTo_le fun i hi => sumTo_le fun a ha => code_share i (by omega) a ha) (sumTo_mono share_nonneg hL)
  have norms := sumTo_le norm_share
  have h : scanSum m (fun i a => t i a (code i a)) nb (fun b => r L b (edgeCode b)) L < 65536 := by
    have h1 := budget L hL
    have h2 : fOfNat (α := α) 65536 = fOfNat 65535 + 1 := rfl
    have h3 := fzero_lt_one (α := α)
    exact lt_of_fOfNat_lt (α := α) (by rw [h2]; grind)
  exact ⟨h, Nat.mod_eq_of_lt h⟩

/-! ## The skip rule -/

/-- **15.** `V < τ` implies that the score is strictly below `θ`. -/
theorem skip_sound {score A δ θ : α} {V τ : Nat} (hs : score ≤ A + δ * fOfNat V) (hδ : 0 < δ) (hτ : δ * (fOfNat τ - 1) < θ - A)
    (hV : V < τ) : score < θ := by
  have h1 : fOfNat (α := α) (V + 1) ≤ fOfNat τ := fOfNat_le hV
  rw [fOfNat_add, fOfNat_one] at h1
  have h2 := fmul_le_mul_of_nonneg_left h1 (fle_of_lt hδ)
  grind

/-- The engine takes `τ = ceil ((θ - A) / δ - ε)` with `ε = 1e-6`. Rounding up means `τ - 1 < (θ - A) / δ - ε`, and that is enough. -/
theorem tau_of_ceil {A δ θ ε : α} {τ : Nat} (hδ : 0 < δ) (hε : 0 ≤ ε) (h : fOfNat τ - 1 < (θ - A) / δ - ε) :
    δ * (fOfNat τ - 1) < θ - A := by
  have h1 : fOfNat τ - 1 < (θ - A) / δ := by grind
  have h2 := fmul_lt_mul_of_pos_left h1 hδ
  rwa [fmul_comm δ ((θ - A) / δ), fdiv_mul_cancel _ (fne_of_gt hδ)] at h2

end CertVec
