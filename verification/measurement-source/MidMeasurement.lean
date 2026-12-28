import Std
import Measurement

namespace MidMeasurement

-- CubeCL binds the first target to the low outcome bit. This fold uses its
-- advancing target index; Measurement.pack is the independent specification.
def foldPack (digit : Nat → Nat) (targets : List Nat) (position acc : Nat) : Nat :=
  (targets.zipIdx position).foldl
    (fun value (target, bit) => value ||| digit target <<< bit) acc

def packLoop (basis : Nat) := foldPack (fun target => (basis.testBit target).toNat)

private theorem pack_shift (n position : Nat) (b : Bool) :
    (n <<< (position+1)) ||| (b.toNat <<< position) = (b.toNat + 2*n) <<< position := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases h : position ≤ i
  · by_cases first : position = i
    · subst i
      have next : ¬ position+1 ≤ position := by omega
      simp only [next, decide_false, Bool.false_and, Bool.false_or, Nat.le_refl, decide_true,
        Bool.true_and, Nat.sub_self, Nat.testBit_zero]
      cases b <;> simp
    · have next : position + 1 ≤ i := by omega
      have sub : i - position = (i - (position+1)).succ := by omega
      simp only [h, next, decide_true, Bool.true_and]
      rw [sub, Nat.testBit_succ, Nat.testBit_succ, Nat.add_mul_div_left _ _ (by decide : 0 < 2)]
      cases b <;> simp
  · have next : ¬ position+1 ≤ i := by omega
    simp [h, next]

theorem packLoop_eq (basis : Nat) (targets : List Nat) (position acc : Nat) :
    packLoop basis targets position acc = acc ||| Measurement.pack basis targets <<< position := by
  induction targets generalizing position acc with
  | nil => simp [packLoop, foldPack, Measurement.pack]
  | cons t ts ih =>
    simp only [packLoop, foldPack, List.zipIdx_cons, List.foldl_cons] at ih ⊢
    rw [ih, Measurement.pack, Nat.or_assoc, Nat.or_comm ((basis.testBit t).toNat <<< position),
      pack_shift]

theorem pack_fits (basis : Nat) (targets : List Nat) :
    Measurement.pack basis targets < 2^targets.length := by
  induction targets with
  | nil => simp [Measurement.pack]
  | cons q qs ih =>
    simp only [Measurement.pack, List.length_cons, Nat.pow_succ]
    cases basis.testBit q <;> simp <;> omega

-- In exact arithmetic the sample/write kernel selects the first positive bin
-- whose running strictly exceeds the threshold. A bad probability is not a
-- legitimate zero bin (the kernel latches an error independently).
def scan (threshold running : Rat) (index : Nat) : List Rat → Option Nat
  | [] => none
  | p :: tail =>
    if 0 < p then
      let next := running + p
      if threshold < next then some index else scan threshold next (index + 1) tail
    else scan threshold running (index+1) tail

private theorem exists_scan (items : List Rat) (threshold running : Rat) (index : Nat)
    (nonneg : ∀ p ∈ items, 0 ≤ p) (lower : running ≤ threshold)
    (upper : threshold < running + items.sum) :
    ∃ i, scan threshold running index items = some i ∧ index ≤ i ∧ i < index + items.length := by
  induction items generalizing running index with
  | nil => exact False.elim (Rat.not_lt.mpr lower (by simpa [Rat.add_zero] using upper))
  | cons p tail ih =>
    have pNonneg := nonneg p (by simp)
    have tailNonneg : ∀ w ∈ tail, 0 ≤ w := fun w hw => nonneg w (by simp [hw])
    have span : threshold < (running + p) + tail.sum := by
      rwa [Rat.add_assoc]
    by_cases pos : 0 < p
    · by_cases now : threshold < running + p
      · exact ⟨index, by simp [scan, pos, now]⟩
      · obtain ⟨j, found, lo, hi⟩ := ih (running+p) (index+1) tailNonneg (Rat.not_lt.mp now) span
        exact ⟨j, by simp [scan, pos, now, found], by omega, by simp; omega⟩
    · have zero : p = 0 := Rat.le_antisymm (Rat.not_lt.mp pos) pNonneg
      subst p
      obtain ⟨j, found, lo, hi⟩ := ih running (index+1) tailNonneg lower (by simpa [Rat.add_zero] using span)
      exact ⟨j, by simp [scan, found], by omega, by simp; omega⟩

theorem selects (items : List Rat) (threshold : Rat) (nonneg : ∀ p ∈ items, 0 ≤ p)
    (lower : 0 ≤ threshold) (upper : threshold < items.sum) :
    ∃ i, scan threshold 0 0 items = some i ∧ i < items.length := by
  obtain ⟨i, h, _, inside⟩ := exists_scan items threshold 0 0 nonneg lower (by simpa [Rat.zero_add] using upper)
  exact ⟨i, h, by simpa using inside⟩

theorem scan_hit (items : List Rat) (threshold running : Rat) (index i : Nat)
    (lower : running ≤ threshold)
    (nonneg : ∀ p ∈ items, 0 ≤ p)
    (ok : scan threshold running index items = some i) :
    ∃ offset pre p post, items = pre ++ p :: post ∧ pre.length = offset ∧
      i = index + offset ∧ 0 < p ∧
      running + pre.sum ≤ threshold ∧ threshold < running + (pre.sum + p) := by
  induction items generalizing running index with
  | nil => simp [scan] at ok
  | cons p tail ih =>
    have tailNonneg : ∀ w ∈ tail, 0 ≤ w := fun w hw => nonneg w (by simp [hw])
    by_cases pos : 0 < p
    · by_cases here : threshold < running + p
      · have eq : i = index := by simpa [scan, pos, here, eq_comm] using ok
        exact ⟨0, [], p, tail, rfl, rfl, by simpa, pos,
          by simpa [Rat.add_zero] using lower, by simpa [Rat.zero_add] using here⟩
      · obtain ⟨o, a, w, b, t, r, z, wp, lo, hi⟩ :=
          ih (running+p) (index+1) (Rat.not_lt.mp here) tailNonneg (by simpa [scan, pos, here] using ok)
        exact ⟨o+1, p::a, w, b, by simp [t], by simp [r], by omega, wp,
          by simpa [Rat.add_assoc] using lo, by simpa [Rat.add_assoc] using hi⟩
    · have zero : p = 0 := Rat.le_antisymm (Rat.not_lt.mp pos) (nonneg p (by simp))
      obtain ⟨o, a, w, b, t, r, z, wp, lo, hi⟩ :=
        ih running (index+1) lower tailNonneg (by simpa [scan, pos] using ok)
      exact ⟨o+1, p::a, w, b, by simp [t], by simp [r], by omega, wp,
        by simpa [zero, Rat.zero_add] using lo, by simpa [zero, Rat.zero_add] using hi⟩

abbrev Complex := Rat × Rat

def norm (z : Complex) := z.1 * z.1 + z.2 * z.2

def mass (projection : Nat → Nat) (state : List (Nat × Complex)) (outcome : Nat) : Rat :=
  (state.map fun (basis, z) => if projection basis = outcome then norm z else 0).sum

def project (projection : Nat → Nat) (selected : Nat) (scale : Rat)
    (state : List (Nat × Complex)) : List (Nat × Complex) :=
  state.map fun (basis, z) =>
    (basis, if projection basis = selected then (z.1 * scale, z.2 * scale) else (0, 0))

theorem project_mass (projection : Nat → Nat) (selected outcome : Nat) (scale : Rat)
    (state : List (Nat × Complex)) :
    mass projection (project projection selected scale state) outcome =
      if selected = outcome then (scale * scale) * mass projection state outcome else 0 := by
  induction state with
  | nil => simp [mass, project]
  | cons r rest ih =>
    obtain ⟨basis, re, im⟩ := r
    simp [project, mass] at ih ⊢
    by_cases h : selected = outcome
    · subst outcome
      by_cases p : projection basis = selected <;> simp [p, norm] at ih ⊢ <;> grind
    · by_cases p : projection basis = selected <;>
        by_cases q : projection basis = outcome <;> simp_all [norm, Rat.add_zero]

theorem repeat_projected (projection : Nat → Nat) (selected : Nat) (scale : Rat)
    (state : List (Nat × Complex)) (normalized : (scale*scale) * mass projection state selected = 1)
    (outcome : Nat) :
    mass projection (project projection selected scale state) outcome =
      if outcome = selected then 1 else 0 := by
  rw [project_mass]
  by_cases h : outcome = selected <;> simp_all [Ne.symm]

-- One row of an arbitrary subsequent linear transformation. Excluded
-- amplitudes contribute nothing, but all retained contributions interfere.
def nextRow (coefficient : Nat → Complex) : List (Nat × Complex) → Complex
  | [] => (0, 0)
  | (basis, re, im) :: rest =>
    let (cr, ci) := coefficient basis
    let (r, i) := nextRow coefficient rest
    (cr * re - ci * im + r, cr * im + ci * re + i)

private theorem nextRow_project_scale (projection : Nat → Nat) (selected : Nat)
    (scale : Rat) (coefficient : Nat → Complex) (state : List (Nat × Complex)) :
    let (r, i) := nextRow coefficient (project projection selected 1 state)
    nextRow coefficient (project projection selected scale state) = (r * scale, i * scale) := by
  induction state with
  | nil => simp [project, nextRow]
  | cons entry rest ih =>
    obtain ⟨basis, re, im⟩ := entry
    generalize h₀ : coefficient basis = c
    obtain ⟨cr, ci⟩ := c
    generalize h₁ : nextRow coefficient (project projection selected 1 rest) = tail at ih ⊢
    obtain ⟨r, i⟩ := tail
    have unfoldProject (s : Rat) :
        project projection selected s ((basis, re, im) :: rest) =
          (basis, if projection basis = selected then (re*s, im*s) else (0,0)) ::
            project projection selected s rest := rfl
    by_cases h : projection basis = selected <;>
      simp [unfoldProject, nextRow, h, h₀, h₁, ih] <;> grind

-- Cross-multiplied conditional Born probability for one next output row.
-- The denominator is the mass of THIS projected branch, not the full state.
theorem nextRow_conditioned (projection : Nat → Nat) (selected : Nat)
    (scale : Rat) (coefficient : Nat → Complex) (state : List (Nat × Complex))
    (normalized : scale * scale * mass projection state selected = 1) :
    mass projection state selected *
      norm (nextRow coefficient (project projection selected scale state)) =
      norm (nextRow coefficient (project projection selected 1 state)) := by
  rw [nextRow_project_scale]
  obtain ⟨r, i⟩ := nextRow coefficient (project projection selected 1 state)
  simp only [norm]
  grind

-- The result transport between the selection and projection kernels is u32
-- even in the U64-address specialization. Narrowing is lossless separately
-- from proving an in-range address.
theorem result_word (selected candidates : Nat) (valid : selected < candidates)
    (fits : candidates ≤ 2^32) :
    (BitVec.ofNat 32 selected).toNat = selected :=
  Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le valid fits)

private theorem scan_one (width selected index : Nat) (threshold weight : Rat)
    (inRange : index ≤ selected) (within : selected < index + width)
    (positive : 0 < weight) (fits : threshold < weight) :
    scan threshold 0 index ((List.range' index width).map fun b => if b = selected then weight else 0)
      = some selected := by
  induction width generalizing index with
  | zero => omega
  | succ remaining ih =>
    rw [List.range'_succ, List.map_cons]
    by_cases atHead : index = selected
    · simp [scan, atHead, Rat.zero_add, fits, positive]
    · simp [scan, atHead, ih (index+1) (by omega) (by omega)]

-- A subsequent scan after collapse needs only positive residual mass in
-- the same support, not norm exactly one in the stored representation.
theorem reselect_same_branch
    (width selected : Nat) (bins : Nat → Rat) (threshold : Rat)
    (valid : selected < width) (thresholdBound : threshold < bins selected)
    (positive : 0 < bins selected) (supported : ∀ i, i ≠ selected → bins i = 0) :
    scan threshold 0 0 ((List.range width).map bins) = some selected := by
  have eq : bins = fun b => if b = selected then bins selected else 0 := by
    funext b
    by_cases h : b = selected
    · simp [h]
    · simp [h, supported b h]
  conv => lhs; arg 4; arg 1; rw [eq]
  rw [List.range_eq_range']
  exact scan_one _ _ _ _ _ (by omega) (by simpa using valid) positive thresholdBound

theorem reselect_after_projection (targets : List Nat) (state : List (Nat × Complex))
    (selected : Nat) (scale threshold : Rat)
    (valid : selected < 2^targets.length)
    (thresholdBound : threshold < 1)
    (normalized : (scale * scale) * mass (fun b => Measurement.pack b targets) state selected = 1) :
    scan threshold 0 0 ((List.range (2^targets.length)).map
      (mass (fun b => Measurement.pack b targets)
        (project (fun b => Measurement.pack b targets) selected scale state))) = some selected := by
  have eq : mass (fun b => Measurement.pack b targets)
      (project (fun b => Measurement.pack b targets) selected scale state) =
      fun b => if b = selected then 1 else 0 :=
    funext (repeat_projected _ _ _ _ normalized)
  rw [eq, List.range_eq_range']
  exact scan_one _ _ _ _ _ (by omega) (by simpa using valid) (by decide) thresholdBound

-- Preserve the first failure within a shot; the two device paths later read
-- the status either directly (CUDA) or through the aggregation metadata (Metal).
def firstStatus (old new : Nat) : Nat := if old = 0 then new else old

theorem reported_success_iff (codes : List Nat) (old : Nat) :
    codes.foldl firstStatus old = 0 ↔ old = 0 ∧ ∀ code ∈ codes, code = 0 := by
  induction codes generalizing old with
  | nil => simp
  | cons code cs ih =>
    rw [List.foldl_cons, ih]
    simp only [List.mem_cons, forall_eq_or_imp]
    by_cases h : old = 0 <;> simp [firstStatus, h]

#print axioms packLoop_eq
#print axioms pack_fits
#print axioms selects
#print axioms scan_hit
#print axioms project_mass
#print axioms repeat_projected
#print axioms result_word
#print axioms reselect_same_branch
#print axioms reselect_after_projection
#print axioms reported_success_iff
end MidMeasurement
