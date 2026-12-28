import MeasurementProbability


namespace Accumulation

open MeasurementRoundoff (within)


structure Sum where
  main : Int
  correction : Int

structure Contribution where
  exact : Int
  stored : Int
  weightRadius : Int
  residualRadius : Int
  correctionRadius : Int
  additionRadius : Int

def operands (round : Int → Int) (total : Sum) (p : Contribution) : Int × Int × Int × Int :=
  let next := round (total.main + p.stored)
  let big := if total.main.natAbs ≥ p.stored.natAbs then total.main else p.stored
  let small := if total.main.natAbs ≥ p.stored.natAbs then p.stored else total.main
  let residualInput := big - next
  let correctionInput := round residualInput + small
  let additionInput := total.correction + round correctionInput
  (next, residualInput, correctionInput, additionInput)

def step (round : Int → Int) (total : Sum) (p : Contribution) : Sum :=
  let (next, _, _, additionInput) := operands round total p
  ⟨next, round additionInput⟩

def Contribution.radius (p : Contribution) : Int :=
  p.weightRadius + p.residualRadius + p.correctionRadius + p.additionRadius

def stepBound (round : Int → Int) (old : Sum) (p : Contribution) : Prop :=
  let (_, sub, correction, add) := operands round old p
  within p.stored p.exact p.weightRadius ∧
  within (round sub) sub p.residualRadius ∧
  within (round correction) correction p.correctionRadius ∧
  within (round add) add p.additionRadius

-- The main addition error cancels here. All intermediate operations must
-- succeed and admit finite dyadic values: infinity and NaN are not integers.
theorem step_error (round : Int → Int) (old : Sum) (p : Contribution)
    (valid : stepBound round old p) :
    within ((step round old p).main + (step round old p).correction)
      (old.main + old.correction + p.exact) p.radius := by
  unfold stepBound operands within at valid
  unfold step operands within Contribution.radius
  by_cases branch : old.main.natAbs ≥ p.stored.natAbs <;>
    simp only [branch, ite_true, ite_false] at * <;> omega

def exactTotal (ps : List Contribution) : Int := (ps.map Contribution.exact).sum

def errorTotal (ps : List Contribution) : Int := (ps.map Contribution.radius).sum

def traceBound (round : Int → Int) : List Contribution → Sum → Prop
  | [], _ => True
  | p :: rest, old => stepBound round old p ∧ traceBound round rest (step round old p)

theorem accumulate_error (round : Int → Int) (ps : List Contribution) (initial : Sum)
    (bounds : traceBound round ps initial) :
    let output := ps.foldl (step round) initial
    within (output.main + output.correction)
        (initial.main + initial.correction + exactTotal ps) (errorTotal ps) := by
  induction ps generalizing initial with
  | nil => simp [within, exactTotal, errorTotal]
  | cons p rest ih =>
    have ⟨hstep, hrest⟩ := bounds
    have hd := ih (step round initial p) hrest
    have hs := step_error round initial p hstep
    simp only [List.foldl_cons, exactTotal, List.map_cons, List.sum_cons, errorTotal] at *
    unfold within at *
    omega

theorem finish_error (round : Int → Int) (ps : List Contribution)
    (bounds : traceBound round ps ⟨0, 0⟩)
    (finishRadius : Int)
    (finishBound : let output := ps.foldl (step round) ⟨0, 0⟩
      within (round (output.main + output.correction)) (output.main + output.correction) finishRadius) :
    let output := ps.foldl (step round) ⟨0, 0⟩
    within (round (output.main + output.correction))
        (exactTotal ps) (errorTotal ps + finishRadius) := by
  have bound := accumulate_error round ps ⟨0, 0⟩ bounds
  dsimp at *
  unfold within at *
  omega

#print axioms finish_error
end Accumulation


namespace FloatingCDF

open MeasurementRoundoff (within)

-- All exact and stored numbers here use a shared integer unit.
-- Positive CDF bins and strict upper boundaries come from the exact CDF contract.

theorem ordered_step {storedT exactT storedW exactW tErr wErr : Int}
    (ht : within storedT exactT tErr) (hw : within storedW exactW wErr)
    (noNew : 0 < storedW → 0 < exactW)
    (nonnegativeT : 0 ≤ exactT)
    (away : 0 < exactW → exactT < exactW - (tErr + wErr) ∨
      exactW + (tErr + wErr) ≤ exactT) :
    (0 < storedW ∧ storedT < storedW) ↔ (0 < exactW ∧ exactT < exactW) := by
  unfold within at ht hw
  constructor
  · intro ⟨hp, hc⟩
    have pos := noNew hp
    exact ⟨pos, by rcases away pos with h | h <;> omega⟩
  · intro ⟨hp, hc⟩
    exact ⟨by rcases away hp with h | h <;> omega,
      by rcases away hp with h | h <;> omega⟩

theorem advance {storedT exactT storedW exactW successor tErr wErr localErr : Int}
    (ht : within storedT exactT tErr)
    (hw : within storedW exactW wErr)
    (hs : within successor (storedT - storedW) localErr) :
    within successor (exactT - exactW) (tErr + wErr + localErr) := by
  unfold within at *
  omega

structure Bin where
  exact : Int
  stored : Int
  weightRadius : Int
  subtractRadius : Int

def firstExact : List Bin → Int → Option Nat
  | [], _ => none
  | b :: rest, t => if 0 < b.exact ∧ t < b.exact then some 0
                    else (firstExact rest (t - b.exact)).map Nat.succ

def firstStored (round : Int → Int) : List Bin → Int → Option Nat
  | [], _ => none
  | b :: rest, t => if 0 < b.stored ∧ t < b.stored then some 0
                    else (firstStored round rest (round (t - b.stored))).map Nat.succ

-- Only compared prefixes are required to be separated. The tail is unreachable once
-- its predecessor's exact test succeeds. No unbounded-loop or iid assumption is hidden.
def adequate (round : Int → Int) : List Bin → Int → Int → Prop
  | [], _, _ => True
  | b :: rest, t, r =>
      within b.stored b.exact b.weightRadius ∧
      (0 < b.stored → 0 < b.exact) ∧
      (0 < b.exact → t < b.exact - (r + b.weightRadius) ∨
        b.exact + (r + b.weightRadius) ≤ t) ∧
      (¬(0 < b.exact ∧ t < b.exact) →
        (∀ x, within x t r → within (round (x - b.stored)) (x - b.stored) b.subtractRadius) ∧
        adequate round rest (t - b.exact) (r + b.weightRadius + b.subtractRadius))

theorem firstStored_refines (round : Int → Int) (bins : List Bin) {s t r : Int}
    (start : within s t r) (ready : adequate round bins t r) (lower : 0 ≤ t)
    (nonnegative : ∀ b ∈ bins, 0 ≤ b.exact) :
    firstStored round bins s = firstExact bins t := by
  induction bins generalizing s t r with
  | nil => rfl
  | cons b rest ih =>
    rcases ready with ⟨w, noNew, away, more⟩
    have positive := nonnegative b (by simp)
    have step := ordered_step start w noNew lower away
    simp only [firstStored, firstExact, step]
    split
    · rfl
    · rename_i skip
      rcases more skip with ⟨localErr, next⟩
      have nextLower : 0 ≤ t - b.exact := by omega
      have nonnegativeRest : ∀ p ∈ rest, 0 ≤ p.exact := fun p hp => nonnegative p (by simp [hp])
      exact congrArg (Option.map Nat.succ)
        (ih (advance start w (localErr _ start)) next nextLower nonnegativeRest)

theorem exact_selects (bins : List Bin) {t : Int}
    (nonnegative : ∀ b ∈ bins, 0 ≤ b.exact) (lower : 0 ≤ t)
    (upper : t < (bins.map Bin.exact).sum) :
    ∃ i, firstExact bins t = some i := by
  induction bins generalizing t with
  | nil => simp at upper; omega
  | cons head tail ih =>
      have hp := nonnegative head (by simp)
      have ht : ∀ b ∈ tail, 0 ≤ b.exact := fun b hb => nonnegative b (by simp [hb])
      simp only [firstExact]
      split
      · exact ⟨0, rfl⟩
      · rename_i skip
        simp only [List.map_cons, List.sum_cons] at upper
        have t' : 0 ≤ t - head.exact := by omega
        obtain ⟨i, h⟩ := ih ht t' (by omega)
        exact ⟨i.succ, by simp [h]⟩

def lastSupported : List Bin → Option Nat
  | [] => none
  | b :: rest => match lastSupported rest with
      | some i => some (i+1)
      | none => if 0 < b.stored then some 0 else none

def selectStored (round : Int → Int) (bins : List Bin) (t : Int) : Option Nat :=
  (firstStored round bins t).orElse (fun _ => lastSupported bins)

theorem selectStored_agrees_without_fallback (round : Int → Int) (bins : List Bin) {s t r : Int}
    (start : within s t r) (ready : adequate round bins t r)
    (nonnegative : ∀ b ∈ bins, 0 ≤ b.exact) (lower : 0 ≤ t) (upper : t < (bins.map Bin.exact).sum) :
    ∃ i, selectStored round bins s = some i ∧ firstExact bins t = some i := by
  obtain ⟨i, hit⟩ := exact_selects bins nonnegative lower upper
  exact ⟨i, by simp [selectStored, firstStored_refines round bins start ready lower nonnegative, hit], hit⟩


theorem firstStored_support (round : Int → Int) (bins : List Bin) (t : Int) {i : Nat}
    (h : firstStored round bins t = some i) :
    ∃ b, bins[i]? = some b ∧ 0 < b.stored := by
  induction bins generalizing t i with
  | nil => simp [firstStored] at h
  | cons b rest ih =>
      unfold firstStored at h
      split at h
      · rename_i crossed
        cases h
        exact ⟨b, by simp, crossed.1⟩
      · cases heq : firstStored round rest (round (t - b.stored)) with
        | none => simp [heq] at h
        | some j =>
          simp [heq] at h
          subst i
          obtain ⟨hit, hidx, hp⟩ := ih _ heq
          exact ⟨hit, by simpa using hidx, hp⟩

theorem lastSupported_support (bins : List Bin) {i : Nat} (h : lastSupported bins = some i) :
    ∃ b, bins[i]? = some b ∧ 0 < b.stored := by
  induction bins generalizing i with
  | nil => simp [lastSupported] at h
  | cons b rest ih =>
      unfold lastSupported at h
      cases heq : lastSupported rest with
      | none =>
        simp only [heq] at h
        split at h
        · rename_i pos
          cases h
          exact ⟨b, by simp, pos⟩
        · contradiction
      | some j =>
        simp [heq] at h
        subst i
        obtain ⟨hit, hidx, hp⟩ := ih heq
        exact ⟨hit, by simpa using hidx, hp⟩

theorem selectStored_supports_exact_if_noNew (round : Int → Int) (bins : List Bin)
    (t : Int) (i : Nat) (noNew : ∀ b ∈ bins, 0 < b.stored → 0 < b.exact)
    (h : selectStored round bins t = some i) :
    ∃ b, bins[i]? = some b ∧ 0 < b.exact := by
  have ⟨b, hidx, hp⟩ : ∃ b, bins[i]? = some b ∧ 0 < b.stored := by
    cases hf : firstStored round bins t with
    | none => exact lastSupported_support bins (by simpa [selectStored, hf] using h)
    | some j => exact firstStored_support round bins t (by simpa [selectStored, hf] using h)
  exact ⟨b, hidx, noNew b (List.mem_of_getElem? hidx) hp⟩

#print axioms selectStored_supports_exact_if_noNew
#print axioms selectStored_agrees_without_fallback
end FloatingCDF


namespace DyadicEnvelope

-- Grids are measured in a common rational unit small enough to encode all
-- exact operands and the exact result (e.g. dyadic products). In the selected
-- interval every point at this spacing is representable, not necessarily adjacent.
-- A finite nearest-rounded result is at least as close as each of those points.
theorem halfSpacing {exact rounded spacing : Int} (h : 0 < spacing)
    (nearGrid : ∀ q, exact - spacing ≤ q * spacing → q * spacing ≤ exact + spacing →
       (rounded - exact).natAbs ≤ (q * spacing - exact).natAbs) :
    2 * (rounded - exact).natAbs ≤ spacing.toNat := by
  let q := exact / spacing
  have m : exact % spacing + spacing * q = exact := Int.emod_add_mul_ediv exact spacing
  have hlo := Int.emod_nonneg exact (Int.ne_of_gt h)
  have hhi := Int.emod_lt_of_pos exact h
  have c : q * spacing = exact - exact % spacing := by
    rw [Int.mul_comm]; omega
  have d : (q+1) * spacing = q * spacing + spacing := by rw [Int.add_mul, Int.one_mul]
  have lo := nearGrid q (by omega) (by omega)
  have hi := nearGrid (q+1) (by omega) (by omega)
  rw [c] at lo
  rw [d, c] at hi
  omega

-- A binary32 magnitude has ≤24 significant bits, with binary exponent on its
-- integral significand in [-149,104]. Squaring doubles both bounds.
-- Thus this component product fits the significand and exponent of binary64
-- before rounding, even when the input binary32 is subnormal.
theorem f32_square_fits_binary64 (mantissa : Nat) (exp : Int)
    (mantissa_lt : mantissa < 2^24) (exp_range : -149 ≤ exp ∧ exp ≤ 104) :
    mantissa * mantissa < 2^53 ∧ -1022 ≤ exp + exp ∧ exp + exp ≤ 971 := by
  have b := Nat.mul_lt_mul_of_lt_of_lt mantissa_lt mantissa_lt
  dsimp at b
  omega

#print axioms halfSpacing
#print axioms f32_square_fits_binary64

end DyadicEnvelope


namespace SquareBorders

-- The midpoints are dictated by binary64 normal/subnormal spacing, not sampled
-- outputs. Around 2^-538, a significand m represents m * 2^-590;
-- (m * 2^-590)^2 = 2^-1075 iff m^2 = 2^105. The halfway tie is zero.
def firstNonzeroSig : Nat := Nat.sqrt (2^105) + 1

theorem firstNonzero_bracket : (firstNonzeroSig - 1)^2 ≤ 2^105 ∧
    2^105 < firstNonzeroSig^2 := by
  constructor
  · simpa [firstNonzeroSig, Nat.pow_succ] using Nat.sqrt_le (2^105)
  · simpa [firstNonzeroSig, Nat.pow_succ] using Nat.lt_succ_sqrt (2^105)

theorem firstNonzero_le_iff (m : Nat) : firstNonzeroSig ≤ m ↔ 2^105 < m^2 := by
  obtain ⟨hprev,hcut⟩ := firstNonzero_bracket
  have positive : 0 < firstNonzeroSig := by unfold firstNonzeroSig; omega
  constructor
  · intro h
    exact Nat.lt_of_lt_of_le hcut (Nat.pow_le_pow_left h 2)
  · intro h
    apply Nat.le_of_not_gt
    intro ha
    have hbound : m ≤ firstNonzeroSig - 1 := by omega
    exact Nat.not_lt_of_ge (Nat.le_trans (Nat.pow_le_pow_left hbound 2) hprev) h

-- The top midpoint is 2^1024 - 2^970, equivalent to 2^106 - 2^52
-- in squared units of 2^918. Adjacent magnitudes in this window are
-- (2^53-1)*2^459 and 2^53*2^459, the latter exactly 2^512.
theorem firstInfinite_bracket :
    (2^53-1 : Nat)^2 < 2^106-2^52 ∧ 2^106-2^52 ≤ (2^53 : Nat)^2 := by decide

#print axioms firstNonzero_le_iff
#print axioms firstInfinite_bracket
end SquareBorders


namespace MeasurementProjection

-- Unlike a proof that assumes every retained component survives arithmetic,
-- this postcondition only asks for one surviving component in the selected
-- branch. Smaller components may round to zero. Relative-phase accuracy is
-- a separate property, not implied by this support statement.
def maskedScale {α : Type} (zero : α) (multiply : α → α) (k : Nat)
    (basis : List (Nat × α)) : List (Nat × α) :=
  basis.map fun (label,value) => (label, if label = k then multiply value else zero)

theorem mass_has_witness {α : Type} (weight : α → Nat) (basis : List (Nat × α)) (k : Nat) :
    0 < mass weight k basis ↔ ∃ v, (k,v) ∈ basis ∧ 0 < weight v := by
  induction basis with
  | nil => simp [mass]
  | cons a bs ih =>
      obtain ⟨label, value⟩ := a
      by_cases same : label = k
      · subst label
        simp only [mass, List.map_cons, ↓reduceIte, List.sum_cons, List.mem_cons, Prod.mk.injEq,
          true_and] at *
        constructor
        · intro h
          rcases Nat.add_pos_iff_pos_or_pos.mp h with h | h
          · exact ⟨value, Or.inl rfl, h⟩
          · obtain ⟨v, hv, hw⟩ := ih.mp h
            exact ⟨v, Or.inr hv, hw⟩
        · rintro ⟨v, hv, hp⟩
          rcases hv with h | h
          · subst v
            omega
          · have h' := ih.mpr ⟨v, h, hp⟩
            omega
      · simpa [mass, same, Ne.symm same] using ih

theorem remeasurement_only_selected_if_any_survives {α : Type} (zero : α) (weight : α → Nat)
    (multiply : α → α) (hz : weight zero = 0) (basis : List (Nat × α)) {k j : Nat}
    (survives : ∃ v, (k,v) ∈ basis ∧ 0 < weight (multiply v)) :
    0 < mass weight j (maskedScale zero multiply k basis) ↔ j = k := by
  rw [mass_has_witness]
  constructor
  · rintro ⟨value, mem, positive⟩
    simp only [maskedScale, List.mem_map] at mem
    obtain ⟨⟨label, original⟩, _, same⟩ := mem
    have labelEq := congrArg Prod.fst same
    have valueEq := congrArg Prod.snd same
    by_cases chosen : label = k
    · simpa using labelEq.symm.trans chosen
    · simp [chosen] at valueEq
      rw [← valueEq, hz] at positive
      contradiction
  · intro chosen
    subst j
    obtain ⟨v, hv, hpos⟩ := survives
    refine ⟨multiply v, ?_, hpos⟩
    simp only [maskedScale, List.mem_map]
    exact ⟨(k,v), hv, by simp⟩

#print axioms remeasurement_only_selected_if_any_survives
end MeasurementProjection
namespace FloatingCDF

theorem lastSupported_exists (bins : List Bin) (witness : ∃ b ∈ bins, 0 < b.stored) :
    ∃ i, lastSupported bins = some i := by
  induction bins with
  | nil => simp at witness
  | cons p rest ih =>
    cases hf : lastSupported rest with
    | some i => exact ⟨i+1, by simp [lastSupported, hf]⟩
    | none =>
      obtain ⟨b, hb, hp⟩ := witness
      simp only [List.mem_cons] at hb
      rcases hb with rfl | hr
      · exact ⟨0, by simp [lastSupported, hf, hp]⟩
      · obtain ⟨i, contra⟩ := ih ⟨b, hr, hp⟩
        simp [hf] at contra

-- Repeating a projection when a single machine bin remains positive cannot
-- depend on the seed or roundoff at the cumulative upper endpoint.
theorem unique_supported_scan (round : Int → Int) (bins : List Bin) (threshold : Int)
    (chosen : Nat) (witness : ∃ b, bins[chosen]? = some b ∧ 0 < b.stored)
    (unique : ∀ i b, bins[i]? = some b → 0 < b.stored → i = chosen) :
    selectStored round bins threshold = some chosen := by
  obtain ⟨b, hb, hp⟩ := witness
  have w : ∃ b ∈ bins, 0 < b.stored := ⟨b, List.mem_of_getElem? hb, hp⟩
  cases h : firstStored round bins threshold with
  | none =>
    obtain ⟨i, hi⟩ := lastSupported_exists bins w
    obtain ⟨p, hpos, wp⟩ := lastSupported_support bins hi
    have hc := unique i p hpos wp
    simp [selectStored, h, hi, hc]
  | some i =>
    obtain ⟨p, hpos, wp⟩ := firstStored_support round bins threshold h
    have hc := unique i p hpos wp
    simp [selectStored, h, hc]

#print axioms unique_supported_scan
end FloatingCDF
