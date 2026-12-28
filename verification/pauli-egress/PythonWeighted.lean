import GateRoundoff
import ActualCPythonWeighted
import WeightedReference

namespace PythonWeighted

open SourceCPythonWeighted

abbrev R := ℚ
abbrev Pair := R × R

theorem cpython_type_selected_paths :
    nativeModes = [false, false, true] ∧ slots = ["re_sum:real", "im_sum:imag"] := by decide

-- Use the existing exact dot specification with real Hermitian scores.
def realScoreReference (terms : List (Pair × R)) : Pair :=
  WeightedReduction.reference (terms.map (fun term => (term.2, 0))) (terms.map Prod.fst)

private theorem zipped_real_scores (terms : List (Pair × R)) :
    (terms.map Prod.fst).zip (terms.map fun term => (term.2, (0 : R))) =
      terms.map (fun term => (term.1, (term.2, (0 : R)))) := by
  induction terms with
  | nil => rfl
  | cons term rest ih => simp [ih]

def finiteProduct (round : R → R) (weight : Pair) (score : R) : Pair :=
  (round (round (weight.1 * score) - round (weight.2 * 0)),
   round (round (weight.1 * 0) + round (weight.2 * score)))

theorem builtins_real_score_product (round : R → R)
    (zero : round 0 = 0) (stored : ∀ x, round (round x) = round x)
    (weight : Pair) (score : R) :
    finiteProduct round weight score = (round (weight.1 * score), round (weight.2 * score)) := by
  simp [finiteProduct, zero, stored]

-- For older versions, sequential addition leaves its own rounded addition
-- error in every prefix. The compensated implementation below differs here.
def plainDrift (round : R → R) (initial : R) : List R → R
  | [] => 0
  | x::xs => round (initial + x) - (initial + x) + plainDrift round (round (initial + x)) xs

theorem arbitrary_plain_history (round : R → R) (initial : R) (xs : List R) :
    xs.foldl (fun acc datum => round (acc + datum)) initial =
      initial + xs.sum + plainDrift round initial xs := by
  induction xs generalizing initial with
  | nil => simp [plainDrift]
  | cons x xs ih =>
    rw [List.foldl_cons, ih, List.sum_cons, plainDrift]
    ring

structure Lane where
  hi : R
  lo : R

def Lane.value (s : Lane) : R := s.hi + s.lo

def roundedFold (round : R → R) (initial : R) (terms : List R) : R :=
  terms.foldl (fun acc datum => round (acc + datum)) initial

-- Actual 3.14.10 tracks a separately represented low correction for each
-- lane. Keep the high rounding in the source step; don't assume it is exact.
def compensatedStep (round : R → R) (s : Lane) (x : R) : Lane :=
  let t := round (s.hi + x)
  ⟨t, round (s.lo + correction round s.hi x t)⟩

-- The independent audit law uses only local residuals of the represented
-- operations. The error of rounding the high sum cancels algebraically.
def residuals (round : R → R) (s : Lane) (x : R) : R :=
  let t := round (s.hi + x)
  let (a,b) := if |x| ≤ |s.hi| then (s.hi,x) else (x,s.hi)
  let d := round (a - t)
  let e := round (d + b)
  (d - (a - t)) + (e - (d + b)) + (round (s.lo + e) - (s.lo + e))

theorem high_error_is_recovered (round : R → R) (s : Lane) (x : R) :
    (compensatedStep round s x).value = s.value + x + residuals round s x := by
  by_cases order : |x| ≤ |s.hi| <;>
    simp [compensatedStep, correction, Lane.value, residuals, order] <;> ring

def compensationDrift (round : R → R) (s : Lane) : List R → R
  | [] => 0
  | x::xs => residuals round s x + compensationDrift round (compensatedStep round s x) xs

theorem arbitrary_compensated_history (round : R → R) (s : Lane) (xs : List R) :
    (xs.foldl (compensatedStep round) s).value =
      s.value + xs.sum + compensationDrift round s xs := by
  induction xs generalizing s with
  | nil => simp [compensationDrift]
  | cons x xs ih =>
    rw [List.foldl_cons, ih, high_error_is_recovered, List.sum_cons, compensationDrift]
    ring

def localErrors (round : R → R) (s : Lane) (x : R) : R :=
  let t := round (s.hi + x)
  let (a,b) := if |x| ≤ |s.hi| then (s.hi,x) else (x,s.hi)
  let d := round (a - t)
  let e := round (d + b)
  |d - (a - t)| + |e - (d + b)| + |round (s.lo + e) - (s.lo + e)|

private theorem abs_three (a b c : R) : |a + b + c| ≤ |a| + |b| + |c| := by
  calc
    |a + b + c| ≤ |a+b| + |c| := abs_add_le (a+b) c
    _ ≤ |a| + |b| + |c| := by linarith only [abs_add_le a b]

theorem residuals_bounded (round : R → R) (s : Lane) (x : R) :
    |residuals round s x| ≤ localErrors round s x := by
  unfold residuals localErrors
  apply abs_three

def compensationBudget (round : R → R) (s : Lane) : List R → R
  | [] => 0
  | x::xs => localErrors round s x + compensationBudget round (compensatedStep round s x) xs

theorem compensated_drift_bounded (round : R → R) (s : Lane) (xs : List R) :
    |compensationDrift round s xs| ≤ compensationBudget round s xs := by
  induction xs generalizing s with
  | nil => simp [compensationDrift, compensationBudget]
  | cons x xs ih =>
    simp only [compensationDrift, compensationBudget]
    exact (abs_add_le _ _).trans (add_le_add (residuals_bounded round s x) (ih _))

-- The finite-lane theorem treats the actual final guarded addition, not a
-- promise that overflowing correction is used or that overflow raises.
def finish (round : R → R) (finiteLow : Bool) (s : Lane) : R :=
  if useCorrection s.lo finiteLow then round s.value else s.hi

theorem nonfinite_low_is_not_added (round : R → R) (s : Lane) :
    finish round false s = s.hi := by simp [finish, useCorrection]

theorem finite_finish_rounds_or_is_exact (round : R → R) (q : R) (s : Lane)
    (qnonneg : 0 ≤ q) (outputRound : |round s.value - s.value| ≤ q) :
    |finish round true s - s.value| ≤ q := by
  by_cases h : s.lo = 0
  · simpa [finish, useCorrection, Lane.value, h] using qnonneg
  · simpa [finish, useCorrection, h] using outputRound

theorem bounded_compensated_weighted_lane (round : R → R) (roundedTerms : List R)
    (exactSum termBudget driftBudget finalBudget : R)
    (terms : |roundedTerms.sum - exactSum| ≤ termBudget)
    (drift : compensationBudget round ⟨0,0⟩ roundedTerms ≤ driftBudget)
    (qnonneg : 0 ≤ finalBudget)
    (fin : |round (roundedTerms.foldl (compensatedStep round) ⟨0,0⟩).value -
      (roundedTerms.foldl (compensatedStep round) ⟨0,0⟩).value| ≤ finalBudget) :
    |finish round true (roundedTerms.foldl (compensatedStep round) ⟨0,0⟩) - exactSum| ≤
      termBudget + driftBudget + finalBudget := by
  let state := roundedTerms.foldl (compensatedStep round) ⟨0,0⟩
  have hs : state.value = roundedTerms.sum + compensationDrift round ⟨0,0⟩ roundedTerms := by
    simpa [state, Lane.value] using arbitrary_compensated_history round ⟨0,0⟩ roundedTerms
  have hb := finite_finish_rounds_or_is_exact round finalBudget state qnonneg fin
  have decomposed : finish round true state - exactSum =
      (finish round true state - state.value) + compensationDrift round ⟨0,0⟩ roundedTerms +
        (roundedTerms.sum - exactSum) := by rw [hs]; ring
  change |finish round true state - exactSum| ≤ _
  rw [decomposed]
  have driftBound := (compensated_drift_bounded round ⟨0,0⟩ roundedTerms).trans drift
  have hbdrift := (abs_add_le (finish round true state - state.value)
    (compensationDrift round ⟨0,0⟩ roundedTerms)).trans (add_le_add hb driftBound)
  calc
    _ ≤ finalBudget + driftBudget + termBudget := (abs_add_le _ _).trans (add_le_add hbdrift terms)
    _ = termBudget + driftBudget + finalBudget := by ring

def versionedLane (version : Nat) (round : R → R) (terms : List R) : Option R :=
  nativeModes[version]?.map fun compensated =>
    if compensated then finish round true (terms.foldl (compensatedStep round) ⟨0,0⟩)
    else roundedFold round 0 terms

theorem pinned_cpython_patch_models (round : R → R) (terms : List R) :
    versionedLane 0 round terms = some (roundedFold round 0 terms) ∧
    versionedLane 1 round terms = some (roundedFold round 0 terms) ∧
    versionedLane 2 round terms =
      some (finish round true (terms.foldl (compensatedStep round) ⟨0,0⟩)) := by
  exact ⟨rfl, rfl, rfl⟩

theorem exact_products_use_existing_weighted_reference (terms : List (Pair × R)) :
    (((terms.map (fun (w, v) => (finiteProduct id w v).1)).sum),
      ((terms.map (fun (w, v) => (finiteProduct id w v).2)).sum)) = realScoreReference terms := by
  unfold realScoreReference WeightedReduction.reference
  dsimp only
  rw [zipped_real_scores]
  simp [finiteProduct, List.map_map, Function.comp_def]

#print axioms cpython_type_selected_paths
#print axioms builtins_real_score_product
#print axioms arbitrary_plain_history
#print axioms high_error_is_recovered
#print axioms arbitrary_compensated_history
#print axioms compensated_drift_bounded
#print axioms nonfinite_low_is_not_added
#print axioms bounded_compensated_weighted_lane
#print axioms pinned_cpython_patch_models
#print axioms exact_products_use_existing_weighted_reference
end PythonWeighted
