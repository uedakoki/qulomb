import AdmissionBudget
open Finset
open scoped BigOperators
namespace NoiseForwardError

-- One (real or imaginary) output component; the checked exact
-- source relations expand each complex Kraus term to scalar products.
theorem row_error {J : Type} (terms : Finset J)
    (coef exact stored : J → ℚ) (bound : ℚ)
    (perInput : ∀ j ∈ terms, |stored j - exact j| ≤ bound) :
    |(∑ j ∈ terms, coef j * stored j) - (∑ j ∈ terms, coef j * exact j)| ≤
      (∑ j ∈ terms, |coef j|) * bound := by
  rw [← Finset.sum_sub_distrib,Finset.sum_mul]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro j hj
  rw [← mul_sub,abs_mul]
  exact mul_le_mul_of_nonneg_left (perInput j hj) (abs_nonneg _)

-- Addition of local machine error is separate from the amplified previous
-- state error. A scalar trace-only discrepancy is insufficient for the next
-- state; use componentwise deviations (or a stronger suitable matrix norm).
theorem one_component {J : Type} (terms : Finset J)
    (coef exact stored : J → ℚ) (computed localBudget previousBudget : ℚ)
    (rounding : |computed - ∑ j ∈ terms, coef j * stored j| ≤ localBudget)
    (inputs : ∀ j ∈ terms, |stored j - exact j| ≤ previousBudget) :
    |computed - ∑ j ∈ terms, coef j * exact j| ≤
      localBudget + (∑ j ∈ terms, |coef j|) * previousBudget := by
  let midpoint := ∑ j ∈ terms, coef j * stored j
  let ideal := ∑ j ∈ terms, coef j * exact j
  have split : computed - ideal = (computed - midpoint) + (midpoint - ideal) := by ring
  change |computed-ideal| ≤ _
  rw [split]
  exact (abs_add_le _ _).trans (add_le_add rounding (row_error terms coef exact stored previousBudget inputs))

def propagated (gain roundingBudget : Nat → ℚ) (initial : ℚ) : Nat → ℚ
  | 0 => initial
  | n+1 => roundingBudget n + gain n * propagated gain roundingBudget initial n

theorem rigorous_sequence (deviation gain roundingBudget : Nat → ℚ) (initial : ℚ)
    (start : deviation 0 ≤ initial) (gain_nonnegative : ∀ n, 0 ≤ gain n)
    (known : ∀ n, deviation (n+1) ≤ roundingBudget n + gain n * deviation n) :
    ∀ n, deviation n ≤ propagated gain roundingBudget initial n := by
  intro n
  induction n with
  | zero => exact start
  | succ n ih =>
    exact (known n).trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left ih (gain_nonnegative n)))

-- Finish the composition at native readback. The component bounds obtained
-- above, the diagonal access/readback and its actual scalar accumulation
-- supply readbackError; the ideal interval does not assert that budget.
theorem observed_interval (ideal measured idealLo idealHi readbackError : ℚ)
    (idealInterval : idealLo ≤ ideal ∧ ideal ≤ idealHi)
    (readback : |measured - ideal| ≤ readbackError) :
    idealLo - readbackError ≤ measured ∧ measured ≤ idealHi + readbackError := by
  have deltas := abs_le.mp readback
  constructor
  · have lo := add_le_add deltas.1 idealInterval.1
    have reordered : idealLo - readbackError = -readbackError + idealLo := by ring
    have recovered : measured - ideal + ideal = measured := by ring
    rwa [← reordered,recovered] at lo
  · have hi := add_le_add deltas.2 idealInterval.2
    have reordered : readbackError + idealHi = idealHi + readbackError := by ring
    have recovered : measured - ideal + ideal = measured := by ring
    rwa [reordered,recovered] at hi

/-- info: 'NoiseForwardError.observed_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms observed_interval

/-- info: 'NoiseForwardError.one_component' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms one_component
/-- info: 'NoiseForwardError.rigorous_sequence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms rigorous_sequence
end NoiseForwardError
