import LocalTrace
import TraceBounds
import Mathlib.Tactic.Ring
open Finset
open scoped BigOperators
namespace NoiseAdmissionBudget

-- For the exact binary64 coefficients after conversion to the chosen precision.
-- roundedResidual is fl(storedGram - expected), not the exact difference.
theorem component (exactGram storedGram expected roundedResidual tolerance
    gramError comparisonError : ℚ)
    (accept : |roundedResidual| ≤ tolerance)
    (gram : |exactGram - storedGram| ≤ gramError)
    (comparison : |(storedGram - expected) - roundedResidual| ≤ comparisonError) :
    |exactGram - expected| ≤ tolerance + gramError + comparisonError := by
  have decomposed : exactGram - expected =
      (exactGram - storedGram) + ((storedGram - expected) - roundedResidual) + roundedResidual :=
    by ring
  rw [decomposed]
  have h1 := abs_add_le (exactGram - storedGram) ((storedGram - expected) - roundedResidual)
  have h2 := abs_add_le
    ((exactGram - storedGram) + ((storedGram - expected) - roundedResidual)) roundedResidual
  have h3 := add_le_add (h1.trans (add_le_add gram comparison)) accept
  exact (h2.trans h3).trans_eq (by ring)

-- For a PSD/mixture input R ≥ 0, the same step ratio is meaningful even
-- when the current unnormalised trace R is not exactly one.
theorem relative_interval (before after δ : ℚ)
    (hb : 0 ≤ before) (ha : 0 ≤ after)
    (drift : |after - before| ≤ δ * before) :
    max 0 (1 - δ) * before ≤ after ∧ after ≤ (1 + δ) * before := by
  have hp := (abs_le.mp drift).1
  have hm := (abs_le.mp drift).2
  have h1 : (1 - δ) * before ≤ after := by
    have h := add_le_add hp (le_refl before)
    convert h using 1 <;> ring
  have h2 : after ≤ (1 + δ) * before := by
    have h := add_le_add hm (le_refl before)
    convert h using 1 <;> ring
  refine ⟨?_, h2⟩
  rw [max_mul_of_nonneg _ _ hb]
  exact max_le (by simpa using ha) h1

-- The actual finite-precision evaluator contributes a *separate* relation to
-- 'trace'; no statement here puts the rounded matrix in the PSD cone.
theorem sequence_interval (trace δ : Nat → ℚ)
    (trace_nonneg : ∀ n, 0 ≤ trace n) (δ_nonneg : ∀ n, 0 ≤ δ n)
    (drift : ∀ n, |trace (n+1) - trace n| ≤ δ n * trace n) :
    ∀ n, NoiseTrace.scale (fun j => max 0 (1-δ j)) n * trace 0 ≤ trace n ∧
      trace n ≤ NoiseTrace.scale (fun j => 1+δ j) n * trace 0 := by
  apply NoiseTrace.repeated
  · intro n; exact le_max_left _ _
  · intro n; exact add_nonneg (by decide) (δ_nonneg n)
  · intro n; exact relative_interval _ _ _ (trace_nonneg n) (trace_nonneg (n+1)) (drift n)

/-- info: 'NoiseAdmissionBudget.component' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms component
/-- info: 'NoiseAdmissionBudget.sequence_interval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sequence_interval
end NoiseAdmissionBudget
