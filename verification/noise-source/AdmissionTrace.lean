import PredicateLink
open Finset
open scoped BigOperators
namespace NoiseAdmissionTrace

-- Compose the native component decision, including the subtraction before its
-- comparison, with the local subsystem trace bound. "exact" means the stored
-- coefficients interpreted without arithmetic rounding, not the nominal model.
theorem local_trace_after_admission {S L P : Type} [DecidableEq S] [DecidableEq L]
    (spectators : Finset S) (localBasis : Finset L) (paths : Finset P)
    (exactReal exactImag observedReal observedImag : L → L → ℚ)
    (x y : P → S × L → ℚ) (w : P → ℚ)
    (finite : ℚ → Bool) (roundSub : ℚ → ℚ → ℚ)
    (τ γ σ : ℚ) (hτ : 0 ≤ τ) (hγ : 0 ≤ γ) (hσ : 0 ≤ σ)
    (accepted : ∀ i ∈ localBasis, ∀ j ∈ localBasis,
      NativeGram.accepts finite roundSub abs (fun a b => decide (a > b)) 0 1
        (observedReal i j) (observedImag i j) τ (decide (i = j)) = true)
    (gramError : ∀ i ∈ localBasis, ∀ j ∈ localBasis,
      |exactReal i j - observedReal i j| ≤ γ ∧ |exactImag i j - observedImag i j| ≤ γ)
    (comparisonError : ∀ i ∈ localBasis, ∀ j ∈ localBasis,
      |(observedReal i j - (if i=j then 1 else 0)) -
         roundSub (observedReal i j) (if i=j then 1 else 0)| ≤ σ)
    (positive : ∀ p ∈ paths, 0 ≤ w p) :
    |∑ p ∈ paths, w p * (∑ i ∈ spectators ×ˢ localBasis, ∑ j ∈ spectators ×ˢ localBasis,
      NoiseGramError.errorTerm (NoiseGramLocal.liftEntry
          (fun a b => exactReal a b - (if a=b then 1 else 0)) i j)
        (NoiseGramLocal.liftEntry exactImag i j) (x p i) (y p i) (x p j) (y p j))|
    ≤ (2 * (τ + γ + σ) * localBasis.card) *
      ∑ p ∈ paths, w p * ∑ i ∈ spectators ×ˢ localBasis, (x p i ^ 2 + y p i ^ 2) := by
  apply NoiseGramLocal.local_dimension_bound
  · exact add_nonneg (add_nonneg hτ hγ) hσ
  · intro i hi j hj
    have err := gramError i hi j hj
    have rounded := comparisonError i hi j hj
    have h := NativeGram.accepted_component finite roundSub
      (observedReal i j) (observedImag i j) τ (exactReal i j) (exactImag i j) γ γ σ
      (decide (i=j)) (accepted i hi j hj) err.1 err.2 (by simpa using rounded)
    refine ⟨?_,h.2.2.2.trans (le_add_of_nonneg_right hσ)⟩
    by_cases hEq : i=j <;> simpa [hEq] using h.2.2.1
  · exact positive

/-- info: 'NoiseAdmissionTrace.local_trace_after_admission' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms local_trace_after_admission
end NoiseAdmissionTrace
