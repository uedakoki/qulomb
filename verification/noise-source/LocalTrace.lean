import GramError
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
open Finset
open scoped BigOperators

namespace NoiseGramLocal

-- Split a global computational basis index into spectator and target bits.
-- The error operator acts on the targets only.
def liftEntry {S L : Type} [DecidableEq S] (e : L → L → ℚ) (i j : S × L) : ℚ :=
  if i.1 = j.1 then e i.2 j.2 else 0

theorem spectator_reduction {S L : Type} [DecidableEq S]
    (spectators : Finset S) (localBasis : Finset L)
    (a b : L → L → ℚ) (x y : S × L → ℚ) :
    (∑ i ∈ spectators ×ˢ localBasis, ∑ j ∈ spectators ×ˢ localBasis,
      NoiseGramError.errorTerm (liftEntry a i j) (liftEntry b i j)
        (x i) (y i) (x j) (y j)) =
    ∑ g ∈ spectators, ∑ i ∈ localBasis, ∑ j ∈ localBasis,
      NoiseGramError.errorTerm (a i j) (b i j) (x (g,i)) (y (g,i)) (x (g,j)) (y (g,j)) := by
  simp only [sum_product,liftEntry]
  apply sum_congr rfl
  intro g hg
  apply sum_congr rfl
  intro i _
  rw [sum_eq_single g]
  · simp
  · intro h _ hne
    have ne : g ≠ h := hne.symm
    simp [ne,NoiseGramError.errorTerm]
  · exact fun h => (h hg).elim

-- 'paths' may enumerate all subnormalized Kraus paths, or a nonnegative mixture.
-- Splitting each path into spectator sub-vectors retains its trace total.
theorem local_dimension_bound {S L P : Type} [DecidableEq S]
    (spectators : Finset S) (localBasis : Finset L) (paths : Finset P)
    (a b : L → L → ℚ) (x y : P → S × L → ℚ) (w : P → ℚ) (ε : ℚ) (hε : 0 ≤ ε)
    (entry : ∀ i ∈ localBasis, ∀ j ∈ localBasis, |a i j| ≤ ε ∧ |b i j| ≤ ε)
    (positive : ∀ p ∈ paths, 0 ≤ w p) :
    |∑ p ∈ paths, w p * (∑ i ∈ spectators ×ˢ localBasis, ∑ j ∈ spectators ×ˢ localBasis,
      NoiseGramError.errorTerm (liftEntry a i j) (liftEntry b i j)
        (x p i) (y p i) (x p j) (y p j))|
    ≤ (2 * ε * localBasis.card) * ∑ p ∈ paths, w p *
      ∑ i ∈ spectators ×ˢ localBasis, (x p i ^ 2 + y p i ^ 2) := by
  simp only [spectator_reduction]
  have h := NoiseGramError.reachable_trace_budget localBasis
    (paths ×ˢ spectators) a b (fun p i => x p.1 (p.2,i)) (fun p i => y p.1 (p.2,i))
    (fun p => w p.1) ε hε entry (fun p hp => positive p.1 (mem_product.mp hp).1)
  simpa only [sum_product,mul_sum] using h

/-- info: 'NoiseGramLocal.local_dimension_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms local_dimension_bound
end NoiseGramLocal
