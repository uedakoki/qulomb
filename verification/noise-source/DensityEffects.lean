import Kraus
import ForwardError
import NativeCpuTrace

namespace DensityEffects
open Kraus

variable {I R : Type} [Lean.Grind.CommSemiring R]

def overlap (basis : List I) (conj : R → R) (effect state : I → R) : R :=
  total basis (fun i => conj (effect i) * state i)

private theorem map_total {A S : Type} [Lean.Grind.CommSemiring S] (xs : List A) (f : A → R)
    (map : R → S) (zero : map 0 = 0) (add : ∀ a b, map (a+b) = map a + map b) :
    map (total xs f) = total xs (fun x => map (f x)) := by
  induction xs with
  | nil => exact zero
  | cons a xs ih =>
    change map (f a + total xs f) = map (f a) + total xs (fun x => map (f x))
    rw [add, ih]

private theorem mass_nonnegative {A : Type} (xs : List A) (f : A → ℚ)
    (nonnegative : ∀ x, 0 ≤ f x) : 0 ≤ total xs f := by
  induction xs with
  | nil => exact le_rfl
  | cons a _ ih => exact add_nonneg (nonnegative a) ih

variable (conj : R → R) (zero : conj 0 = 0)
  (add : ∀ a b, conj (a+b) = conj a + conj b)
  (mul : ∀ a b, conj (a*b) = conj a * conj b)
  (involutive : ∀ x, conj (conj x) = x)

-- A terminal rank-one effect on one exact path is a squared overlap.
include zero add mul involutive in
theorem projector_on_path (basis : List I) (effect state : I → R) :
    observe basis (outer conj effect) (outer conj state) =
      overlap basis conj effect state * conj (overlap basis conj effect state) := by
  have rearrange (i j : I) :
      outer conj effect i j * outer conj state j i =
        (conj (effect j) * state j) * conj (conj (effect i) * state i) := by
    simp only [outer, mul, involutive]
    grind
  simp only [observe, rearrange, overlap, ← total_mul]
  let term : I → R := fun i => conj (effect i) * state i
  change total basis (fun i => total basis term * conj (term i)) =
    total basis term * conj (total basis term)
  calc
    _ = total basis (fun i => conj (term i)) * total basis term := by
      rw [total_mul]
      apply congrArg (total basis)
      funext i
      exact Lean.Grind.CommSemiring.mul_comm _ _
    _ = _ := by rw [← map_total basis term conj zero add, Lean.Grind.CommSemiring.mul_comm]

include zero add mul involutive in
theorem ensemble_hermitian (states : List (I → R)) (i j : I) :
    mix conj states i j = conj (mix conj states j i) := by
  simp only [mix, map_total states _ conj zero add, outer, mul, involutive]
  apply congrArg (total states)
  funext state
  rw [Lean.Grind.CommSemiring.mul_comm]

-- Admit the two real planes' exact complex-conjugate and multiplication laws;
-- prove the sign rather than assuming a nonnegative represented observable.
include zero add mul involutive in
theorem sequence_projector (basis : List I) (steps : List (List (Mat I R)))
    (initial : List (I → R)) (effect : I → R) (re im : R → ℚ)
    (re_zero : re 0 = 0) (re_add : ∀ a b, re (a+b) = re a + re b)
    (re_mul : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (re_conj : ∀ a, re (conj a) = re a) (im_conj : ∀ a, im (conj a) = -im a) :
    let result := steps.foldl (fun rho ks => channel basis conj ks rho) (mix conj initial)
    let histories := steps.foldl (fun states ks => paths basis ks states) initial
    (∀ i j, result i j = conj (result j i)) ∧
      re (observe basis (outer conj effect) result) =
        total histories (fun state => re (overlap basis conj effect state)^2 +
          im (overlap basis conj effect state)^2) ∧
      0 ≤ re (observe basis (outer conj effect) result) := by
  dsimp only
  rw [sequence_mix basis conj zero add mul]
  refine ⟨ensemble_hermitian conj zero add mul involutive _, ?_⟩
  rw [observe_mix, map_total _ _ re re_zero re_add]
  simp only [projector_on_path conj zero add mul involutive, re_mul, re_conj, im_conj]
  have squared (state : I → R) :
      re (overlap basis conj effect state) * re (overlap basis conj effect state) -
        im (overlap basis conj effect state) * -im (overlap basis conj effect state) =
      re (overlap basis conj effect state)^2 + im (overlap basis conj effect state)^2 := by ring
  simp only [squared]
  exact ⟨True.intro, mass_nonnegative _ _ (fun _ => add_nonneg (sq_nonneg _) (sq_nonneg _))⟩

-- The guarded native scalar readback takes the real part, including the
-- minus sign for the product of the two imaginary components.
theorem source_pauli_row (phaseRe phaseIm valueRe valueIm : ℚ) :
    NativeCpuTrace.pauli32 phaseRe phaseIm valueRe valueIm =
        phaseRe * valueRe - phaseIm * valueIm ∧
    NativeCpuTrace.pauli64 phaseRe phaseIm valueRe valueIm =
        phaseRe * valueRe - phaseIm * valueIm := by
  exact ⟨rfl, rfl⟩

-- For the real linear row of a terminal effect, the forward bound covers
-- propagated cell error; one more budget covers only scalar readout.
theorem rounded_effect_floor {J : Type} (terms : Finset J) (coef exact stored : J → ℚ)
    (deviation gain localError : Nat → ℚ) (stage : Nat) (initialError readback measured : ℚ)
    (exactPositive : 0 ≤ ∑ j ∈ terms, coef j * exact j)
    (initial : deviation 0 ≤ initialError) (gainPositive : ∀ n, 0 ≤ gain n)
    (step : ∀ n, deviation (n+1) ≤ localError n + gain n * deviation n)
    (cells : ∀ j ∈ terms, |stored j - exact j| ≤ deviation stage)
    (reading : |measured - ∑ j ∈ terms, coef j * stored j| ≤ readback) :
    -(readback + (∑ j ∈ terms, |coef j|) *
      NoiseForwardError.propagated gain localError initialError stage) ≤ measured := by
  have result := NoiseForwardError.rigorous_sequence deviation gain localError initialError
    initial gainPositive step stage
  have bound := NoiseForwardError.one_component terms coef exact stored measured readback
    _ reading (fun j member => (cells j member).trans result)
  exact (abs_le.mp bound).1.trans (sub_le_self _ exactPositive)

#print axioms source_pauli_row
#print axioms sequence_projector
#print axioms rounded_effect_floor

end DensityEffects
