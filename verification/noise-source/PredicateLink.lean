import NativeGram
import AdmissionBudget
namespace NativeGram

theorem accepted_component (finite : ℚ → Bool) (roundSub : ℚ → ℚ → ℚ)
    (real imaginary τ exactReal exactImag gramReal gramImag compareError : ℚ)
    (diagonal : Bool)
    (accepted : accepts finite roundSub abs (fun x y => decide (x > y))
      0 1 real imaginary τ diagonal = true)
    (re : |exactReal - real| ≤ gramReal)
    (im : |exactImag - imaginary| ≤ gramImag)
    (compare : |(real - (if diagonal then 1 else 0)) -
      roundSub real (if diagonal then 1 else 0)| ≤ compareError) :
    finite real = true ∧ finite imaginary = true ∧
    |exactReal - (if diagonal then 1 else 0)| ≤ τ + gramReal + compareError ∧
    |exactImag| ≤ τ + gramImag := by
  let baseline : ℚ := if diagonal then 1 else 0
  let realBad := decide (τ < |roundSub real baseline|)
  let imagBad := decide (τ < |imaginary|)
  have flags :
      accepts finite roundSub abs (fun x y => decide (x > y)) 0 1 real imaginary τ diagonal =
        (finite real && finite imaginary && !realBad && !imagBad) := by
    unfold accepts
    change (if finite real then if finite imaginary then
       if realBad then false else if imagBad then false else true
       else false else false) = _
    cases finite real <;> cases finite imaginary <;> cases realBad <;> cases imagBad <;> rfl
  rw [flags] at accepted
  simp only [Bool.and_eq_true,Bool.not_eq_true'] at accepted
  obtain ⟨⟨⟨rfinite, ifinite⟩, rsmall⟩, ismall⟩ := accepted
  have hr : |roundSub real baseline| ≤ τ := by
    simpa [realBad] using rsmall
  have hi : |imaginary| ≤ τ := by
    simpa [imagBad] using ismall
  refine ⟨rfinite,ifinite,NoiseAdmissionBudget.component _ _ _ _ _ _ _ hr re compare,?_⟩
  have decomposition : exactImag = (exactImag-imaginary)+imaginary := by ring
  conv_lhs => rw [decomposition]
  exact ((abs_add_le _ _).trans (add_le_add im hi)).trans_eq (add_comm _ _)

/-- info: 'NativeGram.accepted_component' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms accepted_component
end NativeGram
