namespace FoldedPauli

open PreparedGpuPauli PauliReduction
open RetainedCpuPauli (Planes)

def roundedAdd (delta : Nat → Nat → Rat) (stride i : Nat) (a b : Rat) : Rat :=
  a + b + delta stride i

theorem same_reduction (n len : Nat) (v : Nat → Rat) (delta : Nat → Nat → Rat)
    (fits : 2^n ≤ len) :
    tree (roundedAdd delta) n v = reduce len delta (referenceStrides n) v := by
  induction n generalizing v with
  | zero => rfl
  | succ n ih =>
    rw [Nat.pow_succ] at fits
    rw [tree, referenceStrides, reduce, ← ih _ (by omega)]
    apply tree_congr
    intro i hi
    simp [half, roundedAdd, gpuPauliRight, hi, show i + 2^n < len by omega]

theorem same_backend_result (back : Backend) (row n : Nat) (src : Nat → Nat → Rat) (old : Nat → Rat)
    (delta : Nat → Nat → Rat) :
    let pitch := 2^(n+3) / 8
    folded (roundedAdd delta) pitch row n (stage (roundedAdd delta) pitch pitch src old) =
      roundedRun back (n+3) (src row) delta := by
  dsimp only
  rw [first_to_scalar, roundedRun, source_schedule]
  exact same_reduction _ _ _ _ (Nat.le_refl _)

theorem same_pauli_result (back : Backend) (row n : Nat) (p : Planes) (words : Nat → Word) (old : Nat → Rat)
    (leafError : Nat → Nat → Rat) (addError : Nat → Nat → Rat) :
    let pitch := 2^(n+3) / 8
    let src := fun r i => sourceLeaf p (words r) i + leafError r i
    let result := folded (roundedAdd addError) pitch row n (stage (roundedAdd addError) pitch pitch src old)
    result = roundedRun back (n+3) (src row) addError ∧
    result = term p.amplitude (List.range (2^(n+3))) (words row) +
        ((List.range (2^(n+3))).map (leafError row)).sum +
        addResidual addError (referenceStrides (n+3)) := by
  dsimp only
  rw [same_backend_result back]
  exact ⟨rfl, finite_scalar_residual back p _ _ _ _⟩

end FoldedPauli

#print axioms FoldedPauli.same_pauli_result
