import LocalTrace
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Pi
open Finset
open scoped BigOperators
namespace NoiseBasisSplit

abbrev Spectator (targets : Fin k → Fin n) := {q : Fin n // ∀ j, targets j ≠ q}
abbrev Coord (targets : Fin k → Fin n) := (Spectator targets → Bool) × (Fin k → Bool)
noncomputable instance (targets : Fin k → Fin n) : Fintype (Spectator targets) := Fintype.ofFinite _

noncomputable def reassemble (targets : Fin k → Fin n) (c : Coord targets) (q : Fin n) : Bool :=
  if belongs : ∃ j, targets j = q then
    c.2 (Classical.choose belongs)
  else c.1 ⟨q, fun j hj => belongs ⟨j,hj⟩⟩

theorem reassemble_local (targets : Fin k → Fin n) (unique : Function.Injective targets)
    (c : Coord targets) (j : Fin k) :
    reassemble targets c (targets j) = c.2 j := by
  unfold reassemble
  have belongs : ∃ i, targets i = targets j := ⟨j,rfl⟩
  rw [dite_eq_left belongs,unique (Classical.choose_spec belongs)]

theorem reassemble_spectator (targets : Fin k → Fin n)
    (c : Coord targets) (q : Spectator targets) :
    reassemble targets c q.val = c.1 q := by
  unfold reassemble
  have absent : ¬∃ i, targets i = q.val := fun ⟨i,hi⟩ => q.property i hi
  rw [dite_eq_right absent]

noncomputable def equivalence (targets : Fin k → Fin n) (unique : Function.Injective targets) :
    (Fin n → Bool) ≃ Coord targets where
  toFun v := (fun q => v q.val, fun j => v (targets j))
  invFun := reassemble targets
  left_inv v := by
    funext q
    by_cases existsTarget : ∃ j, targets j = q
    · obtain ⟨j,rfl⟩ := existsTarget
      exact reassemble_local targets unique _ _
    · exact reassemble_spectator targets _ ⟨q,fun j hj => existsTarget ⟨j,hj⟩⟩
  right_inv c := by
    apply Prod.ext
    · funext q
      exact reassemble_spectator targets c q
    · funext j
      exact reassemble_local targets unique c j

theorem reindex_sum (targets : Fin k → Fin n) (unique : Function.Injective targets)
    (f : (Fin n → Bool) → ℚ) :
    (∑ basis, f basis) =
    ∑ localBasis : Coord targets, f (reassemble targets localBasis) := by
  classical
  apply sum_equiv (equivalence targets unique) (by simp)
  intro i _
  rw [show reassemble targets ((equivalence targets unique) i) = i from
    (equivalence targets unique).left_inv i]

/-- info: 'NoiseBasisSplit.reindex_sum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reindex_sum
end NoiseBasisSplit
