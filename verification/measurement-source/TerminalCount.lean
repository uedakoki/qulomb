import BasisCount.Funs
import TerminalHistogram

open Aeneas Aeneas.Std
open QulombBasisCount.simulator.cpu.sampling

private theorem set_opt_some (xs : List α) (i : Nat) (x : α) :
    xs.set_opt i (some x) = xs.set i x := by
  induction xs generalizing i with
  | nil => simp
  | cons fst rest ih => cases i <;> simp [List.set, ih]

theorem increment_basis_source
    (counts : Slice U32) (basis : Usize)
    (bound : basis.val < counts.val.length)
    (room : (counts.val[basis.val]'bound).val + 1 ≤ U32.max) :
    increment_terminal_basis_count counts basis
      ⦃ out => ∃ next, out = (.Ok (), next) ∧ next.val.length = counts.val.length ∧
        next.val.map UScalar.val =
          (counts.val.map UScalar.val).set basis.val ((counts.val[basis.val]'bound).val + 1) ⦄ := by
  unfold increment_terminal_basis_count
  simp [core.slice.Slice.get_mut, List.getElem?_eq_getElem bound, lift]
  have hadd := U32.checked_add_bv_spec (counts.val[basis.val]'bound) 1#u32
  cases h : U32.checked_add (counts.val[basis.val]'bound) 1#u32 with
  | none =>
    simp [h] at hadd
    omega
  | some v =>
    simp [h] at hadd
    simp [WP.spec_ok, Slice.set_opt_val_eq, set_opt_some, List.map_set, hadd.2.1]

#print axioms increment_basis_source

theorem increment_basis_preserves_histogram
    (counts : Slice U32) (basis : Usize) (history : List Nat) (shots : Nat)
    (histEq : counts.val.map UScalar.val = TerminalHistogram.counts counts.val.length history)
    (basisValid : basis.val < counts.val.length)
    (unfinished : history.length < shots) (shotWidth : shots ≤ U32.max) :
    increment_terminal_basis_count counts basis
      ⦃ out => ∃ next, out = (.Ok (), next) ∧ next.val.length = counts.val.length ∧
        next.val.map UScalar.val = TerminalHistogram.counts counts.val.length (basis.val :: history) ⦄ := by
  have entry : (counts.val[basis.val]'basisValid).val = history.count basis.val := by
    have lhs : basis.val < (counts.val.map UScalar.val).length := by simpa using basisValid
    have rhs : basis.val < (TerminalHistogram.counts counts.val.length history).length := by
      simpa [TerminalHistogram.counts] using basisValid
    have e := congrArg (fun items : List Nat => items[basis.val]?) histEq
    have both : basis.val < counts.val.length ∧
        (counts.val[basis.val]'basisValid).val = history.count basis.val := by
      simpa [List.getElem?_eq_getElem lhs, List.getElem?_eq_getElem rhs, TerminalHistogram.counts] using e
    exact both.2
  have room := TerminalHistogram.any_count_has_room history basis.val shots U32.max unfinished shotWidth
  have leaf := increment_basis_source counts basis basisValid (by rwa [entry])
  apply WP.spec_mono leaf
  rintro _ ⟨updated, eq, lengthEq, valueEq⟩
  exact ⟨updated, eq, lengthEq, by rw [valueEq, histEq, TerminalHistogram.one_more, entry]⟩

#print axioms increment_basis_preserves_histogram
