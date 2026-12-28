import ScanDistribution.Funs

open Aeneas Aeneas.Std
open QulombScan.simulator.cpu.measurement

namespace SourceScan

-- The action protocol is independent of machine arithmetic:
-- none skips, some false remembers support, some true reports this position.
def visit {G S : Type} (action : S → G → Option Bool × S) (state : S)
    (index : Nat) (last : Option Nat) : List G → Option Nat × S
  | [] => (last, state)
  | g :: rest => match action state g with
    | (none, next) => visit action next (index + 1) last rest
    | (some false, next) => visit action next (index + 1) (some index) rest
    | (some true, next) => (some index, next)

theorem generated_scan_loop {G S : Type}
    (inst : core.ops.function.FnMut S G (Option Bool))
    (action : S → G → Option Bool × S)
    (leaf : ∀ state g, inst.call_mut state g = .ok (action state g))
    (weights : Slice G) (initial : S) (index : Usize) (previous : Option Usize)
    (hfrom : index.val ≤ weights.val.length) :
    scan_distribution_loop inst weights initial index previous
      ⦃ out => (out.1.map (fun (u : Usize) => u.val), out.2) =
        visit action initial index.val (previous.map (fun (u : Usize) => u.val)) (weights.val.drop index.val) ⦄ := by
  let expected := visit action initial index.val (previous.map (fun (u : Usize) => u.val)) (weights.val.drop index.val)
  let inv : S × Usize × Option Usize → Prop := fun (s, i, last) =>
    i.val ≤ weights.val.length ∧ visit action s i.val (last.map (fun (u : Usize) => u.val)) (weights.val.drop i.val) = expected
  let measure := fun (s : S × Usize × Option Usize) => weights.val.length - s.2.1.val
  unfold scan_distribution_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨state, i, last⟩ ⟨hib, ih⟩
    unfold scan_distribution_loop.body
    by_cases hb : i.val < weights.val.length
    · have hh : i < Slice.len weights := by scalar_tac
      simp only [hh, ↓reduceIte]
      step
      subst t
      rw [leaf]
      rw [List.drop_eq_getElem_cons hb] at ih
      simp only [visit] at ih
      rcases hop : action state (weights.val[i.val]'hb) with ⟨mark,next⟩
      cases mark with
      | none =>
        simp [hop] at ih ⊢
        step
        refine ⟨⟨by omega, ?_⟩, ?_⟩
        · rw [outcome1_post]; exact ih
        · change weights.val.length - outcome1.val < weights.val.length - i.val
          omega
      | some value =>
        cases value with
        | false =>
          simp [hop] at ih ⊢
          step
          refine ⟨⟨by omega, ?_⟩, ?_⟩
          · rw [outcome1_post]; exact ih
          · change weights.val.length - outcome1.val < weights.val.length - i.val
            omega
        | true =>
          simp [hop] at ih ⊢
          exact ih
    · have hh : ¬ i < Slice.len weights := by scalar_tac
      simp only [hh, ↓reduceIte]
      rw [List.drop_eq_nil_of_le (by omega)] at ih
      simpa [visit] using ih
  · exact ⟨hfrom, rfl⟩

theorem generated_scan {G S : Type}
    (inst : core.ops.function.FnMut S G (Option Bool)) (action : S → G → Option Bool × S)
    (leaf : ∀ state g, inst.call_mut state g = .ok (action state g))
    (weights : Slice G) (initial : S) :
    scan_distribution inst weights initial
      ⦃ out => (out.1.map (fun (u : Usize) => u.val), out.2) = visit action initial 0 none weights.val ⦄ := by
  unfold scan_distribution
  simpa using generated_scan_loop inst action leaf weights initial 0#usize none (by simp)

#print axioms generated_scan
end SourceScan
