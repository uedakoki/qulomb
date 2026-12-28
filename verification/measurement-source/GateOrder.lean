import GateLoop.Funs
open Aeneas Aeneas.Std
open GateLoop
open GateLoop.simulator.cpu.sequence

namespace GateOrder

-- Terminal result and accumulated callback state, including the failing call.
def visit {G E S : Type} (op : S → G → core.result.Result Unit E × S) (state : S) :
    List G → core.result.Result Unit E × S
  | [] => (.Ok (), state)
  | g :: rest =>
    match op state g with
    | (.Ok (), next) => visit op next rest
    | (.Err err, next) => (.Err err, next)

theorem generated_gate_loop
    {G E S : Type} (inst : core.ops.function.FnMut S G (core.result.Result Unit E))
    (op : S → G → core.result.Result Unit E × S)
    (gates : Slice G) (initial : S) (start : Usize) (hfrom : start.val ≤ gates.val.length)
    (valid : S → Prop) (init : valid initial)
    (leaf : ∀ s g, valid s → g ∈ gates.val → inst.call_mut s g
      ⦃ out => out = op s g ∧ (out.1 = .Ok () → valid out.2) ⦄) :
    try_gates_loop inst gates initial start
      ⦃ out => out = visit op initial (gates.val.drop start.val) ⦄ := by
  let expect := visit op initial (gates.val.drop start.val)
  let inv : S × Usize → Prop := fun (s, i) =>
    valid s ∧ i.val ≤ gates.val.length ∧ visit op s (gates.val.drop i.val) = expect
  let measure := fun (s : S × Usize) => gates.val.length - s.2.val
  unfold try_gates_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨state, index⟩ ⟨live, hib, ih⟩
    unfold try_gates_loop.body
    by_cases hb : index.val < gates.val.length
    · have hh : index < Slice.len gates := by scalar_tac
      simp only [hh, ↓reduceIte]
      step
      subst t
      apply WP.spec_bind (leaf state _ live (List.getElem_mem hb))
      rintro _ ⟨rfl, preserved⟩
      rw [List.drop_eq_getElem_cons hb] at ih
      simp only [visit] at ih
      rcases hop : op state (gates.val[index.val]'hb) with ⟨result, next⟩
      cases result with
      | Ok u =>
        cases u
        simp [hop, core.result.Result.Insts.CoreOpsTry.branch] at ih ⊢
        step
        rw [hop] at preserved
        refine ⟨⟨preserved rfl, by omega, ?_⟩, ?_⟩
        · rw [index1_post]; exact ih
        · change gates.val.length - index1.val < gates.val.length - index.val
          omega
      | Err error =>
        simp [hop, core.result.Result.Insts.CoreOpsTry.branch] at ih ⊢
        simpa [hop, core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame, core.convert.FromSame.from] using ih
    · have hh : ¬ index < Slice.len gates := by scalar_tac
      simp only [hh, ↓reduceIte]
      rw [List.drop_eq_nil_of_le (by omega)] at ih
      simpa [visit] using ih
  · exact ⟨init, hfrom, rfl⟩

theorem generated_gate_driver
    {G E S : Type} (inst : core.ops.function.FnMut S G (core.result.Result Unit E))
    (op : S → G → core.result.Result Unit E × S)
    (leaf : ∀ s g, inst.call_mut s g = .ok (op s g))
    (gates : Slice G) (state : S) :
    try_gates inst gates state ⦃ out => out = visit op state gates.val ⦄ := by
  unfold try_gates
  simpa using generated_gate_loop inst op gates state 0#usize (by simp)
    (fun _ => True) trivial (fun s g _ _ => by simp [leaf])

theorem visit_append
    {G E S : Type} (op : S → G → core.result.Result Unit E × S)
    (state : S) (pref suffix : List G) :
    visit op state (pref ++ suffix) =
      match visit op state pref with
      | (.Ok (), next) => visit op next suffix
      | (.Err err, next) => (.Err err, next) := by
  induction pref generalizing state with
  | nil => rfl
  | cons g rest ih =>
    rcases hop : op state g with ⟨r, next⟩
    cases r with
    | Ok u => cases u; simp [visit, hop, ih]
    | Err e => simp [visit, hop]

theorem generated_gate_driver_first_failure
    {G E S : Type} (inst : core.ops.function.FnMut S G (core.result.Result Unit E))
    (op : S → G → core.result.Result Unit E × S)
    (leaf : ∀ s g, inst.call_mut s g = .ok (op s g))
    (gates : Slice G) (initial middle final : S)
    (pref rest : List G) (g : G) (error : E)
    (source_order : gates.val = pref ++ g :: rest)
    (passed : visit op initial pref = (.Ok (), middle))
    (failed : op middle g = (.Err error, final)) :
    try_gates inst gates initial ⦃ out => out = (.Err error, final) ⦄ := by
  apply WP.spec_mono (generated_gate_driver inst op leaf gates initial)
  intro out ho
  rw [ho, source_order, visit_append, passed]
  simp [visit, failed]

#print axioms generated_gate_driver
#print axioms generated_gate_driver_first_failure
end GateOrder
