import Pair.Funs

open Aeneas Aeneas.Std QulombPair

namespace CpuPlanTrace

def prependResult {T E : Type} (prev : List T) :
    core.result.Result (List T) E → core.result.Result (List T) E
  | .Ok rest => .Ok (prev ++ rest)
  | .Err err => .Err err

def eraseVec {T E : Type} :
    core.result.Result (alloc.vec.Vec T) E → core.result.Result (List T) E
  | .Ok entries => .Ok entries.val
  | .Err err => .Err err

def good {T E : Type} (len : Usize) (decideRun : Usize → core.result.Result (T × Usize) E) :=
  ∀ i < len, ∀ t next, decideRun i = .Ok (t, next) → i.val < next.val ∧ next.val ≤ len.val

def abstPlan {T E : Type} (len : Usize) (decideRun : Usize → core.result.Result (T × Usize) E)
    (valid : good len decideRun) (i : Usize) : core.result.Result (List T) E :=
  if _hi : i < len then
    match _eq : decideRun i with
    | .Ok (op, next) => prependResult [op] (abstPlan len decideRun valid next)
    | .Err error => .Err error
  else .Ok []
termination_by len.val - i.val
decreasing_by
  have h := valid i _hi op next _eq
  have hi' : i.val < len.val := by scalar_tac
  omega

private theorem prepend_assoc {T E : Type} (l r : List T)
    (p : core.result.Result (List T) E) :
    prependResult l (prependResult r p) = prependResult (l ++ r) p := by
  cases p <;> simp [prependResult, List.append_assoc]

theorem actual_collect_has_abstract_plan_trace {T E F : Type}
    (inst : core.ops.function.Fn F Usize (core.result.Result (T × Usize) E))
    (planNext : F) (len : Usize) (decideRun : Usize → core.result.Result (T × Usize) E)
    (valid : good len decideRun)
    (leaf : ∀ i < len, inst.call planNext i = .ok (decideRun i))
    (ops : alloc.vec.Vec T) (space : ops.val.length + len.val ≤ Usize.max) :
    simulator.fusion.planner.order.collect inst ops len planNext ⦃ r =>
      eraseVec r = prependResult ops.val (abstPlan len decideRun valid 0#usize) ⦄ := by
  let expected := prependResult ops.val (abstPlan len decideRun valid 0#usize)
  let inv (input : alloc.vec.Vec T × Usize) :=
    input.2.val ≤ len.val ∧ input.1.val.length + (len.val - input.2.val) ≤ Usize.max ∧
      prependResult input.1.val (abstPlan len decideRun valid input.2) = expected
  let remaining (input : alloc.vec.Vec T × Usize) := len.val - input.2.val
  unfold simulator.fusion.planner.order.collect simulator.fusion.planner.order.collect_loop
  apply loop.spec_decr_nat remaining inv
  · rintro ⟨current, i⟩ ⟨hl, hspace, he⟩
    change current.val.length + (len.val - i.val) ≤ Usize.max at hspace
    unfold simulator.fusion.planner.order.collect_loop.body
    by_cases h : i < len
    · have hn : i.val < len.val := by scalar_tac
      simp only [h, ↓reduceIte, leaf i h, Std.bind_ok]
      cases hop : decideRun i with
      | Ok pair =>
        obtain ⟨op, next⟩ := pair
        have traceEq : abstPlan len decideRun valid i = prependResult [op] (abstPlan len decideRun valid next) := by
          rw [abstPlan]
          simp only [h, ↓reduceDIte]
          generalize now : decideRun i = val
          rw [now] at hop
          subst val
          rfl
        rw [traceEq, prepend_assoc] at he
        have hnext := valid i h op next hop
        have spare : current.val.length < Usize.max := by omega
        simp only [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok]
        apply WP.spec_bind (alloc.vec.Vec.push_spec current op spare)
        intro v hv
        simp only [WP.spec_ok]
        refine ⟨⟨hnext.2, ?_, ?_⟩, ?_⟩
        · change v.val.length + (len.val - next.val) ≤ Usize.max
          simp [hv]; omega
        · simpa [hv] using he
        · change len.val - next.val < len.val - i.val
          omega
      | Err erro =>
        have traceEq : abstPlan len decideRun valid i = .Err erro := by
          rw [abstPlan]
          simp only [h, ↓reduceDIte]
          generalize now : decideRun i = val
          rw [now] at hop
          subst val
          rfl
        rw [traceEq] at he
        simp only [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame.from, eraseVec]
        simp only [Std.bind_tc_eq, Std.bind_ok, WP.spec_ok]
        exact he
    · rw [abstPlan] at he
      simp [h, WP.spec_ok, eraseVec]
      simpa only [h, ↓reduceDIte, prependResult, List.append_nil, expected] using he
  · exact ⟨by scalar_tac, by simpa using space, rfl⟩

theorem abstract_success_preserves_input_trace {G T E : Type}
    (len : Usize) (decideRun : Usize → core.result.Result (T × Usize) E) (valid : good len decideRun)
    (source : List G) (hsource : len.val = source.length) (payload : T → List G)
    (each : ∀ i < len, ∀ op next, decideRun i = .Ok (op,next) →
      payload op = (source.drop i.val).take (next.val - i.val))
    (i : Usize) (ops : List T) (success : abstPlan len decideRun valid i = .Ok ops) :
    ops.flatMap payload = source.drop i.val := by
  by_cases hi : i < len
  · have htrace : abstPlan len decideRun valid i = (match decideRun i with
        | .Ok (op, next) => prependResult [op] (abstPlan len decideRun valid next)
        | .Err err => .Err err) := by
      rw [abstPlan]
      simp only [hi, ↓reduceDIte]
      generalize decideRun i = r
      cases r with
      | Err error => rfl
      | Ok pair => cases pair; rfl
    rw [htrace] at success
    cases h : decideRun i with
    | Err err => simp [h] at success
    | Ok pair =>
      obtain ⟨op,next⟩ := pair
      have hv := valid i hi op next h
      have hc : i.val < len.val := by scalar_tac
      cases ht : abstPlan len decideRun valid next with
      | Err err => simp [h, prependResult, ht] at success
      | Ok rest =>
        simp only [h, prependResult, ht, List.singleton_append, core.result.Result.Ok.injEq] at success
        subst ops
        have tail := abstract_success_preserves_input_trace len decideRun valid source hsource payload each next rest ht
        rw [List.flatMap_cons, each i hi op next h, tail]
        have shifted : source.drop next.val = (source.drop i.val).drop (next.val-i.val) := by
          rw [List.drop_drop]; congr 1; omega
        rw [shifted, List.take_append_drop]
  · rw [abstPlan] at success
    simp only [hi, ↓reduceDIte, core.result.Result.Ok.injEq] at success
    subst ops
    have hc : len.val ≤ i.val := by scalar_tac
    simp [List.drop_eq_nil_of_le (by omega : source.length ≤ i.val)]
termination_by len.val - i.val
decreasing_by omega

theorem actual_success_preserves_input_trace {G T E F : Type}
    (inst : core.ops.function.Fn F Usize (core.result.Result (T × Usize) E))
    (planNext : F) (len : Usize) (decideRun : Usize → core.result.Result (T × Usize) E)
    (valid : good len decideRun)
    (leaf : ∀ i < len, inst.call planNext i = .ok (decideRun i))
    (source : List G) (hsource : len.val = source.length) (payload : T → List G)
    (each : ∀ i < len, ∀ op next, decideRun i = .Ok (op,next) →
      payload op = (source.drop i.val).take (next.val - i.val))
    (ops : alloc.vec.Vec T) (empty : ops.val = []) :
    simulator.fusion.planner.order.collect inst ops len planNext ⦃ r =>
      ∀ result, r = .Ok result → result.val.flatMap payload = source ⦄ := by
  have space : ops.val.length + len.val ≤ Usize.max := by
    simp only [empty, List.length_nil, Nat.zero_add]
    scalar_tac
  apply WP.spec_mono (actual_collect_has_abstract_plan_trace inst planNext len decideRun valid leaf ops space)
  intro r h result hr
  rw [hr, empty] at h
  cases htrace : abstPlan len decideRun valid 0#usize with
  | Err err => simp [htrace, eraseVec, prependResult] at h
  | Ok trace =>
    simp [htrace, eraseVec, prependResult] at h
    have hwhole := abstract_success_preserves_input_trace len decideRun valid source hsource payload each 0#usize trace htrace
    simpa [h] using hwhole

/-- info: 'CpuPlanTrace.actual_collect_has_abstract_plan_trace' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_collect_has_abstract_plan_trace
/-- info: 'CpuPlanTrace.actual_success_preserves_input_trace' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_success_preserves_input_trace

end CpuPlanTrace
