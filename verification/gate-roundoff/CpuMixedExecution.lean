import CpuMixedComplex
import CpuGateBoundary

/-! Outer source driver's accepted, already-lowered path. The actual
Rust loop controls order and the first typed failure. The facts about
what constitutes each lowered chunk and the numeric callback of each
reached gate remain local headroom/source obligations. -/
namespace CpuMixedSource
open Aeneas Aeneas.Std GateLoop GateLoop.simulator.cpu.sequence
open CpuMixedSchedule

theorem successful_lowered_fold {G E S : Type} {n : Nat}
    (effect : S → G → core.result.Result Unit E × S)
    (observe : S → State n) (step : State n → G → State n)
    (observed : ∀ start op changed, effect start op = (.Ok (), changed) →
      observe changed = step (observe start) op)
    (ops : List G) (start finish : S)
    (passed : GateOrder.visit effect start ops = (.Ok (), finish)) :
    observe finish = ops.foldl step (observe start) := by
  induction ops generalizing start with
  | nil =>
    have same : start = finish := congrArg Prod.snd passed
    simp only [List.foldl_nil, same]
  | cons op rest ih =>
    rcases found : effect start op with ⟨result, changed⟩
    cases result with
    | Err e => simp [GateOrder.visit, found] at passed
    | Ok u =>
      cases u
      have later : GateOrder.visit effect changed rest = (.Ok (), finish) := by
        simpa [GateOrder.visit, found] using passed
      simpa only [List.foldl_cons, observed start op changed found] using ih changed later

private theorem exact_sections {G A : Type} {n : Nat}
    (source : G → Cell n → Cell n → ℚ) (lowered : A → Cell n → Cell n → ℚ)
    (sections : List (PlanModel.Block G × List A)) (initial : State n)
    (same : ∀ s ∈ sections, ∀ x,
      s.2.foldl (fun v a => GateRoundoff.act (lowered a) v) x =
        s.1.payload.foldl (fun v g => GateRoundoff.act (source g) v) x) :
    (sections.flatMap Prod.snd).foldl (fun v a => GateRoundoff.act (lowered a) v) initial =
      (sections.flatMap fun s => s.1.payload).foldl (fun v g => GateRoundoff.act (source g) v)
        initial := by
  induction sections generalizing initial with
  | nil => rfl
  | cons head tail ih =>
    simp only [List.flatMap_cons, List.foldl_append]
    rw [same head List.mem_cons_self]
    exact ih _ (fun s member => same s (List.mem_cons_of_mem _ member))

-- The ideal equality is proved by the producer's ordered local-action
-- lemmas; the real visited stores and numerical budget are used here.
theorem reached_planes_from_exact_order {G A E S : Type} {n : Nat}
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (observe : S → State n) (step : State n → A → State n)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (stores : ∀ before op after, effect before op = (.Ok (), after) →
      observe after = step (observe before) op)
    (ops : Slice A) (initial : S) (gates : List G)
    (source : G → Cell n → Cell n → ℚ) (lowered : A → Cell n → Cell n → ℚ)
    (gain : A → ℚ) (localRound : State n → A → ℚ)
    (exactOrder : ops.val.foldl (fun x a => GateRoundoff.act (lowered a) x) (observe initial) =
      gates.foldl (fun x g => GateRoundoff.act (source g) x) (observe initial))
    (numeric : ∀ finish, GateOrder.visit effect initial ops.val = (.Ok (),finish) →
      ReachedBounds lowered step gain localRound ops.val (observe initial)) :
    try_gates inst ops initial ⦃ result =>
      match result.1 with
      | .Err err => CpuGateBoundary.executePlanTail result = .error err
      | .Ok () =>
        CpuGateBoundary.executePlanTail result = .ok result.2 ∧
        ∀ out, |observe result.2 out -
          (gates.foldl (fun v g => GateRoundoff.act (source g) v) (observe initial)) out| ≤
          reachedBudget step gain localRound ops.val (observe initial) 0 ⦄ := by
  apply WP.spec_mono (GateOrder.generated_gate_driver inst effect live ops initial)
  rintro ⟨passed, finish⟩ observed
  cases passed with
  | Err err => rfl
  | Ok u =>
    cases u
    refine ⟨rfl, ?_⟩
    have actual := successful_lowered_fold effect observe step stores ops.val initial finish observed.symm
    have bound := compare_reached lowered step gain localRound ops.val
      (observe initial) (observe initial) 0 (le_refl 0) (by simp) (numeric finish observed.symm)
    rw [exactOrder, ← actual] at bound
    exact bound

/-- For an accepted, already-lowered plan, the real driver returns either
    the first typed error or a state with the composed finite-error budget.
    The original circuit reference is rebuilt from *local* chunk laws,
    not assumed equal to the finished state. -/
theorem source_actual_lowered_observed {G A E S : Type} {n : Nat} (precision : CpuRaw.Precision)
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (observe : S → State n) (step : State n → A → State n)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (stores : ∀ start op changed, effect start op = (.Ok (), changed) →
      observe changed = step (observe start) op)
    (ops : Slice A) (initial : S) (gates : List G)
    (sections : List (PlanModel.Block G × List A))
    (loweredOrder : sections.flatMap Prod.snd = ops.val)
    (sourceOrder : sections.flatMap (fun s => s.1.payload) = gates)
    (source : G → Cell n → Cell n → ℚ) (lowered : A → Cell n → Cell n → ℚ)
    (gain : A → ℚ) (localRound : State n → A → ℚ)
    (exactChunk : ∀ s ∈ sections, ∀ x,
      s.2.foldl (fun v a => GateRoundoff.act (lowered a) v) x =
        s.1.payload.foldl (fun v g => GateRoundoff.act (source g) v) x)
    (numeric : ∀ finish, GateOrder.visit effect initial ops.val = (.Ok (),finish) →
      ReachedBounds lowered step gain localRound ops.val (observe initial)) :
    CpuRaw.sourceRoute precision .sequential = some (precision, .planned) ∧
      try_gates inst ops initial ⦃ result =>
        match result.1 with
        | .Err err => CpuGateBoundary.executePlanTail result = .error err
        | .Ok () =>
          CpuGateBoundary.executePlanTail result = .ok result.2 ∧
          ∀ out, |observe result.2 out -
            (gates.foldl (fun v g => GateRoundoff.act (source g) v) (observe initial)) out| ≤
            reachedBudget step gain localRound ops.val (observe initial) 0 ⦄ := by
  refine ⟨CpuRaw.cpu_raw_routes precision .sequential, ?_⟩
  have reference := exact_sections source lowered sections (observe initial) exactChunk
  rw [loweredOrder, sourceOrder] at reference
  exact reached_planes_from_exact_order inst effect observe step live stores ops initial gates
    source lowered gain localRound reference numeric

/-- A failing lowered leaf cannot publish any private state or advance to
    the suffix. The prefix and typed error are stated in the independent
    checked sequence, rather than in the traversal being proved. -/
theorem source_actual_lowered_first_failure {A E S : Type}
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (ops : Slice A) (initial before : S)
    (pref suffix : List A) (bad : A) (error : E)
    (sourceOrder : ops.val = pref ++ bad :: suffix)
    (passed : CircuitOrderSpec.executeChecked (fun s a => CpuGateBoundary.outcome (effect s a))
      pref initial = .ok before)
    (first : CpuGateBoundary.outcome (effect before bad) = .error error) :
    try_gates inst ops initial ⦃ result =>
      CpuGateBoundary.executePlanTail result = .error error ⦄ := by
  apply WP.spec_mono (CpuGateBoundary.original_driver_first_error inst effect live ops initial
    before pref suffix bad error sourceOrder passed first)
  intro raw ordered
  simpa only [CpuGateBoundary.tail_matches_contract] using ordered

#print axioms source_actual_lowered_observed
#print axioms source_actual_lowered_first_failure
end CpuMixedSource
