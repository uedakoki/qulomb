import Pair.Funs

open Aeneas Aeneas.Std QulombPair
namespace CpuPlannerRefinement

def insertFirst {α : Type} [DecidableEq α] (xs : List α) (x : α) : List α :=
  if x ∈ xs then xs else xs ++ [x]

private theorem contains_usize (xs : List Usize) (q : Usize) :
    List.anyM (liftFun2 core.cmp.impls.PartialEqUsize.eq q) xs = Result.ok (decide (q ∈ xs)) := by
  induction xs with
  | nil => rfl
  | cons z zs ih =>
    by_cases h : q = z
    · simp [core.cmp.impls.PartialEqUsize.eq, h, Std.pure_tc_eq]
    · simp [core.cmp.impls.PartialEqUsize.eq, h, ih]

theorem actual_remember_first (targets : alloc.vec.Vec Usize) (q : Usize)
    (space : targets.val.length < Usize.max) :
    simulator.fusion.planner.order.remember targets q
      ⦃ out => out.val = insertFirst targets.val q ⦄ := by
  unfold insertFirst simulator.fusion.planner.order.remember core.slice.Slice.contains
    alloc.vec.Vec.deref
  simp only [Slice.from_val]
  change (do
    let found ← List.anyM (liftFun2 core.cmp.impls.PartialEqUsize.eq q) targets.val
    if found then .ok targets else targets.push q) ⦃ out => out.val = _ ⦄
  rw [contains_usize]
  simp only [Std.bind_ok, decide_eq_true_eq]
  by_cases h : q ∈ targets.val
  · simp [h]
  · simp only [h, ↓reduceIte]
    exact alloc.vec.Vec.push_spec targets q space

theorem first_targets_membership
    {T : Type} [DecidableEq T] (source accepted : List T) (initial : accepted.Nodup) :
    (source.foldl insertFirst accepted).Nodup ∧
      ∀ t, t ∈ source.foldl insertFirst accepted ↔ t ∈ accepted ∨ t ∈ source := by
  induction source generalizing accepted with
  | nil => simpa using initial
  | cons g rest ih =>
    have hn : (insertFirst accepted g).Nodup := by
      unfold insertFirst
      split
      · exact initial
      · simp [List.nodup_append, initial]; grind
    have hmem (t : T) : t ∈ insertFirst accepted g ↔ t ∈ accepted ∨ t = g := by
      unfold insertFirst
      by_cases found : g ∈ accepted
      · simp only [ite_eq_left found]; exact ⟨Or.inl, fun h => h.elim id (fun e => e.symm ▸ found)⟩
      · simp [found]
    obtain ⟨hfin, hmems⟩ := ih _ hn
    refine ⟨hfin, ?_⟩
    intro t
    rw [List.foldl_cons, hmems, hmem]
    simp [List.mem_cons, or_assoc]

def covered {T : Type} (gates : List T) (belongs : T → Bool) (start stop : Nat) : Prop :=
  start ≤ stop ∧ stop ≤ gates.length ∧
    ∀ j, start ≤ j → (hj : j < stop) →
      ∀ hd : j < gates.length, belongs gates[j] = true

theorem actual_span_is_maximal {G P : Type} (pf : core.ops.function.Fn P G Bool)
    (gs : Slice G) (start : Usize) (pred : P) (belongs : G → Bool)
    (hstart : start.val ≤ gs.val.length)
    (policy : ∀ g ∈ gs.val, pf.call pred g = .ok (belongs g)) :
    simulator.fusion.planner.order.span pf gs start pred
      ⦃ stop => covered gs.val belongs start.val stop.val ∧
        ∀ h : stop.val < gs.val.length, belongs gs.val[stop.val] = false ⦄ := by
  let inv (i : Usize) := covered gs.val belongs start.val i.val
  let phase (i : Usize) := gs.val.length - i.val
  unfold simulator.fusion.planner.order.span simulator.fusion.planner.order.span_loop
  apply loop.spec_decr_nat phase inv
  · intro i hi
    have hlen : gs.val.length ≤ Usize.max := Slice.length_ineq gs
    rcases hi with ⟨hi0, hilen, hcovered⟩
    unfold simulator.fusion.planner.order.span_loop.body
    by_cases ih : i.val < gs.val.length
    · have it : i < Slice.len gs := by scalar_tac
      simp only [it, ↓reduceIte]
      step
      have hg : t ∈ gs.val := by rw [t_post]; exact List.getElem_mem ih
      rw [policy t hg]
      simp only [Std.bind_ok]
      cases ht : belongs t
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine ⟨⟨hi0, hilen, hcovered⟩, fun _ => ?_⟩
        simpa only [t_post] using ht
      · simp only [↓reduceIte]
        step
        refine ⟨⟨by omega, by omega, ?_⟩, ?_⟩
        · intro j hj ltj _
          by_cases hji : j < i.val
          · exact hcovered j hj hji (by omega)
          · have e : j = i.val := by omega
            simpa only [e, ← t_post] using ht
        · change gs.val.length - index1.val < gs.val.length - i.val
          omega
    · have it : ¬ i < Slice.len gs := by scalar_tac
      simp only [it, ↓reduceIte, WP.spec_ok]
      exact ⟨⟨hi0, hilen, hcovered⟩, fun h => (ih h).elim⟩
  · exact ⟨le_rfl, hstart, fun _ hj ht _ => (Nat.not_lt_of_ge hj ht).elim⟩

theorem actual_cpu_precision_route :
    simulator.cpu.execution.cpu_plan_backend .F32 true = .ok .CpuSequential ∧
    simulator.cpu.execution.cpu_plan_backend .F64 true = .ok .CpuSequentialF64 ∧
    simulator.cpu.execution.cpu_plan_backend .F32 false = .ok .CpuDirect ∧
    simulator.cpu.execution.cpu_plan_backend .F64 false = .ok .CpuDirect := by
  simp [simulator.cpu.execution.cpu_plan_backend]

/-- info: 'CpuPlannerRefinement.actual_span_is_maximal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_span_is_maximal
/-- info: 'CpuPlannerRefinement.actual_cpu_precision_route' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_cpu_precision_route

/-- info: 'CpuPlannerRefinement.actual_remember_first' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_remember_first
end CpuPlannerRefinement
