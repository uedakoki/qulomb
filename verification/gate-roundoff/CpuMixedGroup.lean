import CpuMixedPair
import Pair.PlanOrder
import Pair.GroupOrder

/-! A contiguous accepted block uses the actual verified Rust remember helper.
The generated step does not claim to translate enclosing allocation or
gate accessors: extraction pins their immediate source and correspondence is
with the applicable gate target list. The exact grouping result is independent
of coefficient rounding and is not a statement about machine bit equality. -/
namespace CpuMixedSource
open Aeneas Aeneas.Std QulombPair CpuPlannerRefinement

def rememberAll
    (targets : alloc.vec.Vec Usize) (source : List Usize) : Aeneas.Std.Result (alloc.vec.Vec Usize) :=
  source.foldlM simulator.fusion.planner.order.remember targets

theorem actual_remember_sequence (source : List Usize) (targets : alloc.vec.Vec Usize)
    (space : targets.val.length + source.length ≤ Usize.max) :
    rememberAll targets source ⦃ out =>
      out.val = source.foldl insertFirst targets.val ⦄ := by
  induction source generalizing targets with
  | nil => exact (WP.spec_ok _).2 rfl
  | cons target rest ih =>
    have headRoom : targets.val.length < Usize.max := by simp only [List.length_cons] at space; omega
    change (do let next ← simulator.fusion.planner.order.remember targets target
               rememberAll next rest) ⦃ out => out.val = (target :: rest).foldl insertFirst targets.val ⦄
    apply WP.spec_bind (actual_remember_first targets target headRoom)
    intro next found
    have length : next.val.length ≤ targets.val.length + 1 := by
      rw [found]
      by_cases h : target ∈ targets.val <;> simp [insertFirst, h]
    have remaining : next.val.length + rest.length ≤ Usize.max := by
      simp only [List.length_cons] at space
      omega
    simpa only [List.foldl_cons, found] using ih next remaining

open Lean.Grind in
/-- All actual target insertions preserve first occurrence, and the assembled
    f32 order denotes the original exact source evaluation. For f64 the
    source-projected lowering leaves the original operation list unchanged.
    No assertion is made about identical numerical roundoff. -/
theorem source_grouped_order {S : Type} [Lean.Grind.CommSemiring S]
    (gates : List (Fusion.Gate Usize S)) (state : Fusion.State Usize S)
    (targets : alloc.vec.Vec Usize) (empty : targets.val = [])
    (space : gates.length ≤ Usize.max) :
    rememberAll targets (gates.map Prod.fst) ⦃ out =>
      out.val = (gates.map Prod.fst).foldl insertFirst [] ∧
      Fusion.runGrouped out.val gates state =
        Fusion.run (NativePlan.f64Expansion gates) state ⦄ := by
  have live := actual_remember_sequence (gates.map Prod.fst) targets (by simp [empty, space])
  apply WP.spec_mono live
  intro out first
  rw [empty] at first
  refine ⟨first, ?_⟩
  have exactCoverage := first_targets_membership (gates.map Prod.fst) [] (by simp)
  have once : out.val.Nodup := by rw [first]; exact exactCoverage.1
  have covered : ∀ g ∈ gates, g.1 ∈ out.val := by
    intro g h
    rw [first]
    exact (exactCoverage.2 _).2 (.inr (List.mem_map_of_mem h))
  rw [Refinement.f64_exec_source_order]
  exact Fusion.grouped_execution_eq_source out.val gates state once covered

theorem view_fold {A X Y : Type*}
    (view : X → Y) (step : X → A → X) (ideal : Y → A → Y)
    (xs : List A) (preserve : ∀ x a, a ∈ xs → view (step x a) = ideal (view x) a)
    (initial : X) :
    view (xs.foldl step initial) = xs.foldl ideal (view initial) := by
  induction xs generalizing initial with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.foldl_cons, ih (fun x b h => preserve x b (List.mem_cons_of_mem _ h)),
      preserve initial a List.mem_cons_self]

open CpuMixedSchedule in
/-- The real generated first-seen steps feed the mixed planner's local
    error budget. Compatibility is required for *one* exact matrix action,
    not for the finished state. Proof obligations at this interface are the
    packed-cell/bit coordinate correspondence and each reached numeric
    callback. There is no admitted global equality or assumed ideal outcome. -/
theorem source_grouped_local_budgets {n : Nat} {S : Type} [Lean.Grind.CommSemiring S]
    (gates : List (Fusion.Gate Usize S))
    (targets : alloc.vec.Vec Usize) (empty : targets.val = []) (space : gates.length ≤ Usize.max)
    (referenceView : State n → Fusion.State Usize S) (identify : Function.Injective referenceView)
    (rows : Usize → Fusion.Matrix S → Cell n → Cell n → ℚ)
    (sameAction : ∀ target ∈ gates.map Prod.fst, ∀ matrix state,
      referenceView (GateRoundoff.act (rows target matrix) state) =
        Fusion.applyAt target matrix (referenceView state))
    (directStep : State n → Fusion.Gate Usize S → State n)
    (groupedStep : State n → Usize → State n)
    (directGain : Fusion.Gate Usize S → ℚ) (groupedGain : Usize → ℚ)
    (directRound : State n → Fusion.Gate Usize S → ℚ) (groupedRound : State n → Usize → ℚ)
    (initial : State n) :
    let directRows := fun g : Fusion.Gate Usize S => rows g.1 g.2
    let groupedRows := fun t => rows t (Fusion.sequenceMatrix ((Fusion.select t gates).map Prod.snd))
    ReachedBounds directRows directStep directGain directRound (NativePlan.f64Expansion gates) initial →
    rememberAll targets (gates.map Prod.fst) ⦃ out =>
      ReachedBounds groupedRows groupedStep groupedGain groupedRound out.val initial →
      ∀ i, |((NativePlan.f64Expansion gates).foldl directStep initial) i -
        (out.val.foldl groupedStep initial) i| ≤
        reachedBudget directStep directGain directRound (NativePlan.f64Expansion gates) initial 0 +
          reachedBudget groupedStep groupedGain groupedRound out.val initial 0 ⦄ := by
  let source := NativePlan.f64Expansion gates
  let dir := fun g : Fusion.Gate Usize S => rows g.1 g.2
  let grp := fun t : Usize => rows t (Fusion.sequenceMatrix ((Fusion.select t gates).map Prod.snd))
  dsimp only
  intro direct
  apply WP.spec_mono (source_grouped_order gates (referenceView initial) targets empty space)
  intro out ordered grouped
  have finish : (source.foldl (fun s g => GateRoundoff.act (dir g) s) initial) =
      (out.val.foldl (fun s t => GateRoundoff.act (grp t) s) initial) := by
    apply identify
    have directView := view_fold referenceView (fun s g => GateRoundoff.act (dir g) s)
      (fun s g => Fusion.applyAt g.1 g.2 s) source (by
        intro s g inSource
        have h : g ∈ gates := by simpa only [source, Refinement.f64_exec_source_order] using inSource
        exact sameAction g.1 (List.mem_map_of_mem h) g.2 s) initial
    have groupedView := view_fold referenceView (fun s t => GateRoundoff.act (grp t) s)
      (fun s t => Fusion.applyAt t (Fusion.sequenceMatrix ((Fusion.select t gates).map Prod.snd)) s)
      out.val (by
        intro s t present
        have exact := first_targets_membership (gates.map Prod.fst) [] (by simp)
        have hp : t ∈ (gates.map Prod.fst).foldl insertFirst [] := ordered.1 ▸ present
        have covered : t ∈ gates.map Prod.fst := ((exact.2 _).1 hp).resolve_left (by simp)
        exact sameAction t covered _ s) initial
    rw [directView, groupedView]
    exact ordered.2.symm
  have left := compare_reached dir directStep directGain directRound source initial initial 0
    (le_refl 0) (fun _ => by simp) direct
  have right := compare_reached grp groupedStep groupedGain groupedRound out.val initial initial 0
    (le_refl 0) (fun _ => by simp) grouped
  rw [← finish] at right
  let ref := source.foldl (fun s g => GateRoundoff.act (dir g) s) initial
  intro i
  change |((source.foldl directStep initial) i) - (out.val.foldl groupedStep initial) i| ≤ _
  calc
    _ = |((source.foldl directStep initial) i - ref i) +
        (ref i - (out.val.foldl groupedStep initial) i)| := by ring_nf
    _ ≤ |(source.foldl directStep initial) i - ref i| +
        |ref i - (out.val.foldl groupedStep initial) i| := abs_add_le _ _
    _ ≤ _ := add_le_add (left i) (by rw [abs_sub_comm]; exact right i)

#print axioms actual_remember_sequence
#print axioms source_grouped_order
#print axioms source_grouped_local_budgets
end CpuMixedSource
