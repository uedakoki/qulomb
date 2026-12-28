import CpuMixedPermutation
import CollectBridge
import CpuScalarRoundoff

namespace CpuMixedSource
open CpuMixedSchedule

open CpuScalarRoundoff in
/-- The two decoded planes returned by the admitted diagonal block are the
    corresponding local f32/f64 rounded store. Carry its per-basis budget
    to the same coordinates used by the exact permutations and block fold. -/
theorem diagonal_source_local {n : Nat} (f64 : Bool) (f : GateRoundoff.Format)
    (phase : Basis n → Nat → Phase) (count : Nat) (input stored : State n)
    (products : Basis n → Nat → ℚ) (storeProducts magn : Basis n → ℚ)
    (signed : ∀ q, f.round (-q) = (f.round q).map Neg.neg)
    (stepTerms : ∀ basis k, k < count → ∀ p, roundedRun f64 f.round (phase basis) k = some p →
      ∀ a b, |component p a * component (phase basis k) b| ≤ products basis k)
    (stepFits : ∀ basis k, k < count → 2*products basis k + 2*f.quantum ≤ f.radius)
    (storeTerms : ∀ basis p, roundedRun f64 f.round (phase basis) count = some p →
      ∀ a b, |component p a * component (input (basis,false),input (basis,true)) b| ≤
        storeProducts basis)
    (storeFits : ∀ basis, 2*storeProducts basis + 2*f.quantum ≤ f.radius)
    (inputFits : ∀ basis im, |input (basis,im)| ≤ magn basis)
    (sourceStores : ∀ basis,
      ((roundedRun f64 f.round (phase basis) count).bind
        (fun p => runStore f64 f.round p (input (basis,false),input (basis,true)))) =
          some (stored (basis,false),stored (basis,true))) :
    ∀ output, |stored output -
      GateRoundoff.act (diagonalRows (fun basis => exactRun (phase basis) count)) input output| ≤
        3*f.quantum + 2*runError f (phase output.1) count*magn output.1 := by
  intro ⟨basis, imag⟩
  obtain ⟨result, got, error⟩ :=
    diagonal_run_budget f64 f (phase basis) count (input (basis,false),input (basis,true))
      (products basis) (storeProducts basis) (magn basis) signed (stepTerms basis) (stepFits basis)
      (storeTerms basis) (storeFits basis) (by
        intro b
        cases b
        · exact inputFits basis false
        · exact inputFits basis true)
  rw [sourceStores basis] at got
  obtain rfl : (stored (basis,false),stored (basis,true)) = result := Option.some.inj got
  rw [diagonal_row_action]
  cases imag
  · exact error false
  · exact error true

-- The reference is the original source stream. The compiler's selected
-- continuous blocks are consumed by the lowered side; its ideal boundary
-- certificate is local, never an assumption of an already-equal finish.
private theorem exact_blocks {G : Type} {n : Nat}
    (gateMatrix : G → Cell n → Cell n → ℚ)
    (blockMatrix : PlanModel.Block G → Cell n → Cell n → ℚ)
    (blocks : List (PlanModel.Block G)) (initial : State n)
    (idealBlock : ∀ block ∈ blocks, ∀ state,
      GateRoundoff.act (blockMatrix block) state =
        PlanModel.exactAction (fun x g => GateRoundoff.act (gateMatrix g) x) block.payload state) :
    blocks.foldl (fun x b => GateRoundoff.act (blockMatrix b) x) initial =
      (blocks.flatMap PlanModel.Block.payload).foldl
        (fun x g => GateRoundoff.act (gateMatrix g) x) initial := by
  induction blocks generalizing initial with
  | nil => rfl
  | cons b rest ih =>
    rw [List.foldl_cons, idealBlock b (by simp), List.flatMap_cons, List.foldl_append]
    exact ih _ (fun block present => idealBlock block (List.mem_cons_of_mem _ present))

theorem planned_success_budgets {G : Type} {n : Nat} (gates : List G)
    (blocks : List (PlanModel.Block G)) (partition : blocks.flatMap PlanModel.Block.payload = gates)
    (gateMatrix : G → Cell n → Cell n → ℚ) (blockMatrix : PlanModel.Block G → Cell n → Cell n → ℚ)
    (runGate : State n → G → State n) (runBlock : State n → PlanModel.Block G → State n)
    (gateGain : G → ℚ) (blockGain : PlanModel.Block G → ℚ)
    (gateRound : State n → G → ℚ) (blockRound : State n → PlanModel.Block G → ℚ)
    (initial : State n)
    (idealBlock : ∀ block ∈ blocks, ∀ state,
      GateRoundoff.act (blockMatrix block) state =
        PlanModel.exactAction (fun x g => GateRoundoff.act (gateMatrix g) x) block.payload state)
    (direct : ReachedBounds gateMatrix runGate gateGain gateRound gates initial)
    (lowered : ReachedBounds blockMatrix runBlock blockGain blockRound blocks initial) :
    ∀ i, |(gates.foldl runGate initial) i - (blocks.foldl runBlock initial) i| ≤
      reachedBudget runGate gateGain gateRound gates initial 0 +
        reachedBudget runBlock blockGain blockRound blocks initial 0 := by
  let ref := gates.foldl (fun x g => GateRoundoff.act (gateMatrix g) x) initial
  have ideal : blocks.foldl (fun x b => GateRoundoff.act (blockMatrix b) x) initial = ref := by
    simpa only [partition] using exact_blocks gateMatrix blockMatrix blocks initial idealBlock
  have left := compare_reached gateMatrix runGate gateGain gateRound gates initial initial 0
    (le_refl 0) (fun _ => by simp) direct
  have right := compare_reached blockMatrix runBlock blockGain blockRound blocks initial initial 0
    (le_refl 0) (fun _ => by simp) lowered
  rw [ideal] at right
  intro i
  calc
    _ = |((gates.foldl runGate initial) i - ref i) + (ref i - (blocks.foldl runBlock initial) i)| := by
      ring_nf
    _ ≤ |(gates.foldl runGate initial) i - ref i| + |ref i - (blocks.foldl runBlock initial) i| :=
      abs_add_le _ _
    _ ≤ _ := add_le_add (left i) (by rw [abs_sub_comm]; exact right i)

open Aeneas Aeneas.Std QulombPair in
/-- Actual generated collector -> same source reference -> local budgets
    on the reached direct gates and the returned lowered blocks. Numeric
    effects/rounding for the actual dispatcher remain local obligations. -/
theorem collected_source_success_budgets {G E F : Type} {n : Nat}
    (inst : core.ops.function.Fn F Usize (core.result.Result (PlanModel.Block G × Usize) E))
    (callback : F) (policy : G → PlanModel.Family) (gates : List G) (len : Usize)
    (size : len.val = gates.length) (failure : Usize → Option E) (outside : E)
    (attached : ∀ i < len,
      inst.call callback i = .ok (CollectBridge.projectedNext policy gates len size failure outside i))
    (ops : alloc.vec.Vec (PlanModel.Block G)) (empty : ops.val = [])
    (gateMatrix : G → Cell n → Cell n → ℚ) (blockMatrix : PlanModel.Block G → Cell n → Cell n → ℚ)
    (runGate : State n → G → State n) (runBlock : State n → PlanModel.Block G → State n)
    (gateGain : G → ℚ) (blockGain : PlanModel.Block G → ℚ)
    (gateRound : State n → G → ℚ) (blockRound : State n → PlanModel.Block G → ℚ)
    (initial : State n)
    (direct : ReachedBounds gateMatrix runGate gateGain gateRound gates initial) :
    simulator.fusion.planner.order.collect inst ops len callback ⦃ raw =>
      ∀ result, raw = .Ok result →
      (∀ block ∈ result.val, ∀ state,
        GateRoundoff.act (blockMatrix block) state =
          PlanModel.exactAction (fun x g => GateRoundoff.act (gateMatrix g) x) block.payload state) →
      ReachedBounds blockMatrix runBlock blockGain blockRound result.val initial →
      ∀ i, |(gates.foldl runGate initial) i - (result.val.foldl runBlock initial) i| ≤
        reachedBudget runGate gateGain gateRound gates initial 0 +
          reachedBudget runBlock blockGain blockRound result.val initial 0 ⦄ := by
  apply WP.spec_mono (CollectBridge.rust_collect_and_projected_next
    inst callback policy gates len size failure outside attached ops empty)
  intro raw preserved result succeeded idealBlocks lowered
  exact planned_success_budgets gates result.val (preserved result succeeded)
    gateMatrix blockMatrix runGate runBlock gateGain blockGain gateRound blockRound
    initial idealBlocks direct lowered

#print axioms diagonal_source_local
#print axioms planned_success_budgets
#print axioms collected_source_success_budgets

end CpuMixedSource
