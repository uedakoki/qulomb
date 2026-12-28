import CircuitOrderSpec
import Refinement

namespace OptimizerContractCheck

-- The optimizer's source-derived collection discharges ordered composition.
-- The actual effect of each collected block is a separate obligation.
theorem collected_refines_order (policy : G → PlanModel.Family) (program : List G)
    (gate : S → G → S) (dispatch : S → PlanModel.Block G → S)
    (blockEffect : ∀ block input,
      dispatch input block = CircuitOrderSpec.execute gate block.payload input)
    (observe : S → C → O) :
    CircuitOrderSpec.Refines gate program
      (fun input => (Refinement.collect policy program).foldl dispatch input) observe :=
  CircuitOrderSpec.refines_of_state _ _ _ observe
    (Refinement.optimized_terminal_state policy program gate dispatch
      (by
        intro block input
        simpa only [PlanModel.exactAction, CircuitOrderSpec.execute_fold] using blockEffect block input))

/-- info: 'OptimizerContractCheck.collected_refines_order' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms collected_refines_order

open CircuitOrderSpec in
private theorem checked_blocks (gate : S → G → Except E S)
    (dispatch : S → PlanModel.Block G → Except E S)
    (blockEffect : ∀ block input, dispatch input block = executeChecked gate block.payload input)
    (blocks : List (PlanModel.Block G)) (initial : S) :
    executeChecked dispatch blocks initial =
      executeChecked gate (blocks.flatMap PlanModel.Block.payload) initial := by
  induction blocks generalizing initial with
  | nil => rfl
  | cons b bs ih =>
    rw [List.flatMap_cons, checked_append]
    change (dispatch initial b).bind (executeChecked dispatch bs) =
      (executeChecked gate b.payload initial).bind (executeChecked gate (bs.flatMap PlanModel.Block.payload))
    rw [blockEffect]
    cases e : executeChecked gate b.payload initial with
    | error err => rfl
    | ok next => exact ih next

open CircuitOrderSpec in
theorem collected_checked_observed (policy : G → PlanModel.Family) (program : List G)
    (gate : S → G → Except E S) (dispatch : S → PlanModel.Block G → Except E S)
    (blockEffect : ∀ block input, dispatch input block = executeChecked gate block.payload input)
    (initial : S) (observe : S → C → O) (context : C) :
    (executeChecked dispatch (Refinement.collect policy program) initial).map (fun s => observe s context) =
      (executeChecked gate program initial).map (fun s => observe s context) := by
  rw [checked_blocks _ _ blockEffect, Refinement.collected, PlanModel.source_order]

/-- info: 'OptimizerContractCheck.collected_checked_observed' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms collected_checked_observed

end OptimizerContractCheck
