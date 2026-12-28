-- Elaborated after the independent circuit semantics and the fusion proof.
-- Check the law used by the public amplitudes, not merely a declaration name.
open Lean.Grind

theorem same_target_fusion_refines_order {R I C O : Type} [Semiring R] [DecidableEq I]
    (target : I) (program : List (Fusion.Matrix R))
    (observe : ((I → Bool) → R) → C → O) :
    CircuitOrderSpec.Refines (fun state gate => Fusion.applyAt target gate state) program
      (Fusion.applyAt target (Fusion.sequenceMatrix program)) observe :=
  CircuitOrderSpec.refines_of_state _ _ _ observe
    (Fusion.applyAt_same_target_sequence target program)

/-- info: 'same_target_fusion_refines_order' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms same_target_fusion_refines_order
