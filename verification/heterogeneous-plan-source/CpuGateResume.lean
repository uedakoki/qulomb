import CpuJointMeasurement
import CpuShotClosure
import CircuitOrderSpec

namespace CpuGateResume
open Aeneas Aeneas.Std CpuShotTrace CpuShotClosure CpuMeasurementCallback CircuitOrderSpec

-- No prepared state or intermediate draw is supplied by the caller.
-- Gate and collapse errors stop before commit. Admitted writes are total.
def expected (ops : Ops G A E) (before after : List G) (targets cbits : List Nat)
    (rest : List (Command G)) (batch : Batch) : Except E Batch := do
  let key ← ops.newWords
  let initial ← ops.newState
  let prepared ← executeChecked ops.gate before initial
  let (chosen, cursor) ← ops.select prepared targets batch.2
  let projected ← ops.collapse prepared targets chosen
  let written ← ops.write key cbits chosen
  let resumed ← executeChecked ops.gate after projected
  let (final, nextCursor) ← commands ops resumed written cursor rest
  ops.commit batch.1 final
  pure (ShotHistogram.record final batch.1, nextCursor)

theorem same_shot (wide : Bool) {mem : Storage E} {limbs : Nat} (ops : Ops G (State A) E)
    (initial : ∀ k, ops.newWords = .ok k → Shaped limbs k)
    (writes : ∀ k cs i, ops.write k cs i = .ok (CpuMultiTarget.keyAfter k cs i))
    (gates : Slice (Command G)) (ready : Ready mem limbs ops gates.val) (batch : Batch)
    (before after : List G) (targets cbits : List Nat) (rest : List (Command G))
    (order : gates.val = before.map .gate ++
      .measure targets cbits :: (after.map .gate ++ rest)) :
    shot wide mem ops gates batch () ⦃ out =>
      out = pack batch (expected ops before after targets cbits rest batch) ⦄ := by
  apply WP.spec_mono (shot_exact wide ops initial writes gates ready batch)
  rintro _ rfl
  rw [order]
  unfold oneShot next expected
  have assoc {X Y Z : Type} (x : Except E X) (f : X → Except E Y) (g : Y → Except E Z) :
      (x.bind f).bind g = x.bind (fun a => (f a).bind g) := by cases x <;> rfl
  simp only [CpuJointMeasurement.commands_gate_block, commands, executeChecked, Bind.bind, assoc]
  rfl

#print axioms same_shot
end CpuGateResume
