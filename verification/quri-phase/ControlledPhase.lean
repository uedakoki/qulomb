namespace QuriPhase
open ControlledMatrix

def diagonal (narrow : Bool) (cast : Rat → Rat) (z : Fin 2 → Number) : Matrix :=
  fun i j => if i = j then (sourceStore narrow cast (z i).1, sourceStore narrow cast (z i).2)
    else (0, 0)

theorem controlled_phase (cast : Rat → Rat) (z : Fin 2 → Number) (a b : Number)
    (narrow : Bool) (route : Matrix → Number → Number → Number × Number)
    (device : route ∈ if narrow then [NativeControlled.cpu32, NativeControlled.cuda,
      NativeControlled.metal] else [NativeControlled.cpu64]) :
    let m := diagonal narrow cast z
    route m a b = (times (m 0 0) a, times (m 1 1) b) := by
  intro m
  have rows : route m a b = (rowValue m 0 a b, rowValue m 1 a b) := by
    cases narrow <;> simp at device
    · rw [device]; exact (actual_rows m a b).2.2
    · rcases device with rfl | rfl | rfl
      · exact (actual_rows m a b).2.1
      · exact cuda_rows m a b
      · exact (actual_rows m a b).1
  rw [rows]
  simp [m, rowValue, diagonal, add, times]
  grind

theorem fused_slot (lo hi targetLo targetHi maskLo maskHi : BitVec 32) (gate : Nat) :
    (NativeDiagonal.lookup 0 lo hi targetLo targetHi 0 0 maskLo maskHi).map
      (NativeDiagonal.phaseIndex gate) =
    if (lo &&& maskLo) = maskLo ∧ (hi &&& maskHi) = maskHi then
      some (gate * 4 + (NativeDiagonal.selected lo hi targetLo targetHi).toNat)
    else none := by
  simp [NativeDiagonal.lookup, NativeDiagonal.slot, NativeDiagonal.admitted,
    NativeDiagonal.phaseIndex, NativeDiagonal.selected, apply_ite]

#print axioms controlled_phase
#print axioms fused_slot
end QuriPhase
