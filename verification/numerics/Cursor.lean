import CpuShotController
import GpuTrajectorySeeded
import Cpu

namespace CursorLaw
open CpuGrid NativeCpuTrajectory GpuTrajectorySeeded
open CpuShotContract (guardedDraw)

-- The Rust checks precede next_random. On the finite nonnegative grid
-- only the total can fail. Reuse the checked sum in the terminal projection.
def observe (r : Int → Int) (mul : Nat → Nat → Nat) (ws : List Nat) (s : Word) :=
  guardedDraw (fun state : Unit =>
      let total := (NativeCpuKrausWeight.reduce r (ws.map term)).toNat
      (if total = 0 then .error 1 else .ok total, state))
    (fun state total q =>
      (terminal (fun _ => true) (fun _ => true) (fun w => decide (0 < w))
        mul (subtract r) (fun a b => decide (a < b)) (fun a b => decide (a ≤ b))
        (fun _ => total) 0 1 2 3 q ws, state)) ((),s)

theorem zero_keeps_cursor {r} (rn : Nearest r) (mul : Nat → Nat → Nat)
    (ws : List Nat) (s : Word) (zero : ws.sum = 0) :
    observe r mul ws s = (.error 1, ((),s)) := by
  simp [observe, guardedDraw, total_exact rn ws (by omega), zero]

-- sourceDraw is extracted from simulator/cpu/sampling.rs and is also
-- shared by the GPU hosts. No distribution on the incoming word is needed.
theorem terminal_once {r} (rn : Nearest r) (mul : Nat → Nat → Nat)
    (single : Bool) (v : List (Nat × Nat)) (s : Word)
    (unit : (v.map squareSum).sum = 2^53) (length : v.length ≤ 2^64)
    (one : ∀ q < 2^53, mul q (2^53) = (r q).toNat) :
    observe r mul (weights single r v) s =
      (.ok (CDF.select (v.map squareSum) (sourceDraw s).1), ((),(sourceDraw s).2)) := by
  rw [planes single rn v unit.le, source_draw_eq]
  have range : (MeasurementSeed.advance s).toNat / 2048 < 2^53 := by
    have := (MeasurementSeed.advance s).isLt
    omega
  have result := terminal_key rn _ _ unit range (by simpa using length) mul (one _ range)
  simp only [observe, guardedDraw, specifiedDraw, total_exact rn _ unit.le,
    Int.toNat_natCast, unit, show (2:Nat)^53 ≠ 0 by decide, ↓reduceIte]
  simpa only [Prod.mk.injEq, and_true, terminal, total_exact rn _ unit.le, Int.toNat_natCast, unit] using result

#print axioms zero_keeps_cursor
#print axioms terminal_once
end CursorLaw
