import CpuBarrierWrites
import CpuNamedSource

namespace CpuWrites
open Aeneas Aeneas.Std CpuPlannedOutcome CpuMixedSchedule CpuScalarRoundoff CpuMixedSource
open GateLoop.simulator.cpu.sequence PlanModel NativePlan CircuitOrderSpec

-- Values after the accessor and angle conversion, before any amplitude is read.
inductive Operand (n : Nat) where
  | single (t : Usize) (m : Coefficients)
  | exactGate (g : Gate n)
  | phase (a : Phase)
  | axes (sites : List (AxisSite n))
  | rotate (r : Rotation n)
  | control (t : Fin n) (cs : List Nat) (m64 : Coefficients)
  | dense (g : DensePath n) (occurrence : Nat)
  | measurement

structure Context (E : Type) where
  precision : CpuRaw.Precision
  fmt : GateRoundoff.Format
  odd : ∀ q, fmt.round (-q) = (fmt.round q).map Neg.neg
  zero : fmt.round 0 = some 0
  double : Rat → Rat
  sinCos : Rat → Phase
  narrow : Rat → Rat
  scratch : Nat → Scratch E
  unsupported : E

end CpuWrites
