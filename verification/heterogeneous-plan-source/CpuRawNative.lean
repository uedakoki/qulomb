import CpuRaw
import Pair.PlanOrder
import Pair.StateBuffers

open Aeneas Aeneas.Std QulombPair
namespace CpuRaw

def nativePrecision : statevector.Precision → Precision
  | .F32 => .f32
  | .F64 => .f64

def nativeMode : simulator.dispatch.PlanBackendKind → Backend
  | .CpuDirect => .direct
  | .CpuSequential | .CpuSequentialF64 => .sequential
  | _ => .incompatible

-- Actual generated selector, then the projected CPU execution match. The
-- production host plan wrapping that selector is audited, not translated.
theorem native_selection (p : statevector.Precision) (fusion : Bool) :
    simulator.cpu.execution.cpu_plan_backend p fusion ⦃ mode =>
      sourceRoute (nativePrecision p) (nativeMode mode) =
        some (nativePrecision p, if fusion then .planned else .original) ⦄ := by
  obtain ⟨s32, s64, d32, d64⟩ := CpuPlannerRefinement.actual_cpu_precision_route
  cases p <;> cases fusion <;> simp only [s32, s64, d32, d64, WP.spec_ok] <;> rfl

def observe : Except E statevector.StateVector → Result (Except E statevector.StateVectorParts)
  | .error e => .ok (.error e)
  | .ok state => do
    let parts ← state.parts
    .ok (.ok parts)

theorem native_planes_of_return (backend : Backend) (check : Stage → Except E Unit)
    (start : InitialInput → statevector.StateVector) (precision : statevector.StateVector → Precision)
    (kernel : Precision → Payload → statevector.StateVector → Except E statevector.StateVector)
    (invalid : E) :
    observe (sourceRun backend check start precision kernel invalid) =
      match run contractRoute [.resource, .width, .input] .invocation backend check start precision kernel
          invalid with
      | .error e => .ok (.error e)
      | .ok ⟨.F32 re im⟩ => .ok (.ok (.F32 re.deref im.deref))
      | .ok ⟨.F64 re im⟩ => .ok (.ok (.F64 re.deref im.deref)) := by
  rw [cpu_raw_refines]
  split <;> rename_i h <;> rw [h] <;> simp [observe, statevector.StateVector.parts]

#print axioms native_selection
#print axioms native_planes_of_return
end CpuRaw
