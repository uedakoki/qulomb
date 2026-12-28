import CpuInitialState
import HostSnapshot
import CpuLoweringExecution

open Aeneas Aeneas.Std GateLoop GateLoop.simulator.cpu.sequence
open InitialStateHandoff HostStateNumbers

namespace CpuInitialExecution

private def nativePrecision : InitialStateHandoff.Precision → CpuRaw.Precision
  | .f32 => .f32
  | .f64 => .f64

-- The source uses two ordered try_copy_vec calls. The allocator supplies
-- failure or permission only; it does not choose the new plane contents.
def sourceCopy (p : InitialStateHandoff.Precision)
    (reserve : Bool → Nat → Except E Unit) (state : CpuRaw.Precision → List Rat × List Rat → S)
    (planes : List Rat × List Rat) : Except E S := do
  let wide := match p with | .f32 => false | .f64 => true
  let _ ← HostSnapshot.reservePlanes wide
    (fun imag => if imag then planes.2.length else planes.1.length) reserve
  Except.ok (state (nativePrecision p) planes)

theorem source_copy_first_failure (p : InitialStateHandoff.Precision)
    (reserve : Bool → Nat → Except E Unit) (state : CpuRaw.Precision → List Rat × List Rat → S)
    (planes : List Rat × List Rat) (error : E)
    (first : reserve false planes.1.length = .error error) :
    sourceCopy p reserve state planes = .error error := by
  simp [sourceCopy, HostSnapshot.reservePlanes, HostSnapshot.sourceCopyOrder, HostSnapshot.copies,
    first, Bind.bind, Except.bind]

theorem source_copy_second_failure (p : InitialStateHandoff.Precision)
    (reserve : Bool → Nat → Except E Unit) (state : CpuRaw.Precision → List Rat × List Rat → S)
    (planes : List Rat × List Rat) (error : E)
    (realReady : reserve false planes.1.length = .ok ())
    (imagFailed : reserve true planes.2.length = .error error) :
    sourceCopy p reserve state planes = .error error := by
  simp [sourceCopy, HostSnapshot.reservePlanes, HostSnapshot.sourceCopyOrder, HostSnapshot.copies,
    realReady, imagFailed, Bind.bind, Except.bind]

-- execute_plan's materialize(...)? precedes either invocation of the CPU
-- kernel. This boundary is after the initial-array and execution-plan checks.
def executeAfterCopy {A E S : Type} (copied : Except (Outcome ⊕ E) S)
    (owner : alloc.vec.Vec A) (inst : core.ops.function.FnMut S A (core.result.Result Unit E)) :
    Aeneas.Std.Result (Except (Outcome ⊕ E) S) :=
  match copied with
  | .error error => .ok (.error error)
  | .ok start => do
    let out ← try_gates inst (alloc.vec.Vec.deref owner) start
    .ok ((CpuGateBoundary.executePlanTail out).mapError Sum.inr)

/-- Once the input planes are admitted, either failing copy returns the first
    typed error before producing an initial state or invoking the loop. -/
theorem copy_refusal_before_gates {A E S : Type} (rn : Rat → Rat)
    (p : InitialStateHandoff.Precision) (n : Nat)
    (input : DecodedInput) (planes : List Rat × List Rat)
    (admitted : prepared rn p p n input true = .ok planes)
    (reserve : Bool → Nat → Except E Unit) (state : CpuRaw.Precision → List Rat × List Rat → S)
    (owner : alloc.vec.Vec A) (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (error : E)
    (failed : reserve false planes.1.length = .error error ∨
      (reserve false planes.1.length = .ok () ∧ reserve true planes.2.length = .error error)) :
    let start := runInput rn p p n input true (sourceCopy p reserve state)
    start = .error (.inr error) ∧ executeAfterCopy start owner inst = .ok (.error (.inr error)) := by
  have first : sourceCopy p reserve state planes = .error error := by
    rcases failed with hRe | ⟨hRe, hIm⟩
    · exact source_copy_first_failure p reserve state planes error hRe
    · exact source_copy_second_failure p reserve state planes error hRe hIm
  simp [runInput, admitted, first, Except.mapError, executeAfterCopy]

-- The argument of the generated GateLoop is the copy of precisely the
-- admitted input. The existing owned-slice refinement supplies the
-- immutable operation list; only the reached leaf effects are callbacks.
-- If that list fails, executePlanTail drops its private state.
theorem admitted_array_to_owned_gates {A E S : Type} (rn : Rat → Rat)
    (p : InitialStateHandoff.Precision) (n : Nat)
    (input : DecodedInput) (values : List Amp) (shape : input.length = n)
    (same : input.mapM id = some values) (within : ∀ a ∈ values, tooLarge p a = false)
    (localErr residualErr finalErr : Rat)
    (terms : ScalarAngle.close ((values.map (localMass rn p)).sum)
      (InitialStateHandoff.mass values) localErr)
    (residual : ScalarAngle.close (ledger rn (0,0) (reachedJobs rn p (0,0) values)) 0 residualErr)
    (last : let out := (reachedJobs rn p (0,0) values).foldl (step rn) (0,0)
      ScalarAngle.close (rn (sourceFinish rn out - 1))
        (HostStateNumbers.mass out - 1) finalErr)
    (reserve : Bool → Nat → Except E Unit) (state : CpuRaw.Precision → List Rat × List Rat → S)
    (observe : S → CpuRaw.Precision × (List Rat × List Rat))
    (representation : ∀ precision planes, observe (state precision planes) = (precision, planes))
    (realReady : reserve false (values.map Prod.fst).length = .ok ())
    (imagReady : reserve true (values.map Prod.snd).length = .ok ())
    (owner : alloc.vec.Vec A)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : CpuRaw.Precision → S → A → core.result.Result Unit E × S)
    (live : ∀ s a, (callbacks (nativePrecision p)).call_mut s a =
      .ok (effect (nativePrecision p) s a)) :
    let m := InitialStateHandoff.mass values
    let e := localErr + residualErr + finalErr
    let k := nativePrecision p
    let initial := state k (values.map Prod.fst, values.map Prod.snd)
    (1 - tolerance p + e ≤ m ∧ m ≤ 1 + tolerance p - e) →
    runInput rn p p n input true (sourceCopy p reserve state) = .ok initial ∧
    observe initial = (k, (values.map Prod.fst, values.map Prod.snd)) ∧
    CpuRaw.sourceRoute k .sequential = some (k, .planned) ∧
    try_gates (callbacks k) (alloc.vec.Vec.deref owner) initial ⦃ raw =>
      CpuGateBoundary.executePlanTail raw =
        CircuitOrderSpec.executeChecked (fun s a => CpuGateBoundary.outcome (effect k s a))
          owner.val initial ⦄ := by
  intro m e k initial margin
  have picked := (true_input_norm_to_raw rn p n input values shape same within
    localErr residualErr finalErr terms residual last p true (sourceCopy p reserve state)).1 margin
  have content : (alloc.vec.Vec.deref owner).val = owner.val :=
    Slice.from_val owner.val owner.property
  refine ⟨?_, representation _ _, ?_, ?_⟩
  · simp only [List.length_map] at realReady imagReady
    simpa [initial, k, sourceCopy, HostSnapshot.reservePlanes, HostSnapshot.sourceCopyOrder,
      HostSnapshot.copies, realReady, imagReady, Bind.bind, Except.bind, Except.mapError]
      using picked
  · exact CpuRaw.cpu_raw_routes k .sequential
  · have wp := CpuGateBoundary.original_driver_observed (callbacks k) (effect k)
      live (alloc.vec.Vec.deref owner) initial (fun s (_ : Unit) => s) ()
    apply WP.spec_mono wp
    intro raw result
    have sameResult (u : Except E S) : u.map id = u := by cases u <;> rfl
    change (CpuGateBoundary.outcome raw).map id =
      (CircuitOrderSpec.executeChecked (fun s g => CpuGateBoundary.outcome (effect k s g))
        (alloc.vec.Vec.deref owner).val initial).map id at result
    simpa only [content, CpuGateBoundary.tail_matches_contract, sameResult] using result

end CpuInitialExecution
