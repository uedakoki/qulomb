import CircuitOrderSpec
import GateOrder
import CpuRaw

open Aeneas Aeneas.Std GateLoop
open GateLoop.simulator.cpu.sequence
namespace CpuGateBoundary

-- Contract for a single callback result: the failed state is not observable.
def outcome : core.result.Result Unit E × S → Except E S
  | (.Ok (), state) => .ok state
  | (.Err error, _) => .error error

private theorem visited (op : S → G → core.result.Result Unit E × S)
    (source : List G) (initial : S) :
    outcome (GateOrder.visit op initial source) =
      CircuitOrderSpec.executeChecked (fun s g => outcome (op s g)) source initial := by
  induction source generalizing initial with
  | nil => rfl
  | cons g rest ih =>
    rcases h : op initial g with ⟨step, next⟩
    cases step with
    | Ok u => cases u; simpa [GateOrder.visit, CircuitOrderSpec.executeChecked, outcome, h,
        Bind.bind, Except.bind] using ih next
    | Err err => simp [GateOrder.visit, CircuitOrderSpec.executeChecked, outcome, h,
        Bind.bind, Except.bind]

-- Actual translated original-order driver. This proves the observable
-- result of this part conditional on the real caller supplying the callback
-- and the return boundary above; it is not a proof of arbitrary kernels.
theorem original_driver_observed {G E S C O : Type}
    (inst : core.ops.function.FnMut S G (core.result.Result Unit E))
    (op : S → G → core.result.Result Unit E × S)
    (leaf : ∀ s g, inst.call_mut s g = .ok (op s g))
    (gates : Slice G) (initial : S) (observe : S → C → O) (context : C) :
    try_gates inst gates initial ⦃ raw =>
      (outcome raw).map (fun s => observe s context) =
      (CircuitOrderSpec.executeChecked (fun s g => outcome (op s g)) gates.val initial).map
        (fun s => observe s context) ⦄ := by
  apply WP.spec_mono (GateOrder.generated_gate_driver inst op leaf gates initial)
  intro out h
  rw [h, visited]

theorem original_driver_first_error {G E S : Type}
    (inst : core.ops.function.FnMut S G (core.result.Result Unit E))
    (op : S → G → core.result.Result Unit E × S)
    (leaf : ∀ s g, inst.call_mut s g = .ok (op s g))
    (gates : Slice G) (initial middle : S) (pref suffix : List G) (bad : G) (first : E)
    (source : gates.val = pref ++ bad :: suffix)
    (passed : CircuitOrderSpec.executeChecked (fun s g => outcome (op s g)) pref initial = .ok middle)
    (failed : outcome (op middle bad) = .error first) :
    try_gates inst gates initial ⦃ raw => outcome raw = .error first ⦄ := by
  apply WP.spec_mono (GateOrder.generated_gate_driver inst op leaf gates initial)
  intro raw h
  rw [h, visited, source]
  exact CircuitOrderSpec.checked_first_error _ _ _ _ _ _ _ passed failed

-- The selected CPU plan dispatches to the same-width state's writable
-- planes. Bind the generated driver to the decoded f32/f64 caller rather
-- than requiring a purported already-refined end-state kernel.
def sourceClosure (callbacks : CpuRaw.Precision → A) (p : CpuRaw.Precision) : Option A :=
  match CpuRaw.sourceRoute p .direct with
  | some (selected, .original) => some (callbacks (CpuRaw.sourceDirectCallback selected))
  | _ => none

theorem source_selects_direct_callback (callbacks : CpuRaw.Precision → A)
    (p : CpuRaw.Precision) : sourceClosure callbacks p = some (callbacks p) := by
  cases p <;> rfl

def executePlanTail (raw : core.result.Result Unit E × S) : Except E S :=
  let status := match raw.1 with
    | .Ok () => Except.ok ()
    | .Err e => Except.error e
  CpuRaw.sourceFinish status raw.2

theorem tail_matches_contract (raw : core.result.Result Unit E × S) :
    executePlanTail raw = outcome raw := by
  rcases raw with ⟨status, _⟩
  cases status with
  | Ok u => cases u; rfl
  | Err _ => rfl

-- After accepted preflight/materialization, both original routes thread the
-- original gates through the real translated while driver. Inst.call_mut
-- here describes the actual selected leaf's typed two-plane effect.
theorem source_direct_observed {G E S C O : Type}
    (p : CpuRaw.Precision)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S G (core.result.Result Unit E))
    (applyGate : CpuRaw.Precision → S → G → core.result.Result Unit E × S)
    (leaf : ∀ s g, (callbacks p).call_mut s g = .ok (applyGate p s g))
    (gates : Slice G) (initial : S) (observe : S → C → O) (context : C) :
    sourceClosure callbacks p = some (callbacks p) ∧
    try_gates (callbacks p) gates initial ⦃ raw =>
      (executePlanTail raw).map (fun s => observe s context) =
      (CircuitOrderSpec.executeChecked (fun s g => outcome (applyGate p s g))
        gates.val initial).map (fun s => observe s context) ⦄ := by
  refine ⟨source_selects_direct_callback callbacks p, ?_⟩
  apply WP.spec_mono (original_driver_observed (callbacks p) (applyGate p) leaf
    gates initial observe context)
  intro raw equal
  simpa only [tail_matches_contract] using equal

theorem source_direct_first_error {G E S : Type}
    (p : CpuRaw.Precision)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S G (core.result.Result Unit E))
    (applyGate : CpuRaw.Precision → S → G → core.result.Result Unit E × S)
    (leaf : ∀ s g, (callbacks p).call_mut s g = .ok (applyGate p s g))
    (gates : Slice G) (initial middle : S) (pref suffix : List G) (bad : G) (first : E)
    (source : gates.val = pref ++ bad :: suffix)
    (passed : CircuitOrderSpec.executeChecked (fun s g => outcome (applyGate p s g))
      pref initial = .ok middle)
    (failed : outcome (applyGate p middle bad) = .error first) :
    try_gates (callbacks p) gates initial ⦃ raw => executePlanTail raw = .error first ⦄ := by
  apply WP.spec_mono (original_driver_first_error (callbacks p) (applyGate p) leaf
    gates initial middle pref suffix bad first source passed failed)
  intro raw failure
  simpa only [tail_matches_contract] using failure

-- Freeze the width-specific source choice and error observation as typed
-- consumers of the same normal entry, not just named declarations.
example (callbacks : CpuRaw.Precision → A) :
    sourceClosure callbacks .f32 = some (callbacks .f32) ∧
    sourceClosure callbacks .f64 = some (callbacks .f64) :=
  ⟨source_selects_direct_callback callbacks .f32, source_selects_direct_callback callbacks .f64⟩

example (failedState : S) (first : E) :
    executePlanTail (.Err first, failedState) = .error first := rfl

example {G E S C O : Type} (p : CpuRaw.Precision)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S G (core.result.Result Unit E))
    (operation : CpuRaw.Precision → S → G → core.result.Result Unit E × S)
    (callbackRuns : ∀ s g, (callbacks p).call_mut s g = .ok (operation p s g))
    (stock : Slice G) (state : S) (observer : S → C → O) (later : C) :
    sourceClosure callbacks p = some (callbacks p) ∧
    try_gates (callbacks p) stock state ⦃ raw =>
      (executePlanTail raw).map (fun s => observer s later) =
      (CircuitOrderSpec.executeChecked (fun s g => outcome (operation p s g))
        stock.val state).map (fun s => observer s later) ⦄ :=
  source_direct_observed p callbacks operation callbackRuns stock state observer later

#print axioms source_direct_observed
#print axioms source_direct_first_error
#print axioms original_driver_observed
#print axioms original_driver_first_error
end CpuGateBoundary
