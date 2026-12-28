import NativeCpuShotController
import Lean.Util.CollectAxioms

namespace CpuShotControllerCheck

open CpuShotContract CpuShotController TrajectoryTerminal

-- This precise type is required before any per-shot model law can be used
-- at the projected interface. Neither merely naming a theorem nor a hash
-- of the source could discharge this equality for a changed projection.
theorem sourceShape : NativeCpuShotController.actual = required := rfl

theorem actual_integer_draw_operands (seed : BitVec 64) :
    NativeCpuShotController.prngStep seed = MeasurementSeed.advance seed ∧
    NativeCpuShotController.drawOperands seed = ((MeasurementSeed.advance seed).toNat / 2048, 2^53) := by
  have same : NativeCpuShotController.prngStep seed = MeasurementSeed.advance seed := by
    rw [NativeCpuShotController.prngStep, BitVec.mul_comm]
    rfl
  exact ⟨same, by rw [NativeCpuShotController.drawOperands, same, show (2 : Nat)^11 = 2048 by decide]⟩

theorem terminal_from_same_committed_frame {S E} (steps : RequestSteps S E)
    (initial ready committed : S × Word)
    (reset : steps.reset initial = (.ok (),ready))
    (schedule : steps.schedule ready = (.ok (),committed)) :
    abstractShot NativeCpuShotController.actual steps initial = some (steps.terminal committed) := by
  simp only [abstractShot, sourceShape, ↓reduceIte,
    terminal_reads_committed_frame steps initial ready committed reset schedule]

theorem first_failure_after_completed_prefix {S E} (steps : RequestSteps S E)
    (initial before reached : S × Word) (rows collected : Rows)
    (front keys pending : List Nat) (failedId : Nat) (err : E)
    (len : keys.length = front.length)
    (prior : successful steps initial rows keys before collected)
    (failure : shot steps before = (.error err,reached) ∨
      ∃ key, shot steps before = (.ok key,reached) ∧ steps.insert collected key = .error err) :
    abstractRun NativeCpuShotController.actual steps initial rows (front ++ failedId :: pending)
      = some (.error err,reached) := by
  simpa [abstractRun,sourceShape] using
    congrArg some (first_failure_after_prefix steps initial before reached rows collected
      front keys pending failedId err len prior failure)

theorem success_exact_keys_conditional {S E : Type} (steps : RequestSteps S E)
    -- Explicitly not established by the compiler role projection: successful
    -- native insertion must refine mathematical ordered addRow on reached rows.
    (insertRule : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    -- The admitted native loop supplies this range under the standard
    -- semantics of Range<usize>::next; no arbitrary model list is selected.
    (initial finish : S × Word) (rows : Rows) (requested : Nat)
    (observed : abstractRun NativeCpuShotController.actual steps initial [] (List.range requested)
      = some (.ok rows,finish)) :
    ∃ keys, keys.length = requested ∧ successful steps initial [] keys finish rows ∧
      rows.Pairwise (fun x y => x.1 < y.1) ∧ (∀ r ∈ rows, 0 < r.2) ∧
      totalRows rows = requested ∧ (∀ seen, countAt seen rows = keys.count seen) := by
  simpa only [List.length_range] using
    success_public_view_when_native_steps_match steps insertRule initial finish rows (List.range requested)
      (by simpa [abstractRun,sourceShape] using observed)

-- The structured projection binds the very value passed to TryFrom and
-- the returned map_err Result to the count owner. The observation uses
-- standard checked unsigned conversion and Result::map_err semantics;
-- it does not interpret the Rust standard library itself.
def observedKey {E : Type} (overflow : E) (sampled : Except E Nat) : Except E Nat :=
  sampled.bind fun k =>
    if k < 2^NativeCpuShotController.terminalKeyBits then .ok k else .error overflow

theorem source_terminal_key {E : Type} (overflow : E) (sampled : Except E Nat) :
    NativeCpuShotController.actual.terminalKeyToPublishedOwner = true ∧
      observedKey overflow sampled = terminalKey overflow sampled := by
  refine ⟨by rw [sourceShape]; rfl,?_⟩
  cases sampled <;> rfl

-- The structured guard admits this interpretation of the reached terminal
-- draw. It is not a translation of the Rust floating-point callback.
def observedTerminal {S B E : Type} (overflow : E) (check : S → Except E B × S)
    (sample : S → B → Nat → Except E Nat × S) (frame : S × Word) :
    Except E Nat × (S × Word) :=
  match check frame.1 with
  | (.error e,state) => (.error e,(state,frame.2))
  | (.ok input,state) =>
    let (r,after) := sample state input (NativeCpuShotController.drawOperands frame.2).1
    (observedKey overflow r,(after,NativeCpuShotController.prngStep frame.2))

theorem terminal_refines_guarded_draw {S B E : Type} (overflow : E) (check : S → Except E B × S)
    (sample : S → B → Nat → Except E Nat × S) (frame : S × Word) :
    NativeCpuShotController.actual.cursorWriteback = true ∧
      observedTerminal overflow check sample frame = guardedDraw check (fun s b tick =>
        let (r,after) := sample s b tick
        (terminalKey overflow r,after)) frame := by
  refine ⟨by rw [sourceShape]; rfl,?_⟩
  unfold observedTerminal guardedDraw
  rw [(actual_integer_draw_operands frame.2).1,(actual_integer_draw_operands frame.2).2]
  rcases h : check frame.1 with ⟨ready,state⟩
  cases ready with
  | error e => rfl
  | ok input =>
    simp only []
    rw [(source_terminal_key overflow _).2]

theorem terminal_reached_cursor {S B E : Type} (overflow : E) (check : S → Except E B × S)
    (sample : S → B → Nat → Except E Nat × S) (frame : S × Word) :
    (observedTerminal overflow check sample frame).2.2 =
      match (check frame.1).1 with
      | .error _ => frame.2
      | .ok _ => MeasurementSeed.advance frame.2 := by
  rw [(terminal_refines_guarded_draw overflow check sample frame).2]
  rcases h : check frame.1 with ⟨ready,state⟩
  cases ready <;> simp [guardedDraw,h]

/-- The serialized success path keeps the word across state resets.  The
schedule certificate supplies the number of admitted channel draws; reset
and insert still use their local model contracts. It is not an assertion
that all represented inputs reach these stages successfully. -/
theorem serialized_success {S E B : Type} (steps : RequestSteps S E) (overflow : E)
    (check : S → Except E B × S) (sample : S → B → Nat → Except E Nat × S)
    (term : steps.terminal = observedTerminal overflow check sample)
    (channels requested : Nat)
    (reset : ∀ start ready, steps.reset start = (.ok (),ready) → ready.2 = start.2)
    (schedule : ∀ before after, steps.schedule before = (.ok (),after) →
      after.2 = MeasurementSeed.advance^[channels] before.2)
    (insert : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    (initial finish : S × Word) (rows : Rows)
    (done : abstractRun NativeCpuShotController.actual steps initial [] (List.range requested)
      = some (.ok rows,finish)) :
    ∃ keys, keys.length = requested ∧ successful steps initial [] keys finish rows ∧
      (∀ seen, countAt seen rows = keys.count seen) ∧
      finish.2 = MeasurementSeed.advance^[requested * (channels + 1)] initial.2 := by
  obtain ⟨keys,hlen,visited,_,_,_,counts⟩ :=
    success_exact_keys_conditional steps insert initial finish rows requested done
  refine ⟨keys,hlen,visited,counts,?_⟩
  rw [← hlen]
  apply cursor_after_completed_shots steps reset schedule ?_ visited
  intro before key after h
  rw [term] at h
  have cursor := terminal_reached_cursor overflow check sample before
  rw [h] at cursor
  rcases e : check before.1 with ⟨ready,state⟩
  cases ready with
  | error err => simp [observedTerminal,e] at h
  | ok value => simpa [e] using cursor

-- After the first failing terminal stage no accumulated rows escape.
-- The failed guard consumes zero words; a typed error returned by the
-- admitted continuation does not undo the store that supplied its draw.
theorem serialized_terminal_error {S E B : Type} (steps : RequestSteps S E) (overflow : E)
    (check : S → Except E B × S) (sample : S → B → Nat → Except E Nat × S)
    (terminal : steps.terminal = observedTerminal overflow check sample)
    (initial before ready live reached : S × Word) (rows collected : Rows)
    (front keys pending : List Nat) (failedId : Nat) (err : E)
    (len : keys.length = front.length) (prior : successful steps initial rows keys before collected)
    (reset : steps.reset before = (.ok (),ready)) (schedule : steps.schedule ready = (.ok (),live))
    (failed : observedTerminal overflow check sample live = (.error err,reached)) :
    abstractRun NativeCpuShotController.actual steps initial rows (front ++ failedId :: pending)
        = some (.error err,reached) ∧
      reached.2 = match (check live.1).1 with
        | .error _ => live.2
        | .ok _ => MeasurementSeed.advance live.2 := by
  exact ⟨first_failure_after_completed_prefix steps initial before reached rows collected
    front keys pending failedId err len prior
    (.inl ((terminal_reads_committed_frame steps before ready live reset schedule).trans
      ((congrFun terminal live).trans failed))),
    by
      have cursor := terminal_reached_cursor overflow check sample live
      rw [failed] at cursor
      rcases h : check live.1 with ⟨ready,state⟩
      cases ready <;> simpa only [h] using cursor⟩

-- Demand the complete observable relation at the ordinary proof boundary.
example {S E B : Type} (steps : RequestSteps S E) (overflow : E)
    (check : S → Except E B × S) (sample : S → B → Nat → Except E Nat × S)
    (term : steps.terminal = observedTerminal overflow check sample)
    (c n : Nat)
    (r : ∀ start ready, steps.reset start = (.ok (),ready) → ready.2 = start.2)
    (s : ∀ before after, steps.schedule before = (.ok (),after) →
      after.2 = MeasurementSeed.advance^[c] before.2)
    (i : ∀ rows key updated, steps.insert rows key = .ok updated → updated = addRow key rows)
    (initial finish : S × Word) (rows : Rows)
    (done : abstractRun NativeCpuShotController.actual steps initial [] (List.range n)
      = some (.ok rows,finish)) :
    ∃ keys, keys.length = n ∧ successful steps initial [] keys finish rows ∧
      (∀ seen, countAt seen rows = keys.count seen) ∧
      finish.2 = MeasurementSeed.advance^[n * (c + 1)] initial.2 :=
  serialized_success steps overflow check sample term c n r s i initial finish rows done

example {S E B : Type} (steps : RequestSteps S E) (overflow : E)
    (check : S → Except E B × S) (sample : S → B → Nat → Except E Nat × S)
    (term : steps.terminal = observedTerminal overflow check sample)
    (initial before ready live reached : S × Word) (rows collected : Rows)
    (front keys pending : List Nat) (id : Nat) (err : E)
    (len : keys.length = front.length) (prior : successful steps initial rows keys before collected)
    (r : steps.reset before = (.ok (),ready)) (s : steps.schedule ready = (.ok (),live))
    (failed : observedTerminal overflow check sample live = (.error err,reached)) :
    abstractRun NativeCpuShotController.actual steps initial rows (front ++ id :: pending)
        = some (.error err,reached) ∧
      reached.2 = match (check live.1).1 with
        | .error _ => live.2
        | .ok _ => MeasurementSeed.advance live.2 :=
  serialized_terminal_error steps overflow check sample term initial before ready live reached rows collected
    front keys pending id err len prior r s failed

-- This policy runs in the mandatory controller typecheck, with or without
-- the optional selected-Kraus tail. No native function is an allowed axiom.
run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for theoremName in #[``sourceShape, ``actual_integer_draw_operands, ``source_terminal_key,
      ``serialized_success, ``serialized_terminal_error] do
    let axioms ← Lean.collectAxioms theoremName
    let extra := axioms.filter (fun a => !allowed.contains a)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in CPU controller endpoint {theoremName}: {extra.toList}"
  Lean.logInfo "CPU controller endpoints: foundation axiom allowlist checked"

#print axioms serialized_success
#print axioms serialized_terminal_error

#print axioms sourceShape
#print axioms actual_integer_draw_operands
#print axioms terminal_from_same_committed_frame
#print axioms first_failure_after_completed_prefix
#print axioms success_exact_keys_conditional

end CpuShotControllerCheck
