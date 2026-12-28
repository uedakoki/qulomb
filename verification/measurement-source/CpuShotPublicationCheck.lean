import CpuShotClosure
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open Aeneas Aeneas.Std CpuShotTrace CpuMeasurementCallback CpuShotClosure CpuCollapseSurvivor

-- Each successful allocation starts at |0⟩, independently of the driver layout.
private def zeroBasis (wide : Bool) (len : Nat) : State (PlaneStorage wide) :=
  match wide with
  | false => (List.range len).map fun i => (i, if i = 0 then 0x3f800000#32 else 0#32, 0#32)
  | true => (List.range len).map fun i => (i, if i = 0 then 0x3ff0000000000000#64 else 0#64, 0#64)

section
variable (wide : Bool) (widen : BitVec 32 → Word) (narrow : Word → BitVec 32)
    (base : Ops G (State (PlaneStorage wide)) E) (f : Binary64) (scratch : Nat)
    (err : Fault → E) (tag : E → P) (len limbs : Nat)
    (accepted : List (Command G)) (gates : Slice (Command G))
    (ordered : gates.val = accepted.map snapshot) (mem : Storage E)
    (shots : Usize) (seed : Cursor) (limit : shots.val < 2^64) (positive : 0 < shots.val)

local notation "cpu" => represented (expected base limbs (fresh wide len)) f
  (measuredPlane wide widen narrow) wide scratch err

-- Preserve allocation failures and the original callbacks on every call to next.
private def reference : Ops G (State (PlaneStorage wide)) E :=
  { base with newWords := base.newWords.map fun _ => List.replicate limbs 0
              newState := base.newState.map fun _ => zeroBasis wide len
              write := fun key cs i => .ok (CpuMultiTarget.keyAfter key cs i) }

local notation "specOps" => represented (reference wide base len limbs) f
  (measuredPlane wide widen narrow) wide scratch err

private theorem initialized : cpu = specOps := by cases wide <;> rfl

variable (ready : Ready mem limbs (represented (expected base limbs (fresh wide len)) f
  (measuredPlane wide widen narrow) wide scratch err) accepted)
include ordered ready limit positive

-- Require the returned rows and cursor, as well as the Python positional keys.
theorem checked_reached_public_counts (native : Rows)
    (success : run specOps accepted shots.val [] seed = .ok native) :
    Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot
      (callback (shot wide mem cpu gates)) shots ([], seed)
      ⦃ out => ∃ keys final, keys.length = shots.val ∧
        Complete specOps accepted [] seed keys final ∧
        out = (.Ok (), ShotHistogram.aggregate keys, final) ∧
        final = afterDraws sourceAdvance (shots.val * measurementCount accepted) seed ∧
        publish tag (CpuShotTrace.finish cpu out) =
          .ok (ShotHistogram.aggregate (keys.map positional)) ⦄ := by
  apply WP.spec_mono (public_shots wide widen narrow base f scratch err tag len limbs
    accepted gates ordered mem ready shots seed limit positive)
  intro out observed
  rw [initialized wide widen narrow base f scratch err len limbs] at observed ⊢
  rw [success] at observed
  exact observed

-- A reached refusal determines the error independently of any later calls.
theorem checked_reached_public_failure (keys : List Key) (final : Cursor) (why : E)
    (prefixDone : Complete specOps accepted [] seed keys final)
    (failed :
      (∃ remaining, shots.val = keys.length + (remaining + 1) ∧
        (next specOps accepted final = .error why ∨ ∃ key cursor,
          next specOps accepted final = .ok (key, cursor) ∧
          (specOps).commit (ShotHistogram.aggregate keys) key = .error why)) ∨
      (shots.val = keys.length ∧ (specOps).validate (ShotHistogram.aggregate keys) = .error why)) :
    Qulomb_try_each_shot.simulator.cpu.sampling.try_each_shot
      (callback (shot wide mem cpu gates)) shots ([], seed)
      ⦃ out => CpuShotTrace.finish cpu out = .error why ∧
        publish tag (CpuShotTrace.finish cpu out) = .error (tag why) ⦄ := by
  have stopped : run specOps accepted shots.val [] seed = .error why := by
    rcases failed with ⟨remaining, budget, step⟩ | ⟨budget, rejected⟩
    · rw [budget]
      apply first_failure_after_prefix prefixDone remaining
      rcases step with failed | ⟨k,r,ran,refused⟩
      · exact ⟨final, [], .inl failed⟩
      · exact ⟨r, k, .inr ⟨ran,refused⟩⟩
    · rw [budget, run_of_complete prefixDone]
      change (((specOps).validate (ShotHistogram.aggregate keys)).map _) = _
      rw [rejected]
      rfl
  apply WP.spec_mono (public_shots wide widen narrow base f scratch err tag len limbs
    accepted gates ordered mem ready shots seed limit positive)
  intro out observed
  rw [initialized wide widen narrow base f scratch err len limbs] at observed ⊢
  rw [stopped] at observed
  exact observed
end

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for target in #[``checked_reached_public_counts, ``checked_reached_public_failure] do
    let extra := (← Lean.collectAxioms target).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected proof foundations for {target}: {extra.toList}"
  Lean.logInfo "CPU shot publication: generated writer, both loops, full keys and first refusal checked"
