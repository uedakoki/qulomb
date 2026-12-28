import BuilderSnapshots
import CircuitOrderSpec
import Lean.Elab.Command
import Lean.Util.CollectAxioms
import NativeBuilderLifecycle
import OwnedRawHost

namespace BuilderLifecycle

open NativeBuilderLifecycle

-- The first two failure values correspond to the distinct checked size sites.
-- Validation, reserve and copy are explicit reached effects, not an allocator model.
structure AppendEffects (G E : Type) where
  validate : G → Except E Unit
  maxSize : Nat
  gateBytes : Nat
  lengthError : E
  storageError : E
  reserve : Nat → Nat → Except E Unit

def nativeStage {G E : Type} (p : AppendEffects G E) (live : List G) (g : G) :
    Stage → Except E Unit
  | .validate => p.validate g
  | .len => if live.length + 1 ≤ p.maxSize then .ok () else .error p.lengthError
  | .bytes =>
      if (live.length + 1) * p.gateBytes ≤ p.maxSize then .ok () else .error p.storageError
  | .reserve => p.reserve additional ((live.length + 1) * p.gateBytes)
  | .commit => .ok ()

def walkPush {G E : Type} (p : AppendEffects G E) (g : G) (live : List G) :
    List Stage → Except E Unit × List G
  | [] => (.ok (), live)
  | .commit :: rest => walkPush p g (live ++ [g]) rest
  | stage :: rest =>
    match nativeStage p live g stage with
    | .ok _ => walkPush p g live rest
    | .error e =>
      (.error e, if stage = .validate ∧ dropsOnInvalid then live.dropLast else live)

def push {G E : Type} (p : AppendEffects G E) (g : G) (live : List G) :=
  walkPush p g live stages

-- Independent sequence-holder contract: append one exact gate only after
-- successful admission. Not a promise about capacity, allocator or addresses.
def admit {G E : Type} (p : AppendEffects G E) (g : G) (prior : List G) : Except E Unit :=
  (p.validate g).bind fun _ =>
    if prior.length + 1 ≤ p.maxSize then
      let n := (prior.length + 1) * p.gateBytes
      if n ≤ p.maxSize then p.reserve 1 n else .error p.storageError
    else .error p.lengthError

def expectedPush {G E : Type} (p : AppendEffects G E) (g : G) (prior : List G) :
    Except E Unit × List G :=
  match admit p g prior with
  | .ok _ => (.ok (), prior ++ [g])
  | .error e => (.error e, prior)

theorem append_commits_once_or_preserves_prefix {G E : Type} (p : AppendEffects G E)
    (g : G) (live : List G) : push p g live = expectedPush p g live := by
  cases valid : p.validate g with
  | error e => simp [push, stages, walkPush, nativeStage, valid, dropsOnInvalid,
      expectedPush, admit, Except.bind]
  | ok u =>
    by_cases len : live.length + 1 ≤ p.maxSize
    · by_cases nbytes : (live.length + 1) * p.gateBytes ≤ p.maxSize
      · cases reserved : p.reserve 1 ((live.length + 1) * p.gateBytes) <;>
          simp [push, stages, walkPush, nativeStage, valid, len, nbytes, additional,
            reserved, expectedPush, admit, Except.bind]
      · simp [push, stages, walkPush, nativeStage, valid, len, nbytes, expectedPush,
          admit, Except.bind]
    · simp [push, stages, walkPush, nativeStage, valid, len, expectedPush, admit, Except.bind]

def build {G E : Type} (prepare : List G → Except E Unit) (copy : G → Except E G)
    (live : List G) : Except E (List G) :=
  (prepare live).bind fun _ => HostSnapshot.snapshot copy live

theorem built_keeps_owned_program {G E : Type} (prepare : List G → Except E Unit)
    (copy : G → Except E G) (program : List G)
    (admitted : prepare program = .ok ()) (copied : ∀ g ∈ program, copy g = .ok g) :
    build prepare copy program = .ok program := by
  simp only [build, admitted, Except.bind, HostSnapshot.source_snapshot_order]
  simpa using HostSnapshot.copies_preserve_order copy id program copied

-- D carries the target or the ordered target/Pauli lists. Slot access is
-- total on the admitted vector and the snapshot's validated slot indices.
inductive Template (G D : Type) where
  | fixed (gate : G)
  | rotation (kind : Rotation) (payload : D) (slot : Nat)

section
variable {G D A E : Type}

def instantiate (make : Rotation → D → A → G) (values : Nat → A) : Template G D → G
  | .fixed g => g
  | .rotation k payload slot => make k payload (values slot)

theorem requested_slot (k : Rotation) (slot : Nat) : nativeSlot k slot = slot := by
  cases k <;> rfl

def bindLoop (p : AppendEffects G E) (make : Rotation → D → A → G) (values : Nat → A)
    (live : List G) : List (Template G D) → Except E (List G)
  | [] => .ok live
  | next :: rest =>
    let g := match next with
      | .fixed g => g
      | .rotation k payload slot => make k payload (values (nativeSlot k slot))
    let result := push p g live
    result.1.bind fun _ => bindLoop p make values result.2 rest

def checkAll (p : AppendEffects G E) (live : List G) : List G → Except E Unit
  | [] => .ok ()
  | g :: gs => (admit p g live).bind fun _ => checkAll p (live ++ [g]) gs

-- A rejected append cannot expose a partially rebound circuit to the builder.
theorem rebound (p : AppendEffects G E) (make : Rotation → D → A → G) (values : Nat → A)
    (program : List (Template G D)) (live : List G)
    (prepare : List G → Except E Unit) (copy : G → Except E G) :
    let gates := program.map (instantiate make values)
    (bindLoop p make values live program).bind (build prepare copy) =
      (checkAll p live gates).bind fun _ => build prepare copy (live ++ gates) := by
  induction program generalizing live with
  | nil => simp [bindLoop, checkAll, Except.bind]
  | cons next rest ih =>
    have same : (match next with
      | .fixed g => g
      | .rotation k payload slot => make k payload (values (nativeSlot k slot))) =
        instantiate make values next := by cases next <;> simp [instantiate, requested_slot]
    simp only [List.map_cons, bindLoop, same, append_commits_once_or_preserves_prefix,
      expectedPush, checkAll]
    cases h : admit p (instantiate make values next) live with
    | error e => rfl
    | ok => simpa [Except.bind] using ih (live ++ [instantiate make values next])
end

abbrev Planes (A : Type) := List A × List A

def runBuilt {G E F A : Type} (snap : Except E (List G))
    (step : Planes A → G → Except E (Planes A)) (input : Planes A)
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    Except F (List (A × A)) :=
  RawPublication.sourcePublish snap
    (fun gates => CircuitOrderSpec.executeChecked step (nativeWalk gates) input)
    reserve width translate

theorem accepted_build_public_basis {G E F A : Type} (prepare : List G → Except E Unit)
    (copy : G → Except E G) (program : List G) (step : Planes A → G → Except E (Planes A))
    (input : Planes A) (reserve : Nat → Except E Unit) (width n i : Nat)
    (translate : E → F) (real imag : List A)
    (admitted : prepare program = .ok ()) (copied : ∀ g ∈ program, copy g = .ok g)
    (reference : CircuitOrderSpec.executeChecked step program input = .ok (real, imag))
    (materialize : reserve (2^n * width) = .ok ())
    (hre : real.length = 2^n) (him : imag.length = 2^n) (active : i < 2^n) :
    ∃ host, runBuilt (build prepare copy program) step input reserve width translate = .ok host ∧
      host.length = 2^n ∧ host[i]? = some (real[i]'(hre ▸ active), imag[i]'(him ▸ active)) := by
  unfold runBuilt
  exact RawPublication.published_shape_and_basis _ _ reserve translate program real imag width n i
    (built_keeps_owned_program prepare copy program admitted copied)
    (by simpa [nativeWalk] using reference) materialize hre him active

theorem failed_build_does_not_run {G E F A : Type} (prepare : List G → Except E Unit)
    (copy : G → Except E G) (live : List G) (step : Planes A → G → Except E (Planes A))
    (initial : Planes A) (reserve : Nat → Except E Unit) (width : Nat)
    (translate : E → F) (err : E) (failed : prepare live = .error err) :
    runBuilt (build prepare copy live) step initial reserve width translate = .error (translate err) := by
  unfold runBuilt
  rw [show build prepare copy live = .error err by simp [build, failed, Except.bind]]
  exact RawPublication.input_failure_skips_execution _ reserve width translate err

theorem first_copy_error_does_not_run {G E F A : Type} (prepare : List G → Except E Unit)
    (copy : G → Except E G) (before after : List G) (bad : G)
    (step : Planes A → G → Except E (Planes A)) (initial : Planes A)
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) (err : E)
    (ready : prepare (before ++ bad :: after) = .ok ())
    (prior : ∀ g ∈ before, copy g = .ok g) (failed : copy bad = .error err) :
    runBuilt (build prepare copy (before ++ bad :: after))
      step initial reserve width translate = .error (translate err) := by
  unfold runBuilt
  rw [show build prepare copy (before ++ bad :: after) = .error err by
    simp only [build, ready, Except.bind, HostSnapshot.source_snapshot_order]
    exact HostSnapshot.copies_fail_first copy before after id bad err failed prior]
  exact RawPublication.input_failure_skips_execution _ reserve width translate err

theorem first_run_error {G E F A : Type} (program before tail : List G) (bad : G)
    (owner : Except E (List G)) (step : Planes A → G → Except E (Planes A))
    (initial current : Planes A) (reserve : Nat → Except E Unit) (width : Nat)
    (translate : E → F) (err : E)
    (built : owner = .ok program) (order : program = before ++ bad :: tail)
    (prior : CircuitOrderSpec.executeChecked step before initial = .ok current)
    (failed : step current bad = .error err) :
    runBuilt owner step initial reserve width translate = .error (translate err) := by
  rw [built]
  unfold runBuilt
  apply RawPublication.kernel_failure_skips_materialization
  simpa [nativeWalk, order] using
    CircuitOrderSpec.checked_first_error step before tail bad initial current err prior failed

-- Accepted earlier snapshot, failed append and later successful append all
-- use the identical observed gate payloads; the independent reference is the
-- original program and its one-element append, not a second builder run.
theorem failed_append_then_public_retry {G E F A : Type} (p : AppendEffects G E)
    (prepare : List G → Except E Unit) (copy : G → Except E G)
    (live : List G) (bad next : G) (err : E)
    (step : Planes A → G → Except E (Planes A)) (initial : Planes A)
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (failed : admit p bad live = .error err) (passed : admit p next live = .ok ())
    (ready : prepare live = .ok ()) (laterReady : prepare (live ++ [next]) = .ok ())
    (copied : ∀ g ∈ live ++ [next], copy g = .ok g) :
    let saved := build prepare copy live
    let rejected := push p bad live
    let retried := push p next rejected.2
    Except.mapError translate rejected.1 = .error (translate err) ∧
    retried.1 = .ok () ∧
    runBuilt (build prepare copy rejected.2) step initial reserve width translate =
      runBuilt saved step initial reserve width translate ∧
    runBuilt saved step initial reserve width translate =
      RawPublication.sourcePublish (.ok live)
        (fun prior => CircuitOrderSpec.executeChecked step prior initial)
        reserve width translate ∧
    runBuilt (build prepare copy retried.2) step initial reserve width translate =
      RawPublication.sourcePublish (.ok (live ++ [next]))
        (fun next => CircuitOrderSpec.executeChecked step next initial)
        reserve width translate := by
  have oldCopies : ∀ g ∈ live, copy g = .ok g := fun g hg =>
    copied g (List.mem_append_left _ hg)
  simp [append_commits_once_or_preserves_prefix, expectedPush, failed, passed, runBuilt,
    built_keeps_owned_program _ _ _ ready oldCopies,
    built_keeps_owned_program _ _ _ laterReady copied, nativeWalk, Except.mapError]

-- State the first error directly against each independent reached input.
-- Conditioning on a model-level admit error alone could let both sides agree
-- on the wrong failure when an earlier and a later stage would both reject.
theorem first_append_error_preserves_prefix {G E : Type} (p : AppendEffects G E)
    (g : G) (live : List G) :
    (∀ e, p.validate g = .error e →
      push p g live = (.error e, live)) ∧
    (p.validate g = .ok () → ¬(live.length + 1 ≤ p.maxSize) →
      push p g live = (.error p.lengthError, live)) ∧
    (p.validate g = .ok () → live.length + 1 ≤ p.maxSize →
      ¬((live.length + 1) * p.gateBytes ≤ p.maxSize) →
      push p g live = (.error p.storageError, live)) ∧
    (∀ e, p.validate g = .ok () → live.length + 1 ≤ p.maxSize →
      (live.length + 1) * p.gateBytes ≤ p.maxSize →
      p.reserve 1 ((live.length + 1) * p.gateBytes) = .error e →
      push p g live = (.error e, live)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro e invalid
    simp [push, stages, walkPush, nativeStage, invalid, dropsOnInvalid]
  · intro valid count
    simp [push, stages, walkPush, nativeStage, valid, count]
  · intro valid count size
    simp [push, stages, walkPush, nativeStage, valid, count, size]
  · intro e valid count size allocated
    simp [push, stages, walkPush, nativeStage, valid, count, size, additional, allocated]

open Lean Elab Command in
run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for t in #[``append_commits_once_or_preserves_prefix, ``first_append_error_preserves_prefix,
      ``built_keeps_owned_program, ``requested_slot, ``rebound,
      ``accepted_build_public_basis, ``failed_build_does_not_run, ``first_copy_error_does_not_run,
      ``first_run_error, ``failed_append_then_public_retry] do
    let unexpected := (← Lean.collectAxioms t).filter fun name => !allowed.contains name
    unless unexpected.isEmpty do throwError "unexpected builder lifecycle axioms at {t}"
  logInfo "same builder prefix, immutable snapshot, ordered raw output and typed error checked"

end BuilderLifecycle
