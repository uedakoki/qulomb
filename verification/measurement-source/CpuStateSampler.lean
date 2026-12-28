
namespace CpuStateSampler

-- Only supported CPU requests with positive, already admitted shot counts.
-- CPU f32 here also fits the compact u32 limit; larger standard requests are separate.
inductive Route where
  | compact32 | standard64 | ideal (f64 : Bool)
  deriving DecidableEq

inductive Effect (Input : Type) where
  | compactSeed
  | compactRequest (input : Option Input)
  | probabilityRequest (input : Option Input)
  | multinomial
  | publish
  deriving DecidableEq

-- Invalid represents the translated native input error (metadata is carried unchanged).
-- Other represents only refusals outside the explicitly supported compact fallback.
inductive Refusal (E : Type) where
  | invalid (detail : E)
  | other (detail : E)
  deriving DecidableEq

def sourcePrefix (route : Route) (input : Option Input) : List (Effect Input) :=
  match route with
  | .compact32 => [.compactSeed, .compactRequest input]
  | .standard64 | .ideal _ => [.probabilityRequest input]

def sourcePublish (route : Route) : List (Effect Input) :=
  match route with
  | .standard64 => [.multinomial, .publish]
  | .compact32 | .ideal _ => [.publish]

def sourceRetry : Route → Bool
  | .compact32 | .standard64 => sourceStandardRetry
  | .ideal _ => sourceIdealRetry

def sourceForward (route : Route) (input : Input) : Option Input :=
  if (match route with
      | .compact32 | .standard64 => sourceStandardForward
      | .ideal _ => sourceIdealForward) then some input else none

/-
The port abstracts the real compact-count / probability PyO3 calls under their
audited source guards. The payload is the pair returned by QURI conversion:
the same circuit remains fixed, and only the initial-array field can be absent
on the rejected alternate. The callback uses that explicit request, not a
separately supplied assertion that it had the original amplitudes.
-/
def scope (route : Route) (prepared : Except (Refusal E) (Circuit × Input))
    (native : Circuit → Option Input → Except (Refusal E) Native)
    (finish : Native → Rows) : List (Effect Input) × Except (Refusal E) Rows :=
  match prepared with
  | .error err => ([], .error err)
  | .ok (circuit, input) =>
    let requested := sourceForward route input
    let attempts := sourcePrefix route requested
    match native circuit requested with
    | .ok raw => (attempts ++ sourcePublish route, .ok (finish raw))
    | .error (.invalid err) =>
      if sourceRetry route then
        let retry := attempts ++ sourcePrefix route none
        match native circuit none with
        | .ok raw => (retry ++ sourcePublish route, .ok (finish raw))
        | .error other => (retry, .error other)
      else (attempts, .error (.invalid err))
    | .error (.other err) => (attempts, .error (.other err))

theorem conversion_error_no_call
    (route : Route) (err : Refusal E)
    (native : Circuit → Option Input → Except (Refusal E) Native) (finish : Native → Rows) :
    scope route (.error err) native finish = ([], .error err) := rfl

-- The expected request and effects below do not use the source routing helpers.
theorem same_input_first_refusal (route : Route) (circuit : Circuit) (input : Input)
    (err : Refusal E) (native : Circuit → Option Input → Except (Refusal E) Native)
    (finish : Native → Rows) (first : native circuit (some input) = .error err) :
    scope route (.ok (circuit, input)) native finish =
      (match route with
       | .compact32 => [.compactSeed, .compactRequest (some input)]
       | .standard64 | .ideal _ => [.probabilityRequest (some input)], .error err) := by
  cases route <;> cases err <;>
    simp [scope, first, sourcePrefix, sourceForward, sourceStandardForward, sourceIdealForward,
      sourceRetry, sourceStandardRetry, sourceIdealRetry]

theorem same_input_success (route : Route) (circuit : Circuit) (input : Input)
    (native : Circuit → Option Input → Except (Refusal E) Native) (finish : Native → Rows)
    (raw : Native) (first : native circuit (some input) = .ok raw) :
    scope route (.ok (circuit, input)) native finish =
      (match route with
       | .compact32 => [.compactSeed, .compactRequest (some input), .publish]
       | .standard64 => [.probabilityRequest (some input), .multinomial, .publish]
       | .ideal _ => [.probabilityRequest (some input), .publish], .ok (finish raw)) := by
  cases route <;> simp [scope, first, sourcePrefix, sourceForward, sourceStandardForward, sourceIdealForward,
    sourcePublish]

-- Compose existing cast/admission with the exact request and original public refusal.
-- Precision-specific represented norm/finite tests and the native error conversion
-- remain explicit inputs, not substituted with ideal rounding or a different array.
def Route.precision : Route → InitialStateHandoff.Precision
  | .compact32 => .f32
  | .standard64 => .f64
  | .ideal wide => if wide then .f64 else .f32

theorem invalid_cast_input_no_retry (route : Route) (circuit : Circuit)
    (components : List (Raw × Raw)) (castComponent : Raw → Stored)
    (norm : List (Stored × Stored) → Bool) (finite : List (Stored × Stored) → Bool)
    (n : Nat) (stored : InitialStateHandoff.Precision) (detail : E)
    (native : Circuit → Option (List (Stored × Stored)) → Except (Refusal E) Native)
    (finish : Native → Rows)
    (bad : norm (InitialStateHandoff.sourceRoundtrip castComponent id components) = false)
    (checked : ∀ value, InitialStateHandoff.sourceAdmission n value.length
          (finite value) (norm value)
          (decide (InitialStateHandoff.sourcePrecision true route.precision stored =
            route.precision)) true ≠ .accepted →
        native circuit (some value) = .error (.invalid detail)) :
    let input := InitialStateHandoff.sourceRoundtrip castComponent id components
    scope route (.ok (circuit, input)) native finish =
      (match route with
       | .compact32 => [.compactSeed, .compactRequest (some input)]
       | .standard64 | .ideal _ => [.probabilityRequest (some input)], .error (.invalid detail)) := by
  let input := InitialStateHandoff.sourceRoundtrip castComponent id components
  have first : native circuit (some input) = .error (.invalid detail) := by
    apply checked
    intro admitted
    have gates := (InitialStateHandoff.quri_admission_iff route.precision stored n _ _ _ _).mp admitted
    have badInput : norm input = false := bad
    simp [badInput] at gates
  cases route <;> exact same_input_first_refusal _ circuit input (.invalid detail) native finish first


private def observedHostEffect : HostEffect → Effect Input
  | .multinomial => .multinomial
  | .publish => .publish

-- A shared edit to the implementation and the generic comparison cannot
-- change the sequence extracted from the actual probability→host-draw tail.
theorem host64_reached_success_order (circuit : Circuit) (input : Input)
    (native : Circuit → Option Input → Except (Refusal E) Native) (finish : Native → Rows)
    (raw : Native) (first : native circuit (some input) = .ok raw) :
    scope .standard64 (.ok (circuit, input)) native finish =
      ([.probabilityRequest (some input), .multinomial, .publish], .ok (finish raw)) ∧
    (scope .standard64 (.ok (circuit, input)) native finish).1 =
      .probabilityRequest (some input) :: sourceCpu64HostEffects.map observedHostEffect := by
  have reached : scope .standard64 (.ok (circuit, input)) native finish =
      ([.probabilityRequest (some input), .multinomial, .publish], .ok (finish raw)) :=
    same_input_success .standard64 circuit input native finish raw first
  exact ⟨reached, by rw [reached]; rfl⟩

-- Separate precision-indexed typed operations: an arbitrary f32/f64 cast
-- function and native port can differ, so the selection is observable to Lean.
def reachedState (route : Route) (circuit : Circuit) (components : List (Raw × Raw))
    (castComponent : InitialStateHandoff.Precision → Raw → Stored)
    (native : InitialStateHandoff.Precision → Circuit → Option (List (Stored × Stored)) →
      Except (Refusal E) Native) (finish : Native → Rows) :=
  let requested := route.precision
  let input := InitialStateHandoff.sourceRoundtrip (castComponent (sourceQuriCast requested))
    id components
  scope route (.ok (circuit, input)) (native requested) finish

-- This expected selection is indexed by the caller's standard/ideal precision,
-- not by either reached selector. Both the array cast and native port occur in
-- the required type, not merely an equality of a precision with itself.
theorem reached_cast_and_native_precision (circuit : Circuit) (components : List (Raw × Raw))
    (castComponent : InitialStateHandoff.Precision → Raw → Stored)
    (native : InitialStateHandoff.Precision → Circuit → Option (List (Stored × Stored)) →
      Except (Refusal E) Native) (finish : Native → Rows) (wide : Bool) :
    reachedState .compact32 circuit components castComponent native finish =
      scope .compact32 (.ok (circuit, InitialStateHandoff.sourceRoundtrip (castComponent .f32)
        id components)) (native .f32) finish ∧
    reachedState .standard64 circuit components castComponent native finish =
      scope .standard64 (.ok (circuit, InitialStateHandoff.sourceRoundtrip (castComponent .f64)
        id components)) (native .f64) finish ∧
    reachedState (.ideal wide) circuit components castComponent native finish =
      (let want := if wide then InitialStateHandoff.Precision.f64 else .f32
       scope (.ideal wide) (.ok (circuit, InitialStateHandoff.sourceRoundtrip (castComponent want)
         id components)) (native want) finish) := by
  cases wide <;> exact ⟨rfl, rfl, rfl⟩

theorem reached_precision_first_refusal (route : Route) (circuit : Circuit)
    (components : List (Raw × Raw)) (castComponent : InitialStateHandoff.Precision → Raw → Stored)
    (native : InitialStateHandoff.Precision → Circuit → Option (List (Stored × Stored)) →
      Except (Refusal E) Native) (finish : Native → Rows) (err : Refusal E) :
    let need := match route with
      | .compact32 | .ideal false => InitialStateHandoff.Precision.f32
      | .standard64 | .ideal true => .f64
    let input := InitialStateHandoff.sourceRoundtrip (castComponent need) id components
    native need circuit (some input) = .error err →
    reachedState route circuit components castComponent native finish =
      (match route with
       | .compact32 => [.compactSeed, .compactRequest (some input)]
       | .standard64 | .ideal _ => [.probabilityRequest (some input)], .error err) := by
  cases route with
  | compact32 => exact same_input_first_refusal _ _ _ _ _ _
  | standard64 => exact same_input_first_refusal _ _ _ _ _ _
  | ideal wide => cases wide <;> exact same_input_first_refusal _ _ _ _ _ _

open Lean in
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for target in #[``conversion_error_no_call, ``same_input_first_refusal,
      ``same_input_success, ``invalid_cast_input_no_retry, ``host64_reached_success_order,
      ``reached_cast_and_native_precision, ``reached_precision_first_refusal] do
    let names ← Lean.collectAxioms target
    unless names.all (fun name => allowed.contains name) do
      throwError "unapproved CPU sampler handoff axioms: {names.toList}"

end CpuStateSampler
