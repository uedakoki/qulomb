namespace GpuReturnReentry

abbrev Amplitudes (A : Type) := List (A × A)

-- Primitive device and host calls, not a whole empty-run identity premise.
structure ReplayPort (A C H Bytes E P : Type) where
  inputCheck : Amplitudes A → Except E Unit
  context : Except E C
  upload : C → List A → Except E H
  fence : C → H × H → Except E Unit
  read : C → H → Except E Bytes
  decode : Nat → Bytes → Except E (List A)
  backendCheck : List A × List A → Except E Unit
  reserve : Nat → Except E Unit
  tag : E → P
  -- On the admitted branch the QURI return check does not repair.
  ready : Amplitudes A → Except P Unit

def planes (r : ReplayPort A C H Bytes E P) (device : Backend) (v : Amplitudes A) :
    Except E (List A × List A) :=
  r.context.bind fun ctx =>
  (r.upload ctx (v.map Prod.fst)).bind fun re =>
  (r.upload ctx (v.map Prod.snd)).bind fun im =>
  (r.fence ctx (re, im)).bind fun _ =>
  (r.read ctx (if sourceImagFirst device then im else re)).bind fun rawRe =>
  (r.read ctx (if sourceImagFirst device then re else im)).bind fun rawIm =>
  (r.decode v.length rawRe).bind fun a =>
  (r.decode v.length rawIm).bind fun b =>
  (r.backendCheck (a, b)).map fun _ => (a, b)

def castPair (f : A → B) (z : A × A) : B × B := (f z.1, f z.2)

def emptyReplay (r : ReplayPort A C H Bytes E P) (device : Backend)
    (widen : A → B) (narrow : B → A) (old : Amplitudes A) : Except P (Amplitudes B) :=
  let entered := (old.map (castPair widen)).map (castPair narrow)
  (RawPublication.sourcePublish
    ((r.inputCheck entered).map fun _ => entered) (planes r device) r.reserve 8 r.tag).bind fun host =>
  (r.ready host).map fun _ => host.map (castPair widen)

private theorem entry_fields (widen : A → B) (narrow : B → A)
    (same : ∀ a, narrow (widen a) = a) (old : Amplitudes A) :
    (old.map (castPair widen)).map (castPair narrow) = old := by
  simpa only [List.map_map, Function.comp_def, castPair] using
    Reusable.empty_roundtrip_bits old widen narrow same

private theorem zip_planes (old : Amplitudes A) :
    HostStateNumbers.sourceAmp (old.map Prod.fst) (old.map Prod.snd) = old := by
  induction old with
  | nil => rfl
  | cons z zs ih =>
    rcases z with ⟨re, im⟩
    simp [HostStateNumbers.sourceAmp] at ih ⊢

-- These assumptions identify successful reads of each particular upload,
-- not the success or values of the whole empty execution.
theorem admitted_empty_replay (r : ReplayPort A C H Bytes E P) (device : Backend)
    (widen : A → B) (narrow : B → A) (old : Amplitudes A)
    (same : ∀ a, narrow (widen a) = a) (ctx : C) (re im : H) (rawRe rawIm : Bytes)
    (accepted : r.inputCheck old = .ok ()) (opened : r.context = .ok ctx)
    (sentRe : r.upload ctx (old.map Prod.fst) = .ok re)
    (sentIm : r.upload ctx (old.map Prod.snd) = .ok im)
    (synced : r.fence ctx (re, im) = .ok ())
    (receivedRe : r.read ctx re = .ok rawRe) (receivedIm : r.read ctx im = .ok rawIm)
    (copiedRe : r.decode old.length rawRe = .ok (old.map Prod.fst))
    (copiedIm : r.decode old.length rawIm = .ok (old.map Prod.snd))
    (backendOK : r.backendCheck (old.map Prod.fst, old.map Prod.snd) = .ok ())
    (buffer : r.reserve (old.length * 8) = .ok ()) (unrepaired : r.ready old = .ok ()) :
    emptyReplay r device widen narrow old = .ok (old.map (castPair widen)) := by
  have roles : sourceImagFirst device = false := by cases device <;> rfl
  simp [emptyReplay, entry_fields widen narrow same old, RawPublication.sourcePublish,
    accepted, planes, roles, opened, sentRe, sentIm, synced, receivedRe, receivedIm,
    copiedRe, copiedIm, backendOK, buffer, zip_planes, unrepaired, Except.bind, Except.map]

-- There is no assumption that a normally successful read/reserve will fail
-- as a consequence of the earlier input/backend refusal.
theorem first_refusal_keeps_original (r : ReplayPort A C H Bytes E P) (device : Backend)
    (widen : A → B) (narrow : B → A) (old : Amplitudes A)
    (same : ∀ a, narrow (widen a) = a) (ctx : C) (re im : H) (e : E)
    (prior : List (Nat × Amplitudes B)) (fresh : Nat) :
    let refused := (r.inputCheck old = .error e) ∨
      (r.inputCheck old = .ok () ∧ planes r device old = .error e)
    (refused →
      emptyReplay r device widen narrow old = .error (r.tag e) ∧
      RawPublication.publishedAfter prior fresh [emptyReplay r device widen narrow old] =
        prior) ∧
    (r.inputCheck old = .ok () → r.context = .ok ctx →
      r.upload ctx (old.map Prod.fst) = .ok re →
      r.upload ctx (old.map Prod.snd) = .ok im → r.fence ctx (re, im) = .error e →
      emptyReplay r device widen narrow old = .error (r.tag e)) := by
  have fail (h : r.inputCheck old = .error e ∨
      r.inputCheck old = .ok () ∧ planes r device old = .error e) :
      emptyReplay r device widen narrow old = .error (r.tag e) := by
    rcases h with bad | ⟨ok, bad⟩
    · simp [emptyReplay, entry_fields widen narrow same old, RawPublication.sourcePublish,
        bad, Except.bind, Except.map]
    · simp [emptyReplay, entry_fields widen narrow same old, RawPublication.sourcePublish,
        ok, bad, Except.bind, Except.map]
  exact ⟨fun bad => ⟨fail bad, by simp [fail bad, RawPublication.publishedAfter,
    RawPublication.successAt]⟩, fun ok opened sentRe sentIm stopped => fail (.inr ⟨ok, by
      simp [planes, opened, sentRe, sentIm, stopped, Except.bind]⟩)⟩

-- Both actual selected host arms use a checked read on each retained handle.
-- Start from that local call's error, not from a pre-assumed planes result.
theorem read_refusals (r : ReplayPort A C H Bytes E P) (device : Backend)
    (widen : A → B) (narrow : B → A) (old : Amplitudes A)
    (same : ∀ a, narrow (widen a) = a) (ctx : C) (re im : H)
    (prior : List (Nat × Amplitudes B)) (fresh : Nat)
    (accepted : r.inputCheck old = .ok ()) (opened : r.context = .ok ctx)
    (sentRe : r.upload ctx (old.map Prod.fst) = .ok re)
    (sentIm : r.upload ctx (old.map Prod.snd) = .ok im)
    (synced : r.fence ctx (re, im) = .ok ()) :
    let result := emptyReplay r device widen narrow old
    let refuses := fun e =>
      result = .error (r.tag e) ∧ RawPublication.publishedAfter prior fresh [result] = prior
    (∀ e, r.read ctx re = .error e → refuses e) ∧
    (∀ rawRe e, r.read ctx re = .ok rawRe → r.read ctx im = .error e → refuses e) := by
  have roles : sourceImagFirst device = false := by cases device <;> rfl
  have stopped (e : E) (bad : planes r device old = .error e) :=
    (first_refusal_keeps_original r device widen narrow old same ctx re im e prior fresh).1
      (.inr ⟨accepted, bad⟩)
  constructor
  · intro e first
    exact stopped e (by simp [planes, roles, opened, sentRe, sentIm, synced, first, Except.bind])
  · intro rawRe e first second
    exact stopped e (by
      simp [planes, roles, opened, sentRe, sentIm, synced, first, second, Except.bind])

theorem output_refusal (r : ReplayPort A C H Bytes E P) (device : Backend)
    (widen : A → B) (narrow : B → A) (old : Amplitudes A)
    (same : ∀ a, narrow (widen a) = a) (re im : List A) (e : E) (q : P)
    (accepted : r.inputCheck old = .ok ()) (observed : planes r device old = .ok (re, im)) :
    (r.reserve (re.length * 8) = .error e →
      emptyReplay r device widen narrow old = .error (r.tag e)) ∧
    (r.reserve (re.length * 8) = .ok () →
      r.ready (HostStateNumbers.sourceAmp re im) = .error q →
      emptyReplay r device widen narrow old = .error q) := by
  constructor
  · intro stopped
    simp [emptyReplay, entry_fields widen narrow same old, RawPublication.sourcePublish,
      accepted, observed, stopped, Except.bind, Except.map]
  · intro reserved stopped
    simp [emptyReplay, entry_fields widen narrow same old, RawPublication.sourcePublish,
      accepted, observed, reserved, stopped, Except.bind, Except.map]

-- An exact dyadic two-qubit witness. The recorded transfers here are lists,
-- not drivers; the real and imaginary rows differ but have total mass one.
-- Integer component tokens represent their value divided by two.
private def fixture : Amplitudes Int := [(1,1),(-1,1),(0,0),(0,0)]

private def recorded : ReplayPort A Unit (List A) (List A) Nat Nat where
  inputCheck := fun _ => .ok ()
  context := .ok ()
  upload := fun _ values => .ok values
  fence := fun _ _ => .ok ()
  read := fun _ handle => .ok handle
  decode := fun _ bytes => .ok bytes
  backendCheck := fun _ => .ok ()
  reserve := fun _ => .ok ()
  tag := id
  ready := fun _ => .ok ()

-- Consume the general theorem for arbitrary ordered amplitudes, not only the fixture.
example (device : Backend) (old : Amplitudes A) :
    emptyReplay recorded device id id old = .ok (old.map (castPair id)) :=
  admitted_empty_replay recorded device id id old (fun _ => rfl) ()
    (old.map Prod.fst) (old.map Prod.snd) (old.map Prod.fst) (old.map Prod.snd)
    rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl

example : (fixture.map fun z => z.1*z.1 + z.2*z.2).sum = 4 := by decide
example :
    emptyReplay recorded .metal id id fixture = .ok fixture ∧
    emptyReplay recorded .cuda id id fixture = .ok fixture := by
  constructor <;> rfl

open Lean Elab Command in
run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for target in #[``admitted_empty_replay, ``first_refusal_keeps_original,
      ``read_refusals, ``output_refusal] do
    let unexpected := (← Lean.collectAxioms target).filter fun a => !allowed.contains a
    unless unexpected.isEmpty do throwError "unexpected GPU QURI empty replay axiom at {target}"
  logInfo "CUDA/Metal f32 QURI empty replay: ordered returned planes and original typed refusal"

end GpuReturnReentry
