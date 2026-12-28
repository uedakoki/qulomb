/- A successful prepared state owns its input host reference, backend
   state and accounting. The generation is a fresh logical label of the
   attempted construction, not a pointer or a driver allocation address. -/
namespace PreparedHandoff
open PreparedHandoffSource

structure Owner (H B A : Type) where
  generation : Nat
  host : Option H
  backing : Option (Device × B)
  accounting : A
  initialReadback : Nat × Nat

def issue (generation : Nat) (kind : Device) (host : H) (state : B) (accounting : A) : Owner H B A :=
  let (h, b, a) := stored kind host state accounting
  ⟨generation, h, b, a, sourceInitialReadback⟩

theorem source_live_fields (g : Nat) (kind : Device) (h : H) (b : B) (a : A) :
    let issued := issue g kind h b a
    issued.generation = g ∧ issued.host = some h ∧ issued.backing = some (kind,b) ∧
      issued.accounting = a ∧ issued.initialReadback = (0,0) := by
  cases kind <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩

-- Project the exact Rust .map(NativePreparedState::new). Boxing only
-- receives a successful moved payload; it is not equivalent to issuing
-- another owner with the same amplitudes.
def nativeReturn (raw : Except C P) (pyError : C → N) (box : P → Except N Nat) :=
  HostStateNumbers.sourcePyO3Return box ((raw.map sourceNativeMember).mapError pyError)

-- 'translate' models the admitted native exceptions in the actual catch.
-- The input conversion and Python _PreparedState construction are
-- outside that try, and their errors do not pass through this translator.
def prepare (input : Except E Unit) (raw : Except C P) (pyError : C → N)
    (box : P → Except N Nat) (translate : N → E) (wrap : Nat → Except E Unit) :
    Except E Nat := do
  input
  let native ← (nativeReturn raw pyError box).2.mapError translate
  wrap native
  pure (sourceWrapperMember native)

open PreparedOwnership

structure Setup (E : Type) where
  slot : Slot
  actions : List Action
  result : Except E Nat

-- An observable cached owner is not the direct return value of _prepare_for
-- (which returns None). On a miss the existing Python release detaches both
-- slots first; no cache is populated by a failing preparation.
def installMiss (s : PreparedOwnership.Slot) (key : Nat) (close : Except E Unit)
    (step : Unit → Except E Nat) : Setup E :=
  let result := (if s.handle.isSome then close else .ok ()).bind step
  let (slot, actions) := acquire s key close.isOk result.toOption
  ⟨slot, actions, result⟩

private theorem commit_result (s : PreparedOwnership.Slot) (key : Nat) (close : Except E Unit)
    (step : Unit → Except E Nat)
    (miss : PreparedOwnership.sourceHit s.key s.handle.isSome key = false) :
    let actual := installMiss s key close step
    actual = ⟨(match actual.result with
      | .ok native => ⟨some key, some native⟩
      | .error _ => ⟨none, none⟩),
      closeActions s.handle ++
        (if (if s.handle.isSome then close else .ok ()).isOk then [.prepare key] else []),
      actual.result⟩ := by
  cases s with
  | mk prior cached =>
    cases cached <;> simp only [Option.isSome] at miss <;> cases close <;> cases hs : step () <;>
      simp [installMiss, PreparedOwnership.acquire, miss, PreparedOwnership.detach,
        PreparedOwnership.sourceDetach, Except.bind, hs, Except.toOption, Except.isOk, Except.toBool]

theorem stage_errors (input : Except E Unit) (raw : Except C P)
    (pyError : C → N) (box : P → Except N Nat) (translate : N → E)
    (wrap : Nat → Except E Unit) :
    (∀ e, input = .error e → prepare input raw pyError box translate wrap = .error e) ∧
    (∀ e, input = .ok () → raw = .error e →
      nativeReturn raw pyError box = (none, .error (pyError e)) ∧
      prepare input raw pyError box translate wrap = .error (translate (pyError e))) ∧
    (∀ p e, input = .ok () → raw = .ok p → box (sourceNativeMember p) = .error e →
      nativeReturn raw pyError box = (some (sourceNativeMember p), .error e) ∧
      prepare input raw pyError box translate wrap = .error (translate e)) ∧
    (∀ p handle e, input = .ok () → raw = .ok p → box (sourceNativeMember p) = .ok handle →
      wrap handle = .error e → prepare input raw pyError box translate wrap = .error e) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro e h
    simp [prepare, h, Bind.bind, Except.bind]
  · intro e inOK failed
    simp [nativeReturn, HostStateNumbers.sourcePyO3Return, prepare, inOK, failed,
      Bind.bind, Except.bind, Except.map, Except.mapError]
  · intro p e inOK ready failBox
    simp [nativeReturn, HostStateNumbers.sourcePyO3Return, prepare, inOK, ready,
      Bind.bind, Except.bind, Except.map, Except.mapError, failBox]
  · intro p handle e inOK ready boxed failed
    simp [nativeReturn, HostStateNumbers.sourcePyO3Return, prepare, inOK, ready,
      Bind.bind, Except.bind, Except.map, Except.mapError, boxed, failed]

theorem failed_miss_no_cache (s : PreparedOwnership.Slot) (key : Nat) (close : Except E Unit)
    (step : Unit → Except E Nat) (failure : E)
    (miss : PreparedOwnership.sourceHit s.key s.handle.isSome key = false)
    (failed : (installMiss s key close step).result = .error failure) :
    installMiss s key close step = ⟨{},
      closeActions s.handle ++
        (if (if s.handle.isSome then close else .ok ()).isOk then [.prepare key] else []),
      .error failure⟩ := by
  have committed := commit_result s key close step miss
  dsimp only at committed
  rw [failed] at committed
  exact committed

theorem no_install_after_stage_error (s : PreparedOwnership.Slot) (key : Nat)
    (close input : Except E Unit) (raw : Except C P) (pyError : C → N) (box : P → Except N Nat)
    (translate : N → E) (wrap : Nat → Except E Unit)
    (miss : PreparedOwnership.sourceHit s.key s.handle.isSome key = false)
    (released : (if s.handle.isSome then close else .ok ()) = .ok ()) :
    let rejected := fun e => Setup.mk {} (closeActions s.handle ++ [.prepare key]) (.error e)
    let request := fun _ : Unit => prepare input raw pyError box translate wrap
    let actual := installMiss s key close request
    (∀ e, input = .error e → actual = rejected e) ∧
    (∀ e, input = .ok () → raw = .error e → actual = rejected (translate (pyError e))) ∧
    (∀ p e, input = .ok () → raw = .ok p → box (sourceNativeMember p) = .error e →
      actual = rejected (translate e)) ∧
    (∀ p n e, input = .ok () → raw = .ok p → box (sourceNativeMember p) = .ok n →
      wrap n = .error e → actual = rejected e) := by
  dsimp only
  obtain ⟨invalid, core, boxed, wrapped⟩ := stage_errors input raw pyError box translate wrap
  have refuse (e : E) (failed : prepare input raw pyError box translate wrap = .error e) :
      installMiss s key close (fun _ => prepare input raw pyError box translate wrap) =
        ⟨{}, closeActions s.handle ++ [.prepare key], .error e⟩ := by
    rw [failed_miss_no_cache s key close _ e miss (by simp [installMiss, released, Except.bind, failed])]
    rw [released]
    rfl
  exact ⟨fun e h => refuse e (invalid e h),
    fun e h bad => refuse _ (core e h bad).2,
    fun p e h ready bad => refuse _ (boxed p e h ready bad).2,
    fun p n e h ready made bad => refuse _ (wrapped p n e h ready made bad)⟩

-- The trusted FFI/allocator contract relates a successful native object
-- to the exact value moved into boxing. The wrapper and cache must consume
-- that same object. Values/metadata alone do not determine its identity.
theorem successful_miss_same_owner (s : PreparedOwnership.Slot) (key : Nat)
    (close : Except E Unit) (input : Except E Unit) (pyError : C → N) (translate : N → E)
    (box : Owner H B A → Except N Nat) (wrap : Nat → Except E Unit)
    (ownedBy : Nat → Option (Owner H B A)) (g : Nat) (kind : Device)
    (host : H) (backing : B) (accounting : A) (native : Nat)
    (miss : PreparedOwnership.sourceHit s.key s.handle.isSome key = false)
    (released : (if s.handle.isSome then close else .ok ()) = .ok ()) (inputOK : input = .ok ())
    (boxOK : box (issue g kind host backing accounting) = .ok native) (wrapOK : wrap native = .ok ())
    (allocator : ∀ p n, box p = .ok n → ownedBy n = some p ∧ s.handle ≠ some n) :
    let built : Except C (Owner H B A) := .ok (issue g kind host backing accounting)
    let step := fun _ : Unit => prepare input built pyError box translate wrap
    let actual := installMiss s key close step
    actual = ⟨⟨some key, some native⟩, closeActions s.handle ++ [.prepare key], .ok native⟩ ∧
    ownedBy native = some (issue g kind host backing accounting) ∧
    s.handle ≠ some native := by
  dsimp only
  have preview : prepare input (.ok (issue g kind host backing accounting))
      pyError box translate wrap = .ok native := by
    simp [prepare, nativeReturn, HostStateNumbers.sourcePyO3Return, inputOK,
      Bind.bind, Except.bind, Except.map, Except.mapError, sourceNativeMember,
      boxOK, wrapOK, Pure.pure, Except.pure, sourceWrapperMember]
  have delivered : (installMiss s key close (fun _ => prepare input
      (.ok (issue g kind host backing accounting)) pyError box translate wrap)).result = .ok native := by
    simp [installMiss, released, Except.bind, preview]
  have committed := commit_result s key close (fun _ => prepare input
    (.ok (issue g kind host backing accounting)) pyError box translate wrap) miss
  dsimp only at committed
  rw [delivered] at committed
  refine ⟨?_, allocator _ _ boxOK⟩
  rw [committed, released]
  rfl

theorem failed_close_skips_preparation (prior old key : Nat) (failure : E)
    (different : key ≠ prior) (prepareNext : Unit → Except E Nat) :
    installMiss ⟨some prior, some old⟩ key (.error failure) prepareNext =
      ⟨{}, [.close old], .error failure⟩ := by
  have miss : sourceHit (some prior) true key = false := by simp [sourceHit, Ne.symm different]
  exact failed_miss_no_cache _ _ _ _ failure miss rfl

-- An outside-try wrapper error leaves no cache even after a native object
-- was boxed. The retry represents a new construction, not a revival of
-- that failed object. The two successful boxing receipts are historical;
-- this theorem does not require the first CPython object to remain alive.
theorem retry_after_wrapper_error (before : PreparedOwnership.Slot) (key g : Nat)
    (kind : Device) (host : H) (backing : B) (accounting : A)
    (pyError : C → N) (translate : N → E) (box : Owner H B A → Except N Nat)
    (wrap : Nat → Except E Unit) (receipts : Nat → Option (Owner H B A))
    (first second : Nat) (failure : E)
    (miss : PreparedOwnership.sourceHit before.key before.handle.isSome key = false)
    (boxFirst : box (issue g kind host backing accounting) = .ok first)
    (boxSecond : box (issue (g+1) kind host backing accounting) = .ok second)
    (wrapFails : wrap first = .error failure) (wrapSucceeds : wrap second = .ok ())
    (allocator : ∀ p n, box p = .ok n → receipts n = some p) :
    let entry := fun gen => fun _ : Unit =>
      prepare (.ok ()) (.ok (issue gen kind host backing accounting)) pyError box translate wrap
    let failed := installMiss before key (.ok ()) (entry g)
    let next := installMiss failed.slot key (.ok ()) (entry (g+1))
    failed = ⟨{}, closeActions before.handle ++ [.prepare key], .error failure⟩ ∧
      next = ⟨⟨some key, some second⟩, [.prepare key], .ok second⟩ ∧ second ≠ first ∧
      receipts second = some (issue (g+1) kind host backing accounting) := by
  dsimp only
  have caught := (stage_errors (.ok ()) (.ok (issue g kind host backing accounting))
    pyError box translate wrap).2.2.2 _ _ _ rfl rfl boxFirst wrapFails
  have old := failed_miss_no_cache before key (.ok ())
    (fun _ => prepare (.ok ()) (.ok (issue g kind host backing accounting)) pyError box translate wrap)
    failure miss (by simp [installMiss, Except.bind, caught])
  simp only [ite_self, Except.isOk, Except.toBool, ↓reduceIte] at old
  rw [old]
  have delivered := successful_miss_same_owner ⟨none, none⟩ key (.ok ()) (.ok ()) pyError translate
    box wrap receipts (g+1) kind host backing accounting second rfl rfl rfl boxSecond wrapSucceeds
    (fun p n h => ⟨allocator p n h, by simp⟩)
  dsimp only at delivered
  have distinct : second ≠ first := by
    intro equal
    have same := (allocator _ _ boxFirst).symm.trans (equal ▸ (allocator _ _ boxSecond))
    have epoch := congrArg (fun (value : Option (Owner H B A)) =>
      value.map Owner.generation) same
    simp [issue] at epoch
  exact ⟨rfl, delivered.1, distinct, delivered.2.1⟩

-- Consume real cache-handle and historical owner identity, not merely
-- the existence of a new prepared value or equality of its amplitudes.
example (before : PreparedOwnership.Slot) (key g : Nat) (kind : Device)
    (host : H) (backing : B) (accounting : A)
    (err : C → N) (publicErr : N → E) (box : Owner H B A → Except N Nat)
    (wrap : Nat → Except E Unit) (receipts : Nat → Option (Owner H B A)) (first retry : Nat)
    (failure : E) (miss : PreparedOwnership.sourceHit before.key before.handle.isSome key = false)
    (one : box (issue g kind host backing accounting) = .ok first)
    (two : box (issue (g+1) kind host backing accounting) = .ok retry)
    (oneFails : wrap first = .error failure) (twoSucceeds : wrap retry = .ok ())
    (allocation : ∀ p n, box p = .ok n → receipts n = some p) :
    let entry := fun gen => fun _ : Unit =>
      prepare (.ok ()) (.ok (issue gen kind host backing accounting)) err box publicErr wrap
    let failed := installMiss before key (.ok ()) (entry g)
    let accepted := installMiss failed.slot key (.ok ()) (entry (g+1))
    failed.slot.handle = none ∧ accepted.slot.handle = some retry ∧
      (receipts retry).map Owner.generation = some (g+1) ∧ retry ≠ first := by
  dsimp only
  have checked := retry_after_wrapper_error before key g kind host backing accounting err publicErr
    box wrap receipts first retry failure miss one two oneFails twoSucceeds allocation
  dsimp only at checked
  rw [checked.2.1, checked.1, checked.2.2.2]
  exact ⟨rfl, rfl, rfl, checked.2.2.1⟩

open PreparedAccounting (Counters)

-- Scope starts after admission and successful construction, with exclusive,
-- sequential use. CPU buffers are opaque here. For a GPU, client denotes
-- the retained client (CUDA: context.client()), never a device ordinal.
def expectedDevice : Route → Device
  | .cpu32 | .cpu64 => .cpu
  | .metal32 => .metal
  | .cuda32 => .cuda

abbrev Registry := Nat → Option (Owner Nat Buffers Counters)
abbrev Barrier := Device → Target → Sync
abbrev Reply := Except Failure Unit

-- The external operation supplies the actual return or a caught unwind.
-- Runtime tokens identify the PyErr produced for THIS failure. Normal
-- error construction, metadata, ABI, drop and suppression are assumed.
structure Release where
  events : List Event
  ledger : PreparedAccounting.Owner
  reply : Reply

def disposeAt (owners : Registry) (barrier : Barrier) (runtime : Nat)
    (handle : Nat) : Option Release := do
  let owner ← owners handle
  let (device, buffers) ← owner.backing
  let host ← owner.host
  let (events, core) := sourceDispose handle owner.generation host device buffers barrier
  let ledger := PreparedAccounting.dispose ⟨true, true, owner.accounting⟩ core.isOk
  let reply := (core.mapError (sourceNative runtime)).mapError sourceTranslate
  return ⟨events, ledger.1, reply⟩

-- Independent obligation: relinquish exactly this generation, with no
-- transfer or extra charge. Only the two device planes require a barrier.
def required (route : Route) (handle g host : Nat) (b : Buffers) (c : Counters)
    (barrier : Barrier) (runtime : Nat) : Release :=
  let d := expectedDevice route
  let target := (b.client, b.real, b.imag)
  let work := match route with
    | .cpu32 | .cpu64 => []
    | .metal32 | .cuda32 => [Event.sync d target (barrier d target)]
  let result : Reply := match work with
    | [] | [.sync _ _ .ok] => .ok ()
    | _ => .error (.execution "backend_execution_failed" "runtime"
        "backend execution failed" runtime)
  ⟨[.take handle g, .dropHost host] ++ work ++ [.dropBackend d b], ⟨false, false, c⟩, result⟩

theorem exact_disposal (owners : Registry) (route : Route) (handle g host : Nat)
    (b : Buffers) (c : Counters) (barrier : Barrier) (runtime : Nat)
    (receipt : owners handle = some (issue g (selected route) host b c)) (out : Release) :
    disposeAt owners barrier runtime handle = some out ↔
      out = required route handle g host b c barrier runtime := by
  have same : disposeAt owners barrier runtime handle =
      some (required route handle g host b c barrier runtime) := by
    unfold disposeAt
    rw [receipt]
    cases route <;> simp [issue, stored, expectedDevice, sourceTarget, required,
      PreparedAccounting.dispose, selected, sourceDispose] <;> try rfl
    · cases (barrier .metal (b.client, b.real, b.imag)) <;> rfl
    · cases (barrier .cuda (b.client, b.real, b.imag)) <;> rfl
  rw [same, Option.some.injEq, eq_comm]

-- A request here has already passed preflight. Replacement additionally
-- requires a miss. Zero continues into circuit conversion, not directly
-- into a successful estimate. A wrapper failure is outside the borrow.
inductive Exit where
  | close | normal | exceptional (body : Failure)
  | replace | zero | borrowed (primary : Failure)

def releaseActions (why : Exit) (s : Slot) : Bool × Slot × List Action :=
  match why with
  | .close | .normal | .exceptional _ => stop false s
  | .borrowed _ => (false, finish false s)
  | .replace | .zero =>
    let (empty, handle) := detach s
    (false, empty, closeActions handle)

def propagate (why : Exit) (s : Slot) (cleanup : Reply) : Reply :=
  match why with
  | .normal => contextExit (.ok ()) cleanup
  | .exceptional e => contextExit (.error e) cleanup
  | .borrowed e => (finishBorrowed (.error e) cleanup s).2.2
  | _ => cleanup

structure Observation where
  closed : Bool
  slot : Slot
  release : Release
  answer : Reply

def observe (why : Exit) (s : Slot) (owners : Registry) (barrier : Barrier)
    (runtime : Nat) : Option Observation := do
  let (closed, after, actions) := releaseActions why s
  let [.close handle] := actions | none
  let release ← disposeAt owners barrier runtime handle
  return ⟨closed, after, release, propagate why s release.reply⟩

def contract (why : Exit) (r : Release) : Observation :=
  let closed := match why with
    | .close | .normal | .exceptional _ => true
    | _ => false
  let answer := match why with
    | .exceptional e | .borrowed e => .error e
    | _ => r.reply
  ⟨closed, ⟨none, none⟩, r, answer⟩

theorem public_release (why : Exit) (key handle g host : Nat) (route : Route)
    (b : Buffers) (c : Counters) (owners : Registry) (barrier : Barrier) (runtime : Nat)
    (receipt : owners handle = some (issue g (selected route) host b c)) :
    observe why ⟨some key, some handle⟩ owners barrier runtime =
      some (contract why (required route handle g host b c barrier runtime)) := by
  have actual := (exact_disposal owners route handle g host b c barrier runtime receipt _).2 rfl
  cases why <;> simp [observe, releaseActions, stop, sourceStop, failed_execution_detaches,
    detach, sourceDetach, closeActions, actual, propagate, contract, contextExit,
    failed_borrow_keeps_primary]

def guarded (closed : Bool) (next : Unit → Except Failure V) : Except Failure V :=
  if closed then .error sourceClosed else next ()

-- Test both public entry points before any input inspection. A second
-- estimator close has no action; even an independently retained native
-- alias sees a disposed ledger, including on the failed-sync path.
theorem terminal (owners : Registry) (route : Route) (key handle g host : Nat)
    (b : Buffers) (c : Counters) (barrier : Barrier) (runtime : Nat)
    (receipt : owners handle = some (issue g (selected route) host b c))
    (next : Unit → Except Failure V) (body : Failure) :
    let run := fun why => observe why ⟨some key, some handle⟩ owners barrier runtime
    let r := required route handle g host b c barrier runtime
    run .close = some ⟨true, {}, r, r.reply⟩ ∧
    run .normal = some ⟨true, {}, r, r.reply⟩ ∧
    run (.exceptional body) = some ⟨true, {}, r, .error body⟩ ∧
    (∀ ended, run .close = some ended →
      stop ended.closed ended.slot = (true, {}, []) ∧
      guarded ended.closed next = .error (.closed "invalid_input" "invalid") ∧
      guarded ended.closed (fun _ => .ok ()) = .error (.closed "invalid_input" "invalid") ∧
      PreparedAccounting.dispose ended.release.ledger false = (ended.release.ledger, true)) := by
  have run := fun why => public_release why key handle g host route b c owners barrier runtime receipt
  refine ⟨run .close, run .normal, run (.exceptional body), ?_⟩
  intro ended observed
  rw [Option.some.inj (observed.symm.trans (run .close))]
  exact ⟨rfl, rfl, rfl, (PreparedAccounting.dispose_closes_even_on_failure
    ⟨true, true, c⟩ (required route handle g host b c barrier runtime).reply.isOk false).2.2⟩

-- A continuation runs only after release. In particular, no premise on
-- circuit conversion, a candidate owner or a reduction is needed on failure.
def zeroAfter (released : Reply) (convert wrap : Unit → Reply) : Except Failure (Rat × Rat) :=
  released.bind fun _ => (convert ()).bind fun _ => (wrap ()).map fun _ => (0,0)

-- Record entry into the borrowed callback, not a physical transfer.
def Setup.evaluate (setup : Setup Failure) (evaluate : Nat → Except Failure V) :
    Option Nat × Except Failure V :=
  match setup.result with
  | .error e => (none, .error e)
  | .ok handle => (some handle, evaluate handle)

theorem continuations (key other handle : Nat) (miss : other ≠ key) (r : Release)
    (build : Unit → Except Failure Nat) (evaluate : Nat → Except Failure V)
    (convert wrap : Unit → Reply)
    (owners : Registry) (barrier : Barrier) (runtime : Nat)
    (released : disposeAt owners barrier runtime handle = some r) :
    let live : Slot := ⟨some key, some handle⟩
    observe .replace live owners barrier runtime = some (contract .replace r) ∧
    observe .zero live owners barrier runtime = some (contract .zero r) ∧
    ∀ after zero, observe .replace live owners barrier runtime = some after →
      observe .zero live owners barrier runtime = some zero →
    let setup := installMiss live other after.answer build
    (∀ e, r.reply = .error e →
      setup = ⟨{}, [.close handle], .error e⟩ ∧
      setup.evaluate evaluate = (none, .error e) ∧
      zeroAfter zero.answer convert wrap = .error e) ∧
    (r.reply = .ok () →
      setup.actions = [.close handle, .prepare other] ∧ setup.result = build () ∧
      (∀ fresh, setup.result = .ok fresh →
        let evaluated := setup.evaluate evaluate
        evaluated = (some fresh, evaluate fresh) ∧
        guarded after.closed (fun _ => evaluated.2) = evaluate fresh) ∧
      zeroAfter zero.answer convert wrap = ((convert ()).bind wrap).map (fun _ => (0,0))) := by
  intro live
  have observed (why : Exit) (kind : why = .replace ∨ why = .zero) :
      observe why live owners barrier runtime = some (contract why r) := by
    rcases kind with rfl | rfl <;>
      simp [live, observe, releaseActions, detach, sourceDetach, closeActions, released,
        propagate, contract]
  have rep := observed .replace (.inl rfl)
  have zero := observed .zero (.inr rfl)
  refine ⟨rep, zero, ?_⟩
  intro after empty ha he
  rw [Option.some.inj (ha.symm.trans rep), Option.some.inj (he.symm.trans zero)]
  dsimp only [contract, live]
  constructor
  · intro e h
    rw [h]
    exact ⟨failed_close_skips_preparation key handle other e miss build,
      rfl, rfl⟩
  · intro h
    rw [h]
    refine ⟨?_, rfl, ?_, ?_⟩
    · simp [installMiss, acquire, sourceHit, Ne.symm miss, detach, sourceDetach, closeActions,
        Except.isOk, Except.toBool]
    · intro fresh built
      unfold Setup.evaluate
      rw [built]
      exact ⟨rfl, rfl⟩
    · cases hc : convert () <;> simp [zeroAfter, Except.bind, hc, Except.map]

-- Successful boxing is a historical receipt, not a claim about pointer
-- reuse. Replay the actual preparation pipeline from the resulting slot.
-- No success of the *skipped* preparation is assumed.
theorem issued_restart (key retryKey g host nextHost old fresh : Nat) (route : Route)
    (b next : Buffers) (c initial : Counters) (owners : Registry)
    (box : Owner Nat Buffers Counters → Except N Nat) (wrap : Nat → Reply)
    (py : C → N) (translate : N → Failure) (barrier : Barrier) (runtime : Nat)
    (firstBox : box (issue g (selected route) host b c) = .ok old)
    (firstWrap : wrap old = .ok ()) (evaluate : Nat → Except Failure V)
    (allocator : ∀ p n, box p = .ok n → owners n = some p) :
    let entry := fun gen h buffers counts => fun _ : Unit =>
      prepare (.ok ()) (.ok (issue gen (selected route) h buffers counts)) py box translate wrap
    let first := installMiss ⟨none, none⟩ key (.ok ()) (entry g host b c)
    let r := required route old g host b c barrier runtime
    first = ⟨⟨some key, some old⟩, [.prepare key], .ok old⟩ ∧
    (∀ why, observe why first.slot owners barrier runtime = some (contract why r)) ∧
    (∀ why after, observe why first.slot owners barrier runtime = some after →
      after.closed = false → ∀ failure, after.answer = .error failure →
      box (issue (g+1) (selected route) nextHost next initial) = .ok fresh →
      wrap fresh = .ok () →
      let retried := installMiss after.slot retryKey after.release.reply
        (entry (g+1) nextHost next initial)
      let evaluated := retried.evaluate evaluate
      retried = ⟨⟨some retryKey, some fresh⟩, [.prepare retryKey], .ok fresh⟩ ∧
      (after.answer, guarded after.closed (fun _ => evaluated.2)) =
        (.error failure, evaluate fresh) ∧ evaluated.1 = some fresh ∧
      fresh ≠ old ∧ owners fresh = some (issue (g+1) (selected route) nextHost next initial)) := by
  dsimp only
  have alloc : ∀ p n, box p = .ok n → owners n = some p ∧ (none : Option Nat) ≠ some n :=
    fun p n h => ⟨allocator p n h, by simp⟩
  have first := successful_miss_same_owner ⟨none, none⟩ key (.ok ()) (.ok ()) py translate
    box wrap owners g (selected route) host b c old rfl rfl rfl firstBox firstWrap alloc
  dsimp only at first
  rw [first.1]
  have actual := fun why => public_release why key old g host route b c owners barrier runtime first.2.1
  refine ⟨rfl, actual, ?_⟩
  intro why after observed opened failure failed secondBox secondWrap
  have same := Option.some.inj (observed.symm.trans (actual why))
  have empty : after.slot = ⟨none, none⟩ := by rw [same]; rfl
  rw [empty]
  have second := successful_miss_same_owner ⟨none, none⟩ retryKey after.release.reply (.ok ())
    py translate box wrap owners (g+1) (selected route) nextHost next initial fresh
    rfl rfl rfl secondBox secondWrap alloc
  dsimp only at second
  rw [second.1, opened, failed]
  refine ⟨rfl, rfl, rfl, ?_, second.2.1⟩
  intro eq
  have both := first.2.1.symm.trans (eq ▸ second.2.1)
  have generations := congrArg (Option.map Owner.generation) both
  simp [issue] at generations

-- Two simultaneous live owners with the same shape and counters. Only
-- the first target fails. Require the original cause, both planes, the
-- borrowed primary and the opened/closed distinction in the same check.
theorem distinct_owners (extent : Nat) (c : Counters) :
    let left : Buffers := ⟨extent, 10, 11, 12⟩
    let right : Buffers := ⟨extent, 20, 21, 22⟩
    let owners : Registry := fun n => match n with
      | 1 => some (issue 7 .cuda 30 left c)
      | 2 => some (issue 9 .cuda 40 right c)
      | _ => none
    let barrier : Barrier := fun d t =>
      if d == .cuda && t == (10,11,12) then .returned "private" else .ok
    let failure := Failure.execution "backend_execution_failed" "runtime"
      "backend execution failed" 50
    let primary := Failure.primary 51 (some 52)
    let first : Release := ⟨[.take 1 7, .dropHost 30,
      .sync .cuda (10,11,12) (.returned "private"), .dropBackend .cuda left],
      ⟨false, false, c⟩, .error failure⟩
    let run := fun why => observe why ⟨some 3, some 1⟩ owners barrier 50
    let build := fun _ : Unit => prepare (.ok ()) (.ok (issue 8 .cuda 31 left c))
      (id : Failure → Failure) (fun p => .ok p.generation) id (fun _ => .ok ())
    let evaluate := fun token : Nat => if token == 8 then .ok token else Except.error primary
    let retry := fun after : Observation => guarded after.closed fun _ =>
      ((installMiss after.slot 3 after.release.reply build).evaluate evaluate).2
    let replacement := (run .replace).map fun after =>
      let failed := installMiss ⟨some 3, some 1⟩ 4 after.answer build
      let next := installMiss failed.slot 3 after.answer build
      (failed, failed.evaluate evaluate, next, guarded after.closed fun _ => (next.evaluate evaluate).2)
    replacement = some (⟨{}, [.close 1], .error failure⟩, (none, .error failure),
      ⟨⟨some 3, some 8⟩, [.prepare 3], .ok 8⟩, .ok 8) ∧
    run .replace = some ⟨false, {}, first, .error failure⟩ ∧
    run .zero = some ⟨false, {}, first, .error failure⟩ ∧
    run (.borrowed primary) = some ⟨false, {}, first, .error primary⟩ ∧
    run (.exceptional primary) = some ⟨true, {}, first, .error primary⟩ ∧
    run .normal = some ⟨true, {}, first, .error failure⟩ ∧
    (run .zero).map retry = some (.ok 8) ∧
    (run (.borrowed primary)).map retry = some (.ok 8) ∧
    (run .normal).map retry = some (.error (.closed "invalid_input" "invalid")) ∧
    (observe .close ⟨some 4, some 2⟩ owners barrier 53).map Observation.answer = some (.ok ()) := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``source_live_fields, ``stage_errors, ``failed_miss_no_cache,
      ``failed_close_skips_preparation, ``no_install_after_stage_error,
      ``successful_miss_same_owner, ``retry_after_wrapper_error, ``exact_disposal,
      ``public_release, ``terminal, ``continuations, ``issued_restart, ``distinct_owners] do
    let extra := (← Lean.collectAxioms name).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected prepared owner axiom in {name}: {extra.toList}"
  Lean.logInfo "prepared owner construction/cache/release: foundation axiom allowlist checked"

end PreparedHandoff
