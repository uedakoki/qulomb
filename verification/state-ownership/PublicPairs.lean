namespace PublicPairs
open PreparedHandoff PreparedHandoffSource
open PreparedAccounting (Counters)

abbrev Payload := PreparedHandoff.Owner Nat Buffers Counters

-- Metal projection

inductive Backend where | metal | cuda

def route : Backend → Route
  | .metal => .metal32
  | .cuda => .cuda32

-- CUDA moves the entire synchronized buffers value. Metal rebuilds named fields.
def store (d : Backend) (x : Buffers) : Buffers :=
  match d with
  | .metal => storedFields x
  | .cuda => x

def fence (d : Backend) (x : Buffers) : Nat × List Nat :=
  match d with
  | .metal => rustFence x
  | .cuda => (x.client, [x.real, x.imag])

def general (d : Backend) (p : Payload) : Option (Nat × Nat × Nat × Nat) :=
  match d with
  | .metal => borrow p
  | .cuda => do
    let (.cuda, b) ← p.backing | none
    return (b.client, b.real, b.imag, b.extent)

-- This is the result just before synchronization. Host, accounting and
-- banks belong to one call, not three independently chosen witnesses.
structure Pending where
  host : Nat
  counts : Counters
  buffers : Buffers

structure Bridge where
  generation : Nat
  runtime : Nat
  sync : Barrier
  box : Payload → Except RuntimeError Nat
  wrap : Nat → Except Failure Unit

-- Sync status projection

def core (d : Backend) (k : Bridge) (x : Pending) :=
  let finish := fun _ : Unit =>
    (Except.ok (issue k.generation (selected (route d)) x.host (store d x.buffers) x.counts) :
      Except CoreFailure Payload)
  if propagates d then DeviceResources.fenced (route d) x.buffers k.sync finish else finish ()

-- Record only handles exposed through the installed Python cache. A failed
-- wrapper may have allocated a transient object, but cannot expose it here.
def install (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (pending : Except Failure Pending) : Setup Failure × Registry :=
  CpuPayload.register key before (pending.map (core d k)) (sourceNative k.runtime)
    k.box sourceTranslate k.wrap

theorem failure (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (detail : String) :
    let failed := fun err => (CpuPayload.failed key err, before)
    let b := x.buffers
    let fault := k.sync (selected (route d)) (b.client,b.real,b.imag)
    (fault = .returned detail ∨ fault = .caught →
      nativeReturn (core d k x) (sourceNative k.runtime) k.box =
        (none, .error (sourceNative k.runtime .backendExecutionFailed)) ∧
      install d k key before (.ok x) =
        failed (.execution "backend_execution_failed" "runtime" "backend execution failed" k.runtime)) := by
  intro failed b fault
  intro refused
  have bad : core d k x = .error .backendExecutionFailed := by
    cases d <;> simp only [core, propagates, ite_true] <;>
      rw [DeviceResources.same_failure_before_read _ _ _ _ key k.generation x.host] <;>
      rcases refused with h | h <;>
      simp only [fault, b, route, selected] at h <;>
      simp [route, selected, sourceDispose, sourceTarget, h, sourceCore, Except.bind]
  simp only [install, CpuPayload.register, Except.map, Except.bind, bad]
  exact ⟨rfl,rfl⟩

theorem retained (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (release : Barrier) (runtime : Nat) (sync : k.sync (selected (route d))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok) :
    let b := x.buffers
    let value := issue k.generation (selected (route d)) x.host (store d b) x.counts
    let result := install d k key before (.ok x)
    fence d b = (b.client,[b.real,b.imag]) ∧
    (∀ e, k.box value = .error e →
      result = (CpuPayload.failed key (sourceTranslate e),before)) ∧
    (∀ t, k.box value = .ok t →
      (∀ e, k.wrap t = .error e → result = (CpuPayload.failed key e,before)) ∧
      (k.wrap t = .ok () →
        result.1 = ⟨⟨some key,some t⟩,[.prepare key],.ok t⟩ ∧
        result.2 t = some value ∧ (∀ h, h ≠ t → result.2 h = before h) ∧
        (before t = none → ∀ h old, before h = some old → result.2 h = some old) ∧
        (result.2 t).bind (general d) = some (b.client,b.real,b.imag,b.extent) ∧
        disposeAt result.2 release runtime t =
          some (required (route d) t k.generation x.host b x.counts release runtime))) := by
  intro b value result
  have built : core d k x = .ok value := by
    cases d <;> simp only [route, selected] at sync <;>
      simp [core, propagates, DeviceResources.fenced, DeviceResources.immediateTarget, route, selected,
        sync, sourceCore, Except.bind, value, b]
  have native : nativeReturn (core d k x) (sourceNative k.runtime) k.box =
      (some value, k.box value) := by rw [built]; rfl
  refine ⟨by cases d <;> rfl, ?_, ?_⟩
  · intro e h
    simp only [result, install, CpuPayload.register, Except.map, Bind.bind, Except.bind, native, h, Except.mapError]
    rfl
  intro t box
  constructor
  · intro e h
    simp only [result, install, CpuPayload.register, Except.map, Bind.bind, Except.bind, native, box, Except.mapError, h]
    rfl
  intro wrap
  have installed : result = (⟨⟨some key,some t⟩,[.prepare key],.ok t⟩,
      fun h => if h = t then some value else before h) := by
    simp only [result, install, CpuPayload.register, Except.map, Bind.bind, Except.bind, native, box, Except.mapError,
      wrap]
    rfl
  have owned : result.2 t = some value := by simp [installed]
  refine ⟨by rw [installed], owned, fun h ne => by simp [installed, ne], ?_, ?_, ?_⟩
  · intro fresh h old prior
    have ne : h ≠ t := by intro eq; simp [eq, fresh] at prior
    simp [installed,ne,prior]
  · rw [owned]; cases d <;> rfl
  · have same : store d b = b := by cases d <;> rfl
    unfold value at owned
    rw [same] at owned
    exact (exact_disposal result.2 (route d) t k.generation x.host b x.counts release runtime
      owned _).2 rfl

-- On CUDA the validated input is materialized after accounting. On Metal
-- execute_plan_to_device owns that operation. Both retain the plan host.
structure Work where
  stages : Backend → CpuPayload.Stages Failure Buffers Counters
  validateCuda : CpuPayload.Request → Except Failure Unit
  materializeCuda : CpuPayload.Request → Except Failure Unit

def dispatch (d : Backend) (ops : Work) (circuit n : Nat) (planes : AcceptedBranches.Planes) :=
  let q : CpuPayload.Request := ⟨circuit,n,.f32,planes,true⟩
  let calls := ops.stages d
  let keep := fun host b counts => Pending.mk host counts b
  match d with
  | .metal => calls.run q keep
  | .cuda =>
    (ops.validateCuda q).bind fun _ =>
      { calls with execute := fun {request} plan =>
          (ops.materializeCuda request).bind fun _ => calls.execute plan }.run q keep

theorem cuda_order (ops : Work) (circuit n : Nat) (planes : AcceptedBranches.Planes) :
    let q : CpuPayload.Request := ⟨circuit,n,.f32,planes,true⟩
    let calls := ops.stages .cuda
    dispatch .cuda ops circuit n planes = match ops.validateCuda q with
      | .error e => .error e
      | .ok _ => match calls.newNoReadback q with
        | .error e => .error e
        | .ok plan => match calls.account plan with
          | .error e => .error e
          | .ok counts => match ops.materializeCuda q with
            | .error e => .error e
            | .ok _ => match calls.execute plan with
              | .error e => .error e
              | .ok b => .ok ⟨plan.host,counts,b⟩ := by
  intro q calls
  unfold dispatch
  simp only [CpuPayload.stages, Except.bind, q, calls]
  cases ops.materializeCuda ⟨circuit,n,.f32,planes,true⟩ <;> grind

#print axioms cuda_order

-- Preparation uses the actual split output. Neither the input refusal nor
-- the pre-fence execution error can be replaced by a later synchronization.
def reprepare (d : Backend) (k : Bridge) (key : Nat) (owners : Registry)
    (reject : AcceptedBranches.Failure Failure → Failure)
    (ops : Work) (circuit : Nat)
    (rn : Rat → Rat) (r : AcceptedBranches.Ports Failure) (bits n : Nat)
    (previous : CpuContinuation.Rows) :=
  install d k key owners
    (((AcceptedBranches.prepare rn r bits .f32 previous).mapError reject).bind (dispatch d ops circuit n))

theorem same_call (d : Backend) (k : Bridge) (key : Nat) (owners : Registry)
    (reject : AcceptedBranches.Failure Failure → Failure)
    (ops : Work) (circuit : Nat)
    (rn : Rat → Rat) (r : AcceptedBranches.Ports Failure) (bits n : Nat)
    (c : CpuContinuation.Check Failure) (raw : CpuContinuation.Rows)
    (v : AcceptedBranches.Vector .f32)
    (checked : CpuContinuation.checkedReturn .f32 (AcceptedBranches.producer rn bits n .f32 c)
      raw = .ok (AcceptedBranches.erase v)) :
    let previous := CpuContinuation.widenRows .f32 (AcceptedBranches.erase v)
    let result := reprepare d k key owners reject ops circuit rn r bits n previous
    let planes := ((AcceptedBranches.erase v).map Prod.fst,(AcceptedBranches.erase v).map Prod.snd)
    (∀ e, AcceptedBranches.branches r bits n .f32 v = .error e →
      result = (CpuPayload.failed key (reject e), owners)) ∧
    (r.conversion = .ok n → r.backend = .ok () → r.copy = .ok () →
      AcceptedBranches.allocate r .f32 bits (2^n) = .ok () →
      result = install d k key owners (dispatch d ops circuit n planes) ∧
      (∀ e, dispatch d ops circuit n planes = .error e → result = (CpuPayload.failed key e,owners)) ∧
      (∀ x detail, dispatch d ops circuit n planes = .ok x →
        let b := x.buffers
        let status := k.sync (selected (route d)) (b.client,b.real,b.imag)
        status = .returned detail ∨ status = .caught →
          result = (CpuPayload.failed key (.execution "backend_execution_failed" "runtime"
            "backend execution failed" k.runtime), owners))) := by
  intro previous result planes
  have eq := AcceptedBranches.reentry rn r bits n .f32 c raw v previous checked rfl
  unfold result reprepare
  rw [eq]
  unfold AcceptedBranches.branches
  constructor
  · intro e refused
    rw [refused]; rfl
  · intro hc hb hi ha
    simp only [hc,hb,hi,ite_true,AcceptedBranches.prec,ha,Except.map,Except.mapError,Except.bind]
    change install d k key owners (dispatch d ops circuit n planes) = _ ∧ _
    refine ⟨rfl, ?_, ?_⟩
    · intro e h
      rw [h]; rfl
    · intro x detail h bad
      change install d k key owners (dispatch d ops circuit n planes) = _
      rw [h]
      exact (failure d k key owners x detail bad).2

-- A hit borrows through the installed slot. The next call sees that slot
-- only on success. Even a release failure cannot replace the borrow error.
open PreparedOwnership in
theorem cached_borrow (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (release : Barrier) (runtime t : Nat)
    (use : Nat × Nat × Nat × Nat → Except Failure V)
    (sync : k.sync (selected (route d))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ()) :
    let current := install d k key before (.ok x)
    let slot := current.1.slot
    let hit := acquire slot key false none
    let b := x.buffers
    let reply := use (b.client,b.real,b.imag,b.extent)
    let actual := ((hit.1.handle.bind current.2).bind (general d)).map use
    hit = (slot, []) ∧ actual = some reply ∧
    (∀ cleanup, actual.map (fun body => finishBorrowed body cleanup hit.1) =
      some (match reply with
      | .ok v => (slot, [], .ok v)
      | .error e => ({}, [.close t], .error e))) ∧
    (∀ e, reply = .error e →
      (observe (.borrowed e) slot current.2 release runtime).map
        (fun after => (after.slot.handle.bind current.2, after.answer)) =
          some (none, .error e)) := by
  intro current slot hit b reply actual
  obtain ⟨installed, owned, _, _, pair, _⟩ :=
    ((retained d k key before x release runtime sync).2.2 t boxed).2 wrapped
  have same : slot = ⟨some key,some t⟩ := by unfold slot current; rw [installed]
  have reuse : hit = (slot, []) := by unfold hit; rw [same]; exact same_identity_reuses _ _ _ _
  have sent : actual = some reply := by
    unfold actual
    rw [reuse, same]
    change ((current.2 t).bind (general d)).map use = _
    rw [show (current.2 t).bind (general d) = _ from pair]
    rfl
  refine ⟨reuse,sent,?_,?_⟩
  · intro cleanup
    rw [sent,reuse,same]
    cases reply <;> cases cleanup <;> rfl
  · intro e _
    have live : current.2 t = some
        (issue k.generation (selected (route d)) x.host x.buffers x.counts) := by
      cases d <;> exact owned
    rw [same, public_release _ _ _ _ _ (route d) _ _ _ _ _ live]
    rfl

-- Follow the detached slot through a new request, even if boxing reuses t.
def retryBorrow (d : Backend) (after : Observation) (retry : Setup Failure × Registry) :=
  (PublicReentry.resume after retry.1).bind fun setup =>
    (setup.slot.handle.bind retry.2).bind (general d)

theorem after_install (d : Backend) (k next : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (release : Barrier) (runtime t : Nat) (primary : Failure)
    (use : Nat × Nat × Nat × Nat → Except Failure V)
    (sync : k.sync (selected (route d)) (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ())
    (reject : AcceptedBranches.Failure Failure → Failure)
    (ops : Work) (circuit : Nat) (rn : Rat → Rat) (r : AcceptedBranches.Ports Failure)
    (bits n : Nat) (c : CpuContinuation.Check Failure) (raw : CpuContinuation.Rows)
    (v : AcceptedBranches.Vector .f32)
    (checked : CpuContinuation.checkedReturn .f32 (AcceptedBranches.producer rn bits n .f32 c)
      raw = .ok (AcceptedBranches.erase v)) :
    let current := install d k key before (.ok x)
    let actual := ((current.1.slot.handle.bind current.2).bind (general d)).map use
    let run := fun why => observe why current.1.slot current.2 release runtime
    let words := AcceptedBranches.erase v
    let retry := reprepare d next key current.2 reject ops circuit rn r bits n
      (CpuContinuation.widenRows .f32 words)
    let detached := actual.bind fun result => match result with
      | .error e => run (.borrowed e)
      | .ok _ => none
    let borrowAgain := fun after => retryBorrow d after retry
    actual = some (use (x.buffers.client,x.buffers.real,x.buffers.imag,x.buffers.extent)) ∧
    (run .close).bind borrowAgain = none ∧
    (actual = some (.error primary) →
      detached.map Observation.answer = some (.error primary) ∧
      (∀ e, retry.1.result = .error e → detached.bind borrowAgain = none) ∧
      (r.conversion = .ok n → r.backend = .ok () → r.copy = .ok () →
        AcceptedBranches.allocate r .f32 bits (2^n) = .ok () →
        ∀ y u, dispatch d ops circuit n (words.map Prod.fst, words.map Prod.snd) = .ok y →
        next.sync (selected (route d)) (y.buffers.client,y.buffers.real,y.buffers.imag) = .ok →
        next.box (issue next.generation (selected (route d)) y.host (store d y.buffers)
          y.counts) = .ok u → next.wrap u = .ok () →
        retry.1.slot.handle = some u ∧
        retry.2 u = some (issue next.generation (selected (route d)) y.host (store d y.buffers) y.counts) ∧
        detached.bind borrowAgain =
          some (y.buffers.client,y.buffers.real,y.buffers.imag,y.buffers.extent))) := by
  intro current actual run words retry detached borrowAgain
  obtain ⟨installed, owned, _⟩ :=
    ((retained d k key before x release runtime sync).2.2 t boxed).2 wrapped
  have live : current.2 t = some
      (issue k.generation (selected (route d)) x.host x.buffers x.counts) := by
    cases d <;> exact owned
  have slot : current.1.slot = ⟨some key,some t⟩ := by rw [show current.1 = _ from installed]
  have events := fun why => public_release why key t k.generation x.host (route d)
    x.buffers x.counts current.2 release runtime live
  obtain ⟨hit, sent, _⟩ := cached_borrow d k key before x release runtime t use sync boxed wrapped
  rw [hit] at sent
  refine ⟨sent, ?_, ?_⟩
  · unfold run
    rw [slot, events]
    rfl
  intro refused
  have detachedEq : detached = run (.borrowed primary) := by
    unfold detached
    rw [refused]
    rfl
  rw [detachedEq]
  unfold borrowAgain run
  rw [slot, events]
  refine ⟨rfl, ?_, ?_⟩
  · intro e h
    have bad : retry.1 = CpuPayload.failed key e := by
      unfold retry reprepare install CpuPayload.register at h ⊢
      exact failed_miss_no_cache {} key (.ok ()) _ e rfl h
    rw [show retry = (CpuPayload.failed key e, retry.2) from Prod.ext bad rfl]
    rfl
  · intro hc hb hi ha y u dispatched synced box wrap
    have rebuilt := ((same_call d next key current.2 reject ops circuit rn r bits n c raw v
      checked).2 hc hb hi ha).1
    rw [dispatched] at rebuilt
    change retry = _ at rebuilt
    obtain ⟨commit, owner, _, _, pair, _⟩ :=
      ((retained d next key current.2 y release runtime synced).2.2 u box).2 wrap
    rw [rebuilt]
    refine ⟨by rw [commit], owner, ?_⟩
    unfold retryBorrow
    rw [commit]
    exact pair

#print axioms after_install
#print axioms cached_borrow
#print axioms same_call
#print axioms failure
#print axioms retained
end PublicPairs
