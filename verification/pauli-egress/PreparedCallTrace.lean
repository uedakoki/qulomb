namespace PreparedCallTrace
open PreparedOwnership
open WeightedReduction (C)

/-- The Rust commit sits before the PyO3/Python readback check. A successful
    native callback may still deliver a typed error or a malformed term count. -/
inductive Native (E : Type) where
  | rejected (error : E)
  | committed (handoff : Except E (List Rat))

def committed (native : Native E) : Bool :=
  match native with
  | .rejected _ => false
  | .committed _ => true

def values (native : Native E) : Except E (List Rat) :=
  match native with
  | .rejected error => .error error
  | .committed handoff => handoff

def weighted (native : Native E) (weights : List C) (badCount : E) : Except E C :=
  match PreparedEgress.publicResult (values native) weights with
  | .ok value => .ok value
  | .error error => .error (error.getD badCount)

structure Result (E : Type) where
  slot : Slot
  owner : PreparedAccounting.Owner
  actions : List Action
  charged : Nat
  value : Except E C

/-- One nonempty reduction once preparation has handed the owner to the
    protected borrowed execution. The public result wrapper is outside that
    try; it cannot retroactively change the native charge or detach behavior. -/
def borrow (limit : Nat) (slot : Slot) (owner : PreparedAccounting.Owner)
    (native : Native E) (weights : List C) (badCount : E)
    (cleanup wrap : Except E Unit)
    (combine : Native E → List C → E → Except E C := weighted)
    (precision : PreparedAccounting.Precision := .f32) : Result E :=
  let ledger := PreparedAccounting.reduce limit owner true ⟨weights.length, committed native⟩ precision
  let body := combine native weights badCount
  let (slot', actions, answer) := finishBorrowed body cleanup slot
  let owner' := match body with
    | .ok _ => ledger.1
    | .error _ => (PreparedAccounting.dispose ledger.1 cleanup.isOk).1
  ⟨slot', owner', actions, ledger.2, answer.bind (fun value => wrap.map (fun _ => value))⟩

theorem native_rejection (limit : Nat) (slot : Slot) (owner : PreparedAccounting.Owner)
    (error : E) (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (precision : PreparedAccounting.Precision := .f32) :
    let result := borrow limit slot owner (.rejected error) weights badCount cleanup wrap weighted precision
    result.slot = ⟨none, none⟩ ∧ result.actions = closeActions slot.handle ∧
      result.owner.live = false ∧ result.owner.counters = owner.counters ∧
      result.charged = 0 ∧ result.value = .error error := by
  simp [borrow, weighted, PreparedEgress.publicResult, values, committed,
    PreparedAccounting.unsuccessful_native_reduction_does_not_charge,
    failed_borrow_keeps_primary, PreparedAccounting.dispose, PreparedAccounting.Owner.live,
    Except.bind]

theorem committed_charge (precision : PreparedAccounting.Precision)
    (limit : Nat) (slot : Slot) (owner : PreparedAccounting.Owner)
    (handoff : Except E (List Rat)) (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (live : owner.live = true)
    (fits : owner.counters.estimate + precision.bytes * weights.length ≤ limit ∧
      owner.counters.actual + precision.bytes * weights.length ≤ limit) :
    let result := borrow limit slot owner (.committed handoff) weights badCount cleanup wrap
      weighted precision
    result.charged = weights.length ∧ result.owner.counters =
      ⟨owner.counters.estimate + precision.bytes * weights.length,
       owner.counters.actual + precision.bytes * weights.length⟩ := by
  have charged := PreparedAccounting.success_charge precision limit owner.counters weights.length fits
  cases result : weighted (.committed handoff) weights badCount <;>
    simp [borrow, result, committed, PreparedAccounting.reduce, live, charged, PreparedAccounting.dispose]

theorem committed_handoff_failure (precision : PreparedAccounting.Precision)
    (limit : Nat) (slot : Slot) (owner : PreparedAccounting.Owner)
    (error : E) (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (live : owner.live = true)
    (fits : precision.bytes * weights.length ≤ limit ∧ owner.counters.estimate + precision.bytes * weights.length ≤ limit ∧
      owner.counters.actual + precision.bytes * weights.length ≤ limit) :
    let result := borrow limit slot owner (.committed (.error error)) weights badCount cleanup wrap weighted precision
    result.slot = ⟨none, none⟩ ∧ result.actions = closeActions slot.handle ∧
      result.owner.live = false ∧ result.value = .error error ∧
      result.charged = weights.length ∧
      result.owner.counters.estimate = owner.counters.estimate + precision.bytes * weights.length ∧
      result.owner.counters.actual = owner.counters.actual + precision.bytes * weights.length := by
  have ledger : PreparedAccounting.reduce limit owner true ⟨weights.length, true⟩ precision =
      ({ owner with counters := ⟨owner.counters.estimate + precision.bytes * weights.length,
        owner.counters.actual + precision.bytes * weights.length⟩ }, weights.length) := by
    simp [PreparedAccounting.reduce, PreparedAccounting.step, live, fits]
  simp [borrow, weighted, PreparedEgress.publicResult, values, committed, ledger,
    failed_borrow_keeps_primary, PreparedAccounting.dispose, PreparedAccounting.Owner.live,
    Except.bind]

theorem valid_handoff (limit : Nat) (slot : Slot) (owner : PreparedAccounting.Owner)
    (scores : List Rat) (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (shape : scores.length = weights.length) :
    let result := borrow limit slot owner (.committed (.ok scores)) weights badCount cleanup wrap
    result.slot = slot ∧ result.actions = [] ∧
      result.value = wrap.map (fun _ => WeightedReduction.reference
            (scores.map (·, (0 : Rat))) weights) := by
  have h := (PreparedEgress.public_preserves_complex_weights (ε := E) scores weights shape).1
  simp only [PreparedEgress.source_readback] at h
  change PreparedEgress.publicResult (.ok scores) weights = _ at h
  simp [borrow, weighted, values, h, finishBorrowed, Except.bind]

/-- A failure cannot lend its old owner to the next call with the same key.
    At that point input validation and fresh native preparation still apply. -/
theorem next_after_handoff_failure (limit : Nat) (slot : Slot) (owner : PreparedAccounting.Owner)
    (error : E) (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (key fresh : Nat) :
    let failed := borrow limit slot owner (.committed (.error error)) weights badCount cleanup wrap
    acquire failed.slot key true (some fresh) = (⟨some key, some fresh⟩, [.prepare key]) ∧
      (stop false failed.slot).2.2 = [] := by
  simp [borrow, weighted, PreparedEgress.publicResult, values, failed_borrow_keeps_primary,
    acquire, detach, sourceDetach, sourceHit, closeActions, stop, sourceStop]

theorem wrong_count_is_committed_handoff_failure (limit : Nat) (slot : Slot)
    (owner : PreparedAccounting.Owner) (scores : List Rat) (weights : List C)
    (badCount : E) (cleanup wrap : Except E Unit) (mismatch : scores.length ≠ weights.length) :
    borrow limit slot owner (.committed (.ok scores)) weights badCount cleanup wrap =
      borrow limit slot owner (.committed (.error badCount)) weights badCount cleanup wrap := by
  simp [borrow, weighted, values, committed, PreparedEgress.publicResult, WeightedReduction.run,
    mismatch]

theorem successful_reborrow (limit : Nat) (key handle : Nat)
    (owner : PreparedAccounting.Owner) (scores : List Rat) (weights : List C)
    (badCount : E) (cleanup wrap : Except E Unit) (releaseOK : Bool) (fresh : Option Nat)
    (shape : scores.length = weights.length) :
    let slot : Slot := ⟨some key, some handle⟩
    let result := borrow limit slot owner (.committed (.ok scores)) weights badCount cleanup wrap
    result.actions = [] ∧ acquire result.slot key releaseOK fresh = (slot, []) := by
  intro slot result
  obtain ⟨same, actions, _⟩ :=
    valid_handoff limit slot owner scores weights badCount cleanup wrap shape
  exact ⟨actions, by rw [same]; exact same_identity_reuses handle key releaseOK fresh⟩

#print axioms native_rejection
#print axioms committed_charge
#print axioms committed_handoff_failure
#print axioms valid_handoff
#print axioms wrong_count_is_committed_handoff_failure
#print axioms next_after_handoff_failure
#print axioms successful_reborrow

structure PublicResult (E : Type) where
  slot : Slot
  actions : List Action
  value : Except E C

/-- Sequential, nonempty public estimator calls. Owner storage is indexed by
    the selected handle, not the QURI object's identity. The native adapter for
    the selected stored payload and its numerical results remain premises. -/
def invoke (limit : Nat) (closed : Bool) (closedError : E) (preflight : Except E Unit)
    (before : Slot) (key : Nat) (replacementRelease : Except E Unit)
    (prepare : Except E Nat) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → A) (native : A → Native E) (weights : List C) (badCount : E)
    (cleanup wrap : Except E Unit)
    (combine : Native E → List C → E → Except E C := weighted) : PublicResult E :=
  if closed then ⟨before, [], .error closedError⟩ else
  match preflight with
  | .error err => ⟨before, [], .error err⟩
  | .ok () =>
    let (slot, actions) := acquire before key replacementRelease.isOk prepare.toOption
    let selected := match before.handle with
      | none => prepare
      | some prior =>
        if sourceHit before.key true key then .ok prior
        else replacementRelease.bind fun _ => prepare
    match selected with
    | .error err => ⟨slot, actions, .error err⟩
    | .ok handle =>
      let answer := borrow limit slot (account handle) (native (stored handle))
        weights badCount cleanup wrap combine
      ⟨answer.slot, actions ++ answer.actions, answer.value⟩

theorem preflight_rejection (limit : Nat) (closedError error : E) (s : Slot) (key : Nat)
    (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → A) (native : A → Native E)
    (weights : List C) (badCount : E) (cleanup wrap : Except E Unit) :
    invoke limit false closedError (.error error) s key release prepare account stored native
      weights badCount cleanup wrap = ⟨s, [], .error error⟩ := rfl

/-- Agreement A: for a hit, the QURI payload when prepared and
    when reused must agree independently of the object key. This means the
    same semantic circuit and prepared-precision initial data; an externally
    changed array is not covered. The equality is not inspected at runtime. -/
theorem immutable_hit (limit : Nat) (closedError : E) (key handle : Nat)
    (release : Except E Unit) (prepare : Except E Nat) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → A) (native : A → Native E) (preparedInput currentInput : A)
    (ownerPayload : stored handle = preparedInput) (unchangedInput : preparedInput = currentInput)
    (scores : List Rat) (reply : native currentInput = .committed (.ok scores))
    (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (shape : scores.length = weights.length) :
    invoke limit false closedError (.ok ()) ⟨some key, some handle⟩ key release prepare
      account stored native weights badCount cleanup wrap =
      ⟨⟨some key, some handle⟩, [],
       wrap.map (fun _ => WeightedReduction.reference (scores.map (·, (0 : Rat))) weights)⟩ := by
  obtain ⟨same, actions, value⟩ := valid_handoff limit ⟨some key, some handle⟩
    (account handle) scores weights badCount cleanup wrap shape
  simp [invoke, same_identity_reuses, sourceHit, ownerPayload.trans unchangedInput, reply, same, actions, value]

theorem failed_replacement (limit : Nat) (closedError error : E) (old key other : Nat)
    (miss : key ≠ other) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → A) (native : A → Native E) (weights : List C) (badCount : E)
    (cleanup wrap : Except E Unit) :
    invoke limit false closedError (.ok ()) ⟨some key, some old⟩ other (.ok ()) (.error error)
      account stored native weights badCount cleanup wrap =
      ⟨⟨none, none⟩, [.close old, .prepare other], .error error⟩ := by
  simp [invoke, acquire, sourceHit, miss, detach, sourceDetach, closeActions, Except.bind,
    Except.toOption, Except.isOk, Except.toBool]

theorem replacement_release_rejection (limit : Nat) (closedError error : E)
    (old key other : Nat) (miss : key ≠ other) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → A) (native : A → Native E)
    (weights : List C) (badCount : E) (cleanup wrap : Except E Unit) :
    invoke limit false closedError (.ok ()) ⟨some key, some old⟩ other (.error error) prepare
      account stored native weights badCount cleanup wrap =
      ⟨⟨none, none⟩, [.close old], .error error⟩ := by
  simp [invoke, acquire, sourceHit, miss, detach, sourceDetach, closeActions, Except.bind,
    Except.isOk, Except.toBool]

theorem next_after_failed_replacement (limit : Nat) (closedError failure : E)
    (old key other fresh : Nat) (miss : key ≠ other) (freshOwner : fresh ≠ old)
    (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → A) (native : A → Native E) (retriedInput : A)
    (freshPayload : stored fresh = retriedInput)
    (scores : List Rat) (reply : native retriedInput = .committed (.ok scores))
    (weights : List C) (badCount : E) (cleanup wrap : Except E Unit)
    (shape : scores.length = weights.length) :
    let failed := invoke limit false closedError (.ok ()) ⟨some key, some old⟩ other (.ok ())
      (.error failure) account stored native weights badCount cleanup wrap
    let retried := invoke limit false closedError (.ok ()) failed.slot key (.ok ()) (.ok fresh)
      account stored native weights badCount cleanup wrap
    let stopped := stop false retried.slot
    failed.value = .error failure ∧ retried.actions = [.prepare key] ∧
      retried.slot = ⟨some key, some fresh⟩ ∧ retried.slot.handle ≠ some old ∧
      retried.value = wrap.map (fun _ => WeightedReduction.reference (scores.map (·, (0 : Rat))) weights) ∧
      stopped = (true, ⟨none, none⟩, [.close fresh]) ∧
      (invoke limit stopped.1 closedError (.ok ()) stopped.2.1 key (.ok ()) (.ok fresh)
        account stored native weights badCount cleanup wrap).value = .error closedError := by
  simp only [failed_replacement limit closedError failure old key other miss account stored native
    weights badCount cleanup wrap]
  obtain ⟨same, actions, value⟩ := valid_handoff limit ⟨some key, some fresh⟩
    (account fresh) scores weights badCount cleanup wrap shape
  simp [invoke, acquire, sourceHit, detach, sourceDetach, closeActions, Except.toOption, Except.isOk,
    freshPayload, reply, same, actions, value, stop, sourceStop, freshOwner]

-- An unchanged, independently admitted input must observe the stored
-- owner, while a preflight rejection has no opportunity to touch that owner.
example (limit : Nat) (closedError preflightError : E) (key handle : Nat)
    (release : Except E Unit) (prepare : Except E Nat)
    (account : Nat → PreparedAccounting.Owner) (stored : Nat → A) (native : A → Native E)
    (preparedInput currentInput : A) (samePayload : stored handle = preparedInput)
    (unchangedInput : preparedInput = currentInput)
    (scores : List Rat) (reply : native currentInput = .committed (.ok scores))
    (weights : List C) (badCount : E) (cleanup : Except E Unit)
    (shape : scores.length = weights.length) :
    let previous := (⟨some key, some handle⟩ : Slot)
    let refused := invoke limit false closedError (.error preflightError) previous key release
      prepare account stored native weights badCount cleanup (.ok ())
    let hit := invoke limit false closedError (.ok ()) previous key release prepare account
      stored native weights badCount cleanup (.ok ())
    refused.slot = previous ∧ refused.actions = [] ∧ refused.value = .error preflightError ∧
      hit.slot = previous ∧ hit.actions = [] ∧
      hit.value = .ok (WeightedReduction.reference (scores.map (·, (0 : Rat))) weights) := by
  simp [preflight_rejection, immutable_hit limit closedError key handle release prepare account
    stored native preparedInput currentInput samePayload unchangedInput
    scores reply weights badCount cleanup (.ok ()) shape, Except.map]

-- Even with a successful candidate ready, a refused release propagates the
-- original error, leaves the slot empty and only closes the previous owner.
example (limit : Nat) (closedError releaseError : E) (old key other candidate : Nat)
    (miss : key ≠ other) (account : Nat → PreparedAccounting.Owner)
    (stored : Nat → A) (native : A → Native E) (weights : List C) (badCount : E)
    (cleanup wrap : Except E Unit) :
    invoke limit false closedError (.ok ()) ⟨some key, some old⟩ other (.error releaseError)
      (.ok candidate) account stored native weights badCount cleanup wrap =
      ⟨⟨none, none⟩, [.close old], .error releaseError⟩ :=
  replacement_release_rejection limit closedError releaseError old key other miss
    (.ok candidate) account stored native weights badCount cleanup wrap

-- This consumer must require a publicly observed retry result from the fresh
-- payload, not just success, an owner token, or existence of a theorem.
example (limit : Nat) (closedError failure : E) (old key other fresh : Nat) (miss : key ≠ other)
    (freshOwner : fresh ≠ old) (account : Nat → PreparedAccounting.Owner) (stored : Nat → A) (native : A → Native E)
    (retriedInput : A) (freshPayload : stored fresh = retriedInput)
    (scores : List Rat) (reply : native retriedInput = .committed (.ok scores))
    (weights : List C) (badCount : E) (cleanup : Except E Unit)
    (shape : scores.length = weights.length) :
    let failed := invoke limit false closedError (.ok ()) ⟨some key, some old⟩ other (.ok ())
      (.error failure) account stored native weights badCount cleanup (.ok ())
    let retried := invoke limit false closedError (.ok ()) failed.slot key (.ok ()) (.ok fresh)
      account stored native weights badCount cleanup (.ok ())
    let stopped := stop false retried.slot
    failed.value = .error failure ∧ retried.actions = [.prepare key] ∧
      retried.slot.handle ≠ some old ∧ retried.value = .ok (WeightedReduction.reference (scores.map (·, (0 : Rat))) weights) ∧
      stopped.2.2 = [.close fresh] ∧
      (invoke limit stopped.1 closedError (.ok ()) stopped.2.1 key (.ok ()) (.ok fresh)
        account stored native weights badCount cleanup (.ok ())).value = .error closedError := by
  obtain ⟨oldError, retryActions, _, newOwner, retryValue, closed, closedError⟩ :=
    next_after_failed_replacement limit closedError failure old key other fresh miss freshOwner
      account stored native retriedInput freshPayload scores reply weights badCount cleanup (.ok ()) shape
  exact ⟨oldError, retryActions, newOwner, retryValue,
    congrArg (fun ended => ended.2.2) closed, closedError⟩

#print axioms preflight_rejection
#print axioms immutable_hit
#print axioms failed_replacement
#print axioms replacement_release_rejection
#print axioms next_after_failed_replacement

end PreparedCallTrace
