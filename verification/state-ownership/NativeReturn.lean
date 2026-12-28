/- Public return covers first error or one newly delivered value. Identity
   and contents are separate; equality of amplitudes does not select an owner. -/
namespace NativeReturn

open PublicationLeases NativeLeaseHandoff

def unpublished (ledger : Ledger A) (old : Owner → Option Nat)
    (next : Ledger A) (owners : Owner → Option Nat) : Prop :=
  next = ledger ∧ owners = old

def owned (ledger : Ledger A) (old : Owner → Option Nat) (token : Nat)
    (storage : Owner → A) (owner : Owner) (payload : A)
    (next : Ledger A) (owners : Owner → Option Nat) : Prop :=
  storage owner = payload ∧ owners owner = some ledger.published.length ∧
  (∀ other, old other ≠ none → owners other = old other) ∧
  next.published[ledger.published.length]? = some payload ∧
  next.leases token = some ⟨ledger.published.length, id⟩

-- Compose the checked PyO3 Ok-only conversion with StateVector(native).
-- `wrap` is the outside-try Python construction; only its Ok evidence is used
-- for success. Error values denote admitted errors after public translation.
theorem callback_and_ownership [DecidableEq Owner] (ledger : Ledger A)
    (old : Owner → Option Nat) (token : Nat) (box : A → Except E Owner)
    (wrap : Owner → Except E Unit) (storage : Owner → A) (raw : Except E A)
    (freshToken : ledger.leases token = none)
    (allocation : ∀ payload owner, box payload = .ok owner →
      old owner = none ∧ storage owner = payload) :
    let callback := HostStateNumbers.sourcePyO3Return box raw
    let delivered := HostStateNumbers.sourceReturnedNative box wrap raw
    let next := deliveredPublication ledger token raw delivered
    let owners := registerNative old ledger.published.length delivered
    (∀ err, raw = .error err → callback = (none, .error err) ∧ delivered = .error err ∧
      unpublished ledger old next owners) ∧
    (∀ payload err, raw = .ok payload → box payload = .error err →
      callback = (some payload, .error err) ∧ delivered = .error err ∧
      unpublished ledger old next owners) ∧
    (∀ payload owner, raw = .ok payload → box payload = .ok owner → wrap owner = .ok () →
      callback = (some payload, .ok owner) ∧ delivered = .ok owner ∧
      owned ledger old token storage owner payload next owners) := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro err core
    simp [core, HostStateNumbers.sourcePyO3Return, HostStateNumbers.sourceReturnedNative,
      Bind.bind, Except.bind, unpublished, deliveredPublication, registerNative]
  · intro payload err success failed
    simp [success, failed, HostStateNumbers.sourcePyO3Return, HostStateNumbers.sourceReturnedNative,
      Bind.bind, Except.bind, unpublished, deliveredPublication, registerNative]
  · intro payload owner success boxed wrapped
    have same : HostStateNumbers.sourceReturnedNative box wrap raw = .ok owner := by
      simp [success, boxed, wrapped, HostStateNumbers.sourceReturnedNative,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    obtain ⟨registered, preserve, actual, origin, published⟩ :=
      delivered_owner_registered ledger token old raw box wrap owner freshToken
        (fun p o h => (allocation p o h).1) same
    have actualPayload : actual = payload := Except.ok.inj (origin.symm.trans success)
    subst actual
    exact ⟨by simp [success, boxed, HostStateNumbers.sourcePyO3Return], same,
      (allocation payload owner boxed).2, registered, preserve, published⟩

-- Require the strongest join in the ordinary checker, not only a declaration
-- or a proof against an arbitrary returned owner with the same data.
example [DecidableEq Owner] (ledger : Ledger (List (A × A))) (old : Owner → Option Nat) (token : Nat)
    (input : Except E U) (run : U → Except E (List A × List A))
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (box : List (A × A) → Except F Owner) (wrap : Owner → Except F Unit)
    (storage : Owner → List (A × A)) (fresh : ledger.leases token = none)
    (alloc : ∀ p o, box p = .ok o → old o = none ∧ storage o = p) :
    let raw := RawPublication.sourcePublish input run reserve width translate
    let callback := HostStateNumbers.sourcePyO3Return box raw
    let result := HostStateNumbers.sourceReturnedNative box wrap raw
    let next := deliveredPublication ledger token raw result
    let owners := registerNative old ledger.published.length result
    (∀ request err, input = .ok request → run request = .error err →
      callback = (none, .error (translate err)) ∧ result = .error (translate err) ∧
      next = ledger ∧ owners = old) ∧
    (∀ p err, raw = .ok p → box p = .error err → callback = (some p, .error err) ∧
      result = .error err ∧ next = ledger ∧ owners = old) ∧
    (∀ p o, raw = .ok p → box p = .ok o → wrap o = .ok () →
      callback = (some p, .ok o) ∧ result = .ok o ∧ storage o = p ∧
      owners o = some ledger.published.length ∧
      (∀ other, old other ≠ none → owners other = old other) ∧
      next.published[ledger.published.length]? = some p ∧
      next.leases token = some ⟨ledger.published.length, id⟩) := by
  let raw := RawPublication.sourcePublish input run reserve width translate
  obtain ⟨core, boxing, success⟩ :=
    callback_and_ownership ledger old token box wrap storage raw fresh alloc
  refine ⟨?_, boxing, success⟩
  intro request err admitted failed
  apply core
  simp [raw, RawPublication.sourcePublish, admitted, failed]

-- Join both actual host return stages to the already checked Ok-only
-- delivery. The independent payload is the zip of the second core result;
-- neither the first result nor equality of data can choose the owner.
theorem reserve_failure_then_retry [DecidableEq Owner]
    (ledger : Ledger (List (A × A))) (old : Owner → Option Nat) (token : Nat)
    (request : U) (run rerun : U → Except E (List A × List A))
    (reserve rereserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (real imag retryReal retryImag : List A) (err : E)
    (ran : run request = .ok (real, imag))
    (refused : reserve (real.length * width) = .error err)
    (reran : rerun request = .ok (retryReal, retryImag))
    (reserved : rereserve (retryReal.length * width) = .ok ())
    (box : List (A × A) → Except F Owner) (wrap : Owner → Except F Unit)
    (storage : Owner → List (A × A)) (receiver : Owner)
    (fresh : ledger.leases token = none)
    (alloc : ∀ payload owner, box payload = .ok owner →
      old owner = none ∧ storage owner = payload)
    (make : box (retryReal.zip retryImag) = .ok receiver)
    (wrapped : wrap receiver = .ok ()) :
    let failedRaw := RawPublication.sourcePublish (.ok request) run reserve width translate
    let retryRaw := RawPublication.sourcePublish (.ok request) rerun rereserve width translate
    let failed := HostStateNumbers.sourceReturnedNative box wrap failedRaw
    let retry := HostStateNumbers.sourceReturnedNative box wrap retryRaw
    let paused := deliveredPublication ledger token failedRaw failed
    let priorOwners := registerNative old ledger.published.length failed
    let next := deliveredPublication paused token retryRaw retry
    let owners := registerNative priorOwners paused.published.length retry
    HostStateNumbers.sourcePyO3Return box failedRaw = (none, .error (translate err)) ∧
    failed = .error (translate err) ∧ paused = ledger ∧ priorOwners = old ∧
    HostStateNumbers.sourcePyO3Return box retryRaw = (some (retryReal.zip retryImag), .ok receiver) ∧
    retry = .ok receiver ∧
    owned ledger old token storage receiver (retryReal.zip retryImag) next owners ∧
    (∀ oldToken oldView, Live ledger oldToken oldView → ∀ i,
      read (fun rows j => rows[j]?) next oldToken i = read (fun rows j => rows[j]?) ledger oldToken i) := by
  obtain ⟨stopped, packed, _⟩ := RawPublication.after_failed_conversion_and_retry [] 0
    request run rerun reserve rereserve width translate real imag retryReal retryImag err
    ran refused reran reserved
  have initial := callback_and_ownership ledger old token box wrap storage
    (RawPublication.sourcePublish (.ok request) run reserve width translate) fresh alloc
  obtain ⟨noBox, failure, sameLedger, sameOwners⟩ := initial.1 _ stopped
  have repeated := callback_and_ownership ledger old token box wrap storage
    (RawPublication.sourcePublish (.ok request) rerun rereserve width translate) fresh alloc
  obtain ⟨boxed, delivered, owner⟩ := repeated.2.2 _ _ packed make wrapped
  dsimp only
  rw [sameLedger, sameOwners]
  refine ⟨noBox, failure, rfl, rfl, boxed, delivered, owner, ?_⟩
  intro oldToken oldView live i
  rw [delivered, packed]
  let event : Event (List (A × A)) F := .publish token (.ok (retryReal.zip retryImag))
  change read (fun rows j => rows[j]?) (ledger.update event) oldToken i = _
  simpa only [List.foldl_cons, List.foldl_nil] using
    old_view ledger oldToken oldView live [event] (by simp [event, keeps]) (fun rows j => rows[j]?) i

-- The ordinary checker must require the old observation at any index.
-- Compare with the original generation and view projection, not merely
-- another call to read at the retry result or a special cell of the fixture.
example [DecidableEq Owner]
    (ledger : Ledger (List (A × A))) (old : Owner → Option Nat) (token : Nat)
    (request : U) (run rerun : U → Except E (List A × List A))
    (reserve rereserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (real imag retryReal retryImag : List A) (err : E)
    (ran : run request = .ok (real, imag))
    (refused : reserve (real.length * width) = .error err)
    (reran : rerun request = .ok (retryReal, retryImag))
    (reserved : rereserve (retryReal.length * width) = .ok ())
    (box : List (A × A) → Except F Owner) (wrap : Owner → Except F Unit)
    (storage : Owner → List (A × A)) (receiver : Owner)
    (fresh : ledger.leases token = none)
    (alloc : ∀ payload owner, box payload = .ok owner →
      old owner = none ∧ storage owner = payload)
    (make : box (retryReal.zip retryImag) = .ok receiver)
    (wrapped : wrap receiver = .ok ())
    (holder index : Nat) (view : Lease) (live : Live ledger holder view)
    (previous : List (A × A)) (before : ledger.published[view.generation]? = some previous) :
    let first := RawPublication.sourcePublish (.ok request) run reserve width translate
    let second := RawPublication.sourcePublish (.ok request) rerun rereserve width translate
    let paused := deliveredPublication ledger token first (HostStateNumbers.sourceReturnedNative box wrap first)
    let next := deliveredPublication paused token second (HostStateNumbers.sourceReturnedNative box wrap second)
    read (fun rows j => rows[j]?) next holder index =
      (previous[view.select index]?).map (fun value => ⟨view.generation, .readOnly, value⟩) := by
  obtain ⟨_, _, _, _, _, _, _, retained⟩ :=
    reserve_failure_then_retry ledger old token request run rerun reserve rereserve width translate
      real imag retryReal retryImag err ran refused reran reserved box wrap storage receiver
      fresh alloc make wrapped
  exact (retained holder view live index).trans
    (read_bound ledger holder view previous live.1 before (fun rows j => rows[j]?) index)

-- Check the integrated theorem with an equal-shaped old observation:
-- copying the failed attempt's imaginary plane changes +i to -i. The
-- logical owner tag is independent of the payload stored by the box.
example :
    let box : List (Int × Int) → Except Nat (Bool × List (Int × Int)) :=
      fun payload => .ok (true, payload)
    let wrap : (Bool × List (Int × Int)) → Except Nat Unit := fun _ => .ok ()
    let first := RawPublication.sourcePublish (.ok ())
      (fun _ => .ok ([0, 0], [-1, 0])) (fun _ => .error 41) 8 id
    let second := RawPublication.sourcePublish (.ok ())
      (fun _ => .ok ([0, 0], [1, 0])) (fun _ => .ok ()) 8 id
    HostStateNumbers.sourcePyO3Return box first = (none, .error 41) ∧
    HostStateNumbers.sourceReturnedNative box wrap second = .ok (true, [(0, 1), (0, 0)]) := by
  let ledger : Ledger (List (Int × Int)) := ⟨[[(0, 1), (0, 0)]], fun _ => none⟩
  let old : (Bool × List (Int × Int)) → Option Nat :=
    fun receiver => if receiver.1 then none else some 0
  obtain ⟨noBox, _, _, _, _, delivered, _, _⟩ :=
    reserve_failure_then_retry ledger old 1 () (fun _ => .ok ([0, 0], [-1, 0]))
      (fun _ => .ok ([0, 0], [1, 0])) (fun _ => .error 41) (fun _ => .ok ()) 8 id
      [0, 0] [-1, 0] [0, 0] [1, 0] 41 rfl rfl rfl rfl
      (fun payload => .ok (true, payload)) (fun _ => .ok ()) Prod.snd (true, [(0, 1), (0, 0)])
      rfl (by intro payload receiver made; cases made; exact ⟨rfl, rfl⟩) rfl rfl
  exact ⟨noBox, delivered⟩

run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Quot.sound]
  for name in #[``callback_and_ownership, ``reserve_failure_then_retry] do
    let names ← Lean.collectAxioms name
    let extra := names.filter (fun ax => !allowed.contains ax)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in CPU native owned return: {name}, {extra.toList}"
    Lean.logInfo m!"CPU native owned return: axiom allowlist checked {name}, {names.toList}"
end NativeReturn
