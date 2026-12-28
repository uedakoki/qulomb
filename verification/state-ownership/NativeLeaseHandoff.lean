/- The checked source supplies the receiver for both the storage access and the
   owner passed to rust-numpy. The callbacks below are versioned library
   obligations, not a proof of the Python buffer implementation. -/
namespace NativeLeaseHandoff

open PublicationLeases

def publish (s : Ledger (List (A × A))) (token : Nat) (input : Except E U)
    (run : U → Except E (List A × List A)) (reserve : Nat → Except E Unit)
    (width : Nat) (translate : E → F) : Ledger (List (A × A)) :=
  s.update (.publish token (RawPublication.sourcePublish input run reserve width translate))

theorem reserve_failure_no_generation (s : Ledger (List (A × A))) (token : Nat)
    (run : U → Except E (List A × List A)) (reserve : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (request : U) (real imag : List A) (error : E)
    (ran : run request = .ok (real, imag)) (failed : reserve (real.length * width) = .error error) :
    publish s token (.ok request) run reserve width translate = s := by
  simp [publish, RawPublication.sourcePublish, ran, failed, Ledger.update]

theorem returned_owner (s : Ledger (List (A × A))) (token : Nat)
    (run : U → Except E (List A × List A)) (reserve : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (request : U) (real imag : List A)
    (ran : run request = .ok (real, imag)) (reserved : reserve (real.length * width) = .ok ())
    (fresh : s.leases token = none) :
    let next := publish s token (.ok request) run reserve width translate
    Live next token ⟨s.published.length, id⟩ ∧
      next.published[s.published.length]? = some (HostStateNumbers.sourceAmp real imag) := by
  have result : RawPublication.sourcePublish (.ok request) run reserve width translate =
      .ok (HostStateNumbers.sourceAmp real imag) := by
    simp [RawPublication.sourcePublish, ran, reserved]
  simp only [publish, result]
  have bound := new_publication (E := F) s fresh (HostStateNumbers.sourceAmp real imag)
  exact ⟨⟨bound.2, by simp [Ledger.update, fresh]⟩, bound.1⟩

-- The exact source supplies the same owner for data and attach. Matching the
-- successful native object's identity to a fresh logical generation is an
-- explicit boundary premise, independent of its numeric payload.
theorem external_derived_read (prior : Ledger (List (A × A))) (root child : Nat)
    (run : U → Except E (List A × List A)) (reserve : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (request : U) (real imag : List A)
    (ran : run request = .ok (real, imag)) (reserved : reserve (real.length * width) = .ok ())
    (fresh : prior.leases root = none)
    (childFree : (publish prior root (.ok request) run reserve width translate).leases child = none)
    (receiver : Owner) (storage : Owner → List (A × A)) (generationOf : Owner → Option Nat)
    (actualOwner : generationOf receiver = some prior.published.length)
    (actualPayload : storage receiver = HostStateNumbers.sourceAmp real imag)
    (attach : List (A × A) → Owner → View) (freeze : View → View)
    (project : View → (Nat → Nat) → View) (select : Nat → Nat)
    (base : View → Owner) (element : View → Nat → Option (A × A))
    (isReadOnly : View → Bool)
    (opened : ∀ (raw : List (A × A)) (owner : Owner),
      base (attach raw owner) = owner ∧ ∀ i, element (attach raw owner) i = raw[i]?)
    (frozen : ∀ v, base (freeze v) = base v ∧ isReadOnly (freeze v) = true ∧
      ∀ i, element (freeze v) i = element v i)
    (projected : ∀ v, base (project v select) = base v ∧ isReadOnly (project v select) = isReadOnly v ∧
      ∀ i, element (project v select) i = element v (select i))
    (i : Nat) :
    let generation := prior.published.length
    let s := publish prior root (.ok request) run reserve width translate
    let rawView := HostStateNumbers.sourceReadonlyView storage attach freeze receiver
    let derived := project rawView select
    let after := s.update (.derive root child select : Event _ F) |>.update (.release root : Event _ F)
    base derived = receiver ∧ generationOf (base derived) = some generation ∧
    isReadOnly derived = true ∧
    read (fun raw j => raw[j]?) after child i =
      (element derived i).map (fun value => ⟨generation, .readOnly, value⟩) := by
  let generation := prior.published.length
  let s := publish prior root (.ok request) run reserve width translate
  obtain ⟨ownerLive, source⟩ := returned_owner prior root run reserve width translate request
    real imag ran reserved fresh
  have origin : s.published[generation]? = some (storage receiver) := by
    simpa [actualPayload] using source
  have route := read_descendant_after_parent_release (E := F) s ⟨generation,id⟩ ownerLive childFree
    select (fun raw j => raw[j]?) i
  change _ ∧ _ ∧ _ ∧ read (fun raw j => raw[j]?) _ child i = _
  rw [route.2, read_bound s root ⟨generation,id⟩ (storage receiver) ownerLive.1 origin]
  simp [HostStateNumbers.sourceReadonlyView, projected, frozen, opened, generation, actualOwner]

#print axioms reserve_failure_no_generation
#print axioms returned_owner
#print axioms external_derived_read
end NativeLeaseHandoff

namespace NativeLeaseHandoff
open PublicationLeases

def deliveredPublication (s : Ledger A) (token : Nat) (raw : Except E A)
    (delivered : Except E Owner) : Ledger A :=
  match delivered with
  | .error _ => s
  | .ok _ => s.update (.publish token raw)

def registerNative [DecidableEq Owner] (old : Owner → Option Nat) (generation : Nat)
    (delivered : Except E Owner) : Owner → Option Nat :=
  match delivered with
  | .error _ => old
  | .ok receiver => fun who => if who = receiver then some generation else old who

-- Rust-side success alone is not publication: either external object
-- construction can still fail. Do not assign a new generation in that case.
theorem delivery_failure_unpublished [DecidableEq Owner] (s : Ledger A) (token : Nat)
    (old : Owner → Option Nat) (raw : Except E A) (box : A → Except E Owner)
    (wrap : Owner → Except E Unit) (err : E)
    (failed : HostStateNumbers.sourceReturnedNative box wrap raw = .error err) :
    deliveredPublication s token raw (HostStateNumbers.sourceReturnedNative box wrap raw) = s ∧
    registerNative old s.published.length (HostStateNumbers.sourceReturnedNative box wrap raw) = old := by
  simp [failed, deliveredPublication, registerNative]

-- The returned owner's generation is the generation we register from this
-- successful return, not a premise computed by comparing its data.
-- Distinctness of allocations from still-live objects belongs to PyO3/CPython.
theorem delivered_owner_registered [DecidableEq Owner] (s : Ledger A) (token : Nat)
    (old : Owner → Option Nat) (raw : Except E A) (box : A → Except E Owner)
    (wrap : Owner → Except E Unit) (receiver : Owner)
    (freshToken : s.leases token = none)
    (allocated : ∀ payload owner, box payload = .ok owner → old owner = none)
    (delivered : HostStateNumbers.sourceReturnedNative box wrap raw = .ok receiver) :
    let ret := HostStateNumbers.sourceReturnedNative box wrap raw
    let registered := registerNative old s.published.length ret
    let next := deliveredPublication s token raw ret
    registered receiver = some s.published.length ∧
    (∀ other, old other ≠ none → registered other = old other) ∧
    ∃ payload, raw = .ok payload ∧
      next.published[s.published.length]? = some payload ∧
      next.leases token = some ⟨s.published.length, id⟩ := by
  cases raw with
  | error err =>
    simp [HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind] at delivered
  | ok payload =>
    cases constructed : box payload with
    | error err =>
      simp [HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind, constructed] at delivered
    | ok owner =>
      cases wrapped : wrap owner with
      | error err =>
        simp [HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind, constructed, wrapped] at delivered
      | ok done =>
        have same : owner = receiver := by
          have converted := delivered
          simp only [HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind, constructed, wrapped] at converted
          change Except.ok owner = (Except.ok receiver : Except E Owner) at converted
          exact Except.ok.inj converted
        have unseen : old receiver = none := same ▸ allocated payload owner constructed
        simp only [delivered, registerNative, deliveredPublication]
        refine ⟨by simp, ?_, payload, rfl, new_publication (E := E) s freshToken payload⟩
        intro other live
        have different : other ≠ receiver := by
          intro eq
          simp [eq, unseen] at live
        simp [different]

-- The checked export uses the same native receiver which delivery registered;
-- the library's base-object effects are the remaining explicit boundary.
theorem returned_view_registered [DecidableEq Owner] (s : Ledger A) (token : Nat)
    (old : Owner → Option Nat) (raw : Except E A) (box : A → Except E Owner)
    (wrap : Owner → Except E Unit) (receiver : Owner)
    (freshToken : s.leases token = none)
    (allocated : ∀ payload owner, box payload = .ok owner → old owner = none)
    (delivered : HostStateNumbers.sourceReturnedNative box wrap raw = .ok receiver)
    (storage : Owner → A) (attach : A → Owner → View) (freeze : View → View) (base : View → Owner)
    (attached : ∀ value owner, base (attach value owner) = owner)
    (frozen : ∀ v, base (freeze v) = base v) :
    registerNative old s.published.length (HostStateNumbers.sourceReturnedNative box wrap raw)
      (base (HostStateNumbers.sourceReadonlyView storage attach freeze receiver)) =
        some s.published.length := by
  have registered := delivered_owner_registered s token old raw box wrap receiver
    freshToken allocated delivered
  simpa [HostStateNumbers.sourceReadonlyView, frozen, attached] using registered.1

-- The ordinary gate consumes the checked return, its registry and the
-- derived observation after logical parent release in the same witness.
example [DecidableEq Owner] (s : Ledger (List (A × A))) (token child oldGeneration : Nat)
    (run : U → Except E (List A × List A)) (reserve : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (request : U) (real imag : List A)
    (ran : run request = .ok (real, imag)) (reserved : reserve (real.length * width) = .ok ())
    (old : Owner → Option Nat) (previous receiver : Owner)
    (box : List (A × A) → Except F Owner) (wrap : Owner → Except F Unit)
    (older : old previous = some oldGeneration) (freshToken : s.leases token = none)
    (childFree : (publish s token (.ok request) run reserve width translate).leases child = none)
    (allocated : ∀ payload owner, box payload = .ok owner → old owner = none)
    (delivered : HostStateNumbers.sourceReturnedNative box wrap
      (RawPublication.sourcePublish (.ok request) run reserve width translate) = .ok receiver)
    (storage : Owner → List (A × A)) (actualPayload : storage receiver = HostStateNumbers.sourceAmp real imag)
    (attach : List (A × A) → Owner → View) (freeze : View → View)
    (project : View → (Nat → Nat) → View) (select : Nat → Nat)
    (base : View → Owner) (element : View → Nat → Option (A × A)) (isReadOnly : View → Bool)
    (opened : ∀ (raw : List (A × A)) (owner : Owner),
      base (attach raw owner) = owner ∧ ∀ i, element (attach raw owner) i = raw[i]?)
    (frozen : ∀ v, base (freeze v) = base v ∧ isReadOnly (freeze v) = true ∧
      ∀ i, element (freeze v) i = element v i)
    (projected : ∀ v, base (project v select) = base v ∧ isReadOnly (project v select) = isReadOnly v ∧
      ∀ i, element (project v select) i = element v (select i))
    (i : Nat) :
    let raw := RawPublication.sourcePublish (.ok request) run reserve width translate
    let result := HostStateNumbers.sourceReturnedNative box wrap raw
    let owners := registerNative old s.published.length result
    let next := deliveredPublication s token raw result
    let view := HostStateNumbers.sourceReadonlyView storage attach freeze receiver
    let derived := project view select
    let after := (next.update (.derive token child select : Event _ F)).update (.release token : Event _ F)
    owners (base view) = some s.published.length ∧ owners previous = some oldGeneration ∧
    base derived = receiver ∧ owners (base derived) = some s.published.length ∧
    isReadOnly derived = true ∧
    read (fun raw j => raw[j]?) after child i =
      (element derived i).map (fun value => ⟨s.published.length, .readOnly, value⟩) ∧
    ∃ payload, raw = .ok payload ∧ next.published[s.published.length]? = some payload ∧
      next.leases token = some ⟨s.published.length, id⟩ := by
  let raw := RawPublication.sourcePublish (.ok request) run reserve width translate
  let result := HostStateNumbers.sourceReturnedNative box wrap raw
  let owners := registerNative old s.published.length result
  obtain ⟨registered, preserve, published⟩ := delivered_owner_registered s token old raw box wrap receiver
    freshToken allocated delivered
  have same := returned_view_registered s token old raw box wrap receiver freshToken allocated
    delivered storage attach freeze base (fun v o => (opened v o).1) (fun v => (frozen v).1)
  obtain ⟨baseEq, derivedRegistered, readonly, observed⟩ :=
    external_derived_read s token child run reserve width translate request real imag
      ran reserved freshToken childFree receiver storage owners registered actualPayload
      attach freeze project select base element isReadOnly opened frozen projected i
  have nextEq : deliveredPublication s token raw result =
      publish s token (.ok request) run reserve width translate := by
    simp [deliveredPublication, result, delivered, publish, raw]
  refine ⟨same, (preserve previous (by simp [older])).trans older, baseEq, derivedRegistered,
    readonly, ?_, published⟩
  change read (fun raw j => raw[j]?)
      (((deliveredPublication s token raw result).update (.derive token child select : Event _ F))
        |>.update (.release token : Event _ F)) child i = _
  rw [nextEq]
  exact observed

example [DecidableEq Owner] (s : Ledger A) (token : Nat) (old : Owner → Option Nat)
    (payload : A) (box : A → Except E Owner) (wrap : Owner → Except E Unit) (err : E)
    (failed : box payload = .error err ∨ ∃ receiver, box payload = .ok receiver ∧ wrap receiver = .error err) :
    let result := HostStateNumbers.sourceReturnedNative box wrap (.ok payload)
    deliveredPublication s token (.ok payload) result = s ∧
    registerNative old s.published.length result = old := by
  apply delivery_failure_unpublished s token old (.ok payload) box wrap err
  rcases failed with h | ⟨receiver, h, h'⟩ <;>
    simp [HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind, *]

#print axioms delivery_failure_unpublished
#print axioms delivered_owner_registered
#print axioms returned_view_registered
end NativeLeaseHandoff
