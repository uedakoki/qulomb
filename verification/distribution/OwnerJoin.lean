import Registered

namespace DistributionOwner
open PublicPairs PreparedHandoff PreparedHandoffSource PreparedCallTrace ObservableRoutes
open RetainedCpuPauli (Planes)

def device : Backend → ObservableRoutes.Route
  | .metal => .metal
  | .cuda => .cuda

abbrev Banks := Nat × Nat × Nat × Nat
def planes (read : Nat → Nat → List Rat) (b : Banks) : Planes :=
  ⟨.f32, read b.1 b.2.1, read b.1 b.2.2.1⟩

abbrev Memory := Nat → Nat → Nat → List Rat
abbrev Terms := List (PauliReduction.Word × PauliReduction.C)

-- Both consumers address the registered pair. The contents of a device
-- allocation are not part of PublicPairs.Work.stages.execute.
def readAt (d : Backend) (reg : Registry) (read : Memory) (h : Nat) :=
  let b := ((reg h).bind (general d)).getD (0,0,0,0)
  planes (read (((reg h).map (·.generation)).getD 0)) b

open PreparedOwnership in
theorem borrowed (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (t : Nat) (read : Memory)
    (sync : k.sync (selected (route d))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ()) :
    let current := install d k key before (.ok x)
    let hit := acquire current.1.slot key false none
    let b := x.buffers
    let addr := (b.client,b.real,b.imag,b.extent)
    hit.1.handle = some t ∧ hit.2 = [] ∧
      ((hit.1.handle.bind current.2).bind (general d)) = some addr ∧
      ((current.2 t).map (·.accounting)).getD ⟨0,0⟩ = x.counts ∧
      readAt d current.2 read t = planes (read k.generation) addr := by
  intro current hit b addr
  obtain ⟨commit,owner,_⟩ :=
    ((retained d k key before x k.sync k.runtime sync).2.2 t boxed).2 wrapped
  obtain ⟨same,used,_⟩ := cached_borrow d k key before x k.sync k.runtime t
    (fun a => Except.ok a) sync boxed wrapped
  have handle : hit.1.handle = some t := by
    rw [show hit = _ from same,show current.1 = _ from commit]
  have banks : ((hit.1.handle.bind current.2).bind (general d)) = some addr := by
    change Option.map (fun a => Except.ok (ε := Failure) a)
      ((hit.1.handle.bind current.2).bind (general d)) = some (.ok addr) at used
    cases h : ((hit.1.handle.bind current.2).bind (general d)) <;> simp [h] at used
    exact congrArg some used
  refine ⟨handle,congrArg Prod.snd same,banks,?_,?_⟩
  · rw [show current.2 t = _ from owner]; cases d <;> rfl
  · rw [handle,Option.bind_some] at banks
    unfold readAt
    rw [banks,show current.2 t = _ from owner]
    rfl

#print axioms borrowed

def Estimates (d : Backend) (generation key : Nat) (current : Setup Failure × Registry)
    (x : Pending) (t n limit : Nat) (read : Memory) (rows : Terms)
    (bad : Failure) (cleanup wrap : Except Failure Unit) : Prop :=
    let slot := current.1.slot
    let reg := current.2
    let banks := fun h => (reg h).bind (general d)
    let stored := readAt d reg read
    let account := fun h => PreparedAccounting.Owner.mk true true
      (((reg h).map (·.accounting)).getD ⟨0,0⟩)
    let op := converted rows
    let call := fun native => invoke limit false bad (.ok ()) slot key (.error bad) (.error bad)
      account stored native op.weights bad cleanup wrap
    let b := x.buffers
    let p := planes (read generation) (b.client,b.real,b.imag,b.extent)
    slot.handle = some t ∧ banks t = some (b.client,b.real,b.imag,b.extent) ∧
    (account t).counters = x.counts ∧ stored t = p ∧
    call (completed (device d) n op.route) =
      ⟨slot,[],wrap.map fun _ => WeightedReduction.reference
        ((rows.map Prod.fst).map fun w => (PauliReduction.term p.amplitude (List.range (2^n)) w,0))
        (rows.map Prod.snd)⟩ ∧
    ∀ e, call (fun _ => .rejected e) = ⟨{},[.close t],.error e⟩

-- Read through the actual registered handle, including its client and both banks.
-- Neither a second slot nor the outcome of the estimator is supplied.
theorem estimate (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (t n limit : Nat) (read : Memory)
    (rows : List (PauliReduction.Word × PauliReduction.C))
    (sync : k.sync (selected (route d))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ())
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w)
    (re : (read k.generation x.buffers.client x.buffers.real).length = 2^n)
    (im : (read k.generation x.buffers.client x.buffers.imag).length = 2^n)
    (bad : Failure) (cleanup wrap : Except Failure Unit) :
    Estimates d k.generation key (install d k key before (.ok x)) x t n limit read rows
      bad cleanup wrap := by
  let current := install d k key before (.ok x)
  unfold Estimates
  intro slot reg banks stored account op call b p
  obtain ⟨commit, owner, _, _, pair, _⟩ :=
    ((retained d k key before x k.sync k.runtime sync).2.2 t boxed).2 wrapped
  have installed : slot = ⟨some key,some t⟩ := by unfold slot; rw [show current.1 = _ from commit]
  have same : banks t = some (b.client,b.real,b.imag,b.extent) := pair
  obtain ⟨_,_,_,accounted,data⟩ := borrowed d k key before x t read sync boxed wrapped
  change stored t = p at data
  refine ⟨by rw [installed],same,accounted,data,?_,?_⟩
  · have result := (selected_call (device d) n limit key rows slot (.error bad)
      (.error bad) account stored bad cleanup wrap legal (.ok t)
      (by rw [installed]; simp [PreparedOwnership.sourceHit])
      (by intro h eq; cases eq; rw [data]; exact ⟨by cases d <;> rfl,re,im⟩)).1
    unfold call op
    rw [result, installed, PreparedOwnership.same_identity_reuses]
    simp only [Except.bind,data]
  · intro e
    unfold call
    rw [selected_failure limit key t op slot (.error bad) (.error bad) account stored
      _ e bad cleanup wrap (by rw [installed]; simp [PreparedOwnership.sourceHit]) (.inl rfl)]
    rw [installed, PreparedOwnership.same_identity_reuses]
    rfl

-- Recover the new receipt from each preparation stage. A failed attempt
-- cannot expose a previous registration under a recycled handle.
def Installed (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (pending : Except Failure Pending) (current : Setup Failure × Registry) : Prop :=
  let fail := fun e => current = (CpuPayload.failed key e, before)
  match pending with
  | .error e => fail e
  | .ok x =>
    let b := x.buffers
    let value := issue k.generation (selected (route d)) x.host (store d b) x.counts
    match k.sync (selected (route d)) (b.client,b.real,b.imag) with
    | .returned _ | .caught => fail (.execution "backend_execution_failed" "runtime"
        "backend execution failed" k.runtime)
    | .ok => match k.box value with
      | .error e => fail (sourceTranslate e)
      | .ok t => match k.wrap t with
        | .error e => fail e
        | .ok () =>
          current.1.slot = ⟨some key,some t⟩ ∧ current.2 t = some value ∧
          (∀ read, readAt d current.2 read t =
            planes (read k.generation) (b.client,b.real,b.imag,b.extent)) ∧
          ∀ (n limit : Nat) (read : Memory) (rows : Terms),
            (∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w) →
            (read k.generation b.client b.real).length = 2^n →
            (read k.generation b.client b.imag).length = 2^n →
            ∀ bad cleanup wrap, Estimates d k.generation key current x t n limit read rows
              bad cleanup wrap

theorem install_result (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (pending : Except Failure Pending) :
    Installed d k key before pending (install d k key before pending) := by
  cases pending with
  | error => rfl
  | ok x =>
    unfold Installed
    dsimp only
    cases sync : k.sync (selected (route d)) (x.buffers.client,x.buffers.real,x.buffers.imag) with
    | returned detail => exact (failure d k key before x detail (.inl sync)).2
    | caught => exact (failure d k key before x "" (.inr sync)).2
    | ok =>
      dsimp only
      have h := retained d k key before x k.sync k.runtime sync
      cases boxed : k.box (issue k.generation (selected (route d)) x.host
          (store d x.buffers) x.counts) with
      | error e => exact h.2.1 e boxed
      | ok t =>
        dsimp only
        cases wrapped : k.wrap t with
        | error e => exact (h.2.2 t boxed).1 e wrapped
        | ok u =>
          obtain ⟨slot,owner,_⟩ := (h.2.2 t boxed).2 wrapped
          exact ⟨congrArg Setup.slot slot,owner,
            fun read => (borrowed d k key before x t read sync boxed wrapped).2.2.2.2,
            fun n limit read rows legal re im =>
            estimate d k key before x t n limit read rows sync boxed wrapped legal re im⟩

open PublicationLeases NativeLeaseHandoff HostStateNumbers CpuContinuation

-- The copy and the surviving child refer to the same returned owner. The
-- reusable evaluator, including its construction failures, supplies the
-- entire next input. Both preparation attempts use this one input.
theorem retry {G C : Type} (d : Backend) (key : Nat) (first next : Bridge)
    (before : Registry) (release : Barrier) (runtime limit : Nat)
    (primary bad : Failure) (rows : Terms) (wrap : Except Failure Unit)
    (reject : AcceptedBranches.Failure Failure → Failure) (ops again : Work) (circuit : Nat)
    (rn : Rat → Rat) (r retryPorts : AcceptedBranches.Ports Failure) (bits n : Nat)
    (c : Check Failure) (a : PublicReentry.Adapter G C Failure) (gates : List G)
    (prior : Ledger Rows) (old : Nat → Option Nat) (token child copy owner : Nat)
    (select : Nat → Nat) (storage : Nat → Rows) (box : Rows → Except Failure Nat)
    (make : Nat → Except Failure Unit) (raw : Except Failure Rows)
    (fresh : prior.leases token = none)
    (allocated : ∀ payload who, box payload = .ok who → old who = none)
    (delivered : sourceReturnedNative box make raw = .ok owner)
    (stored : ∀ xs, raw = .ok xs → storage owner = xs)
    (free : (deliveredPublication prior token raw (sourceReturnedNative box make raw)).leases child = none)
    (apart : owner ≠ copy) (nextToken : Nat) :
    let ret := sourceReturnedNative box make raw
    let s := deliveredPublication prior token raw ret
    let after := s.update (.derive token child select : Event Rows Unit)
      |>.update (.release token : Event Rows Unit)
    let receipt := (PublicReentry.exports storage owner copy).1
    let check := AcceptedBranches.producer rn bits n .f32 c
    let previous := PublicReentry.evaluate a n .f32 check gates receipt.2.rows true
    let prepare := fun (ports : AcceptedBranches.Ports Failure) (work : Work) xs =>
      ((AcceptedBranches.prepare rn ports bits .f32 xs).mapError reject).bind
        (dispatch d work circuit (ports.conversion.toOption.getD 0))
    let run := previous.map fun xs => install d first key before (prepare r ops xs)
    registerNative old prior.published.length ret receipt.2.source = some prior.published.length ∧
    (∀ i, read (fun xs j => xs[j]?) (after.update (.publish nextToken previous)) child i =
      (receipt.2.rows[select i]?).map (fun x => ⟨prior.published.length,.readOnly,x⟩)) ∧
    match previous with
    | .error e => run = .error e
    | .ok xs =>
      let pending := prepare r ops xs
      let current := install d first key before pending
      let slot := current.1.slot
      let owners := current.2
      run = .ok current ∧ Installed d first key before pending current ∧
      ∀ t, slot.handle = some t →
      ∃ x, prepare r ops xs = .ok x ∧
      owners t = some (issue first.generation (selected (route d)) x.host
        (store d x.buffers) x.counts) ∧
      let freed := required (route d) t first.generation x.host (store d x.buffers) x.counts release runtime
      let failed := PreparedCallTrace.borrow limit slot ⟨true,true,x.counts⟩ (.rejected primary)
        (converted rows).weights bad freed.reply wrap
      let observed := observe (.borrowed primary) slot owners release runtime
      let attempt := reprepare d next key owners reject again circuit rn retryPorts bits
        (retryPorts.conversion.toOption.getD 0) xs
      failed.value = .error primary ∧ failed.actions = [.close t] ∧ failed.owner.live = false ∧
      failed.charged = 0 ∧ failed.owner.counters = x.counts ∧
      observed = some (contract (.borrowed primary) freed) ∧
      (∀ setup, (observe .close slot owners release runtime).bind
        (fun result => PublicReentry.resume result setup) = none) ∧
      (observed.bind fun result => PublicReentry.resume result attempt.1) = some attempt.1 ∧
      Installed d next key owners (prepare retryPorts again xs) attempt := by
  intro ret s after receipt check previous prepare run
  have link := fun i => PublicReentry.copy_and_view prior old token child select storage box make
    raw owner copy fresh allocated delivered stored free apart [] i nextToken previous
  refine ⟨(link 0).2.2.2.1,fun i => (link i).2.2.2.2.2.2.2.2.2,?_⟩
  unfold run
  cases previous with
  | error => rfl
  | ok xs =>
    let pending := prepare r ops xs
    let current := install d first key before pending
    let slot := current.1.slot
    let owners := current.2
    have initial := install_result d first key before pending
    refine ⟨rfl,initial,?_⟩
    intro t handle
    change current.1.slot.handle = some t at handle
    change Installed d first key before pending current at initial
    have impossible (e) (h : current = (CpuPayload.failed key e,before)) : False := by
      rw [h] at handle; contradiction
    have used : ∃ x, prepare r ops xs = .ok x ∧
        slot = ⟨some key,some t⟩ ∧ owners t = some (issue first.generation (selected (route d))
          x.host (store d x.buffers) x.counts) := by
      unfold Installed at initial
      dsimp only at initial
      unfold pending at initial
      cases h : prepare r ops xs <;> rw [h] at initial
      · exact (impossible _ initial).elim
      rename_i x
      dsimp only at initial
      split at initial <;> try exact (impossible _ initial).elim
      split at initial <;> try exact (impossible _ initial).elim
      split at initial <;> try exact (impossible _ initial).elim
      rw [initial.1] at handle
      cases handle
      exact ⟨x,rfl,initial.1,initial.2.1⟩
    obtain ⟨x,h,same,live⟩ := used
    refine ⟨x,h,live,?_⟩
    change current.1.slot = _ at same
    rw [same]
    intro freed failed observed attempt
    obtain ⟨_,actions,dead,uncharged,zero,answer⟩ := native_rejection limit
      ⟨some key,some t⟩ ⟨true,true,x.counts⟩ primary (converted rows).weights bad freed.reply wrap
    have event := fun why => public_release why key t first.generation x.host (route d)
      (store d x.buffers) x.counts owners release runtime live
    refine ⟨answer,actions,dead,zero,uncharged,event _,fun setup => ?_,?_,install_result d next key owners _⟩
    · rw [event]; rfl
    · unfold observed
      rw [event]; rfl

open Marginal in
theorem marginal (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (t : Nat) (read : Memory)
    (sync : k.sync (selected (route d))
      (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok)
    (boxed : k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
      x.counts) = .ok t) (wrapped : k.wrap t = .ok ())
    (n limit : Nat)
    (head : Int) (tail : List Int)
    (produce : PreparedMarginal → List Nat → Except Refusal Unit) :
    let reg := (install d k key before (.ok x)).2
    let p := readAt d reg read t
    let backend := match d with | .metal => Marginal.Device.metal | .cuda => .cuda
    let state : PreparedMarginal := ⟨n,backend,Observables.masses p n⟩
    let old := ((reg t).map (·.accounting)).getD ⟨0,0⟩
    let out := preparedMarginal limit old (some state) head tail produce
    let buf := x.buffers
    let actual := planes (read k.generation) (buf.client,buf.real,buf.imag,buf.extent)
    (∀ e, out.2 = .error e → out.1 = x.counts) ∧
    ∀ qs, orderedSubset n [] (head :: tail) = .ok qs →
      4 * 2^qs.length ≤ limit → x.counts.estimate + 4 * 2^qs.length ≤ limit →
      x.counts.actual + 4 * 2^qs.length ≤ limit →
      match produce state qs with
        | .error e => out = (x.counts,.error e)
        | .ok _ => out = (⟨x.counts.estimate + 4*2^qs.length,x.counts.actual + 4*2^qs.length⟩,
            .ok ((List.range (2^qs.length)).map
              (reference (fun i => Measurement.pack i qs) (Observables.masses actual n)))) := by
  intro reg p backend state old out buf actual
  obtain ⟨_,_,_,account,data⟩ := borrowed d k key before x t read sync boxed wrapped
  change old = x.counts at account
  unfold out
  rw [account]
  refine ⟨fun e => prepared_error_preserves_counters .f32 _ _ _ _ _ _ e, ?_⟩
  intro qs valid size est act
  cases h : produce state qs with
  | ok u =>
    have bins := prepared_success_same_owner .f32 limit x.counts state head tail qs produce
      valid size est act h
    rw [show state.masses = Observables.masses actual n from congrArg (fun v => Observables.masses v n) data] at bins
    exact bins
  | error e =>
    exact prepared_failure_same_owner .f32 limit x.counts state head tail qs produce
      e h valid size est act

-- The registry is the one after detaching the old owner. Even numeric handle
-- reuse must read the new generation, at the consumer's own index.
open PreparedOwnership in
theorem replacement (d : Backend) (k : Bridge) (old key handle : Nat)
    (changed : old ≠ key) (close : Except Failure Unit) (before : Registry)
    (pending : Except Failure Pending) :
    let current := install d k key before pending
    let actual := installMiss ⟨some old,some handle⟩ key close (fun _ => current.1.result)
    match close with
    | .error e => actual = ⟨{},[.close handle],.error e⟩
    | .ok () =>
      actual.actions = [.close handle,.prepare key] ∧
      Installed d k key before pending current ∧
      (∀ e, current.1.result = .error e →
        actual = ⟨{},[.close handle,.prepare key],.error e⟩) ∧
      ∀ x t, pending = .ok x →
        k.sync (selected (route d)) (x.buffers.client,x.buffers.real,x.buffers.imag) = .ok →
        k.box (issue k.generation (selected (route d)) x.host (store d x.buffers)
          x.counts) = .ok t → k.wrap t = .ok () →
        acquire actual.slot key false none = (current.1.slot,[]) ∧
        ∀ (read : Memory) (i : Nat), i < x.buffers.extent →
          let b := x.buffers
          let p := readAt d current.2 read t
          p.re[i]? = (read k.generation b.client b.real)[i]? ∧
          p.im[i]? = (read k.generation b.client b.imag)[i]? := by
  cases close with
  | error e =>
    exact failed_miss_no_cache _ _ _ _ e (by simp [sourceHit,changed]) rfl
  | ok u =>
    intro current actual
    refine ⟨by simp [actual,installMiss,acquire,sourceHit,changed,detach,sourceDetach,closeActions,Except.isOk,Except.toBool],
      install_result _ _ _ _ _,?_,?_⟩
    · intro e err
      exact failed_miss_no_cache _ _ _ _ e (by simp [sourceHit,changed]) err
    intro x t eq sync boxed wrapped
    subst pending
    obtain ⟨commit,_,_⟩ :=
      ((retained d k key before x k.sync k.runtime sync).2.2 t boxed).2 wrapped
    constructor
    · unfold actual installMiss
      rw [show current.1 = _ from commit]
      simp [acquire,sourceHit,changed,detach,sourceDetach,closeActions,Except.bind,Except.isOk,Except.toBool,Except.toOption]
    · intro read i _ b p
      have same := (borrowed d k key before x t read sync boxed wrapped).2.2.2.2
      unfold p current
      rw [same]
      exact ⟨rfl,rfl⟩

#print axioms replacement

#print axioms marginal
#print axioms estimate
#print axioms install_result
#print axioms retry
end DistributionOwner
