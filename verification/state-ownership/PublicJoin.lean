namespace PublicReentry
open CpuReturnReentry CpuContinuation CpuPayload PreparedHandoff PreparedHandoffSource
open PreparedAccounting (Counters)
open AcceptedBranches (Ports producer erase prec allocate)

def route : Precision → Route
  | .f32 => .cpu32
  | .f64 => .cpu64

abbrev K (C N : Type) := Calls Failure C N Buffers Counters

-- A retry is enabled by the observed open, detached slot only.
def resume (after : Observation) (attempt : Setup Failure) : Option (Setup Failure) :=
  if after.closed then none else if after.slot = {} then some attempt else none

open AcceptedBranches (branches)

theorem linked {C N T V : Type} (k : K C N) (rn : Rat → Rat) (r : Ports Failure)
    (bits n key circuit : Nat) (p : Precision) (c : Check Failure) (raw : Rows)
    (v : AcceptedBranches.Vector p) (previous : Rows)
    (checked : checkedReturn p (producer rn bits n p c) raw = .ok (erase v))
    (argument : previous = widenRows p (erase v))
    (g : Gates Failure Counters T) (sync : Barrier) (runtime : Nat)
    (ledger : PublicationLeases.Ledger Rows) (old publishedToken : Nat) (view : PublicationLeases.Lease)
    (live : PublicationLeases.Live ledger old view) (free : ledger.leases publishedToken = none)
    (i : Nat) :
    let x := ((erase v).map Prod.fst,(erase v).map Prod.snd)
    let q : Request := ⟨circuit,n,p,x,true⟩
    let input := AcceptedBranches.prepare rn r bits p previous
    let s := fresh k key circuit n p input
    let published := ledger.update (.publish publishedToken (.ok previous) : PublicationLeases.Event Rows Failure)
    let sample := fun (xs : Rows) (j : Nat) => xs[j]?
    published.published[ledger.published.length]? = some previous ∧
    PublicationLeases.read sample published old i = PublicationLeases.read sample ledger old i ∧
    input = branches r bits n p v ∧
    (∀ e, branches r bits n p v = .error e → s.1 = failed key (reject k e) ∧ borrow s g = none) ∧
    (∀ err, s.1.result = .error err → s.1 = failed key err ∧ borrow s g = none) ∧
    (r.conversion = .ok n → r.backend = .ok () → r.copy = .ok () →
      allocate r (prec p) bits (2^n) = .ok () →
      input = .ok x ∧
      (∀ (plan : Plan q) (a : Counters) (state : Buffers) (t : Nat),
        k.newNoReadback q = .ok plan → k.account plan = .ok a →
        k.execute plan = .ok state →
        k.box (issue k.generation .cpu plan.host state a) = .ok t → k.wrap t = .ok () →
        s.1 = ⟨⟨some key,some t⟩,[.prepare key],.ok t⟩ ∧
        s.1.slot.handle.bind s.2 = some (issue k.generation .cpu plan.host state a) ∧
        borrow s g = some (g.parse.bind fun ts =>
          (g.validate plan.host ts).bind fun _ => (g.preflight a ts).map fun _ => (state,ts)) ∧
        (∀ (reduce : Buffers × T → Except Failure V) e,
          (borrow s g).map (fun result => result.bind reduce) = some (.error e) →
          ∃ after, observe (.borrowed e) s.1.slot s.2 sync runtime = some after ∧
            after.answer = .error e ∧ after.slot = {} ∧
            after.release = required (route p) t k.generation plan.host state a sync runtime ∧
            (∀ (next : K C N) (nextPlan : Plan q) (b : Counters) (out : Buffers) (u : Nat),
              next.newNoReadback q = .ok nextPlan → next.account nextPlan = .ok b →
              next.execute nextPlan = .ok out →
              next.box (issue next.generation .cpu nextPlan.host out b) = .ok u →
              next.wrap u = .ok () →
              let retry := fresh next key circuit n p input
              resume after retry.1 = some ⟨⟨some key,some u⟩,[.prepare key],.ok u⟩ ∧
              retry.1.slot.handle.bind retry.2 =
                some (issue next.generation .cpu nextPlan.host out b) ∧
              borrow retry g = some (g.parse.bind fun ts =>
                (g.validate nextPlan.host ts).bind fun _ =>
                  (g.preflight b ts).map fun _ => (out,ts)))))) := by
  intro x q input s published sample
  have first : input = branches r bits n p v := by
    unfold input
    rw [AcceptedBranches.reentry rn r bits n p c raw v previous checked argument]

  refine ⟨(PublicationLeases.new_publication (E := Failure) ledger free previous).1,
    PublicationLeases.old_view ledger old view live
      [(.publish publishedToken (.ok previous) : PublicationLeases.Event Rows Failure)]
      (by simp [PublicationLeases.keeps]) sample i, first, ?_, ?_, ?_⟩
  · intro e h
    have eq : s.1 = failed key (reject k e) := by unfold s; rw [first,h]; rfl
    exact ⟨eq, by unfold borrow; rw [eq]; rfl⟩
  · intro err h
    have eq : s.1 = failed key err := by
      unfold s fresh register at h ⊢
      exact failed_miss_no_cache {} key (.ok ()) _ err rfl h
    exact ⟨eq, by unfold borrow; rw [eq]; rfl⟩
  · intro hc hb hi ha
    have accepted := AcceptedBranches.reentry rn r bits n p c raw v previous checked argument
    simp only [branches,hc,hb,hi,ite_true,ha,Except.map] at accepted
    refine ⟨accepted, ?_⟩
    intro plan a state t hp hac he boxed wrapped
    obtain ⟨commit,owner,used⟩ := sameCall k rn r bits n key circuit p c raw v previous
      checked argument hc hb hi ha plan a state t hp hac he boxed wrapped g
    refine ⟨commit,owner,used,?_⟩
    intro reduce e _failure
    have installed : s.1 = ⟨⟨some key,some t⟩,[.prepare key],.ok t⟩ := commit
    have reg : s.2 t = some (issue k.generation .cpu plan.host state a) := by
      change s.1.slot.handle.bind s.2 = _ at owner
      rw [show s.1.slot.handle = some t by rw [installed]] at owner
      exact owner
    have receipt : s.2 t = some (issue k.generation (selected (route p)) plan.host state a) := by
      cases p <;> exact reg
    have release := public_release (.borrowed e) key t k.generation plan.host (route p)
      state a s.2 sync runtime receipt
    refine ⟨contract (.borrowed e) (required (route p) t k.generation plan.host state a sync runtime), by rw [show s.1.slot = ⟨some key,some t⟩ by rw [installed]]; exact release, rfl, rfl, rfl, ?_⟩
    intro next nextPlan b out u np na ne nb nw retry
    obtain ⟨again,registered,borrowed⟩ := sameCall next rn r bits n key circuit p c raw v previous
      checked argument hc hb hi ha nextPlan b out u np na ne nb nw g
    have installedAgain : retry.1 = ⟨⟨some key,some u⟩,[.prepare key],.ok u⟩ := again
    exact ⟨by rw [installedAgain]; rfl, registered, borrowed⟩

open PreparedOwnership in
theorem cache_lifetime (owners : Registry) (device : Route) (key other handle g host : Nat)
    (different : key ≠ other) (b : Buffers) (a : Counters) (barrier : Barrier) (runtime : Nat)
    (registered : owners handle = some (issue g (selected device) host b a))
    (attempt : Setup Failure) (primary : Failure) :
    let slot : Slot := ⟨some key, some handle⟩
    let run := fun why => observe why slot owners barrier runtime
    let release := required device handle g host b a barrier runtime
    acquire slot key false none = (slot, []) ∧
    acquire slot other false none = ({}, [.close handle]) ∧
    run .close = some ⟨true, {}, release, release.reply⟩ ∧
    (run .close).bind (fun after => resume after attempt) = none ∧
    run (.borrowed primary) = some ⟨false, {}, release, .error primary⟩ ∧
    (run (.borrowed primary)).bind (fun after => resume after attempt) = some attempt := by
  intro slot run release
  have eq := fun why => public_release why key handle g host device b a owners barrier runtime registered
  refine ⟨same_identity_reuses _ _ _ _, failed_release_detaches _ _ _ different _,
    eq .close, ?_, eq (.borrowed primary), ?_⟩
  · unfold run slot
    rw [eq]; rfl
  · unfold run slot
    rw [eq]; rfl

#print axioms cache_lifetime
#print axioms linked
end PublicReentry

namespace PublicReentry
open CpuReturnReentry CpuContinuation AcceptedBranches PublicationLeases

-- The circuit specification relates each prefix to the next state. A refusal
-- has no successor, so even a later successful gate cannot hide the error.
inductive Path (action : G → S → Except E S → Prop) :
    List G → S → Except E S → Prop where
  | done : Path action [] x (.ok x)
  | stop : action g x (.error e) → Path action (g :: gs) x (.error e)
  | next : action g x (.ok y) → Path action gs y result → Path action (g :: gs) x result

theorem execute_once (step : S → G → Except E S)
    (action : G → S → Except E S → Prop)
    (localStep : ∀ g x result, action g x result → step x g = result)
    (path : Path action gates input result) :
    gates.foldlM step input = result := by
  induction path with
  | done => rfl
  | stop h => rw [List.foldlM_cons, localStep _ _ _ h]; rfl
  | next h _ ih => rw [List.foldlM_cons, localStep _ _ _ h]; exact ih

-- The source reader supplies the two arms of the public evaluator.
-- Return projection

-- The dependencies expose effects only. Qulomb chooses the arguments,
-- evaluation order, repair branch and whether a result can be published.
structure Adapter (G Circuit E : Type) where
  convert : List G → Except E Circuit
  copy : Precision → Rows → Except E Unit
  simulator : Precision → Except E Unit
  run : Circuit → Rows → Except E Rows
  asArray : Rows → Except E Unit
  construct : Nat → Rows → Except E Unit

def evaluate (a : Adapter G Circuit E) (n : Nat) (p : Precision) (c : Check E)
    (gates : List G) (previous : Rows) (reusable : Bool) : Except E Rows := do
  let circuit ← a.convert gates
  a.copy p previous
  a.simulator p
  let values ← deliver reusable p c (a.run circuit (previous.map (castPair (narrowImage p))))
  a.asArray values
  a.construct n values
  return values

theorem nonempty (a : Adapter G Circuit E) (n : Nat) (g : G) (gs : List G)
    (p : Precision) (old : Vector p) (c : Check E) (reusable : Bool)
    (ledger : Ledger Rows) (token fresh : Nat) (view : Lease)
    (live : Live ledger token view) (free : ledger.leases fresh = none)
    (prior : ledger.published[view.generation]? = some (widenRows p (erase old))) :
    let previous := widenRows p (erase old)
    let reply := evaluate a n p c (g :: gs) previous reusable
    let next := ledger.update (.publish fresh reply)
    (reply = match a.convert (g :: gs) with
      | .error e => .error e
      | .ok circuit => match a.copy p previous with
        | .error e => .error e
        | .ok _ => match a.simulator p with
          | .error e => .error e
          | .ok _ => match a.run circuit (erase old) with
            | .error e => .error e
            | .ok raw => match (if reusable then checkedReturn p c raw else .ok raw) with
              | .error e => .error e
              | .ok v =>
                let y := widenRows p v
                match a.asArray y with
                | .error e => .error e
                | .ok _ => match a.construct n y with
                  | .error e => .error e
                  | .ok _ => .ok y) ∧
    (∀ e, reply = .error e → next = ledger) ∧
    (∀ y, reply = .ok y → next.published[ledger.published.length]? = some y ∧
      next.leases fresh = some ⟨ledger.published.length, id⟩) ∧
    (∀ i, read (fun xs j => xs[j]?) next token i =
      ((widenRows p (erase old))[view.select i]?).map
        (fun x => ⟨view.generation, .readOnly, x⟩)) := by
  intro previous reply next
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold reply evaluate
    have eq : previous.map (castPair (narrowImage p)) = erase old := copied p old
    rw [eq]
    cases a.convert (g :: gs) with
    | error => rfl
    | ok circuit =>
      cases a.copy p previous with
      | error => rfl
      | ok =>
        cases a.simulator p with
        | error => rfl
        | ok =>
          simp only [Bind.bind, Except.bind]
          cases a.run circuit (erase old) with
          | error => cases reusable <;> rfl
          | ok raw =>
            cases reusable with
            | false =>
              cases ha : a.asArray (widenRows p raw) <;>
                cases hc : a.construct n (widenRows p raw) <;>
                simp [deliver, Except.map, ha, hc, Pure.pure, Except.pure]
            | true =>
              cases h : checkedReturn p c raw with
              | error => simp [deliver, finish, Except.map, Except.bind, h]
              | ok v =>
                cases ha : a.asArray (widenRows p v) <;>
                  cases hc : a.construct n (widenRows p v) <;>
                  simp [deliver, finish, Except.map, Except.bind, h, ha, hc, Pure.pure, Except.pure]
  · intro e h
    unfold next
    rw [h]; rfl
  · intro y h
    unfold next
    rw [h]
    exact new_publication ledger free y
  · intro i
    exact (old_view ledger token view live [.publish fresh reply]
      (by simp [keeps]) (fun xs j => xs[j]?) i).trans
      (read_bound ledger token view _ live.1 prior _ _)

theorem bounded_reentry (rn : Rat → Rat) (bits n : Nat) (p : Precision)
    (c : Check E) (r : Ports E) (raw : Rows) (v : Vector p)
    (order : Reusable.orderedFinite c.decode)
    (near : ∀ q, c.round q < Reusable.sourceInfinity64 →
      Reusable.nearestCode c.decode q (c.round q))
    (success : checkedReturn p (producer rn bits n p c) raw = .ok (erase v)) :
    let check := producer rn bits n p c
    let previous := widenRows p (erase v)
    deliver true p check (.ok raw) = .ok previous ∧
    checkedReturn p check (erase v) = .ok (erase v) ∧
    ((check.accepted raw = true ∧ erase v = raw) ∨
      (check.accepted raw = false ∧ (erase v).length = raw.length ∧
       ((changes check raw (erase v)).map Reusable.exactChange).sum ≤ delta p * delta p)) ∧
    prepare rn r bits p previous = branches r bits n p v := by
  intro check previous
  obtain ⟨_,fixed,bound⟩ := returned p check raw (erase v) order near success
  refine ⟨?_,fixed,bound,?_⟩
  · change (checkedReturn p (producer rn bits n p c) raw).map (widenRows p) = _
    rw [success]; rfl
  · rw [reentry rn r bits n p c raw v previous success rfl]


open NativeLeaseHandoff HostStateNumbers

-- A storage lookup records its receiver even when two generations have equal rows.
structure ExportData where
  source : Nat
  rows : Rows

def exports (storage : Nat → Rows) (owner copy : Nat) :=
  let data := fun who => ExportData.mk who (storage who)
  let view := sourceReadonlyView data Prod.mk id owner
  ((copy, data owner), view)

theorem copy_and_view (prior : Ledger Rows) (old : Nat → Option Nat)
    (token child : Nat) (select : Nat → Nat) (storage : Nat → Rows)
    (box : Rows → Except E Nat) (wrap : Nat → Except E Unit) (raw : Except E Rows)
    (owner copy : Nat) (fresh : prior.leases token = none)
    (allocated : ∀ payload who, box payload = .ok who → old who = none)
    (delivered : sourceReturnedNative box wrap raw = .ok owner)
    (stored : ∀ xs, raw = .ok xs → storage owner = xs)
    (free : (deliveredPublication prior token raw (sourceReturnedNative box wrap raw)).leases child = none)
    (apart : owner ≠ copy) (edits : List Rows) (i : Nat)
    (nextToken : Nat) (nextResult : Except E Rows) :
    let ret := sourceReturnedNative box wrap raw
    let registry := registerNative old prior.published.length ret
    let s := deliveredPublication prior token raw ret
    let after := s.update (.derive token child select : Event Rows Unit)
      |>.update (.release token : Event Rows Unit)
    let receipt := (exports storage owner copy).1
    let view := (exports storage owner copy).2
    let written := edits.foldl (fun mem xs => PublicHostNumbers.edit mem receipt.1 xs)
      (PublicHostNumbers.edit storage receipt.1 receipt.2.rows)
    receipt = (copy, ⟨owner, storage owner⟩) ∧
    view.1.source = owner ∧ view.2 = owner ∧
    registry receipt.2.source = some prior.published.length ∧
    registry view.1.source = some prior.published.length ∧
    registry view.2 = some prior.published.length ∧
    (∀ other, old other ≠ none → registry other = old other) ∧
    after.leases child = some ⟨prior.published.length, id ∘ select⟩ ∧
    written owner = storage owner ∧
    read (fun xs j => xs[j]?) (after.update (.publish nextToken nextResult)) child i =
      (view.1.rows[select i]?).map
        (fun x => ⟨prior.published.length, .readOnly, x⟩) := by
  intro ret registry s after receipt view written
  obtain ⟨reg,keepOld,xs,hx,source,parent⟩ := delivered_owner_registered prior token old
    raw box wrap owner fresh allocated delivered
  have live : Live s token ⟨prior.published.length,id⟩ := by
    refine ⟨parent, ?_⟩
    simp [s, ret, deliveredPublication, delivered, hx, Ledger.update, fresh]
  obtain ⟨held,sameRead⟩ := read_descendant_after_parent_release (E := Unit) s _ live free
    select (fun xs j => xs[j]?) i
  have keep (mem : Nat → Rows) : edits.foldl
      (fun m xs => PublicHostNumbers.edit m copy xs) mem owner = mem owner := by
    induction edits generalizing mem with
    | nil => rfl
    | cons _ _ ih => simp [ih, PublicHostNumbers.edit, apart]
  have same : written owner = storage owner := by
    simp only [written, receipt, exports, keep]
    simp [PublicHostNumbers.edit, apart]
  refine ⟨rfl,rfl,rfl,reg,reg,reg,keepOld,held.1,same,?_⟩
  have survives := old_view after child _ held [.publish nextToken nextResult]
    (by simp [keeps]) (fun xs j => xs[j]?) i
  refine survives.trans ?_
  change read _ after child i = ((storage owner)[select i]?).map _
  rw [stored xs hx]
  exact sameRead.trans (read_bound s token _ xs parent source _ _)

#print axioms nonempty
#print axioms bounded_reentry
#print axioms copy_and_view
end PublicReentry
