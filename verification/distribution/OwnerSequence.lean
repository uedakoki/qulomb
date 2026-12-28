import OwnerJoin
import CpuOwner

namespace DistributionOwners
open PreparedHandoff PreparedHandoffSource PreparedOwnership PreparedCallTrace
open PublicPairs (Pending)
open WeightedReduction (C)

-- The generation labels the registration attempt, never the handle number.
structure Saved where
  key : Nat
  handle : Nat
  generation : Nat
  state : Pending

def Saved.slot (s : Saved) : Slot := ⟨some s.key,some s.handle⟩
def Saved.payload (route : Route) (s : Saved) :=
  issue s.generation (selected route) s.state.host s.state.buffers s.state.counts

-- The raw boundary is reached after conversion, execution and any fence.
-- Neither the selected entry nor its
-- successor is supplied by the client.
structure Request where
  key : Nat
  pre : Reply
  raw : Nat → Except Failure (Except CoreFailure Pending)
  runtime : Nat
  box : PublicPairs.Payload → Except RuntimeError Nat
  wrap : Nat → Reply
  barrier : Barrier
  limit : Nat
  weights : List C
  reduce : PublicPairs.Payload → Native Failure
  bad : Failure
  result : Reply

variable (route : Route)

def release (q : Request) (s : Saved) :=
  required route s.handle s.generation s.state.host s.state.buffers s.state.counts q.barrier q.runtime

theorem disposal (q : Request) (s : Saved) :
    let reg : Registry := fun t => if t = s.handle then some (s.payload route) else none
    disposeAt reg q.barrier q.runtime s.handle = some (release route q s) := by
  intro reg
  exact (exact_disposal reg route s.handle s.generation s.state.host s.state.buffers
    s.state.counts q.barrier q.runtime (by simp [reg,Saved.payload]) _).mpr rfl

def close (q : Request) (s : Saved) : Reply :=
  let reg : Registry := fun t => if t = s.handle then some (s.payload route) else none
  ((disposeAt reg q.barrier q.runtime s.handle).map Release.reply).getD (.error q.bad)

theorem closed (q : Request) (s : Saved) : close route q s = (release route q s).reply := by
  unfold close
  dsimp only
  rw [disposal route q s]
  rfl

def acquireNew (q : Request) (g key : Nat) : Except Failure Saved :=
  let wrap := fun x : Pending => issue g (selected route) x.host x.buffers x.counts
  let result := CpuPayload.register key (fun _ => none) (q.raw key) (sourceNative q.runtime)
    (fun x => q.box (wrap x)) sourceTranslate q.wrap
  result.1.result.bind fun t => match result.2 t with
    | none => .error q.bad
    | some x => .ok ⟨key,t,g,x⟩

def create (q : Request) (g : Nat) : Except Failure Saved := do
  let built ← q.raw q.key
  let x ← built.mapError (sourceTranslate ∘ sourceNative q.runtime)
  let t ← (q.box (issue g (selected route) x.host x.buffers x.counts)).mapError sourceTranslate
  q.wrap t
  return ⟨q.key,t,g,x⟩

theorem registered (q : Request) (g : Nat) :
    acquireNew route q g q.key = create route q g := by
  unfold acquireNew create CpuPayload.register
  cases q.raw q.key with
  | error => rfl
  | ok built =>
    cases built with
    | error => rfl
    | ok x =>
      simp only [Except.map,nativeReturn,HostStateNumbers.sourcePyO3Return,
        sourceNativeMember,Except.mapError,Bind.bind,Except.bind]
      cases q.box (issue g (selected route) x.host x.buffers x.counts) with
      | error => rfl
      | ok t =>
        dsimp only
        cases q.wrap t with
        | error => rfl
        | ok =>
          simp [installMiss,acquire,sourceHit,detach,sourceDetach,sourceWrapperMember,
            Except.toOption,Except.bind,Pure.pure,Except.pure]

def choose (q : Request) (g : Nat) (old : Option Saved) :=
  let slot := (old.map Saved.slot).getD {}
  let key := sourceOwner slot.key q.key
  match old with
  | none => acquireNew route q g key
  | some s =>
    if sourceHit slot.key slot.handle.isSome key then .ok s
    else (close route q s).bind fun _ => acquireNew route q g key

def selectedFor (q : Request) (g : Nat) : Option Saved → Except Failure Saved
  | none => create route q g
  | some s =>
    if s.key = q.key then .ok s
    else match (release route q s).reply with
      | .error e => .error e
      | .ok () => create route q g

theorem selection (q : Request) (g : Nat) (old : Option Saved) :
    choose route q g old = selectedFor route q g old := by
  cases old with
  | none => exact registered route q g
  | some s =>
    simp only [choose,selectedFor,sourceOwner,closed,registered,sourceHit]
    by_cases hit : s.key = q.key <;> simp [Saved.slot,hit,Except.bind] <;> cases (release route q s).reply <;> rfl

abbrev Response := Option Saved × Except Failure C

def charge (s : Saved) (c : PreparedAccounting.Counters) : Saved :=
  {s with state := {s.state with counts := c}}

def use (q : Request) (s : Saved) : Response :=
  let result := PreparedCallTrace.borrow q.limit s.slot ⟨true,true,s.state.counts⟩
    (q.reduce (s.payload route)) q.weights q.bad (close route q s) q.result
  (result.slot.handle.map fun _ => charge s result.owner.counters,result.value)

-- Cleanup cannot replace the first failed reduction. A wrapper failure
-- occurs outside the protected borrow and therefore retains the charge.
def expected (q : Request) (s : Saved) : Response :=
  let reply := q.reduce (s.payload route)
  match weighted reply q.weights q.bad with
  | .error e => (none,.error e)
  | .ok value =>
    let c := PreparedAccounting.step q.limit s.state.counts ⟨q.weights.length,committed reply⟩
    (some (charge s c.1),q.result.map fun _ => value)

theorem reduced (q : Request) (s : Saved) : use route q s = expected route q s := by
  unfold use expected PreparedCallTrace.borrow
  dsimp only
  cases weighted (q.reduce (s.payload route)) q.weights q.bad with
  | error e => rw [failed_borrow_keeps_primary]; rfl
  | ok value => rfl

def step (q : Request) (g : Nat) (old : Option Saved) : Response :=
  match q.pre with
  | .error e => (old,.error e)
  | .ok () => match choose route q g old with
    | .error e => (none,.error e)
    | .ok s => use route q s

def spec (q : Request) (g : Nat) (old : Option Saved) : Response :=
  match q.pre with
  | .error e => (old,.error e)
  | .ok () => match selectedFor route q g old with
    | .error e => (none,.error e)
    | .ok s => expected route q s

def series {Q S V : Type} (call : Q → Nat → S → S × V) (g : Nat) (s : S) :
    List Q → S × List V
  | [] => (s,[])
  | q::rest =>
    let now := call q g s
    let tail := series call (g+1) now.1 rest
    (tail.1,now.2::tail.2)

theorem single (q : Request) (g : Nat) (s : Option Saved) :
    step route q g s = spec route q g s := by
  simp only [step,spec,selection,reduced]

theorem position {Q S V : Type} (call : Q → Nat → S → S × V)
    (prior rest : List Q) (q : Q) (g : Nat) (s : S) :
    (series call g s (prior ++ q::rest)).2[prior.length]? =
      some (call q (g+prior.length) (series call g s prior).1).2 := by
  induction prior generalizing g s with
  | nil => simp [series]
  | cons x xs ih =>
    simp only [List.cons_append,series,List.length_cons,List.getElem?_cons_succ]
    rw [ih, show g+1+xs.length = g+(xs.length+1) by omega]

theorem sequence (qs : List Request) :
    series (step route) 0 none qs = series (spec route) 0 none qs := by
  have eq : step route = spec route := by
    funext q g s
    exact single route q g s
  rw [eq]

open DistributionOwner (Memory Terms planes device)
open ObservableRoutes (converted completed selected_call)
open PublicPairs (Backend general store)

-- In the completed GPU path only the memory and the admitted preparation
-- boundary remain parameters. Read through the retained generation.
def gpu (d : Backend) (q : Request) (pending : Nat → Except Failure Pending)
    (n : Nat) (read : Memory) (rows : Terms) : Request :=
  {q with
    raw := fun key => (pending key).map fun x =>
      DeviceResources.fenced (PublicPairs.route d) x.buffers q.barrier fun _ =>
        .ok {x with buffers := store d x.buffers}
    weights := (converted rows).weights
    reduce := fun p => match general d p with
      | none => .rejected q.bad
      | some b => completed (device d) n (converted rows).route (planes (read p.generation) b)}

-- The payload passed to boxing agrees with the public preparation core
-- on success and on each synchronization error.
theorem payload (d : Backend) (q : Request) (n g : Nat) (read : Memory) (rows : Terms)
    (x : Pending) :
    ((gpu d q (fun _ => .ok x) n read rows).raw q.key).map
      (fun built => built.map fun y =>
        issue g (selected (PublicPairs.route d)) y.host y.buffers y.counts) =
    .ok (PublicPairs.core d ⟨g,q.runtime,q.barrier,q.box,q.wrap⟩ x) := by
  cases d <;>
    simp only [gpu,Except.map,PublicPairs.core,PublicPairs.propagates,ite_true,
      DeviceResources.fenced,PublicPairs.route,DeviceResources.immediateTarget,Except.bind]
  · cases sourceCore (q.barrier (selected .metal32) (x.buffers.client,x.buffers.real,x.buffers.imag)) <;> rfl
  · cases sourceCore (q.barrier (selected .cuda32) (x.buffers.client,x.buffers.real,x.buffers.imag)) <;> rfl

def retained (s : Saved) (read : Memory) :=
  let b := s.state.buffers
  planes (read s.generation) (b.client,b.real,b.imag,b.extent)

theorem value (d : Backend) (q : Request) (pending : Nat → Except Failure Pending)
    (n : Nat) (read : Memory) (rows : Terms) (s : Saved)
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w)
    (re : (retained s read).re.length = 2^n) (im : (retained s read).im.length = 2^n) :
    (use (PublicPairs.route d) (gpu d q pending n read rows) s).2 =
      q.result.map fun _ => WeightedReduction.reference
        ((rows.map Prod.fst).map fun w =>
          (PauliReduction.term (retained s read).amplitude (List.range (2^n)) w,0))
        (rows.map Prod.snd) := by
  have h := (selected_call (device d) n q.limit s.key rows s.slot (.error q.bad)
    (.error q.bad) (fun _ => ⟨true,true,s.state.counts⟩) (fun _ => retained s read)
    q.bad (close (PublicPairs.route d) q s) q.result legal (.ok s.handle)
    (by simp [Saved.slot,sourceHit]) (by intro _ _; exact ⟨by cases d <;> rfl,re,im⟩)).1
  have result := congrArg (·.value) h
  simp [invoke,Saved.slot,same_identity_reuses,sourceHit,Except.bind] at result
  rw [List.map_map]
  cases d <;> exact result

-- One vector estimator. A closed instance is distinct from an open
-- instance without a cached handle, including after a failed close.
inductive Life where
  | live (cached : Option Saved)
  | ended

inductive Command where
  | estimate (q : Request)
  | zero (pre : Reply) (sync : Barrier) (runtime : Nat)
      (convert : Except Failure Nat) (wrap : C → Reply)
  | shutdown (sync : Barrier) (runtime : Nat)

abbrev Answer := Except Failure (Option C)

def registry (s : Saved) : Registry :=
  fun h => if h = s.handle then some (s.payload route) else none

def perform (cmd : Command) (g : Nat) (life : Life) : Life × Answer :=
  match life,cmd with
  | .ended,.shutdown _ _ => (.ended,.ok none)
  | .ended,_ => (.ended,.error sourceClosed)
  | .live old,.estimate q =>
    let now := step route q g old
    (.live now.1,now.2.map some)
  | .live old,.zero pre sync runtime convert wrap =>
    match pre with
    | .error e => (life,.error e)
    | .ok () =>
      let reg := fun h => old.bind fun s => registry route s h
      let out := DistributionCpuOwner.empty ((old.map Saved.slot).getD {}) reg sync runtime convert wrap
      (.live (old.filter fun _ => out.1.handle.isSome),
        (out.2.getD (.error sourceClosed)).map some)
  | .live none,.shutdown _ _ => (.ended,.ok none)
  | .live (some s),.shutdown sync runtime =>
    match PreparedHandoff.observe .close s.slot (registry route s) sync runtime with
    | none => (.live (some s),.error sourceClosed)
    | some out => (if out.closed then .ended else .live none,out.answer.map fun _ => none)

def cleanup (old : Option Saved) (sync : Barrier) (runtime : Nat) : Reply :=
  match old with
  | none => .ok ()
  | some s => (required route s.handle s.generation s.state.host s.state.buffers
      s.state.counts sync runtime).reply

def contractFor (cmd : Command) (g : Nat) (life : Life) : Life × Answer :=
  match cmd with
  | .shutdown sync runtime =>
    (.ended,match life with
      | .ended => .ok none
      | .live old => (cleanup route old sync runtime).map fun _ => none)
  | .estimate q => match life with
    | .ended => (.ended,.error sourceClosed)
    | .live old =>
      let now := spec route q g old
      (.live now.1,now.2.map some)
  | .zero pre sync runtime convert wrap => match life with
    | .ended => (.ended,.error sourceClosed)
    | .live old => match pre with
      | .error e => (life,.error e)
      | .ok () => (.live none,do
        cleanup route old sync runtime
        let _ ← convert
        wrap (0,0)
        return some (0,0))

theorem lifetime (cmds : List Command) :
    series (perform route) 0 (.live none) cmds = series (contractFor route) 0 (.live none) cmds := by
  suffices perform route = contractFor route by rw [this]
  funext cmd g life
  cases life with
  | ended => cases cmd <;> rfl
  | live old =>
    cases cmd with
    | estimate q => simp only [perform,contractFor,single]
    | shutdown sync runtime =>
      cases old with
      | none => rfl
      | some s =>
        simp only [perform,contractFor,Saved.slot]
        rw [public_release .close s.key s.handle s.generation s.state.host route
          s.state.buffers s.state.counts (registry route s) sync runtime (by simp [registry,Saved.payload])]
        rfl
    | zero pre sync runtime convert wrap =>
      cases pre with
      | error => rfl
      | ok u =>
        cases u
        cases old with
        | none =>
          simp only [perform,contractFor,Option.map_none,Option.getD_none,
            DistributionCpuOwner.uncached,cleanup]
          cases convert <;> cases wrap (0,0) <;> rfl
        | some s =>
          simp only [perform,contractFor,Option.map_some,Option.getD_some,Option.bind_some,Saved.slot]
          rw [DistributionCpuOwner.empty_call s.key s.handle s.generation s.state.host
            s.state.buffers s.state.counts route _ sync runtime convert wrap
            (by simp [registry,Saved.payload])]
          simp only [cleanup]
          cases (required route s.handle s.generation s.state.host s.state.buffers
            s.state.counts sync runtime).reply <;> cases convert <;> cases wrap (0,0) <;> rfl

open HostStateNumbers NativeLeaseHandoff PublicationLeases CpuContinuation

-- The native receiver identifies a publication. The estimator identity is
-- the Python state, not that receiver, a lease token or a buffer number.
def returned (s : Ledger Rows) (old : Nat → Option Nat) (token : Nat)
    (box : Rows → Except Failure Nat) (wrap : Nat → Reply) (raw : Except Failure Rows) :
    Except Failure (Option Rows) :=
  let issued := sourceReturnedNative box wrap raw
  let next := deliveredPublication s token raw issued
  let owners := registerNative old s.published.length issued
  issued.map fun receiver => (owners receiver).bind fun g => next.published[g]?

theorem registered_input (s : Ledger Rows) (old : Nat → Option Nat) (token : Nat)
    (box : Rows → Except Failure Nat) (wrap : Nat → Reply) (raw : Except Failure Rows)
    (fresh : s.leases token = none)
    (allocated : ∀ payload who, box payload = .ok who → old who = none) :
    let issued := sourceReturnedNative box wrap raw
    let next := deliveredPublication s token raw issued
    let input := returned s old token box wrap raw
    match issued with
    | .error e => input = .error e ∧ next = s ∧ registerNative old s.published.length issued = old
    | .ok who => ∃ xs, raw = .ok xs ∧ input = .ok (some xs) ∧
        registerNative old s.published.length issued who = some s.published.length ∧
        (∀ child (select : Nat → Nat) (events : List (Event Rows Failure)),
          (∀ e ∈ events, keeps child e) → next.leases child = none →
          let held := next.update (.derive token child select : Event Rows Failure)
            |>.update (.release token : Event Rows Failure)
          ∀ i, PublicationLeases.read (fun ys j => ys[j]?) (events.foldl Ledger.update held) child i =
            (xs[select i]?).map fun x => ⟨s.published.length,.readOnly,x⟩) := by
  intro issued next input
  cases h : issued with
  | error e =>
    obtain ⟨unchanged,reg⟩ := delivery_failure_unpublished s token old raw box wrap e h
    refine ⟨?_,unchanged,by rw [← h]; exact reg⟩
    unfold input returned
    rw [show sourceReturnedNative box wrap raw = _ from h]
    rfl
  | ok who =>
    obtain ⟨reg,_,xs,orig,payload,parent⟩ :=
      delivered_owner_registered s token old raw box wrap who fresh allocated h
    refine ⟨xs,orig,?_,by rw [← h]; exact reg,?_⟩
    · change issued.map (fun owner => (registerNative old s.published.length issued owner).bind
        fun g => next.published[g]?) = _
      generalize eq : registerNative old s.published.length issued = owners
      rw [h]
      have found : owners who = some s.published.length := by rw [← eq]; exact reg
      simp only [Except.map,found,Option.bind_some]
      exact congrArg Except.ok payload
    · intro child select events safe free held i
      have live : Live next token ⟨s.published.length,id⟩ :=
        ⟨parent,List.getElem?_eq_some_iff.mp payload |>.choose⟩
      obtain ⟨retainedChild,same⟩ := read_descendant_after_parent_release
        (E := Failure) next _ live free select (fun ys j => ys[j]?) i
      rw [old_view held child _ retainedChild events safe, same,
        read_bound next token _ xs parent payload]
      rfl

-- The only input to validation and splitting is the registered result.
-- A conversion rejection cannot select the fallback width for execution.
def fromRows (d : Backend) (ops : PublicPairs.Work) (circuit bits : Nat)
    (rn : Rat → Rat) (ports : AcceptedBranches.Ports Failure)
    (reject : AcceptedBranches.Failure Failure → Failure) (xs : Rows) :=
  ((AcceptedBranches.prepare rn ports bits .f32 xs).mapError reject).bind
    (PublicPairs.dispatch d ops circuit (ports.conversion.toOption.getD 0))

open AcceptedBranches (castPair validate allocate)
open CpuReturnReentry (narrowImage)

-- Expose the width and both planes passed to preparation. Nothing about
-- device execution is required to establish this call or its first refusal.
theorem dispatch_input (d : Backend) (ops : PublicPairs.Work) (circuit bits : Nat)
    (rn : Rat → Rat) (p : AcceptedBranches.Ports Failure)
    (reject : AcceptedBranches.Failure Failure → Failure) (xs : Rows) :
    let v := xs.map (castPair (narrowImage .f32))
    let rejectOriginal := fun e => Except.error (reject (.original e))
    fromRows d ops circuit bits rn p reject xs =
      match p.conversion with
      | .error e => rejectOriginal e
      | .ok n => match p.backend with
        | .error e => rejectOriginal e
        | .ok () => match p.copy with
          | .error e => rejectOriginal e
          | .ok () =>
            if n ≥ bits then .error (reject (.qubitCountTooLarge n))
            else if validate rn .f32 n v ≠ .accepted then
              .error (reject (.invalidInput (validate rn .f32 n v)))
            else match allocate p .f32 bits v.length with
              | .error e => .error (reject e)
              | .ok () => PublicPairs.dispatch d ops circuit n (v.map Prod.fst,v.map Prod.snd) := by
  intro v rejectOriginal
  unfold fromRows AcceptedBranches.prepare
  cases p.conversion with
  | error => rfl
  | ok n =>
    cases p.backend with
    | error => rfl
    | ok =>
      cases p.copy with
      | error => rfl
      | ok =>
        by_cases width : n < bits
        · by_cases valid : validate rn .f32 n v = .accepted
          · unfold v at valid ⊢
            simp only [Except.mapError,Except.bind,AcceptedBranches.request,width,
              AcceptedBranches.prec,valid,ite_true,ite_false,
              Nat.not_le.mpr width,AcceptedBranches.split_exact,List.nil_append,
              Except.toOption,Option.getD]
            cases allocate p .f32 bits (xs.map (castPair (narrowImage .f32))).length <;> rfl
          · simp [Except.mapError,Except.bind,AcceptedBranches.request,width,
              Nat.not_le.mpr width,valid,v] at *
        · simp [Except.mapError,Except.bind,AcceptedBranches.request,width,Nat.le_of_not_gt width]

#print axioms dispatch_input
-- All prior attempts, including failures and replacements, determine the
-- slot. The shape condition applies only if this call reaches reduction.
def At (d : Backend) (q : Request) (pending : Nat → Except Failure Pending)
    (n : Nat) (read : Memory) (rows : Terms) (prior rest : List Command) : Prop :=
    let r := PublicPairs.route d
    let call := gpu d q pending n read rows
    let before := (series (perform r) 0 (.live none) prior).1
    let answer := (series (perform r) 0 (.live none) (prior ++ .estimate call::rest)).2[prior.length]?
    match before with
    | .ended => answer = some (.error sourceClosed)
    | .live old =>
      match q.pre with
      | .error e => answer = some (.error e)
      | .ok () => match selectedFor r call prior.length old with
        | .error e => answer = some (.error e)
        | .ok s =>
          (retained s read).re.length = 2^n → (retained s read).im.length = 2^n →
          answer = some (q.result.map fun _ => some (WeightedReduction.reference
            ((rows.map Prod.fst).map fun w =>
              (PauliReduction.term (retained s read).amplitude (List.range (2^n)) w,0))
            (rows.map Prod.snd)))

theorem at_request (d : Backend) (q : Request) (pending : Nat → Except Failure Pending)
    (n : Nat) (read : Memory) (rows : Terms) (prior rest : List Command)
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w) :
    At d q pending n read rows prior rest := by
  unfold At
  intro r call before answer
  unfold answer
  rw [position,Nat.zero_add]
  unfold before
  cases (series (perform r) 0 (.live none) prior).1 with
  | ended => rfl
  | live old =>
    simp only [perform,step,selection,show call.pre = q.pre from rfl]
    cases q.pre with
    | error => rfl
    | ok u =>
      cases u
      cases selectedFor r call prior.length old with
      | error => rfl
      | ok s =>
        intro re im
        dsimp only
        rw [value d q pending n read rows s legal re im]
        cases q.result <;> rfl

-- A failed delivery never reaches the estimator. On a hit the state
-- identity selects the retained planes; only a miss forces preparation.
theorem from_publication (s : Ledger Rows) (old : Nat → Option Nat) (token : Nat)
    (box : Rows → Except Failure Nat) (wrap : Nat → Reply) (raw : Except Failure Rows)
    (fresh : s.leases token = none)
    (allocated : ∀ payload who, box payload = .ok who → old who = none)
    (d : Backend) (q : Request) (ops : PublicPairs.Work) (circuit bits : Nat)
    (rn : Rat → Rat) (ports : AcceptedBranches.Ports Failure)
    (reject : AcceptedBranches.Failure Failure → Failure)
    (n : Nat) (read : Memory) (rows : Terms) (prior rest : List Command)
    (legal : ∀ w ∈ (converted rows).route.requestedWords, PreparedGpuAction.admitted w) :
    let prepare := fromRows d ops circuit bits rn ports reject
    let loaded := (returned s old token box wrap raw).map (Option.map prepare)
    match sourceReturnedNative box wrap raw with
    | .error e => loaded = .error e
    | .ok _ => ∃ xs, raw = .ok xs ∧ loaded = .ok (some (prepare xs)) ∧
        At d q (fun _ => prepare xs) n read rows prior rest := by
  intro prepare loaded
  have h := registered_input s old token box wrap raw fresh allocated
  dsimp only at h
  cases ret : sourceReturnedNative box wrap raw with
  | error e =>
    rw [ret] at h
    unfold loaded
    rw [h.1]
    rfl
  | ok who =>
    rw [ret] at h
    obtain ⟨xs,orig,input,_⟩ := h
    refine ⟨xs,orig,?_,at_request _ _ _ _ _ _ _ _ legal⟩
    unfold loaded
    rw [input]
    rfl

#print axioms registered_input
#print axioms from_publication
#print axioms lifetime
#print axioms at_request
#print axioms payload
#print axioms disposal
#print axioms sequence
end DistributionOwners
