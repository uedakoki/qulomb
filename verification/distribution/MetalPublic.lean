import MetalSample
import PublicInitial

namespace DistributionPublic
open MetalAction MetalEntry MetalOrigin MetalInterval DistributionPlan DistributionRun
open DistributionMetalBorrow TerminalPayload InitialStateHandoff
noncomputable section

-- One immutable native circuit, ordinary 64-bit Metal builds.
structure Body where
  n : Nat
  gates : List Source

inductive Mode where
  | run | unfused | compact (shots seed : Int)

def key : Mode → Key
  | .run => ⟨true,true,false⟩
  | .unfused => ⟨false,false,false⟩
  | .compact _ _ => ⟨true,true,true⟩

inductive Error where
  | shots | seed | basisProtocol | basis (index len : Nat) | width (n : Nat)
  | invalidCircuit | invalidInput | unsupported | samplerWidth | shotLimit | vector (why : Outcome) | native (why : Fault)

inductive Initial where
  | zero | basis (index : Int) | vector (dtype : Precision) (xs : DecodedInput)

structure Args where
  mode : Mode
  circuit : Except Error Unit
  initial : Except Error Initial
  reserve : Bool → Nat → Except Error Unit
  layout : Nat → Nat → Except Error Unit
  validate : List Source → Except Error Unit
  capability : Bool → List Source → Except Error Unit
  extra : Mode → Except Error Unit
  allocate : Key → Except Error Unit
  rt : Runtime
  storage : Storage
  generation : Nat
  round : Rat → Rat
  log : Rat → Rat

def split (rn : Rat → Rat) (q : Args) (n : Nat) (init : Initial) : Except Error Unit := do
  match init with
  | .zero => pure ()
  | .basis i => if i < 0 ∨ i > 2^63-1 then throw .basisProtocol else pure ()
  | .vector dtype xs =>
    if n ≥ 64 then throw (.width n)
    let verdict := validateInput rn dtype (2^n) xs
    if verdict ≠ .accepted then throw (.vector verdict)
    if dtype ≠ .f32 then throw (.vector .precision)
    if xs.length * 4 ≥ 2^64 then throw (.native (.overflow "initial state length * f32 size"))
    let _ ← HostSnapshot.reservePlanes false (fun _ => xs.length) q.reserve

def start (n : Nat) : Initial → Except Error (Start (2^n))
  | .zero => .ok .zero
  | .basis i => if h : i.toNat < 2^n then .ok (.basis ⟨_,h⟩)
                else .error (.basis i.toNat (2^n))
  | .vector _ xs =>
    let atIndex := fun i : Fin (2^n) => (xs[i.val]?.join).getD (0,0)
    .ok (.vector (fun i => (atIndex i).1) (fun i => (atIndex i).2))

def enter (rn : Rat → Rat) (body : Body) (q : Args) : Except Error (Option (Start (2^body.n))) := do
  if let .compact shots seed := q.mode then
    if shots < 0 ∨ shots > 2^63-1 then throw .shots
    if seed < 0 ∨ seed ≥ 2^32 then throw .seed
  q.circuit
  let init ← q.initial
  split rn q body.n init
  if let .compact shots _ := q.mode then
    if body.n ≥ 64 then throw (.width body.n)
    if shots ≥ 2^32 then throw .shotLimit
    if body.n > 32 then throw .samplerWidth
    if shots = 0 then return none
    q.layout body.n shots.toNat
  q.validate body.gates
  if body.n ≥ 64 then throw (.width body.n)
  let current ← start body.n init
  q.capability (key q.mode).fusedBackend body.gates
  q.extra q.mode
  return some current

inductive Reply : Type where
  | empty
  | state (xs : Option (List (Rat × Rat)))
  | sample (shots seed : Nat) (v : JointMeasurement.State) (chosen : List Nat)

variable (a : Arithmetic) (body : Body)

def execute (q : Args) (x : Start (2^body.n)) (plan : Plan) : Except Error Reply :=
  let c : Circuit := ⟨body.n,body.gates,(key q.mode).fusion,x⟩
  let run := DeviceResources.dispatch (steps plan) (visit q.rt) (dispatch q.rt a) plan (initial c)
  (run.bind fun live => match q.mode with
    | .compact shots seed =>
      let mem := q.storage.execution q.generation (schedule plan).length
      let v := MetalNumeric.snapshot mem (active live.owners)
      .ok (.sample shots.toNat seed.toNat v ((List.range shots.toNat).map
        (MetalTerminalCall.pick q.round q.log (BitVec.ofNat 32 seed.toNat) body.n v)))
    | _ => (finish q.rt plan.len true (active live.owners)).map Reply.state).mapError Error.native

def subject (x : Start (2^body.n)) : Subject body.n :=
  match x with
  | .zero => .inl body.gates
  | other => .inr (body.gates,some other)

theorem lowered (x : Start (2^body.n)) :
    DistributionMetalBorrow.lower (NativeIdeal.request (subject body x)) =
      ⟨body.n,body.gates,true,x⟩ := by cases x <;> rfl

def expected (q : Args) (x : Start (2^body.n)) : Except Error Reply :=
  match q.mode with
  | .compact shots seed =>
    ((terminal q.storage q.generation q.rt a (NativeIdeal.request (subject body x))).map
      (fun v => Reply.sample shots.toNat seed.toNat v ((List.range shots.toNat).map
        (MetalTerminalCall.pick q.round q.log (BitVec.ofNat 32 seed.toNat) body.n v)))).mapError Error.native
  | _ =>
    let c : Circuit := ⟨body.n,body.gates,(key q.mode).fusion,x⟩
    ((result q.rt a c true).map Reply.state).mapError Error.native

theorem current (q : Args) (x : Start (2^body.n)) :
    execute a body q x (make a body.gates body.n (key q.mode)) = expected a body q x := by
  cases q with
  | mk mode circuit init reserve layout validate capability extra alloc rt storage generation round log =>
    cases mode <;> simp only [execute,expected,key,make,result,raw,terminal,lowered,
      build,Except.bind,Except.map] <;> split <;> rfl

variable (rn : Rat → Rat)

def invoke (slot : HostSnapshot.Slot Key Plan) (q : Args) :=
  match enter rn body q with
  | .error e => (slot,Except.error e)
  | .ok none => (slot,.ok Reply.empty)
  | .ok (some x) =>
    let wanted := key q.mode
    let hit := HostSnapshot.cached slot wanted fun _ =>
      (q.allocate wanted).map fun _ => make a body.gates body.n wanted
    (hit.1,hit.2.bind (execute a body q x))

def spec (last : Option Key) (q : Args) : Option Key × Except Error Reply :=
  match enter rn body q with
  | .error e => (last,.error e)
  | .ok none => (last,.ok .empty)
  | .ok (some x) =>
    let wanted := key q.mode
    match (if last = some wanted then Except.ok () else q.allocate wanted) with
    | .error e => (last,.error e)
    | .ok () => (some wanted,expected a body q x)

theorem one (k : Option Key) (q : Args) :
      invoke a body rn (installed (make a body.gates body.n) k) q =
        (installed (make a body.gates body.n) (spec a body rn k q).1,(spec a body rn k q).2) := by
    unfold invoke spec
    cases enter rn body q with
    | error => rfl
    | ok v =>
      cases v with
      | none => rfl
      | some x =>
        cases k with
        | none => cases alloc : q.allocate (key q.mode) <;>
            simp [alloc,installed,HostSnapshot.cached,Except.map,Except.bind,current]
        | some old =>
          by_cases h : old = key q.mode
          · subst old; simp [installed,HostSnapshot.cached,Except.bind,current]
          · cases alloc : q.allocate (key q.mode) <;>
              simp [alloc,installed,HostSnapshot.cached,h,HostSnapshot.sourceClearsBeforeBuild,
                Except.map,Except.bind,current]

theorem calls (qs : List Args) (last : Option Key) :
    history (invoke a body rn) (installed (make a body.gates body.n) last) qs =
      let trace := history (spec a body rn) last qs
      (installed (make a body.gates body.n) trace.1,trace.2) := by
  induction qs generalizing last with
  | nil => rfl
  | cons q qs ih => simp only [history,one,ih]

-- No default amplitude is observable on the accepted vector path.
private theorem finiteRows (rn : Rat → Rat) (dtype : Precision) (xs : DecodedInput)
    (sum : Option SumState) (ok : scan rn dtype sum xs ≠ none) :
    ∀ v ∈ xs, v ≠ none := by
  induction xs generalizing sum with
  | nil => simp
  | cons v vs ih =>
    cases v with
    | none => simp [scan] at ok
    | some a =>
      rw [scan] at ok
      intro v mem
      rcases List.mem_cons.mp mem with rfl | rest
      · simp
      · exact ih _ ok v rest

theorem vector_input (rn : Rat → Rat) (n : Nat) (xs : DecodedInput)
    (ok : validateInput rn .f32 (2^n) xs = .accepted) :
    ∃ re im, start n (.vector .f32 xs) = .ok (.vector re im) ∧ xs.length = 2^n ∧
      ∀ i : Fin (2^n), xs[i.val]? = some (some (re i,im i)) := by
  have size : xs.length = 2^n := by
    by_contra bad
    simp [validateInput,bad] at ok
  have valid : scan rn .f32 (some (0,0)) xs ≠ none := by
    intro bad
    simp [validateInput,size,bad] at ok
  refine ⟨_,_,rfl,size,?_⟩
  intro i
  have h : i.val < xs.length := size.symm ▸ i.isLt
  have finite := finiteRows rn .f32 xs _ valid _ (List.getElem_mem h)
  rw [List.getElem?_eq_getElem h]
  cases he : xs[i.val] with
  | none => exact (finite he).elim
  | some z => simp [List.getElem?_eq_getElem h,he]

theorem modes (shots seed other next : Int) :
    key .run = ⟨true,true,false⟩ ∧ key .unfused = ⟨false,false,false⟩ ∧
    key (.compact shots seed) = ⟨true,true,true⟩ ∧
    key .run ≠ key .unfused ∧ key .run ≠ key (.compact shots seed) ∧
    key .unfused ≠ key (.compact shots seed) ∧
    key (.compact shots seed) = key (.compact other next) := by
  simp [key]

-- PyO3 checks the vector even for zero shots. No circuit planning occurs
-- after the compact width check on that path.
theorem empty (q : Args) (seed : Int) (mode : q.mode = .compact 0 seed)
    (fits : 0 ≤ seed ∧ seed < 2^32) (width : body.n ≤ 32) :
    enter rn body q = (q.circuit.bind fun _ => q.initial.bind fun init =>
      (split rn q body.n init).map fun _ => none) := by
  have small : body.n < 64 := by omega
  norm_num at fits
  simp [enter,mode,not_lt.mpr fits.1,not_le.mpr fits.2,Nat.not_le.mpr small,Nat.not_lt.mpr width,
    Bind.bind,Except.bind,Pure.pure,Except.pure,Except.map]

theorem vector_refusal (q : Args) (n : Nat) (small : n < 64)
    (dtype : Precision) (xs : DecodedInput) (why : Outcome)
    (check : validateInput rn dtype (2^n) xs = why) (bad : why ≠ .accepted) :
    split rn q n (.vector dtype xs) = .error (.vector why) := by
  simp [split,Nat.not_le.mpr small,check,bad,Bind.bind,Except.bind,Except.pure,Pure.pure]
  rfl

theorem basis_refusal (q : Args) (i : Int) (mode : q.mode = .run)
    (valid : q.circuit = .ok ()) (arg : q.initial = .ok (.basis i))
    (fits : 0 ≤ i ∧ i ≤ 2^63-1) (validBody : q.validate body.gates = .ok ())
    (width : body.n < 64) (out : 2^body.n ≤ i.toNat) :
    enter rn body q = .error (.basis i.toNat (2^body.n)) := by
  norm_num at fits
  simp [enter,mode,valid,arg,split,start,validBody,Nat.not_le.mpr width,Nat.not_lt.mpr out,
    not_lt.mpr fits.1,not_lt.mpr fits.2,Bind.bind,Except.bind,Except.pure,Pure.pure]

-- Recover the existing state-vector report with this very input, including
-- the no-fusion route. Admission and allocation have already returned here.
theorem state_report (q : Args) (x : Start (2^body.n))
    (state : q.mode = .run ∨ q.mode = .unfused) :
    let input : DistributionRun.Input body.n :=
      ⟨key q.mode,x,q.rt,fun _ => .ok (),fun _ => .ok ()⟩
    ∃ out, execute a body q x (make a body.gates body.n (key q.mode)) =
      (out.map Reply.state).mapError Error.native ∧ Report a body.gates input out := by
  intro input
  refine ⟨_,?_,reached a body.gates input⟩
  rw [current]
  unfold expected
  rcases state with h | h <;> simp only [input,DistributionRun.circuit,h]

-- After conversion, one issued seed drives both the cached dispatch and
-- the native frame route. No second conversion or successful state is supplied.
open DistributionMetal DistributionSampler CompactProducer in
theorem compact {S : Type} (q : Args) (crc : Checksum)
    (base : Device (List Source) (Start (2^body.n)) Fault)
    (portsIn : Ports S (Start (2^body.n)) (Subject body.n) Fault)
    (cursor : S × Nat) (x : Start (2^body.n)) (shots : Nat)
    (positive : 0 < shots) (limit : shots < 2^32) :
    let seed := (portsIn.seed cursor.1).1
    let request := {q with mode := .compact shots seed.toNat}
    let dev := {base with generation := q.generation, width := fun _ => body.n, round := q.round, log := q.log, execute := terminal q.storage q.generation q.rt a}
    let p := {portsIn with convert := fun v => .ok (subject body v)}
    let arg := NativeIdeal.request (subject body x)
    submit crc (ports crc dev p) (width dev) cursor (x,shots) =
      response crc dev p cursor x shots ∧
    execute a body request x (make a body.gates body.n (key request.mode)) =
      ((dev.execute arg).map fun v => Reply.sample shots seed.toNat v
        ((List.range shots).map (MetalTerminalCall.pick dev.round dev.log seed (dev.width arg.1) v))
      ).mapError Error.native := by
  intro seed request dev p arg
  refine ⟨wire crc dev p cursor x shots positive limit,?_⟩
  rw [current]
  simp [expected,request,dev,arg]

open MetalNumeric GateRoundoff

-- The compact path reads the final pair directly. No host readback premise.
private theorem before_pick (c : Circuit) (rt : Runtime) (live : Live Frame Handle)
    (done : raw rt a c = .ok live) (f : Format) (rate : Rate f)
    (inside : domain f.radius a c) (mem : Nat → Memory)
    (copy : Uploaded (build a c) (input c) (mem 0))
    (ops : LocalDevice rt f mem (build a c) a (initial c) (schedule (build a c))) :
    let p := build a c
    let v := snapshot (mem (schedule p).length) (active live.owners)
    (∀ i : Fin (2^c.n), snapshot (mem 0) (active owners) i = input c i) ∧
    Written a rt c f mem (active live.owners) ∧
    ∀ i : Fin (2^c.n), ∀ im,
      |component im (v i) - component im (reference (base a) c i)| ≤ budget a c i im := by
  intro p v
  refine ⟨?_, buffers a rt c f live done rate inside mem copy ops, ?_⟩
  · intro i
    have re := copy false _ rfl i i.isLt
    have im := copy true _ rfl i i.isLt
    have hi : i.val < (build a c).len := i.isLt
    simp [hi] at re im
    exact Prod.ext re.symm im.symm
  · have steps := (raw_domain rt a c f live done rate inside mem copy ops).2
    have close := propagate f rate a _ mem _ _ _ steps _ (uploaded_close _ _ _ copy)
    rw [Nat.zero_add] at close
    unfold raw DeviceResources.dispatch at done
    dsimp only at done
    split at done
    · contradiction
    rw [MetalEntry.issued] at done
    intro i im
    unfold v p
    rw [(completed _ _ _ _ _ _ done).2]
    unfold budget hostCost
    apply (abs_sub_le _ (lane a c i im).ref _).trans
    apply add_le_add (close i i.isLt im)
    have eq : (lane a c i im).ref = component im (exactPlane (evaluate a c) i) := by
      cases im <;> rfl
    rw [eq]
    exact abs_sub_le _ _ _

-- Recover the actual initial argument, including validation, from the public branch.
theorem admitted_start (q : Args) (x : Start (2^body.n))
    (ok : enter rn body q = .ok (some x)) :
    ∃ init, q.initial = .ok init ∧ split rn q body.n init = .ok () ∧
      start body.n init = .ok x := by
  cases mode : q.mode
  case' compact shots seed =>
    by_cases bad : shots < 0 ∨ shots > 2^63-1
    · simp only [enter,mode,bad,↓reduceIte] at ok; contradiction
    by_cases seedBad : seed < 0 ∨ seed ≥ 2^32
    · simp only [enter,mode,bad,seedBad,↓reduceIte] at ok; contradiction
    simp only [enter,mode,bad,seedBad,↓reduceIte] at ok
  all_goals
    simp only [enter, mode, bind, Except.bind, pure, Except.pure] at ok
  all_goals
    repeat' first | contradiction | split at ok
    all_goals
      cases ok
    exact ⟨_, by assumption, by assumption, by assumption⟩

-- The source index is checked against the decoded array, not a second host plane.
def FromInput (q : Args) (x : Start (2^body.n)) : Prop :=
  (∃ init, q.initial = .ok init ∧ split rn q body.n init = .ok () ∧
    start body.n init = .ok x) ∧
  ∀ dtype xs, q.initial = .ok (.vector dtype xs) →
    dtype = .f32 ∧ xs.length = 2^body.n ∧
      ∀ i : Fin (2^body.n),
        xs[i.val]? = some (some (input ⟨body.n,body.gates,true,x⟩ i))

theorem from_input (q : Args) (x : Start (2^body.n))
    (ok : enter rn body q = .ok (some x)) : FromInput body rn q x := by
  have source := admitted_start body rn q x ok
  refine ⟨source,?_⟩
  intro dtype xs arg
  obtain ⟨init,h,valid,hx⟩ := source
  rw [arg] at h
  cases h
  have good : validateInput rn dtype (2^body.n) xs = .accepted ∧ dtype = .f32 := by
    by_contra bad
    simp only [split,bind,Except.bind] at valid
    split at valid
    · contradiction
    split at valid
    · contradiction
    split at valid
    · contradiction
    exact bad ⟨by tauto,by tauto⟩
  obtain ⟨accepted,rfl⟩ := good
  obtain ⟨re,im,startEq,len,rows⟩ := vector_input rn body.n xs accepted
  rw [startEq] at hx
  cases hx
  refine ⟨rfl,len,fun i => ?_⟩
  simpa only [input,i.isLt,↓reduceDIte] using rows i

-- The accepted start is an output of enter, never an independent device state.
theorem measured (last : Option Key) (q : Args) (shots seed : Int)
    (mode : q.mode = .compact shots seed) (x : Start (2^body.n))
    (ok : enter rn body q = .ok (some x)) :
    let k := key q.mode
    let c : Circuit := ⟨body.n,body.gates,true,x⟩
    let p := build a c
    let mem := q.storage.execution q.generation
    let call := invoke a body rn (installed (make a body.gates body.n) last) q
    FromInput body rn q x ∧
    match (if last = some k then Except.ok () else q.allocate k) with
    | .error e => call = (installed (make a body.gates body.n) last,.error e)
    | .ok () =>
      call.1 = some (k,p) ∧
      match raw q.rt a c with
      | .error e => call.2 = .error (.native e)
      | .ok live =>
        let v := snapshot (mem (schedule p).length) (active live.owners)
        call.2 = .ok (.sample shots.toNat seed.toNat v ((List.range shots.toNat).map
          (MetalTerminalCall.pick q.round q.log (BitVec.ofNat 32 seed.toNat) body.n v))) ∧
        ∀ f, Rate f → domain f.radius a c → Uploaded p (input c) (mem 0) →
          LocalDevice q.rt f mem p a (initial c) (schedule p) →
          (∀ i : Fin (2^body.n), snapshot (mem 0) (active owners) i = input c i) ∧
          Written a q.rt c f mem (active live.owners) ∧
          ∀ i : Fin (2^body.n), ∀ im,
            |component im (v i) - component im (reference (base a) c i)| ≤ budget a c i im := by
  intro k c p mem call
  refine ⟨from_input body rn q x ok,?_⟩
  unfold call
  rw [one]
  unfold spec
  simp only [ok]
  cases (if last = some (key q.mode) then Except.ok () else q.allocate (key q.mode)) with
  | error e => rfl
  | ok u =>
    cases u
    simp only [k]
    refine ⟨?_,?_⟩
    · simp only [installed,make,mode,key,p,c,build]; rfl
    · simp only [expected,mode,terminal,lowered]
      cases done : raw q.rt a c with
      | error e => rfl
      | ok live =>
        exact ⟨rfl,fun f rate inside => before_pick a c q.rt live done f rate inside mem⟩

-- Enter and reserve before issuing the terminal measurement. The public
-- decoder sees the same subject, lane schedule, seed and committed pair.
open DistributionMetal DistributionSampler CompactProducer in
theorem compact_call {S : Type} (q : Args) (last : Option Key) (crc : Checksum)
    (base : Device (List Source) (Start (2^body.n)) Fault)
    (portsIn : Ports S (Start (2^body.n)) (Subject body.n) Fault)
    (cursor : S × Nat) (shots : Nat) (positive : 0 < shots) (limit : shots < 2^32)
    (widthOk : 0 < body.n) :
    let seed := (portsIn.seed cursor.1).1
    let req := {q with mode := .compact shots seed.toNat}
    let old := installed (make a body.gates body.n) last
    let out := invoke a body rn old req
    match enter rn body req with
    | .error e => out = (old,.error e)
    | .ok none => out = (old,.ok .empty)
    | .ok (some x) =>
      FromInput body rn req x ∧
      match (if last = some (key req.mode) then Except.ok () else req.allocate (key req.mode)) with
      | .error e => out = (old,.error e)
      | .ok () =>
        let dev := {base with generation := q.generation, width := fun _ => body.n, round := q.round, log := q.log, execute := terminal q.storage q.generation q.rt a}
        let p := {portsIn with convert := fun v => .ok (subject body v)}
        let arg := NativeIdeal.request (subject body x)
        out.2 = ((dev.execute arg).map fun v => Reply.sample shots seed.toNat v
          ((List.range shots).map (MetalTerminalCall.pick dev.round dev.log seed body.n v))
          ).mapError Error.native ∧ DecodedCall crc dev p cursor x shots := by
  intro seed req old out
  unfold out old
  rw [one]
  unfold spec
  cases h : enter rn body req with
  | error => rfl
  | ok currentState =>
    cases currentState with
    | none => rfl
    | some x =>
      refine ⟨from_input body rn req x h,?_⟩
      have fits : body.n ≤ 32 := by
        by_contra! over
        have count : ¬ ((shots : Int) < 0 ∨ (shots : Int) > 2^63-1) := by omega
        have word : ¬ ((seed.toNat : Int) < 0 ∨ (seed.toNat : Int) ≥ 2^32) := by
          have := seed.isLt; omega
        simp only [req,enter,count,word,over,↓reduceIte,bind,Except.bind] at h
        repeat' first | contradiction | split at h
      dsimp only
      cases alloc : (if last = some (key req.mode) then Except.ok () else req.allocate (key req.mode)) with
      | error => rfl
      | ok u =>
        cases u
        refine ⟨?_,DistributionMetal.call _ _ _ _ _ _ (fun _ _ => widthOk)
          (fun _ _ => fits) positive limit⟩
        dsimp only; rw [← current]
        exact (compact a body q crc base portsIn cursor x shots positive limit).2

#print axioms compact_call
#print axioms measured

#print axioms compact
#print axioms state_report
#print axioms lowered
#print axioms basis_refusal
#print axioms vector_refusal
#print axioms vector_input
#print axioms modes
#print axioms empty
#print axioms calls
end
end DistributionPublic
