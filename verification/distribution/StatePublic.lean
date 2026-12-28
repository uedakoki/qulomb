import MetalPublic
import HostJoin
import FaultJoin
import StateFusion
import GatePlan
import ShotJoin

namespace DistributionState
open MetalEntry MetalAction MetalOrigin MetalInterval DistributionPlan DistributionRun
open DistributionPublic DistributionFault
open DistributionCuda.Entry (Native Surface expose)
noncomputable section

-- Preserve Python-only protocol rejections rather than inventing a CoreError.
abbrev Failure := DistributionPublic.Error ⊕ Surface
def surface (e : MetalEntry.Fault) := expose (native e)
def reject : DistributionPublic.Error → Failure
  | .native e => .inr (surface e)
  | .basis .. => .inr (expose .BasisIndexOutOfRange)
  | .width _ => .inr (expose .QubitCountTooLarge)
  | .unsupported => .inr (expose .UnsupportedCapability)
  | e => .inl e

def planFault : GatePlan.Failure Native → Surface
  | .native e => expose e
  | .overflow => expose .ResourceSizeOverflow
  | .allocation bytes => expose (.ResourceAllocationFailed bytes)

abbrev CacheKey := DistributionRun.Key × Bool
abbrev Values := Option (List FusedMetal.C)
variable (a : Arithmetic) (body : Body) (rn : Rat → Rat) (q : Args)
  (want : Bool) (last : Option CacheKey)

def buildPlan (k : CacheKey) := make a body.gates body.n k.1

def currentCircuit (x : Start (2^body.n)) : Circuit :=
  ⟨body.n,body.gates,(key q.mode).fusion,x⟩

-- enter has already validated this call. The cache stores only the static plan.
def job (x : Start (2^body.n)) :
    DistributionPlan.Request CacheKey (Live Frame Handle) Plan Failure Values :=
  ⟨(key q.mode,want),initial (currentCircuit body q x),fun _ => .ok (),
    fun _ => (q.allocate (key q.mode)).mapError reject,fun p s =>
      ((DeviceResources.dispatch (steps p) (visit q.rt) (dispatch q.rt a) p s).bind
        fun out => finish q.rt p.len want (active out.owners)).mapError (Sum.inr ∘ surface)⟩

def metal :=
  let makePlan := buildPlan a body
  let old := installed makePlan last
  match enter rn body q with
  | .error e => (old,Except.error (reject e))
  | .ok none => (old,.ok none)
  | .ok (some x) => call makePlan old (job a body q want x)

def issued (rt : Runtime) (c : Circuit) :=
  (result rt a c want).mapError surface

-- Both modes stop at the same failed initialization or preparation.
-- No readback still fences the active pair; read failures are unreachable.
theorem same_execution (rt : Runtime) (c : Circuit) :
    let out := issued a want rt c
    match raw rt a c with
    | .error e => out = .error (surface e) ∧
        ((surface e).2.2.requested,(surface e).2.2.limit) = fields e
    | .ok live =>
      let pair := active live.owners
      if rt.sync pair then
        if want then out = ((MetalEntry.read rt (2^c.n) pair.1 pair.2).map
          fun planes => some (planes.1.zip planes.2)).mapError surface
        else out = .ok none
      else out = .error (expose .BackendExecutionFailed) := by
  unfold issued result
  cases used : raw rt a c with
  | error e => exact ⟨rfl,resources e⟩
  | ok live =>
    cases sync : rt.sync (active live.owners) <;> cases want <;>
      simp only [Except.bind,finish,sync,Bool.not_true,Bool.not_false,Bool.false_eq_true,
        ↓reduceIte,bind,pure,Except.pure,throw,MonadExcept.throw,Except.map,build] <;> rfl

theorem metal_call (ordinary : q.mode = .run ∨ q.mode = .unfused) :
    let out := metal a body rn q want last
    let old := installed (buildPlan a body) last
    let k := (key q.mode,want)
    match enter rn body q with
    | .error e => out = (old,.error (reject e))
    | .ok none => False
    | .ok (some x) =>
      FromInput body rn q x ∧
      match (if last = some k then Except.ok () else q.allocate k.1) with
      | .error e => out = (old,.error (reject e))
      | .ok _ =>
        let c := currentCircuit body q x
        out = (some (k,build a c),(issued a want q.rt c).mapError Sum.inr) ∧
        (want = true → DistributionRun.Report a body.gates
          ⟨k.1,x,q.rt,fun _ => .ok (),fun _ => .ok ()⟩ (result q.rt a c true)) := by
  intro out old k
  unfold out metal
  dsimp only
  cases ok : enter rn body q with
  | error => rfl
  | ok init =>
    cases init with
    | none =>
      rcases ordinary with h | h <;>
        simp only [enter,h,bind,Except.bind,pure,Except.pure] at ok <;>
        repeat' first | split at ok | cases ok
    | some x =>
      refine ⟨from_input body rn q x ok,?_⟩
      simp only [current_call]
      have success :
          (job a body q want x).execute (buildPlan a body k) (job a body q want x).current =
            (issued a want q.rt (currentCircuit body q x)).mapError Sum.inr := by
        change (result q.rt a (currentCircuit body q x) want).mapError _ = _
        unfold issued
        cases result q.rt a (currentCircuit body q x) want <;> rfl
      have report := (DistributionFault.state a body.gates
        (⟨k.1,x,q.rt,fun _ => .ok (),fun _ => .ok ()⟩ : DistributionRun.Input body.n)).1
      unfold DistributionPlan.next
      have pre : HostSnapshot.admission HostSnapshot.sourceAdmission (job a body q want x).pre =
          .ok () := rfl
      simp only [pre]
      have eq : (job a body q want x).key = k := rfl
      have alloc : (job a body q want x).allocate () = (q.allocate k.1).mapError reject := rfl
      simp only [eq,alloc]
      by_cases hit : last = some k
      · simp only [hit,↓reduceIte,success]
        exact ⟨rfl,fun _ => report⟩
      · cases res : q.allocate k.1 <;> simp only [hit,↓reduceIte,Except.mapError,success]
        · rfl
        · exact ⟨rfl,fun _ => report⟩

-- Initialization and gate preparation precede either finalization mode.
theorem initial_fault (rt : Runtime) (c : Circuit) (e : MetalEntry.Fault)
    (pre post : List Step) (bad : Step)
    (order : steps (build a c) = pre ++ bad :: post)
    (ready : ∀ x ∈ pre, visit rt (build a c) (initial c) x = .ok ())
    (failed : visit rt (build a c) (initial c) bad = .error e) :
    issued a want rt c = .error (surface e) := by
  cases want with
  | true => exact StateAdmission.metal_first rt a c surface e pre post bad order ready failed
  | false =>
    have h := endpoint rt a c false
    dsimp only at h
    rw [(visit_error ..).mpr ⟨pre,bad,post,order,ready,failed⟩] at h
    rw [issued,show result rt a c false = .error e from h]; rfl

theorem prepare_fault (rt : Runtime) (c : Circuit) (e : MetalEntry.Fault)
    (pre post : List Work) (bad : Work) (u : Live Frame Handle) (done : List Unit)
    (started : HostSnapshot.copies (visit rt (build a c) (initial c)) (steps (build a c)) = .ok done)
    (order : schedule (build a c) = pre ++ bad :: post)
    (ready : MetalInterval.run (send rt a (build a c)) (initial c) pre = .ok u)
    (failed : (atFrame rt (build a c) u.value).prepare
      ⟨encode slot (packed a.cast) bad,active u.owners,destination u.owners bad.stage,2^c.n⟩ =
        .error e) :
    issued a want rt c = .error (surface e) := by
  cases want with
  | true =>
    exact StateAdmission.metal_prepare rt a c surface e pre post bad u done started order ready failed
  | false =>
    have h := endpoint rt a c false
    dsimp only at h
    rw [started] at h
    have badStep := (h.1 e).mpr ⟨pre,bad,post,u,order,ready,(refusal ..).mpr (.inl failed)⟩
    rw [issued,result,badStep]; rfl

-- Discard only the value after the fence. This does not map over the
-- readback path: a failed read is not a failure of NoReadback.
theorem discard (rt : Runtime) (c : Circuit) :
    issued a false rt c =
      ((raw rt a c).bind fun live =>
        if rt.sync (active live.owners) then .ok none
        else .error (.backend "metal synchronization failed")).mapError surface := by
  simp only [issued,result,no_read]

abbrev Reserve := Nat → Bool

def hostReserve (ok : Reserve) (bytes : Nat) : Except Surface Unit :=
  if bytes ≥ 2^64 then .error (expose .ResourceSizeOverflow)
  else if ok bytes then .ok () else .error (expose (.ResourceAllocationFailed bytes))

-- NativeStateVector::try_new owns one complex32 allocation on either GPU.
def publish (ok : Reserve) : Except Failure Values → Except Failure Values
  | .error e => .error e
  | .ok none => .ok none
  | .ok (some xs) => ((hostReserve ok (xs.length*8)).mapError Sum.inr).map fun _ => some xs

theorem publish_state (ok : Reserve) (xs : List FusedMetal.C) :
    publish ok (.ok (some xs)) =
      if xs.length*8 ≥ 2^64 then .error (.inr (expose .ResourceSizeOverflow))
      else if ok (xs.length*8) then .ok (some xs)
      else .error (.inr (expose (.ResourceAllocationFailed (xs.length*8)))) := by
  simp only [publish,hostReserve]
  split_ifs <;> rfl

-- The final host allocation cannot undo a successfully installed plan.
def metalPublic (ok : Reserve) :=
  let state := metal a body rn q want last
  (state.1,publish ok state.2)

theorem no_readback (ok : Reserve) (x : Start (2^body.n))
    (ordinary : q.mode = .run ∨ q.mode = .unfused)
    (entered : enter rn body q = .ok (some x))
    (built : (if last = some (key q.mode,false) then Except.ok () else q.allocate (key q.mode)) = .ok ()) :
    let c := currentCircuit body q x
    let out := metalPublic a body rn q false last ok
    out.1 = some ((key q.mode,false),build a c) ∧
    out.2 = match raw q.rt a c with
      | .error e => .error (.inr (surface e))
      | .ok live => if q.rt.sync (active live.owners) then .ok none
        else .error (.inr (expose .BackendExecutionFailed)) := by
  intro c out
  have h := metal_call a body rn q false last ordinary
  dsimp only at h
  rw [entered] at h
  have step := h.2
  rw [built] at step
  unfold out metalPublic
  rw [step.1,discard]
  unfold c
  cases raw q.rt a (currentCircuit body q x) with
  | error => exact ⟨rfl,rfl⟩
  | ok live =>
    simp only [Except.bind]
    split <;> exact ⟨trivial,rfl⟩

-- CUDA goes through the same input bridge even for an unsupported operation.
def bridge : Except Failure Initial := do
  q.circuit.mapError reject
  let init ← q.initial.mapError reject
  (DistributionPublic.split rn q body.n init).mapError reject
  return init

abbrev DeviceError := StateAdmission.Error Native
def translate : DeviceError → Surface
  | .reached (.inl e) => expose e
  | .reached (.inr e) => surface e
  | .sizeOverflow => expose .ResourceSizeOverflow
  | .page n limit => expose (.ResourceLimitExceeded n limit)

-- Each physical read reports its byte count and decoded finite f32 words.
-- Missing data or a nonfinite component cannot be published.
structure CudaPorts (C : Type) where
  context : Except Native C
  page : C → Except Native Nat
  test : C → StateAdmission.Site → Nat → Bool
  launch : C → StateAdmission.Launch
  cast : Rat → ShotGate.Word
  invalid : Nat → Source → Native
  norm : List Rat → Bool
  sync : C → StateAdmission.Buffer × StateAdmission.Buffer → Bool
  readOne : C → StateAdmission.Buffer → Option (Nat × Option (List Rat))
  materialize : Bool → Reserve
  copy : Bool → Reserve
  complex : Reserve

variable {C : Type} (port : CudaPorts C)
def backend : DeviceError := .reached (.inl .BackendExecutionFailed)

def checked {α : Type} : Option α → Except DeviceError α
  | none => .error backend
  | some x => .ok x

def unpack (n : Nat) (t : Nat × Option (List Rat)) : Except DeviceError (List Rat) := do
  if t.1 ≠ n*4 then throw backend
  let xs ← checked t.2
  if xs.length ≠ n then throw backend
  return xs

def transfer (ctx : C) (n : Nat) (pair : StateAdmission.Buffer × StateAdmission.Buffer) :
    Except DeviceError StateAdmission.Planes := do
  let re ← checked (port.readOne ctx pair.1)
  let im ← checked (port.readOne ctx pair.2)
  let real ← unpack n re
  let imag ← unpack n im
  if !port.norm (real ++ imag) then throw backend
  return (real,imag)

def cudaInput : StateAdmission.Input Native C Surface where
  zero := .InvalidQubitCount
  tooWide := fun _ => .QubitCountTooLarge
  normAccepted := port.norm
  invalidNorm := .InvalidInput
  castWord := port.cast
  invalidGate := port.invalid
  context := fun _ => port.context.mapError (fun e => .reached (.inl e))
  page := fun ctx => (port.page ctx).mapError (fun e => .reached (.inl e))
  test := port.test
  lower := StateAdmission.Fusion.lower a a.cast
  launch := port.launch
  fence := fun ctx pair => if port.sync ctx pair then .ok () else .error backend
  read := transfer port
  reserve := fun n => if port.complex n then .ok () else .error (.reached (.inr (.allocation n)))
  expose := translate

def both (alloc : Bool → Reserve) (n : Nat) :=
  HostSnapshot.reservePlanes false (fun _ => n)
    (fun im len => (hostReserve (alloc im) (len*4)).mapError (Sum.inr : Surface → Failure))

def returned (planes : StateAdmission.Planes) : Except Failure Values := do
  let _ ← both port.copy planes.1.length
  publish port.complex (.ok (some (planes.1.zip planes.2)))

theorem copied (re im : List Rat) (same : im.length = re.length) :
    returned port (re,im) =
      match hostReserve (port.copy false) (re.length*4) with
      | .error e => .error (.inr e)
      | .ok _ => match hostReserve (port.copy true) (im.length*4) with
        | .error e => .error (.inr e)
        | .ok _ => publish port.complex (.ok (some (re.zip im))) := by
  rw [same]
  simp only [returned,both,HostSnapshot.reservePlanes,HostSnapshot.sourceCopyOrder,
    Bool.false_eq_true,↓reduceIte,HostSnapshot.copies]
  cases hostReserve (port.copy false) (re.length*4) <;>
    cases hostReserve (port.copy true) (re.length*4) <;> rfl

#print axioms copied

def cudaRun (c : Circuit) : Except Failure Values :=
  ((StateAdmission.cuda (cudaInput a port) a c).mapError Sum.inr).bind (returned port)

-- No independent "last buffer" parameter. The dispatch result drives both
-- synchronization and the two reads, including all unitary bank swaps.
theorem cuda_handoff (c : Circuit) :
    let dev := cudaInput a port
    cudaRun a port c = match StateAdmission.start dev c with
      | .error e => .error (.inr (translate e))
      | .ok (ctx,b) =>
        match StateAdmission.execute a (port.launch ctx) c.n
            (StateAdmission.ops dev c.gates c.fused) 0 b with
        | .error e => .error (.inr (surface e))
        | .ok out =>
          if port.sync ctx out.1 then
            ((transfer port ctx (2^c.n) out.1).mapError (Sum.inr ∘ translate)).bind (returned port)
          else .error (.inr (expose .BackendExecutionFailed)) := by
  intro dev
  change ((StateAdmission.cuda dev a c).mapError Sum.inr).bind (returned port) = _
  rw [StateAdmission.handoff]
  cases StateAdmission.start dev c with
  | error => rfl
  | ok pair =>
    obtain ⟨ctx,b⟩ := pair
    have eq : dev.launch ctx = port.launch ctx := rfl
    dsimp only
    rw [eq]
    cases StateAdmission.execute a (port.launch ctx) c.n
        (StateAdmission.ops dev c.gates c.fused) 0 b with
    | error => rfl
    | ok out =>
      have syncStep : dev.fence ctx out.1 = (if port.sync ctx out.1 then .ok () else .error backend) := rfl
      have readStep : dev.read ctx (2^c.n) out.1 = transfer port ctx (2^c.n) out.1 := rfl
      simp only [syncStep,readStep]
      split
      · simp only [Except.bind]
        cases transfer port ctx (2^c.n) out.1 <;> rfl
      · rfl

theorem transferred (ctx : C) (n : Nat) (pair : StateAdmission.Buffer × StateAdmission.Buffer)
    (re im : List Rat) (r : port.readOne ctx pair.1 = some (n*4,some re))
    (i : port.readOne ctx pair.2 = some (n*4,some im))
    (hr : re.length = n) (hi : im.length = n) (norm : port.norm (re++im) = true) :
    transfer port ctx n pair = .ok (re,im) := by
  simp [transfer,unpack,r,i,hr,hi,norm,checked,bind,Except.bind,pure,Except.pure]

#print axioms transferred

def cudaReady (init : Initial) : Except Failure Circuit := do
  if body.n ≥ 64 then throw (.inr (expose .QubitCountTooLarge))
  let x ← (DistributionPublic.start body.n init).mapError reject
  let c := currentCircuit body q x
  let check := fun g => if ShotGate.gateCheck .cuda port.cast body.n g then Except.ok ()
    else .error (Sum.inr (expose (port.invalid body.n g)))
  StateCuda.walk check body.gates
  (q.validate body.gates).mapError reject
  (q.allocate (key q.mode)).mapError reject
  let _ ← both port.materialize (2^body.n)
  return c

def cudaPublic : Except Failure Values := do
  let init ← bridge body rn q
  if !want then throw (.inr (expose .UnsupportedCapability))
  let c ← cudaReady body q port init
  cudaRun a port c

theorem cuda_route :
    cudaPublic a body rn q want port =
      match bridge body rn q with
      | .error e => .error e
      | .ok init =>
        if want then (cudaReady body q port init).bind (cudaRun a port)
        else .error (.inr (expose .UnsupportedCapability)) := by
  unfold cudaPublic
  cases bridge body rn q <;> cases want <;> rfl

theorem cuda_current (init : Initial) (c : Circuit)
    (ok : cudaReady body q port init = .ok c) :
    ∃ x, DistributionPublic.start body.n init = .ok x ∧ c = currentCircuit body q x ∧
      (StateAdmission.planes c).1.length = 2^body.n ∧
      (StateAdmission.planes c).2.length = 2^body.n := by
  cases hs : DistributionPublic.start body.n init <;>
    simp only [cudaReady,hs,Except.mapError,bind,Except.bind,pure,Except.pure] at ok
  all_goals repeat' first | contradiction | split at ok
  cases ok
  exact ⟨_,rfl,rfl,StateAdmission.lengths _⟩

section
open StateAdmission (Banks Op Site planes sites)
variable (init : Initial) (c : Circuit)
  (input : bridge body rn q = .ok init) (plan : cudaReady body q port init = .ok c)
include input plan

theorem upload (ctx : C) (cap : Nat) (pre post : List Site) (bad : Site)
    (valid : StateAdmission.validate (cudaInput a port) c = .ok ())
    (client : port.context = .ok ctx) (limit : port.page ctx = .ok cap)
    (pages : (StateCuda.admit ShotGate.arity (2^c.n) (2^64-1) cap c.gates :
      Except DeviceError Unit) = .ok ())
    (fits : 8*2^c.n ≤ 2^64-1)
    (order : sites (some (planes c)) = pre ++ bad :: post)
    (ready : ∀ s ∈ pre, port.test ctx s (4*2^c.n) = true)
    (failed : port.test ctx bad (4*2^c.n) = false) :
    cudaPublic a body rn q true port =
      .error (.inr (expose (.ResourceAllocationFailed (8*2^c.n)))) := by
  have h := StateAdmission.upload_error (cudaInput a port) a c ctx cap pre post bad valid
    (by simp [cudaInput,client,Except.mapError]) (by simp [cudaInput,limit,Except.mapError])
    pages fits order ready failed
  rw [cuda_route,input]
  simp only [plan,↓reduceIte,Except.bind,cudaRun,h]
  rfl

theorem gate (ctx : C) (b u : Banks) (pre post : List Op) (g : Source) (e : Fault)
    (started : StateAdmission.start (cudaInput a port) c = .ok (ctx,b))
    (order : StateAdmission.ops (cudaInput a port) c.gates c.fused = pre ++ .inl g :: post)
    (ready : StateAdmission.execute a (port.launch ctx) c.n pre 0 b = .ok u)
    (failed : ShotGate.typedGate a ((port.launch ctx).device pre.length u) .cuda g
      ⟨64,c.n,1,2^c.n,0⟩ = .error e) :
    cudaPublic a body rn q true port = .error (.inr (surface e)) ∧
      ((surface e).2.2.requested,(surface e).2.2.limit) = fields e := by
  have h := StateAdmission.first_gate (cudaInput a port) a c ctx b u pre post g e
    started order ready failed
  rw [cuda_route,input]
  simp only [plan,↓reduceIte,Except.bind,cudaRun,h]
  exact ⟨rfl,resources e⟩
open StateAdmission (row load stored execute)
open StateAdmission.Fusion (lower runs matrices hostOK reference budget)
open MetalNumeric FusedMetal.Wide

theorem fused_fault (mode : q.mode = .run) (ctx : C) (b u : Banks)
    (pre post : List Op) (target : Nat) (m : FusedMetal.Matrix) (e : Fault)
    (started : StateAdmission.start (cudaInput a port) c = .ok (ctx,b))
    (order : lower a a.cast body.gates = pre ++ .inr (target,m) :: post)
    (ready : execute a (port.launch ctx) c.n pre 0 b = .ok u)
    (failed : (port.launch ctx).fused pre.length u (2^c.n) target m = .error e) :
    cudaPublic a body rn q true port = .error (.inr (surface e)) ∧
      ((surface e).2.2.requested,(surface e).2.2.limit) = fields e := by
  obtain ⟨x,_,eq,_⟩ := cuda_current body q port init c plan
  have ops : StateAdmission.ops (cudaInput a port) c.gates c.fused =
      pre ++ .inr (target,m) :: post := by
    rw [eq,currentCircuit,mode]; exact order
  rw [cuda_route,input]
  simp only [plan,↓reduceIte,Except.bind,cuda_handoff,started,ops,StateAdmission.append,
    ready,Nat.zero_add,StateAdmission.execute,StateAdmission.issue,failed,Except.map]
  exact ⟨trivial,resources e⟩

-- Publication preserves the native real and imaginary ordering.
omit input plan in
theorem published (p : StateAdmission.Planes) (xs : List FusedMetal.C)
    (ok : returned port p = .ok (some xs)) : xs = p.1.zip p.2 := by
  simp only [returned,bind,Except.bind,publish,Except.map] at ok
  repeat' first | contradiction | split at ok
  cases ok
  rfl

end

open MetalNumeric
-- Local read fidelity is required only for the addressed buffer and index.
def Faithful (ctx : C) (mem : StateAdmission.Memory) (buf : StateAdmission.Buffer) :=
  ∀ bytes xs, port.readOne ctx buf = some (bytes,some xs) →
    ∀ i (h : i < xs.length), xs[i] = ShotGate.value (mem buf i)

theorem unpacked (n : Nat) (t : Nat × Option (List Rat)) (xs : List Rat)
    (ok : unpack n t = .ok xs) : t = (n*4,some xs) ∧ xs.length = n := by
  obtain ⟨bytes,_ | ys⟩ := t <;>
    simp only [unpack,checked,bind,Except.bind,pure,Except.pure] at ok
  all_goals repeat' first | contradiction | split at ok
  cases ok
  simp_all

theorem read_values (ctx : C) (mem : StateAdmission.Memory) (out : StateAdmission.Banks)
    (n : Nat) (xs : List FusedMetal.C)
    (real : Faithful port ctx mem out.1.1) (imag : Faithful port ctx mem out.1.2)
    (ok : ((transfer port ctx (2^n) out.1).mapError (Sum.inr ∘ translate)).bind
      (returned port) = .ok (some xs)) :
    xs.length = 2^n ∧ ∀ i (h : i < xs.length),
      xs[i] = ShotGate.state (StateAdmission.row n) (StateAdmission.load mem out) i := by
  cases r : port.readOne ctx out.1.1 with
  | none => simp [transfer,r,checked,bind,Except.bind,Except.mapError] at ok
  | some tr =>
    cases j : port.readOne ctx out.1.2 with
    | none => simp [transfer,r,j,checked,bind,Except.bind,Except.mapError] at ok
    | some ti =>
      simp only [transfer,r,j,checked,bind,Except.bind,Except.mapError,pure,Except.pure] at ok
      cases hr : unpack (2^n) tr with
      | error => rw [hr] at ok; contradiction
      | ok re =>
        cases hi : unpack (2^n) ti with
        | error => rw [hr,hi] at ok; contradiction
        | ok im =>
          cases hn : port.norm (re ++ im) <;>
            simp only [hr,hi,hn,Bool.not_true,Bool.not_false,Bool.false_eq_true,↓reduceIte] at ok
          · contradiction
          have eq := published port (re,im) xs ok
          obtain ⟨rfl,lr⟩ := unpacked _ _ _ hr
          obtain ⟨rfl,li⟩ := unpacked _ _ _ hi
          subst xs
          constructor
          · simp [lr,li]
          · intro i h
            rw [List.getElem_zip,real _ re r i _,imag _ im j i _]
            simp [ShotGate.state,ShotGate.words,ShotGate.index,StateAdmission.row,
              StateAdmission.load,MixedSeed.position]

section
open StateAdmission (row load stored execute)
open StateAdmission.Fusion (lower runs matrices hostOK)
open MetalNumeric FusedMetal.Wide
-- The imported same_call uses FusedMetal.C as its opaque context token.
variable (device : CudaPorts FusedMetal.C) (init : Initial) (c : Circuit)
  (input : bridge body rn q = .ok init) (plan : cudaReady body q device init = .ok c)
include input plan
theorem fused_return (mode : q.mode = .run) (ctx : FusedMetal.C) (b out : StateAdmission.Banks)
    (op : ShotGate.Ops) (f : GateRoundoff.Format) (laws : ShotGate.Laws op f) (rate : Rate f)
    (mem : StateAdmission.Memory)
    (started : StateAdmission.start (cudaInput a device) c = .ok (ctx,b))
    (sent : execute a (device.launch ctx) c.n (lower a a.cast body.gates) 0 b = .ok out)
    (src : ShotGate.FiniteRow (row c.n) (load mem b))
    (uploaded : ∀ j, j < 2^c.n → ShotGate.state (row c.n) (load mem b) j = MetalEntry.input c j)
    (host : hostOK a body.gates = true)
    (domain : ShotGate.rowCheck op f (row c.n) (MetalNumeric.lift ∘ MetalEntry.input c)
      (StateAdmission.rows a (lower a a.cast body.gates)) = true) :
    (∀ ds ∈ runs a body.gates, Assembly a.cast ((matrices a ds).map entry)
      (packed a.cast (matrices a ds))) ∧
    ∃ last, stored a op (device.launch ctx) c.n (lower a a.cast body.gates) 0 b mem = .ok last ∧
      ShotGate.FiniteRow (row c.n) (load last out) ∧
      let y := ShotGate.state (row c.n) (load last out)
      (∀ i, i < 2^c.n → ∀ im,
        |component im (y i) - component im (StateAdmission.Fusion.reference (base a) c i)| ≤ StateAdmission.Fusion.budget a c i im) ∧
      (∀ xs, Faithful device ctx last out.1.1 → Faithful device ctx last out.1.2 →
        cudaPublic a body rn q true device = .ok (some xs) →
        xs.length = 2^c.n ∧ ∀ i (h : i < xs.length) im,
          |component im xs[i] - component im (StateAdmission.Fusion.reference (base a) c i)| ≤
            StateAdmission.Fusion.budget a c i im) ∧
      (if device.sync ctx out.1 then
        cudaPublic a body rn q true device =
          ((transfer device ctx (2^c.n) out.1).mapError (Sum.inr ∘ translate)).bind (returned device)
       else cudaPublic a body rn q true device = .error (.inr (expose .BackendExecutionFailed))) := by
  obtain ⟨x,_,eq,_⟩ := cuda_current body q device init c plan
  have gs : c.gates = body.gates := by rw [eq]; rfl
  have enabled : c.fused = true := by rw [eq,currentCircuit,mode]; rfl
  rw [← gs] at sent host domain ⊢
  obtain ⟨finish,coeff,last,done,fin,near⟩ := StateAdmission.Fusion.same_call
    (cudaInput a device) a c ctx b out op f laws rate mem enabled started sent src uploaded host domain
  refine ⟨coeff,last,done,fin,near,?_⟩
  suffices path : (if device.sync ctx out.1 then
        cudaPublic a body rn q true device =
          ((transfer device ctx (2^c.n) out.1).mapError (Sum.inr ∘ translate)).bind (returned device)
       else cudaPublic a body rn q true device = .error (.inr (expose .BackendExecutionFailed))) by
    refine ⟨?_,path⟩
    intro xs re im ok
    split at path
    · obtain ⟨len,values⟩ := read_values device ctx last out c.n xs re im (path.symm.trans ok)
      refine ⟨len,?_⟩
      intro i h plane
      rw [values i h]
      exact near i (len ▸ h) plane
    · rw [path] at ok; contradiction
  change StateAdmission.cuda (cudaInput a device) a c = _ at finish
  rw [cuda_route,input]
  simp only [plan,↓reduceIte,Except.bind,cudaRun,finish]
  cases sync : device.sync ctx out.1 <;>
    simp only [cudaInput,sync,Bool.false_eq_true,↓reduceIte]
  · rfl
  · cases transfer device ctx (2^c.n) out.1 <;> rfl

#print axioms fused_return
#print axioms fused_fault
#print axioms published

end

#print axioms upload
#print axioms gate
#print axioms cuda_current

-- Direct CUDA shots traverse the original gates between two measurements.
-- Compare ideal actions only; the rounded trace is still the direct trace.
theorem shot_segment (z : DistributionShots.Model) (l : GpuAdjacentConditional.Layout)
    (gs : List Source) (mid : MixedSeed.Planes) (f : GateRoundoff.Format)
    (laws : ShotGate.Laws z.op f) (rate : Rate f) (src : ShotGate.FiniteRow l mid)
    (domain : ShotGate.ready z.op f l (MetalNumeric.lift ∘ ShotGate.state l mid)
      (ShotGate.batch z.a .cuda gs)) :
    let y := ShotGate.latest z.a z.op .cuda l gs mid
    let expr := (ShotGate.batch z.a .cuda gs).foldl ShotGate.next
      (MetalNumeric.lift ∘ ShotGate.state l mid)
    ShotGate.FiniteRow l y ∧ Close (2^l.n) (ShotGate.state l y) expr ∧
      exactPlane expr = (StateAdmission.Fusion.lower z.a id gs).foldl
        (StateAdmission.Fusion.issued z.a) (ShotGate.state l mid) := by
  rw [StateAdmission.Fusion.original]
  exact DistributionShots.segment z .cuda l gs mid f laws rate src domain

-- The probability kernel consumes the active device banks directly.
-- The initial memory and local arithmetic are ports, not a probability list.
open DistributionHost
def cudaCells (op : ShotGate.Ops) (initialMem : C → Circuit → StateAdmission.Memory)
    (c : Circuit) : Except Surface (Nat → Rat × Rat) := do
  let dev := cudaInput a port
  let (ctx,b) ← (StateAdmission.start dev c).mapError translate
  let xs := StateAdmission.ops dev c.gates c.fused
  let out ← (StateAdmission.execute a (port.launch ctx) c.n xs 0 b).mapError surface
  let last ← (StateAdmission.stored a op (port.launch ctx) c.n xs 0 b
    (initialMem ctx c)).mapError surface
  return ShotGate.state (StateAdmission.row c.n) (StateAdmission.load last out)

theorem cuda_cells (op : ShotGate.Ops) (initialMem : C → Circuit → StateAdmission.Memory)
    (c : Circuit) (ctx : C) (b out : StateAdmission.Banks)
    (started : StateAdmission.start (cudaInput a port) c = .ok (ctx,b))
    (sent : StateAdmission.execute a (port.launch ctx) c.n
      (StateAdmission.ops (cudaInput a port) c.gates c.fused) 0 b = .ok out) :
    let xs := StateAdmission.ops (cudaInput a port) c.gates c.fused
    ∃ last, StateAdmission.stored a op (port.launch ctx) c.n xs 0 b (initialMem ctx c) = .ok last ∧
      cudaCells a port op initialMem c =
        .ok (ShotGate.state (StateAdmission.row c.n) (StateAdmission.load last out)) := by
  intro xs
  obtain ⟨last,done,_⟩ := StateAdmission.retained a op _ _ _ _ _ _ (initialMem ctx c)
    (StateAdmission.initial_pair _ _ _ _ started).2 sent
  refine ⟨last,done,?_⟩
  simp only [cudaCells,started,Except.mapError,bind,Except.bind,sent,done,pure,Except.pure]

def metalCells (c : Circuit) :=
  (raw q.rt a c).mapError surface |>.map fun live =>
    MetalNumeric.snapshot (q.storage.execution q.generation (schedule (build a c)).length)
      (active live.owners)

def gpuHost {S : Type} (h : DistributionHost.Backend S Circuit Surface)
    (op : ShotGate.Ops) (initialMem : C → Circuit → StateAdmission.Memory) :=
  {h with width := fun (c : Circuit) => c.n, execute := fun device f64 c =>
    if f64 then h.execute device f64 c
    else if device = "cuda" then cudaCells a port op initialMem c
    else if device = "metal" then metalCells a q c
    else h.execute device f64 c}

theorem gpu_probability {S : Type} (h : DistributionHost.Backend S Circuit Surface)
    (op : ShotGate.Ops) (initialMem : C → Circuit → StateAdmission.Memory) (c : Circuit) :
    let backend := gpuHost a q port h op initialMem
    backend.probability "cuda" false c =
      (cudaCells a port op initialMem c).map (fun v => (true,weights h c.n v)) ∧
    backend.probability "metal" false c =
      (metalCells a q c).map (fun v => (true,weights h c.n v)) := by
  exact ⟨rfl,rfl⟩

#print axioms cuda_cells
#print axioms gpu_probability

#print axioms read_values
#print axioms shot_segment
#print axioms cuda_route
#print axioms cuda_handoff
#print axioms initial_fault
#print axioms prepare_fault
#print axioms discard
#print axioms publish_state
#print axioms no_readback
#print axioms same_execution
#print axioms metal_call
end
end DistributionState
