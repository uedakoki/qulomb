import ShotJoin
import ShotAdmission
import MetalRun

namespace DistributionFault
open DistributionCuda.Entry DistributionMetalShots DistributionShots GpuShotPublication
open MixedSeed MeasurementHistory GpuCall
open MetalEntry (Source)
open GpuShotTrajectory (Backend)
noncomputable section

abbrev Reply := Except Fault Unit

def runtime (ok : Bool) : Reply := if ok then .ok () else .error .backend
def reserved (n : Nat) (ok : Bool) : Reply := if ok then .ok () else .error (.allocation n)

-- No host error, byte demand or sequence is supplied by the caller.
inductive Kernel where
  | probabilities | leaf | parent (level : Nat) | selectWrite | collapse

structure Launch where
  device : Nat → Nat → ShotGate.Device
  measurement : Nat → Nat → Kernel → Bool
  targets : Nat → Nat → Bool
  cbits : Nat → Nat → Bool
  scratch : Bool → Nat → Bool

variable (z : Model) (q : Input Source) (p : Ports Source)

def gate (d : ShotGate.Device) (b : Backend) (r : Request) (s : Nat) (g : Source) : Reply :=
  runtime ((ShotGate.requests (ShotGate.gateView z.a b g)).all fun cmd =>
    (ShotGate.deviceIssue d b g (layout r b s) cmd).isOk)

def measure (io : Launch) (i k : Nat) : List Reply :=
  let send := fun stage => runtime (io.measurement i k stage)
  let levels := if k ≤ 32 then [] else
    let counts := (Workspace.levels 6 (2^k)).getD []
    send .leaf :: counts.tail.zipIdx.map (fun (_,j) => send (.parent (j+1)))
  send .probabilities :: (levels ++ [send .selectWrite,send .collapse])

-- Faults refer to the logical shot in the sequential CUDA and single-batch
-- Metal models. ShotStorage defines the buffer order for packed execution.
inductive Event where
  | issue (shot position : Nat) (g : Source)
  | localReply (result : Reply)

def legacy (b : Backend) (r : Request) (io : Launch) : Event → Reply
  | .issue j i g => gate z (io.device j i) b r j g
  | .localReply result => result

def events (b : Backend) (r : Request) (s a cap : Nat) (io : Launch)
    (i : Nat) (scratch : Bool) : List (Raw Source) → List Event
  | [] => []
  | .inl g :: tail =>
    let matrix := match g with | .unitary .. => true | _ => false
    let next := events b r s a cap io (i+1) (scratch || matrix) tail
    match b with
    | .cuda => .issue s i g :: next
    | .metal =>
      let bytes := r.shots * r.stride * 4
      let init := if matrix && !scratch then
          [runtime (io.scratch false bytes),runtime (io.scratch true bytes)] else []
      init.map Event.localReply ++ (List.range r.shots).map (fun j => .issue j i g) ++ next
  | .inr d :: tail =>
    let bytes := d.1.length * 4
    let asked := Workspace.aligned bytes a
    let upload := match b with
      | .cuda => []
      | .metal =>
        [if cap < asked then .error (.quota asked cap) else .ok (),
         runtime (io.targets i bytes),runtime (io.cbits i bytes)]
    (upload ++ measure io i d.1.length).map Event.localReply ++
      events b r s a cap io (i+1) scratch tail

def commands (b : Backend) (r : Request) (s a cap : Nat) (io : Launch)
    (i : Nat) (scratch : Bool) (raw : List (Raw Source)) :=
  (events b r s a cap io i scratch raw).map (legacy z b r io)

-- Keep the second circuit position even when the source, row and operands
-- are equal. A fresh scratch pair is not required for a repeated unitary.
theorem repeated (r : Request) (s i : Nat) (io : DistributionFault.Launch) (g : Source)
    (one : gate z (io.device s i) .cuda r s g = .ok ())
    (two : gate z (io.device s (i+1)) .cuda r s g = .error .backend) :
    commands z .cuda r s 0 0 io i false [.inl g,.inl g] =
      [.ok (),.error .backend] := by
  simp only [commands,events,List.map_cons,List.map_nil,legacy,one,two]

def run : List Reply → Reply
  | [] => .ok ()
  | x::xs => x >>= fun _ => run xs

theorem origin (xs : List Reply) (f : Fault) (fail : run xs = .error f) :
    ∃ before after, xs = before ++ .error f :: after ∧ ∀ x ∈ before, x = .ok () := by
  obtain ⟨before,x,after,eq,pass,stop⟩ :=
    DistributionCuda.failed_at id xs run rfl (fun _ _ => rfl) f fail
  exact ⟨before,after,by rw [eq,show x = .error f from stop],pass⟩

structure Transfer where
  bytes : Nat
  address : Nat
  decoded : Option (List (BitVec 32))

def shape (t : Option Transfer) (count : Nat) : Reply :=
  runtime (t.any fun x => x.bytes == 4*count && x.address % 4 == 0 &&
    x.decoded.any (fun xs => xs.length == count))

def data (t : Option Transfer) : List (BitVec 32) := (t.bind Transfer.decoded).getD []

def pair (xs : List (BitVec 32)) (i : Nat) :=
  (xs[i]?.getD 0).toNat + 2^32 * (xs[i+1]?.getD 0).toNat

inductive HostSlot where
  | result | seen | key (i : Nat)

structure Metal where
  create : Buffer → Nat → Bool
  init : Nat → Nat → Nat → Bool
  issue : Request → Launch
  aggregate : Request → Bool
  sync : Request → Bool
  metadata : Request → Option Transfer
  rows : Request → Nat → Option Transfer
  alloc : Request → HostSlot → Nat → Bool

def create (io : Metal) (slot : Buffer) (bytes : Nat) : Reply :=
  runtime (io.create slot bytes)

def decode (io : Metal) (r : Request) (count : Nat) (xs : List (BitVec 32)) : Reply := do
  let size := count * p.entrySize
  reserved size (io.alloc r .result size)
  reserved size (io.alloc r .seen size)
  let mut seen := []
  let mut total := 0
  let mut high := false
  for j in List.range count do
    let base := j * (r.words+2)
    let bytes := r.words/2*8
    reserved bytes (io.alloc r (.key j) bytes)
    let key := (List.range (r.words/2)).map fun k => pair xs (base+2*k)
    runtime (!(seen.contains key))
    seen := key :: seen
    let n := pair xs (base+r.words)
    runtime (decide (0 < n ∧ n ≤ r.shots ∧ total+n < 2^64))
    total := total + n
    high := high || (q.bits % 64 != 0 && key.getLast?.getD 0 ≥ 2^(q.bits%64))
  runtime (total == r.shots && !high)

-- The status phase consumes the metadata status lane. Shape is checked first.
def effects (a cap : Nat) (io : Metal) (r : Request) : Effects := fun phase =>
  let header := io.metadata r
  let m := data header
  let n := pair m 1
  let elems := n * (r.words+2)
  let payload := io.rows r (4*elems)
  match phase with
  | "gates" => run (commands z .metal r 0 a cap (io.issue r) 0 false q.gates)
  | "aggregate" => run [create io .rows (r.shots * (r.words + 2) * 4),
      create io .metadata 16, runtime (io.aggregate r)]
  | "fence" => runtime (io.sync r)
  | "metadata" => runtime header.isSome
  | "metadataShape" => shape header 4
  | "prefix" => runtime (m[3]?.getD 0 == 0 && decide (n ≤ r.shots ∧ (r.shots = 0 ∨ n ≠ 0)))
  | "rowsRead" => runtime payload.isSome
  | "rowsShape" => shape payload elems
  | "decode" => decode q p io r n (data payload)
  | _ => .ok ()

def adapt (base : Local Source) (a cap : Nat) (io : Metal) : Local Source :=
  {base with
    limits := .ok (a,cap)
    create := fun slot n => (create io slot n).mapError Failure.localFault
    initRows := fun n stride words => (runtime (io.init n stride words)).mapError Failure.localFault
    effect := fun r _ => effects z q p a cap io r
    status := fun r _ _ => ((data (io.metadata r))[0]?.getD 0).toNat}

structure Cuda where
  init : Bool
  issue : Launch
  synced : Bool
  status : Option (List (BitVec 8))
  rowBytes : Option Nat
  reserve : HostBuffer → Nat → Bool

def read (localIO : Request → Nat → Cuda) : Read := fun r _ s =>
  let io := localIO r s
  ⟨runtime io.init,run (commands z .cuda r s 0 0 io.issue 0 false q.gates),
    io.synced,io.status,io.rowBytes,io.reserve⟩

-- The same metadata lane is the aggregate status. Repeating it for the
-- existing per-row host interface cannot invent a different first code.
theorem status (shots code : Nat) (positive : shots ≠ 0) :
    firstStatus ((List.range shots).map (fun _ => code)) = code := by
  have eq : (List.range shots).map (fun _ => code) = List.replicate shots code := by simp
  rw [eq,firstStatus]
  cases shots with
  | zero => contradiction
  | succ n =>
    rw [List.replicate_succ,List.foldl_cons]
    have h : (if (ActualGpuShotPublication.latchFirst = false ∨ (0:Nat) = 0) ∧ code ≠ 0
        then code else 0) = code := by split <;> simp_all
    rw [h]
    clear positive eq
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ,List.foldl_cons,ite_self]; exact ih

def buffers (io : Metal) (a : Nat) : List Reply :=
  let state := q.shots * (stride q.n a * 4)
  [create io .real state,create io .imag state,
   create io .classical (max (q.shots * words q * 4) 4),
   create io .status (q.shots * 4),create io .outcomes (selectedBytes q),
   create io .probability (max (q.shots * bins q * 4) 4),
   runtime (io.init q.shots (stride q.n a) (max (words q) 1))]

private theorem link (x : Reply) (xs : List Reply) :
    (run (x::xs)).mapError Failure.localFault =
      (x.mapError Failure.localFault >>= fun _ => (run xs).mapError Failure.localFault) := by
  cases x <;> rfl

private theorem single (x : Reply) : run [x] = x := by cases x <;> rfl

variable (base : Local Source) (a cap : Nat) (io : Metal)

def startupFault (steps : List Reply) : Option Surface :=
  match run steps with
  | .error f => some (expose (nativeFault f))
  | .ok _ => none

theorem acquired (grid : base.geometry (extents q a).1 (extents q a).2 = .ok ()) :
    let localIO := adapt z q p base a cap io
    let pages := widePages (.metal a) q.shots (bins q) (extents q a).2
    let config := {ports z p with cap := cap}
    let start := startup q (ports z p) localIO a cap
    match (setup config pages).1 with
    | .error e => firstStage config pages e ∧ start = .error (.workspace e)
    | .ok _ =>
      match run (buffers q io a) with
      | .ok _ => start = .ok ()
      | .error e => start = .error (.localFault e) ∧
        (∃ before after, buffers q io a = before ++ .error e :: after ∧ ∀ x ∈ before, x = .ok ()) ∧
        startupFault (buffers q io a) = some ("RuntimeError","ExecutionError",publicError e) := by
  intro localIO pages config start
  have geometry : localIO.geometry (extents q a).1 (extents q a).2 = .ok () := grid
  have same : start = (wide q (ports z p) a cap (extents q a).2 >>= fun _ =>
      (run (buffers q io a)).mapError Failure.localFault) := by
    unfold start startup
    rw [geometry]
    simp only [buffers,single,link]
    rfl
  have tree : wide q (ports z p) a cap (extents q a).2 =
      ((setup config pages).1.map fun _ => ()).mapError Failure.workspace := rfl
  rw [same,tree]
  cases work : (setup config pages).1 with
  | error e => exact ⟨stage_origin _ _ _ work,rfl⟩
  | ok =>
    cases reply : run (buffers q io a) with
    | ok => rfl
    | error e =>
      exact ⟨rfl,origin _ _ reply,by rw [startupFault,reply]; exact congrArg some (fault_surface e)⟩

def resolved (a : Nat) :=
  {row q (ports z p) a with
    seed := (SeedOrigin.metal q.seed p.clock p.pid p.nonce).1.toOption.getD 0}

def phaseCheck : Effects :=
  let r := resolved z q p a
  checkStatus (effects z q p a cap io r) ((data (io.metadata r))[0]?.getD 0).toNat

private theorem host_status (shots code : Nat) (eff : Effects) (positive : shots ≠ 0) :
    (Host.metal eff ((List.range shots).map fun _ => code)).check =
      publish [] (visit (checkStatus eff code) ActualGpuShotPublication.metalStages).2 := by
  rw [Host.check,metalPublish,status _ _ positive]

private theorem issued_error (localIO : Local Source) (code : List Cmd)
    (ready : prepare q (ports z p) localIO = .ok (.issue a code)) (e : ErrorView) :
    invoke q (ports z p) localIO = .ok (.ok (some (.error e))) ↔
      (host q (ports z p) localIO a code).check = .error e := by
  have call := metal_call z q p localIO
  rw [ready] at call
  obtain ⟨out,done,report⟩ := call.2.2
  rw [done,Except.ok.injEq]
  unfold DistributionShots.Report at report
  simp only [host,Host.backend] at report ⊢
  cases seed : q.seed <;> rw [seed] at report <;> exact report.2.1 e

theorem metal_first (code : List Cmd) (positive : q.shots ≠ 0)
    (ready : prepare q (ports z p) (adapt z q p base a cap io) = .ok (.issue a code)) :
    let check := phaseCheck z q p a cap io
    let out := invoke q (ports z p) (adapt z q p base a cap io)
    match (visit check ActualGpuShotPublication.metalStages).2 with
    | .error f =>
      (∃ before phase after, ActualGpuShotPublication.metalStages = before ++ phase :: after ∧
        (∀ x ∈ before, check x = .ok ()) ∧ check phase = .error f) ∧
      out = .ok (.ok (some (.error (publicError f)))) ∧
      expose (nativeFault f) = ("RuntimeError","ExecutionError",publicError f)
    | .ok _ => ∀ e, out ≠ .ok (.ok (some (.error e))) := by
  intro check out
  let localIO := adapt z q p base a cap io
  let h := host q (ports z p) localIO a code
  have same : h.check = publish [] (visit check ActualGpuShotPublication.metalStages).2 := by
    have eq : h = Host.metal (effects z q p a cap io (resolved z q p a))
        ((List.range q.shots).map fun _ =>
          ((data (io.metadata (resolved z q p a)))[0]?.getD 0).toNat) := rfl
    rw [eq]
    unfold check phaseCheck
    rw [Host.check,metalPublish,status _ _ positive]
  have law : ∀ e, out = .ok (.ok (some (.error e))) ↔ h.check = .error e :=
    issued_error z q p a localIO code ready
  cases stop : (visit check ActualGpuShotPublication.metalStages).2 with
  | ok => intro e; rw [Ne,law,same,stop]; simp [publish]
  | error f =>
    exact ⟨DistributionCuda.failed_at check _ (fun xs => (visit check xs).2) rfl
      (by intro x xs; rw [visit]; cases check x <;> rfl) f stop,
      (law _).mpr (by rw [same,stop]; rfl),fault_surface f⟩

-- The older host alphabet has no size overflow. Insert the checked
-- metadata + payload addition only after the first seven phases pass.
def beforeRows := ActualGpuShotPublication.metalStages.take 7

def transferBytes (r : Request) (io : Metal) :=
  16 + pair (data (io.metadata r)) 1 * (r.words+2) * 4

def checkedRead (check : Effects) (bytes : Nat) : Except Native Unit := do
  let _ ← (visit check beforeRows).2.mapError nativeFault
  if bytes ≥ 2^64 then throw .ResourceSizeOverflow
  (visit check (ActualGpuShotPublication.metalStages.drop 7)).2.mapError nativeFault

theorem transfer_order (check : Effects) (bytes : Nat) :
    checkedRead check bytes =
      if (visit check beforeRows).2.isOk && decide (bytes ≥ 2^64)
      then .error .ResourceSizeOverflow
      else (visit check ActualGpuShotPublication.metalStages).2.mapError nativeFault := by
  have append (xs ys : List String) :
      (visit check (xs ++ ys)).2 =
        ((visit check xs).2 >>= fun _ => (visit check ys).2) := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.cons_append,visit]
      cases check x <;> simp [bind,Except.bind,ih]
  have splitAt := append beforeRows (ActualGpuShotPublication.metalStages.drop 7)
  rw [beforeRows,List.take_append_drop] at splitAt
  rw [checkedRead,splitAt]
  unfold beforeRows
  cases (visit check (ActualGpuShotPublication.metalStages.take 7)).2 <;>
    simp [bind,Except.bind,Except.mapError,Except.isOk,Except.toBool]; split <;> rfl

-- The only successful prefix supplied here is the earlier admission/geometry
-- boundary. Workspace, creation and later phases are evaluated, not assumed.
def MetalPipeline : Prop :=
    let localIO := adapt z q p base a cap io
    let out := invoke q (ports z p) localIO
    let pages := widePages (.metal a) q.shots (bins q) (extents q a).2
    let config := {ports z p with cap := cap}
    match (setup config pages).1 with
    | .error e => firstStage config pages e ∧ out = .error (.workspace e) ∧
        treeSurface q (ports z p) localIO = some (expose e)
    | .ok _ =>
      match run (buffers q io a) with
      | .error f =>
        (∃ before after, buffers q io a = before ++ .error f :: after ∧ ∀ x ∈ before, x = .ok ()) ∧
        out = .error (.localFault f) ∧ expose (nativeFault f) = ("RuntimeError","ExecutionError",publicError f)
      | .ok _ =>
        let check := phaseCheck z q p a cap io
        let bytes := transferBytes (resolved z q p a) io
        if (visit check beforeRows).2.isOk && decide (bytes ≥ 2^64) then
          (checkedRead check bytes).mapError expose = .error (expose .ResourceSizeOverflow)
        else
        checkedRead check bytes = (visit check ActualGpuShotPublication.metalStages).2.mapError nativeFault ∧
        (match (visit check ActualGpuShotPublication.metalStages).2 with
        | .error f =>
          (∃ before phase after, ActualGpuShotPublication.metalStages = before ++ phase :: after ∧
            (∀ x ∈ before, check x = .ok ()) ∧ check phase = .error f) ∧
          out = .ok (.ok (some (.error (publicError f)))) ∧
          expose (nativeFault f) = ("RuntimeError","ExecutionError",publicError f)
        | .ok _ => ∀ e, out ≠ .ok (.ok (some (.error e))))

theorem metal_pipeline (code : List Cmd)
    (planned : plan q (ports z p) base = .ok ()) (positive : q.shots ≠ 0)
    (checked : checkedCode q (ports z p) 0 0 q.gates = .ok code)
    (measured : q.gates.countP Sum.isRight ≠ 0) (range : q.shots ≤ 2^32)
    (sizes : backing q a cap = .ok ())
    (grid : base.geometry (extents q a).1 (extents q a).2 = .ok ()) :
    MetalPipeline z q p base a cap io := by
  unfold MetalPipeline
  intro localIO out pages config
  have start := acquired z q p base a cap io grid
  have same : plan q (ports z p) localIO = .ok () := planned
  have limits : localIO.limits = .ok (a,cap) := rfl
  have entry : prepare q (ports z p) localIO =
      (startup q (ports z p) localIO a cap >>= fun _ => .ok (.issue a code)) := by
    simp only [prepare,same,positive,checked,measured,Nat.not_lt.mpr range,
      ↓reduceIte,limits,sizes,bind,Except.bind,pure,Except.pure]
  dsimp only at start
  cases work : (setup config pages).1 with
  | error e =>
    have first := stage_origin _ _ _ work
    exact ⟨first,workspace_surface q (ports z p) localIO a cap code e same positive checked
      measured range limits sizes grid first⟩
  | ok =>
    change (setup {ports z p with cap := cap}
      (widePages (.metal a) q.shots (bins q) (extents q a).2)).1 = _ at work
    rw [work] at start
    cases reply : run (buffers q io a) with
    | error f =>
      rw [reply] at start
      rw [start.1] at entry
      exact ⟨start.2.1,by unfold out invoke; rw [entry]; rfl,fault_surface _⟩
    | ok =>
      rw [reply] at start
      rw [start] at entry
      dsimp only
      rw [transfer_order]
      split
      · rfl
      · exact ⟨rfl,metal_first z q p base a cap io code positive entry⟩

-- The initialization kernel overwrites every active row. No host
-- zero-fill precedes the Metal allocation.
theorem real_creation (denied : io.create .real (q.shots * (2^q.n * 4)) = false) :
    run (buffers q io a) = .error .backend ∧
    startupFault (buffers q io a) = some (expose .BackendExecutionFailed) := by
  have first : create io .real (q.shots * (stride q.n a * 4)) = .error .backend := by
    simp [create,runtime,stride,denied]
  have stop : run (buffers q io a) = .error .backend := by
    unfold buffers
    rw [run,first]; rfl
  exact ⟨stop,by rw [startupFault,stop]; rfl⟩

def CudaFirst (localIO : Request → Nat → Cuda) (code : List Cmd) : Prop :=
    let cfg := ports z p
    let input := read z q localIO
    let checks := observations q cfg input code
    match (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1 with
    | .error _ => boundary q cfg input = .error (some (expose .BackendExecutionFailed))
    | .ok _ =>
      match cudaShots checks with
      | .ok _ => ∀ e, execute q cfg input ≠ .ok (.ok (some (.error e)))
      | .error f =>
        (∃ prior shot later before phase after,
          checks = prior ++ shot :: later ∧ (∀ x ∈ prior, (observedShot x).2 = .ok ()) ∧
          ActualGpuShotPublication.cudaStages = before ++ phase :: after ∧
          (∀ x ∈ before, checkStatus shot.1 shot.2 x = .ok ()) ∧
          checkStatus shot.1 shot.2 phase = .error f) ∧
        boundary q cfg input = .error (some (expose (nativeFault f)))

theorem cuda_first (localIO : Request → Nat → Cuda) (code : List Cmd)
    (ready : preflight q (ports z p) = .ok (.measured code))
    (ord : q.gates.countP Sum.isRight ≤ 2^32) :
    CudaFirst z q p localIO code := by
  unfold CudaFirst
  intro cfg input checks
  change preflight q cfg = _ at ready
  cases seed : (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1 with
  | error e =>
    rw [boundary,execute,ready]
    simp only [Except.map,submitted,Host.backend]
    change (SeedOrigin.cuda_shot_seed q.seed cfg.clock cfg.pid cfg.nonce).1 = _ at seed
    rw [seed]
  | ok value =>
    have law (e : ErrorView) : execute q cfg input = .ok (.ok (some (.error e))) ↔
        publish ([] : GpuAdjacentConditional.Counts) (cudaShots checks) = .error e := by
      rw [execute,ready]
      change (SeedOrigin.cuda_shot_seed q.seed cfg.clock cfg.pid cfg.nonce).1 = _ at seed
      simp only [Except.map,submitted,Host.backend,seed,Except.ok.injEq]
      exact refused cfg.arity cfg.launch (.cuda checks) {request q cfg with seed := value} code e
    cases stop : cudaShots checks with
    | ok => intro e; rw [Ne,law,stop]; simp [publish]
    | error f =>
      have bad := (law (publicError f)).mpr (by rw [stop]; rfl)
      obtain ⟨prior,shot,later,before,phase,after,x,eq,pass,order,good,fail,view,surface⟩ :=
        shot_surface q cfg input code ready ord _ bad
      have unique : x = f := by
        rw [fault_surface] at view
        have same := (Prod.mk.inj (Prod.mk.inj view).2).2
        cases x <;> cases f <;> simp_all only [publicError,ErrorView.mk.injEq,
          Option.some.injEq,reduceCtorEq,and_false,false_and]
      subst x
      exact ⟨⟨prior,shot,later,before,phase,after,eq,pass,order,good,fail⟩,surface⟩

-- State-vector execution uses the same bridge, including requested/limit
-- bytes. No public error class is selected by the device.
def native : MetalEntry.Fault → Native
  | .unavailable => .DeviceUnavailable
  | .unsupportedWidth => .UnsupportedCapability
  | .overflow _ => .ResourceSizeOverflow
  | .limit n limit => nativeFault (.quota n limit)
  | .allocation n => nativeFault (.allocation n)
  | .backend _ => nativeFault .backend

-- The wide tree and the ordinary state-vector page use the same rounded
-- request. Overflow is checked before the page quota on both paths.
theorem page (d : MetalEntry.Limits) (bytes : Nat) (positive : 0 < d.alignment) :
    let n := Workspace.aligned bytes d.alignment
    let cfg := {p with cap := d.cap}
    (MetalEntry.page d bytes).mapError (expose ∘ native) =
      if 2^64 ≤ n then .error (expose .ResourceSizeOverflow)
      else (probe cfg (.wide .page) n).mapError expose := by
  have same : MetalEntry.align bytes d.alignment = Workspace.aligned bytes d.alignment := by
    unfold MetalEntry.align Workspace.aligned
    by_cases small : d.alignment ≤ 1
    · have one : d.alignment = 1 := by omega
      simp [one]; omega
    · simp [small]
  intro n cfg
  rw [MetalEntry.page]
  simp only [same,Nat.ne_of_gt positive,↓reduceIte,probe,Workspace.check]
  unfold n cfg
  split <;> try rfl
  split <;> rfl

def fields : MetalEntry.Fault → Option Nat × Option Nat
  | .limit n cap => (some n,some cap)
  | .allocation n => (some n,none)
  | _ => (none,none)

theorem resources (e : MetalEntry.Fault) :
    let v := (expose (native e)).2.2
    (v.requested,v.limit) = fields e := by cases e <;> rfl

open DistributionRun in
theorem state {n : Nat} (arith : MetalEntry.Arithmetic) (gates : List Source)
    (input : DistributionRun.Input n) :
    let out := MetalEntry.result input.runtime arith (circuit gates input) true
    let publicResult := out.mapError (expose ∘ native)
    DistributionRun.Report arith gates input out ∧
    match out with
    | .ok xs => publicResult = .ok xs
    | .error e => publicResult = .error (expose (native e)) ∧
        let v := (expose (native e)).2.2
        (v.requested,v.limit) = fields e := by
  intro out publicResult
  refine ⟨reached _ _ _,?_⟩
  unfold publicResult
  cases out with
  | ok => rfl
  | error e => exact ⟨rfl,resources e⟩

#print axioms repeated
#print axioms page
#print axioms state
#print axioms metal_pipeline
#print axioms real_creation
#print axioms cuda_first
end
end DistributionFault
