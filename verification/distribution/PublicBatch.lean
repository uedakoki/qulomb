import HistoryBatch

namespace DistributionHistory
open DistributionBatch DistributionSampler ConcurrentSampler CompactProducer CompactConsumer
open DistributionImage DistributionImage.Entry CpuWrites PreparedHandoffSource
open DistributionQuri DistributionQuri.Dispatch
noncomputable section
variable {S I X B E W : Type}

-- Capture once, outside the iterator. Each recursive call receives the
-- previous cursor, including the state of the external generator.
def iterate (crc : Checksum) (p : Bool → Ports S Nat B E) (width : B → Nat)
    (factory : Bool) (it : Iterator I X Nat E) (fuel : Nat) (i : I) (start : S × Nat) :=
  let base := selected factory (submit crc (p false) width) (submit crc (p true) width)
  DistributionBatch.consume it (fun current => base current) fuel i start

theorem captured (crc : Checksum) (p : Bool → Ports S Nat B E) (width : B → Nat)
    (factory : Bool) (it : Iterator I X Nat E) (fuel : Nat) (i : I) (start : S × Nat) :
    let base := submit crc (p factory) width
    match iterate crc p width factory it fuel i start with
    | none => More it base fuel i start
    | some b => Report crc width (p factory) start b.1 b.2 ∧
        Observables.Outcome base start b.1 b.2 := by
  intro base
  have same : iterate crc p width factory it fuel i start =
      DistributionBatch.consume it base fuel i start := by cases factory <;> rfl
  rw [same]
  cases h : DistributionBatch.consume it base fuel i start with
  | none => exact pending_success it base fuel i start h
  | some b =>
    have eq := replay it base fuel i start b h
    dsimp only
    rw [eq]
    have report := concurrent crc width (p false) (p true) factory start b.1
    have order := Observables.public_order factory (submit crc (p false) width)
      (submit crc (p true) width) start b.1
    unfold base
    cases factory <;> exact ⟨report,order⟩

#print axioms captured

-- Only the state factory can pass an initial vector. A circuit state
-- follows the same zero-initialized path as the circuit factory.
structure Input where
  index : Nat
  body : GatePlan.Body
  vector : Option CpuContinuation.Rows

-- The failing item is included in the seed count. The iterator must
-- return this advanced generator, not the cursor before the failed item.
open TerminalRoutes in
theorem native_failure (crc : Checksum) (p : Ports S Nat Input E)
    (j shots : Nat) (s : S × Nat) (b : Input) (e : E)
    (dev : p.device = "cpu" ∨ p.device = "metal") (single : p.f64 = false)
    (pos : 0 < shots) (fits : shots < 2^32) (ok : p.convert j = .ok b)
    (failed : p.native b ⟨1,b.body.n,shots⟩ (p.seed s.1).1 = .failed e) :
    submit crc p (fun x => x.body.n) s (j,shots) =
      (((p.seed s.1).2,s.2+1),.error (.upstream e)) := by
  have limit : shots ≤ nativeLimit := by unfold nativeLimit; omega
  have host : shots ≤ hostLimit := by unfold hostLimit; omega
  have member : p.device ∈ sourceNativeDevices := by simpa [sourceNativeDevices] using dev
  simp [submit,job,sample,sourceStandard,pos.ne',Nat.not_lt_of_ge host,member,single,limit,
    ok,Except.toOption,failed]

#print axioms native_failure

def converted (math : Math) (h : Nat → NativeCall.Host) (m : NativeCall.MatrixChecks)
    (objects : Nat → List Payload × Option CpuContinuation.Rows) (factory : Bool) (j : Nat) :=
  (convert 64 math (h j) m (objects j).1).map fun b =>
    Input.mk j b (if factory then (objects j).2 else none)

variable (k : Cpu) (crc : Checksum)

def lowered (b : Input) : Except (Stop Failure) Call :=
  match b.vector with
  | none => lowerCall k.ctx (k.builder b.index) k.fusion b.body ([],[])
  | some xs => vectorCall k.ctx k.rn (k.ports b.index) k.cast xs (k.builder b.index)
      k.fusion b.body

abbrev CpuError := Stop Failure ⊕ Failure

variable (f : Selection.Scalar W) (bad : Failure)
    (reserve : Nat → Except Failure Unit) (seed : S → BitVec 32 × S)
    (encode : Nat → Metadata → Nat → Except Failure Unit) (alloc : Nat → Bool × Bool)

def native (b : Input) (req : Metadata) (word : BitVec 32) : Native CpuError :=
  match lowered k b with
  | .error e => .failed (.inl e)
  | .ok c =>
    let result := ((readBack (n := c.body.n) (driver k b.vector.isSome c)).getD (.error bad)).mapError Sum.inr
    let dev : DistributionCpu.Device Unit CpuError :=
      ⟨fun _ => c.body.n,fun _ => result.map grid,fun _ => .inr bad,fun _ => .inr bad,
        fun _ metadata n => (encode b.index metadata n).mapError Sum.inr,
        (alloc b.index).1,(alloc b.index).2⟩
    DistributionCpu.produceWith (R := State) crc dev (fun _ => result)
      (Selection.pick f .f32) () req word

variable (sum : List W → W) (close : W → W → Rat → Bool)
    (draw : S → Nat → List W → S × Except CpuError (List Nat))
    (host : DistributionHost.Backend S Input CpuError)

def published (b : Input) : Except CpuError (List (Rat × Rat)) := do
  let c ← (lowered k b).mapError Sum.inl
  ((driver k b.vector.isSome c).map (Closure.published reserve (width k.ctx) Sum.inr)).getD (.error (.inr bad))

def cpuInput (factory : Bool) (j : Nat) : Except CpuError Input := do
  let b ← (converted k.math k.host k.checks k.objects factory j).mapError (Sum.inl ∘ Stop.conversion)
  if b.vector.isSome then
    let _ ← (k.ports j).copy.mapError (Sum.inl ∘ Stop.copy)
  return b

def cpu (factory : Bool) : Ports S Nat Input CpuError :=
  let double := width k.ctx == 16
  let dev := {host with width := fun b => b.body.n, execute := fun _ _ b =>
    (published k bad reserve b).map fun rows i => rows[i]?.getD (0,0)}
  ⟨"cpu",double,cpuInput k factory,seed,native k crc f bad encode alloc,
    if double then fun s b req => Selection.host64 f sum close draw (.inr bad) s req.shots
      (published k bad reserve b)
    else DistributionHost.host dev "cpu" false⟩

set_option linter.defProp false in
def cpu_batch (factory : Bool) (it : Iterator I X Nat CpuError) (fuel : Nat) (i : I)
    (start : S × Nat) :=
  captured crc (cpu k crc f bad reserve seed encode alloc sum close draw host) (fun b => b.body.n)
    factory it fuel i start

#print axioms cpu_batch

theorem vector_issue (j : Nat) (xs : CpuContinuation.Rows) (vector : (k.objects j).2 = some xs) :
    ((cpuInput k true j).bind fun b => (lowered k b).mapError Sum.inl) =
      (Entry.issue k.math (k.host j) k.checks (k.objects j).1 k.ctx k.rn (k.ports j)
        k.cast xs (k.builder j) k.fusion).mapError Sum.inl := by
  unfold cpuInput converted Entry.issue
  cases convert 64 k.math (k.host j) k.checks (k.objects j).1 <;>
    cases (k.ports j).copy <;> rw [vector] <;> rfl

#print axioms vector_issue

-- At any reached cursor this is exactly the host64 call in sampled64.
-- A failed preparation returns before draw; a failed draw keeps its cursor.
open TerminalRoutes in
theorem double_call (factory : Bool) (j shots : Nat) (s : S × Nat)
    (double : k.ctx.precision = .f64) (pos : 0 < shots) (fits : shots ≤ hostLimit) :
    let p := cpu k crc f bad reserve seed encode alloc sum close draw host factory
    let reply := Selection.host64 f sum close draw (.inr bad) s.1 shots
      ((cpuInput k factory j).bind (published k bad reserve))
    submit crc p (fun b => b.body.n) s (j,shots) =
      ((reply.1,s.2),reply.2.mapError Error.upstream) := by
  intro p reply
  have wide : width k.ctx = 16 := by simp [width,double,CpuWrites.wide]
  simp only [p,reply,cpu,wide,beq_self_eq_true,↓reduceIte,submit,sample,job]
  cases cpuInput k factory j <;>
    simp [sourceStandard,pos.ne',Nat.not_lt_of_ge fits,Except.bind,Selection.host64,Except.mapError]

#print axioms double_call

open DistributionCuda.Entry (Surface expose)
open DistributionState (CudaPorts gpuHost cudaReady bridge reject surface)
open DistributionPublic (Args enter subject)
open DistributionHost (Backend)
variable {C : Type} (math : Math) (h : Nat → NativeCall.Host) (m : NativeCall.MatrixChecks)
    (objects : Nat → List Payload × Option CpuContinuation.Rows) (rn : Rat → Rat)
    (q : Args) (cast : DistributionArray.Cast) (a : MetalEntry.Arithmetic)
    (port : CudaPorts C) (op : ShotGate.Ops) (mem : C → MetalEntry.Circuit → StateAdmission.Memory)
    (backend : Backend S MetalEntry.Circuit Surface)

abbrev GpuError (E : Type) := ((Dispatch.Fault ⊕ NativeCall.Error) ⊕ E) ⊕ DistributionState.Failure
abbrev Owned := GatePlan.Body × Option InitialStateHandoff.DecodedInput

variable (copy : Nat → Except E Unit)

-- Only vector states allocate an owned array. Both consumers receive the
-- same converted cells and have no access to the original Python vector.
def gpuInput (factory : Bool) (j : Nat) : Except (GpuError E) Owned := do
  let b ← (converted math h m objects factory j).mapError (Sum.inl ∘ Sum.inl)
  match b.vector with
  | none => return (b.body,none)
  | some xs =>
    let _ ← (copy j).mapError (Sum.inl ∘ Sum.inr)
    return (b.body,some (DistributionArray.payload cast .f32 xs))

def args (b : Owned) := stateArgs q (fun _ xs => xs) .f32 b.2

def ready (metal : Bool) (b : Owned) : Except DistributionState.Failure MetalEntry.Circuit := do
  let body := stateBody b.1
  let arg := args q b
  if metal then
    let some x ← (enter rn body arg).mapError reject | throw (.inr (expose .BackendExecutionFailed))
    return DistributionState.currentCircuit body arg x
  let init ← bridge body rn arg
  cudaReady body arg port init

-- Native execution uses the seed issued at this position, including for
-- admission failures. The device supplies physical reads and scheduling.
def compact (device : (n : Nat) → DistributionMetal.Device
    (List MetalEntry.Source) (MetalEntry.Start (2^n)) MetalEntry.Fault)
    (b : Owned) (req : Metadata) (word : BitVec 32) : Native (GpuError E) :=
  let body := stateBody b.1
  let arg := {args q b with mode := .compact req.shots word.toNat}
  match enter rn body arg with
  | .error e => .failed (.inr (reject e))
  | .ok none => .failed (.inr (.inr (expose .BackendExecutionFailed)))
  | .ok (some x) =>
    let dev := {device body.n with
      generation := q.generation
      width := fun _ => body.n
      round := q.round
      log := q.log
      execute := DistributionMetalBorrow.terminal q.storage q.generation q.rt a}
    match DistributionMetal.produce crc dev (subject body x) req word with
    | .frame frame => .frame frame
    | .failed e => .failed (.inr (.inr (surface e)))
    | .unavailable reason e => .unavailable reason (.inr (.inr (surface e)))

variable (device : (n : Nat) → DistributionMetal.Device
    (List MetalEntry.Source) (MetalEntry.Start (2^n)) MetalEntry.Fault) (metal : Bool)

def gpu (factory : Bool) : Ports S Nat Owned (GpuError E) :=
  let deviceName := if metal then "metal" else "cuda"
  let dev := gpuHost a q port backend op mem
  ⟨deviceName,false,gpuInput math h m objects cast copy factory,
    seed,compact crc rn q a device,fun s b req =>
      match ready rn q port metal b with
      | .error e => (s,.error (.inr e))
      | .ok c =>
        let reply := DistributionHost.host dev deviceName false s c req
        (reply.1,reply.2.mapError (Sum.inr ∘ Sum.inr))⟩

set_option linter.defProp false in
def gpu_batch (factory : Bool) (it : Iterator I X Nat (GpuError E)) (fuel : Nat) (i : I)
    (start : S × Nat) :=
  captured crc (gpu crc seed math h m objects rn q cast a port op mem backend copy device metal)
    (fun b => b.1.n) factory it fuel i start

#print axioms gpu_batch

open TerminalRoutes in
theorem copy_order (j shots : Nat) (s : S × Nat) (b : GatePlan.Body) (xs : CpuContinuation.Rows)
    (ok : convert 64 math (h j) m (objects j).1 = .ok b) (vector : (objects j).2 = some xs)
    (pos : 0 < shots) (fits : shots ≤ hostLimit) :
    let p := gpu crc seed math h m objects rn q cast a port op mem backend copy device metal true
    match copy j with
    | .error e => submit crc p (fun x => x.1.n) s (j,shots) = (s,.error (.upstream (.inl (.inr e))))
    | .ok () => p.convert j = .ok (b,some (DistributionArray.payload cast .f32 xs)) := by
  intro p
  cases hc : copy j with
  | error e =>
    have refused : p.convert j = .error (.inl (.inr e)) := by
      simp [p,gpu,gpuInput,converted,ok,vector,hc,Except.mapError,Except.map,Bind.bind,Except.bind]
    simp [submit,sample,job,sourceStandard,pos.ne',Nat.not_lt_of_ge fits,refused]
    split <;> simp
  | ok =>
    simp [p,gpu,gpuInput,converted,ok,vector,hc,Except.mapError,Except.map,Bind.bind,Except.bind]
    rfl

theorem cuda_issue (factory : Bool) (j : Nat)
    (copied : (if factory then (objects j).2 else none).isSome → copy j = .ok ()) :
    (gpuInput math h m objects cast copy factory j).bind
      (fun b => (ready rn q port false b).mapError Sum.inr) =
    (DistributionHost.prepareCuda math (h j) m (objects j).1 rn q port (DistributionArray.payload cast)
      (if factory then (objects j).2 else none)).mapError (Sum.map Sum.inl id) := by
  unfold DistributionHost.prepareCuda
  cases hc : convert 64 math (h j) m (objects j).1
  · unfold gpuInput converted; rw [hc]; rfl
  rename_i b
  generalize hv : (if factory then (objects j).2 else none) = v at *
  have same : stateArgs q (fun _ xs => xs) .f32 (v.map (DistributionArray.payload cast .f32)) =
      stateArgs q (DistributionArray.payload cast) .f32 v := by cases v <;> rfl
  have owned : (gpuInput math h m objects cast copy factory j) =
      .ok (b,v.map (DistributionArray.payload cast .f32)) := by
    unfold gpuInput converted
    rw [hc,hv]
    cases v with
    | none => rfl
    | some => rw [copied rfl]; rfl
  rw [owned]
  simp only [ready,args,same,Bool.false_eq_true,↓reduceIte,Except.mapError,Except.bind,Bind.bind]
  cases bridge (stateBody b) rn (stateArgs q (DistributionArray.payload cast) .f32 v) with
  | error => rfl
  | ok x =>
    dsimp only
    cases cudaReady (stateBody b) (stateArgs q (DistributionArray.payload cast) .f32 v) port x <;> rfl

#print axioms copy_order
#print axioms cuda_issue
end
end DistributionHistory
