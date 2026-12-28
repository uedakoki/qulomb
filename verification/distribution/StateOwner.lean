import StatePublic
import Transfer
import MetalBorrow
import StateFusion

namespace DistributionStateOwner
open PreparedHandoff PreparedHandoffSource PublicPairs DistributionOwner PreparedOwnership
open MetalEntry ObservableRoutes
noncomputable section

-- Logical names of live CUDA buffers. The adapter keeps these stable during the borrow.
structure Names where
  client : Nat
  id : StateAdmission.Buffer → Nat
  resolve : Nat → StateAdmission.Buffer
  live : ∀ b, resolve (id b) = b

def pending (s : Names) (n host : Nat) (out : StateAdmission.Banks) : Pending :=
  ⟨host,⟨0,0⟩,⟨2^n,s.client,s.id out.1.1,s.id out.1.2⟩⟩

def words (n : Nat) (m : StateAdmission.Memory) (b : StateAdmission.Buffer) :=
  (List.range (2^n)).map fun i => ShotGate.value (m b i)

def view (s : Names) (generation n : Nat) (m : StateAdmission.Memory) : DistributionOwner.Memory :=
  fun g client id => if g = generation ∧ client = s.client then words n m (s.resolve id) else []

-- Registration happens only after execution and synchronization. No host state read.
theorem prepared (s : Names) (k : Bridge) (key host : Nat) (before : Registry)
    (a : Arithmetic) (c : Circuit) (d : StateAdmission.Input E T P) (ctx : T)
    (b out : StateAdmission.Banks) (op : ShotGate.Ops) (mem : StateAdmission.Memory)
    (started : StateAdmission.start d c = .ok (ctx,b))
    (sent : StateAdmission.execute a (d.launch ctx) c.n
      (StateAdmission.ops {d with lower := StateAdmission.Fusion.lower a a.cast} c.gates c.fused) 0 b = .ok out) :
    let xs := StateAdmission.ops {d with lower := StateAdmission.Fusion.lower a a.cast} c.gates c.fused
    let x := pending s c.n host out
    let current := install .cuda k key before (.ok x)
    Installed .cuda k key before (.ok x) current ∧
    ∃ last, StateAdmission.stored a op (d.launch ctx) c.n xs 0 b mem = .ok last ∧
      StateAdmission.load last out =
        (StateAdmission.rows a xs).foldl (ShotGate.store op (StateAdmission.row c.n))
          (StateAdmission.load mem b) ∧
      ∀ t, k.sync (selected (route .cuda)) (s.client,s.id out.1.1,s.id out.1.2) = .ok →
        k.box (issue k.generation (selected (route .cuda)) host (store .cuda x.buffers)
          ⟨0,0⟩) = .ok t → k.wrap t = .ok () →
        let read := view s k.generation c.n last
        readAt .cuda current.2 read t =
          ⟨.f32,words c.n last out.1.1,words c.n last out.1.2⟩ ∧
        (let counters := ((current.2 t).map (·.accounting)).getD ⟨0,0⟩
         let owner := PreparedAccounting.Owner.mk true true counters
         ∀ limit count,
           PreparedAccounting.reduce limit owner false ⟨count,true⟩ = (owner,0) ∧
           PreparedAccounting.reduce limit owner true ⟨count,false⟩ = (owner,0) ∧
           PreparedAccounting.reduce limit owner true ⟨count,true⟩ =
             if 4*count ≤ limit then (⟨true,true,⟨4*count,4*count⟩⟩,count) else (owner,0)) ∧
        ∀ limit (terms : Terms), (∀ w ∈ (converted terms).route.requestedWords,
          PreparedGpuAction.admitted w) → ∀ bad cleanup wrap,
          Estimates .cuda k.generation key current x t c.n limit read terms bad cleanup wrap := by
  intro xs x current
  obtain ⟨last,done,eq⟩ := StateAdmission.retained a op _ _ _ _ _ _ mem
    (StateAdmission.initial_pair d c ctx b started).2 sent
  refine ⟨install_result ..,last,done,eq,?_⟩
  intro t sync boxed wrapped read
  obtain ⟨_,_,_,account,h⟩ := borrowed .cuda k key before x t read sync boxed wrapped
  constructor
  · rw [show readAt .cuda current.2 read t = _ from h]
    simp [DistributionOwner.planes,read,view,x,pending,s.live]
  constructor
  · intro counters owner limit count
    refine ⟨PreparedAccounting.rejected_reduction_does_not_charge ..,
      PreparedAccounting.unsuccessful_native_reduction_does_not_charge ..,?_⟩
    have zero : counters = ⟨0,0⟩ := account
    simp [owner,zero,PreparedAccounting.reduce,PreparedAccounting.Owner.live,PreparedAccounting.step]
    split <;> rfl
  · intro limit terms legal bad cleanup wrap
    exact estimate .cuda k key before x t c.n limit read terms sync boxed wrapped legal
      (by simp [read,view,x,pending,words]) (by simp [read,view,x,pending,words]) bad cleanup wrap

#print axioms prepared

open MetalAction MetalInterval MetalOrigin FusedMetal FusedMetal.Wide MetalNumeric
open StateAdmission (row load stored execute)
open StateAdmission.Fusion (lower hostOK planned)

-- The reduction reads the very same stored execution as the fused error bound.
theorem borrowed_error (s : Names) (k : Bridge) (key host : Nat) (before : Registry)
    (a : Arithmetic) (c : Circuit) (d : StateAdmission.Input E T P) (ctx : T)
    (b out : StateAdmission.Banks) (op : ShotGate.Ops) (mem : StateAdmission.Memory)
    (f : GateRoundoff.Format) (laws : ShotGate.Laws op f) (rate : Rate f)
    (enabled : c.fused = true)
    (started : StateAdmission.start (planned d a) c = .ok (ctx,b))
    (sent : execute a (d.launch ctx) c.n (lower a a.cast c.gates) 0 b = .ok out)
    (src : ShotGate.FiniteRow (row c.n) (load mem b))
    (uploaded : ∀ j, j < 2^c.n → ShotGate.state (row c.n) (load mem b) j = input c j)
    (valid : hostOK a c.gates = true)
    (domain : ShotGate.rowCheck op f (row c.n) (MetalNumeric.lift ∘ input c)
      (StateAdmission.rows a (lower a a.cast c.gates)) = true) :
    let x := pending s c.n host out
    let current := install .cuda k key before (.ok x)
    ∃ last, stored a op (d.launch ctx) c.n (lower a a.cast c.gates) 0 b mem = .ok last ∧
      ∀ t, k.sync (selected (route .cuda)) (s.client,s.id out.1.1,s.id out.1.2) = .ok →
        k.box (issue k.generation (selected (route .cuda)) host (store .cuda x.buffers)
          ⟨0,0⟩) = .ok t → k.wrap t = .ok () →
        let p := readAt .cuda current.2 (view s k.generation c.n last) t
        ∀ i, i < 2^c.n → ∀ im,
          |component im (p.amplitude i) - component im (StateAdmission.Fusion.reference (base a) c i)| ≤
            StateAdmission.Fusion.budget a c i im := by
  intro x current
  obtain ⟨_,_,last,done,_,near⟩ := StateAdmission.Fusion.same_call d a c ctx b out op f
    laws rate mem enabled started sent src uploaded valid domain
  have routeEq : StateAdmission.ops (planned d a) c.gates c.fused = lower a a.cast c.gates := by
    rw [enabled]; rfl
  obtain ⟨_,m,hm,_,borrow⟩ := prepared s k key host before a c d ctx b out op mem started
    (by rw [show StateAdmission.ops {d with lower := lower a a.cast} c.gates c.fused =
      lower a a.cast c.gates from routeEq]; exact sent)
  change stored a op _ _ (StateAdmission.ops (planned d a) c.gates c.fused) _ _ _ = _ at hm
  rw [routeEq,done] at hm
  cases hm
  refine ⟨last,done,?_⟩
  intro t sync box wrap p i hi im
  have eq := (borrow t sync box wrap).1
  have value : p.amplitude i = ShotGate.state (row c.n) (load last out) i := by
    unfold p current x
    rw [eq]
    simp [RetainedCpuPauli.Planes.amplitude,words,hi,ShotGate.state,ShotGate.words,
      ShotGate.index,row,load,MixedSeed.position]
  rw [value]
  exact near i hi im

#print axioms borrowed_error


open DistributionTransfer
open RetainedCpuPauli (Planes)

open DistributionMetalBorrow (Attempt Phase Allocation runGuard First writes)

-- All attempted operations, including a failing one, precede cleanup. Fresh
-- scratch/output allocations remain distinct under the device handle contract.
def Guarded (slot : PreparedOwnership.Slot) (t : Nat) : Prop :=
  ∀ (ops : List Phase) (attempt : Attempt) (cleanup : Except Failure Unit),
    let trace := runGuard attempt ops
    First attempt ops trace.1 trace.2 ∧
    (∀ op ∈ trace.1, ∀ h, Allocation.retained h ∉ writes op) ∧
    finishBorrowed trace.2 cleanup slot =
      match trace.2 with
      | .ok u => (slot,[],.ok u)
      | .error e => ({},[.close t],.error e)

theorem guarded (slot : PreparedOwnership.Slot) (t : Nat) (held : slot.handle = some t) :
    Guarded slot t := by
  intro ops attempt cleanup trace
  refine ⟨DistributionMetalBorrow.first attempt ops,?_,?_⟩
  · intro op _ h
    cases op <;> simp [writes]
  · cases slot with
    | mk key handle =>
      change handle = some t at held
      subst handle
      cases trace.2 <;> cases cleanup <;> rfl

#print axioms guarded

-- A failed fence, allocation of the Python owner or wrapper construction
-- exposes no new handle. On success the very same registry feeds estimated.
def Published (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (n : Nat) (read : DistributionOwner.Memory) (expected : Planes) : Prop :=
  let current := install d k key before (.ok x)
  let b := x.buffers
  Installed d k key before (.ok x) current ∧
  ∀ t, k.sync (selected (route d)) (b.client,b.real,b.imag) = .ok →
    k.box (issue k.generation (selected (route d)) x.host (store d b) x.counts) = .ok t →
    k.wrap t = .ok () →
    let p := readAt d current.2 read t
    Guarded (acquire current.1.slot key false none).1 t ∧
    p = expected ∧ p.precision = .f32 ∧ p.re.length = 2^n ∧ p.im.length = 2^n ∧
    ∀ limit (rows : InputRows), rows ≠ [] → (∀ r ∈ rows, ∀ f ∈ r.1, f.2 < n) →
      n ≤ 64 → ∀ invalid ports translate bad cleanup wrap,
        EstimateResult d k key before x t read n limit rows invalid ports translate bad cleanup wrap

private theorem publish (d : Backend) (k : Bridge) (key : Nat) (before : Registry)
    (x : Pending) (n : Nat) (read : DistributionOwner.Memory)
    (re : (read k.generation x.buffers.client x.buffers.real).length = 2^n)
    (im : (read k.generation x.buffers.client x.buffers.imag).length = 2^n) :
    Published d k key before x n read (DistributionOwner.planes (read k.generation)
      (x.buffers.client,x.buffers.real,x.buffers.imag,x.buffers.extent)) := by
  refine ⟨install_result ..,?_⟩
  intro t sync boxed wrapped p
  have hit := borrowed d k key before x t read sync boxed wrapped
  have same := hit.2.2.2.2
  refine ⟨guarded _ t hit.1,same,?_,?_,?_,?_⟩
  · rw [show p = _ from same]; rfl
  · rw [show p = _ from same]; exact re
  · rw [show p = _ from same]; exact im
  intro limit rows ne inside width
  exact estimated d k key before x t read sync boxed wrapped n limit rows ne inside width

open DistributionCuda.Entry (Surface)
open DistributionState (CudaPorts cudaInput surface translate)
open DistributionMetalBorrow (Storage)

-- The owner path stops at the current banks. install performs the single
-- barrier on these handles; it never calls the host-vector readback port.
def cudaOutput (s : Names) (host : Nat) (a : Arithmetic) (c : Circuit) (port : CudaPorts T) :
    Except Surface Pending := do
  let d := cudaInput a port
  let (ctx,b) ← (StateAdmission.start d c).mapError translate
  let out ← (execute a (port.launch ctx) c.n (StateAdmission.ops d c.gates c.fused) 0 b).mapError surface
  return pending s c.n host out

def CudaPublication (s : Names) (k : Bridge) (key host : Nat) (before : Registry)
    (a : Arithmetic) (c : Circuit) (port : CudaPorts T) (op : ShotGate.Ops) (mem : StateAdmission.Memory) : Prop :=
    let d := cudaInput a port
    let xs := StateAdmission.ops d c.gates c.fused
    let result := cudaOutput s host a c port
    match StateAdmission.start d c with
    | .error e => result = .error (translate e)
    | .ok (ctx,b) =>
      match execute a (port.launch ctx) c.n xs 0 b with
      | .error e => result = .error (surface e)
      | .ok out =>
        let x := pending s c.n host out
        result = .ok x ∧ ∃ last, stored a op (port.launch ctx) c.n xs 0 b mem = .ok last ∧
          load last out = (StateAdmission.rows a xs).foldl (ShotGate.store op (row c.n)) (load mem b) ∧
          (∀ (f : GateRoundoff.Format), ShotGate.Laws op f → Rate f →
            ShotGate.FiniteRow (row c.n) (load mem b) →
            (∀ j, j < 2^c.n → ShotGate.state (row c.n) (load mem b) j = input c j) →
            ShotGate.rowCheck op f (row c.n) (lift ∘ input c) (StateAdmission.rows a xs) = true →
            ShotGate.FiniteRow (row c.n) (load last out) ∧
            Close (2^c.n) (ShotGate.state (row c.n) (load last out))
              ((StateAdmission.rows a xs).foldl ShotGate.next (lift ∘ input c))) ∧
          Published .cuda k key before x c.n (view s k.generation c.n last)
            ⟨.f32,words c.n last out.1.1,words c.n last out.1.2⟩

theorem cuda_published (s : Names) (k : Bridge) (key host : Nat) (before : Registry)
    (a : Arithmetic) (c : Circuit) (port : CudaPorts T) (op : ShotGate.Ops) (mem : StateAdmission.Memory) :
    CudaPublication s k key host before a c port op mem := by
  unfold CudaPublication
  intro d xs result
  cases started : StateAdmission.start d c with
  | error => unfold result cudaOutput; dsimp only; rw [show StateAdmission.start (cudaInput a port) c = _ from started]; rfl
  | ok pair =>
    obtain ⟨ctx,b⟩ := pair
    have same : result = ((execute a (port.launch ctx) c.n xs 0 b).mapError surface).map (pending s c.n host) := by
      unfold result cudaOutput
      simp only [show StateAdmission.start (cudaInput a port) c = _ from started, Except.mapError,
        Bind.bind, Except.bind]
      unfold xs d
      cases execute a (port.launch ctx) c.n (StateAdmission.ops (cudaInput a port) c.gates c.fused) 0 b <;> rfl
    dsimp only
    rw [same]
    cases sent : execute a (port.launch ctx) c.n xs 0 b with
    | error => rfl
    | ok out =>
      obtain ⟨last,done,eq⟩ := StateAdmission.retained a op _ _ _ _ _ _ mem
        (StateAdmission.initial_pair d c ctx b started).2 sent
      refine ⟨rfl,last,done,eq,?_,?_⟩
      · intro f laws rate finite same domain
        obtain ⟨_,last',stored',fin,near,_⟩ := StateAdmission.returned d a c ctx b out op f laws
          rate mem started sent finite same domain
        change stored a op (port.launch ctx) c.n xs 0 b mem = .ok last' at stored'
        rw [done] at stored'
        cases stored'
        exact ⟨fin,near⟩
      have registered := publish .cuda k key before (pending s c.n host out) c.n
        (view s k.generation c.n last) (by simp [pending,view,words]) (by simp [pending,view,words])
      simpa only [DistributionOwner.planes,pending,view, true_and, ite_true, s.live, and_self] using registered

#print axioms cuda_published

def metalOutput (s : Storage) (host : Nat) (rt : Runtime) (a : Arithmetic) (c : Circuit) :=
  ((raw rt a c).mapError surface).map fun live =>
    DistributionMetalBorrow.prepare s (build a c).len host ⟨0,0⟩ (active live.owners)

def MetalPublication (s : Storage) (k : Bridge) (key host : Nat) (before : Registry)
    (rt : Runtime) (a : Arithmetic) (c : Circuit) : Prop :=
    let result := metalOutput s host rt a c
    let len := (build a c).len
    let stop := (schedule (build a c)).length
    match raw rt a c with
    | .error e => result = .error (surface e)
    | .ok live =>
      let pair := active live.owners
      let x := DistributionMetalBorrow.prepare s len host ⟨0,0⟩ pair
      let final := snapshot (s.execution k.generation stop) pair
      result = .ok x ∧
      (∀ (f : GateRoundoff.Format), Rate f → domain f.radius a c →
        Uploaded (build a c) (input c) (s.execution k.generation 0) →
        LocalDevice rt f (s.execution k.generation) (build a c) a (initial c) (schedule (build a c)) →
        DistributionRun.Written a rt c f (s.execution k.generation) pair) ∧
      ∀ seen, DistributionMetalBorrow.Local s k.generation stop len seen →
        let read := s.view (stop+seen.length) len
        let p := DistributionOwner.planes (read k.generation)
          (s.client,s.id pair.1,s.id pair.2,len)
        Published .metal k key before x c.n read p ∧
        ∀ i < len, p.amplitude i = final i

theorem metal_published (s : Storage) (k : Bridge) (key host : Nat) (before : Registry)
    (rt : Runtime) (a : Arithmetic) (c : Circuit) :
    MetalPublication s k key host before rt a c := by
  unfold MetalPublication
  intro result len stop
  unfold result metalOutput
  cases h : raw rt a c with
  | error => rfl
  | ok live =>
    dsimp only
    let pair := active live.owners
    let x := DistributionMetalBorrow.prepare s len host ⟨0,0⟩ pair
    let final := snapshot (s.execution k.generation stop) pair
    refine ⟨rfl,fun f rate inputs copy dev =>
      DistributionRun.buffers a rt c f live h rate inputs _ copy dev,?_⟩
    intro seen localStep
    let read := s.view (stop+seen.length) len
    let p := DistributionOwner.planes (read k.generation) (s.client,s.id pair.1,s.id pair.2,len)
    refine ⟨publish .metal k key before x c.n read ?_ ?_,?_⟩
    · simp [read,Storage.view,len,build]
    · simp [read,Storage.view,len,build]
    intro i hi
    have stable := DistributionMetalBorrow.stable s k.generation stop seen.length len pair
      (DistributionMetalBorrow.untouched s k.generation stop len seen pair localStep) i hi
    change p.amplitude i = final i
    rw [← show _ = final i from stable]
    simp [p,DistributionOwner.planes,read,Storage.view,RetainedCpuPauli.Planes.amplitude,
      hi,snapshot,Storage.execution]

#print axioms metal_published

open DistributionCuda.Entry (Native expose)
open DistributionState (planFault)
variable {body : GatePlan.Body}

-- NoReadback is a distinct host-cache mode even on CUDA. The saved image
-- supplies snapshot capacity; table capacity comes from this invocation.
def accounting (abi : GatePlan.ABI) (q : GatePlan.Request body Native) (p : GatePlan.Image) :
    Except (GatePlan.Failure Native) Nat := do
  let demand := {GatePlan.demand abi q p with raw := 0, returned := 0}
  GatePlan.fit demand.construction
  let peak ← (GateCache.estimate (2^64-1) demand).mapError fun _ => GatePlan.Failure.overflow
  let persistent := p.state + p.snapshotBytes
  GatePlan.fit persistent
  let temporary := GateCache.sourcePeak demand.gates demand.reduction
    (demand.device + demand.output) demand.cpu
  GatePlan.fit (persistent + temporary)
  return max (persistent + temporary) peak

theorem accounted (abi : GatePlan.ABI) (q : GatePlan.Request body Native) (p : GatePlan.Image) :
    let d := GatePlan.demand abi q p
    let bytes := p.state + p.snapshotBytes +
      GateCache.sourcePeak d.gates d.reduction (d.device + d.output) d.cpu
    accounting abi q p =
      if d.construction < 2^64 ∧ bytes < 2^64 then .ok (max bytes d.construction)
      else .error .overflow := by
  dsimp only
  unfold accounting
  generalize hd : GatePlan.demand abi q p = d
  have persistent : d.persistent = p.state := by rw [← hd]; rfl
  have cap : d.device + d.output ≤ GateCache.sourcePeak d.gates d.reduction
      (d.device + d.output) d.cpu := le_trans (le_max_right ..) (le_max_left ..)
  simp only [GatePlan.fit,GateCache.estimate,GateCache.HostSnapshot.readback_uses_current_sizes,
    List.sum_cons,List.sum_nil,Nat.add_zero,Except.mapError,bind,Except.bind,pure,Except.pure]
  split_ifs <;> first | rfl | omega | simp only [Except.ok.injEq]; omega

-- After cache lookup/construction, replay the table checks with current capacities.
-- Only the final totals change for prepared execution.
def checkedOutput (a : Arithmetic) (abi : GatePlan.ABI) (q : GatePlan.Request body Native)
    (saved : GatePlan.Extra) (run : Circuit → Nat → Except Surface Pending) :
    Except Surface Pending := do
  let p := GatePlan.image a abi body q.key saved
  let _ ← (HostSnapshot.copies (GatePlan.visit abi q p q.current)
    GatePlan.checks.dropLast).mapError planFault
  let peak ← (accounting abi q p).mapError planFault
  run ⟨body.n,body.gates,q.key.fused,q.current⟩ peak

theorem checked_output (a : Arithmetic) (abi : GatePlan.ABI) (q : GatePlan.Request body Native)
    (saved : GatePlan.Extra) (run : Circuit → Nat → Except Surface Pending) :
    let p := GatePlan.image a abi body q.key saved
    let d := GatePlan.demand abi q p
    let bytes := 8*2^body.n + p.snapshotBytes +
      GateCache.sourcePeak d.gates d.reduction (d.device + d.output) d.cpu
    checkedOutput a abi q saved run =
      match HostSnapshot.copies (GatePlan.visit abi q p q.current)
          [.generic,.deviceTable,.state,.hostTable] with
      | .error e => .error (planFault e)
      | .ok _ => if d.construction < 2^64 ∧ bytes < 2^64 then
          run ⟨body.n,body.gates,q.key.fused,q.current⟩ (max bytes d.construction)
        else .error (expose .ResourceSizeOverflow) := by
  intro p d bytes
  unfold checkedOutput
  dsimp only
  rw [accounted]
  change (Except.bind ((HostSnapshot.copies (GatePlan.visit abi q p q.current)
    [.generic,.deviceTable,.state,.hostTable]).mapError planFault) _) = _
  cases HostSnapshot.copies (GatePlan.visit abi q p q.current)
    [.generic,.deviceTable,.state,.hostTable] <;> simp only [Except.mapError,Except.bind,bind]
  split_ifs <;> first | rfl | contradiction

#print axioms accounted
#print axioms checked_output
end
end DistributionStateOwner
