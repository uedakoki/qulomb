import CudaHistory
import WideWorkspace

namespace DistributionCuda.Entry
open GpuCall MixedSeed GpuMixedReplay GpuShotDescriptor SeedOrigin ShotOutcomeWidth
open DeviceAdmission GpuShotPublication MeasurementHistory DeviceResources

abbrev Raw (G : Type) := G ⊕ Descriptor

structure Input (G : Type) where
  n : Nat
  bits : Nat
  gates : List (Raw G)
  shots : Nat
  seed : Option U64
  precision : Precision

inductive Reject where
  | admission (e : Rejection)
  | shape | duplicate | target (q : Nat) | classical | width | index | shotRange
  | uploadBytes | qubitCount | stateBytes | registerBytes | probabilityBytes
  | unsupported (gate : Nat) | localError (fault : Native)

-- External calls report only their local failure. The order and occurrence
-- indices of the calls are derived below, never supplied as a trace.
inductive Site where
  | targets (i : Nat) | cbits (i : Nat) | descriptor (i : Nat)
  | reserve | snapshot | context | limit | page | grid (index : Nat) | wide (site : Workspace.Check)
  | state | scratch | probability | outcome | classical | status
  | uploadTargets (i : Nat) | uploadCbits (i : Nat)

structure Ports (G : Type) where
  build : Build
  forced : Bool
  arity : G → Option Nat
  f64Payload : G → Bool
  launch : Launch G
  gate : Nat → Nat → G → Except Reject Unit
  cap : Nat
  -- Rust size_of values for this build, not per-request byte totals.
  inputSize : Nat
  deviceSize : Nat
  entrySize : Nat
  allocated : Site → Nat → Bool
  attempt : Site → Nat → Except Native Unit
  wideGrid : Nat → Nat → Nat → Except Workspace.GridError Unit
  stale : Nat → Nat
  tree : (k : Nat) → {b : WideRank.Blocks // 32 < k → b.binsInOrder = List.range (2^k)}
  fp : Arithmetic
  clock : Option (BitVec 128)
  pid : BitVec 32
  nonce : U64

def pairs (n bits : Nat) : List Nat → List Nat → List (Nat × Nat) → Except Reject Unit
  | _,_,[] => .ok ()
  | qs,cs,(q,c)::rest =>
    if q ∈ qs ∨ c ∈ cs then .error .duplicate
    else if n ≤ q then .error (.target q)
    else if bits ≤ c then .error .classical
    else pairs n bits (q::qs) (c::cs) rest

variable (q : Input G) (p : Ports G)

def descriptor (i : Nat) (d : Descriptor) : Except Reject MeasurementOp := do
  if d.1.isEmpty then throw .shape
  if shape : d.2.length = d.1.length then
    pairs q.n q.bits [] [] (d.1.zip d.2)
    if width : d.1.length < 64 then
      if fits : (∀ t ∈ d.1, t < 2^32) ∧ (∀ c ∈ d.2, c < 2^32) then
        let tree := p.tree d.1.length
        return ⟨d,p.stale i,tree.val,⟨fits,width,shape⟩,tree.property⟩
      else throw .index
    else throw .width
  else throw .shape

-- Width is bounded by 63, so descriptor byte lengths fit in usize.
def sizes : Option Reject :=
  let ms := q.gates.filterMap Sum.getRight?
  if q.gates.countP Sum.isRight > 2^32 then some (.localError .ResourceSizeOverflow)
  else if q.n ≥ 64 then some .qubitCount
  else if 8 * 2^q.n ≥ 2^64 then some .stateBytes
  else if !ms.isEmpty && q.bits + 63 ≥ 2^64 then some .registerBytes
  else if ms.any (fun d => decide (4 * 2^d.1.length ≥ 2^64)) then some .probabilityBytes
  else if !ms.isEmpty && q.gates.any (fun
    | .inr _ => false
    | .inl g =>
      let k := (p.arity g).getD 0
      -- Offset zero: device and conversion planes, one staging plane, masks.
      decide (2 ≤ k ∧ (if p.f64Payload g then 5 else 3) * (4 * (2^k)^2) + 24*k ≥ 2^64))
    then some .uploadBytes
  else none

def scan (i : Nat) (pending : Option Reject) : List (Raw G) → Except Reject (List (Instruction G))
  | [] =>
    if q.shots > 2^32 then .error .shotRange
    else match (sizes q p).or pending with
      | some e => .error e
      | none => if q.precision != .f32 then .error (.admission .unsupportedCapability)
                else .ok []
  | .inl g::rest =>
    match p.gate q.n i g with
    | .error (.unsupported _) =>
      (scan (i+1) (pending.or (some (.unsupported i))) rest).map (.inl g :: ·)
    | .error e => .error e
    | .ok () => (scan (i+1) pending rest).map (.inl g :: ·)
  | .inr d::rest =>
    match descriptor q p i d with
    | .error .index =>
      (scan (i+1) (pending.or (some .index)) rest).bind fun _ => .error .index
    | .error e => .error e
    | .ok m => do
      let tail ← scan (i+1) pending rest
      return .inr m :: tail

-- Changing every allocation/device result leaves the entire validation pass unchanged.
theorem scan_independent (i : Nat) (pending : Option Reject) (raw : List (Raw G))
    (other : Site → Nat → Except Native Unit) (alloc : Site → Nat → Bool) :
    scan q {p with attempt := other, allocated := alloc} i pending raw = scan q p i pending raw := by
  induction raw generalizing i pending with
  | nil => rw [scan,scan]; rfl
  | cons head tail ih =>
    cases head <;> simp only [scan,ih] <;> rfl

def erase : Instruction G → Raw G
  | .inl g => .inl g
  | .inr m => .inr m.d

theorem same_descriptor (i : Nat) (d : Descriptor) (m : MeasurementOp)
    (ok : descriptor q p i d = .ok m) : m.d = d := by
  unfold descriptor at ok
  simp only [bind,Except.bind,pure,Except.pure,throw,MonadExcept.throw] at ok
  split at ok <;> simp_all <;> repeat first | split at ok | contradiction | cases ok; rfl

def InRange (code : List (Instruction G)) :=
  ∀ m, Sum.inr m ∈ code → m.d.1.Nodup ∧ (∀ t ∈ m.d.1, t < q.n) ∧
    ∀ c ∈ m.d.2, c < q.bits

private theorem valid_pairs (n bits : Nat) (ts cs qs ds : List Nat)
    (len : cs.length = ts.length) (ok : pairs n bits qs ds (ts.zip cs) = .ok ()) :
    ts.Nodup ∧ (∀ t ∈ ts, t < n ∧ t ∉ qs) ∧ ∀ c ∈ cs, c < bits := by
  induction ts generalizing cs qs ds with
  | nil => cases cs <;> simp_all
  | cons t ts ih =>
    cases cs with
    | nil => simp at len
    | cons c cs =>
      simp only [List.zip_cons_cons,pairs] at ok
      repeat' first | contradiction | split at ok
      obtain ⟨nd,safe,dest⟩ := ih cs (t::qs) (c::ds) (Nat.succ.inj len) ok
      refine ⟨List.nodup_cons.mpr ⟨?_,nd⟩,?_,?_⟩
      · exact fun mem => (safe t mem).2 (by simp)
      · intro x mem
        rcases List.mem_cons.mp mem with rfl | tail
        · exact ⟨by omega,by simp_all⟩
        · exact ⟨(safe x tail).1,fun h => (safe x tail).2 (List.mem_cons_of_mem _ h)⟩
      · intro x mem
        rcases List.mem_cons.mp mem with rfl | tail
        · omega
        · exact dest x tail

theorem descriptor_range (i : Nat) (d : Descriptor) (m : MeasurementOp)
    (ok : descriptor q p i d = .ok m) :
    m.d.1.Nodup ∧ (∀ t ∈ m.d.1, t < q.n) ∧ ∀ c ∈ m.d.2, c < q.bits := by
  have same := same_descriptor q p i d m ok
  rw [same]
  unfold descriptor at ok
  simp only [bind,Except.bind,pure,Except.pure,throw,MonadExcept.throw] at ok
  repeat' first | contradiction | split at ok
  obtain ⟨nd,ts,cs⟩ := valid_pairs q.n q.bits d.1 d.2 [] [] (by assumption) (by assumption)
  exact ⟨nd,fun t h => (ts t h).1,cs⟩

theorem same_code (i : Nat) (pending : Option Reject) (raw : List (Raw G)) (code)
    (ok : scan q p i pending raw = .ok code) : code.map erase = raw ∧ q.shots ≤ 2^32 ∧
      (q.n < 64 ∧ q.gates.countP Sum.isRight ≤ 2^32) ∧ InRange q code := by
  induction raw generalizing i pending code with
  | nil =>
    rw [scan] at ok
    split at ok <;> try contradiction
    rename_i bound
    split at ok <;> try contradiction
    split at ok <;> try contradiction
    cases ok
    refine ⟨rfl,Nat.le_of_not_gt bound,?_,by simp [InRange]⟩
    by_cases large : q.gates.countP Sum.isRight > 2^32
    · simp_all [sizes,Option.or]
    by_cases bad : q.n ≥ 64
    · simp_all [sizes,Option.or]
    · omega
  | cons head tail ih =>
    cases head with
    | inl g =>
      rw [scan] at ok
      split at ok <;> try contradiction
      all_goals
        rename_i h
        simp only [Except.map] at ok
        split at ok <;> try contradiction
        rename_i rest passed
        cases ok
        obtain ⟨order,fit,n,valid⟩ := ih _ _ rest passed
        exact ⟨congrArg (Sum.inl g :: ·) order,fit,n,by simpa [InRange] using valid⟩
    | inr d =>
      rw [scan] at ok
      cases h : descriptor q p i d with
      | error e =>
        rw [h] at ok
        cases e <;> try contradiction
        cases t : scan q p (i+1) (pending.or (some .index)) tail <;>
          simp only [t,Except.bind] at ok <;> contradiction
      | ok m =>
        rw [h] at ok
        simp only [bind,Except.bind,pure,Except.pure] at ok
        cases t : scan q p (i+1) pending tail <;> rw [t] at ok <;> cases ok
        obtain ⟨order,fit,n,valid⟩ := ih _ _ _ t
        refine ⟨by simp only [List.map_cons,erase,same_descriptor q p i d m h,order],fit,n,?_⟩
        intro x mem
        rcases List.mem_cons.mp mem with eq | tail
        · cases eq; exact descriptor_range q p i d m h
        · exact valid x tail

abbrev Page := Site × Nat

def nativeFault : Fault → Native
  | .backend => .BackendExecutionFailed
  | .allocation n => .ResourceAllocationFailed n
  | .quota n cap => .ResourceLimitExceeded n cap

def widePages (device : Workspace.Backend) (rows bins operand : Nat) : List Page :=
  (Workspace.steps device rows bins operand).map fun (site,n) => (.wide site,n)

def probe (site : Site) (units : Nat) : Except Native Unit :=
  match site with
  | .wide step => Workspace.check p.cap p.wideGrid (p.allocated site) step units
  | .page => if units > p.cap then .error (.ResourceLimitExceeded units p.cap) else .ok ()
  | .descriptor _ | .reserve | .targets _ | .cbits _ | .state | .scratch | .probability | .outcome
  | .classical | .status | .uploadTargets _ | .uploadCbits _ =>
    -- The allocator supplies success/failure only, never the public byte count.
    if p.allocated site units then .ok () else .error (.ResourceAllocationFailed units)
  | _ => p.attempt site units

def materialize (page : Page) (units : Nat) : Except Native Page :=
  (probe p page.1 units).map fun _ => page

def peakWidth : List (Raw G) → Nat
  | [] => 0
  | .inl _ :: xs => peakWidth xs
  | .inr d :: xs => max d.1.length (peakWidth xs)

theorem checked_width (code : List (Instruction G)) :
    peakWidth (code.map erase) < 64 ∧
    ∀ m, Sum.inr m ∈ code → m.d.1.length ≤ peakWidth (code.map erase) := by
  induction code with
  | nil => simp [peakWidth]
  | cons x xs ih =>
    cases x with
    | inl g => simpa [erase,peakWidth] using ih
    | inr m =>
      have valid := m.accepted.2.1
      simp only [List.map_cons,erase,peakWidth]
      refine ⟨by omega,?_⟩
      intro d mem
      rcases List.mem_cons.mp mem with eq | tail
      · cases eq; exact Nat.le_max_left _ _
      · exact Nat.le_trans (ih.2 d tail) (Nat.le_max_right _ _)

theorem workspace_for (code : List (Instruction G)) (same : code.map erase = q.gates)
    (m : MeasurementOp) (mem : Sum.inr m ∈ code) (rows : Nat) (wide : 32 < m.d.1.length) :
    ∃ counts largest, Workspace.levels 6 (2^m.d.1.length) = some counts ∧
      Workspace.levels 6 (2^peakWidth q.gates) = some largest ∧
      Workspace.bytes rows counts ≤ Workspace.bytes rows largest ∧
      Workspace.bytes rows largest ≤ rows * 2^peakWidth q.gates * 4 := by
  rw [← same]
  exact Workspace.reuse _ _ _ wide ((checked_width code).2 m mem) (checked_width code).1

-- This sequential reference projects one logical shot onto row zero.
-- Its allocation and readback order is local to that model. ShotStorage
-- models the shared batch schedule, including the active CUDA prefix.
def stages (code : List (Instruction G)) : List Page :=
  let scratch := code.any fun
    | .inl g => decide (2 ≤ (p.arity g).getD 0)
    | .inr _ => false
  let ms := code.filterMap Sum.getRight?
  let bins := 2^peakWidth (code.map erase)
  let bytes := 8 * 2^q.n
  let pages := [4*2^q.n,4*bins,4*sourceOutcomeWords bins,4*sourceCudaWords q.bits,4] ++
    ms.map (fun m => 4*m.d.1.length) ++ code.flatMap (fun
      | .inl g => CudaRawResource.unitary ((p.arity g).getD 0)
      | .inr _ => [])
  let grids := [max (2^q.n) (sourceCudaWords q.bits),2^q.n,1] ++
    ms.map (fun m => 2^m.d.1.length)
  let uploads : List Page := ms.zipIdx.flatMap fun (m,i) =>
    [(.uploadTargets i,4*m.d.1.length),(.uploadCbits i,4*m.d.2.length)]
  [(.snapshot,0),(.context,0),(.limit,0)] ++
    pages.map (fun bytes => (.page,bytes)) ++
    grids.zipIdx.map (fun (work,i) => (.grid i,work)) ++
    widePages .cuda 1 bins bins ++
    [(.state,bytes)] ++ (if scratch then [(.scratch,bytes)] else []) ++
    [(.probability,4*bins),(.outcome,4*sourceOutcomeWords bins),
     (.classical,4*sourceCudaWords q.bits),(.status,4)] ++ uploads

-- Grouped setup checkpoints retain occurrence and requested size. A failed
-- checkpoint reports the completed checkpoints in reverse order, not physical frees.
def setup (xs : List Page) :=
  acquire Prod.snd (materialize p) (fun live => .ok live) xs []

theorem setup_order (xs : List Page) :
    setup p xs = (.ok xs,xs.reverse) ∨
    ∃ prior bad later fault, xs = prior ++ bad::later ∧
      (∀ a ∈ prior, probe p a.1 a.2 = .ok ()) ∧
      probe p bad.1 bad.2 = .error fault ∧ setup p xs = (.error fault,prior.reverse) := by
  have split : (∀ a ∈ xs, probe p a.1 a.2 = .ok ()) ∨
      ∃ prior bad later fault, xs = prior ++ bad::later ∧
        (∀ a ∈ prior, probe p a.1 a.2 = .ok ()) ∧ probe p bad.1 bad.2 = .error fault := by
    induction xs with
    | nil => exact .inl (by simp)
    | cons a rest ih =>
      cases h : probe p a.1 a.2 with
      | error e => exact .inr ⟨[],a,rest,e,rfl,by simp,h⟩
      | ok u =>
        cases u
        rcases ih with all | ⟨prior,bad,later,e,rfl,good,stop⟩
        · exact .inl (List.forall_mem_cons.mpr ⟨h,all⟩)
        · exact .inr ⟨a::prior,bad,later,e,rfl,List.forall_mem_cons.mpr ⟨h,good⟩,stop⟩
  rcases split with all | ⟨prior,bad,later,e,rfl,good,stop⟩
  · left
    simpa [setup] using release_after_work Prod.snd (materialize p)
      (fun live => .ok live) id xs (by intro a ha; simp [materialize,all a ha,Except.map])
  · right
    refine ⟨prior,bad,later,e,rfl,good,stop,?_⟩
    simpa [setup] using allocation_failure Prod.snd (materialize p)
      (fun live => .ok live) id prior later bad (fun _ => e)
      (by intro a ha; simp [materialize,good a ha,Except.map])
      (by simp [materialize,stop,Except.map])

inductive HostBuffer where
  | status | words | key | entries

-- At the local read_one boundary, none means a failed read. A successful
-- exact-size register transfer copies the current row; no second key is supplied.
structure Readback where
  init : Except Fault Unit
  gates : Except Fault Unit
  synced : Bool
  status : Option (List (BitVec 8))
  rowBytes : Option Nat
  reserve : HostBuffer → Nat → Bool

def reserve (io : Readback) (slot : HostBuffer) (bytes : Nat) : Except Fault Unit :=
  if io.reserve slot bytes then .ok () else .error (.allocation bytes)

def copyWords (io : Readback) (slot : HostBuffer) (count : Nat) (returned : Option Nat) :
    Except Fault Unit :=
  if returned = some (4*count) then reserve io slot (4*count) else .error .backend

-- Local successful transfer contract: the four bytes of each current word
-- arrive in little-endian order. Chunking and reassembly belong to Qulomb.
def wire (w : BitVec 32) : List (BitVec 8) :=
  [w.extractLsb' 0 8,w.extractLsb' 8 8,w.extractLsb' 16 8,w.extractLsb' 24 8]

def fromLE (a b c d : BitVec 8) : BitVec 32 := d ++ c ++ b ++ a

def unpack : List (BitVec 8) → Register
  | a::b::c::d::tail => fromLE a b c d :: unpack tail
  | _ => []

theorem exact_copy (row : Register) :
    (row.flatMap wire).length = 4*row.length ∧ unpack (row.flatMap wire) = row := by
  induction row with
  | nil => exact ⟨rfl,rfl⟩
  | cons w tail ih =>
    have word : fromLE (w.extractLsb' 0 8) (w.extractLsb' 8 8)
        (w.extractLsb' 16 8) (w.extractLsb' 24 8) = w := by
      unfold fromLE
      bv_decide
    rw [List.flatMap_cons]
    constructor
    · rw [List.length_append,ih.1,List.length_cons,Nat.mul_add]
      change 4 + _ = _
      omega
    · simp only [wire,List.cons_append,List.nil_append,unpack,word,ih.2]

def statusWord (io : Readback) : Nat :=
  match io.status with
  | some [a,b,c,d] => (fromLE a b c d).toNat
  | _ => 0 -- unreachable after a successful status read

def earlierKeys (r : Request) (ops : List Op) (s : Nat) : List Nat :=
  (List.range s).filterMap fun i =>
    (through r ops (i+1)).toOption.map fun y => WideRank.publicKey y.classical

def recordKey (io : Readback) (entrySize : Nat) (keys : List Nat) (k : Nat) : Except Fault Unit :=
  let counts := ShotHistogram.aggregate keys
  if ShotHistogram.lookup k counts = 0 then reserve io .entries ((counts.length+1)*entrySize)
  else .ok ()

def checks (io : Readback) (words entrySize : Nat) (keys : List Nat) (row : Option Register) :
    GpuShotPublication.Shot :=
  (fun phase => match phase with
    | "initialize" => io.init
    | "gates" => io.gates
    | "fence" => if io.synced then .ok () else .error .backend
    | "statusRead" => copyWords io .status 1 (io.status.map List.length)
    | "rowsRead" => copyWords io .words words io.rowBytes
    | "key" => reserve io .key (8*((words+1)/2))
    | "insert" =>
      (row.map fun reg =>
        recordKey io entrySize keys (WideRank.publicKey (unpack (reg.flatMap wire)))).getD (.ok ())
    | _ => .ok (), statusWord io)

abbrev Read := Request → List Op → Nat → Readback

def request : Request := ⟨0,q.shots,q.n,2^q.n,sourceCudaWords q.bits,p.fp⟩

def observations (read : Read) (code : List (Instruction G)) : List GpuShotPublication.Shot :=
  let ops := code.map (lower p.arity p.launch .cuda)
  let resolved := (cuda_shot_seed q.seed p.clock p.pid p.nonce).1
  match resolved with
  | .error _ => []
  | .ok seed =>
    let r := {request q p with seed := seed}
    ((List.range q.shots).takeWhile fun s => (through r ops s).isOk).map fun s =>
      checks (read r ops s) r.words p.entrySize (earlierKeys r ops s)
        ((through r ops (s+1)).toOption.map (·.classical))

inductive Ready (G : Type) where
  | empty | unmeasured (shots : Nat) | measured (code : List (Instruction G))

def descriptors (code : List (Instruction G)) : List Page :=
  -- Gate position identifies the occurrence. Only measurements occupy host slots.
  let ms := code.zipIdx.filterMap fun (op,i) => op.getRight?.map fun m => (m,i)
  let storage : List Page := ms.zipIdx.flatMap fun ((m,i),ordinal) =>
    [(.targets i,m.d.1.length*4),(.cbits i,m.d.1.length*4),
     (.descriptor i,min ((ordinal+1)*p.inputSize) (2^64-1))]
  -- try_reserve_exact(0) needs no allocation.
  if ms.isEmpty then [] else storage ++ [(.reserve,min (ms.length*p.deviceSize) (2^64-1))]

def finish (code : List (Instruction G)) : Except Reject (Ready G) :=
  let ms := code.filterMap Sum.getRight?
  match (setup p (descriptors p code)).1 with
    | .error e => .error (.localError e)
    | .ok _ =>
      if ms.isEmpty then .ok (.unmeasured q.shots)
      else match (setup p (stages q p code)).1 with
        | .error e => .error (.localError e)
        | .ok _ => .ok (.measured code)

def preflight : Except Reject (Ready G) :=
  match admitted p.build false p.forced .cuda q.precision with
  | .error e => .error (.admission e)
  | .ok _ =>
    if q.shots = 0 then .ok .empty
    else match scan q p 0 none q.gates with
      | .error e => .error e
      | .ok code => finish q p code

theorem admission_first (err : Rejection)
    (denied : admitted p.build false p.forced .cuda q.precision = .error err) :
    preflight q p = .error (.admission err) := by rw [preflight,denied]

theorem checked (code : List (Instruction G)) (ok : preflight q p = .ok (.measured code)) :
    code.map erase = q.gates ∧ sourceCudaShotIndexFits q.shots ∧
    (setup p (stages q p code)).1 = .ok (stages q p code) ∧ q.n < 64 ∧ InRange q code := by
  unfold preflight at ok
  split at ok <;> try contradiction
  split at ok <;> try cases ok
  split at ok <;> try contradiction
  rename_i result pass
  obtain ⟨order,bound,n,valid⟩ := same_code q p 0 none _ result pass
  have fits := (cuda_rng_limit q.shots).mpr bound
  unfold finish at ok
  dsimp only at ok
  split at ok <;> try contradiction
  split at ok
  · cases ok
  rcases setup_order p (stages q p result) with done | ⟨prior,bad,tail,e,_,_,_,done⟩
  · rw [done] at ok
    cases ok
    exact ⟨order,fits,by rw [done],n.1,valid⟩
  · rw [done] at ok
    cases ok

theorem ordinal_bound (code : List (Instruction G))
    (ok : preflight q p = .ok (.measured code)) : q.gates.countP Sum.isRight ≤ 2^32 := by
  unfold preflight at ok
  split at ok <;> try contradiction
  split at ok <;> try cases ok
  split at ok <;> try contradiction
  rename_i result pass
  exact (same_code q p 0 none _ result pass).2.2.1.2

theorem occurrences (code : List (Instruction G)) (b : GpuShotTrajectory.Backend) :
    (code.map (lower p.arity p.launch b)).countP measured =
      (code.map erase).countP Sum.isRight := by
  induction code with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [List.countP_cons,erase,lower,measured,ih]

theorem connected (read : Read) (code : List (Instruction G))
    (ok : preflight q p = .ok (.measured code))
    (ordinals : q.gates.countP Sum.isRight ≤ 2^32) :
    code.map erase = q.gates ∧
    Publication p.arity p.launch (.cuda (observations q p read code)) (request q p) code
      q.seed p.clock p.pid p.nonce := by
  obtain ⟨order,fit,_⟩ := checked q p code ok
  refine ⟨order,published_cuda _ _ _ rfl _ _ _ _ _ _ fit ?_⟩
  rw [occurrences,order]
  exact ordinals


-- The allocator can fail at any site. It is not consulted on either rejection.
theorem unsupported_first (i prior : Nat) (g : G) (d : Descriptor) (m : MeasurementOp)
    (unsupported : p.gate q.n i g = .error (.unsupported prior))
    (valid : descriptor q p (i+1) d = .ok m)
    (range : q.shots ≤ 2^32) (fit : sizes q p = none) :
    scan q p i none [.inl g,.inr d] = .error (.unsupported i) := by
  simp [scan,unsupported,valid,fit,Nat.not_lt.mpr range,Option.or,Except.map,bind,Except.bind]

theorem deferred (i prior : Nat) (g : G) (d : Descriptor) (rest : List (Raw G))
    (unsupported : p.gate q.n i g = .error (.unsupported prior)) (e : Reject)
    (failed : descriptor q p (i+1) d = .error e) (invalid : e ≠ .index) :
    scan q p i none (.inl g:: .inr d::rest) = .error e := by
  rw [scan,unsupported,scan,failed]
  cases e <;> first | contradiction | rfl

-- No separate register or key is supplied to the host insertion phase.
theorem insertion (r : Request) (ops : List Op) (s : Nat) (old : DeviceRow)
    (final : Planes) (hits : List Hit) (io : Readback)
    (before : through r ops s = .ok old)
    (sent : Delivered r s ops (final,store (List.replicate r.words 0) hits) old) :
    let row := (through r ops (s+1)).toOption.map (·.classical)
    (checks io r.words p.entrySize (earlierKeys r ops s) row).1 "insert" =
      recordKey io p.entrySize (earlierKeys r ops s) (key r.words hits) := by
  obtain ⟨_,y,run,_,value,_⟩ := sent
  have register := congrArg Prod.snd value
  change y.classical = store (List.replicate r.words 0) hits at register
  have last : through r ops (s+1) = .ok y := by rw [through,before]; exact run
  simp only [last,Except.toOption,Option.map,register,checks,(exact_copy _).2]
  rfl

def execute (read : Read) : Except Reject (Except ClockError (Option (Except ErrorView (List (Nat × Nat))))) :=
  (preflight q p).map fun ready => match ready with
    | .empty => .ok (some (.ok []))
    | .unmeasured n => .ok (some (.ok [(0,n)]))
    | .measured code => submitted (.cuda (observations q p read code)) (request q p)
        (code.map (lower p.arity p.launch .cuda)) q.seed p.clock p.pid p.nonce

theorem public_call (read : Read) (ordinals : q.gates.countP Sum.isRight ≤ 2^32) :
    match preflight q p with
    | .error e => execute q p read = .error e
    | .ok .empty => execute q p read = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => execute q p read = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.measured code) =>
      let r := request q p
      let h := Host.cuda (observations q p read code)
      code.map erase = q.gates ∧
      execute q p read = .ok (submitted h r (code.map (lower p.arity p.launch .cuda))
        q.seed p.clock p.pid p.nonce) ∧
      Publication p.arity p.launch h r code q.seed p.clock p.pid p.nonce ∧
      ∀ e, execute q p read = .ok (.ok (some (.error e))) →
        FirstFault (observations q p read code) q.seed p.clock p.pid p.nonce e := by
  unfold execute
  cases h : preflight q p with
  | error => rfl
  | ok ready =>
    cases ready with
    | empty | unmeasured => rfl
    | measured code =>
      obtain ⟨same,law⟩ := connected q p read code h ordinals
      refine ⟨same,rfl,law,?_⟩
      intro e failed
      exact rejected p.arity p.launch _ (request q p) code _ _ _ _ e (Except.ok.inj failed)

-- Only retain constructor identity and public resource fields. In particular,
-- an early Python-only rejection does not acquire a fictitious Rust cause.
def nativeReject : Reject → Option Native
  | .shape | .duplicate | .classical => some .InvalidInput
  | .target _ => some .QubitOutOfRange
  | .qubitCount => some .QubitCountTooLarge
  | .width | .shotRange | .stateBytes | .registerBytes | .probabilityBytes | .uploadBytes =>
    some .ResourceSizeOverflow
  | .index | .unsupported _ | .admission .unsupportedCapability => some .UnsupportedCapability
  | .admission .deviceUnavailable => some .DeviceUnavailable
  | .admission _ => none
  | .localError f => some f

theorem fault_surface (f : Fault) :
    expose (nativeFault f) = ("RuntimeError","ExecutionError",publicError f) := by
  obtain ⟨runtime,alloc,quota⟩ := preserves_public_error
    (match f with | .allocation n | .quota n _ => n | _ => 0)
    (match f with | .quota _ cap => cap | _ => 0)
  cases f with
  | backend => rw [runtime]; rfl
  | allocation n => rw [alloc]; rfl
  | quota n cap => rw [quota]; rfl

def firstStage (xs : List Page) (f : Native) : Prop :=
  ∃ prior bad later, xs = prior ++ bad::later ∧
    (∀ a ∈ prior, probe p a.1 a.2 = .ok ()) ∧ probe p bad.1 bad.2 = .error f

theorem stage_origin (xs : List Page) (f : Native) (failed : (setup p xs).1 = .error f) :
    firstStage p xs f := by
  rcases setup_order p xs with pass | ⟨prior,bad,later,e,order,good,stop,done⟩
  · rw [pass] at failed; cases failed
  · rw [done] at failed; cases failed
    exact ⟨prior,bad,later,order,good,stop⟩

-- The same ordered acquisition theorem covers CUDA's embedded sequence and
-- Metal's separate tree preflight. Later callbacks need no success premise.
theorem setup_first (xs : List Page) (f : Native) :
    (setup p xs).1 = .error f ↔ firstStage p xs f := by
  refine ⟨stage_origin p xs f,?_⟩
  rintro ⟨prior,bad,later,rfl,good,stop⟩
  have failed := allocation_failure Prod.snd (materialize p)
    (fun live => Except.ok live) id prior later bad (fun _ => f)
    (by intro a ha; simp [materialize,good a ha,Except.map])
    (by simp [materialize,stop,Except.map])
  exact congrArg Prod.fst failed

-- Failure of an actual page check determines both byte counts without a
-- supplied error or a supplied public result.
theorem page_limit (bytes : Nat) (tooLarge : p.cap < bytes) :
    (probe p .page bytes).mapError expose =
      .error ("RuntimeError","ExecutionError",
        ⟨"resource_limit_exceeded","resource",some bytes,some p.cap⟩) := by
  rw [probe,ite_eq_left tooLarge]
  rfl

theorem swapped_limit_rejected (bytes : Nat) (tooLarge : p.cap < bytes) :
    (probe p .page bytes).mapError expose ≠
      .error (expose (.ResourceLimitExceeded p.cap bytes)) := by
  rw [page_limit p bytes tooLarge]
  intro eq
  exact (Nat.ne_of_gt tooLarge) (Option.some.inj
    (congrArg (fun s : Surface => s.2.2.requested) (Except.error.inj eq)))

theorem failed_descriptor (i bytes : Nat) (failed : p.allocated (.descriptor i) bytes = false) :
    (probe p (.descriptor i) bytes).mapError expose =
      .error ("RuntimeError","ExecutionError",
        ⟨"resource_allocation_failed","resource",some bytes,none⟩) := by
  simp only [probe,failed,Bool.false_eq_true,ite_false]
  rfl

def boundary (read : Read) : Except (Option Surface) (Option (List (Nat × Nat))) :=
  match execute q p read with
  | .error e => .error ((nativeReject e).map expose)
  | .ok (.error .beforeEpoch) => .error (some (expose .BackendExecutionFailed))
  | .ok (.ok (some (.error e))) =>
    -- The shot theorem below checks that every actual fault has this same class.
    let (base,publicName,_) := expose .BackendExecutionFailed
    .error (some (base,publicName,e))
  | .ok (.ok (some (.ok rows))) => .ok (some rows)
  | .ok (.ok none) => .ok none

theorem setup_surface (read : Read) (code : List (Instruction G)) (f : Native)
    (admit : admitted p.build false p.forced .cuda q.precision = .ok (.cuda,.f32))
    (positive : q.shots ≠ 0) (scanOK : scan q p 0 none q.gates = .ok code)
    (present : (code.filterMap Sum.getRight?).isEmpty = false)
    (prior : (setup p (descriptors p code)).1 = .ok (descriptors p code))
    (first : firstStage p (stages q p code) f) :
    boundary q p read = .error (some (expose f)) := by
  have failed := (setup_first p _ _).mpr first
  have stop : preflight q p = .error (.localError f) := by
    simp only [preflight,admit,positive,↓reduceIte,scanOK,finish,prior,present,failed]
    rfl
  rw [boundary,execute,stop]
  rfl

theorem clock_failure (read : Read) (code : List (Instruction G))
    (ready : preflight q p = .ok (.measured code)) (automatic : q.seed = none)
    (early : p.clock = none) :
    boundary q p read = .error (some ("RuntimeError","ExecutionError",publicError .backend)) := by
  rw [boundary,execute,ready]
  simp only [Except.map,submitted,Host.backend,automatic,early,cuda_shot_seed]
  rfl

-- Competing failures from the same request, with arbitrary allocation and device ports.
theorem priority (read : Read) (g : G) (d : Descriptor) (prior : Nat)
    (accepted : admitted p.build false p.forced .cuda q.precision = .ok (.cuda,q.precision))
    (nonzero : q.shots ≠ 0) (input : q.gates = [.inl g,.inr d])
    (unsupported : p.gate q.n 0 g = .error (.unsupported prior)) :
    (d.1.isEmpty = true → boundary q p read = .error (some
      ("ValueError","InvalidCircuitError",⟨"invalid_input","invalid",none,none⟩))) ∧
    (∀ m, descriptor q p 1 d = .ok m → q.shots ≤ 2^32 → sizes q p = none →
      boundary q p read = .error (some
        ("ValueError","UnsupportedCapabilityError",⟨"unsupported_capability","unsupported",none,none⟩))) := by
  have control : preflight q p =
      (scan q p 0 none [.inl g,.inr d]).bind (finish q p) := by
    rw [preflight,accepted,ite_eq_right nonzero,input]
    cases scan q p 0 none [.inl g,.inr d] <;> rfl
  constructor
  · intro empty
    have bad : descriptor q p 1 d = .error .shape := by
      unfold descriptor
      rw [ite_eq_left empty]
      rfl
    rw [boundary,execute,control,deferred q p 0 prior g d [] unsupported .shape bad (by intro h; cases h)]
    rfl
  · intro m valid range fit
    rw [boundary,execute,control,unsupported_first q p 0 prior g d m unsupported valid range fit]
    rfl

-- Recover the earlier scan or the actual failed prefix, using the same
-- instructions and ports. No success of a later stage is required.
theorem preflight_origin (read : Read) (e : Reject) (failed : preflight q p = .error e) :
    boundary q p read = .error ((nativeReject e).map expose) ∧
    ((∃ r, admitted p.build false p.forced .cuda q.precision = .error r ∧ e = .admission r) ∨
     (∀ other alloc, scan q {p with attempt := other, allocated := alloc} 0 none q.gates = .error e) ∨
     ∃ code f, scan q p 0 none q.gates = .ok code ∧ code.map erase = q.gates ∧
       e = .localError f ∧ boundary q p read = .error (some (expose f)) ∧
       (firstStage p (descriptors p code) f ∨
        (setup p (descriptors p code)).1 = .ok (descriptors p code) ∧ firstStage p (stages q p code) f)) := by
  constructor
  · rw [boundary,execute,failed]; rfl
  have view : boundary q p read = .error ((nativeReject e).map expose) := by
    rw [boundary,execute,failed]; rfl
  unfold preflight at failed
  split at failed
  · rename_i r denied
    cases failed
    exact .inl ⟨r,denied,rfl⟩
  right
  split at failed <;> try contradiction
  split at failed
  · rename_i err stop
    cases failed
    exact .inl (fun other alloc => by rw [scan_independent,stop])
  rename_i code pass
  right
  have same := (same_code q p 0 none _ code pass).1
  unfold finish at failed
  dsimp only at failed
  rcases setup_order p (descriptors p code) with done | ⟨prior,bad,later,f,order,good,stop,done⟩
  · rw [done] at failed
    dsimp only at failed
    split at failed <;> try contradiction
    split at failed <;> try contradiction
    rename_i f stop
    cases failed
    exact ⟨code,f,pass,same,rfl,view,.inr ⟨by rw [done],stage_origin p _ _ stop⟩⟩
  · rw [done] at failed
    cases failed
    exact ⟨code,f,pass,same,rfl,view,.inl ⟨prior,bad,later,order,good,stop⟩⟩

-- The witness is the first failed check inside the first failed shot, not
-- an independently selected fault of the same class.
theorem shot_surface (read : Read) (code : List (Instruction G))
    (ready : preflight q p = .ok (.measured code))
    (ordinals : q.gates.countP Sum.isRight ≤ 2^32)
    (e : ErrorView) (failed : execute q p read = .ok (.ok (some (.error e)))) :
    ∃ prior shot later before phase after fault,
      observations q p read code = prior ++ shot::later ∧
      (∀ x ∈ prior, (observedShot x).2 = .ok ()) ∧
      ActualGpuShotPublication.cudaStages = before ++ phase::after ∧
      (∀ x ∈ before, checkStatus shot.1 shot.2 x = .ok ()) ∧
      checkStatus shot.1 shot.2 phase = .error fault ∧
      expose (nativeFault fault) = ("RuntimeError","ExecutionError",e) ∧
      boundary q p read = .error (some (expose (nativeFault fault))) := by
  have call := public_call q p read ordinals
  rw [ready] at call
  obtain ⟨_,prior,shot,later,before,phase,after,fault,_,order,good,steps,passed,stop,rfl⟩ :=
    call.2.2.2 e failed
  refine ⟨prior,shot,later,before,phase,after,fault,order,good,steps,passed,stop,fault_surface fault,?_⟩
  rw [boundary,failed,fault_surface]
  rfl

-- Width is the classical register of the admitted request, not the number
-- of measured qubits. An odd last word is paired with a zero high word.
theorem read_ranges (bits : Nat) (host : bits < 2^64) :
    4 * sourceCudaWords bits < 2^64 ∧
    8 * sourceCudaLimbs bits < 2^64 ∧
    (sourceCudaWords bits+1)/2 = sourceCudaLimbs bits ∧
    ∀ i < sourceCudaLimbs bits, 2*i < sourceCudaWords bits ∧
      2*i+1 ≤ sourceCudaWords bits ∧ 2*i+1 < 2^64 := by
  unfold sourceCudaWords sourceCudaLimbs
  refine ⟨by omega,by omega,by omega,?_⟩
  intro i inside
  omega

-- filterMap cannot hide a missing predecessor on any reached shot.
theorem prefix_keys (r : Request) (ops : List Op) (s : Nat) (last : DeviceRow)
    (reached : through r ops s = .ok last) : (earlierKeys r ops s).length = s := by
  induction s generalizing last with
  | zero => rfl
  | succ s ih =>
    have next := reached
    rw [through] at next
    cases prev : through r ops s with
    | error => rw [prev] at next; cases next
    | ok old =>
      have count := ih old prev
      unfold earlierKeys at count ⊢
      rw [List.range_succ,List.filterMap_append]
      simp [reached,Except.toOption]
      exact count

theorem already_counted (io : Readback) (size : Nat) (keys : List Nat) (k : Nat)
    (hit : k ∈ keys) : recordKey io size keys k = .ok () := by
  have found : k ∈ keys.filter (· = k) := by simp [hit]
  have positive := List.length_pos_of_mem found
  rw [recordKey,ShotHistogram.count_shots,ite_eq_right (Nat.ne_of_gt positive)]

private theorem histogram_bound (keys : List Nat) :
    (ShotHistogram.aggregate keys).length ≤ keys.length := by
  have grow (k : Nat) (rows : List (Nat × Nat)) :
      (ShotHistogram.record k rows).length ≤ rows.length+1 := by
    induction rows with
    | nil => simp [ShotHistogram.record]
    | cons pair rows ih =>
      rcases pair with ⟨x,n⟩
      rw [ShotHistogram.record]
      split <;> simp only [List.length_cons] <;> omega
  have bound (xs : List Nat) (rows : List (Nat × Nat)) :
      (xs.foldl (fun a k => ShotHistogram.record k a) rows).length ≤ rows.length + xs.length := by
    induction xs generalizing rows with
    | nil => simp
    | cons a xs ih =>
      rw [List.foldl_cons,List.length_cons]
      have := ih (ShotHistogram.record a rows)
      have := grow a rows
      omega
  simpa [ShotHistogram.aggregate] using bound keys []

theorem entry_range (r : Request) (ops : List Op) (s k : Nat)
    (issued : sourceCudaShotIndexFits r.shots) (live : s < r.shots)
    (last : DeviceRow) (reached : through r ops s = .ok last)
    (abi : p.entrySize < 2^32) :
    let keys := earlierKeys r ops s
    let rows := ShotHistogram.aggregate keys
    (rows.length+1)*p.entrySize < 2^64 ∧
      MidMeasurement.sourceCudaCounter (ShotHistogram.lookup k rows) < 2^64 := by
  have count := prefix_keys r ops s last reached
  constructor
  · have bound := histogram_bound (earlierKeys r ops s)
    have shots := (cuda_rng_limit _).mp issued
    calc
      _ ≤ 2^32 * p.entrySize := Nat.mul_le_mul_right _ (by omega)
      _ < 2^32 * 2^32 := Nat.mul_lt_mul_of_pos_left abi (by decide)
      _ = 2^64 := by decide
  · apply cuda_count_has_capacity _ _ _ issued _ live
    rw [ShotHistogram.count_shots]
    exact Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_eq count)

private theorem nextCheck (effect : Effects) (phase : String) (rest : List String) :
    (visit effect (phase::rest)).2 = (effect phase >>= fun _ => (visit effect rest).2) := by
  rw [visit]
  cases effect phase <;> rfl

-- Eliminate the named phase callbacks in the existing publication theorem.
-- All size checks, status interpretation and allocation payloads are local.
theorem read_order (io : Readback) (words size : Nat) (keys : List Nat) (row : Option Register) :
    (observedShot (checks io words size keys row)).2 = (do
      io.init
      io.gates
      (if io.synced then .ok () else .error .backend : Except Fault Unit)
      copyWords io .status 1 (io.status.map List.length)
      (if statusWord io = 0 then .ok () else .error .backend : Except Fault Unit)
      copyWords io .words words io.rowBytes
      reserve io .key (8*((words+1)/2))
      (row.map fun reg =>
        recordKey io size keys (WideRank.publicKey (unpack (reg.flatMap wire)))).getD (.ok ())
      pure ()) := by
  rw [observedShot,actual_host_order.2]
  simp only [nextCheck]
  rfl

-- A bad transfer is classified before reservation. Even a failing allocator
-- cannot turn a short or long read into a resource error.
theorem wrong_size (io : Readback) (n : Nat) (different : io.rowBytes ≠ some (4*n)) :
    (copyWords io .words n io.rowBytes).mapError (expose ∘ nativeFault) =
      .error ("RuntimeError","ExecutionError",publicError .backend) := by
  rw [copyWords,ite_eq_right different]
  rfl

theorem read_allocation (io : Readback) (bits : Nat)
    (exactSize : io.rowBytes = some (4*sourceCudaWords bits))
    (denied : io.reserve .words (4*sourceCudaWords bits) = false) :
    (copyWords io .words (sourceCudaWords bits) io.rowBytes).mapError (expose ∘ nativeFault) =
      .error ("RuntimeError","ExecutionError",
        ⟨"resource_allocation_failed","resource",some (4*sourceCudaWords bits),none⟩) := by
  simp only [copyWords,exactSize,ite_true,reserve,denied,Bool.false_eq_true,ite_false]
  rfl

-- Forward direction from the computed checks, including failures with no
-- successful device row. The reverse direction is shot_surface.
theorem publish_read_failure (read : Read) (code : List (Instruction G))
    (ready : preflight q p = .ok (.measured code))
    (f : Fault) (failed : cudaShots (observations q p read code) = .error f) :
    boundary q p read = .error (some (expose (nativeFault f))) := by
  have emitted := failed
  unfold observations at emitted
  cases seed : (cuda_shot_seed q.seed p.clock p.pid p.nonce).1 with
  | error =>
    rw [seed] at emitted
    cases emitted
  | ok s =>
    have rejected : (Host.cuda (observations q p read code)).check = .error (publicError f) := by
      change publish [] (cudaShots _) = _
      rw [failed]; rfl
    rw [boundary,execute,ready,fault_surface]
    simp only [Except.map,submitted,Host.backend,seed,publicCounts,rejected]
    rfl

-- Same first shot, arbitrary suffix. If allocation would fail, a read error
-- or malformed byte count must still preempt it, with no exposed byte fields.
theorem competing_read (read : Read) (code : List (Instruction G)) (seed : U64)
    (ready : preflight q p = .ok (.measured code)) (nonzero : q.shots ≠ 0)
    (resolved : (cuda_shot_seed q.seed p.clock p.pid p.nonce).1 = .ok seed) :
    let r := {request q p with seed := seed}
    let ops := code.map (lower p.arity p.launch .cuda)
    let io := read r ops 0
    io.init = .ok () → io.gates = .ok () → io.synced = true →
    io.status = some [0,0,0,0] → io.reserve .status 4 = true →
    io.reserve .words (4*r.words) = false →
    boundary q p read = .error (some (expose (nativeFault
      (if io.rowBytes = some (4*r.words) then .allocation (4*r.words) else .backend)))) := by
  intro r ops io init gates synced status allocated denied
  apply publish_read_failure q p read code ready
  have first (keys : List Nat) (row : Option Register) :
      (observedShot (checks io r.words p.entrySize keys row)).2 =
        .error (if io.rowBytes = some (4*r.words) then .allocation (4*r.words) else .backend) := by
    rw [read_order]
    by_cases size : io.rowBytes = some (4*r.words) <;>
      simp [init,gates,synced,status,statusWord,fromLE,copyWords,reserve,allocated,denied,size,
        bind,Except.bind]
  obtain ⟨n,shots⟩ := Nat.exists_eq_succ_of_ne_zero nonzero
  unfold observations
  rw [resolved]
  dsimp only
  have started : (through r ops 0).isOk = true := rfl
  rw [shots,List.range_succ_eq_map,
    List.takeWhile_cons_of_pos (p := fun i => (through r ops i).isOk) started,
    List.map_cons,cudaShots,first]
  rfl

#print axioms exact_copy
#print axioms competing_read
#print axioms read_ranges
#print axioms entry_range
#print axioms already_counted
#print axioms read_order
#print axioms wrong_size
#print axioms read_allocation
#print axioms publish_read_failure
#print axioms preflight_origin
#print axioms priority
#print axioms failed_descriptor
#print axioms swapped_limit_rejected
#print axioms workspace_for
#print axioms setup_surface
#print axioms setup_first
#print axioms page_limit
#print axioms shot_surface
#print axioms public_call
#print axioms insertion
#print axioms scan_independent
#print axioms unsupported_first
#print axioms deferred
end DistributionCuda.Entry
