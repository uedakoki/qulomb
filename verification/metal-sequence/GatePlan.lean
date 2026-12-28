import GateCache

namespace GatePlan
open MetalEntry GateCache GateCache.HostSnapshot

-- Ordinary f32 requests only. Precision, extra outputs and pre-dispatch
-- outputs are fixed; the lowering and diagonal capability follow the backend.
inductive Key where
  | metal (fusion read : Bool)
  | cuda (fusion : Bool)
  deriving DecidableEq

def Key.fused : Key → Bool | .metal f _ | .cuda f => f
def Key.readback : Key → Bool | .metal _ r => r | .cuda _ => true
def Key.cudaPath : Key → Bool | .cuda _ => true | _ => false

structure Body where
  n : Nat
  positive : 0 < n
  gates : List Source

inductive Program where
  | metal (p : MetalAction.Plan)
  | cuda (source : List Source) (operations : Option (List StateAdmission.Op))

def program (a : Arithmetic) (s : Body) : Key → Program
  | .metal f _ => .metal ⟨s.gates.map (classify a f),f,2^s.n⟩
  | .cuda f => .cuda s.gates (if f then some (StateAdmission.Fusion.lower a a.cast s.gates) else none)

-- Both continuations consume this same snapshot. No Start is cached.
theorem program_call (a : Arithmetic) (s : Body) (k : Key) (x : Start (2^s.n))
    (port : StateAdmission.Input E C P) :
    let c : Circuit := ⟨s.n,s.gates,k.fused,x⟩
    match k with
    | .metal .. => program a s k = .metal (build a c)
    | .cuda .. =>
      ∃ lowered, program a s k = .cuda c.gates lowered ∧
        lowered.getD (c.gates.map Sum.inl) =
          StateAdmission.ops (StateAdmission.Fusion.planned port a) c.gates c.fused := by
  cases k with
  | metal => rfl
  | cuda f => cases f <;> exact ⟨_,rfl,rfl⟩

-- Allocator results are local to a reservation site and occurrence.
inductive Site where
  | snapshot | targets | axes | controls | planned | diagonal | order | source
  | lowered | matrices | cloned | deviceTable | hostTable
  deriving DecidableEq

structure ABI where
  gate : Nat
  axis : Nat
  planned : Nat
  lowered : Nat
  matrix : Nat
  device : Nat
  host : Nat

structure Space where
  site : Site
  index : Nat
  count : Nat
  size : Nat

abbrev Extra := Site → Nat → Nat
def Space.bytes (s : Space) := s.count*s.size
def retained (extra : Extra) (xs : List Space) :=
  (xs.map fun s => (s.count + extra s.site s.index)*s.size).sum

def snapshot (abi : ABI) (s : Body) : List Space :=
  ⟨.snapshot,0,s.gates.length,abi.gate⟩ :: s.gates.zipIdx.flatMap fun
    | (.pauli xs,i) | (.rotation xs _,i) => [⟨.targets,i,xs.length,8⟩,⟨.axes,i,xs.length,abi.axis⟩]
    | (.controlled cs ..,i) => [⟨.controls,i,cs.length,8⟩]
    | _ => []

def blocks (a : Arithmetic) (s : Body) (k : Key) :=
  Refinement.collect (if k.cudaPath then StateAdmission.Fusion.family a
    else MetalAction.policy ∘ classify a true) s.gates

def tables (a : Arithmetic) (abi : ABI) (s : Body) (k : Key) (lowered : Bool) : List Space :=
  if !k.fused then [] else
  let bs := blocks a s k
  let head : Space := if lowered then ⟨.lowered,0,bs.length,abi.lowered⟩
    else ⟨.planned,0,s.gates.length,abi.planned⟩
  head :: bs.zipIdx.flatMap fun (b,i) =>
    let n := b.payload.length
    match b.kind with
    | .fused => if lowered then
        [⟨.matrices,i,(StateAdmission.Fusion.targets a b.payload).length,abi.matrix⟩,
         ⟨.cloned,i,n,abi.gate⟩]
      else [⟨.order,i,n,8⟩,⟨.source,i,n,abi.gate⟩]
    | .diagonal => [⟨if lowered then .cloned else .diagonal,i,n,abi.gate⟩]
    | _ => []

-- max on (arity, is_f64) prefers conversion on an equal-width tie.
def score (k : Key) : Source → Nat
  | .unitary qs _ _ m =>
    if qs.length ≥ (if k.cudaPath then 2 else 3) then 2*qs.length + m.double.toNat else 0
  | _ => 0

structure Image where
  code : Program
  snapshotBytes : Nat
  plannedBytes : Nat
  loweredBytes : Nat
  diagonal : Nat
  fusedScratch : Bool
  peak : Nat
  state : Nat

def image (a : Arithmetic) (abi : ABI) (s : Body) (k : Key) (extra : Extra) : Image :=
  let code := program a s k
  let flags := match code with
    | .metal p => (diagonalSize p,hasFused p)
    | .cuda .. => (0,false)
  ⟨code,retained extra (snapshot abi s),retained extra (tables a abi s k false),
    retained extra (tables a abi s k true),flags.1,flags.2,(s.gates.map (score k)).foldl max 0,8*2^s.n⟩

def Image.matrix (p : Image) := if p.peak = 0 then 0 else matrixBytes (p.peak/2)
def Image.staging (p : Image) (k : Key) :=
  16*(p.peak/2) + if k.cudaPath then p.matrix else 0

inductive Failure (E : Type) where
  | native (e : E)
  | overflow
  | allocation (requested : Nat)

structure Request (s : Body) (E : Type) where
  key : Key
  current : Start (2^s.n)
  validateInput : Start (2^s.n) → Except E Unit
  cast : Rat → ShotGate.Word
  invalid : Source → E
  capability : Source → E
  width : Nat → E
  reserve : Site → Nat → Nat → Bool
  extra : Extra
  -- Observed unwind at a reached step inside the CUDA fusion closure only.
  unwindAt : Option Nat := none

variable {s : Body} {E X : Type} (a : Arithmetic) (abi : ABI) (q : Request s E)

def fit (n : Nat) : Except (Failure E) Unit :=
  if n < 2^64 then .ok () else .error .overflow

def reserve (x : Space) (reported : Nat) : Except (Failure E) Unit := do
  fit reported
  if !q.reserve x.site x.index x.bytes then throw (.allocation reported)

def snapshotCheck : Except (Failure E) Unit := do
  let snap := snapshot abi s
  StateCuda.walk (fun x => reserve q x
    (if x.site = .snapshot then (snap.map Space.bytes).sum else x.bytes)) snap

-- Each index is a boundary before the next fallible action, including return.
-- Clones have no try_reserve result. Their capacity still counts in retained.
def planningSteps : List (Except (Failure E) Unit × Nat) :=
  let work := fun lowered => ((tables a abi s q.key lowered).filter (·.site != .cloned)).map
    (fun x => reserve q x x.bytes)
  (work false ++ [fit (image a abi s q.key q.extra).plannedBytes] ++
    work true ++ [Except.ok ()]).zipIdx

def caught (step : Except (Failure E) Unit × Nat) : Except (Failure E) Unit :=
  if q.key = .cuda true ∧ q.unwindAt = some step.2 then
    .error (.allocation (s.gates.length * abi.gate))
  else step.1

def construction : Except (Failure E) Unit := do
  let k := q.key
  let p := image a abi s k q.extra
  snapshotCheck abi q
  if k = .cuda true then fit (s.gates.length * abi.gate)
  let _ ← HostSnapshot.copies (caught abi q) (planningSteps a abi q)
  fit p.loweredBytes
  fit (28*p.diagonal)
  fit (16*p.diagonal)
  if p.fusedScratch then fit p.state
  fit p.matrix
  fit (4*(p.peak/2))
  fit (p.staging k)
  fit p.snapshotBytes

def cold (_ : Unit) := (construction a abi q).map fun _ => image a abi s q.key q.extra

def device (p : Image) : Space :=
  ⟨.deviceTable,0,4 + (if p.peak = 0 then 0 else 6) + (if p.diagonal = 0 then 0 else 3),abi.device⟩
def host (p : Image) : Space :=
  ⟨.hostTable,0,2 + (if p.peak % 2 = 1 then 2 else 0) + (if p.diagonal = 0 then 0 else 3),abi.host⟩

def demand (p : Image) : Demand :=
  let table := retained q.extra [device abi p,host abi p]
  let hostBytes := table + p.snapshotBytes + p.loweredBytes + 60*p.diagonal +
    (if p.peak % 2 = 1 then 2*p.matrix else 0)
  let scratch := (if p.fusedScratch then p.state else 0) + 60*p.diagonal +
    (if p.peak = 0 then 0 else p.state + 2*p.matrix + 8*(p.peak/2))
  ⟨if q.key.readback then p.state else 0,0,p.state,0,
   hostBytes + p.state + scratch + p.staging q.key,p.state,0,
   max (p.snapshotBytes + p.plannedBytes + p.loweredBytes) hostBytes,p.state⟩

inductive Check where | generic | deviceTable | state | hostTable | totals

def checks := [Check.generic,.deviceTable,.state,.hostTable,.totals]

def visit (p : Image) (_ : Start (2^s.n)) : Check → Except (Failure E) Unit
  | .generic => if p.peak = 0 then .ok () else fit p.state
  | .deviceTable => reserve q (device abi p) (device abi p).bytes
  | .state => fit p.state
  | .hostTable => reserve q (host abi p) (host abi p).bytes
  | .totals => do
    let d := demand abi q p
    fit d.construction
    let _ ← (estimate (2^64-1) d).mapError fun _ => Failure.overflow
    return ()

def width : Except (Failure E) Unit :=
  if s.n ≥ 64 then .error (.native (q.width s.n)) else .ok ()

def inputCheck := (q.validateInput q.current).mapError Failure.native

def checkGate (cuda : Bool) (g : Source) : Except (Failure E) Unit :=
  if !ShotGate.circuitOK s.n g then .error (.native (q.invalid g))
  else if cuda && !ShotGate.coefficientsOK q.cast g then .error (.native (q.capability g))
  else .ok ()

def checkCast (g : Source) : Except (Failure E) Unit :=
  if ShotGate.coefficientsOK q.cast g then .ok () else .error (.native (q.capability g))

def scan (gs : List Source) (check : Source → Except (Failure E) Unit) :=
  (HostSnapshot.copies check gs).map fun _ => ()

-- CUDA performs an outer native preflight; Metal checks capability after input.
def pre : Stage → Except (Failure E) Unit
  | .circuit => do
    width q
    if q.key.cudaPath then
      inputCheck q
      scan s.gates (checkGate q true)
    scan s.gates (checkGate q false)
  | .width => width q
  | .input => inputCheck q
  | .capability => if q.key.cudaPath then .ok () else scan s.gates (checkCast q)
  | .extra => .ok ()

abbrev Slot := GateCache.HostSnapshot.Slot Key Image
variable (finish : Program → Start (2^s.n) → Except (Failure E) X)

def call (old : Slot) :=
  invoke (pre q) old q.key (cold a abi q) q.current
    (DeviceResources.dispatch checks (visit abi q) (fun p => finish p.code))

-- A previous slot belongs to this immutable circuit. Capacity belongs to
-- the build that succeeded, not to the invocation that happens to hit it.
def installed (s : Body) (last : Option (Key × Extra)) : Slot :=
  last.map fun (k,e) => (k,image a abi s k e)

private theorem dispatch_image (saved : Extra) :
    let p := image a abi s q.key saved
    DeviceResources.dispatch checks (visit abi q) (fun t => finish t.code) p q.current =
      match HostSnapshot.copies (visit abi q p q.current) checks with
      | .error e => .error e
      | .ok _ => finish (program a s q.key) q.current := by
  intro p
  unfold DeviceResources.dispatch
  cases HostSnapshot.copies (visit abi q p q.current) checks <;> rfl

theorem lifecycle (last : Option (Key × Extra)) :
    let old := installed a abi s last
    let run := call a abi q finish old
    match admission sourceAdmission (pre q) with
    | .error e => run = (old,.error e)
    | .ok _ =>
      let hit := last.bind fun (k,e) => if k = q.key then some e else none
      match (match hit with
        | some e => Except.ok e
        | none => (construction a abi q).map fun _ => q.extra) with
      | .error e => run = (old,.error e)
      | .ok saved =>
        let p := image a abi s q.key saved
        run = (some (q.key,p),match HostSnapshot.copies (visit abi q p q.current) checks with
          | .error e => .error e
          | .ok _ => finish (program a s q.key) q.current) := by
  dsimp only [call,invoke]
  cases admission sourceAdmission (pre q) with
  | error => rfl
  | ok =>
    cases last with
    | none => cases h : construction a abi q <;> simp [installed,cached,cold,h,Except.map,dispatch_image]
    | some v =>
      rcases v with ⟨k,e⟩
      by_cases hit : k = q.key
      · subst k; simp [installed,cached,dispatch_image]
      · cases h : construction a abi q <;>
          simp [installed,cached,cold,h,hit,Except.map,sourceClearsBeforeBuild,dispatch_image]

-- This failure occurs after publication even on a cold miss. The payload
-- is the descriptor count times the ABI size, never a matrix or a capacity.
theorem device_refusal (old : Slot) (p : Image)
    (valid : admission sourceAdmission (pre q) = .ok ())
    (saved : cached old q.key (cold a abi q) = (some (q.key,p),.ok p))
    (generic : p.peak ≠ 0 → p.state < 2^64)
    (fits : (device abi p).bytes < 2^64)
    (no : q.reserve .deviceTable 0 (device abi p).bytes = false) :
    call a abi q finish old = (some (q.key,p),.error (.allocation (device abi p).bytes)) := by
  apply GateCache.first_refusal (pre q) old _ q.key (cold a abi q) p q.current
    [.generic] [.state,.hostTable,.totals] .deviceTable (visit abi q) (fun t => finish t.code)
    _ valid saved
  · intro x hx
    obtain rfl := List.mem_singleton.mp hx
    simp only [visit]
    split
    · rfl
    · rename_i nz; simp only [fit,ite_eq_left (generic nz)]
  · simp only [visit,reserve,fit,ite_eq_left fits,bind,Except.bind]
    rw [show (device abi p).site = .deviceTable from rfl,
      show (device abi p).index = 0 from rfl,no]
    rfl

theorem warm_device_refusal (saved : Extra)
    (valid : admission sourceAdmission (pre q) = .ok ())
    (generic : 8*2^s.n < 2^64)
    (fits : (device abi (image a abi s q.key saved)).bytes < 2^64)
    (no : q.reserve .deviceTable 0 (device abi (image a abi s q.key saved)).bytes = false) :
    let p := image a abi s q.key saved
    call a abi q finish (some (q.key,p)) =
      (some (q.key,p),.error (.allocation (device abi p).bytes)) :=
  device_refusal a abi q finish _ _ valid (same_key_no_build ..) (fun _ => generic) fits no

private theorem build_refusal (last : Option (Key × Extra))
    (valid : admission sourceAdmission (pre q) = .ok ())
    (miss : ∀ k e, last = some (k,e) → k ≠ q.key)
    (e : Failure E) (denied : construction a abi q = .error e) :
    let old := installed a abi s last
    call a abi q finish old = (old,.error e) := by
  have h := lifecycle a abi q finish last
  dsimp only at h
  rw [valid] at h
  cases last with
  | none => simpa only [Option.bind,denied,Except.map] using h
  | some v =>
    rcases v with ⟨k,e⟩
    simpa only [Option.bind,ite_eq_right (miss k e rfl),denied,Except.map] using h

theorem first_planning (last : Option (Key × Extra))
    (valid : admission sourceAdmission (pre q) = .ok ())
    (miss : ∀ k e, last = some (k,e) → k ≠ q.key)
    (cuda : q.key = .cuda true)
    (snap : snapshotCheck abi q = .ok ())
    (fits : s.gates.length * abi.gate < 2^64)
    (front tail : List (Except (Failure E) Unit × Nat)) (normal : Except (Failure E) Unit)
    (i : Nat) (e : Failure E)
    (order : planningSteps a abi q = front ++ (normal,i) :: tail)
    (prior : ∀ x ∈ front, x.1 = .ok () ∧ q.unwindAt ≠ some x.2)
    (first : (q.unwindAt = some i ∧ e = .allocation (s.gates.length * abi.gate)) ∨
      (q.unwindAt ≠ some i ∧ normal = .error e)) :
    let old := installed a abi s last
    call a abi q finish old = (old,.error e) := by
  have failed : caught abi q (normal,i) = .error e := by
    rcases first with ⟨h,rfl⟩ | ⟨h,rfl⟩ <;> simp [caught,cuda,h]
  have refused := copies_fail_first (caught abi q) front tail (fun _ => ()) (normal,i) e
    failed (fun x hx => by simp [caught,(prior x hx).1,(prior x hx).2])
  apply build_refusal a abi q finish last valid miss e
  unfold construction
  dsimp only
  rw [snap,order,refused,cuda]
  simp only [fit,ite_eq_left fits,↓reduceIte,bind,Except.bind]

-- A failed top-level Vec reserve reports the whole snapshot request,
-- including all owned gate payloads, despite reserving only the gate array.
theorem snapshot_refusal (last : Option (Key × Extra))
    (valid : admission sourceAdmission (pre q) = .ok ())
    (miss : ∀ k e, last = some (k,e) → k ≠ q.key)
    (fits : ((snapshot abi s).map Space.bytes).sum < 2^64)
    (no : q.reserve .snapshot 0 (s.gates.length * abi.gate) = false) :
    let old := installed a abi s last
    call a abi q finish old =
      (old,.error (.allocation ((snapshot abi s).map Space.bytes).sum)) := by
  have denied : construction a abi q =
      .error (.allocation ((snapshot abi s).map Space.bytes).sum) := by
    have fail : reserve q ⟨.snapshot,0,s.gates.length,abi.gate⟩
        ((snapshot abi s).map Space.bytes).sum =
        .error (.allocation ((snapshot abi s).map Space.bytes).sum) := by
      simp only [reserve,fit,ite_eq_left fits,bind,Except.bind,Space.bytes,no]
      rfl
    unfold construction snapshotCheck
    dsimp only
    rw [snapshot,StateCuda.walk]
    simp only [↓reduceIte]
    unfold snapshot at fail
    rw [fail]
    rfl
  exact build_refusal a abi q finish last valid miss _ denied

-- CUDA checks each gate during the outer preflight. Metal finishes circuit
-- validation before the coefficient pass. Both precede even a warm lookup.
theorem capability_refusal (old : Slot) (front tail : List Source) (bad : Source)
    (order : s.gates = front ++ bad :: tail)
    (len : width q = .ok ()) (init : inputCheck q = .ok ())
    (circuit : ∀ g ∈ s.gates, ShotGate.circuitOK s.n g = true)
    (prior : ∀ g ∈ front, ShotGate.coefficientsOK q.cast g = true)
    (failed : ShotGate.coefficientsOK q.cast bad = false) :
    call a abi q finish old = (old,.error (.native (q.capability bad))) := by
  have first (test : Source → Except (Failure E) Unit)
      (ok : ∀ g ∈ front, test g = .ok ()) (no : test bad = .error (.native (q.capability bad))) :
      scan s.gates test = .error (.native (q.capability bad)) := by
    rw [scan,order,copies_fail_first test front tail (fun _ => ()) bad _ no ok]
    rfl
  have valid : scan s.gates (checkGate q false) = .ok () := by
    rw [scan,copies_preserve_order _ (fun _ => ()) _ (fun g h => by simp [checkGate,circuit g h])]
    rfl
  have cast := first (checkCast q) (fun g h => by simp [checkCast,prior g h])
    (by simp [checkCast,failed])
  have gate := first (checkGate q true) (fun g h => by
    simp [checkGate,circuit g (by rw [order]; simp [h]),prior g h])
    (by simp [checkGate,circuit bad (by rw [order]; simp),failed])
  unfold call invoke
  have rejected : admission sourceAdmission (pre q) = .error (.native (q.capability bad)) := by
    cases h : q.key.cudaPath <;>
      simp [admission,sourceAdmission,pre,h,len,init,cast,gate,valid,bind,Except.bind]
  rw [rejected]

#print axioms program_call
#print axioms capability_refusal
#print axioms lifecycle
#print axioms device_refusal
#print axioms warm_device_refusal
#print axioms first_planning
#print axioms snapshot_refusal
end GatePlan
