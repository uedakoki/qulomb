import PublicGpu

namespace DistributionIssued.Tables
open DistributionCuda.Entry DistributionMetalShots DistributionShots DistributionFault
open GpuCall MixedSeed GpuShotPublication
open MetalEntry (Source)
noncomputable section

-- Encode Rust's (arity, is_f64) order, reserving zero for no matrix.
def score : Raw Source → Nat
  | .inr _ => 0
  | .inl g => match ShotGate.arity g with
    | none | some 0 => 0
    | some (n+1) => 2*(n+1) + (if ShotGate.doublePayload g then 1 else 0)

def peak : List (Raw Source) → Nat
  | [] => 0
  | g :: gs => max (score g) (peak gs)

theorem winner (gs : List (Raw Source)) :
    (∀ g ∈ gs, score g ≤ peak gs) ∧
    (peak gs = 0 ∨ ∃ g ∈ gs, score g = peak gs) := by
  induction gs with
  | nil => simp [peak]
  | cons g gs ih =>
    simp only [peak,List.mem_cons]
    constructor
    · rintro h (rfl | mem)
      · exact Nat.le_max_left _ _
      · exact Nat.le_trans (ih.1 h mem) (Nat.le_max_right _ _)
    · by_cases le : peak gs ≤ score g
      · exact .inr ⟨g,.inl rfl,(max_eq_left le).symm⟩
      rw [max_eq_right (by omega : score g ≤ peak gs)]
      rcases ih.2 with zero | ⟨h,mem,eq⟩
      · exact .inl zero
      · exact .inr ⟨h,.inr mem,eq⟩

inductive Kind where | device | host

-- A successful response carries spare elements, not bytes. Snapshot
-- responses belong to the retained circuit, not the current shot count.
structure ABI where
  deviceSize : Nat
  hostSize : Nat
  reserve : Input Source → Kind → Nat → Nat → Option Nat
  snapshotSpare : List (Raw Source) → Nat → Nat

variable (t : ABI) (q : Input Source) (boot : Boot)

def deviceCount := 4 + if peak q.gates = 0 then 0 else 6
def hostCount := 2 + if peak q.gates % 2 = 1 then 2 else 0

def reserveAt (reply : Kind → Nat → Nat → Option Nat) (k : Kind) (count size : Nat) : Except Failure Nat :=
  let bytes := count * size
  if bytes ≥ 2^64 then .error (.overflow "allocation length * element size")
  else match reply k count bytes with
    | some spare => .ok (count + spare)
    | none => .error (.localFault (.allocation bytes))

def reserve := reserveAt (t.reserve q)

def widths : Raw Source → List Nat
  | .inr _ => [8,8]
  | .inl (.pauli _) | .inl (.rotation ..) => [8,boot.pauliBytes]
  | .inl (.controlled ..) => [8]
  | _ => []

def retained :=
  demand q boot + ((boot.gateBytes :: q.gates.flatMap (widths boot)).zipIdx.map
    fun w => w.1 * t.snapshotSpare q.gates w.2).sum

def fit (stage : String) (bytes : Nat) : Except Failure Unit :=
  if bytes ≥ 2^64 then .error (.overflow stage) else .ok ()

def arity := peak q.gates / 2
def plane := if peak q.gates = 0 then 0 else (2^arity q)^2 * 4
def state := 2^q.n * 8

def sizeAt (n : Nat) : Except Failure Unit := do
  fit "state_len * scalar_bytes" (2^n * 4)
  fit "state_len * logical_element_bytes" (2^n * 8)

def sizing := sizeAt q.n

-- Earlier admission bounds n, and validated distinct targets bound arity.
def before : Except Failure Unit := do
  fit "unitary matrix bytes" (plane q)
  fit "unitary target mask bytes" (arity q * 4)
  fit "Metal unitary host masks and lanes" (arity q * 16)
  fit "circuit snapshot storage sum" (retained t q boot)
  if peak q.gates ≠ 0 then sizing q else pure ()

def payloadBytes := retained t q boot + (if peak q.gates % 2 = 1 then 2 * plane q else 0)
def scratch := if peak q.gates = 0 then 0 else state q + 2 * plane q + 8 * arity q

-- All terms are nonnegative. For a chain with one error tag it suffices
-- to check its final sum. No output, reduction, or readback in MetalShots.
def finish (dc hc : Nat) : Except Failure Unit := do
  let d := dc * t.deviceSize
  let h := hc * t.hostSize
  fit "device allocation descriptor storage" d
  fit "host allocation descriptor storage" h
  fit "plan allocation descriptor storage" (d + h)
  fit "plan host payload storage sum" (payloadBytes t q boot)
  let live := payloadBytes t q boot + (d + h)
  fit "plan host allocation sum" live
  fit "unitary scratch lifetime sum" (scratch q)
  let gate := live + state q + scratch q + arity q * 16
  fit "device gate lifetime sum" gate
  fit "persistent bytes + temporary peak bytes" (state q + gate)

def allocate : Except Failure Unit := do
  before t q boot
  let dc ← reserve t q .device (deviceCount q) t.deviceSize
  sizing q
  let hc ← reserve t q .host (hostCount q) t.hostSize
  finish t q boot dc hc

def install (io : Local Source) : Local Source := {io with plan := fun current => allocate t current boot}

variable (x : Rig) (p : Ports Source) (old : HostSnapshot.Slot Bool Unit)
  (io : Local Source) (a cap : Nat) (m : Metal)

-- No previous reservation is cached, even for a hit on the same circuit.
theorem hit :
    (table boot (some (true,())) (install t boot io)).plan q = allocate t q boot := by
  simp only [table,warm,Except.mapError,bind,Except.bind,install]

def prior := plan q (ports (model x q) (config x q p boot .metal))
  (base x (table boot old {io with plan := fun _ => .ok ()}))

theorem first :
    let cfg := ports (model x q) (config x q p boot .metal)
    let localIO := metalStart x q p boot old (install t boot io) a cap m
    let out := metalBoundary x q p boot localIO
    let checks := prior q boot x p old io >>= fun _ => allocate t q boot
    plan q cfg localIO = checks ∧
    (∀ e, checks = .error e → out = .error (reject e)) ∧
    (∀ align code, prepare q cfg localIO = .ok (.issue align code) →
      code.map erase = q.gates ∧
      (∀ op, Sum.inr op ∈ code → 32 < op.d.1.length →
        ∃ counts largest, Workspace.levels 6 (2^op.d.1.length) = some counts ∧
          Workspace.levels 6 (2^peakWidth q.gates) = some largest ∧
          Workspace.bytes q.shots counts ≤ Workspace.bytes q.shots largest ∧
          Workspace.bytes q.shots largest ≤ q.shots * 2^peakWidth q.gates * 4) ∧
      (∃ reply, out = .ok reply ∧ Report (model x q) q (config x q p boot .metal)
        (host q cfg localIO align code) (row q cfg align) code reply) ∧
      MetalPipeline (model x q) q (config x q p boot .metal)
        (base x (table boot old (install t boot io))) a cap (metalIO x m)) := by
  intro cfg localIO out checks
  have same : plan q cfg localIO = checks := by
    change plan q cfg localIO =
      (plan q cfg (base x (table boot old {io with plan := fun _ => .ok ()})) >>= _)
    have caps : localIO.capability = capable x := rfl
    have callback : localIO.plan = (table boot old (install t boot io)).plan := rfl
    simp only [plan,caps,callback,base,table,install,bind,Except.bind]
    repeat' first | rfl | split
  refine ⟨same,?_,?_⟩
  · intro e err
    change (invoke q cfg localIO).mapError reject = _
    rw [invoke,prepare,same,err]; rfl
  · intro align code ready
    have call := DistributionIssued.metal x q p boot old (install t boot io) a cap m
    dsimp only at call
    rw [ready] at call
    exact ⟨call.2.1,fun op mem => workspace_for q code call.2.1 op mem q.shots,
      call.2.2.1,call.2.2.2.2⟩

theorem device_denied
    (early : prior q boot x p old io = .ok ())
    (pre : before t q boot = .ok ())
    (fits : deviceCount q * t.deviceSize < 2^64)
    (fail : t.reserve q .device (deviceCount q) (deviceCount q * t.deviceSize) = none) :
    metalBoundary x q p boot (metalStart x q p boot old (install t boot io) a cap m) =
      .error (some ("RuntimeError","ExecutionError",
        publicError (.allocation (deviceCount q * t.deviceSize)))) := by
  rw [← fault_surface]
  apply (first t q boot x p old io a cap m).2.1 (.localFault (.allocation _))
  simp only [early,allocate,pre,bind,Except.bind]
  simp only [reserve,reserveAt,ite_eq_right (Nat.not_le.mpr fits),fail]

theorem host_denied
    (early : prior q boot x p old io = .ok ())
    (pre : before t q boot = .ok ())
    (dc : Nat) (device : reserve t q .device (deviceCount q) t.deviceSize = .ok dc)
    (sized : sizing q = .ok ())
    (fits : hostCount q * t.hostSize < 2^64)
    (fail : t.reserve q .host (hostCount q) (hostCount q * t.hostSize) = none) :
    metalBoundary x q p boot (metalStart x q p boot old (install t boot io) a cap m) =
      .error (some ("RuntimeError","ExecutionError",
        publicError (.allocation (hostCount q * t.hostSize)))) := by
  rw [← fault_surface]
  apply (first t q boot x p old io a cap m).2.1 (.localFault (.allocation _))
  simp only [early,allocate,pre,device,sized,bind,Except.bind]
  simp only [reserve,reserveAt,ite_eq_right (Nat.not_le.mpr fits),fail]

-- The gate phase dominates the construction, reduction and readback phases.
-- The sizing API adds the persistent pair to that temporary peak.
def total (dc hc : Nat) :=
  state q + (payloadBytes t q boot + (dc * t.deviceSize + hc * t.hostSize) +
    state q + scratch q + arity q * 16)

theorem accounting (dc hc : Nat) :
    match finish t q boot dc hc with
    | .ok _ => total t q boot dc hc < 2^64
    | .error e => total t q boot dc hc ≥ 2^64 ∧ reject e = some (expose .ResourceSizeOverflow) := by
  simp only [finish,fit,bind,Except.bind,total]
  split_ifs <;> first | exact ⟨by omega,rfl⟩ | omega

-- The minimum uses lengths only. The retained snapshot and both vectors
-- can independently get spare elements on successful reservation.
def minimum :=
  state q + (demand q boot + (if peak q.gates % 2 = 1 then 2 * plane q else 0) +
    (deviceCount q * t.deviceSize + hostCount q * t.hostSize) +
    state q + scratch q + arity q * 16)

theorem lower_bound (ds hs : Nat) :
    minimum t q boot ≤ total t q boot (deviceCount q + ds) (hostCount q + hs) := by
  simp only [minimum,total,payloadBytes,retained,Nat.add_mul]
  omega

-- The public dispatcher has selected Metal f32. Use the same descriptor
-- conversion as the issued program, before entering the host cache.
def preflight : Except Failure Unit := do
  DistributionMetalShots.logical q
  fit "Metal shot minimum execution peak" (minimum t q boot)
  if q.shots ≠ 0 then
    if q.gates.countP Sum.isRight > 2^32 then throw (.overflow "ordinal")
    let _ ← checkedCode q (ports (model x q) (config x q p boot .metal)) 0 0 q.gates
    if targets q ≠ 0 ∧ q.shots > 2^32 then throw (.input .shotRange)

def entry := do
  let _ ← (preflight t q boot x p).mapError reject
  metalBoundary x q p boot (metalStart x q p boot old (install t boot io) a cap m)

theorem minimum_denied (layout : DistributionMetalShots.logical q = .ok ())
    (large : minimum t q boot ≥ 2^64) :
    entry t q boot x p old io a cap m = .error (some (expose .ResourceSizeOverflow)) := by
  simp only [entry,preflight,layout,fit,ite_eq_left large,bind,Except.bind,Except.mapError]
  rfl

theorem entered (ok : preflight t q boot x p = .ok ()) :
    entry t q boot x p old io a cap m =
      metalBoundary x q p boot (metalStart x q p boot old (install t boot io) a cap m) := by
  simp only [entry,ok,Except.mapError,bind,Except.bind]

#print axioms lower_bound
#print axioms minimum_denied
#print axioms entered
theorem capacity_overflow (ds hs : Nat)
    (ok : preflight t q boot x p = .ok ())
    (early : prior q boot x p old io = .ok ())
    (pre : before t q boot = .ok ()) (sized : sizing q = .ok ())
    (df : deviceCount q * t.deviceSize < 2^64) (hf : hostCount q * t.hostSize < 2^64)
    (dr : t.reserve q .device (deviceCount q) (deviceCount q * t.deviceSize) = some ds)
    (hr : t.reserve q .host (hostCount q) (hostCount q * t.hostSize) = some hs)
    (large : total t q boot (deviceCount q + ds) (hostCount q + hs) ≥ 2^64) :
    entry t q boot x p old io a cap m =
      .error (some (expose .ResourceSizeOverflow)) := by
  rw [entered t q boot x p old io a cap m ok]
  have law := accounting t q boot (deviceCount q + ds) (hostCount q + hs)
  cases result : finish t q boot (deviceCount q + ds) (hostCount q + hs) with
  | ok u =>
    rw [result] at law
    exact False.elim (Nat.not_lt.mpr large law)
  | error e =>
    rw [result] at law
    rw [← law.2]
    apply (first t q boot x p old io a cap m).2.1 e
    simp only [early,allocate,pre,sized,reserve,reserveAt,ite_eq_right (Nat.not_le.mpr df),
      ite_eq_right (Nat.not_le.mpr hf),dr,hr,bind,Except.bind,result]

-- Ordinary state and prepared plans pass no extra outputs. Only Metal
-- fusion can have diagonal uploads. The input is the retained host plan,
-- after snapshot, lowering, matrix and staging size checks succeeded.
def stateCounts (cuda : Bool) (gs : List Source) (diagonalRuns : List Nat) :=
  let best := peak (gs.map Sum.inl)
  let generic := decide ((if cuda then 2 else 3) ≤ best / 2)
  let diagonal := if cuda || diagonalRuns.sum == 0 then 0 else 3
  (4 + (if generic then 6 else 0) + diagonal,
   2 + (if generic && best % 2 == 1 then 2 else 0) + diagonal)

theorem countDomain (cuda : Bool) (gs : List Source) (runs : List Nat) :
    let (d,h) := stateCounts cuda gs runs
    d ≤ 13 ∧ h ≤ 7 ∧ (h = 4 ∨ h = 7 → d = h + 6) := by
  simp only [stateCounts]
  split_ifs <;> simp_all <;> omega

-- The same typed reserve primitive as MetalShots. Spare capacity belongs
-- to the local allocator. The returned pair is consumed by storage sums.
def stateTables (cuda : Bool) (gs : List Source) (runs : List Nat) (n ds hs : Nat)
    (reply : Kind → Nat → Nat → Option Nat) : Except Failure (Nat × Nat) := do
  let (dc,hc) := stateCounts cuda gs runs
  if dc = 10 ∨ dc = 13 then sizeAt n
  let d ← reserveAt reply .device dc ds
  sizeAt n
  let h ← reserveAt reply .host hc hs
  return (d,h)

-- With matrix scratch, sizing precedes even the first reservation.
-- Otherwise a device-table error takes precedence over the later size check.
theorem size_failure (cuda : Bool) (gs : List Source) (runs : List Nat) (n ds hs : Nat)
    (reply : Kind → Nat → Nat → Option Nat) (e : Failure) (failed : sizeAt n = .error e) :
    let dc := (stateCounts cuda gs runs).1
    stateTables cuda gs runs n ds hs reply =
      if dc = 10 ∨ dc = 13 then .error e
      else (reserveAt reply .device dc ds).bind fun _ => .error e := by
  simp only [stateTables,failed,bind,Except.bind]

theorem state_order (cuda : Bool) (gs : List Source) (runs : List Nat) (n ds hs : Nat)
    (reply : Kind → Nat → Nat → Option Nat) (sized : sizeAt n = .ok ()) :
    let (dc,hc) := stateCounts cuda gs runs
    stateTables cuda gs runs n ds hs reply =
      if dc * ds ≥ 2^64 then .error (.overflow "allocation length * element size")
      else match reply .device dc (dc * ds) with
        | none => .error (.localFault (.allocation (dc * ds)))
        | some extra =>
          if hc * hs ≥ 2^64 then .error (.overflow "allocation length * element size")
          else match reply .host hc (hc * hs) with
            | none => .error (.localFault (.allocation (hc * hs)))
            | some spare => .ok (dc + extra,hc + spare) := by
  cases d : reply .device (stateCounts cuda gs runs).1 ((stateCounts cuda gs runs).1 * ds) <;>
    cases h : reply .host (stateCounts cuda gs runs).2 ((stateCounts cuda gs runs).2 * hs) <;>
    simp only [stateTables,reserveAt,sized,d,h,bind,Except.bind,pure,Except.pure] <;>
    split_ifs <;> rfl

#print axioms countDomain
#print axioms size_failure
#print axioms state_order

#print axioms accounting
#print axioms capacity_overflow
#print axioms winner
#print axioms hit
#print axioms first
#print axioms device_denied
#print axioms host_denied
end
end DistributionIssued.Tables
