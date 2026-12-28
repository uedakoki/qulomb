import FaultJoin

namespace DistributionIssued
open DistributionCuda.Entry DistributionMetalShots DistributionShots DistributionFault
open GpuCall MixedSeed GpuShotPublication
open MetalEntry (Source)
open GpuShotTrajectory (Backend)
noncomputable section
open scoped Classical

structure Rig where
  a : MetalEntry.Arithmetic
  op : ShotGate.Ops
  cast : Rat → ShotGate.Word
  device : Nat → Nat → ShotGate.Device

variable (x : Rig) (q : Input Source) (p : Ports Source)

-- The value-only interface has no program counter. Project the first
-- occurrence for storage only. Faults always visit every occurrence in order.
def model : Model :=
  ⟨x.a,x.op,fun b g l => ShotGate.deviceIssue
    (x.device l.shot (q.gates.idxOf (.inl g))) b g l⟩

def check (b : Backend) (n _i : Nat) (g : Source) : Except Reject Unit :=
  if ShotGate.gateCheck b x.cast n g then .ok () else
    match (ShotGate.wires g).find? (· ≥ n) with
    | some t => .error (.target t)
    | none => .error (.localError .InvalidInput)

def capable (g : Source) : Except Failure Unit :=
  if ShotGate.capability .metal x.cast g then .ok ()
  else .error (.input (.localError .InvalidInput))

-- Build sizes are the actual Gate and Pauli sizes on this target.
structure Boot where
  gateBytes : Nat
  pauliBytes : Nat
  reserve : Nat → Nat → Bool
  client : Bool
  units : Nat → Nat → {u : Nat // 0 < u}

def payload (boot : Boot) : Raw Source → List Nat
  | .inr (ts,cs) => [8*ts.length,8*cs.length]
  | .inl (.pauli xs) | .inl (.rotation xs _) => [8*xs.length,boot.pauliBytes*xs.length]
  | .inl (.controlled cs ..) => [8*cs.length]
  | _ => []

def demand (boot : Boot) :=
  q.gates.length * boot.gateBytes + (q.gates.flatMap (payload boot)).sum

def copy (boot : Boot) (size : Nat × Nat) : Except Native Unit :=
  if size.1 = 0 ∨ boot.reserve size.2 size.1 then .ok ()
  else .error (.ResourceAllocationFailed size.1)

def snapshot (boot : Boot) : Except Native Unit :=
  if demand q boot ≥ 2^64 then .error .ResourceSizeOverflow
  else (HostSnapshot.snapshot (copy boot)
    ((demand q boot :: q.gates.flatMap (payload boot)).zipIdx)).map fun _ => ()

def context (boot : Boot) : Except Native Unit :=
  if boot.client then .ok () else
    .error ((nativeReject (.admission (DeviceAdmission.failureAfterDispatch .preContext))).getD
      .BackendExecutionFailed)

def config (boot : Boot) (b : Backend) : Ports Source :=
  {p with gate := check x b, f64Payload := ShotGate.doublePayload
          attempt := fun site units => match site with
            | .snapshot => snapshot q boot
            | .context => context boot
            | .limit => if p.cap < 2^64 then .ok () else .error .ResourceSizeOverflow
            | .grid i =>
              let u := (boot.units i units).val
              if (units + u - 1) / u < 2^32 then .ok () else .error .ResourceSizeOverflow
            | _ => .ok ()}

def metalIO (io : Metal) : Metal :=
  {io with issue := fun r => {io.issue r with device := x.device}}

def cudaIO (io : Request → Nat → Cuda) (r : Request) (s : Nat) : Cuda :=
  {io r s with issue := {(io r s).issue with device := x.device}}

def base (io : Local Source) : Local Source := {io with capability := capable x}

def Passed (b : Backend) (g : Source) :=
  ShotGate.gateCheck b x.cast q.n g = true ∧ ShotGate.capability b x.cast g = true

theorem valid (b : Backend) (n i : Nat) (g : Source) (ok : check x b n i g = .ok ()) :
    ShotGate.gateCheck b x.cast n g = true := by
  unfold check at ok
  split at ok
  · assumption
  · split at ok <;> contradiction

theorem scanned (boot : Boot) (i : Nat) (pending : Option Reject) (raw : List (Raw Source))
    (code : List Cmd)
    (ok : scan q (ports (model x q) (config x q p boot .cuda)) i pending raw = .ok code) :
    ∀ g, Sum.inl g ∈ raw → Passed x q .cuda g := by
  induction raw generalizing i pending code with
  | nil => simp
  | cons cmd tail ih =>
    cases cmd with
    | inl g =>
      rw [scan] at ok
      change (match check x .cuda q.n i g with
        | .error (.unsupported _) => _
        | .error e => _
        | .ok _ => _) = _ at ok
      cases h : check x .cuda q.n i g with
      | error e =>
        rw [h] at ok
        unfold check at h
        split at h <;> try contradiction
        split at h <;> cases h <;> contradiction
      | ok =>
        rw [h] at ok
        simp only [Except.map] at ok
        split at ok <;> try contradiction
        rename_i rest pass
        intro t mem
        rcases List.mem_cons.mp mem with eq | later
        · cases eq; exact ⟨valid _ _ _ _ _ h,rfl⟩
        · exact ih _ _ rest pass _ later
    | inr d =>
      rw [scan] at ok
      split at ok
      · simp only [Except.bind] at ok
        split at ok <;> contradiction
      · contradiction
      · simp only [bind,Except.bind,pure,Except.pure] at ok
        split at ok <;> try contradiction
        rename_i rest pass
        simpa using ih _ _ rest pass

theorem planned (boot : Boot) (io : Local Source)
    (ok : plan q (ports (model x q) (config x q p boot .metal)) (base x io) = .ok ()) :
    ∀ g, Sum.inl g ∈ q.gates → Passed x q .metal g := by
  let cfg := ports (model x q) (config x q p boot .metal)
  have all (raw : List (Raw Source)) (i : Nat)
      (w : validate q cfg i raw = .ok ()) (c : capabilities (capable x) raw = .ok ()) :
      ∀ g, Sum.inl g ∈ raw → Passed x q .metal g := by
    induction raw generalizing i with
    | nil => simp
    | cons cmd tail ih =>
      cases cmd with
      | inl g =>
        simp only [validate,Except.mapError,bind,Except.bind] at w
        split at w <;> try contradiction
        rename_i h
        simp only [capabilities,capable,bind,Except.bind] at c
        split at c <;> try contradiction
        rename_i hc
        split at h <;> try contradiction
        split at hc <;> try contradiction
        intro t mem
        rcases List.mem_cons.mp mem with eq | later
        · cases eq; exact ⟨valid x .metal q.n i g (by assumption),by assumption⟩
        · exact ih _ w c _ later
      | inr d =>
        rw [validate] at w
        rw [capabilities] at c
        split at w <;> try contradiction
        all_goals simpa using ih _ w c
  simp only [plan,bind,Except.bind] at ok
  repeat' first | contradiction | split at ok
  exact all _ 0 (by assumption) (by assumption)

def AtGate (b : Backend) (r : Request) (s i : Nat) (g : Source) :=
  gate (model x q) (x.device s i) b r s g

theorem local_success (b : Backend) (r : Request) (s i : Nat) (g : Source) (v : Planes) :
    AtGate x q b r s i g = .ok () ↔
      ShotGate.launch x.a x.op (ShotGate.deviceIssue (x.device s i)) b g (layout r b s) v =
        .ok (ShotGate.output x.a x.op b g (layout r b s) v) := by
  rw [ShotGate.issued_iff]
  simp only [AtGate,gate,model,runtime,List.all_eq_true]
  have same (cmd : MetalAction.Req) :
      (ShotGate.deviceIssue (x.device s i) b g (layout r b s) cmd).isOk = true ↔
        ShotGate.physical (x.device s i) b g (layout r b s) cmd := by
    rw [← ShotGate.issue_iff]
    cases ShotGate.deviceIssue (x.device s i) b g (layout r b s) cmd <;> simp [Except.isOk,Except.toBool]
  simp only [same]
  split <;> simp_all

theorem at_gate (b : Backend) (r : Request) (s i : Nat) (g : Source) (v : Planes)
    (n : r.n = q.n) (ok : Passed x q b g) (sent : AtGate x q b r s i g = .ok ()) :
    let l := layout r b s
    (∀ cmd ∈ ShotGate.requests (ShotGate.gateView x.a b g),
      ShotGate.physical (x.device s i) b g l cmd ∧
      ∀ plan : MetalAction.Plan, plan.len = 2^l.n → MetalNumeric.operands plan 0 cmd) ∧
    ShotGate.launch x.a x.op (ShotGate.deviceIssue (x.device s i)) b g l v =
      .ok (ShotGate.output x.a x.op b g l v) := by
  intro l
  have same : l.n = q.n := by cases b <;> exact n
  have call := (local_success x q b r s i g v).mp sent
  exact ⟨((ShotGate.entry_iff x.a x.op (x.device s i) b x.cast g l v).mp
    ⟨by rw [same]; exact ok.1,ok.2,call⟩).2.2,call⟩

theorem member (b : Backend) (r : Request) (s a cap : Nat) (io : DistributionFault.Launch)
    (i : Nat) (scratch : Bool) (raw : List (Raw Source)) (g : Source) (k j : Nat)
    (atPos : raw[k]? = some (.inl g))
    (row : match b with | .metal => j < r.shots | .cuda => j = s) :
    gate (model x q) (io.device j (i+k)) b r j g ∈
      commands (model x q) b r s a cap io i scratch raw := by
  apply List.mem_map.mpr
  refine ⟨.issue j (i+k) g,?_,rfl⟩
  induction raw generalizing i k scratch with
  | nil => simp at atPos
  | cons head tail ih =>
    cases k with
    | zero =>
      rw [List.getElem?_cons_zero] at atPos
      have step := Option.some.inj atPos
      subst head
      cases b with
      | cuda => change j = s at row; subst j; simp [events]
      | metal =>
        simp only [events]
        apply List.mem_append_left
        exact List.mem_append_right _ (List.mem_map.mpr ⟨j,List.mem_range.mpr row,rfl⟩)
    | succ k =>
      rw [List.getElem?_cons_succ] at atPos
      rw [show i + (k+1) = i+1+k by omega]
      cases head with
      | inl t =>
        cases b with
        | cuda => exact List.mem_cons_of_mem _ (ih _ _ _ atPos)
        | metal => exact List.mem_append_right _ (ih _ _ _ atPos)
      | inr d => exact List.mem_append_right _ (ih _ _ _ atPos)

theorem all_passed (xs : List Reply) (ok : DistributionFault.run xs = .ok ()) :
    ∀ a ∈ xs, a = .ok () := by
  induction xs with
  | nil => simp
  | cons head tail ih =>
    rw [DistributionFault.run] at ok
    cases head with
    | error => contradiction
    | ok => exact List.forall_mem_cons.mpr ⟨rfl,ih ok⟩

private theorem select_issue (u w : ShotGate.Issue) (b : Backend) (g : Source)
    (l : GpuAdjacentConditional.Layout) (v : Planes) (same : u b g l = w b g l) :
    ShotGate.launch x.a x.op u b g l v = ShotGate.launch x.a x.op w b g l v := by
  unfold ShotGate.launch
  simp only [same]

private theorem row_issue (u : ShotGate.Issue) (b : Backend) (r : Request) (s : Nat)
    (g : Source) (v : Planes) :
    ShotGate.launch x.a x.op u b g (layout r b (layout r b s).shot) v =
      .ok (ShotGate.output x.a x.op b g (layout r b (layout r b s).shot) v) →
    ShotGate.launch x.a x.op u b g (layout r b s) v =
      .ok (ShotGate.output x.a x.op b g (layout r b s) v) := by
  cases b <;> exact id

-- Storage sees an actually reached successful issue, even for a repeated
-- equal source. The sequential CUDA model uses row zero as its witness.
theorem representative (b : Backend) (r : Request) (s : Nat) (g : Source)
    (mem : Sum.inl g ∈ q.gates) (v : Planes)
    (sent : AtGate x q b r (layout r b s).shot (q.gates.idxOf (.inl g)) g = .ok ()) :
    let l := layout r b s
    q.gates[q.gates.idxOf (.inl g)]? = some (.inl g) ∧
    ShotGate.launch x.a x.op (model x q).issue b g l v =
      .ok (ShotGate.output x.a x.op b g l v) := by
  intro l
  have bound : q.gates.idxOf (.inl g) < q.gates.length := List.idxOf_lt_length_iff.mpr mem
  refine ⟨List.getElem?_eq_some_iff.mpr ⟨bound,List.getElem_idxOf bound⟩,?_⟩
  let i := q.gates.idxOf (.inl g)
  let u := ShotGate.deviceIssue (x.device l.shot i)
  exact (select_issue x (model x q).issue u b g l v rfl).trans
    (row_issue x u b r s g v ((local_success x q b r l.shot i g v).mp sent))

-- Every successful row uses the actual indexed calls. The representative is
-- required only for the older value projection, never to decide which call failed.
def Trace (b : Backend) (r : Request) (s a cap : Nat) (io : DistributionFault.Launch) : Prop :=
  let xs := commands (model x q) b r s a cap {io with device := x.device} 0 false q.gates
  match DistributionFault.run xs with
  | .error f => ∃ before after, xs = before ++ .error f :: after ∧ ∀ y ∈ before, y = .ok ()
  | .ok _ => ∀ i g, q.gates[i]? = some (.inl g) →
      ∀ j, (match b with | .metal => j < r.shots | .cuda => j = s) →
      let l := layout r b j
      (∀ cmd ∈ ShotGate.requests (ShotGate.gateView x.a b g),
        ShotGate.physical (x.device j i) b g l cmd ∧
        ∀ plan : MetalAction.Plan, plan.len = 2^l.n → MetalNumeric.operands plan 0 cmd) ∧
      ∀ v, ShotGate.launch x.a x.op (ShotGate.deviceIssue (x.device j i)) b g l v =
        .ok (ShotGate.output x.a x.op b g l v)

theorem trace (b : Backend) (r : Request) (s a cap : Nat) (io : DistributionFault.Launch)
    (n : r.n = q.n) (accepted : ∀ g, Sum.inl g ∈ q.gates → Passed x q b g) :
    Trace x q b r s a cap io := by
  unfold Trace
  intro xs
  cases ok : DistributionFault.run xs with
  | error => exact origin _ _ ok
  | ok =>
    intro i g pos j row l
    have mem := member x q b r s a cap {io with device := x.device} 0 false q.gates g i j pos row
    rw [Nat.zero_add] at mem
    have sent : AtGate x q b r j i g = .ok () := all_passed xs ok _ mem
    have pass := accepted g (List.mem_of_getElem? pos)
    exact ⟨(at_gate x q b r j i g (start r l).read.1 n pass sent).1,
      fun v => (local_success x q b r j i g v).mp sent⟩

theorem snapshot_denied (boot : Boot) (size : demand q boot < 2^64)
    (pos : demand q boot ≠ 0) (denied : boot.reserve 0 (demand q boot) = false) :
    snapshot q boot = .error (.ResourceAllocationFailed (demand q boot)) := by
  rw [snapshot,ite_eq_right (Nat.not_le_of_gt size),HostSnapshot.source_snapshot_order]
  simp [List.zipIdx,HostSnapshot.copies,copy,pos,denied,Except.map]

theorem context_error (boot : Boot) (off : boot.client = false) :
    context boot = .error .DeviceUnavailable := by rw [context,off]; rfl

#print axioms trace
#print axioms representative
#print axioms snapshot_denied
end
end DistributionIssued
