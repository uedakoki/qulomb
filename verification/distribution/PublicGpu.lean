import IssuedJoin

namespace DistributionIssued
open DistributionCuda.Entry DistributionMetalShots DistributionShots DistributionFault
open GpuCall MixedSeed GpuShotPublication
open MetalEntry (Source)
open GpuShotTrajectory (Backend)
noncomputable section
open scoped Classical

variable (x : Rig) (q : Input Source) (p : Ports Source) (boot : Boot)

-- A bit records equality with the current immutable circuit's MetalShots
-- key. A hit skips snapshotting, not the request-specific plan tables.
def cached (old : HostSnapshot.Slot Bool Unit) :=
  HostSnapshot.cached old true (fun _ => snapshot q boot)

def table (old : HostSnapshot.Slot Bool Unit) (io : Local Source) : Local Source :=
  {io with plan := fun current => do
    let _ ← (cached current boot old).2.mapError (Failure.input ∘ Reject.localError)
    io.plan current}

theorem warm : cached q boot (some (true,())) = (some (true,()),.ok ()) :=
  HostSnapshot.same_key_no_build _ _ _

theorem miss (e : Native) (fail : snapshot q boot = .error e) :
    cached q boot (some (false,())) = (some (false,()),.error e) :=
  HostSnapshot.failed_host_build_keeps_slot _ _ _ _ _ (by decide) fail

def limitsFor (a cap : Nat) : Except Failure (Nat × Nat) := do
  (context boot).mapError (Failure.input ∘ Reject.localError)
  if cap ≥ 2^64 then throw (.overflow "max_page_size")
  if a ≥ 2^64 then throw (.overflow "alignment")
  if a = 0 then throw .alignment
  return (a,cap)

def metalStart (old : HostSnapshot.Slot Bool Unit) (io : Local Source)
    (a cap : Nat) (m : Metal) :=
  let localIO := adapt (model x q) q (config x q p boot .metal)
    (base x (table boot old io)) a cap (metalIO x m)
  {localIO with limits := limitsFor boot a cap}

-- A successful call visits every relevant gate at its real position.
-- For the storage projection use the first real occurrence on that row.
def Joined (b : Backend) (r : Request) (s a cap : Nat) (io : DistributionFault.Launch) :=
  Trace x q b r s a cap io ∧
  match DistributionFault.run (commands (model x q) b r s a cap
    {io with device := x.device} 0 false q.gates) with
  | .error _ => True
  | .ok _ => ∀ j, (match b with | .metal => j < r.shots | .cuda => s = 0 ∧ j = 0) →
      ∀ g, Sum.inl g ∈ q.gates → ∀ v,
        ShotGate.launch x.a x.op (model x q).issue b g (layout r b j) v =
          .ok (ShotGate.output x.a x.op b g (layout r b j) v)

theorem joined (b : Backend) (r : Request) (s a cap : Nat) (io : DistributionFault.Launch)
    (n : r.n = q.n) (accepted : ∀ g, Sum.inl g ∈ q.gates → Passed x q b g) :
    Joined x q b r s a cap io := by
  refine ⟨trace x q b r s a cap io n accepted,?_⟩
  split
  · trivial
  rename_i sent
  intro j row g mem v
  have bound : q.gates.idxOf (.inl g) < q.gates.length := List.idxOf_lt_length_iff.mpr mem
  have pos := List.getElem?_eq_some_iff.mpr ⟨bound,List.getElem_idxOf bound⟩
  have h := member x q b r s a cap {io with device := x.device} 0 false q.gates g _
    (layout r b j).shot pos (by cases b with
      | metal => exact row
      | cuda => exact Eq.symm row.1)
  rw [Nat.zero_add] at h
  exact (representative x q b r j g mem v (all_passed _ sent _ h)).2

theorem matrix_cell (b : Backend) (accepted : ∀ g, Sum.inl g ∈ q.gates → Passed x q b g)
    (cast : ∀ t, (ShotGate.decode (x.cast t)).isSome = true →
      ShotGate.decode (x.cast t) = some (x.a.cast t))
    (qs : List Nat) (nd live) (m : MetalEntry.Payload) (wide : m.double = true)
    (mem : Sum.inl (.unitary qs nd live m) ∈ q.gates) (k : Nat) (hk : k < (2^qs.length)^2)
    (im : Bool) :
    ShotGate.decode (x.cast (MetalNumeric.selectPlane im (m.atCell k))) =
      some (MetalNumeric.selectPlane im (m.stored x.a k)) := by
  obtain ⟨gateOK,capOK⟩ := accepted _ mem
  have narrow := ((ShotGate.passes b x.cast q.n (.unitary qs nd live m)).mp (by rw [gateOK,capOK]; rfl)).2
  exact ShotGate.stored_cell x.a x.cast cast _ _ _ _ wide narrow k hk im

theorem cuda (io : Request → Nat → Cuda) (ord : q.gates.countP Sum.isRight ≤ 2^32) :
    let z := model x q
    let arg := config x q p boot .cuda
    let cfg := ports z arg
    let localIO := cudaIO x io
    let input := read z q localIO
    match preflight q cfg with
    | .error e => boundary q cfg input = .error ((nativeReject e).map expose)
    | .ok .empty => execute q cfg input = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => execute q cfg input = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.measured code) =>
      code.map erase = q.gates ∧ CudaFirst z q arg localIO code ∧
      (∃ out, execute q cfg input = .ok out ∧
        Report z q arg (.cuda (observations q cfg input code)) (request q cfg) code out) ∧
      ∀ seed, (SeedOrigin.cuda_shot_seed q.seed p.clock p.pid p.nonce).1 = .ok seed →
        let r := {request q cfg with seed := seed}
        ∀ s < q.shots, Joined x q .cuda r s 0 0 (io r s).issue := by
  intro z arg cfg localIO input
  have call := cuda_call z q arg input ord
  cases ok : preflight q cfg with
  | error => exact (preflight_origin _ _ input _ ok).1
  | ok route =>
    change preflight q (ports z arg) = _ at ok
    rw [ok] at call
    cases route with
    | empty | unmeasured => exact call
    | measured code =>
      refine ⟨call.1,cuda_first z q arg localIO code ok ord,call.2,?_⟩
      intro seed _ r s _
      apply joined x q .cuda r s 0 0 _ rfl
      unfold preflight at ok
      split at ok <;> try contradiction
      split at ok <;> try cases ok
      split at ok <;> try contradiction
      exact scanned x q p boot 0 none q.gates _ (by assumption)

-- The admission projection forgets byte counts. The native boundary
-- below retains them and uses the same underlying checks.
def bootStage (entry : Except DeviceAdmission.Rejection
    (DeviceAdmission.Device × DeviceAdmission.Precision)) : Except DeviceAdmission.Rejection Unit :=
  DeviceAdmission.run entry
    (fun _ _ => (snapshot q boot).mapError fun _ => .resource)
    (fun _ _ => if boot.client then .ok () else .error .preContext)

theorem denied (io : Request → Nat → Cuda) (why : DeviceAdmission.Rejection)
    (stop : DeviceAdmission.admitted p.build false p.forced .cuda q.precision = .error why) :
    let cfg := ports (model x q) (config x q p boot .cuda)
    bootStage q boot (DeviceAdmission.admitted p.build false p.forced .cuda q.precision) =
      .error why ∧
    boundary q cfg (read (model x q) q (cudaIO x io)) =
      .error ((nativeReject (.admission why)).map expose) := by
  intro cfg
  have reject := admission_first q cfg why stop
  rw [stop]
  exact ⟨DeviceAdmission.rejected_entry_is_first _ _ _, (preflight_origin _ _ _ _ reject).1⟩

theorem snapshot_before_context (e : Native) (bad : snapshot q boot = .error e) :
    bootStage q boot (.ok (.cuda,.f32)) = .error .resource := by
  unfold bootStage
  apply DeviceAdmission.rejected_input_is_first
  rw [bad]; rfl

-- The earlier descriptor stages must pass. No page or launch result is needed.
theorem boot_failure (io : Request → Nat → Cuda) (code : List Cmd)
    (admit : DeviceAdmission.admitted p.build false p.forced .cuda q.precision = .ok (.cuda,.f32))
    (positive : q.shots ≠ 0)
    (scanOK : scan q (ports (model x q) (config x q p boot .cuda)) 0 none q.gates = .ok code)
    (present : (code.filterMap Sum.getRight?).isEmpty = false)
    (prior : let cfg := ports (model x q) (config x q p boot .cuda)
      (setup cfg (descriptors cfg code)).1 = .ok (descriptors cfg code)) :
    let cfg := ports (model x q) (config x q p boot .cuda)
    let out := boundary q cfg (read (model x q) q (cudaIO x io))
    match snapshot q boot with
    | .error e => out = .error (some (expose e))
    | .ok _ => boot.client = false → out = .error (some (expose .DeviceUnavailable)) := by
  intro cfg out
  cases h : snapshot q boot with
  | error e =>
    apply setup_surface q cfg _ code e admit positive scanOK present prior
    unfold stages
    exact ⟨[],(.snapshot,0),_,rfl,by simp,h⟩
  | ok =>
    intro off
    apply setup_surface q cfg _ code _ admit positive scanOK present prior
    unfold stages
    refine ⟨[(.snapshot,0)],(.context,0),_,rfl,?_,context_error boot off⟩
    intro y hy
    simp only [List.mem_singleton] at hy
    subst y
    exact h

def reject : Failure → Option Surface
  | .input e => (nativeReject e).map expose
  | .workspace e => some (expose e)
  | .localFault f => some (expose (nativeFault f))
  | .overflow _ => some (expose .ResourceSizeOverflow)
  | .alignment => some (expose .BackendExecutionFailed)

def metalBoundary (io : Local Source) :=
  (invoke q (ports (model x q) (config x q p boot .metal)) io).mapError reject

-- A failed cold snapshot precedes even a failing context. The plan is
-- built before testing for zero shots, as in new_metal_shots.
theorem cold_denial (io : Local Source) (a cap : Nat) (m : Metal)
    (admit : DeviceAdmission.admitted p.build p.forced false .metal q.precision = .ok (.metal,.f32))
    (layoutOK : DistributionMetalShots.logical q = .ok ())
    (valid : validate q (ports (model x q) (config x q p boot .metal)) 0 q.gates = .ok ())
    (allowed : capabilities (capable x) q.gates = .ok ())
    (small : demand q boot < 2^64) (pos : demand q boot ≠ 0)
    (denied : boot.reserve 0 (demand q boot) = false) :
    metalBoundary x q p boot (metalStart x q p boot none io a cap m) =
      .error (some (expose (.ResourceAllocationFailed (demand q boot)))) := by
  have snap := snapshot_denied q boot small pos denied
  have cold : (cached q boot none).2 = .error (.ResourceAllocationFailed (demand q boot)) := by
    rw [cached,HostSnapshot.cached,snap]
  let cfg := ports (model x q) (config x q p boot .metal)
  let localIO := metalStart x q p boot none io a cap m
  have early : plan q cfg localIO =
      .error (.input (.localError (.ResourceAllocationFailed (demand q boot)))) := by
    have admitted : DeviceAdmission.admitted cfg.build cfg.forced false .metal q.precision =
        .ok (.metal,.f32) := admit
    have caps : capabilities localIO.capability q.gates = .ok () := allowed
    change validate q cfg 0 q.gates = _ at valid
    simp only [plan,admitted,layoutOK,valid,caps,Except.mapError,bind,Except.bind]
    change (table boot none io).plan q = _
    simp only [table,cold,Except.mapError,bind,Except.bind,Function.comp_apply]
  change (invoke q cfg localIO).mapError reject = _
  rw [invoke,prepare,early]; rfl

theorem metal (old : HostSnapshot.Slot Bool Unit) (io : Local Source) (a cap : Nat) (m : Metal) :
    let z := model x q
    let arg := config x q p boot .metal
    let cfg := ports z arg
    let localIO := metalStart x q p boot old io a cap m
    let out := metalBoundary x q p boot localIO
    match prepare q cfg localIO with
    | .error e => out = .error (reject e)
    | .ok .empty => out = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => out = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.issue align code) =>
      let r := resolved z q arg align
      align = a ∧ code.map erase = q.gates ∧
      (∃ reply, out = .ok reply ∧
        Report z q arg (host q cfg localIO align code) (row q cfg align) code reply) ∧
      Joined x q .metal r 0 align cap (m.issue r) ∧
      MetalPipeline z q arg (base x (table boot old io)) a cap (metalIO x m) := by
  intro z arg cfg localIO out
  have call := metal_call z q arg localIO
  cases ok : prepare q cfg localIO with
  | error e =>
    unfold out metalBoundary
    change (invoke q cfg localIO).mapError reject = _
    rw [invoke,ok]; rfl
  | ok route =>
    change prepare q (ports z arg) localIO = _ at ok
    rw [ok] at call
    cases route with
    | empty | unmeasured =>
      unfold out metalBoundary
      rw [show invoke q (ports (model x q) (config x q p boot .metal)) localIO = _ from call]; rfl
    | issue align code =>
      obtain ⟨_,_,_,_,_,lim,limits,sizes,started⟩ := issued _ _ _ _ _ ok
      have ready : align = a ∧ lim = cap := by
        change limitsFor boot a cap = .ok (align,lim) at limits
        simp only [limitsFor,bind,Except.bind,pure,Except.pure] at limits
        repeat' first | contradiction | split at limits
        cases limits
        exact ⟨rfl,rfl⟩
      obtain ⟨rfl,rfl⟩ := ready
      obtain ⟨reply,answer,report⟩ := call.2.2
      have beginOK : plan q cfg (base x (table boot old io)) = .ok () ∧ q.shots ≠ 0 ∧
          checkedCode q cfg 0 0 q.gates = .ok code ∧ q.gates.countP Sum.isRight ≠ 0 ∧
          q.shots ≤ 2^32 := by
        simp only [prepare,bind,Except.bind,pure,Except.pure] at ok
        repeat' first | contradiction | split at ok
        all_goals cases ok
        exact ⟨by assumption,by assumption,by assumption,by assumption,by omega⟩
      obtain ⟨pass,positive,scanOK,measured,fit⟩ := beginOK
      have grid : io.geometry (extents q align).1 (extents q align).2 = .ok () := by
        simp only [startup,bind,Except.bind] at started
        split at started <;> first | contradiction | assumption
      refine ⟨rfl,call.1,⟨reply,?_,report⟩,?_,?_⟩
      · change (invoke q (ports z arg) localIO).mapError reject = _
        rw [answer]; rfl
      · exact joined x q _ _ _ _ _ _ rfl (planned x q p boot (table boot old io) pass)
      · exact metal_pipeline z q arg _ _ _ _ code pass positive scanOK measured fit sizes grid

theorem divideEvents (b : Backend) (r : Request) (s a cap : Nat)
    (io : DistributionFault.Launch) (i : Nat) (used : Bool) (front tail : List (Raw Source)) :
    ∃ live, events b r s a cap io i used (front ++ tail) =
      events b r s a cap io i used front ++
      events b r s a cap io (i+front.length) live tail := by
  induction front generalizing i used with
  | nil => exact ⟨used,by simp [events]⟩
  | cons first front ih =>
    cases first with
    | inl g =>
      obtain ⟨live,eq⟩ := ih (i+1) (used || match g with | .unitary .. => true | _ => false)
      refine ⟨live,?_⟩
      cases b <;> simp only [List.cons_append,List.length_cons,events,List.append_assoc,
        show i + (front.length+1) = i+1+front.length by omega] <;> erw [eq] <;> rfl
    | inr d =>
      obtain ⟨live,eq⟩ := ih (i+1) used
      exact ⟨live,by simp only [List.cons_append,List.length_cons,events,eq,List.append_assoc,
        show i + (front.length+1) = i+1+front.length by omega]⟩

private theorem divide (z : Model) (b : Backend) (r : Request) (s a cap : Nat)
    (io : DistributionFault.Launch) (i : Nat) (used : Bool) (front tail : List (Raw Source)) :
    ∃ live, commands z b r s a cap io i used (front ++ tail) =
      commands z b r s a cap io i used front ++
      commands z b r s a cap io (i+front.length) live tail := by
  obtain ⟨live,eq⟩ := divideEvents b r s a cap io i used front tail
  exact ⟨live,by rw [commands,eq,List.map_append]; rfl⟩

private theorem sequence (xs ys : List Reply) :
    DistributionFault.run (xs ++ ys) =
      (DistributionFault.run xs >>= fun _ => DistributionFault.run ys) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append,DistributionFault.run]
    cases x <;> simp [bind,Except.bind,ih]

theorem width_first (d : ShotGate.Device) (g : Source) (l : GpuAdjacentConditional.Layout)
    (cmd : MetalAction.Req) (reserved : ShotGate.reserve d .metal l (ShotGate.attempt .metal g l cmd) = .ok ())
    (wide : let grid := ShotGate.gridFor d .metal (ShotGate.attempt .metal g l cmd)
            grid.supports grid.wide = false) :
    (ShotGate.typedIssue d .metal g l cmd).mapError (expose ∘ native) =
      .error (expose .UnsupportedCapability) := by
  rw [ShotGate.width_failure d g l cmd reserved wide]; rfl

-- Recover the actual first internal request, including multi-factor gates.
theorem failed_command (b : Backend) (r : Request) (s i : Nat) (g : Source)
    (failed : AtGate x q b r s i g = .error .backend) :
    let d := x.device s i
    let l := layout r b s
    ∃ prior bad later, ShotGate.requests (ShotGate.gateView x.a b g) = prior ++ bad :: later ∧
      (∀ t ∈ prior, ShotGate.physical d b g l t) ∧
      ShotGate.deviceIssue d b g l bad = .error () := by
  intro d l
  change runtime ((ShotGate.requests (ShotGate.gateView x.a b g)).all fun cmd =>
    (ShotGate.deviceIssue d b g l cmd).isOk) = .error .backend at failed
  generalize ShotGate.requests (ShotGate.gateView x.a b g) = xs at failed ⊢
  induction xs with
  | nil => contradiction
  | cons t ts ih =>
    rw [List.all_cons] at failed
    cases h : ShotGate.deviceIssue d b g l t with
    | error => exact ⟨[],t,ts,rfl,by simp,h⟩
    | ok =>
      rw [h] at failed
      obtain ⟨before,bad,after,eq,pass,stop⟩ := ih failed
      exact ⟨t::before,bad,after,by rw [eq]; rfl,
        List.forall_mem_cons.mpr ⟨(ShotGate.issue_iff ..).mp h,pass⟩,stop⟩

-- The first failing gate position is the length of the circuit prefix.
-- The device reply at that position is local. Earlier failures still win.
theorem occurrence (b : Backend) (r : Request) (s a cap : Nat) (io : DistributionFault.Launch)
    (front tail : List (Raw Source)) (g : Source)
    (whereAt : q.gates = front ++ .inl g :: tail) (j : Nat)
    (row : match b with | .metal => j < r.shots | .cuda => j = s)
    (failed : AtGate x q b r j front.length g = .error .backend) :
    let cmds := commands (model x q) b r s a cap {io with device := x.device}
    ∃ live, let group := cmds front.length live [.inl g]
            let before := cmds 0 false front
            .error Fault.backend ∈ group ∧
            DistributionFault.run (cmds 0 false q.gates) =
              (DistributionFault.run before >>= fun _ => DistributionFault.run group) ∧
            ∃ f, DistributionFault.run group = .error f := by
  intro cmds
  obtain ⟨live,eq⟩ := divide (model x q) b r s a cap {io with device := x.device}
    0 false front (.inl g :: tail)
  rw [Nat.zero_add] at eq
  obtain ⟨next,one⟩ := divide (model x q) b r s a cap {io with device := x.device}
    front.length live [.inl g] tail
  refine ⟨live,?_⟩
  intro group before
  have mem : .error Fault.backend ∈ group := by
    have h := member x q b r s a cap {io with device := x.device}
      front.length live [.inl g] g 0 j rfl row
    rw [← failed]
    exact h
  have stop : ∃ f, DistributionFault.run group = .error f := by
    cases res : DistributionFault.run group with
    | error f => exact ⟨_,rfl⟩
    | ok =>
      have bad := all_passed group res _ mem
      contradiction
  refine ⟨mem,?_,stop⟩
  obtain ⟨f,bad⟩ := stop
  change cmds front.length live (.inl g :: tail) = group ++ _ at one
  change cmds 0 false (front ++ .inl g :: tail) = before ++ cmds front.length live (.inl g :: tail) at eq
  rw [whereAt,eq,one,sequence,sequence,bad]
  rfl

#print axioms cold_denial
#print axioms width_first
#print axioms failed_command
#print axioms denied
#print axioms snapshot_before_context
#print axioms occurrence
#print axioms matrix_cell
#print axioms cuda
#print axioms metal
#print axioms boot_failure
end
end DistributionIssued
