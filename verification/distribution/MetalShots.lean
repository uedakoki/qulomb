import CudaEntry

namespace DistributionMetalShots
open DistributionCuda.Entry DistributionMeasurement DeviceAdmission GpuCall MixedSeed
open GpuMixedReplay GpuMeasurementReplay GpuShotPublication MeasurementHistory SeedOrigin

-- Here q.shots denotes one logical batch. Alignment applies to planes.
-- For physical capacity and allocation order see ShotBatch and ShotStorage.
open Workspace (aligned)

def stride (n _alignment : Nat) := 2^n

theorem covers (n alignment : Nat) : 2^n ≤ stride n alignment := Nat.le_refl _

variable {G : Type} (q : Input G) (p : Ports G)

def targets := peakWidth q.gates
def words := (q.bits + 63) / 64 * 2
def bins := 2^(targets q % 2^32)
def selectedBytes := q.shots * (if bins q ≤ 2^32 then 1 else 2) * 4

inductive Failure where
  | input (why : Reject)
  | overflow (site : String)
  | localFault (why : Fault)
  | alignment | workspace (why : Native)

inductive Buffer where
  | real | imag | classical | status | outcomes | probability | rows | metadata

-- Each port handles a local operation. None supplies a plan, a trajectory or counts.
structure Local (G : Type) where
  capability : G → Except Failure Unit
  plan : Input G → Except Failure Unit
  limits : Except Failure (Nat × Nat)
  geometry : Nat → Nat → Except Failure Unit
  create : Buffer → Nat → Except Failure Unit
  initRows : Nat → Nat → Nat → Except Failure Unit
  effect : Request → List Op → Effects
  status : Request → List Op → Nat → Nat

def logical : Except Failure Unit :=
  if q.n ≥ 64 then .error (.input .qubitCount)
  else if 2^q.n * 4 ≥ 2^64 then .error (.overflow "row")
  else if q.bits + 63 ≥ 2^64 then .error (.overflow "limbs")
  else if targets q % 2^32 ≥ 64 then .error (.overflow "outcomes")
  else if q.shots * (2^q.n * 4) ≥ 2^64 then .error (.overflow "state")
  else if q.shots * words q * 4 ≥ 2^64 then .error (.overflow "classical")
  else if q.shots * bins q * 4 ≥ 2^64 then .error (.overflow "probability")
  else if selectedBytes q ≥ 2^64 then .error (.overflow "selected")
  else .ok ()

-- Circuit.validate precedes the plan. Conversion to u32 is deferred until after it.
def validate (i : Nat) : List (Raw G) → Except Failure Unit
  | [] => .ok ()
  | .inl g :: gs => (p.gate q.n i g).mapError Failure.input >>= fun _ => validate (i+1) gs
  | .inr d :: gs =>
    match descriptor q p i d with
    | .error .index | .ok _ => validate (i+1) gs
    | .error e => .error (.input e)

def checkedCode (i ordinal : Nat) : List (Raw G) → Except Failure (List (Instruction G))
  | [] => .ok []
  | .inl g :: gs => (checkedCode (i+1) ordinal gs).map (.inl g :: ·)
  | .inr d :: gs =>
    match descriptor q p i d with
    | .error e => .error (.input e)
    | .ok m =>
      if ordinal ≥ 2^32 then .error (.overflow "ordinal")
      else (checkedCode (i+1) (ordinal+1) gs).map (.inr m :: ·)

theorem preserved (i j : Nat) (raw : List (Raw G)) (code : List (Instruction G))
    (bound : j ≤ 2^32) (ok : checkedCode q p i j raw = .ok code) :
    code.map erase = raw ∧ j + raw.countP Sum.isRight ≤ 2^32 ∧ InRange q code := by
  induction raw generalizing i j code with
  | nil => cases ok; exact ⟨rfl,by simpa,by simp [InRange]⟩
  | cons cmd rest ih =>
    cases cmd with
    | inl g =>
      rw [checkedCode] at ok
      cases h : checkedCode q p (i+1) j rest <;> rw [h] at ok <;> cases ok
      obtain ⟨order,fit,valid⟩ := ih _ _ _ bound h
      exact ⟨by simp [erase,order],by simpa using fit,by simpa [InRange] using valid⟩
    | inr d =>
      rw [checkedCode] at ok
      split at ok <;> try contradiction
      rename_i m desc
      split at ok <;> try contradiction
      cases h : checkedCode q p (i+1) (j+1) rest <;> rw [h] at ok <;> cases ok
      obtain ⟨order,fit,valid⟩ := ih _ _ _ (by omega) h
      refine ⟨by simp [erase,order,same_descriptor q p i d m desc],?_,?_⟩
      · simp [List.countP_cons]; omega
      · intro x mem
        rcases List.mem_cons.mp mem with eq | tail
        · cases eq; exact descriptor_range q p i d m desc
        · exact valid x tail

def pages (alignment : Nat) :=
  [q.shots * (stride q.n alignment * 4), q.shots * words q * 4,
   q.shots * bins q * 4, q.shots * (words q + 2) * 4, q.shots * 4, selectedBytes q, 16]

def backing (alignment cap : Nat) : Except Failure Unit := do
  if alignment = 0 ∨ alignment % 4 ≠ 0 then throw .alignment
  if q.shots * (stride q.n alignment * 4) ≥ 2^64 then throw (.overflow "packed state")
  if q.shots * (words q + 2) * 4 ≥ 2^64 then throw (.overflow "aggregation")
  for bytes in pages q alignment do
    let asked := aligned bytes alignment
    if asked ≥ 2^64 then throw (.overflow "allocation alignment")
    if asked > cap then throw (.localFault (.quota asked cap))

variable (io : Local G)

def wide (a cap operand : Nat) : Except Failure Unit :=
  ((setup {p with cap := cap} (widePages (.metal a) q.shots (bins q) operand)).1.map
    fun _ => ()).mapError Failure.workspace

def extents (a : Nat) : Nat × Nat :=
  let state := q.shots * (stride q.n a * 4)
  let classical := q.shots * words q * 4
  let probability := q.shots * bins q * 4
  let rows := q.shots * (words q + 2) * 4
  let work := max (max (max (state / 4) (classical / 4)) (probability / 4)) q.shots
  let operand := max (max work (rows / 4)) (selectedBytes q / 4)
  (work,operand)

def startup (a cap : Nat) : Except Failure Unit := do
  let state := q.shots * (stride q.n a * 4)
  let classical := q.shots * words q * 4
  let probability := q.shots * bins q * 4
  io.geometry (extents q a).1 (extents q a).2
  wide q p a cap (extents q a).2
  io.create .real state
  io.create .imag state
  io.create .classical (max classical 4)
  io.create .status (q.shots * 4)
  io.create .outcomes (selectedBytes q)
  io.create .probability (max probability 4)
  io.initRows q.shots (stride q.n a) (max (words q) 1)

def capabilities (accept : G → Except Failure Unit) : List (Raw G) → Except Failure Unit
  | [] => .ok ()
  | .inl g :: rest => accept g >>= fun _ => capabilities accept rest
  | .inr _ :: rest => capabilities accept rest

def plan : Except Failure Unit := do
  let _ ← (admitted p.build p.forced false .metal q.precision).mapError
    (Failure.input ∘ Reject.admission)
  logical q
  validate q p 0 q.gates
  capabilities io.capability q.gates
  io.plan q

inductive Route (G : Type) where
  | empty | unmeasured (shots : Nat) | issue (alignment : Nat) (code : List (Instruction G))

def prepare : Except Failure (Route G) := do
  plan q p io
  if q.shots = 0 then return .empty
  let code ← checkedCode q p 0 0 q.gates
  if q.gates.countP Sum.isRight = 0 then return .unmeasured q.shots
  if q.shots > 2^32 then throw (.input .shotRange)
  let (alignment,cap) ← io.limits
  backing q alignment cap
  startup q p io alignment cap
  return .issue alignment code

def row (alignment : Nat) : Request :=
  ⟨0,q.shots,q.n,stride q.n alignment,words q,p.fp⟩

theorem placement (alignment s j : Nat) (shot : s < q.shots) (basis : j < 2^q.n) :
    let r := row q p alignment
    let pos := position (layout r .metal s)
    pos.stateLen = 2^q.n ∧ pos.base = s * stride q.n alignment ∧
    pos.base + j < (s+1) * r.stride ∧ (s+1) * r.stride ≤ q.shots * r.stride ∧
    InitialRow r s (start r (layout r .metal s)).read.1 := by
  intro r pos
  have size : 2^q.n ≤ r.stride := covers q.n alignment
  refine ⟨rfl,rfl,?_,Nat.mul_le_mul_right _ shot,initial_row r s shot size⟩
  change s * r.stride + j < _
  rw [Nat.succ_mul]
  omega

-- Only phase-local effects and individual status words come from outside the model.
def host (a : Nat) (code : List (Instruction G)) : Host :=
  let seed := (metal q.seed p.clock p.pid p.nonce).1.toOption.getD 0
  let r := {row q p a with seed := seed}
  let ops := code.map (lower p.arity p.launch .metal)
  .metal (io.effect r ops) ((List.range q.shots).map (io.status r ops))

def invoke : Except Failure (Except ClockError (Option (Except ErrorView (List (Nat × Nat))))) :=
  (prepare q p io).map fun
    | .empty => Except.ok (some (.ok []))
    | .unmeasured n => .ok (some (.ok [(0,n)]))
    | .issue a code => submitted (host q p io a code) (row q p a)
        (code.map (lower p.arity p.launch .metal)) q.seed p.clock p.pid p.nonce

-- Only the tree failure leaves this projection. Other refusals retain their own route.
def treeSurface : Option Surface :=
  match invoke q p io with
  | .error (.workspace f) => some (expose f)
  | _ => none

theorem workspace_surface (a cap : Nat) (code : List (Instruction G)) (f : Native)
    (planned : plan q p io = .ok ()) (positive : q.shots ≠ 0)
    (checked : checkedCode q p 0 0 q.gates = .ok code)
    (measured : q.gates.countP Sum.isRight ≠ 0) (range : q.shots ≤ 2^32)
    (limits : io.limits = .ok (a,cap)) (sizes : backing q a cap = .ok ())
    (grid : io.geometry (extents q a).1 (extents q a).2 = .ok ())
    (first : firstStage {p with cap := cap}
      (widePages (.metal a) q.shots (bins q) (extents q a).2) f) :
    invoke q p io = .error (.workspace f) ∧ treeSurface q p io = some (expose f) := by
  have failed := (setup_first _ _ _).mpr first
  have stop : wide q p a cap (extents q a).2 = .error (.workspace f) := by
    rw [wide,failed]; rfl
  have early : startup q p io a cap = .error (.workspace f) := by
    simp only [startup,grid,stop,bind,Except.bind]
  have call : invoke q p io = .error (.workspace f) := by
    simp only [invoke,prepare,planned,positive,checked,measured,Nat.not_lt.mpr range,
      ↓reduceIte,limits,sizes,early,bind,Except.bind,Except.map]
  exact ⟨call,by rw [treeSurface,call]⟩

theorem workspace_peak (code : List (Instruction G)) (same : code.map erase = q.gates) :
    bins q = 2^peakWidth (code.map erase) := by
  have fit := (checked_width code).1
  rw [bins,targets,← same,Nat.mod_eq_of_lt (by omega)]

theorem plan_first (e : Failure) (bad : plan q p io = .error e) :
    invoke q p io = .error e := by
  simp [invoke,prepare,bad,bind,Except.bind,Except.map]

-- Unlike CUDA, the plan and its sizing checks precede even a zero-shot return.
theorem first_layout (e : Failure) (allowed : admitted p.build p.forced false .metal
    q.precision = .ok (.metal,.f32)) (failed : logical q = .error e) :
    invoke q p io = .error e := by
  apply plan_first
  simp [plan,allowed,failed,bind,Except.bind,Except.mapError]

theorem zero (planned : plan q p io = .ok ()) (empty : q.shots = 0) :
    invoke q p io = .ok (.ok (some (.ok []))) := by
  simp [invoke,prepare,planned,empty,bind,Except.bind,pure,Except.pure,Except.map]

private theorem planned_width (ok : plan q p io = .ok ()) : q.n < 64 := by
  by_cases bad : q.n ≥ 64
  · unfold plan at ok
    simp only [logical,bad,↓reduceIte,bind,Except.bind] at ok
    split at ok <;> contradiction
  · omega

theorem issued (a : Nat) (code : List (Instruction G))
    (ok : prepare q p io = .ok (.issue a code)) :
    code.map erase = q.gates ∧ q.shots ≤ 2^32 ∧ q.gates.countP Sum.isRight ≤ 2^32 ∧
    q.n < 64 ∧ InRange q code ∧ ∃ cap, io.limits = .ok (a,cap) ∧ backing q a cap = .ok () ∧
      startup q p io a cap = .ok () := by
  simp only [prepare,bind,Except.bind,pure,Except.pure] at ok
  repeat' first | contradiction | split at ok
  all_goals
    cases ok
  obtain ⟨order,count,valid⟩ := preserved q p 0 0 q.gates _ (by decide) (by assumption)
  exact ⟨order,by omega,by omega,planned_width q p io (by assumption),valid,_,by assumption,by assumption,by assumption⟩

theorem exact_row (a : Nat) : stride q.n a * 4 = 2^q.n * 4 := rfl

theorem public_call :
    match prepare q p io with
    | .error e => invoke q p io = .error e
    | .ok .empty => invoke q p io = .ok (.ok (some (.ok [])))
    | .ok (.unmeasured n) => invoke q p io = .ok (.ok (some (.ok [(0,n)])))
    | .ok (.issue a code) =>
      let r := row q p a
      let h := host q p io a code
      code.map erase = q.gates ∧
      (∃ cap, io.limits = .ok (a,cap) ∧ backing q a cap = .ok () ∧
        startup q p io a cap = .ok ()) ∧
      r.stride * 4 = 2^q.n * 4 ∧
      (∀ s < q.shots, ∀ j < 2^q.n,
        s*r.stride+j < (s+1)*r.stride ∧ (s+1)*r.stride ≤ q.shots*r.stride) ∧
      invoke q p io = .ok (submitted h r (code.map (lower p.arity p.launch .metal))
        q.seed p.clock p.pid p.nonce) ∧
      KeyReport p.arity p.launch h r code q.seed p.clock p.pid p.nonce := by
  unfold invoke
  cases ok : prepare q p io with
  | error => rfl
  | ok route =>
    cases route with
    | empty | unmeasured => rfl
    | issue a code =>
      obtain ⟨order,fit,count,_,_,limits⟩ := issued q p io a code ok
      have bytes := exact_row q a
      refine ⟨order,limits,bytes,?_,rfl,submitted_keys _ _ _ _ _ _ _ _ _ fit ?_⟩
      · intro s hs j hj
        have h := (placement q p a s j hs hj).2.2
        exact ⟨h.1,h.2.1⟩
      · rw [occurrences,order]
        exact count

#print axioms workspace_surface
#print axioms workspace_peak
#print axioms first_layout
#print axioms zero
#print axioms preserved
#print axioms plan_first
#print axioms public_call
#print axioms placement
end DistributionMetalShots
