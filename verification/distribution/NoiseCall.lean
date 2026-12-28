import NoiseGate
import CpuNoisyPublic

namespace DistributionRows.NoiseCall
open TrajectoryBatch QuriTrajectoryBridge DistributionQuri.Dispatch
open DistributionCuda.Entry (Native)
open DistributionDensity (application)
open DensityFactory (materialized)
open GpuDensitySampler (Table)
open MixedSeed GpuShotTrajectory DistributionInput DistributionFinite

open CpuNoisyPublic (Hit adapterTargets)

-- Supply the gate name from the same payload that dispatch consumes.
structure Event where
  gate : Payload
  depth : List Hit
  direct : List Hit
  interval : List Hit

def occurrence (x : Event) : CpuNoisyPublic.Occurrence Payload :=
  ⟨x.gate.name.getD "",x.gate,x.depth,x.direct,x.interval⟩

def plan (events : List Event) (tail : List Hit) :=
  (Schedule.plan 0 tail ((events.map occurrence).map CpuNoisyPublic.resolve)).map
    fun (b,h) => (b,adapterTargets h,h.owner)

-- Per-owner leaves of _channel_shape, _validate_kraus_noise and
-- _kraus_operators. The adapter owns the passes, identity cache, shape
-- comparison and accounting. A borrowed table contributes no adapter bytes.
abbrev MatrixData := Nat → ℚ × ℚ

-- Coefficient arithmetic is local. The adapter chooses the terms and order.
inductive Term where
  | pauli (ids : List Nat) (weight : ℚ)
  | scaled (matrix : MatrixData) (weight : ℚ)
  | raw (matrix : MatrixData)

inductive Noise where
  | pauli (pairs : List (List Nat × ℚ)) (residual : ℚ)
  | probabilistic (pairs : List (MatrixData × ℚ))
  | kraus (matrices : List MatrixData)
  | bitFlip | phaseFlip | bitPhaseFlip | depolarizing

def terms (p : ℚ) : Noise → List Term
  | .pauli pairs residual => pairs.map (fun x => .pauli x.1 x.2) ++
      if 0 < residual then [.pauli [] residual] else []
  | .probabilistic pairs => pairs.map fun x => .scaled x.1 x.2
  | .kraus matrices => matrices.map .raw
  | .bitFlip => [.pauli [0] (1-p),.pauli [1] p]
  | .phaseFlip => [.pauli [0] (1-p),.pauli [3] p]
  | .bitPhaseFlip => [.pauli [0] ((1-p)^2),.pauli [1] (p*(1-p)),
      .pauli [3] (p*(1-p)),.pauli [2] (p^2)]
  | .depolarizing => [.pauli [0] (1-p),.pauli [1] (p/3),.pauli [2] (p/3),.pauli [3] (p/3)]

theorem bit_phase_order (p : ℚ) : terms p .bitPhaseFlip =
    [.pauli [0] ((1-p)^2),.pauli [1] (p*(1-p)),.pauli [3] (p*(1-p)),.pauli [2] (p^2)] := rfl

structure Owner (E : Type) where
  shapeError : Option E
  validationError : Option E
  creationError : Option E
  count : Nat
  arity : Nat
  plannedOwned : Bool
  noise : Noise
  probability : ℚ
  pauli : List Nat → ℚ → MatrixData
  scale : MatrixData → ℚ → MatrixData
  rows : Nat
  cols : Nat
  owned : Bool

def Owner.dimension {E : Type} (x : Owner E) := 2^x.arity

def Owner.table {E : Type} (x : Owner E) : Table ℚ :=
  let ops := terms x.probability x.noise
  let size := x.dimension * x.dimension
  ⟨ops.length,fun j =>
    let offset := j % size
    match ops[j / size]? with
    | some (.pauli ids p) => x.pauli ids p offset
    | some (.scaled m p) => x.scale m p offset
    | some (.raw m) => m offset
    | none => (0,0)⟩

theorem table_order {E : Type} (x : Owner E) (j : Nat) (t : Term)
    (atIndex : (terms x.probability x.noise)[j]? = some t) (offset : Nat)
    (within : offset < x.dimension * x.dimension) :
    x.table.data (j * (x.dimension * x.dimension) + offset) =
      match t with
      | .pauli ids p => x.pauli ids p offset
      | .scaled m p => x.scale m p offset
      | .raw m => m offset := by
  have pos := Nat.lt_of_le_of_lt (Nat.zero_le _) within
  rw [Nat.mul_comm j]
  simp only [Owner.table,Nat.mul_add_div pos,Nat.div_eq_of_lt within,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt within,atIndex]
  cases t <;> rfl

#print axioms table_order

structure Admission (E : Type) where
  conversion : Option E
  invalidTargets : E
  owners : Nat → Owner E
  mismatch : E
  construct : Option E

def validTargets (n arity : Nat) (qs : List Nat) : Prop :=
  qs ≠ [] ∧ qs.length = arity ∧ qs.Nodup ∧ ∀ q ∈ qs, q < n

def placementError {E : Type} (n : Nat) (input : Admission E)
    (x : DensityFactory.Placement Nat) : Option E :=
  letI : Decidable (validTargets n (input.owners x.2.2).arity x.2.1) := by unfold validTargets; infer_instance
  if validTargets n (input.owners x.2.2).arity x.2.1 then none else some input.invalidTargets

def observe {E : Type} (n : Nat) (events : List Event) (tail : List Hit) (input : Admission E) :=
  let ids := NoiseAdmission.firstOwners [] ((plan events tail).map fun x => x.2.2)
  let entries := ids.map input.owners
  let shapes := entries.findSome? Owner.shapeError
  let validated := entries.findSome? Owner.validationError
  let created := entries.findSome? fun x =>
    x.creationError.orElse fun _ =>
      if (x.table.ops,x.rows,x.cols) = (x.count,x.dimension,x.dimension) then none
      else some input.mismatch
  let planned := (entries.map fun x =>
    if x.plannedOwned then x.count * x.dimension * x.dimension * 16 else 0).sum
  let actual := (entries.map fun x =>
    if x.owned then x.table.ops * x.rows * x.cols * 16 else 0).sum
  fun stage => match stage with
    | "convert" => input.conversion
    | "plan" => ((plan events tail).findSome? (placementError n input)).orElse fun _ => shapes.orElse fun _ => validated
    | "materialize" => created.orElse fun _ => if actual = planned then none else some input.mismatch
    | "construct" => input.construct
    | _ => none

private theorem left_none {E : Type} {x : Option E} {y : Unit → Option E}
    (h : x.orElse y = none) : x = none := by cases x <;> simp_all

theorem accepted_targets {E : Type} (n : Nat) (events : List Event) (tail : List Hit)
    (input : Admission E) (ok : observe n events tail input "plan" = none)
    (x : DensityFactory.Placement Nat) (mem : x ∈ plan events tail) :
    x.2.1 ≠ [] ∧ x.2.1.length = (input.owners x.2.2).arity ∧
      x.2.1.Nodup ∧ ∀ q ∈ x.2.1, q < n := by
  unfold observe at ok
  have h := List.findSome?_eq_none_iff.mp (left_none ok) x mem
  simpa [placementError,validTargets] using h

#print axioms accepted_targets

-- A repeated occurrence reads the table checked at the first occurrence.
theorem materialized_shape {E : Type} (n : Nat) (events : List Event) (tail : List Hit)
    (input : Admission E) (ok : observe n events tail input "materialize" = none)
    (x : DensityFactory.Placement Nat) (mem : x ∈ plan events tail) :
    let o := input.owners x.2.2
    (o.table.ops,o.rows,o.cols) = (o.count,o.dimension,o.dimension) := by
  unfold observe at ok
  have checked := List.findSome?_eq_none_iff.mp (left_none ok)
  have first := (NoiseAdmission.firstOwners_members x.2.2 []
    ((plan events tail).map fun y => y.2.2)).mpr ⟨List.mem_map.mpr ⟨x,mem,rfl⟩,by simp⟩
  have good := checked _ (List.mem_map_of_mem (f := input.owners) first)
  cases h : (input.owners x.2.2).creationError <;> simp [h,Option.orElse] at good
  simpa using good

#print axioms materialized_shape

def applications (events : List Event) (tail : List Hit) (tables : Nat → Table ℚ) :=
  (materialized (plan events tail) tables).map application

theorem placement (events : List Event) (tail : List Hit) (tables : Nat → Table ℚ) :
    let trace := Schedule.source tail ((events.map occurrence).map CpuNoisyPublic.resolve)
    applications events tail tables =
      (Schedule.lower 0 trace).2.map fun (b,h) =>
        application (b,CpuNoisyPublic.targets h,tables h.owner) := by
  intro trace
  unfold trace
  rw [Schedule.placement]
  simp [applications,plan,materialized,List.map_map,Function.comp_def,CpuNoisyPublic.ordered]

variable {n : Nat}

-- Remove only the selector wrapper installed by Channel.actions. The
-- ChannelLaw wrapper below reinstalls it after gate and terminal routing.
def leaves (arith : DistributionBranch.Arithmetic) (p : Scalar Native) (ch : Channel.IO n)
    (apps : List (Application ℚ)) (tape : List (Command n)) (gate : GatePort n Native)
    (io : TerminalIO n) (tree : DistributionTrajectory.Tree n ℚ Native)
    (raw : Actions n ℚ Native) :=
  let act := observed .raw32 io (shotBackend arith.backend)
    (attach gate (Channel.actions arith p ch apps tape raw)) tree
  {act with preview := fun site _ v =>
    Channel.weights arith p ch apps site (lookup tape site.op) v}

theorem installed (arith : DistributionBranch.Arithmetic) (p : Scalar Native) (ch : Channel.IO n)
    (apps : List (Application ℚ)) (tape : List (Command n)) (gate : GatePort n Native)
    (io : TerminalIO n) (tree : DistributionTrajectory.Tree n ℚ Native)
    (allocate : Prepare n ℚ Native) :
    DistributionLaw.prepareWith arith Channel.bad Channel.bad
      (install allocate (leaves arith p ch apps tape gate io tree)) =
    install allocate (fun raw => observed .raw32 io (shotBackend arith.backend)
      (attach gate (Channel.actions arith p ch apps tape raw)) tree) := by
  funext be count row ops
  unfold DistributionLaw.prepareWith install
  cases allocate be count row ops <;> rfl

#print axioms placement
#print axioms installed

-- Every stream supplies both the setup word and the controller seed.
-- An unsuccessful workspace has no reached device ports.
set_option linter.defProp false in
def submitted := fun {H : Type} (body : GatePlan.Body)
    (matrix : MetalEntry.Source → TrajectorySpec.Matrix (2^body.n) ℚ)
    (a : MetalEntry.Arithmetic) (op : ShotGate.Ops)
    (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (bits : Nat) (math : Math) (events : List Event) (tail : List Hit)
    (admission : Admission Native) (methods : List NativeCall.Method)
    (scanned : scan (NativeCall.effects h) (fun x => NativeCall.convert m h.n x.2 x.1) []
      (((events.map Event.gate).map (fields bits)).map (stateStep ∘ dispatch math false h.n)) =
        .ok methods)
    (built : DistributionQuri.circuit h m methods = .ok body)
    (abi : GatePlan.ABI) (q : GatePlan.Request body Native) (small : body.n < 64)
    (rn : Rat → Rat) (r : AcceptedBranches.Ports Native) (cast : DistributionArray.Cast)
    (xs : CpuContinuation.Rows) (effects : MixedInput.Checks)
    (arith : DistributionBranch.Arithmetic) (scalar : Scalar Native)
    (f : Kernel Native) (sums : Channel.Sums)
    (cursor shots : Nat) (env : TrajectoryController.Entropy Native)
    (localIO : LocalIO H (2^body.n)) (encode : ℚ → ShotGate.Word) (inverse : ℚ → ℚ)
    (binding : Binding H (2^body.n) arith.backend)
    (src : DistributionFinite.Source) (k : Fin (2^body.n)) (δ : ℚ)
    (nonempty : 0 < src.length) (issued : 0 < shots) (pos : 0 < δ) =>
  let tables := fun key => (admission.owners key).table
  let observe := observe body.n events tail admission
  let apps := applications events tail tables
  let checks := {effects with shape := (fun i =>
    ((plan events tail)[i]?.map fun x =>
      let t := admission.owners x.2.2
      (t.rows,t.cols)).getD (0,0))}
  let input := DistributionArray.mixedState rn r cast xs body.n
  let v := input.toOption.join
  let req := snapshot body.gates matrix v apps
  let tape := commands req apps
  let setup := binding.ports binding.runtime binding.initial
  let frame := (setup.workingAndChannels apps).toOption.getD
    ⟨binding.initial,binding.initial,start req,0⟩
  let ports := fun work => routed body.gates tape binding work localIO encode inverse
  let device := (ports frame).1
  let ch := (ports frame).2.1
  let io := (ports frame).2.2.1
  let allocation : UInt64 → GatePlan.Body → List (Application ℚ) → Prepare (2^body.n) ℚ Native :=
    fun word _ ys _ count row _ =>
      (GpuShotRestore.setup setup (NativeShotRestore.snapshot row) ys count word).map
        fun u => ((ports u).2.2.2,u.live)
  let acquiredFrame : ∀ word u, GpuShotRestore.setup setup
      (NativeShotRestore.snapshot (start req)) apps shots word = .ok u →
      frame = u ∧ allocation word body apps (backend (shotBackend arith.backend)) shots
        (start req) (tape.map code) = .ok ((ports frame).2.2.2,frame.live) := by
    intro word u ready
    have last : setup.workingAndChannels apps = .ok u := by
      simp only [GpuShotRestore.setup,bind,Except.bind] at ready
      repeat' first | exact ready | contradiction | split at ready
    have eq : frame = u := by unfold frame; rw [last]; rfl
    refine ⟨eq,?_⟩
    unfold allocation
    rw [ready,eq]
    rfl
  let reset := next_reset (shotBackend arith.backend) body.gates
    (workspace binding frame body.gates) tape
  let before := fun (_ : NativeCommit.Backend) (_ : Bool) (b : GatePlan.Body) (_ : Nat)
      (_ : Option (V (2^body.n) ℚ)) (_ : List (Application ℚ)) => recheck rn cast xs b
  let pythonPlan := CpuNoisyPublic.preflight observe
  let call := fun stream : Nat → UInt64 => mixedOut body matrix a op device pythonPlan input apps
    checks arith scalar ch io f sums true before (allocation (stream cursor)) stream cursor shots env
  let tree := {terminalTree (n := 2^body.n) f body.n with invalid := .BackendExecutionFailed}
  let gate := dispatchAt body.gates matrix v apps
    (mixedLaunch body a op device (shotBackend arith.backend) ch.cast)
    (fun _ => .BackendExecutionFailed)
  let prepare := fun word => install (fun b count row ops =>
    ((recheck rn cast xs body).bind fun _ =>
      Channel.validate body.n body.gates.length ch.cast sums 0 apps).bind fun _ =>
        allocation word body apps b count row ops)
    (leaves arith scalar ch apps tape gate io tree)
  let converted := MixedInput.prepare input apps checks
  let early : ∀ e, firstRefusal observe ["convert","plan","materialize","construct"] = some e →
      ∀ s, call s = (cursor,.error e) := by
    intro e stop s
    simp only [call,mixedOut,pythonPlan,CpuNoisyPublic.preflight,CpuNoisyPublic.beforeOrder,
      stop,invoke,issued.ne',↓reduceIte,Except.map]
  let refused : pythonPlan = .ok () → ∀ e, converted = .error e → ∀ s, call s = (cursor+1,.error e) := by
    intro ready e stop s
    unfold converted at stop
    simp only [call,mixedOut,ready,stop,invoke,issued.ne',↓reduceIte,Except.map]
  let same : pythonPlan = .ok () → ∀ pair, converted = .ok pair → src.map (fun s => (call s).2) =
      outcomes arith Channel.bad Channel.bad prepare cursor shots env (.ok (req,apps)) src := by
    rintro ready ⟨state,ys⟩ done
    obtain ⟨original,rfl⟩ := MixedInput.original input apps checks state ys done
    have eq : v = state := by unfold v; rw [original]; rfl
    have ok : MixedInput.prepare input apps checks = .ok (v,apps) := eq.symm ▸ done
    apply List.map_congr_left
    intro s _
    have be : backend (shotBackend arith.backend) = DistributionBranch.device arith := by
      unfold DistributionBranch.device
      cases arith.backend <;> rfl
    unfold call mixedOut DistributionLaw.publicCall prepare
    rw [ready,ok,installed,← be]
    rfl
  let law := DistributionFinite.submitted arith Channel.bad Channel.bad prepare cursor shots env
    req apps src k δ nonempty issued pos
  let ideal := DistributionBranches.submitted embed req apps
  let perStream := fun stream : Nat → UInt64 =>
    owned_mixed body matrix a op device h m bits math (events.map Event.gate) methods scanned built
      abi q small rn r cast xs apps checks arith scalar ch io f sums (allocation (stream cursor))
      stream cursor shots env
  let storage := And.intro acquiredFrame (And.intro reset
    (reset_launch arith.backend body.gates tape binding frame localIO encode inverse))
  let surface := fun stream : Nat → UInt64 =>
    public_mixed body matrix a op device pythonPlan input apps checks arith scalar ch io f sums
      true before (allocation (stream cursor)) stream cursor shots env
  let acceptedShape : pythonPlan = .ok () → ∀ x ∈ plan events tail,
      let o := admission.owners x.2.2
      (o.table.ops,o.rows,o.cols) = (o.count,o.dimension,o.dimension) := by
    intro ready
    apply materialized_shape body.n events tail admission
    change observe "materialize" = none
    cases h₁ : observe "convert" <;> cases h₂ : observe "plan" <;>
      cases h₃ : observe "materialize" <;>
      simp [pythonPlan,CpuNoisyPublic.preflight,sourceOuter,firstRefusal,h₁,h₂,h₃] at ready ⊢
  let success := fun ready pair done =>
    And.intro (same ready pair done) (And.intro (ordered req apps) (And.intro ideal law))
  And.intro (placement events tail tables) (And.intro storage (And.intro surface
    (And.intro early (And.intro refused (And.intro perStream (And.intro acceptedShape success))))))

#print axioms submitted

-- CPU owns a different reset, selector and terminal scan. Keep its existing
-- primitive contract explicit, including gate, apply and normalize storage.
section Cpu
open CpuNoisyPublic (Circuit Factory Primitives Precision Setup owner factory trace rowsFor)
open DistributionBranches (advance density)
variable {F E : Type}

def circuit (events : List Event) (tail : List Hit) (arity : Nat → Nat)
    (tables : Nat → Table ℚ) : Circuit Payload ℚ :=
  ⟨events.map occurrence,tail,fun key =>
    (application (0,List.replicate (arity key) 0,tables key)).operators⟩

theorem same_rows (events : List Event) (tail : List Hit) (arity : Nat → Nat)
    (tables : Nat → Table ℚ)
    (shape : ∀ x ∈ plan events tail, x.2.1.length = arity x.2.2) :
    rowsFor (circuit events tail arity tables) = applications events tail tables := by
  change (NoiseAdmission.nativePlacements (plan events tail)
    (circuit events tail arity tables).matrices).map _ = _
  simp only [NoiseAdmission.nativePlacements, NoiseAdmission.sourceForward, ↓reduceIte,
    applications,materialized,List.map_map]
  apply List.map_congr_left
  rintro ⟨b,qs,key⟩ mem
  have len : qs.length = arity key := shape _ mem
  simp [circuit,application,len]

set_option linter.defProp false in
def cpu := fun (events : List Event) (tail : List Hit)
    (admission : Admission E)
    (p : Primitives Payload ℚ F E) (prec : Precision) (setup : Setup Payload ℚ E)
    (input : Factory ℚ) (matrix : Payload → TrajectorySpec.Matrix (2^n) ℚ)
    (cursor shots : Nat)
    (src : DistributionFinite.Source) (k : Fin (2^n)) (δ : ℚ)
    (nonempty : 0 < src.length) (issued : 0 < shots) (pos : 0 < δ) =>
  let tables := fun key => (admission.owners key).table
  let observe := observe n events tail admission
  let arity := fun key => (admission.owners key).arity
  let c := circuit events tail arity tables
  let initial : V (2^n) ℚ := fun i => (owner p prec (2^n) input)[i.val]?.getD (0,0)
  let ops : List (Op (2^n) ℚ) := (trace c).map (Sum.map matrix embed)
  let results := src.map fun s => (factory p prec setup c (2^n) input (.ok shots) observe cursor s).2
  let perStream := fun s => CpuNoisyPublic.publicResult p prec setup c (2^n) input shots cursor
    issued.ne' s observe
  let early := fun e s => CpuNoisyPublic.bypass p prec setup c (2^n) cursor shots input e issued.ne' s observe
  let mass := DistributionFinite.statistics shots ops initial results k δ
    (by simpa [results] using nonempty) issued pos
  let admitted := fun ok => same_rows events tail arity tables
    (fun x mem => (accepted_targets n events tail admission ok x mem).2.1)
  And.intro admitted
    (And.intro (CpuNoisyPublic.operands c) (And.intro early (And.intro perStream
      (And.intro (DistributionBranches.diagonal ops initial) mass))))

#print axioms same_rows
#print axioms cpu
end Cpu
end DistributionRows.NoiseCall
