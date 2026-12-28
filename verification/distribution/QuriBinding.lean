import MixedCall
import StatePublic
import MetalShots
import MidMeasurementSource

namespace DistributionQuri
open DistributionPublic DistributionState DeviceAdmission DistributionCuda.Entry
open SeedOrigin (U64)
noncomputable section
variable {E A B G : Type}

-- E preserves adapter exceptions, including invalid arguments and conversion
-- failures. A completed zero-shot request never constructs a simulator.
def bindRequest (pre : Except E (Option A)) (build : Build) (fm fc : Bool)
    (d : Device) (p : Precision) (send : Device → Precision → A → B) :
    Except (E ⊕ Rejection) (Option B) := do
  match ← pre.mapError Sum.inl with
  | none => return none
  | some payload =>
    let (dev,prec) ← (admitted build fm fc d p).mapError Sum.inr
    return some (send dev prec payload)

theorem selected (pre : Except E (Option A)) (build : Build) (fm fc : Bool)
    (d : Device) (p : Precision) (send : Device → Precision → A → B) :
    bindRequest pre build fm fc d p send =
      match pre with
      | .error e => .error (.inl e)
      | .ok none => .ok none
      | .ok (some x) => match admitted build fm fc d p with
        | .error e => .error (.inr e)
        | .ok _ => .ok (some (send d p x)) := by
  cases pre with
  | error => rfl
  | ok x =>
    cases x with
    | none => rfl
    | some x =>
      unfold bindRequest
      cases h : admitted build fm fc d p with
      | error => rfl
      | ok pair =>
        obtain ⟨dev,prec⟩ := pair
        obtain ⟨rfl,rfl⟩ := admitted_identity _ _ _ _ _ _ _ h
        rfl

-- The cast is the local array conversion at the chosen precision. Both
-- circuit-only and vector inputs use the same fused, readback-enabled call.
def stateArgs (q : Args) (cast : Precision → A → InitialStateHandoff.DecodedInput)
    (p : Precision) (v : Option A) : Args :=
  let dtype := match p with
    | .f32 => InitialStateHandoff.Precision.f32
    | .f64 => InitialStateHandoff.Precision.f64
  {q with mode := .run, initial := .ok (match v with
    | none => .zero
    | some a => .vector dtype (cast p a))}

variable (body : Body) (q : Args) (rn : Rat → Rat)
  (cast : Precision → A → InitialStateHandoff.DecodedInput) (v : Option A)

theorem metal_state (a : MetalEntry.Arithmetic) (last : Option CacheKey) :
    let arg := stateArgs q cast .f32 v
    let out := metal a body rn arg true last
    match enter rn body arg with
    | .error e => out.2 = .error (reject e)
    | .ok none => False
    | .ok (some x) => FromInput body rn arg x ∧
      ∀ src, v = some src → (cast .f32 src).length = 2^body.n ∧
        ∀ i : Fin (2^body.n), (cast .f32 src)[i.val]? =
          some (some (MetalEntry.input ⟨body.n,body.gates,true,x⟩ i)) := by
  intro arg out
  have h := metal_call a body rn arg true last (.inl rfl)
  dsimp only at h
  cases he : enter rn body arg with
  | error e => rw [he] at h; exact congrArg Prod.snd h
  | ok x =>
    rw [he] at h
    cases x with
    | none => exact h
    | some x =>
      refine ⟨h.1,?_⟩
      intro src eq
      exact (h.1.2 .f32 (cast .f32 src) (by simp [arg,stateArgs,eq])).2

theorem cuda_state {C : Type} (a : MetalEntry.Arithmetic) (port : CudaPorts C) :
    let arg := stateArgs q cast .f32 v
    cudaPublic a body rn arg true port =
      match bridge body rn arg with
      | .error e => .error e
      | .ok init => (cudaReady body arg port init).bind (cudaRun a port) := by
  intro arg
  rw [cuda_route]
  cases bridge body rn arg <;> rfl

abbrev Snapshot (G : Type) := Nat × Nat × List (Raw G)
abbrev Shot (G : Type) := Snapshot G × Nat × Option U64

-- Inputs are the results of the existing Python validators, in call order.
def adapt (shots : Except E Nat) (seed : Except E (Option U64))
    (convert : Unit → Except E (Snapshot G)) : Except E (Option (Shot G)) := do
  let n ← shots
  let s ← seed
  if (MidMeasurement.sourceQuriActions n).isEmpty then return none
  return some (← convert (),n,s)

def shotArgs (p : Precision) (x : Shot G) : Input G :=
  ⟨x.1.1,x.1.2.1,x.1.2.2,x.2.1,x.2.2,p⟩

theorem order (shots : Except E Nat) (seed : Except E (Option U64))
    (convert : Unit → Except E (Snapshot G)) :
    adapt shots seed convert =
      match shots with
      | .error e => .error e
      | .ok n => match seed with
        | .error e => .error e
        | .ok s => if n = 0 then .ok none else (convert ()).map (fun c => some (c,n,s)) := by
  cases shots with
  | error => rfl
  | ok n =>
    cases seed with
    | error => rfl
    | ok s =>
      simp only [adapt,bind,Except.bind,pure,Except.pure,(MidMeasurement.source_dispatch n).1]
      by_cases h : n = 0
      · simp [h]
      · simp only [h,↓reduceIte,List.isEmpty_cons,Bool.false_eq_true]
        cases convert () <;> rfl

theorem measurement (p : Precision) (c : Snapshot G) (shots : Nat) (seed : Option U64)
    (ports : Ports G) (io : DistributionMetalShots.Local G) (read : Read) :
    let x := shotArgs p (c,shots,seed)
    (x.n,x.bits,x.gates,x.shots,x.seed,x.precision) = (c.1,c.2.1,c.2.2,shots,seed,p) ∧
    (∀ code, preflight x ports = .ok (.measured code) → code.map erase = c.2.2) ∧
    (∀ e, preflight x ports = .error e → boundary x ports read = .error ((nativeReject e).map expose)) ∧
    (∀ a code, DistributionMetalShots.prepare x ports io = .ok (.issue a code) →
      code.map erase = c.2.2) ∧
    (∀ e, DistributionMetalShots.plan x ports io = .error e →
      DistributionMetalShots.invoke x ports io = .error e) := by
  intro x
  exact ⟨rfl,fun code h => (checked x ports code h).1,
    fun e h => (preflight_origin x ports read e h).1,
    fun a code h => (DistributionMetalShots.issued x ports io a code h).1,
    DistributionMetalShots.plan_first x ports io⟩

-- Instantiate the common constructor with the same converted snapshot.
-- No second choice of precision is available to the initial-state encoder.
theorem state_call (converted : Except E (Body × Option A)) (build : Build)
    (fm fc : Bool) (d : Device) (p : Precision) :
    bindRequest (converted.map some) build fm fc d p
      (fun dev prec x => (dev,prec,x.1,stateArgs q cast prec x.2)) =
    match converted with
    | .error e => .error (.inl e)
    | .ok (c,src) => match admitted build fm fc d p with
      | .error e => .error (.inr e)
      | .ok _ => .ok (some (d,p,c,stateArgs q cast p src)) := by
  rw [selected]
  cases converted with
  | error => rfl
  | ok x => cases x; cases admitted build fm fc d p <;> rfl

theorem shot_call (shots : Except E Nat) (seed : Except E (Option U64))
    (convert : Unit → Except E (Snapshot G)) (build : Build)
    (fm fc : Bool) (d : Device) (p : Precision) :
    bindRequest (adapt shots seed convert) build fm fc d p
      (fun dev prec x => (dev,shotArgs prec x)) =
    match shots with
    | .error e => .error (.inl e)
    | .ok n => match seed with
      | .error e => .error (.inl e)
      | .ok s =>
        if n = 0 then .ok none else match convert () with
        | .error e => .error (.inl e)
        | .ok c => match admitted build fm fc d p with
          | .error e => .error (.inr e)
          | .ok _ => .ok (some (d,shotArgs p (c,n,s))) := by
  rw [selected,order]
  cases shots with
  | error => rfl
  | ok n =>
    cases seed with
    | error => rfl
    | ok s =>
      by_cases h : n = 0
      · simp [h]
      · simp only [h,↓reduceIte]
        cases convert () <;> cases admitted build fm fc d p <;> rfl

theorem split_input (init : Initial)
    (passed : bridge body rn (stateArgs q cast .f32 v) = .ok init) :
    let arg := stateArgs q cast .f32 v
    arg.initial = .ok init ∧ DistributionPublic.split rn arg body.n init = .ok () := by
  intro arg
  change bridge body rn arg = .ok init at passed
  cases hc : arg.circuit with
  | error => simp [bridge,hc,Except.mapError,bind,Except.bind] at passed
  | ok =>
    cases hi : arg.initial with
    | error => simp [bridge,hc,hi,Except.mapError,bind,Except.bind] at passed
    | ok src =>
      cases hs : DistributionPublic.split rn arg body.n src <;>
        simp [bridge,hc,hi,hs,Except.mapError,bind,Except.bind,pure,Except.pure] at passed
      subst init
      exact ⟨rfl,hs⟩

#print axioms split_input

-- A CUDA success must have passed split on the very same converted array.
theorem cuda_input {C : Type} (port : CudaPorts C) (init : Initial) (c : MetalEntry.Circuit)
    (passed : bridge body rn (stateArgs q cast .f32 v) = .ok init)
    (ready : cudaReady body (stateArgs q cast .f32 v) port init = .ok c) :
    let arg := stateArgs q cast .f32 v
    arg.initial = .ok init ∧ DistributionPublic.split rn arg body.n init = .ok () ∧
    ∃ x, DistributionPublic.start body.n init = .ok x ∧ c = currentCircuit body arg x ∧
      (StateAdmission.planes c).1.length = 2^body.n ∧
      (StateAdmission.planes c).2.length = 2^body.n := by
  have split := split_input body q rn cast v init passed
  exact ⟨split.1,split.2,cuda_current body _ port init c ready⟩

#print axioms cuda_input
-- Normalized direct calls. Identity emits no entry. PyO3 conversion, including
-- extracting the two ordered usize lists, precedes NativeCall.convert.
open GateCache.BuilderLifecycle
open MetalEntry (Source)
open GpuShotDescriptor (Descriptor)

abbrev Method := NativeCall.Method ⊕ Descriptor

def candidate (m : NativeCall.MatrixChecks) (n : Nat) : Method × Nat → MixedCall.Op
  | (.inl g,i) => .inl (NativeCall.convert m n i g)
  | (.inr d,_) => .inr d

def packed : Raw Source → MixedCall.Op
  | .inl g => .inl (.ok g)
  | .inr d => .inr d

def unpack : MixedCall.Op → Except MixedCall.Failure (Raw Source)
  | .inl g => (g.mapError MixedCall.Failure.native).map Sum.inl
  | .inr d => .ok (.inr d)

-- QURI checks all measurement pairs before constructing the builder. The
-- native width check is later and must not outrank a malformed pair.
def descriptorOK (n bits : Nat) : Method → Bool
  | .inl _ => true
  | .inr (qs,cs) => decide (qs ≠ [] ∧ qs.length = cs.length ∧ qs.Nodup ∧ cs.Nodup ∧
      (∀ q ∈ qs, q < n) ∧ ∀ c ∈ cs, c < bits)

inductive Conversion where
  | descriptor | builder (e : MixedCall.Failure)

def concrete (h : MixedCall.Host) (ops : List MixedCall.Op) :=
  (checkAll (MixedCall.effects h) [] ops).bind fun _ =>
    GateCache.BuilderLifecycle.build h.prepare (MixedCall.copy h) ops

-- Specialize the fixed-entry lemma without introducing a parameter binding
-- or counting measurements separately from gate positions.
theorem fixed (h : MixedCall.Host) (ops : List MixedCall.Op) :
    concrete h ops = MixedCall.run h 0 [] (ops.map Template.fixed) := by
  rw [MixedCall.ordered]
  have same : MixedCall.materialize [] (ops.map Template.fixed) = ops := by
    simp [MixedCall.materialize, List.map_map, Function.comp_def, instantiate]
  rw [same]
  rfl

def convertShot (h : MixedCall.Host) (m : NativeCall.MatrixChecks) (xs : List Method) :
    Except Conversion (Snapshot Source) := do
  if !xs.all (descriptorOK h.base.n h.bits) then throw .descriptor
  let ops ← (concrete h (xs.zipIdx.map (candidate m h.base.n))).mapError Conversion.builder
  let raw ← (ops.mapM unpack).mapError Conversion.builder
  return (h.base.n,h.bits,raw)

private theorem restored (ops : List MixedCall.Op) (raw : List (Raw Source))
    (ok : ops.mapM unpack = .ok raw) : raw.map packed = ops := by
  induction ops generalizing raw with
  | nil => cases ok; rfl
  | cons op ops ih =>
    rw [List.mapM_cons] at ok
    cases one : unpack op <;> rw [one] at ok
    · contradiction
    rename_i g
    have same : packed g = op := by
      cases op with
      | inr d => cases one; rfl
      | inl x => cases x <;> cases one; rfl
    cases tail : ops.mapM unpack <;> rw [tail] at ok
    · contradiction
    cases ok
    rw [List.map_cons, same, ih _ tail]

theorem snapshot (h : MixedCall.Host) (m : NativeCall.MatrixChecks) (xs : List Method)
    (s : Snapshot Source) (ok : convertShot h m xs = .ok s) :
    s.1 = h.base.n ∧ s.2.1 = h.bits ∧ s.2.2.map packed = xs.zipIdx.map (candidate m h.base.n) := by
  unfold convertShot at ok
  split at ok <;> try contradiction
  rw [fixed] at ok
  simp only [Except.mapError, Bind.bind, Except.bind, Pure.pure, Except.pure] at ok
  split at ok <;> try contradiction
  rename_i ops built
  split at ok <;> try contradiction
  rename_i raw decoded
  cases ok
  split at built <;> cases built
  split at decoded <;> cases decoded
  rename_i built _ decoded
  have eq := (MixedCall.snapshot h 0 [] _ ops built).2.1
  simp [MixedCall.materialize, List.map_map, Function.comp_def, instantiate] at eq
  exact ⟨rfl,rfl,(restored _ _ decoded).trans eq⟩

theorem issued (h : MixedCall.Host) (m : NativeCall.MatrixChecks) (xs : List Method)
    (build : Build) (fm fc : Bool) (d : Device) (p : Precision) (n : Nat) (s : Option U64)
    (x : Input Source) (ports : Ports Source) (io : DistributionMetalShots.Local Source)
    (read : Read)
    (sent : bindRequest (adapt (.ok n) (.ok s) (fun _ => convertShot h m xs)) build fm fc d p
      (fun dev prec payload => (dev,shotArgs prec payload)) = .ok (some (d,x))) :
    (x.n,x.bits,x.shots,x.seed,x.precision) = (h.base.n,h.bits,n,s,p) ∧
    x.gates.map packed = xs.zipIdx.map (candidate m h.base.n) ∧
    (∀ code, preflight x ports = .ok (.measured code) →
      (code.map erase).map packed = xs.zipIdx.map (candidate m h.base.n)) ∧
    (∀ a code, DistributionMetalShots.prepare x ports io = .ok (.issue a code) →
      (code.map erase).map packed = xs.zipIdx.map (candidate m h.base.n)) ∧
    (∀ e, preflight x ports = .error e → boundary x ports read = .error ((nativeReject e).map expose)) := by
  rw [shot_call] at sent
  dsimp only at sent
  by_cases empty : n = 0
  · simp [empty] at sent
  rw [ite_eq_right empty] at sent
  cases conv : convertShot h m xs <;> simp only [conv] at sent
  · contradiction
  rename_i snap
  cases adm : admitted build fm fc d p <;> simp only [adm] at sent <;> try contradiction
  cases sent
  obtain ⟨width,bits,gates⟩ := snapshot h m xs snap conv
  obtain ⟨_,cuda,reject,metal,_⟩ := measurement p snap n s ports io read
  refine ⟨by simp [shotArgs,width,bits],gates,?_,?_,reject⟩
  · intro code ok; rw [cuda code ok]; exact gates
  · intro a code ok; rw [metal a code ok]; exact gates

#print axioms fixed
#print axioms snapshot
#print axioms issued

theorem at_index (n : Nat) (m : NativeCall.MatrixChecks) (xs : List Method) (raw : List (Raw Source))
    (same : raw.map packed = xs.zipIdx.map (candidate m n)) (i : Nat) :
    match xs[i]? with
    | none => raw[i]? = none
    | some (.inr d) => raw[i]? = some (.inr d)
    | some (.inl g) => ∃ src, NativeCall.convert m n i g = .ok src ∧ raw[i]? = some (.inl src) := by
  have item := congrArg (fun l => l[i]?) same
  simp only [List.getElem?_map,List.getElem?_zipIdx,Nat.zero_add] at item
  cases a : xs[i]? with
  | none => simp [a] at item; exact List.getElem?_eq_none item
  | some x =>
    cases x <;> cases b : raw[i]? with
    | none => simp [a,b] at item
    | some y => cases y <;> simp [a,b,candidate,packed] at item; simp_all

-- This is a builder failure, not a device admission or a late preflight fault.
theorem first_measure (h : MixedCall.Host) (m : NativeCall.MatrixChecks)
    (front tail : List Method) (d : Descriptor) (e : MixedCall.Failure)
    (prior : checkAll (MixedCall.effects h) [] (front.zipIdx.map (candidate m h.base.n)) = .ok ())
    (bad : MixedCall.measure h.base.n h.bits d = .error e) :
    concrete h ((front ++ .inr d :: tail).zipIdx.map (candidate m h.base.n)) = .error e := by
  rw [fixed,List.zipIdx_append,List.zipIdx_cons,List.map_append,List.map_append,List.map_cons,List.map_cons]
  apply MixedCall.first_measurement_error
  · rfl
  · simpa [MixedCall.materialize,List.map_map,Function.comp_def,instantiate] using prior
  · exact bad

-- Every accepted dense gate uses the stored row-major pair at this append.
theorem dense_at (h : MixedCall.Host) (m : NativeCall.MatrixChecks)
    (xs : List Method) (s : Snapshot Source) (ok : convertShot h m xs = .ok s)
    (i : Nat) (c w : Bool) (qs : List Nat) (cells : List (Rat × Rat))
    (here : xs[i]? = some (.inl (.dense c w qs cells))) :
    NativeCall.validMatrix m (2^qs.length) (NativeCall.planes w cells) = true ∧
    (∀ j : Fin cells.length, (NativeCall.planes w cells).atCell j = cells[j]) ∧
    ∃ nd live, s.2.2[i]? = some (.inl (.unitary qs nd live (NativeCall.planes w cells))) := by
  have atGate := at_index h.base.n m xs s.2.2 (snapshot h m xs s ok).2.2 i
  rw [here] at atGate
  obtain ⟨g,converted,stored⟩ := atGate
  obtain ⟨valid,nd,live,rfl⟩ := NativeCall.dense_checked _ _ _ _ _ _ _ _ converted
  exact ⟨valid,NativeCall.cell w cells,nd,live,stored⟩

#print axioms dense_at

-- The source array goes through the input cast once. The reusable-output
-- branch is not part of the builder or the state passed to the simulator.
def stateBody (b : GatePlan.Body) : Body := ⟨b.n,b.gates⟩

def circuit (h : NativeCall.Host) (m : NativeCall.MatrixChecks) (xs : List NativeCall.Method) :=
  NativeCall.native h 0 [] (NativeCall.concrete m h.n xs)

theorem state_origin (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (xs : List NativeCall.Method) (b : GatePlan.Body) (ok : circuit h m xs = .ok b)
    (a : MetalEntry.Arithmetic) (abi : GatePlan.ABI) (plan : GatePlan.Request b E)
    (last : Option CacheKey) :
    let current := stateBody b
    let arg := stateArgs q cast .f32 v
    current.n = h.n ∧ xs.zipIdx.map (fun x => NativeCall.convert m h.n x.2 x.1) = current.gates.map Except.ok ∧
      (∀ x, enter rn current arg = .ok (some x) →
        FromInput current rn arg x ∧ ∀ src, v = some src →
          ∀ i : Fin (2^current.n), (cast .f32 src)[i.val]? =
            some (some (MetalEntry.input ⟨current.n,current.gates,true,x⟩ i))) ∧
      (∀ e, enter rn current arg = .error e →
        (metal a current rn arg true last).2 = .error (reject e)) := by
  obtain ⟨width,order,_⟩ := NativeCall.accepted h 0 [] _ b ok a abi plan
  rw [NativeCall.concrete_order] at order
  intro current arg
  have law := metal_state current q rn cast v a last
  change (match enter rn current arg with
    | .error e => _
    | .ok none => _
    | .ok (some x) => _) at law
  refine ⟨width,order,?_,?_⟩
  · intro x ready
    rw [ready] at law
    exact ⟨law.1,fun src eq => (law.2 src eq).2⟩
  · intro e refused
    rw [refused] at law
    exact law

theorem state_first (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (xs : List NativeCall.Method) (build : Build) (fm fc : Bool) (d : Device) (p : Precision) :
    bindRequest (((circuit h m xs).map fun b => (stateBody b,v)).map some) build fm fc d p
      (fun dev prec x => (dev,prec,x.1,stateArgs q cast prec x.2)) =
    match circuit h m xs with
    | .error e => .error (.inl e)
    | .ok b => match admitted build fm fc d p with
      | .error e => .error (.inr e)
      | .ok _ => .ok (some (d,p,stateBody b,stateArgs q cast p v)) := by
  rw [state_call]
  cases circuit h m xs <;> rfl

#print axioms state_first
theorem gate_refusal (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (front tail : List NativeCall.Method) (g : NativeCall.Method) (e : NativeCall.Error)
    (prior : checkAll (NativeCall.effects h) [] (front.zipIdx.map (fun x => NativeCall.convert m h.n x.2 x.1)) = .ok ())
    (bad : admit (NativeCall.effects h) (NativeCall.convert m h.n front.length g)
      (front.zipIdx.map (fun x => NativeCall.convert m h.n x.2 x.1)) = .error e)
    (build : Build) (fm fc : Bool) (d : Device) (p : Precision) :
    let xs := front ++ g :: tail
    bindRequest (((circuit h m xs).map fun b => (stateBody b,v)).map some) build fm fc d p
      (fun dev prec x => (dev,prec,x.1,stateArgs q cast prec x.2)) = .error (.inl e) := by
  intro xs
  have failed : circuit h m xs = .error e :=
    NativeCall.first_rejection h 0 [] _ _ ((tail.zipIdx (front.length+1)).map (fun x => NativeCall.convert m h.n x.2 x.1)) _ e rfl
      (by rw [NativeCall.concrete_order,List.zipIdx_append,List.zipIdx_cons,Nat.zero_add,List.map_append,List.map_cons]) prior bad
  rw [state_first,failed]

-- The imaginary plane is requested only after the real allocation succeeded.
theorem dense_reserve_first (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (front tail : List NativeCall.Method) (w : Bool) (qs : List Nat) (xs : List (Rat × Rat))
    (prior : checkAll (NativeCall.effects h) []
      (front.zipIdx.map (fun x => NativeCall.convert m h.n x.2 x.1)) = .ok ())
    (build : Build) (fm fc : Bool) (d : Device) (p : Precision) :
    let bytes := xs.length * (if w then 8 else 4)
    let methods := front ++ .dense true w qs xs :: tail
    bytes < 2^64 → m.reserve front.length false bytes = true →
    m.reserve front.length true bytes = false →
    bindRequest (((circuit h m methods).map fun b => (stateBody b,v)).map some) build fm fc d p
      (fun dev prec x => (dev,prec,x.1,stateArgs q cast prec x.2)) =
        .error (.inl (.allocation bytes)) := by
  intro bytes methods fit real imag
  unfold bytes at fit real imag
  apply gate_refusal q cast v h m front tail (.dense true w qs xs) _ prior
  simp only [NativeCall.convert, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
    Nat.not_le_of_gt fit, real, imag, Bool.not_false]
  rfl

#print axioms dense_reserve_first

theorem descriptor_first (h : MixedCall.Host) (m : NativeCall.MatrixChecks)
    (xs : List Method) (malformed : xs.all (descriptorOK h.base.n h.bits) = false)
    (build : Build) (fm fc : Bool) (d : Device) (p : Precision)
    (n : Nat) (positive : 0 < n) (s : Option U64) :
    bindRequest (adapt (.ok n) (.ok s) (fun _ => convertShot h m xs)) build fm fc d p
      (fun dev prec payload => (dev,shotArgs prec payload)) = .error (.inl .descriptor) := by
  rw [shot_call]
  simp [convertShot, malformed, Nat.ne_of_gt positive, Bind.bind, Except.bind]
  rfl

#print axioms gate_refusal
#print axioms descriptor_first
#print axioms state_origin
#print axioms first_measure
#print axioms at_index
#print axioms state_call
#print axioms shot_call
#print axioms selected
#print axioms metal_state
#print axioms cuda_state
#print axioms order
#print axioms measurement
end
end DistributionQuri
