import PublicCpuTrace
import OwnerSequence
import PreparedJoin
import TypedShots

namespace DistributionOwners
open DistributionStateOwner DistributionImage.Entry DistributionQuri.Dispatch
open PreparedHandoffSource DistributionOwner PublicPairs
noncomputable section

-- The interpreter supplies a stable identity for each live Python object.
-- The circuit, its state vector and the key are read from that one object.
structure StateObject where
  identity : Nat
  gates : List DistributionQuri.Dispatch.Payload
  vector : Option CpuContinuation.Rows

variable {T : Type} (obj : StateObject) (bits : Nat) (math : Math) (h : NativeCall.Host)
    (m : NativeCall.MatrixChecks) (features : DeviceAdmission.Build) (fm fc : Bool)
    (a : MetalEntry.Arithmetic) (abi : GatePlan.ABI)
    (ports : (b : GatePlan.Body) → GatePlan.Request b DistributionCuda.Entry.Native)
    (d : Backend) (fusion : Bool) (old : Previous) (args : DistributionPublic.Args)
    (cast : DistributionArray.Cast) (rn : Rat → Rat) (s : DistributionMetalBorrow.Storage)
    (rt : MetalEntry.Runtime) (names : Names) (port : DistributionState.CudaPorts T)
    (image : GatePlan.Image → Nat) (bad : Failure)

abbrev PreparationError := (Fault ⊕ NativeCall.Error) ⊕ DeviceAdmission.Rejection ⊕ DistributionState.Failure

def prepareObject : Except PreparationError Pending := do
  let b ← (convert bits math h m obj.gates).mapError Sum.inl
  let _ ← (DeviceAdmission.admitted features fm fc (deviceOf d) .f32).mapError (Sum.inr ∘ Sum.inl)
  let result := match obj.vector with
    | some xs => prepareCall a abi b (ports b) d fusion old args cast rn xs s rt names port image
    | none => simpleCall a abi b (ports b) d fusion old args rn s rt names port image none
  result.2.mapError (Sum.inr ∘ Sum.inr)

-- The ownership protocol observes only the identity of the primary exception.
-- Keep the typed result separately, including the first failed stage.
theorem prepare_order :
    prepareObject obj bits math h m features fm fc a abi ports d fusion old args cast rn s rt names port image =
    match convert bits math h m obj.gates with
    | .error e => .error (.inl e)
    | .ok b => match DeviceAdmission.admitted features fm fc (deviceOf d) .f32 with
      | .error e => .error (.inr (.inl e))
      | .ok _ => match obj.vector with
        | some xs => (prepareCall a abi b (ports b) d fusion old args cast rn xs s rt names port image).2.mapError
            (Sum.inr ∘ Sum.inr)
        | none => (simpleCall a abi b (ports b) d fusion old args rn s rt names port image none).2.mapError
            (Sum.inr ∘ Sum.inr) := by
  unfold prepareObject
  cases convert bits math h m obj.gates <;> cases DeviceAdmission.admitted features fm fc (deviceOf d) .f32 <;>
    cases obj.vector <;> rfl

theorem gained (route : Route) (q : Request) (g : Nat) (saved : Saved)
    (ok : create route q g = .ok saved) :
    saved.key = q.key ∧ saved.generation = g ∧
      q.raw q.key = .ok (.ok saved.state) := by
  unfold create at ok
  cases raw : q.raw q.key <;> rw [raw] at ok
  · contradiction
  rename_i built
  cases built <;> try contradiction
  simp only [Except.mapError,Bind.bind,Except.bind] at ok
  repeat first | split at ok | contradiction
  cases ok; exact ⟨rfl,rfl,rfl⟩

-- A live identity indexes one immutable snapshot throughout the history.
structure Estimate where
  key : Nat
  request : Request
  terms : Terms

variable (read : Memory) (objects : Nat → List DistributionQuri.Dispatch.Payload × Option CpuContinuation.Rows)

def snapshotAt (key : Nat) : StateObject := ⟨key,(objects key).1,(objects key).2⟩

def requestAt (x : Estimate) :=
  let state := snapshotAt objects x.key
  gpu d {x.request with key := state.identity}
    (fun _ => (prepareObject state bits math h m features fm fc a abi ports d fusion old args
      cast rn s rt names port image).mapError (fun _ => bad)) h.n read x.terms

def Origin (r : Route) (calls : List Request) (saved : Saved) : Prop :=
  ∃ q ∈ calls, ∃ fresh, create r q saved.generation = .ok fresh ∧
    saved = charge fresh saved.state.counts

theorem history (r : Route) (calls : List Request) (g : Nat) (cache : Option Saved)
    (valid : ∀ z, cache = some z → Origin r calls z) (xs : List Request)
    (included : ∀ q ∈ xs, q ∈ calls) :
    ∀ z, (series (spec r) g cache xs).1 = some z → Origin r calls z := by
  induction xs generalizing g cache with
  | nil => exact valid
  | cons q xs ih =>
    rw [series]
    refine ih _ _ ?_ (fun y hy => included y (List.mem_cons_of_mem _ hy))
    intro z kept
    unfold spec at kept
    split at kept
    · exact valid z kept
    split at kept
    · contradiction
    rename_i fresh selected
    have source : Origin r calls fresh := by
      have new : create r q g = .ok fresh → Origin r calls fresh := by
        intro this
        have gen := (gained r q g fresh this).2.1
        exact ⟨q,included q (by simp),fresh,by rw [gen]; exact this,rfl⟩
      cases cache with
      | none => exact new selected
      | some prev =>
        simp only [selectedFor] at selected
        split at selected
        · cases selected
          -- Reuse retains the original registration.
          exact valid _ rfl
        split at selected <;> first | contradiction | exact new selected
    dsimp only [expected] at kept
    split at kept <;> try contradiction
    cases kept
    obtain ⟨p,mem,y,created,eq⟩ := source
    exact ⟨p,mem,y,created,by rw [eq]; rfl⟩

private theorem estimates (r : Route) (xs : List Request) (g : Nat) (cache : Option Saved) :
    (series (perform r) g (.live cache) (xs.map Command.estimate)).1 =
      .live (series (spec r) g cache xs).1 := by
  induction xs generalizing g cache with
  | nil => rfl
  | cons q xs ih => simp only [List.map_cons,series,perform,single,ih]

theorem object_history (prior rest : List Estimate) (x : Estimate)
    (legal : ∀ w ∈ (ObservableRoutes.converted x.terms).route.requestedWords,
      PreparedGpuAction.admitted w) :
    let req := requestAt bits math h m features fm fc a abi ports d fusion old args cast rn s rt
      names port image bad read objects
    let r := PublicPairs.route d
    let before := (prior.map req).map Command.estimate
    let after := (rest.map req).map Command.estimate
    let cmds := before ++ .estimate (req x) :: after
    let pending := fun _ : Nat => (prepareObject (snapshotAt objects x.key) bits math h m
      features fm fc a abi ports d fusion old args cast rn s rt names port image).mapError (fun _ => bad)
    At d {x.request with key := x.key} pending h.n read x.terms before after ∧
    series (perform r) 0 (.live none) cmds = series (contractFor r) 0 (.live none) cmds ∧
    ∀ saved, (series (perform r) 0 (.live none) before).1 = .live (some saved) →
      saved.key = x.key → ∃ y ∈ prior, y.key = x.key ∧ ∃ fresh,
        create r (req y) saved.generation = .ok fresh ∧
        (gpu d {y.request with key := x.key} pending h.n read y.terms).raw x.key =
          .ok (.ok fresh.state) ∧
        saved = charge fresh saved.state.counts ∧ retained saved read = retained fresh read := by
  intro req r before after cmds pending
  refine ⟨at_request _ _ _ _ _ _ _ _ legal,lifetime r cmds,?_⟩
  intro saved kept same
  unfold before at kept
  rw [estimates] at kept
  obtain ⟨q,mem,fresh,created,charged⟩ := history r (prior.map req) 0 none
    (by simp) _ (fun _ h => h) saved (Life.live.inj kept)
  obtain ⟨y,hy,rfl⟩ := List.mem_map.mp mem
  obtain ⟨key,_,raw⟩ := gained r (req y) _ fresh created
  have eq : y.key = x.key := key.symm.trans (by rw [← same,charged]; rfl)
  exact ⟨y,hy,eq,fresh,created,by unfold pending; rw [← eq]; exact raw,charged,by rw [charged]; rfl⟩

#print axioms object_history

theorem object_call (q : Request) (read : Memory) (terms : Terms) (prior rest : List Command)
    (legal : ∀ w ∈ (ObservableRoutes.converted terms).route.requestedWords,
      PreparedGpuAction.admitted w) :
    let pending := fun _ : Nat => (prepareObject obj bits math h m features fm fc a abi ports d
      fusion old args cast rn s rt names port image).mapError (fun _ => bad)
    let input := {q with key := obj.identity}
    let call := gpu d input pending h.n read terms
    let r := PublicPairs.route d
    let cmds := prior ++ .estimate call :: rest
    (∀ before after, series (step r) 0 none (before ++ call :: after) =
      series (spec r) 0 none (before ++ call :: after)) ∧
    At d input pending h.n read terms prior rest ∧
    series (perform r) 0 (.live none) cmds = series (contractFor r) 0 (.live none) cmds ∧
    choose r call prior.length none = create r call prior.length ∧
    (∀ saved, create r call prior.length = .ok saved →
      saved.key = obj.identity ∧ saved.generation = prior.length ∧
      call.raw obj.identity = .ok (.ok saved.state)) ∧
    ∀ saved : Saved, choose r call prior.length (some saved) =
      if saved.key = obj.identity then .ok saved else
        match (release r call saved).reply with
        | .error e => .error e
        | .ok () => create r call prior.length := by
  intro pending input call r cmds
  refine ⟨fun _ _ => sequence r _,at_request d input pending h.n read terms prior rest legal,
    lifetime r cmds,selection r call prior.length none,gained r call prior.length,?_⟩
  intro saved
  rw [selection]
  rfl
#print axioms prepare_order
#print axioms object_call
end
end DistributionOwners

namespace DistributionIssued.Typed
open DistributionQuri DistributionQuri.Dispatch DistributionCuda.Entry DeviceAdmission
noncomputable section

abbrev AdapterError := (Attribute ⊕ Fault ⊕ MixedCall.Failure) ⊕ Conversion

structure Runtime where
  ports : Ports MetalEntry.Source
  rig : Rig
  boot : Boot
  tables : Tables.ABI
  old : HostSnapshot.Slot Bool Unit
  localIO : DistributionMetalShots.Local MetalEntry.Source
  align : Nat
  capacity : Nat
  metal : DistributionFault.Metal
  cuda : MixedSeed.Request → Nat → DistributionFault.Cuda

def nativeCall (rt : Runtime) (d : PublicPairs.Backend) (q : Input MetalEntry.Source) :=
  match d with
  | .metal => metalResult q rt.ports rt.rig rt.boot rt.tables rt.old rt.localIO rt.align rt.capacity rt.metal
  | .cuda => cudaResult q rt.ports rt.rig rt.boot rt.cuda

def measured (rt : Runtime) (d : PublicPairs.Backend) (build : Build) (fm fc : Bool)
    (bits : Nat) (math : Math) (h : MixedCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Incoming) (count : Except AdapterError Nat) (seed : Except AdapterError (Option SeedOrigin.U64)) :=
  let pre := adapt count seed (converted bits math h m raw)
  let arg := bindRequest pre build fm fc (DistributionStateOwner.deviceOf d) .f32
    (fun _ p x => shotArgs p x)
  arg.map fun xs => xs.map (nativeCall rt d)

theorem priority (rt : Runtime) (d : PublicPairs.Backend) (build : Build) (fm fc : Bool)
    (bits : Nat) (math : Math) (h : MixedCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List Incoming) (count : Except AdapterError Nat) (seed : Except AdapterError (Option SeedOrigin.U64)) :
    measured rt d build fm fc bits math h m raw count seed =
      match count with
      | .error e => .error (.inl e)
      | .ok n => match seed with
        | .error e => .error (.inl e)
        | .ok s => if n = 0 then .ok none else
          match converted bits math h m raw () with
          | .error e => .error (.inl e)
          | .ok snap => match admitted build fm fc (DistributionStateOwner.deviceOf d) .f32 with
            | .error e => .error (.inr e)
            | .ok _ => .ok (some (nativeCall rt d (shotArgs .f32 (snap,n,s)))) := by
  unfold measured
  dsimp only
  rw [selected,DistributionQuri.order]
  cases count <;> cases seed <;> try rfl
  rename_i n s
  by_cases zero : n = 0
  · simp [zero]; rfl
  simp only [zero,↓reduceIte]
  cases converted bits math h m raw () <;> cases admitted build fm fc (DistributionStateOwner.deviceOf d) .f32 <;> rfl

#print axioms priority

-- Specialize the typed publication proofs to the exact converted snapshot.
variable (rt : Runtime) (build : Build) (fm fc : Bool) (bits : Nat) (math : Math)
    (h : MixedCall.Host) (m : NativeCall.MatrixChecks) (raw : List Incoming)
    (n : Nat) (seed : Option SeedOrigin.U64)
    (snap : Snapshot MetalEntry.Source)

theorem sent (d : PublicPairs.Backend) (positive : n ≠ 0)
    (ok : converted bits math h m raw () = .ok snap)
    (ready : admitted build fm fc (DistributionStateOwner.deviceOf d) .f32 =
      .ok (DistributionStateOwner.deviceOf d,.f32)) :
    measured rt d build fm fc bits math h m raw (.ok n) (.ok seed) =
      let q := shotArgs .f32 (snap,n,seed)
      .ok (some (match d with
        | .metal => metalResult q rt.ports rt.rig rt.boot rt.tables rt.old rt.localIO
            rt.align rt.capacity rt.metal
        | .cuda => cudaResult q rt.ports rt.rig rt.boot rt.cuda)) := by
  rw [priority]
  cases d <;> simp only [positive,↓reduceIte,ok,ready,nativeCall]

set_option linter.defProp false in
def metal_call (positive : n ≠ 0) (ok : converted bits math h m raw () = .ok snap)
    (ready : admitted build fm fc .metal .f32 = .ok (.metal,.f32)) :=
  And.intro (sent rt build fm fc bits math h m raw n seed snap .metal positive ok ready)
    (metal_public (shotArgs .f32 (snap,n,seed)) rt.ports rt.rig rt.boot rt.tables rt.old
      rt.localIO rt.align rt.capacity rt.metal)

set_option linter.defProp false in
def cuda_call (positive : n ≠ 0) (ok : converted bits math h m raw () = .ok snap)
    (ready : admitted build fm fc .cuda .f32 = .ok (.cuda,.f32)) :=
  And.intro (sent rt build fm fc bits math h m raw n seed snap .cuda positive ok ready)
    (cuda_public (shotArgs .f32 (snap,n,seed)) rt.ports rt.rig rt.boot rt.cuda)

#print axioms metal_call
#print axioms cuda_call

open DistributionCpuShots GpuShotPublication
variable {A : Type}

def command : Raw MetalEntry.Source → Command MetalEntry.Source
  | .inl g => .gate g
  | .inr pair => .measure pair.1 pair.2

def surface : Refusal → ErrorView
  | .overflow => ⟨"invalid_input","invalid",none,none⟩
  | .runtime e => publicError e

-- The two checked dimensions precede both resource estimates and RNG setup.
def cpuReady (q : Input MetalEntry.Source) (resources : Resources) : Except Refusal Unit :=
  if q.n ≥ 64 ∨ q.bits + 63 ≥ 2^64 then .error .overflow else
  let scratch := q.gates.foldl (fun size g => match g with
    | .inl _ => size
    | .inr pair => max size (2^pair.1.length)) 0
  if scratch * 8 ≥ 2^64 then .error .overflow else
  reserve (q.precision == .f64) q.n scratch ((q.bits+63)/64) resources

def cpuResult (ops : Ops MetalEntry.Source A Refusal) (resources : Resources)
    (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : Cursor)
    (q : Input MetalEntry.Source) :=
  let ready := cpuReady q resources
  let rng := (SeedOrigin.initialize_rng q.seed clock pid nonce).1.mapError
    (fun _ => Refusal.runtime .backend)
  publish surface (execute ops (q.gates.map command) ready rng q.shots)

-- A failed selection, collapse, write or sparse commit discards all earlier rows.
theorem cpu_stop (ops : Ops MetalEntry.Source A Refusal) (q : Input MetalEntry.Source)
    (resources : Resources) (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce cursor final : Cursor)
    (ready : cpuReady q resources = .ok ())
    (seeded : (SeedOrigin.initialize_rng q.seed clock pid nonce).1 = .ok cursor)
    (keys : List Key) (later : Nat) (size : q.shots = keys.length + (later+1))
    (done : Complete ops (q.gates.map command) [] cursor keys final) (e : Refusal)
    (failed : ∃ tail key, next ops (q.gates.map command) final = .error e ∨
      next ops (q.gates.map command) final = .ok (key,tail) ∧
        ops.commit (keys.foldl (fun acc k => ShotHistogram.record k acc) []) key = .error e) :
    cpuResult ops resources clock pid nonce q = .error (surface e) := by
  have failure := first_failure_after_prefix done later e failed
  rw [Nat.add_succ] at size failure
  simp only [cpuResult,size,DistributionCpuShots.execute,ready,seeded,Except.mapError,
    Except.bind,failure,DistributionCpuShots.publish]

#print axioms cpu_stop

variable (p : Precision) (ops : Ops MetalEntry.Source A Refusal) (resources : Resources)
    (clock : Option (BitVec 128)) (pid : BitVec 32) (nonce : Cursor)
    (count : Except AdapterError Nat) (supplied : Except AdapterError (Option Cursor))

def cpuMeasured :=
  (adapt count supplied (converted bits math h m raw)).map fun args =>
    args.map fun x => cpuResult ops resources clock pid nonce (shotArgs p x)

theorem cpu_order :
    cpuMeasured bits math h m raw p ops resources clock pid nonce count supplied =
    match count with
    | .error e => .error e
    | .ok shots => match supplied with
      | .error e => .error e
      | .ok rng => if shots = 0 then .ok none else
        match converted bits math h m raw () with
        | .error e => .error e
        | .ok x =>
          let code := x.2.2.map (Sum.elim Command.gate (fun pair => Command.measure pair.1 pair.2))
          .ok (some (match cpuReady (shotArgs p (x,shots,rng)) resources with
            | .error e => .error (surface e)
            | .ok () => match (SeedOrigin.initialize_rng rng clock pid nonce).1 with
              | .error _ => .error (publicError .backend)
              | .ok cursor => match run ops code shots [] cursor with
                | .error e => .error (surface e)
                | .ok rows => .ok ((rows.map abiRow).map encodeRow))) := by
  unfold cpuMeasured
  rw [DistributionQuri.order]
  cases count <;> cases supplied <;> try rfl
  rename_i shots rng
  cases shots with
  | zero => rfl
  | succ k =>
    simp only [Nat.succ_ne_zero,↓reduceIte]
    cases converted bits math h m raw () <;> try rfl
    have cmd : command = Sum.elim Command.gate (fun pair => Command.measure pair.1 pair.2) := by
      funext x; cases x <;> rfl
    simp only [Except.map,Option.map,cpuResult,shotArgs,DistributionCpuShots.execute,cmd]
    split <;> simp_all only [Except.bind,Except.mapError,DistributionCpuShots.publish]
    cases (SeedOrigin.initialize_rng rng clock pid nonce).1 <;> try rfl
    split <;> simp_all only

#print axioms cpu_order

end
end DistributionIssued.Typed

namespace DistributionMetalBorrow
open MetalEntry DistributionMetal DistributionSampler TerminalPayload CompactProducer
open DistributionQuri.Dispatch (Math)
open DistributionImage.Entry (convert)
noncomputable section

-- Positive native Metal circuit requests. Conversion precedes seed issuance.
variable {S B : Type} (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks)
    (raw : List DistributionQuri.Dispatch.Payload) (s : Storage) (generation : Nat)
    (rt : Runtime) (a : Arithmetic)

def standard (crc : Checksum) (base : Device (List Source) (Start (2^h.n)) Fault)
    (p : Ports S Unit (Subject h.n) Fault) (cursor : S × Nat) (shots : Nat) :=
  (convert 64 math h m raw).map fun b =>
    let dev := {base with generation, width := fun _ => h.n, execute := terminal s generation rt a}
    let input := {p with convert := fun _ => .ok (.inl b.gates)}
    submit crc (ports crc dev input) (width dev) cursor ((),shots)

theorem standard_order (crc : Checksum) (base : Device (List Source) (Start (2^h.n)) Fault)
    (p : Ports S Unit (Subject h.n) Fault) (cursor : S × Nat) (shots : Nat)
    (positive : 0 < shots) (limit : shots < 2^32) :
    standard math h m raw s generation rt a crc base p cursor shots =
      match convert 64 math h m raw with
      | .error e => .error e
      | .ok b =>
        let dev := {base with generation, width := fun _ => h.n, execute := terminal s generation rt a}
        let input := {p with convert := fun _ => .ok (.inl b.gates)}
        .ok (response crc dev input cursor () shots) := by
  unfold standard
  cases convert 64 math h m raw with
  | error => rfl
  | ok b =>
    exact congrArg Except.ok (sampled s generation rt a crc base
      {p with convert := fun _ => .ok (.inl b.gates)} cursor () shots positive limit).1

-- The first four stages precede circuit execution. The execution stage
-- itself is supplied by terminal, never by a second success flag.
def stage (failed : IdealStage → Bool) : IdealStage → Bool
  | .execute_to_device_with_fusion_and_extra => false
  | other => failed other

def ideal (shots : Nat) (failed : IdealStage → Bool) (host : NativeIdeal.Host Rat B) :=
  (convert 64 math h m raw).map fun b =>
    let arg : Subject h.n := .inl b.gates
    match (terminalIdealStages.take 4).find? failed with
    | some early => Except.ok (Except.error (NativeIdeal.Failure.native early))
    | none => (terminal s generation rt a (NativeIdeal.request arg)).map fun (v : JointMeasurement.State) =>
        NativeIdeal.run (stage failed) h.n shots host arg (fun _ (i : Fin (2^h.n)) => v i.val) Nat.cast

theorem ideal_order (shots : Nat) (positive : 0 < shots) (fits : shots ≤ 2^24)
    (failed : IdealStage → Bool) (host : NativeIdeal.Host Rat B) :
    ideal math h m raw s generation rt a shots failed host =
      match convert 64 math h m raw with
      | .error e => .error e
      | .ok b => .ok (match (terminalIdealStages.take 4).find? failed with
        | some early => .ok (.error (.native early))
        | none => match terminal (n := h.n) s generation rt a (b.gates,none) with
          | .error e => .error e
          | .ok v =>
            let weights := List.ofFn fun i : Fin (2^h.n) => NativeIdeal.weight (v i.val) (shots : Rat)
            .ok (match (terminalIdealStages.drop 5).find? failed with
              | some late => .error (.native late)
              | none => match (NativeIdeal.checks h.n shots host weights).find? Prod.snd with
                | some (reason,_) => .error reason
                | none => .ok (sparseRows 0 weights))) := by
  unfold ideal
  cases convert 64 math h m raw with
  | error => rfl
  | ok b =>
    let arg : Subject h.n := .inl b.gates
    dsimp only [Except.map,NativeIdeal.request]
    cases early : (terminalIdealStages.take 4).find? failed with
    | some => rfl
    | none =>
      cases terminal (n := h.n) s generation rt a (b.gates,none) with
      | error => rfl
      | ok v =>
        have order : terminalIdealStages.find? (stage failed) =
            (terminalIdealStages.drop 5).find? failed := by
          have split : terminalIdealStages.find? (stage failed) =
              ((terminalIdealStages.take 4).find? failed).or
                ((terminalIdealStages.drop 5).find? failed) := by
            rw [show terminalIdealStages = terminalIdealStages.take 4 ++ terminalIdealStages.drop 4 from
              (List.take_append_drop 4 _).symm, List.find?_append]
            rfl
          rw [split,early]; rfl
        have law := (NativeIdeal.public_alignment (stage failed) h.n shots
          host arg (fun _ (i : Fin (2^h.n)) => v i.val) Nat.cast positive fits).2.1
        unfold NativeIdeal.result at law
        rw [order] at law
        exact congrArg Except.ok (congrArg Except.ok law)

#print axioms standard_order
#print axioms ideal_order
end
end DistributionMetalBorrow

namespace DistributionHost
open DistributionQuri DistributionQuri.Dispatch DistributionImage.Entry DistributionState
open DistributionSampler TerminalRoutes CompactProducer
open DistributionCuda.Entry (Surface)
noncomputable section
variable {S B E C A : Type}

-- Both non-Metal ideal routes multiply only positive normalized entries.
def ideal (h : Backend S B E) (n shots : Nat) (scale : Rat → Nat → Rat)
    (input : Except E (Bool × DensityPayload.Diagonal)) : Except E (List (Nat × Rat)) := do
  let (small,raw) ← input
  let ps ← (DensityPayload.validate n (h.admitted small) raw).mapError h.contract
  return (TerminalPayload.sparseRows 0 ps).map fun row => (row.1,scale row.2 shots)

def IdealResult (h : Backend S B E) (n shots : Nat) (scale : Rat → Nat → Rat)
    (input : Except E (Bool × DensityPayload.Diagonal))
    (out : Except E (List (Nat × Rat))) : Prop :=
  match input with
  | .error e => out = .error e
  | .ok (small,raw) => match DensityPayload.validate n (h.admitted small) raw with
    | .error e => out = .error (h.contract e)
    | .ok ps => ∃ rows, out = .ok rows ∧ ∀ k w, (k,w) ∈ rows ↔
        ∃ p, ps[k]? = some p ∧ 0 < p ∧ scale p shots = w

theorem weighted (h : Backend S B E) (n shots : Nat) (scale : Rat → Nat → Rat)
    (input : Except E (Bool × DensityPayload.Diagonal)) :
    IdealResult h n shots scale input (ideal h n shots scale input) := by
  cases input with
  | error => rfl
  | ok pair =>
    obtain ⟨small,raw⟩ := pair
    simp only [IdealResult,ideal,Bind.bind,Except.bind]
    cases DensityPayload.validate n (h.admitted small) raw (E := E) with
    | error => rfl
    | ok ps =>
      refine ⟨_,rfl,?_⟩
      intro k w
      simp only [List.mem_map,Prod.exists,Prod.mk.injEq,TerminalPayload.sparse_exact,Nat.zero_add]
      constructor
      · rintro ⟨_,p,⟨i,atI,rfl,pos⟩,rfl,eq⟩
        exact ⟨p,atI,pos,eq⟩
      · rintro ⟨p,atK,pos,rfl⟩
        exact ⟨k,p,⟨k,atK,rfl,pos⟩,rfl,rfl⟩

variable (math : Math) (h : NativeCall.Host) (m : NativeCall.MatrixChecks) (raw : List Payload)
    (rn : Rat → Rat) (q : DistributionPublic.Args) (port : CudaPorts C)
    (cast : DeviceAdmission.Precision → A → InitialStateHandoff.DecodedInput) (v : Option A)

def prepareCuda := do
  let b ← (convert 64 math h m raw).mapError (Sum.inl (β := DistributionState.Failure))
  let arg := stateArgs q cast .f32 v
  let init ← (bridge (stateBody b) rn arg).mapError Sum.inr
  (cudaReady (stateBody b) arg port init).mapError Sum.inr

theorem prepared :
    let arg := stateArgs q cast .f32 v
    let out := prepareCuda math h m raw rn q port cast v
    match convert 64 math h m raw with
    | .error e => out = .error (.inl e)
    | .ok b => match bridge (stateBody b) rn arg with
      | .error e => out = .error (.inr e)
      | .ok init => match cudaReady (stateBody b) arg port init with
        | .error e => out = .error (.inr e)
        | .ok c => out = .ok c ∧ ∃ x, DistributionPublic.start b.n init = .ok x ∧
            c = currentCircuit (stateBody b) arg x := by
  intro arg out
  unfold out prepareCuda
  cases convert 64 math h m raw with
  | error => rfl
  | ok b =>
    simp only [Except.mapError,Bind.bind,Except.bind]
    unfold arg
    cases bridge (stateBody b) rn (stateArgs q cast .f32 v) with
    | error => rfl
    | ok init =>
      dsimp only
      cases ready : cudaReady (stateBody b) (stateArgs q cast .f32 v) port init with
      | error => rfl
      | ok c =>
        obtain ⟨x,start,eq,_⟩ := cuda_current _ _ _ _ _ ready
        exact ⟨rfl,x,start,eq⟩

variable (a : MetalEntry.Arithmetic) (backend : Backend S MetalEntry.Circuit Surface)
    (op : ShotGate.Ops) (mem : C → MetalEntry.Circuit → StateAdmission.Memory)
    (crc : Checksum) (p : Ports S Unit MetalEntry.Circuit Surface) (cursor : S × Nat)
    (shots : Nat) (scale : Rat → Nat → Rat)

def cudaStandard :=
  (prepareCuda math h m raw rn q port cast v).map fun c =>
    let dev := gpuHost a q port backend op mem
    let args := {p with device := "cuda", f64 := false, convert := fun _ : Unit => .ok c, host := host dev "cuda" false}
    submit crc args dev.width cursor ((),shots)

def cudaIdeal :=
  (prepareCuda math h m raw rn q port cast v).map fun c =>
    let dev := gpuHost a q port backend op mem
    ideal backend c.n shots scale (dev.probability "cuda" false c)

theorem cuda_host (pos : 0 < shots) (fits : shots ≤ hostLimit) :
    let dev := gpuHost a q port backend op mem
    let standard := cudaStandard math h m raw rn q port cast v a backend op mem crc p cursor shots
    let exactOut := cudaIdeal math h m raw rn q port cast v a backend op mem shots scale
    sourceIdeal "cuda" shots = [.convert,.probability,.hostWeights] ∧
    match prepareCuda math h m raw rn q port cast v with
    | .error e => standard = .error e ∧ exactOut = .error e
    | .ok c =>
      let args := {p with device := "cuda", f64 := false, convert := fun _ : Unit => .ok c}
      let input := (cudaCells a port op mem c).map fun cells => (true,weights backend c.n cells)
      dev.probability "cuda" false c = input ∧
      (∃ reply, standard = .ok reply ∧ Answer dev args c shots cursor reply) ∧
      ∃ rows, exactOut = .ok rows ∧ IdealResult backend c.n shots scale input rows := by
  intro dev standard exactOut
  refine ⟨by simp [sourceIdeal,pos.ne',Nat.not_lt.mpr fits],?_⟩
  unfold standard cudaStandard exactOut cudaIdeal
  cases prepareCuda math h m raw rn q port cast v with
  | error => exact ⟨rfl,rfl⟩
  | ok c =>
    let args := {p with device := "cuda", f64 := false, convert := fun _ : Unit => .ok c}
    have sent := call crc dev args cursor () shots pos fits
    simp only [args,sourceNativeDevices,List.mem_cons,List.not_mem_nil,or_false] at sent
    refine ⟨(gpu_probability a q port backend op mem c).1,⟨_,rfl,sent⟩,_,rfl,?_⟩
    exact weighted backend c.n shots scale _

#print axioms cuda_host

open DistributionImage CpuWrites CpuGateBoundary
variable {F : Type}

-- Keep the allocation/error result and the rows published by this driver.
def cpuProbability (b : Backend S Call F) (small : Bool)
    (result : Except F (List (Rat × Rat))) : Except F (Bool × DensityPayload.Diagonal) :=
  result.map fun rows => (small,⟨true,rows.map fun z => do
    let re ← b.mul z.1 z.1
    let im ← b.mul z.2 z.2
    b.add re im⟩)

variable (ctx : Context E) (r : AcceptedBranches.Ports E) (array : DistributionArray.Cast)
    (xs : CpuContinuation.Rows) (builder : Builder E) (fusion : Bool)
    (mismatch : E) (reserve : Nat → Except E Unit) (translate : E → F)
    (b : Backend S Call F)

def cpuIdeal :=
  (issue math h m raw ctx rn r array xs builder fusion).map fun c =>
    let v := values ctx c.body.n c.planes none
    let actual := Closure.run ctx ctx.precision mismatch (banks (input v)) c.gates c.ops
    (actual.map (Closure.published reserve (width ctx) translate)).map fun rows =>
      ideal b c.body.n shots scale (cpuProbability b (width ctx == 8) rows)

theorem cpu_refusal (e : Stop E)
    (failed : issue math h m raw ctx rn r array xs builder fusion = .error e) :
    cpuIdeal math h m raw rn shots scale ctx r array xs builder fusion mismatch reserve translate b =
      .error e := by
  rw [cpuIdeal,failed]
  rfl

#print axioms cpu_refusal

set_option linter.defProp false in
def cpu_ideal (c : Call) (ok : issue math h m raw ctx rn r array xs builder fusion = .ok c)
    (pos : 0 < shots) (fits : shots ≤ hostLimit) :=
  let facts := public_call math h m raw ctx rn r array xs builder fusion c ok mismatch reserve translate
  let v := values ctx c.body.n c.planes none
  let run := match c.ops with
    | none => DistributionImage.execute (fun x g => outcome (Operand.effect ctx false x g)) c.gates.val v
    | some ops => outcome (GateOrder.visit (Operand.planned ctx) (input v) ops.val)
  let returned := publication reserve (width ctx) translate run
  let out := cpuIdeal math h m raw rn shots scale ctx r array xs builder fusion mismatch reserve translate b
  Aeneas.Std.WP.spec_mono facts.2.2.2.2.2.2 (fun result same =>
    show sourceIdeal "cpu" shots = [.convert,.probability,.hostWeights] ∧
      (∀ rows, returned = .ok rows → ∀ i : Fin (2^c.body.n),
        ∃ small diag, cpuProbability b (width ctx == 8) returned = .ok (small,diag) ∧
          diag.cells[i.val]? = some (do
            let re ← b.mul (result.2 (i,false)) (result.2 (i,false))
            let im ← b.mul (result.2 (i,true)) (result.2 (i,true))
            b.add re im)) ∧
      ∃ reply, out = .ok (some reply) ∧
        IdealResult b c.body.n shots scale (cpuProbability b (width ctx == 8) returned) reply from by
      refine ⟨by simp [sourceIdeal,pos.ne',Nat.not_lt.mpr fits],?_,_,?_,weighted _ _ _ _ _⟩
      · intro rows done i
        have cells := same.2.2.2 rows (by
          unfold returned run at done
          cases eq : c.ops <;> rw [eq] at done <;> exact done)
        obtain ⟨z,hz,re⟩ := cells (i,false)
        obtain ⟨w,hw,im⟩ := cells (i,true)
        change rows[i.val]? = some z at hz
        change rows[i.val]? = some w at hw
        cases Option.some.inj (hw.symm.trans hz)
        rw [done]
        refine ⟨_,_,rfl,?_⟩
        simp only [List.getElem?_map,hz,Option.map_some,← re,← im]
        rfl
      unfold out cpuIdeal
      rw [ok]
      simp only [Except.map,same.2.2.1,Option.map_some]
      unfold returned run
      cases c.ops <;> rfl)

#print axioms cpu_ideal

#print axioms prepared
#print axioms weighted
end
end DistributionHost
