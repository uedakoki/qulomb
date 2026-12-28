import MetalTerminalCall
import SamplerJoin

namespace DistributionMetal
open CompactBoundary CompactProducer CompactConsumer TerminalPayload JointMeasurement
open DistributionSampler MetalTerminalCall ConcurrentSampler TerminalRoutes
noncomputable section

-- The typed view is supplied by CubeElement.from_bytes. Generation records
-- the provenance of the handle, not a field in the four metadata words.
structure View where
  generation : Nat
  bytes : List UInt8
  aligned : Bool
  fromBytes : List UInt8 → Option (List Nat)

def View.cast (v : View) := v.fromBytes v.bytes

def checked (generation count : Nat) (v : View) :=
  v.generation == generation && v.bytes.length == count*4 && v.aligned &&
    v.cast.any (fun xs => xs.length == count)

theorem shape (g n : Nat) (v : View) (pass : checked g n v = true) :
    v.generation = g ∧ v.bytes.length = n*4 ∧ v.aligned = true ∧
      ∃ xs, v.cast = some xs ∧ xs.length = n := by
  cases h : v.cast <;> simp [checked,h] at pass ⊢
  exact ⟨pass.1.1.1,pass.1.1.2,pass.1.2,pass.2⟩

structure Run where
  schedule : List Nat
  info : View
  rows : Nat → View
  good : Gate → Bool
  sparse : Bool
  dense : Bool

-- Bind dispatch, both reads and the decode allocations to the same invocation.
structure Device (C V E : Type) where
  generation : Nat
  width : C → Nat
  execute : C × Option V → Except E State
  round : Rat → Rat
  log : Rat → Rat
  run : C × Option V → Metadata → BitVec 32 → State → Run
  failure : Gate → E
  metadata : TerminalMetadataError → E

variable {C V E S A : Type}

def pack (dev : Device C V E) (run : Run) (req : Metadata) (seed : BitVec 32) (v : State) :=
  let choose := pick dev.round dev.log seed req.qubits v
  let counts := terminalCounters (2^req.qubits)
    ((run.schedule.filter fun s => sourceTerminalActive s req.shots).map choose)
  terminalPacked counts (sourceTerminalCap (2^req.qubits) req.shots sourceEntryLimit)

def capacity (req : Metadata) := sourceTerminalCap (2^req.qubits) req.shots sourceEntryLimit

def metadata (req : Metadata) (run : Run) :=
  terminalMetadataReply (capacity req) sourceEntryLimit req.shots (run.info.cast.getD [])

def trim (req : Metadata) (used : Nat) := sourceRowWords * 4 * (capacity req - used)

def unpack : List Nat → List FrameRows.Row
  | key :: count :: tail => sourceMetalRow key count :: unpack tail
  | _ => []

def observed (req : Metadata) (run : Run) :=
  let used := (metadata req run).toOption.getD 0
  unpack ((run.rows (trim req used)).cast.getD [])

def stages (g : Nat) (req : Metadata) (run : Run) (gate : Gate) :=
  let reply := metadata req run
  let used := reply.toOption.getD 0
  run.good gate && match gate with
    | .metadataView => checked g sourceMetadataWords run.info
    | .metadataDecode => reply.isOk
    | .rowPrefix => decide (used ≤ capacity req)
    | .rowsView => checked g (sourceRowWords*used) (run.rows (trim req used))
    | _ => true

-- Visibility relates only the two synchronized word views to the writes.
-- Shape, prefix selection, lane decoding and frame production stay internal.
def Visible (req : Metadata) (run : Run) (packed : List (Nat × Nat) × Bool) :=
  run.info.cast = some (sourceTerminalMetadata packed.2 packed.1.length) ∧
  ∀ used, metadata req run = .ok used →
    (run.rows (8 * (capacity req - used))).cast =
      some (packed.1.flatMap fun z => [z.1,z.2])

theorem unpack_words (rows : List (Nat × Nat)) :
    unpack (rows.flatMap fun z => [z.1,z.2]) = rows.map fun z => sourceMetalRow z.1 z.2 := by
  induction rows with
  | nil => rfl
  | cons z zs ih => simp only [List.flatMap_cons,List.cons_append,List.nil_append,unpack,List.map_cons,ih]

theorem prefix_view (req : Metadata) (run : Run) (g used : Nat)
    (info : metadata req run = .ok used)
    (pass : firstFailure (stages g req run) sourceMetalEffects = none) :
    let rows := run.rows (trim req used)
    checked g 4 run.info = true ∧ checked g (2*used) rows = true ∧
      8*used + trim req used = 8*capacity req := by
  have all : ∀ gate ∈ sourceMetalEffects, stages g req run gate = true := by
    simpa [firstFailure,List.find?_eq_none] using pass
  have metaPass := all .metadataView (by decide)
  have data := all .rowsView (by decide)
  have size := all .rowPrefix (by decide)
  simp only [stages,info,Except.toOption,Option.getD, Bool.and_eq_true,decide_eq_true_eq] at metaPass data size
  exact ⟨metaPass.2,data.2,(source_metal_prefix _ _ size.2).1⟩

#print axioms shape
#print axioms prefix_view
#print axioms unpack_words

def produce (crc : Checksum) (dev : Device C V E) (input : NativeIdeal.Input C V)
    (req : Metadata) (seed : BitVec 32) : Native E :=
  let arg := standardInput input
  match dev.execute arg with
  | .error e => .failed e
  | .ok v =>
    let run := dev.run arg req seed v
    let reply := metadata req run
    match firstFailure (stages dev.generation req run) sourceMetalEffects with
    | some g => .failed (match g, reply with
      | .metadataDecode, .error e => dev.metadata e
      | _, _ => dev.failure g)
    | none => .frame ⟨encodeFrame crc (sourceFrameFields req (observed req run)),
        run.sparse,run.dense⟩

def ports (crc : Checksum) (dev : Device C V E) (p : Ports S A (NativeIdeal.Input C V) E) :=
  {p with device := "metal", f64 := false, native := produce crc dev}

def width (dev : Device C V E) (input : NativeIdeal.Input C V) :=
  dev.width (NativeIdeal.request input).1

-- CubeCL supplies the physical lanes, possibly in any order with padding.
-- Qulomb passes shots as the workload and masks all lanes beyond it.
theorem active (schedule : List Nat) (shots idle : Nat)
    (lanes : schedule.Perm (List.range (shots+idle))) :
    (schedule.filter fun i => sourceTerminalActive i shots).Perm (List.range shots) := by
  apply (lanes.filter _).trans
  rw [List.range_add,List.filter_append]
  have valid : (List.range shots).filter (fun i => sourceTerminalActive i shots) =
      List.range shots := List.filter_eq_self.mpr fun i h => decide_eq_true (List.mem_range.mp h)
  have pad : ((List.range idle).map (fun i => shots+i)).filter
      (fun i => sourceTerminalActive i shots) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro i h
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp h
    simp [sourceTerminalActive]
  rw [valid,pad,List.append_nil]

theorem refused (good : Gate → Bool) (g : Gate) :
    firstFailure good sourceMetalEffects = some g ↔
      ∃ before after, sourceMetalEffects = before ++ g :: after ∧
        (∀ x ∈ before, good x = true) ∧ good g = false := by
  constructor
  · intro h
    obtain ⟨bad,before,after,eq,passed⟩ := List.find?_eq_some_iff_append.mp h
    exact ⟨before,after,eq,by simpa using passed,by simpa using bad⟩
  · rintro ⟨before,after,eq,passed,bad⟩
    rw [eq]
    exact (first_failed_gate good before after g passed bad).1

def decoded (run : Run) (pub : Public) : Except (Error E) Public :=
  if !run.sparse then .error (.decode (.codec .sparseAllocation))
  else if !run.dense then .error (.decode .denseAllocation) else .ok pub

-- The public pair determines both the producer and consumer metadata.
-- No width, lane coverage, successful frame or decode result is supplied.
def response (crc : Checksum) (dev : Device C V E) (p : Ports S A (NativeIdeal.Input C V) E)
    (s : S × Nat) (a : A) (shots : Nat) : (S × Nat) × Except (Error E) Public :=
  match p.convert a with
  | .error e => (s,.error (.upstream e))
  | .ok input =>
    let arg := NativeIdeal.request input
    let req : Metadata := ⟨1,dev.width arg.1,shots⟩
    let (seed,next) := p.seed s.1
    ((next,s.2+1), match dev.execute arg with
      | .error e => .error (.upstream e)
      | .ok v =>
        let run := dev.run arg req seed v
        let reply := metadata req run
        match firstFailure (stages dev.generation req run) sourceMetalEffects with
        | some g => .error (.upstream (match g, reply with
          | .metadataDecode, .error e => dev.metadata e
          | _, _ => dev.failure g))
        | none =>
          let bytes := encodeFrame crc (sourceFrameFields req (observed req run))
          (consume actual crc bytes req run.sparse run.dense).mapError Error.decode)

theorem wire (crc : Checksum) (dev : Device C V E) (p : Ports S A (NativeIdeal.Input C V) E)
    (s : S × Nat) (a : A) (shots : Nat) (positive : 0 < shots) (limit : shots < 2^32) :
    submit crc (ports crc dev p) (width dev) s (a,shots) =
      response crc dev p s a shots := by
  unfold response
  have route : sourceStandard "metal" false shots .ok = [.convert,.nextNativeSeed,.nativeCount] := by
    have host : ¬ shots > hostLimit := by unfold hostLimit; omega
    have native : shots ≤ nativeLimit := by unfold nativeLimit; omega
    simp [sourceStandard,sourceNativeDevices,Nat.ne_of_gt positive,host,native]
  unfold submit job sample ports
  simp only [route,Nat.ne_of_gt positive,Bool.false_eq_true,↓reduceIte,
    show Action.invalidShotCount ∉ [Action.convert,.nextNativeSeed,.nativeCount] by decide,
    show Action.nextNativeSeed ∈ [Action.convert,.nextNativeSeed,.nativeCount] by decide]
  cases p.convert a with
  | error => rfl
  | ok input =>
    have same : standardInput input = NativeIdeal.request input := by
      cases input with | inl => rfl | inr pair => cases pair; rfl
    simp only [produce,same,Except.toOption,Option.map,Option.getD,width]
    cases dev.execute (NativeIdeal.request input) with
    | error => rfl
    | ok v =>
      simp only
      generalize firstFailure _ sourceMetalEffects = failure
      cases failure <;> rfl

-- Resume even after an earlier iterator, conversion, native or decode failure.
theorem resumed (crc : Checksum) (dev : Device C V E)
    (circuit state : Ports S A (NativeIdeal.Input C V) E) (factory : Bool)
    (start : S × Nat) (prior : List (Pull (A × Nat) (Error E)))
    (a : A) (shots : Nat) (positive : 0 < shots) (limit : shots < 2^32) :
    let base := fun p => submit crc (ports crc dev p) (width dev)
    let calls := twoCalls factory (base circuit) (base state) start prior [.item (a,shots)]
    let reply := response crc dev (if factory then state else circuit) calls.1.cursor a shots
    calls.2.cursor = reply.1 ∧ calls.2.output = reply.2.map (fun v => [v]) := by
  intro base calls reply
  have step := wire crc dev (if factory then state else circuit) calls.1.cursor a shots positive limit
  change base _ _ _ = reply at step
  have next : calls.2 = ConcurrentSampler.run (if factory then base state else base circuit)
      calls.1.cursor [.item (a,shots)] := by cases factory <;> rfl
  rw [next,ConcurrentSampler.run]
  rw [show (if factory then base state else base circuit) =
    base (if factory then state else circuit) by cases factory <;> rfl,step]
  cases reply with
  | mk s result => cases result <;> exact ⟨rfl,rfl⟩

#print axioms resumed
#print axioms wire

def DecodedCall (crc : Checksum) (dev : Device C V E) (p : Ports S A (NativeIdeal.Input C V) E)
    (s : S × Nat) (a : A) (shots : Nat)
    : Prop :=
    let n := ((p.convert a).toOption.map (width dev)).getD 0
    let req : Metadata := ⟨1,n,shots⟩
    let seed := (p.seed s.1).1
    let after := ((p.seed s.1).2,s.2+1)
    let out := submit crc (ports crc dev p) (width dev) s (a,shots)
    match p.convert a with
    | .error e => out = (s,.error (.upstream e))
    | .ok input =>
      let arg := NativeIdeal.request input
      out.1 = after ∧
      match dev.execute arg with
      | .error e => out.2 = .error (.upstream e)
      | .ok v =>
        let run := dev.run arg req seed v
        let packed := pack dev run req seed v
        let reply := metadata req run
        let raw := encodeFrame crc (sourceFrameFields req (observed req run))
        let chosen := (List.range shots).map (pick dev.round dev.log seed n v)
        let rows := denseRows 0 (TerminalHistogram.counts (2^n) chosen)
        let good := stages dev.generation req run
        (match firstFailure good sourceMetalEffects with
        | some g => out.2 = .error (.upstream (match g, reply with
          | .metadataDecode, .error e => dev.metadata e
          | _, _ => dev.failure g))
        | none => ∀ why, out.2 = .error (.decode why) ↔
            TerminalBatch.Rejected crc ⟨raw,run.sparse,run.dense⟩ req why) ∧
        (Visible req run packed → (∃ idle, run.schedule.Perm (List.range (shots+idle))) →
          (if rows.length ≤ sourceEntryLimit then
            reply = .ok rows.length ∧
            (firstFailure good sourceMetalEffects = none →
              ∃ pub : Public, pub.1.sum = shots ∧
                (∀ k, pub.2 k = if chosen.count k = 0 then none else some (chosen.count k)) ∧
                out.2 = decoded run pub)
          else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit)))

theorem call (crc : Checksum) (dev : Device C V E) (p : Ports S A (NativeIdeal.Input C V) E)
    (s : S × Nat) (a : A) (shots : Nat)
    (pos : ∀ x, p.convert a = .ok x → 0 < width dev x)
    (fits : ∀ x, p.convert a = .ok x → width dev x ≤ 32)
    (positive : 0 < shots) (limit : shots < 2^32) :
    DecodedCall crc dev p s a shots := by
  unfold DecodedCall
  intro n req seed after out
  unfold out
  rw [wire crc dev p s a shots positive limit]
  unfold response
  simp only [req,n,seed]
  cases converted : p.convert a with
  | error => rfl
  | ok input =>
    have lower := pos input converted
    have upper := fits input converted
    let n := dev.width (NativeIdeal.request input).1
    let req : Metadata := ⟨1,n,shots⟩
    rw [show (((Except.ok input : Except E _).toOption.map (width dev)).getD 0) = n from rfl]
    dsimp only [n]
    cases done : dev.execute (NativeIdeal.request input) with
    | error => exact ⟨rfl,rfl⟩
    | ok v =>
      simp only
      generalize hr : dev.run (NativeIdeal.request input) _ _ _ = run
      let packed := pack dev run req seed v
      let reply := metadata req run
      let good := stages dev.generation req run
      have step := frame crc input dev.execute v done dev.round dev.log seed n shots
        run.schedule good
      constructor
      · cases firstFailure good sourceMetalEffects <;> rfl
      constructor
      · cases firstFailure good sourceMetalEffects with
        | some g => rfl
        | none =>
          intro why
          rw [TerminalBatch.rejected_iff]
          simp only
          cases consume actual crc (encodeFrame crc (sourceFrameFields req (observed req run))) req run.sparse run.dense <;> simp [Except.mapError]
      · rintro visible ⟨idle,lanes⟩
        have coverage := active run.schedule shots idle lanes
        have result := (step coverage lower upper positive limit).2.2
        dsimp only [n,seed] at result
        split at result
        next fits =>
          rw [ite_eq_left fits]
          obtain ⟨info,pub,iff,tot,keys,_⟩ := result
          have read : metadata req run = .ok (denseRows 0 (TerminalHistogram.counts (2^n)
              ((List.range shots).map (pick dev.round dev.log seed n v)))).length := by
            unfold metadata
            rw [visible.1]
            exact info
          refine ⟨read,fun passed => ⟨pub,tot,keys,?_⟩⟩
          have same : observed req run = terminalRows packed := by
            unfold observed
            rw [read]
            simp only [Except.toOption,Option.getD,trim,sourceRowWords,show (2:Nat)*4 = 8 from rfl]
            rw [visible.2 _ read]
            exact unpack_words packed.1
          have decoded := iff.mpr passed
          unfold finish at decoded
          rw [passed] at decoded
          rw [passed,same]
          have alloc := allocations _ _ _ _ (Except.ok.inj decoded) run.sparse run.dense
          simp only
          refine (congrArg (Except.mapError (Error.decode (E := E))) alloc).trans ?_
          unfold DistributionMetal.decoded
          cases run.sparse <;> cases run.dense <;> rfl
        next over =>
          rw [ite_eq_right over]
          unfold metadata
          rw [visible.1]
          exact result

#print axioms refused
#print axioms call
end
end DistributionMetal
