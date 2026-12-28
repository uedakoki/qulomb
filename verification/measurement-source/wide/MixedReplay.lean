import Descriptor
import Replay
import GpuShotPublication

namespace GpuMixedReplay
open GpuShotTrajectory GpuShotDescriptor GpuMeasurementReplay
open ActualShotDescriptors

abbrev Register := List (BitVec 32)
abbrev LocalRow := Row Plane Register

structure Location where
  base : Nat
  stateLen : Nat

-- The local selector is applied to this row and this event's descriptor.
-- The returned basis represents the reached bin, not a prediction of the
-- random draw; its scale represents the same-bin normalization primitive.
abbrev Selector (E : Type) :=
  (Plane × Plane) → List Nat → Except E (Nat × (BitVec 32 → BitVec 32))

inductive Event (E : Type) where
  | gate (unitaryArity : Option Nat) (step : (Plane × Plane) → Except E (Plane × Plane))
  | measure (original : Descriptor) (choose : Selector E) (staleHigh : Nat)

def Accepted (d : Descriptor) : Prop :=
  Fits d ∧ d.1.length < 64 ∧ d.2.length = d.1.length

def targetOrder : Backend → List Nat → List Nat
  | .metal => metalTargetOrder
  | .cuda => cudaTargetOrder

theorem consumed_descriptor (b : Backend) (d : Descriptor) (accepted : Accepted d) :
    upload (targetOrder b) d = d :=
  upload_same _ _ (by cases b; exact (original_target_order _).1; exact (original_target_order _).2)
    accepted.1

-- The native two-word outcome allocation can be reused. Only the
-- current event's representation is decoded, even after a wide event.
def decodedRank (d : Descriptor) (basis stale : Nat) : Nat :=
  let outcomes := 2^d.1.length
  ShotOutcomeWidth.loadOutcome outcomes (ShotOutcomeWidth.storeOutcome outcomes
    (Measurement.pack basis d.1) stale)

def projected (pos : Location) (d : Descriptor) (choose : Selector E) (stale : Nat)
    (row : LocalRow) : Except E LocalRow := do
  let (basis, scale) ← choose row.1 d.1
  let selected := decodedRank d basis stale
  let post := fun plane =>
    collapsePlane scale plane d.1 selected pos.base pos.stateLen
  let writes := MidMeasurement.shotWrites [(selected, d.2)]
  pure ((post row.1.1, post row.1.2), writes.foldl MidMeasurement.writeRegister row.2)

def reference (pos : Location) (d : Descriptor) (choose : Selector E) (row : LocalRow) :
    Except E LocalRow := do
  let (basis, scale) ← choose row.1 d.1
  let post := fun plane =>
    collapsePlane scale plane d.1 (Measurement.pack basis d.1) pos.base pos.stateLen
  pure ((post row.1.1, post row.1.2), (physicalWrites basis d.1 d.2).foldl
    MidMeasurement.writeRegister row.2)

theorem collapse_and_write_same_event (pos : Location) (d : Descriptor)
    (choose : Selector E) (row : LocalRow) (accepted : Accepted d) (stale basis : Nat) :
    decodedRank d basis stale = Measurement.pack basis d.1 ∧
    projected pos d choose stale row = reference pos d choose row := by
  have decode (b s : Nat) : decodedRank d b s = Measurement.pack b d.1 :=
    ShotOutcomeWidth.native_result_roundtrip _ _ _ accepted.2.1 (MidMeasurement.pack_fits _ _)
  refine ⟨decode basis stale, ?_⟩
  unfold projected reference
  cases choose row.1 d.1 with
  | error e => simp [Bind.bind, Except.bind]
  | ok outcome =>
    rcases outcome with ⟨b, scale⟩
    simp [Bind.bind, Except.bind, decode, writes_from_this_descriptor _ _ _ accepted.2.2]

private def ordinary (step : (Plane × Plane) → Except E (Plane × Plane)) (row : LocalRow) :
    Except E LocalRow := (step row.1).map fun planes => (planes, row.2)

def eventDescriptor : Event E → Option Descriptor
  | .gate .. => none
  | .measure d .. => some d

def nextOrdinal (ordinal : Nat) : Event E → Nat
  | .gate .. => ordinal
  | .measure .. => ordinal + 1

-- Only CUDA reads the pre-uploaded descriptor vector. Metal still
-- uploads the currently iterated gate's two fields.
def currentDescriptor (b : Backend) (entries : List Descriptor) (ordinal : Nat)
    (original : Descriptor) : Option Descriptor :=
  match b with
  | .metal => some (upload metalTargetOrder original)
  | .cuda => entries[ordinal]?

def command (b : Backend) (pos : Location) (missingDescriptor : E)
    (entries : List Descriptor) (ordinal : Nat) : Event E → Command E Plane Register
  | .gate k step => (k.elim .inPlace .unitary, ordinary step)
  | .measure d choose stale =>
    (.collapse, fun row => match currentDescriptor b entries ordinal d with
      | some reached => projected pos reached choose stale row
      | none => .error missingDescriptor)

def expectedStep (pos : Location) (row : LocalRow) : Event E → Except E LocalRow
  | .gate _ step => (step row.1).map fun planes => (planes, row.2)
  | .measure d choose _ => reference pos d choose row

def admitted : Event E → Prop
  | .gate .. => True
  | .measure d _ _ => Accepted d

-- The reached position recovers the original fields, not just a
-- present entry. The writer/collapse contract uses those same fields.
theorem actual_occurrence_on_current_row (b : Backend)
    (prior later : List (Option Descriptor)) (d : Descriptor) (pos : Location)
    (choose : Selector E) (stale basis : Nat) (row : LocalRow) (valid : Accepted d) :
    let entries := prepare (targetOrder b) (prior ++ some d :: later)
    let ord := (prior.filterMap id).length
    entries[ord]? = some d ∧
    decodedRank d basis stale = Measurement.pack basis d.1 ∧
    projected pos d choose stale row = reference pos d choose row := by
  have entry := reached_descriptor prior later d valid.1
  have read := collapse_and_write_same_event pos d choose row valid stale basis
  refine ⟨?_, read.1, read.2⟩
  cases b
  · exact entry.1
  · exact entry.2

def commands (b : Backend) (pos : Location) (missingDescriptor : E)
    (entries : List Descriptor) (ordinal : Nat) :
    List (Event E) → List (Command E Plane Register)
  | [] => []
  | event :: rest => command b pos missingDescriptor entries ordinal event ::
    commands b pos missingDescriptor entries (nextOrdinal ordinal event) rest

def prepared (b : Backend) (events : List (Event E)) : List Descriptor :=
  prepare (targetOrder b) (events.map eventDescriptor)

def ordinal (events : List (Event E)) : Nat := (events.filterMap eventDescriptor).length

private theorem ordinal_next (prior : List (Event E)) (event : Event E) :
    ordinal (prior ++ [event]) = nextOrdinal (ordinal prior) event := by
  cases event <;> simp [ordinal, nextOrdinal, List.filterMap_append, eventDescriptor]

private theorem ordered_fold (b : Backend) (pos : Location) (missingDescriptor : E)
    (prior events : List (Event E)) (row : LocalRow) (ok : ∀ event ∈ events, admitted event) :
    let entries := prepared b (prior ++ events)
    ((commands b pos missingDescriptor entries (ordinal prior) events).foldlM
      (fun value cmd => cmd.2 value) row) = events.foldlM (expectedStep pos) row := by
  dsimp only
  induction events generalizing prior row with
  | nil => rfl
  | cons event rest ih =>
    have tail : ∀ e ∈ rest, admitted e := fun e mem => ok e (by simp [mem])
    let entries := prepared b (prior ++ event :: rest)
    have one : (command b pos missingDescriptor entries (ordinal prior) event).2 row =
        expectedStep pos row event := by
      cases event with
      | gate _ _ => rfl
      | measure d choose stale =>
        have valid : Accepted d := ok (.measure d choose stale) (by simp)
        have bound := actual_occurrence_on_current_row b (prior.map eventDescriptor)
          (rest.map eventDescriptor) d pos choose stale 0 row valid
        have idx : ((prior.map eventDescriptor).filterMap id).length = ordinal prior := by
          simp [ordinal, List.filterMap_map, Function.comp_def]
        have current : entries[ordinal prior]? = some d := by
          have exactEntry := bound.1
          rw [idx] at exactEntry
          simpa only [entries, prepared, List.map_append, List.map_cons,
            show eventDescriptor (.measure d choose stale) = some d from rfl] using exactEntry
        have reached : currentDescriptor b entries (ordinal prior) d = some d := by
          cases b
          · exact congrArg some (consumed_descriptor .metal d valid)
          · exact current
        simpa only [command, reached, expectedStep] using bound.2.2
    dsimp only [entries] at one
    simp only [commands, List.foldlM_cons, one]
    cases expectedStep pos row event with
    | error error => rfl
    | ok reached =>
      have aligned : (prior ++ [event]) ++ rest = prior ++ event :: rest := by simp
      simpa only [ordinal_next, aligned, Bind.bind, Except.bind] using ih (prior ++ [event]) reached tail

def run (b : Backend) (pos : Location) (missingDescriptor : E)
    (events : List (Event E)) (start : Shot Plane Register) : Except E LocalRow :=
  Except.map Shot.read
    ((commands b pos missingDescriptor (prepared b events) 0 events).foldlM (stage b) start)

-- Use the actual descriptor supplied by this command, including after
-- earlier ordinary gates. The defensive missing-descriptor failure is
-- unreachable for this admitted immutable schedule.
theorem actual_prefix_feeds_next (b : Backend) (pos : Location) (missingDescriptor : E)
    (events : List (Event E)) (start : Shot Plane Register)
    (paired : start.reOwner = start.imOwner) (ok : ∀ event ∈ events, admitted event) :
    run b pos missingDescriptor events start = events.foldlM (expectedStep pos) start.read := by
  unfold run
  rw [delivered_after_each_successful_prefix _ _ _ paired]
  exact ordered_fold b pos missingDescriptor [] events _ ok

-- An admitted ordinary block is visited on the two planes returned by the
-- first measurement. Every successful gate leaves the register untouched.
-- This is a host/callback statement, not a device floating-point theorem.
abbrev BetweenGate (E : Type) :=
  Option Nat × ((Plane × Plane) → Except E (Plane × Plane))

private def gateEvent (g : BetweenGate E) : Event E := .gate g.1 g.2

private theorem gates_keep_register (pos : Location) (block : List (BetweenGate E))
    (planes : Plane × Plane) (words : Register) :
    (block.map gateEvent).foldlM (expectedStep pos) (planes, words) =
      (block.foldlM (fun pair (g : BetweenGate E) => g.2 pair) planes).map fun after => (after, words) := by
  induction block generalizing planes with
  | nil => rfl
  | cons g rest ih =>
    cases h : g.2 planes <;>
      simp [List.foldlM_cons, gateEvent, expectedStep, h, ih, Except.bind, Except.map, Bind.bind]

theorem between_measurements (b : Backend) (pos : Location) (missing : E)
    (start : Shot Plane Register) (paired : start.reOwner = start.imOwner)
    (d₁ d₂ : Descriptor) (a₁ : Accepted d₁) (a₂ : Accepted d₂)
    (select₁ select₂ : Selector E) (stale₁ stale₂ : Nat) (block : List (BetweenGate E)) :
    run b pos missing
      (.measure d₁ select₁ stale₁ :: block.map gateEvent ++ [.measure d₂ select₂ stale₂]) start =
      (do
        let (projected, retained) ← reference pos d₁ select₁ start.read
        let changed ← block.foldlM (fun pair (g : BetweenGate E) => g.2 pair) projected
        reference pos d₂ select₂ (changed, retained)) := by
  have admittedBlock : ∀ event ∈ block.map gateEvent, admitted event := by
    intro event mem
    obtain ⟨g, _, rfl⟩ := List.mem_map.mp mem
    trivial
  have accepted : ∀ event ∈
      (.measure d₁ select₁ stale₁ :: block.map gateEvent ++ [.measure d₂ select₂ stale₂]),
      admitted event := by
    intro event mem
    rcases List.mem_cons.mp mem with rfl | rest
    · exact a₁
    · rcases List.mem_append.mp rest with mid | last
      · exact admittedBlock event mid
      · rcases List.mem_singleton.mp last with rfl
        exact a₂
  rw [actual_prefix_feeds_next _ _ _ _ _ paired accepted]
  simp only [List.cons_append, List.foldlM_cons, expectedStep, Bind.bind, Except.bind]
  cases first : reference pos d₁ select₁ start.read with
  | error e => rfl
  | ok row =>
    obtain ⟨projected, retained⟩ := row
    change (block.map gateEvent ++ [Event.measure d₂ select₂ stale₂]).foldlM (expectedStep pos)
      (projected, retained) = ((block.foldlM (fun pair (g : BetweenGate E) => g.2 pair) projected).bind
        fun changed => reference pos d₂ select₂ (changed, retained))
    rw [List.foldlM_append, gates_keep_register]
    cases block.foldlM (fun pair (g : BetweenGate E) => g.2 pair) projected with
    | error e => rfl
    | ok changed =>
      change ([Event.measure d₂ select₂ stale₂]).foldlM (expectedStep pos) (changed, retained) =
        reference pos d₂ select₂ (changed, retained)
      simp only [List.foldlM_cons, expectedStep, Bind.bind, Except.bind]
      cases reference pos d₂ select₂ (changed, retained) <;> rfl

example (b : Backend) (pos : Location) (missing : E)
    (start : Shot Plane Register) (paired : start.reOwner = start.imOwner)
    (d₁ d₂ : Descriptor) (a₁ : Accepted d₁) (a₂ : Accepted d₂)
    (select₁ select₂ : Selector E) (stale₁ stale₂ : Nat) (block : List (BetweenGate E)) :
    run b pos missing
      (.measure d₁ select₁ stale₁ :: block.map gateEvent ++ [.measure d₂ select₂ stale₂]) start =
      (do
        let (projected, retained) ← reference pos d₁ select₁ start.read
        let changed ← block.foldlM (fun pair (g : BetweenGate E) => g.2 pair) projected
        reference pos d₂ select₂ (changed, retained)) :=
  between_measurements b pos missing start paired d₁ d₂ a₁ a₂ select₁ select₂ stale₁ stale₂ block

theorem original_classical_last_bit (original : List (Nat × Descriptor))
    (register : Register) (q : Nat)
    (sameArity : ∀ entry ∈ original, entry.2.2.length = entry.2.1.length)
    (fits : ∀ w ∈ original.flatMap (fun (basis, targets, cbits) => physicalWrites basis targets cbits),
      w.1 / 32 < register.length) :
    let writes := original.flatMap fun (basis, targets, cbits) => physicalWrites basis targets cbits
    let stored := original.map fun (basis, targets, cbits) => (Measurement.pack basis targets, cbits)
    MidMeasurement.wordBit ((MidMeasurement.shotWrites stored).foldl MidMeasurement.writeRegister
      register) q =
      ((writes.reverse.find? (fun w => w.1 == q)).map Prod.snd).getD
        (MidMeasurement.wordBit register q) := by
  dsimp only
  have same : MidMeasurement.shotWrites
        (original.map fun (basis, targets, cbits) => (Measurement.pack basis targets, cbits)) =
      original.flatMap fun (basis, targets, cbits) => physicalWrites basis targets cbits := by
    clear fits
    induction original with
    | nil => rfl
    | cons entry rest ih =>
      rcases entry with ⟨basis, targets, cbits⟩
      have hd := writes_from_this_descriptor basis targets cbits (sameArity (basis, targets, cbits) (by simp))
      have ht := ih (fun e mem => sameArity e (by simp [mem]))
      have hcons (x : Nat × List Nat) (xs : List (Nat × List Nat)) :
          MidMeasurement.shotWrites (x::xs) =
            MidMeasurement.shotWrites [x] ++ MidMeasurement.shotWrites xs := by
        simp [MidMeasurement.shotWrites]
      simp only [List.map_cons, List.flatMap_cons]
      rw [hcons, hd, ht]
  rw [same, MidMeasurement.gpu_last_write _ _ _ fits, Measurement.classical_last_write_wins]

-- Successful publication counts these same returned registers. The
-- device report supplies stage effects/visibility, not a different key.
def keys (rows : List LocalRow) := (rows.map Prod.snd).map WideRank.nativeLimbs

theorem actual_count_preserves_keys (rows : List LocalRow) (codes : List Nat)
    (width : Nat) (size : rows.length ≤ 2^64-1) (oneCode : rows.length = codes.length)
    (sameWidth : ∀ row ∈ rows, (WideRank.registerPairs row.2).length = width)
    (accepted : MidMeasurement.sourceMetalOk (codes.foldl MidMeasurement.sourceMetalStatus 0) = true) :
    let table := ShotHistogram.aggregate (keys rows)
    ((keys rows).foldl (fun acc key => MidMeasurement.sourceMetalRow key acc) [] = table) ∧
    ((keys rows).foldl (fun acc key => MidMeasurement.sourceCudaRow key acc) [] = table) ∧
    (∀ key, ShotHistogram.lookup key table = ((keys rows).filter (· = key)).length) := by
  have table := WideRank.public_wide_histogram (rows.map Prod.snd) codes width
    (by simpa using size) (by simpa using oneCode)
    (fun r mem => by
      obtain ⟨row, hr, rfl⟩ := List.mem_map.mp mem
      exact sameWidth row hr) accepted
  exact ⟨table.1, table.2.1, table.2.2.2⟩



section HostObservation
open GpuShotPublication

-- The host report is separate from the logical row fold. In particular
-- the Metal gate-major fault is not obtained with a CUDA shot-major scan.
theorem metal_count_or_original_fault (rows : List LocalRow) (effect : Effects)
    (codes : List Nat) (fault : Fault) (before after : List String) (phase : String)
    (ordered : ActualGpuShotPublication.metalStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus effect (firstStatus codes) step = .ok ())
    (failed : checkStatus effect (firstStatus codes) phase = .error fault) :
    metalPublish effect codes (ShotHistogram.aggregate (keys rows)) = .error (publicError fault) :=
  metal_public_first_failure _ _ _ _ _ _ _ ordered passed failed

theorem cuda_count_or_original_fault (rows : List LocalRow) (fault : Fault)
    (earlier later : List GpuShotPublication.Shot) (shot : GpuShotPublication.Shot)
    (before after : List String) (phase : String)
    (prior : ∀ s ∈ earlier, (observedShot s).2 = .ok ())
    (ordered : ActualGpuShotPublication.cudaStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus shot.1 shot.2 step = .ok ())
    (failed : checkStatus shot.1 shot.2 phase = .error fault) :
    cudaPublish (earlier ++ shot :: later) (ShotHistogram.aggregate (keys rows)) =
      .error (publicError fault) :=
  cuda_public_first_failure _ _ _ _ _ _ _ _ prior ordered passed failed

end HostObservation

-- Use the *returned* row results, not a second arbitrary row list. The
-- caller supplies successful reported rows from the reached local effects.
structure Job (E : Type) where
  pos : Location
  input : Shot Plane Register
  missingDescriptor : E
  events : List (Event E)

theorem batch_current_registers (b : Backend) (jobs : List (Job E))
    (paired : ∀ job ∈ jobs, job.input.reOwner = job.input.imOwner)
    (ok : ∀ job ∈ jobs, ∀ event ∈ job.events, admitted event) :
    jobs.mapM (fun job => run b job.pos job.missingDescriptor job.events job.input) =
      jobs.mapM (fun job => job.events.foldlM (expectedStep job.pos) job.input.read) := by
  induction jobs with
  | nil => rfl
  | cons job rest ih =>
    simp only [List.mapM_cons, actual_prefix_feeds_next b job.pos job.missingDescriptor job.events job.input
      (paired _ (by simp)) (ok _ (by simp)),
      ih (fun j mem => paired j (by simp [mem])) (fun j mem => ok j (by simp [mem]))]

-- Both successful native sparse insert orders count the same canonical keys,
-- conditional on the checked shape and the actual successful report.
theorem reported_rows_give_reference_counts (b : Backend) (jobs : List (Job E))
    (returned : List LocalRow) (codes : List Nat) (width : Nat)
    (paired : ∀ j ∈ jobs, j.input.reOwner = j.input.imOwner)
    (ok : ∀ j ∈ jobs, ∀ event ∈ j.events, admitted event)
    (completed : jobs.mapM (fun j => run b j.pos j.missingDescriptor j.events j.input) = .ok returned)
    (size : returned.length ≤ 2^64-1) (oneCode : returned.length = codes.length)
    (sameWidth : ∀ row ∈ returned, (WideRank.registerPairs row.2).length = width)
    (accepted : MidMeasurement.sourceMetalOk (codes.foldl MidMeasurement.sourceMetalStatus 0) = true) :
    let table := ShotHistogram.aggregate (keys returned)
    jobs.mapM (fun j => j.events.foldlM (expectedStep j.pos) j.input.read) = .ok returned ∧
    ((keys returned).foldl (fun acc key => MidMeasurement.sourceMetalRow key acc) [] = table) ∧
    ((keys returned).foldl (fun acc key => MidMeasurement.sourceCudaRow key acc) [] = table) ∧
    (∀ key, ShotHistogram.lookup key table = ((keys returned).filter (· = key)).length) :=
  ⟨(batch_current_registers b jobs paired ok).symm.trans completed,
    actual_count_preserves_keys returned codes width size oneCode sameWidth accepted⟩


-- A later narrow descriptor differs from the first narrow descriptor,
-- although both have the same width. The gate after the wide event must
-- keep its high classical bit. These are symbolic rows, not allocations.
private def canaryBasis : Nat := 2^32 + 1
private def canaryChoose : Selector Unit := fun _ _ => .ok (canaryBasis, id)
private def canaryInitial : Shot Plane Register :=
  ⟨false, false, fun _ i => if i = canaryBasis then 1 else 0, fun _ _ => 0, [0, 0, 0]⟩
private def canaryEvents : List (Event Unit) :=
  [.measure ([0], [0]) canaryChoose 0,
   .measure (List.range 33, List.range' 3 32 ++ [67]) canaryChoose 0,
   .gate none Except.ok,
   .measure ([1], [3]) canaryChoose (2^32-1)]
private def canaryPos : Location := ⟨0, 2^33⟩
private def canaryKey (result : Except Unit LocalRow) : Option Nat :=
  result.toOption.map fun row => WideRank.publicKey row.2

example : canaryKey (run .metal canaryPos () canaryEvents canaryInitial) = some (1 + 2^67) ∧
    canaryKey (run .cuda canaryPos () canaryEvents canaryInitial) = some (1 + 2^67) := by decide

example :
    let stale := (prepared .cuda canaryEvents).set 2 ([0], [0])
    let wrong := (commands .cuda canaryPos () stale 0 canaryEvents).foldlM
      (stage .cuda) canaryInitial
    canaryKey (wrong.map Shot.read) = some (9 + 2^67) := by decide

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``actual_occurrence_on_current_row, ``original_classical_last_bit, ``between_measurements,
      ``reported_rows_give_reference_counts, ``metal_count_or_original_fault, ``cuda_count_or_original_fault] do
    let extra := (← Lean.collectAxioms name).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected mixed GPU measurement axiom in {name}: {extra.toList}"
  Lean.logInfo "mixed GPU measurement: foundation axiom allowlist checked"

end GpuMixedReplay
