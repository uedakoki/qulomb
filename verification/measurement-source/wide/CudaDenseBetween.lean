import CudaDenseBank
import AdjacentConditional

/- One arbitrary admitted explicit f32 dense occurrence, bracketed by narrow
   measurements in a CUDA shot. A branch draw and physical storage/execution
   are local premises; no RNG distribution, driver behavior or new policy. -/
namespace CudaDenseBetween
open GpuShotTrajectory GpuMeasurementReplay GpuMixedReplay
open GpuAdjacentConditional

abbrev Word := BitVec 32
abbrev Planes := Plane × Plane

structure Dense (F : Type) where
  targets : List Nat
  coefficients : Nat → F × F

structure Ops (F : Type) where
  zero : F
  add : F → F → F
  sub : F → F → F
  mul : F → F → F

-- Tied to the real generated source's column loop, not a callback whose
-- result or coefficients can be chosen independently of the supplied gate.
def sourceCell (op : Ops F) (n : Nat) (u : Dense F) (input : Nat → F × F) (k : Nat) :=
  NativeUnitary.execute (2^n) (2^u.targets.length) k (u.targets.map (1 <<< ·))
    op.zero op.add op.sub op.mul u.coefficients input

def positioned (op : Ops F) (u : Dense F) (row : Nat) (input : Nat → F × F) : F × F :=
  UnitaryProof.cpuRow (NativeDensityCell.replaceBits row 0 u.targets)
    (NativeDensityCell.extractBits row u.targets) (2^u.targets.length) u.targets
    op.zero op.add op.sub op.mul u.coefficients input

theorem same_dense_row (op : Ops F) (u : Dense F) (input : Nat → F × F)
    (n k : Nat) (distinct : u.targets.Nodup) (atLane : k < 2^n) :
    sourceCell op n u input k = some (k, positioned op u k input) :=
  UnitaryProof.generic_cpu_gpu_match_model _ _ _ distinct atLane _ _ _ _ _ _

-- Independent exact instrument: local columns act in the original target
-- order; the selected A fibre is projected before a complex product, not
-- filtered from the output of U. Reference arithmetic is separate from the
-- extracted target mask, row-major addressing and accumulator signs.
def exactOps : Ops Rat := ⟨0, (·+·), (·-·), (·*·)⟩

def scaleRow (s : Rat) (z : Rat × Rat) : Rat × Rat := (s*z.1, s*z.2)

def projectedRat (xs : Nat → Rat × Rat) (ts : List Nat) (a : Nat) (basis : Nat) : Rat × Rat :=
  if Measurement.pack basis ts = a then xs basis else (0,0)

def exactStep (acc c z : Rat × Rat) : Rat × Rat :=
  (acc.1 + (c.1*z.1 - c.2*z.2), acc.2 + (c.1*z.2 + c.2*z.1))

def exactCell (u : Dense Rat) (x : Nat → Rat × Rat) (k : Nat) : Rat × Rat :=
  let d := 2^u.targets.length
  let row := NativeDensityCell.extractBits k u.targets
  (List.range d).foldl (fun acc col => exactStep acc (u.coefficients (row*d+col))
    (x (NativeDensityCell.replaceBits k col u.targets))) (0,0)

theorem exact_dense_cell (n k : Nat) (u : Dense Rat) (x : Nat → Rat × Rat)
    (lane : k < 2^n) : sourceCell exactOps n u x k = some (k, exactCell u x k) := by
  simp only [sourceCell, exactOps, NativeUnitary.execute, lane, ↓reduceIte, exactCell,
    NativeUnitary.locations, UnitaryProof.packed, UnitaryProof.column_replacement, NativeUnitary.update]
  rfl

private def fiber (n : Nat) (targets : List Nat) (b : Nat) : List Nat :=
  (List.range (2^n)).filter (fun basis => Measurement.pack basis targets == b)

def jointMass (n : Nat) (u : Dense Rat) (ψ : Nat → Rat × Rat)
    (aTargets bTargets : List Nat) (a b : Nat) : Rat :=
  ((fiber n bTargets b).map
    (fun k => MidMeasurement.norm (exactCell u (projectedRat ψ aTargets a) k))).sum

-- Exact reading of the same generated dense kernel is a sufficient bridge
-- to the joint Born law. Physical binary32 operations are not assumed exact.
theorem exact_bins_from_generated_cells (n : Nat) (u : Dense Rat) (ψ : Nat → Rat × Rat)
    (aTargets bTargets : List Nat) (a b : Nat) :
    ((fiber n bTargets b).map fun k =>
      MidMeasurement.norm (((sourceCell exactOps n u (projectedRat ψ aTargets a) k).map Prod.snd)
        |>.getD (0,0))).sum = jointMass n u ψ aTargets bTargets a b := by
  unfold jointMass
  congr 1
  apply List.map_congr_left
  intro k member
  have lane : k < 2^n := List.mem_range.mp (List.mem_filter.mp member).1
  simp [exact_dense_cell _ _ _ _ lane]

private theorem exact_cell_scale (u : Dense Rat) (x : Nat → Rat × Rat) (s : Rat) (k : Nat) :
    exactCell u (fun k => scaleRow s (x k)) k = scaleRow s (exactCell u x k) := by
  unfold exactCell
  let d := 2^u.targets.length
  let row := NativeDensityCell.extractBits k u.targets
  have hs (l : List Nat) (acc : Rat × Rat) :
      l.foldl (fun a col => exactStep a (u.coefficients (row*d+col))
        (scaleRow s (x (NativeDensityCell.replaceBits k col u.targets)))) (scaleRow s acc) =
      scaleRow s (l.foldl (fun a col => exactStep a (u.coefficients (row*d+col))
        (x (NativeDensityCell.replaceBits k col u.targets))) acc) := by
    induction l generalizing acc with
    | nil => rfl
    | cons c t ih =>
      simp only [List.foldl_cons]
      rw [← ih]
      congr 1
      simp only [exactStep, scaleRow, Prod.mk.injEq]
      grind
  have neutral : scaleRow s (0,0) = (0,0) := by simp [scaleRow, Rat.mul_zero]
  simpa only [neutral] using hs (List.range d) (0,0)

-- If the *same* A branch mass p fixes the normalization scale, the exact
-- conditional output mass times p is the unnormalized joint mass. No
-- division on invalid/non-positive branches is specified here.
theorem exact_conditioned_fiber (n : Nat) (u : Dense Rat) (ψ : Nat → Rat × Rat)
    (aTargets bTargets : List Nat) (a b : Nat) (s p : Rat) (normalized : s*s*p = 1) :
    p * ((fiber n bTargets b).map (fun k =>
      MidMeasurement.norm (exactCell u (fun j => scaleRow s (projectedRat ψ aTargets a j)) k))).sum =
      jointMass n u ψ aTargets bTargets a b := by
  unfold jointMass
  generalize fiber n bTargets b = keys
  induction keys with
  | nil => simp [Rat.mul_zero]
  | cons k rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [Rat.mul_add, ih, exact_cell_scale]
    congr 1
    obtain ⟨re, im⟩ := exactCell u (projectedRat ψ aTargets a) k
    simp only [MidMeasurement.norm, scaleRow]
    grind

theorem generated_conditional (n : Nat) (u : Dense Rat) (ψ : Nat → Rat × Rat)
    (aTargets bTargets : List Nat) (a b : Nat) (s : Rat)
    (normalized : s*s*MidMeasurement.mass (fun k => Measurement.pack k aTargets)
      ((List.range (2^n)).map fun k => (k, ψ k)) a = 1) :
    let p := MidMeasurement.mass (fun k => Measurement.pack k aTargets)
      ((List.range (2^n)).map fun k => (k, ψ k)) a
    p * ((fiber n bTargets b).map fun k =>
      MidMeasurement.norm (((sourceCell exactOps n u (fun j => scaleRow s (projectedRat ψ aTargets a j)) k)
        |>.map Prod.snd).getD (0,0))).sum =
      jointMass n u ψ aTargets bTargets a b := by
  dsimp only
  have same : (fiber n bTargets b).map (fun k =>
      MidMeasurement.norm (((sourceCell exactOps n u (fun j => scaleRow s (projectedRat ψ aTargets a j)) k)
        |>.map Prod.snd).getD (0,0))) =
      (fiber n bTargets b).map (fun k =>
        MidMeasurement.norm (exactCell u (fun j => scaleRow s (projectedRat ψ aTargets a j)) k)) := by
    apply List.map_congr_left
    intro k held
    have lane : k < 2^n := List.mem_range.mp (List.mem_filter.mp held).1
    simp [exact_dense_cell _ _ _ _ lane]
  rw [same]
  exact exact_conditioned_fiber _ _ _ _ _ _ _ _ _ normalized

structure DenseShot (E : Type) where
  n : Nat
  first : GpuShotDescriptor.Descriptor
  second : GpuShotDescriptor.Descriptor
  start : Shot Plane Register
  unitary : Dense Word
  ops : Ops Word
  firstBasis : Nat
  firstScale : Word → Word
  secondScale : Nat → Word → Word
  cut : Cut
  staleFirst : Nat
  staleSecond : Nat
  unavailable : E

def DenseShot.at (job : DenseShot E) : Location := ⟨0, 2^job.n⟩

def postA (job : DenseShot E) : Planes :=
  let a := Measurement.pack job.firstBasis job.first.1
  let collapse plane := collapsePlane job.firstScale plane job.first.1 a 0 (2^job.n)
  (collapse job.start.read.1.1, collapse job.start.read.1.2)

def afterDense (job : DenseShot E) (planes : Planes) : Planes :=
  let input k := (planes.1 k, planes.2 k)
  let cell k := ((sourceCell job.ops job.n job.unitary input k).map Prod.snd).getD (input k)
  (fun k => (cell k).1, fun k => (cell k).2)

def referenceDense (job : DenseShot E) (planes : Planes) : Planes :=
  let input k := (planes.1 k, planes.2 k)
  let cell k := if k < 2^job.n then positioned job.ops job.unitary k input else input k
  (fun k => (cell k).1, fun k => (cell k).2)

theorem dense_matches (job : DenseShot E) (planes : Planes) (ordered : job.unitary.targets.Nodup) :
    afterDense job planes = referenceDense job planes := by
  have lanes (k : Nat) : ((sourceCell job.ops job.n job.unitary (fun k => (planes.1 k, planes.2 k)) k)
      |>.map Prod.snd).getD (planes.1 k, planes.2 k) =
      if k < 2^job.n then positioned job.ops job.unitary k (fun k => (planes.1 k, planes.2 k))
        else (planes.1 k, planes.2 k) := by
    by_cases on : k < 2^job.n
    · simp [same_dense_row _ _ _ _ _ ordered on, on]
    · simp [sourceCell, NativeUnitary.execute, on]
  exact Prod.ext (funext fun k => congrArg Prod.fst (lanes k))
    (funext fun k => congrArg Prod.snd (lanes k))

-- Narrow B uses the actual kernel's stored component order. Selection uses
-- the declared reached cut; the bin's representative is not another draw.
def bins (job : DenseShot E) (row : Planes) (targets : List Nat) : List Nat :=
  (List.range (2^targets.length)).map fun bin =>
    MidFloat.mass job.cut.round (MidFloat.squares
      (narrowComponents job.cut.magnitude row.1 row.2 targets job.n (2^job.n) 0 bin))

def select (job : DenseShot E) (weights targets : List Nat) : Except E (Nat × (Word → Word)) :=
  let total := weights.foldl (MidFloat.addWeight job.cut.round) 0
  match MidFloat.scan job.cut.round (job.cut.narrowThreshold total) 0 0 weights with
  | some bin =>
    match ((List.range (2^job.n)).filter fun k => Measurement.pack k targets == bin).head? with
    | none => .error job.unavailable
    | some k => .ok (k, job.secondScale bin)
  | none => .error job.unavailable

def reachedBins (job : DenseShot E) (current : Planes) (targets : List Nat) : List Nat :=
  bins job (CudaDenseBank.reached current (postA job)) targets

theorem same_B_bins (job : DenseShot E) (ordered : job.unitary.targets.Nodup) :
    reachedBins job (afterDense job (postA job)) job.second.1 =
      bins job (referenceDense job (postA job)) job.second.1 := by
  rw [reachedBins, CudaDenseBank.reached_current, dense_matches _ _ ordered]

def firstEvent (job : DenseShot E) : Event E :=
  .measure job.first (fun _ _ => .ok (job.firstBasis, job.firstScale)) job.staleFirst

def events (job : DenseShot E) : List (Event E) :=
  [firstEvent job,
   .gate (some job.unitary.targets.length) (fun input => .ok (afterDense job input)),
   .measure job.second (fun row targets => select job (reachedBins job row targets) targets)
     job.staleSecond]

def committed (job : DenseShot E) : Except E Register :=
  (run .cuda job.at job.unavailable (events job) job.start).map Prod.snd

def reference (job : DenseShot E) : Except E Register := do
  let (endBasis, _) ← select job (bins job (referenceDense job (postA job)) job.second.1) job.second.1
  pure ((physicalWrites job.firstBasis job.first.1 job.first.2 ++
    physicalWrites endBasis job.second.1 job.second.2).foldl MidMeasurement.writeRegister
      job.start.classical)

def DenseShot.Ready (job : DenseShot E) : Prop :=
  job.start.reOwner = job.start.imOwner ∧ Accepted job.first ∧ Accepted job.second ∧
    job.first.1.length ≤ 32 ∧ job.second.1.length ≤ 32 ∧
    2 ≤ job.unitary.targets.length ∧ job.unitary.targets.Nodup ∧
    (∀ q ∈ job.unitary.targets, q < job.n) ∧ job.firstBasis < 2^job.n ∧
    job.first.1.Nodup ∧ job.second.1.Nodup ∧
    (∀ q ∈ job.first.1 ++ job.second.1, q < job.n) ∧
    (∀ c ∈ job.first.2 ++ job.second.2, c / 32 < job.start.classical.length)

theorem same_register (job : DenseShot E) (ready : job.Ready) : committed job = reference job := by
  obtain ⟨paired, a, b, _, _, _, targets, _⟩ := ready
  have admittedEvents : ∀ event ∈ events job, admitted event := by
    intro event member
    simp only [events, List.mem_cons, List.not_mem_nil, or_false] at member
    rcases member with rfl | rfl | rfl
    · exact a
    · trivial
    · exact b
  unfold committed
  rw [actual_prefix_feeds_next .cuda _ _ _ _ paired admittedEvents]
  simp only [events, firstEvent, List.foldlM_cons, List.foldlM_nil, expectedStep,
    GpuMixedReplay.reference, Bind.bind, Except.bind, Pure.pure, Except.pure,
    DenseShot.at]
  dsimp only [Except.map]
  have same := same_B_bins job targets
  simp only [postA] at same
  rw [same]
  cases h : select job (bins job (referenceDense job (postA job)) job.second.1) job.second.1 with
  | error err =>
    simp only [postA] at h
    simp [h, reference, postA]
    rfl
  | ok pair =>
    obtain ⟨endBasis, scale⟩ := pair
    simp only [postA, Shot.read] at h
    simp [h, reference, List.foldl_append, postA, Shot.read]
    rfl

abbrev Counts := List (Nat × Nat)
abbrev HostShot := GpuShotPublication.Shot

def fromRegisters (rows : List Register) : Counts :=
  ((rows.map WideRank.nativeLimbs).foldl (fun table key => MidMeasurement.sourceCudaRow key table) []
    ).map fun (key, count) => (sourceKey 0 0 key, count)

-- Independent public specification: form the positional integer for each
-- original register before counting, rather than remapping a native table.
def registerKey : Register → Nat
  | [] => 0
  | low :: high => low.toNat + 2^32 * registerKey high

def referenceCounts (rows : List Register) : Counts :=
  ShotHistogram.aggregate (rows.map registerKey)

private theorem registerPairs_cons (low high : Word) (tail : Register) :
    WideRank.registerPairs (low :: high :: tail) =
      (low.toNat, high.toNat) :: WideRank.registerPairs tail := by
  unfold WideRank.registerPairs
  have lengthPair : ((low :: high :: tail).length + 1) / 2 = (tail.length + 1) / 2 + 1 := by
    simp only [List.length_cons]
    omega
  rw [lengthPair, List.range_succ_eq_map]
  simp only [List.map_cons, List.map_map, Nat.mul_zero, Nat.zero_add]
  congr 1

private theorem physical_positional (rows : Register) :
    MetalWire.positional32 (WideRank.registerPairs rows) = registerKey rows := by
  match rows with
  | [] => rfl
  | [lo] => simp [WideRank.registerPairs, MetalWire.positional32, registerKey]
  | lo :: hi :: tail =>
    rw [registerPairs_cons, MetalWire.positional32, physical_positional tail]
    rfl

theorem positional_full_key (row : Register) : WideRank.publicKey row = registerKey row := by
  rw [← physical_positional]
  apply MetalWire.actual_words_to_public_key
  intro pair mem
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp mem
  exact ⟨BitVec.isLt _, BitVec.isLt _⟩

private def exportRows (table : List (List Nat × Nat)) : Counts :=
  table.map fun (key, count) => (sourceKey 0 0 key, count)

private def ValidKey (width : Nat) (key : List Nat) : Prop :=
  key.length = width ∧ ∀ word ∈ key, word < 2^64

private theorem export_record (width : Nat) (key : List Nat) (table : List (List Nat × Nat))
    (validKey : ValidKey width key) (valid : ∀ k ∈ table.map Prod.fst, ValidKey width k) :
    exportRows (ShotHistogram.record key table) =
      ShotHistogram.record (sourceKey 0 0 key) (exportRows table) := by
  induction table with
  | nil => rfl
  | cons row tail ih =>
    obtain ⟨k,v⟩ := row
    have good := valid k (by simp)
    have rest (x : List Nat) (h : x ∈ tail.map Prod.fst) : ValidKey width x := valid x (by simp [h])
    have same : sourceKey 0 0 k = sourceKey 0 0 key ↔ k = key :=
      ⟨python_count_key_injective_of_same_width k key (good.1.trans validKey.1.symm) good.2 validKey.2,
        fun h => congrArg (sourceKey 0 0) h⟩
    by_cases eq : k = key
    · subst key
      simp [exportRows, ShotHistogram.record]
    · simp only [ShotHistogram.record, ite_eq_right eq, exportRows, List.map_cons,
        ite_eq_right (fun h => eq (same.mp h))]
      exact congrArg _ (ih rest)

private theorem export_fold (width : Nat) (keys : List (List Nat)) (table : List (List Nat × Nat))
    (validKeys : ∀ k ∈ keys, ValidKey width k)
    (validTable : ∀ k ∈ table.map Prod.fst, ValidKey width k) :
    exportRows (keys.foldl (fun rs key => ShotHistogram.record key rs) table) =
      (keys.map (sourceKey 0 0)).foldl (fun rs key => ShotHistogram.record key rs) (exportRows table) := by
  induction keys generalizing table with
  | nil => rfl
  | cons key tail ih =>
    have keyOk := validKeys key (by simp)
    simp only [List.map_cons, List.foldl_cons]
    rw [← export_record _ _ _ keyOk validTable]
    apply ih _ (fun k hk => validKeys k (List.mem_cons_of_mem _ hk))
    intro k hk
    rw [ShotHistogram.record_has_key] at hk
    rcases hk with rfl | old
    · exact keyOk
    · exact validTable k old

theorem from_registers_exact (rows : List Register) (width : Nat)
    (shape : ∀ row ∈ rows, (WideRank.registerPairs row).length = width) :
    fromRegisters rows = referenceCounts rows := by
  let keys := rows.map WideRank.nativeLimbs
  have valid (k : List Nat) (h : k ∈ keys) : ValidKey width k := by
    obtain ⟨row, present, rfl⟩ := List.mem_map.mp h
    refine ⟨by simpa [WideRank.nativeLimbs] using shape row present, ?_⟩
    intro word member
    obtain ⟨⟨lo,hi⟩, pair, rfl⟩ := List.mem_map.mp member
    obtain ⟨_, _, eq⟩ := List.mem_map.mp pair
    injection eq with lower upper
    exact MetalWire.word_is_in_range _ _ (by rw [← lower]; exact BitVec.isLt _)
      (by rw [← upper]; exact BitVec.isLt _)
  have steps : (fun rs k => MidMeasurement.sourceCudaRow k rs) =
      fun rs k => ShotHistogram.record k rs := by
    funext rs k
    exact MidMeasurement.source_cuda_row k rs
  have projection : keys.map (sourceKey 0 0) = rows.map registerKey := by
    rw [List.map_map]
    exact List.map_congr_left fun r _ => positional_full_key r
  unfold fromRegisters referenceCounts
  rw [steps]
  change exportRows (keys.foldl (fun rs k => ShotHistogram.record k rs) []) = _
  rw [export_fold _ _ _ valid (by simp), projection]
  rfl

-- The actual publication operation receives the complete reached table, not
-- an empty sentinel followed by a detached success. A local model error
-- never publishes a table, and the original host error still takes priority.
def publicResult (jobs : List (DenseShot E × HostShot)) :
    Except GpuShotPublication.ErrorView (Except E Counts) :=
  match jobs.mapM (fun pair => committed pair.1) with
  | .error e => (GpuShotPublication.cudaPublish (jobs.map Prod.snd) ([] : Counts)).map
      (fun _ => .error e)
  | .ok rows => (GpuShotPublication.cudaPublish (jobs.map Prod.snd) (fromRegisters rows)).map Except.ok

private theorem list_success_length (f : A → Except E B) (inputs : List A) (rows : List B)
    (ok : inputs.mapM f = .ok rows) : rows.length = inputs.length := by
  induction inputs generalizing rows with
  | nil => cases ok; rfl
  | cons first later ih =>
    simp only [List.mapM_cons, Bind.bind, Except.bind, Pure.pure, Except.pure] at ok
    cases head : f first <;> cases tail : List.mapM f later <;>
      simp only [head, tail, Except.ok.injEq, reduceCtorEq] at ok
    subst rows
    simp [ih _ tail]

private theorem all_host_shots (reports : List HostShot)
    (passed : ∀ s ∈ reports, (GpuShotPublication.observedShot s).2 = .ok ()) :
    GpuShotPublication.cudaShots reports = .ok () := by
  induction reports with
  | nil => rfl
  | cons first rest ih =>
    simp [GpuShotPublication.cudaShots, passed first (by simp), Bind.bind, Except.bind,
      ih (fun s hs => passed s (List.mem_cons_of_mem _ hs))]

theorem public_success_all (jobs : List (DenseShot E × HostShot)) (rows : List Register) (width : Nat)
    (ready : ∀ pair ∈ jobs, pair.1.Ready)
    (accepted : (jobs.mapM fun pair => reference pair.1) = .ok rows)
    (shape : ∀ row ∈ rows, (WideRank.registerPairs row).length = width)
    (passed : ∀ pair ∈ jobs, (GpuShotPublication.observedShot pair.2).2 = .ok ()) :
    publicResult jobs = .ok (.ok (referenceCounts rows)) ∧
    ((referenceCounts rows).map Prod.fst).Nodup ∧
    ((referenceCounts rows).map Prod.snd).sum = jobs.length ∧
    ∀ key, ShotHistogram.lookup key (referenceCounts rows) = ((rows.map registerKey).filter (· = key)).length := by
  have same : (jobs.mapM fun pair => committed pair.1) = (jobs.mapM fun pair => reference pair.1) := by
    clear accepted shape passed rows width
    induction jobs with
    | nil => rfl
    | cons h t ih =>
      have rest : ∀ j ∈ t, j.1.Ready := fun j p => ready j (List.mem_cons_of_mem _ p)
      simp only [List.mapM_cons, same_register _ (ready h (by simp)), ih rest]
  have checks := all_host_shots (jobs.map Prod.snd) (by
    intro report mem
    obtain ⟨pair, present, rfl⟩ := List.mem_map.mp mem
    exact passed pair present)
  have len := list_success_length (fun pair => reference pair.1) jobs rows accepted
  refine ⟨?_, ShotHistogram.aggregate_unique _, ?_, fun key => ShotHistogram.count_shots key _⟩
  · unfold publicResult
    rw [same, accepted]
    change (GpuShotPublication.cudaPublish (jobs.map Prod.snd) (fromRegisters rows)).map Except.ok = _
    rw [from_registers_exact _ width shape]
    simp [GpuShotPublication.cudaPublish, checks, GpuShotPublication.publish, Except.map]
  · simpa [referenceCounts] using (ShotHistogram.all_shots (rows.map registerKey)).trans
      (by simpa using len)

-- This separate ordinary consumer names the success payload itself, so it
-- cannot be weakened by changing a shared comparison or counting helper.
example (jobs : List (DenseShot E × HostShot)) (rows : List Register) (width : Nat)
    (result : Counts) (ready : ∀ pair ∈ jobs, pair.1.Ready)
    (accepted : (jobs.mapM fun pair => reference pair.1) = .ok rows)
    (shape : ∀ row ∈ rows, (WideRank.registerPairs row).length = width)
    (passed : ∀ pair ∈ jobs, (GpuShotPublication.observedShot pair.2).2 = .ok ())
    (delivered : publicResult jobs = .ok (.ok result)) :
    ((result.map Prod.fst).Nodup) ∧ (result.map Prod.snd).sum = jobs.length ∧
      ∀ key, ShotHistogram.lookup key result = ((rows.map registerKey).filter (· = key)).length := by
  obtain ⟨publication, unique, total, counts⟩ := public_success_all jobs rows width ready accepted shape passed
  rw [delivered] at publication
  cases publication
  exact ⟨unique,total,counts⟩

theorem public_first_observed (jobs : List (DenseShot E × HostShot))
    (earlier later : List HostShot) (shot : HostShot)
    (before after : List String) (phase : String) (fault : GpuShotPublication.Fault)
    (reportOrder : jobs.map Prod.snd = earlier ++ shot :: later)
    (prior : ∀ s ∈ earlier, (GpuShotPublication.observedShot s).2 = .ok ())
    (ordered : ActualGpuShotPublication.cudaStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, GpuShotPublication.checkStatus shot.1 shot.2 step = .ok ())
    (failed : GpuShotPublication.checkStatus shot.1 shot.2 phase = .error fault) :
    publicResult jobs = .error (GpuShotPublication.publicError fault) := by
  unfold publicResult
  rw [reportOrder]
  cases jobs.mapM (fun pair => committed pair.1) with
  | error e =>
    change (GpuShotPublication.cudaPublish (earlier ++ shot :: later) ([] : Counts)).map
      (fun _ => Except.error e) = _
    rw [GpuShotPublication.cuda_public_first_failure _ _ _ _ _ _ _ _ prior ordered passed failed]
    rfl
  | ok rows =>
    change (GpuShotPublication.cudaPublish (earlier ++ shot :: later) (fromRegisters rows)).map Except.ok = _
    rw [GpuShotPublication.cuda_public_first_failure _ _ _ _ _ _ _ _ prior ordered passed failed]
    rfl

-- Fixed public contract for the actual first reached failure. The right
-- side is deliberately not computed by the same outward-error helper;
-- equality to an error constructor also excludes all partial counts.
example (jobs : List (DenseShot E × HostShot))
    (earlier later : List HostShot) (shot : HostShot)
    (before after : List String) (phase : String) (fault : GpuShotPublication.Fault)
    (reportOrder : jobs.map Prod.snd = earlier ++ shot :: later)
    (prior : ∀ s ∈ earlier, (GpuShotPublication.observedShot s).2 = .ok ())
    (ordered : ActualGpuShotPublication.cudaStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, GpuShotPublication.checkStatus shot.1 shot.2 step = .ok ())
    (failed : GpuShotPublication.checkStatus shot.1 shot.2 phase = .error fault) :
    publicResult jobs = .error (match fault with
      | .backend => ⟨"backend_execution_failed", "runtime", none, none⟩
      | .allocation requested => ⟨"resource_allocation_failed", "resource", some requested, none⟩
      | .quota requested limit => ⟨"resource_limit_exceeded", "resource", some requested, some limit⟩) := by
  have first := public_first_observed jobs earlier later shot before after phase fault
    reportOrder prior ordered passed failed
  cases fault with
  | backend => exact first.trans (congrArg Except.error (GpuShotPublication.preserves_public_error 0 0).1)
  | allocation requested =>
    exact first.trans (congrArg Except.error (GpuShotPublication.preserves_public_error requested 0).2.1)
  | quota requested limit =>
    exact first.trans (congrArg Except.error (GpuShotPublication.preserves_public_error requested limit).2.2)

-- Tiny symbolic witness: i·SWAP sends |01> to i|10>; A records q0 in c65,
-- B records q1 in c129. Stale and current both have total mass 1.
private def witness : DenseShot Unit where
  n := 2
  first := ([0], [65])
  second := ([1], [129])
  start := ⟨false, false, (fun _ k => if k = 1 then 1 else 0), fun _ _ => 0, [0,0,0,0,0]⟩
  unitary := ⟨[0,1], fun entry =>
    let permuted := [0,2,1,3][entry % 4]?.getD 0
    (0, if entry / 4 = permuted then 1 else 0)⟩
  ops := ⟨0,(·+·),(·-·),(·*·)⟩
  firstBasis := 1
  firstScale := id
  secondScale := fun _ => id
  cut := ⟨id, BitVec.toNat, fun _ => 0, fun a x y => a+x*y, 0⟩
  staleFirst := 0
  staleSecond := 0
  unavailable := ()

set_option maxRecDepth 4096 in
example :
    reachedBins witness (afterDense witness (postA witness)) witness.second.1 = [0,1] ∧
    bins witness (postA witness) witness.second.1 = [1,0] ∧
    (committed witness).toOption.map WideRank.publicKey = some (2^129 + 2^65) := by decide +kernel

-- The ordinary success consumer also observes a duplicate high key.
private def happy : HostShot := (fun _ => .ok (), 0)

set_option maxRecDepth 4096 in
example :
    (publicResult [(witness, happy), (witness, happy)]).toOption.bind Except.toOption =
      some [(2^129 + 2^65, 2)] := by decide +kernel

-- Existing typed bin and paired launch operands are used by the same lane.
example : ActualGpuShotTrajectory.cudaProbability = ["re", "im", "bins", "targets"] ∧
    ActualGpuShotHandoff.cudaCollapse = ["re", "im", "choice", "bins", "targets"] :=
  ⟨rfl,rfl⟩

#print axioms exact_bins_from_generated_cells
#print axioms exact_conditioned_fiber
#print axioms generated_conditional
#print axioms same_register
#print axioms from_registers_exact
#print axioms public_success_all
#print axioms public_first_observed
end CudaDenseBetween
