import AdjacentConditional
import SeedCoordinates

namespace MixedSeed
open GpuAdjacentConditional GpuMixedReplay GpuMeasurementReplay GpuShotTrajectory
open GpuShotDescriptor

-- Local finite f32 primitives. Scale receives the stored mass of the
-- selected bin (narrow square units or wide dyadic units), never a rank.
structure Arithmetic where
  magnitude : Word → Nat
  round : Nat → Nat
  law : MidFloat.MassRound round
  tick : Nat → Nat
  product : Nat → Nat
  fma : WideProbability.Fma
  scale : Bool → Nat → Word → Word

structure Request where
  seed : BitVec 64
  shots : Nat
  n : Nat
  stride : Nat
  words : Nat
  fp : Arithmetic

def layout (r : Request) (b : Backend) (s : Nat) : Layout :=
  match b with
  | .metal => ⟨64, r.n, r.shots, r.stride, s⟩
  | .cuda => ⟨64, r.n, 1, 2^r.n, 0⟩

def cut (r : Request) (b : Backend) (s i : Nat) : Cut :=
  let (lo, hi) := splitSeed r.seed
  let shot := BitVec.ofNat 32 s
  let ordinal := BitVec.ofNat 32 i
  let coord := match b with
    | .metal => sourceNarrowMetalShot shot
    | .cuda => sourceNarrowCudaShot shot
  let narrow := MidMeasurement.sourceStream lo hi coord ordinal
  let wide := match b with
    | .metal => raw r.seed (metalBase shot) 0 ordinal
    | .cuda => raw r.seed (cudaBase shot) 0 ordinal
  let ticks := min (MidSamplingLaw.rngSize - 256) (r.fp.tick (MidMeasurement.sourceRawTicks narrow.toNat))
  ⟨r.fp.round, r.fp.magnitude, fun total => r.fp.product (ticks * total), r.fp.fma, wide⟩

def logical (r : Request) (s i : Nat) : Cut :=
  let lo := r.seed.extractLsb' 0 32
  let hi := r.seed.extractLsb' 32 32
  let shot := BitVec.ofNat 32 s
  let ordinal := BitVec.ofNat 32 i
  ⟨r.fp.round, r.fp.magnitude, fun total => r.fp.product
    (MidSamplingLaw.draw r.fp.tick (WideDraw.high lo hi shot ordinal).toNat * total),
    r.fp.fma, WideDraw.draw lo hi shot ordinal⟩

theorem same_coordinates (r : Request) (b : Backend) (s i : Nat) :
    cut r b s i = logical r s i := by
  have ticks (x : Nat) : min (MidSamplingLaw.rngSize - 256) (r.fp.tick (MidMeasurement.sourceRawTicks x)) =
      MidSamplingLaw.draw r.fp.tick x := by
    exact congrArg (fun n => min (MidSamplingLaw.rngSize - 256) (r.fp.tick n))
      ((MidMeasurement.source_ticks x).trans (MidSamplingLaw.wordDraw_exact x).symm)
  have high : MidMeasurement.sourceStream = WideDraw.high := rfl
  cases b <;> simp [cut, logical, splitSeed, sourceNarrowMetalShot, sourceNarrowCudaShot, sourceBatchShot,
    metalBase, cudaBase, actual_draw, high, ticks]

-- Independent half-open intervals, including empty intervals at zero bins.
def intervals (round : Nat → Nat) (t start : Nat) : List Nat → Option Nat
  | [] => none
  | w :: rest =>
    let stop := round (start + w)
    if start ≤ t ∧ t < stop then some 0
    else (intervals round t stop rest).map Nat.succ

theorem rounded_scan (a : Arithmetic) (t start index : Nat) (ws : List Nat)
    (fixed : a.round start = start) (inside : start ≤ t) :
    MidFloat.scan a.round t start index ws =
      (intervals a.round t start ws).map (index + ·) := by
  induction ws generalizing start index with
  | nil => rfl
  | cons w ws ih =>
    by_cases zero : w = 0
    · simp [MidFloat.scan, intervals, zero, fixed, inside, Nat.not_lt.mpr inside, ih start (index+1) fixed inside,
        Function.comp_def, Nat.add_assoc, Nat.add_comm 1]
    by_cases hit : t < a.round (start+w)
    · simp [MidFloat.scan, intervals, MidFloat.addWeight, zero, inside, hit]
    · simp [MidFloat.scan, intervals, MidFloat.addWeight, zero, hit,
        ih _ (index+1) (a.law.stable _) (Nat.le_of_not_gt hit),
        Function.comp_def, Nat.add_assoc, Nat.add_comm 1]

structure MeasurementOp where
  d : Descriptor
  stale : Nat
  tree : WideRank.Blocks
  accepted : Accepted d
  ordered : 32 < d.1.length → tree.binsInOrder = List.range (2^d.1.length)

abbrev Planes := Plane × Plane

def observed (c : Cut) (l : Layout) (p : Planes) (ts : List Nat) :=
  reachedBin c p.1 p.2 l ts

def selectBin (device : Bool) (c : Cut) (m : MeasurementOp)
    (bins : Nat → Option Nat) : Option Nat :=
  ((List.range (2^m.d.1.length)).mapM bins).bind fun ws =>
    if m.d.1.length ≤ 32 then
      let t := c.narrowThreshold (MidFloat.mass c.round ws)
      if device then MidFloat.scan c.round t 0 0 ws else intervals c.round t 0 ws
    else if device then wideFromStored c.wideDraw m.tree bins ws else wideChoice c.wideDraw ws

set_option exponentiation.threshold 512 in
theorem same_selection (c : Cut) (a : Arithmetic) (round : c.round = a.round)
    (m : MeasurementOp) (p : Planes) (l : Layout) :
    let bins := observed c l p m.d.1
    selectBin true c m bins = selectBin false c m bins := by
  intro bins
  unfold selectBin
  cases decoded : (List.range (2^m.d.1.length)).mapM bins with
  | none => rfl
  | some ws =>
    simp only [Option.bind_some, Bool.false_eq_true, ↓reduceIte]
    by_cases narrow : m.d.1.length ≤ 32
    · simp only [narrow, ↓reduceIte]
      rw [round]
      simpa using rounded_scan a (c.narrowThreshold (MidFloat.mass a.round ws))
        0 0 ws (a.law.tinyZero 0 (Nat.zero_le _)) (Nat.zero_le _)
    simp only [narrow, ↓reduceIte]
    apply same_reached_tree _ _ _ _ (by rwa [m.ordered (by omega)])
    have support := decoded_row _ _ _ decoded
    have size := congrArg List.length support.1
    simp only [List.length_map, List.length_range] at size
    rw [show WideRank.radix^ActualWideRank.limbs = 2^352 from rfl]
    apply WideGrid.massWordsFit
    · rw [← size]
      exact Nat.pow_le_pow_right (by decide) (Nat.le_of_lt_succ m.accepted.2.1)
    intro mass present
    obtain ⟨q, _, h⟩ := support.2 mass present
    simp only [bins, observed, reachedBin, narrow, ↓reduceIte, WideRank.evaluatedMass] at h
    obtain ⟨word, _, atWord⟩ := Option.bind_eq_some_iff.mp h
    exact WideProbability.dyadic_fits word _ (by rwa [← WideRank.sourceBinMass_exact])

-- Unit marks an unavailable local success witness. Only host observations
-- below can produce a public error.
def finish (a : Arithmetic) (l : Layout) (ts : List Nat) (bins : Nat → Option Nat)
    (picked : Option Nat) : Except Unit (Nat × (Word → Word)) :=
  match picked with
  | none => .error ()
  | some k =>
    match bins k, (secondFiber l.n ts k).head? with
    | some (w+1), some basis => .ok (basis, a.scale (decide (32 < ts.length)) (w+1))
    | _, _ => .error ()

theorem selected_fiber (a : Arithmetic) (l : Layout) (ts : List Nat)
    (bins : Nat → Option Nat) (picked : Option Nat) (basis : Nat) (scale : Word → Word)
    (ok : finish a l ts bins picked = .ok (basis, scale)) :
    let k := Measurement.pack basis ts
    picked = some k ∧ ∃ w, bins k = some (w+1) ∧ scale = a.scale (decide (32 < ts.length)) (w+1) := by
  unfold finish at ok
  split at ok
  · contradiction
  next k =>
    split at ok
    next w b mass head =>
      cases ok
      have hit : Measurement.pack basis ts = k := by
        simpa [secondFiber] using (List.mem_filter.mp (List.mem_of_head? head)).2
      simp only [hit]
      exact ⟨trivial, w, mass, rfl⟩
    · contradiction

def choose (device : Bool) (r : Request) (l : Layout) (c : Cut) (m : MeasurementOp) :
    Selector Unit := fun p ts =>
  if ts = m.d.1 then
    let bins := observed c l p m.d.1
    finish r.fp l ts bins (selectBin device c m bins)
  else .error ()

-- The basis consumed by MixedReplay must realize the independent cut.
-- In particular a shared, constant representative would break this claim.
theorem actual_choice (r : Request) (b : Backend) (s i : Nat) (m : MeasurementOp)
    (p : Planes) (basis : Nat) (scale : Word → Word)
    (ok : choose true r (layout r b s) (cut r b s i) m p m.d.1 = .ok (basis, scale)) :
    let bins := observed (logical r s i) (layout r b s) p m.d.1
    let k := Measurement.pack basis m.d.1
    selectBin false (logical r s i) m bins = some k ∧
      ∃ w, bins k = some (w+1) ∧ scale = r.fp.scale (decide (32 < m.d.1.length)) (w+1) := by
  rw [same_coordinates] at ok
  simp only [choose, ↓reduceIte, same_selection (logical r s i) r.fp rfl m p (layout r b s)] at ok
  exact selected_fiber _ _ _ _ _ _ _ ok

inductive Op where
  | gate (arity : Option Nat) (step : Layout → Planes → Except Unit Planes)
  | measure (m : MeasurementOp)

def measured : Op → Bool
  | .gate .. => false
  | .measure .. => true

def counter : Backend → Nat × Nat
  | .metal => metalCounter
  | .cuda => cudaCounter

theorem counter_source (b : Backend) : counter b = (0, 1) := by cases b <;> rfl

def schedule (r : Request) (b : Backend) (s i : Nat) : List Op → List (Event Unit)
  | [] => []
  | .gate k f :: rest => .gate k (f (layout r b s)) :: schedule r b s i rest
  | .measure m :: rest =>
    .measure m.d (choose true r (layout r b s) (cut r b s i) m) m.stale ::
      schedule r b s (i+(counter b).2) rest

def specification (r : Request) (b : Backend) (s : Nat) (prior : List Op) :
    List Op → List (Event Unit)
  | [] => []
  | .gate k f :: rest => .gate k (f (layout r b s)) ::
      specification r b s (prior ++ [.gate k f]) rest
  | .measure m :: rest =>
    .measure m.d (choose false r (layout r b s) (logical r s (prior.countP measured)) m) m.stale ::
      specification r b s (prior ++ [.measure m]) rest

theorem same_schedule (r : Request) (b : Backend) (s : Nat) (prior ops : List Op) :
    schedule r b s (prior.countP measured) ops = specification r b s prior ops := by
  induction ops generalizing prior with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | gate k f =>
      simp only [schedule, specification, ← ih, List.countP_append, List.countP_cons,
        measured, List.countP_nil, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    | measure m =>
      have one (i : Nat) : choose true r (layout r b s) (cut r b s i) m =
          choose false r (layout r b s) (logical r s i) m := by
        rw [same_coordinates]
        funext p ts
        unfold choose
        simp only [same_selection (logical r s i) r.fp rfl m p (layout r b s)]
      simp [schedule, specification, ← ih, measured, one, counter_source]

def position (l : Layout) : Location := ⟨l.shot * l.stride, 2^l.n⟩

def start (r : Request) (l : Layout) : GpuShotTrajectory.Shot Plane Register :=
  ⟨false, false, fun _ addr => if addr = l.shot*l.stride then 0x3f800000 else 0,
    fun _ _ => 0, List.replicate r.words 0⟩

def actualRow (r : Request) (b : Backend) (ops : List Op) (s : Nat) :=
  let l := layout r b s
  run b (position l) () (schedule r b s (counter b).1 ops) (start r l)

def expectedRow (r : Request) (b : Backend) (ops : List Op) (s : Nat) :=
  let l := layout r b s
  (specification r b s [] ops).foldlM (expectedStep (position l)) (start r l).read

theorem same_row (r : Request) (b : Backend) (ops : List Op) (s : Nat) :
    actualRow r b ops s = expectedRow r b ops s := by
  have valid (i : Nat) : ∀ e ∈ schedule r b s i ops, admitted e := by
    induction ops generalizing i with
    | nil => simp [schedule]
    | cons op rest ih =>
      cases op with
      | gate k f => exact List.forall_mem_cons.mpr ⟨trivial, ih i⟩
      | measure m => exact List.forall_mem_cons.mpr ⟨m.accepted, ih _⟩
  unfold actualRow expectedRow
  dsimp only
  rw [counter_source, actual_prefix_feeds_next _ _ _ _ _ rfl (valid 0), ← same_schedule]
  rfl

open GpuShotPublication

inductive Host where
  | metal (effect : Effects) (codes : List Nat)
  | cuda (shots : List GpuShotPublication.Shot)

def Host.backend : Host → Backend
  | .metal .. => .metal
  | .cuda .. => .cuda

def Host.codes : Host → List Nat
  | .metal _ codes => codes
  | .cuda shots => shots.map Prod.snd

def Host.check : Host → Except ErrorView Counts
  | .metal effect codes => metalPublish effect codes []
  | .cuda shots => cudaPublish shots []

private theorem passed_status (effect : Effects) (code : Nat) (phases : List String)
    (status : "status" ∈ phases)
    (ok : (visit (checkStatus effect code) phases).2 = .ok ()) : code = 0 := by
  induction phases with
  | nil => contradiction
  | cons phase rest ih =>
    rw [visit] at ok
    cases h : checkStatus effect code phase <;> rw [h] at ok
    · contradiction
    rcases List.mem_cons.mp status with eq | later
    · subst phase
      by_cases nonzero : code = 0
      · exact nonzero
      simp [checkStatus, nonzero] at h
    · exact ih later ok

private theorem accepted_status (h : Host) (checked : h.check = .ok []) :
    MidMeasurement.sourceMetalOk (h.codes.foldl MidMeasurement.sourceMetalStatus 0) = true := by
  apply (MidMeasurement.source_status _).mpr
  cases h with
  | metal effect codes =>
    simp only [Host.check, metalPublish, publish] at checked
    split at checked
    next ok =>
      have zero := passed_status effect (firstStatus codes) ActualGpuShotPublication.metalStages (by decide) ok
      rw [metal_first_nonzero_row] at zero
      intro code member
      by_cases same : code = 0
      · simp [MidMeasurement.sourceCudaOk, same]
      have existsHit : (codes.find? (· != 0)).isSome := List.find?_isSome.mpr ⟨code, member, by simp [same]⟩
      cases hit : codes.find? (· != 0) with
      | none => simp [hit] at existsHit
      | some k =>
        have nz := List.find?_some hit
        simp [hit] at zero
        simp [zero] at nz
    · contradiction
  | cuda shots =>
    simp only [Host.check, cudaPublish, publish] at checked
    split at checked
    next ok =>
      change ∀ code ∈ shots.map Prod.snd, _
      clear checked
      induction shots with
      | nil => simp
      | cons shot rest ih =>
        rw [cudaShots] at ok
        cases head : (observedShot shot).2 <;> rw [head] at ok
        · contradiction
        have zero := passed_status shot.1 shot.2 ActualGpuShotPublication.cudaStages (by decide) head
        exact List.forall_mem_cons.mpr ⟨by simp [MidMeasurement.sourceCudaOk, zero], ih ok⟩
    · contradiction

def table (b : Backend) (words : List Register) : Counts :=
  fromNative ((regsToKeys words).foldl (fun rows key => match b with
    | .metal => MidMeasurement.sourceMetalRow key rows
    | .cuda => MidMeasurement.sourceCudaRow key rows) [])

def rows (row : Nat → Except Unit LocalRow) (shots : Nat) :=
  (List.range shots).mapM fun s => (row s).map Prod.snd

-- Host errors are authoritative even when a local arithmetic witness
-- does not exist. A short successful receipt cannot publish a prefix.
def publicCounts (h : Host) (r : Request) (ops : List Op) : Option (Except ErrorView Counts) :=
  match h.check with
  | .error e => some (.error e)
  | .ok _ =>
    if h.codes.length = r.shots then
      (rows (actualRow r h.backend ops) r.shots).toOption.map fun words =>
        .ok (table h.backend words)
    else none

private theorem row_count (row : Nat → Except Unit LocalRow) (shots : Nat) (words : List Register)
    (ok : rows row shots = .ok words) : words.length = shots := by
  unfold rows at ok
  generalize eq : List.range shots = xs at ok
  suffices words.length = xs.length by simpa [← eq] using this
  clear eq
  induction xs generalizing words with
  | nil => cases ok; rfl
  | cons s rest ih =>
    rw [List.mapM_cons] at ok
    cases hd : (row s).map Prod.snd <;> rw [hd] at ok
    · contradiction
    cases tail : rest.mapM (fun j => (row j).map Prod.snd) <;> rw [tail] at ok
    · contradiction
    cases ok
    exact congrArg Nat.succ (ih _ tail)

theorem seeded_publication (h : Host) (r : Request) (ops : List Op)
    (shotsFit : r.shots ≤ 2^32) (ordinalsFit : ops.countP measured ≤ 2^32)
    (checked : h.check = .ok []) (covered : h.codes.length = r.shots)
    (words : List Register)
    (completed : rows (expectedRow r h.backend ops) r.shots = .ok words)
    (width : ∀ w ∈ words, (WideRank.registerPairs w).length = (r.words+1)/2) :
    let keys := regsToKeys words
    let hist := ShotHistogram.aggregate keys
    publicCounts h r ops = some (.ok (hist.map fun (key, n) => (positional key, n))) ∧
    (hist.map Prod.snd).sum = r.shots ∧
    (hist.map fun entry => sourceKey 0 0 entry.1).Nodup ∧
    (∀ key, ShotHistogram.lookup key hist = (keys.filter (· = key)).length) ∧
    (∀ w ∈ words, WideRank.publicKey w = MetalWire.positional32 (WideRank.registerPairs w)) ∧
    ∀ s < r.shots, ∀ i < ops.countP measured,
      (BitVec.ofNat 32 s).toNat = s ∧ (BitVec.ofNat 32 i).toNat = i := by
  have len := row_count _ _ _ completed
  have counts := WideRank.public_wide_histogram words h.codes ((r.words+1)/2)
    (by omega) (by omega) width (accepted_status h checked)
  refine ⟨?_, (ShotHistogram.all_shots _).trans (by simpa [regsToKeys] using len),
    counts.2.2.1, counts.2.2.2, fun w _ => positional_key w, ?_⟩
  · have eq : actualRow r h.backend ops = expectedRow r h.backend ops :=
      funext (same_row _ _ _)
    unfold publicCounts
    rw [checked]
    simp only [covered, ↓reduceIte, eq, completed, Except.toOption, Option.map_some]
    have same : table h.backend words = fromNative (ShotHistogram.aggregate (regsToKeys words)) := by
      cases h.backend
      · exact congrArg fromNative counts.1
      · exact congrArg fromNative counts.2.1
    rw [same, sparse_public_positions]
  · intro s hs i hi
    simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hs shotsFit),
      Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hi ordinalsFit), and_self]

theorem metal_refusal (r : Request) (ops : List Op) (effect : Effects) (codes : List Nat)
    (before after : List String) (phase : String) (fault : Fault)
    (order : ActualGpuShotPublication.metalStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus effect (firstStatus codes) step = .ok ())
    (failed : checkStatus effect (firstStatus codes) phase = .error fault) :
    publicCounts (.metal effect codes) r ops = some (.error (publicError fault)) := by
  simp only [publicCounts, Host.check,
    metal_public_first_failure _ _ _ _ _ _ _ order passed failed]

theorem cuda_refusal (r : Request) (ops : List Op) (previous later : List GpuShotPublication.Shot)
    (shot : GpuShotPublication.Shot) (before after : List String) (phase : String) (fault : Fault)
    (prior : ∀ earlier ∈ previous, (observedShot earlier).2 = .ok ())
    (order : ActualGpuShotPublication.cudaStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus shot.1 shot.2 step = .ok ())
    (failed : checkStatus shot.1 shot.2 phase = .error fault) :
    publicCounts (.cuda (previous ++ shot :: later)) r ops = some (.error (publicError fault)) := by
  simp only [publicCounts, Host.check,
    cuda_public_first_failure _ _ _ _ _ _ _ _ prior order passed failed]

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``actual_choice, ``same_row, ``seeded_publication, ``metal_refusal, ``cuda_refusal] do
    let extra := (← Lean.collectAxioms name).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected mixed seed axiom in {name}: {extra.toList}"
  Lean.logInfo "mixed seeded publication: foundation axiom allowlist checked"

end MixedSeed
