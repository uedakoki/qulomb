import SeededTrace
import MidMeasurementSource
import GpuShotPublication
import Lean.Util.CollectAxioms

namespace NarrowSeededPublication
open SeededTrace MidMeasurement GpuShotPublication

-- Host stages and faults are those seen by the real backend. No global GPU
-- stop order and no assumption that a failed kernel leaves its buffers clean.
abbrev Host := (Effects × List Nat) ⊕ List Shot
abbrev Row (V : Type) := V × List Word
inductive Run (V : Type) where
  | gate (apply : V → Except ErrorView V)
  | measure (bins : V → Except ErrorView (List Nat))
      (round tickRound productRound : Nat → Nat) (cbits : List Nat)
      (collapse : V → Nat → Except ErrorView V)

def shotCoordinate (host : Host) (shot : Word) : Word :=
  match host with
  | .inl _ => sourceNarrowMetalShot shot
  | .inr _ => sourceNarrowCudaShot shot

def routedDraw (host : Host) (lo hi : Word) (wide : Bool) (shot ordinal : Word) :
    BitVec 64 :=
  deviceDraw lo hi wide (shotCoordinate host shot) ordinal

-- Reached leaves supply the bins of this state and the finite primitive
-- arithmetic. In particular a complete selected value is not supplied.
def Run.project : Run V → Command (Row V) ErrorView
  | .gate run => .gate fun (state, old) => (run state).map fun next => (next, old)
  | .measure bins round tickRound productRound cbits collapse =>
    .measure false fun raw (state, prior) => do
      let weights ← bins state
      let threshold := productRound (MidSamplingLaw.draw tickRound raw.toNat *
        MidFloat.mass round weights)
      match MidFloat.scan round threshold 0 0 weights with
      | none => .error (publicError .backend)
      | some i =>
        let selected := sourceSelected i
        let next ← collapse state selected
        pure (next, (shotWrites [(selected, cbits)]).foldl writeRegister prior)

def coordinates (shots : Nat) : List Word := (List.range shots).map (BitVec.ofNat 32)

theorem coordinate_at (shots i : Nat) (admitted : shots ≤ 2^32) (inside : i < shots) :
    ((coordinates shots)[i]?).map BitVec.toNat = some i := by
  have fits : i < 2^32 := Nat.lt_of_lt_of_le inside admitted
  simpa [coordinates, inside] using fits

def pairs (words : List Word) : List (Nat × Nat) :=
  (List.range ((words.length + 1) / 2)).map fun i =>
    ((words[2*i]?.getD 0).toNat, (words[2*i+1]?.getD 0).toNat)

private def limbs (words : List Word) : List Nat :=
  (pairs words).map fun (lo, hi) => wireJoin lo hi

private theorem pairs_fit (words : List Word) :
    ∀ pair ∈ pairs words, pair.1 < 2^32 ∧ pair.2 < 2^32 := by
  intro _ h
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp h
  exact ⟨BitVec.isLt _, BitVec.isLt _⟩

private def rowAt (draw : Bool → Word → Word → BitVec 64) (init : Row V)
    (cmds : List (Run V)) (shot : Word) : Except ErrorView (List Word) :=
  (trace draw shot 0 init (cmds.map Run.project)).map Prod.snd

def reached (draw : Bool → Word → Word → BitVec 64) (init : Row V)
    (cmds : List (Run V)) (shots : List Word) : Except ErrorView (List (List Word)) :=
  shots.mapM (rowAt draw init cmds)

-- Finish the checked host receipt and the row for this CUDA shot together.
-- A failed fence/status/read keeps precedence over an unobserved model row.
private def cudaRow (draw : Bool → Word → Word → BitVec 64) (init : Row V)
    (cmds : List (Run V)) (entry : Shot × Word) : Except ErrorView (List Word) :=
  match (observedShot entry.1).2 with
  | .error e => .error (publicError e)
  | .ok () => rowAt draw init cmds entry.2

def nativeRows (host : Host) (words : List (List Word)) : List (List Nat × Nat) :=
  (words.map limbs).foldl (fun counts key =>
    match host with
    | .inl _ => sourceMetalRow key counts
    | .inr _ => sourceCudaRow key counts) []

def checked (host : Host) : Except ErrorView (List Unit) :=
  match host with
  | .inl (effect, codes) => metalPublish effect codes []
  | .inr observed => cudaPublish observed []

def counts (host : Host) (lo hi : Word) (init : Row V) (cmds : List (Run V))
    (shots : Nat) : Except ErrorView (List (Nat × Nat)) := do
  let draw := routedDraw host lo hi
  let positions := coordinates shots
  let words ← match host with
    | .inl (effect, codes) => do
      let _ ← metalPublish effect codes ([] : List Unit)
      reached draw init cmds positions
    | .inr observed => do
      let rows ← (observed.zip positions).mapM (cudaRow draw init cmds)
      -- A successful receipt covers the requested positions. Do not publish
      -- a truncated model table if given an incomplete receipt.
      if observed.length = shots then .ok rows else .error (publicError .backend)
  return (nativeRows host words).map fun (key, n) => (sourceKey 0 0 key, n)

private theorem routes_use_logical_coordinates (host : Host) (lo hi : Word) :
    routedDraw host lo hi = deviceDraw lo hi := by
  cases host <;> funext wide shot ordinal
  · simp [routedDraw, shotCoordinate, sourceNarrowMetalShot, sourceBatchShot]
  · simp [routedDraw, shotCoordinate, sourceNarrowCudaShot, sourceBatchShot]

private theorem reached_from_class (host : Host) (lo hi : Word) (init : Row V)
    (cmds : List (Run V)) (shots : List Word) :
    reached (routedDraw host lo hi) init cmds shots =
      reached (narrowDraw (narrowClass lo hi)) init cmds shots := by
  rw [routes_use_logical_coordinates]
  unfold reached
  congr 1
  funext shot
  unfold rowAt
  rw [narrow_trace_factors]
  intro cmd member wide run same
  obtain ⟨op, _, rfl⟩ := List.mem_map.mp member
  cases op with
  | gate _ => cases same
  | measure bins round tickRound productRound cbits collapse => cases same; rfl

private theorem encoded_lookup (query : List Nat) (rows : List (List Nat × Nat))
    (noAlias : ∀ row ∈ rows, sourceKey 0 0 row.1 = sourceKey 0 0 query → row.1 = query) :
    ShotHistogram.lookup (sourceKey 0 0 query)
        (rows.map fun (key, n) => (sourceKey 0 0 key, n)) =
      ShotHistogram.lookup query rows := by
  induction rows with
  | nil => rfl
  | cons row rest ih =>
    obtain ⟨key, n⟩ := row
    by_cases same : key = query
    · simp [ShotHistogram.lookup, same]
    · have different : sourceKey 0 0 key ≠ sourceKey 0 0 query :=
        fun eq => same (noAlias (key, n) (by simp) eq)
      simp [ShotHistogram.lookup, same, different,
        ih (fun row h => noAlias row (List.mem_cons_of_mem _ h))]

private theorem cuda_success_rows (draw : Bool → Word → Word → BitVec 64) (init : Row V)
    (cmds : List (Run V)) (observed : List Shot) (positions : List Word)
    (complete : observed.length = positions.length) (accepted : cudaShots observed = .ok ()) :
    (observed.zip positions).mapM (cudaRow draw init cmds) =
      reached draw init cmds positions := by
  induction observed generalizing positions with
  | nil =>
    cases positions with
    | nil => rfl
    | cons _ _ => simp at complete
  | cons shot later ih =>
    cases positions with
    | nil => simp at complete
    | cons pos positions =>
      cases had : (observedShot shot).2 with
      | error e => simp [cudaShots, had, Bind.bind, Except.bind] at accepted
      | ok u =>
        cases u
        have tail : cudaShots later = .ok () := by
          simpa [cudaShots, had, Bind.bind, Except.bind] using accepted
        simp [reached, cudaRow, had, ih positions (by simpa using complete) tail]

theorem seeded_counts (host : Host) (lo hi : Word) (init : Row V)
    (cmds : List (Run V)) (shots : Nat)
    (accepted : checked host = .ok [])
    (covered : ∀ observed, host = .inr observed → observed.length = shots)
    (words : List (List Word)) (size : words.length ≤ 2^64-1)
    (width : Nat) (fits : ∀ w ∈ words, (pairs w).length = width)
    (same : reached (narrowDraw (narrowClass lo hi)) init cmds (coordinates shots) = .ok words) :
    let keys := words.map limbs
    let rows := nativeRows host words
    counts host lo hi init cmds shots =
        .ok (rows.map fun (key, n) => (sourceKey 0 0 key, n)) ∧
      (∀ query, query.length = width → (∀ digit ∈ query, digit < 2^64) →
        ShotHistogram.lookup (sourceKey 0 0 query)
          (rows.map fun (key, n) => (sourceKey 0 0 key, n)) = (keys.filter (· = query)).length) ∧
      (rows.map fun row => sourceKey 0 0 row.1).Nodup ∧
      ∀ w ∈ words, sourceKey 0 0 (limbs w) = MetalWire.positional32 (pairs w) := by
  have valid : ∀ key ∈ words.map limbs, key.length = width ∧ ∀ digit ∈ key, digit < 2^64 := by
    intro key hk
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hk
    refine ⟨by simpa [limbs] using fits w hw, ?_⟩
    intro digit hd
    obtain ⟨⟨lo, hi⟩, member, rfl⟩ := List.mem_map.mp hd
    exact MetalWire.word_is_in_range lo hi (pairs_fit w _ member).1 (pairs_fit w _ member).2
  have sized : (words.map limbs).length ≤ 2^64-1 := by simpa using size
  have metal := source_metal_rows (words.map limbs) width (fun key h => (valid key h).1) sized
  have cuda := source_shot_tables (words.map limbs) width (fun key h => (valid key h).1) sized
  have folded : nativeRows host words = ShotHistogram.aggregate (words.map limbs) := by
    cases host with
    | inl _ => exact metal
    | inr _ => exact cuda.symm.trans metal
  have value : counts host lo hi init cmds shots =
      .ok ((nativeRows host words).map fun (key, n) => (sourceKey 0 0 key, n)) := by
    have found := (reached_from_class host lo hi init cmds (coordinates shots)).trans same
    cases host with
    | inl p =>
      obtain ⟨effect, codes⟩ := p
      have ok : metalPublish effect codes ([] : List Unit) = .ok [] := accepted
      simp [counts, ok, found, Bind.bind, Except.bind]; rfl
    | inr observed =>
      have ok : cudaShots observed = .ok () := by
        cases phase : cudaShots observed with
        | ok v => cases v; rfl
        | error e => simp [checked, cudaPublish, publish, phase] at accepted
      have full := covered observed rfl
      have rows := cuda_success_rows (routedDraw (.inr observed) lo hi) init cmds observed
        (coordinates shots) (by simpa [coordinates] using full) ok
      simp [counts, rows, full, found, Bind.bind, Except.bind]; rfl
  refine ⟨value, ?_, ?_, ?_⟩
  · intro query aligned digits
    rw [encoded_lookup, folded, ShotHistogram.count_shots]
    intro row member keyEq
    rw [folded] at member
    have good := ShotHistogram.aggregate_valid_keys _ _ valid row.1
      (List.mem_map_of_mem member)
    exact python_count_key_injective_of_same_width _ _ (good.1.trans aligned.symm)
      good.2 digits keyEq
  · rw [folded]
    simpa only [List.map_map, Function.comp_def] using
      python_histogram_keys_unique (words.map limbs) width valid
  · intro w _
    exact MetalWire.actual_words_to_public_key _ (pairs_fit w)

theorem seeded_metal_first_error (effect : Effects) (codes : List Nat) (lo hi : Word)
    (init : Row V) (cmds : List (Run V)) (shots : Nat)
    (before after : List String) (phase : String) (fault : Fault)
    (order : ActualGpuShotPublication.metalStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus effect (firstStatus codes) step = .ok ())
    (failed : checkStatus effect (firstStatus codes) phase = .error fault) :
    counts (.inl (effect, codes)) lo hi init cmds shots = .error (publicError fault) := by
  have h := metal_public_first_failure effect codes ([] : List Unit) before after phase fault
    order passed failed
  simp [counts, h, Bind.bind, Except.bind]

-- Reaching a failing contribution requires both the earlier host checks
-- and earlier same-shot rows to succeed, not just all earlier status words.
theorem seeded_cuda_first_error (observed : List Shot) (lo hi : Word)
    (init : Row V) (cmds : List (Run V)) (shots : Nat)
    (before after : List (Shot × Word)) (entry : Shot × Word) (e : ErrorView)
    (ordered : observed.zip (coordinates shots) = before ++ entry :: after)
    (passed : ∀ p ∈ before, ∃ words,
      cudaRow (routedDraw (.inr observed) lo hi) init cmds p = .ok words)
    (failed : cudaRow (routedDraw (.inr observed) lo hi) init cmds entry = .error e) :
    counts (.inr observed) lo hi init cmds shots = .error e := by
  let enter := cudaRow (routedDraw (.inr observed) lo hi) init cmds
  have first : (before ++ entry :: after).mapM enter = .error e := by
    clear ordered
    induction before with
    | nil => simp [enter, failed, Bind.bind, Except.bind]
    | cons p earlier ih =>
      obtain ⟨words, good⟩ := passed p (by simp)
      have tail := ih (fun q h => passed q (List.mem_cons_of_mem _ h))
      change enter p = .ok words at good
      rw [List.cons_append, List.mapM_cons, good, tail]
      rfl
  change (before ++ entry :: after).mapM (cudaRow (routedDraw (.inr observed) lo hi) init cmds)
    = .error e at first
  simp [counts, ordered, first, Bind.bind, Except.bind]

-- Demand the independent coordinate-trace result, not just the existence or
-- printed axioms of a theorem. This also rejects loss of the per-key obligation.
example (host : Host) (lo hi : Word) (init : Row V) (cmds : List (Run V))
    (shots width : Nat) (accepted : checked host = .ok [])
    (covered : ∀ observed, host = .inr observed → observed.length = shots) (words : List (List Word))
    (fits : ∀ w ∈ words, (pairs w).length = width) (size : words.length ≤ 2^64-1)
    (seen : reached (narrowDraw (narrowClass lo hi)) init cmds (coordinates shots) = .ok words) :
    counts host lo hi init cmds shots =
      .ok ((nativeRows host words).map fun (key, n) => (sourceKey 0 0 key, n)) ∧
    ∀ k, k.length = width → (∀ digit ∈ k, digit < 2^64) →
      ShotHistogram.lookup (sourceKey 0 0 k)
        ((nativeRows host words).map fun (key, n) => (sourceKey 0 0 key, n)) =
      ((words.map limbs).filter (· = k)).length :=
  let bound := seeded_counts host lo hi init cmds shots accepted covered words size width fits seen
  ⟨bound.1, bound.2.1⟩

-- A half-mass one-target measurement into bit 65. Shot 0 lies below half,
-- shot 1 above it. The same length and total are not an oracle for this test.
private def half : Run Unit :=
  .measure (fun _ => .ok [1, 1]) id id (· / 2^32) [65] (fun _ _ => .ok ())

private def good : Effects := fun _ => .ok ()

example : counts (.inl (good, [0, 0])) 0 0 ((), [0, 0, 0]) [half] 2 =
    .ok [(0, 1), (2^65, 1)] := by decide

example : counts (.inr [(good, 0), (good, 0)]) 0 0 ((), [0, 0, 0]) [half] 2 =
    .ok [(0, 1), (2^65, 1)] := by decide

-- These errors differ in both class and resource metadata; checking every
-- host receipt first would incorrectly return the later allocation error.
private def lostBin : Run Unit :=
  .measure (fun _ => .error (publicError .backend)) id id id [65] (fun _ _ => .ok ())

private def lateAllocation : Effects := fun stage =>
  if stage = "initialize" then .error (.allocation 42) else .ok ()

example : counts (.inr [(good, 0), (lateAllocation, 0)]) 0 0 ((), [0, 0, 0])
    [lostBin] 2 = .error (publicError .backend) := by rfl

example : counts (.inr [(good, 0), (lateAllocation, 0)]) 0 0 ((), [0, 0, 0])
    [half] 2 = .error (publicError (.allocation 42)) := by rfl

private def fenceRefusal : Effects := fun stage =>
  if stage = "fence" then .error (.quota 81 64) else .ok ()

-- The same-shot fence is observed before either a status or a usable row.
example : counts (.inr [(fenceRefusal, 6), (lateAllocation, 0)]) 0 0 ((), [0, 0, 0])
    [lostBin] 2 = .error (publicError (.quota 81 64)) := by rfl

example : counts (.inl (fenceRefusal, [6, 0])) 0 0 ((), [0, 0, 0])
    [lostBin] 2 = .error (publicError (.quota 81 64)) := by rfl

open Lean Elab Command in
run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``seeded_counts, ``seeded_metal_first_error, ``seeded_cuda_first_error] do
    let unexpected := (← Lean.collectAxioms name).filter fun a => !allowed.contains a
    unless unexpected.isEmpty do throwError "unexpected narrow seeded publication axiom at {name}"

end NarrowSeededPublication
