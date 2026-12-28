import CpuShotTrace
import ScanDistributionProof
import MeasurementSeed
import Measurement

namespace CpuMeasurementCallback

open CpuShotTrace

abbrev Word := BitVec 64

-- The model works on stored bits, not ideal Born weights. Only the primitive
-- operations below are an external IEEE/compiler boundary; there is no
-- premise saying that a selector, collapse or whole callback was correct.
structure Binary64 where
  decode : Word → Option Rat
  add : Word → Word → Word
  sub : Word → Word → Word
  mul : Word → Word → Word
  div : Word → Word → Word
  sqrt : Word → Word
  lt : Word → Word → Bool
  le : Word → Word → Bool
  fromNat : Nat → Word

structure Plane (A : Type) where
  zero : A
  promote : A → Word
  store : Word → A

def plane32 (widen : BitVec 32 → Word) (narrow : Word → BitVec 32) : Plane (BitVec 32) :=
  ⟨0, widen, narrow⟩

def plane64 : Plane Word := ⟨0, id, id⟩

abbrev Cell (A : Type) := A × A
abbrev State (A : Type) := List (Nat × Cell A)

def mag (x : Word) : Word := x &&& 0x7fff_ffff_ffff_ffff
def one : Word := 0x3ff0_0000_0000_0000
def tiny : Word := 0x0004_0000_0000_0000

-- The represented draw from the actual next_random quotient. Both
-- input integers fit its exact 53-bit binary64 lattice conversion.
def draw (f : Binary64) (seed : Cursor) : Word :=
  f.div (f.fromNat (sourceTick seed)) (f.fromNat (2^53))

-- The checks, arithmetic order and guarded small-norm path are tied to the
-- live LLBC. NaN and either infinity all take the nonfinite rejection.
-- INSERT_ACTUAL_CALLBACK

inductive Fault where
  | outcomeWidth | scratch | bin | total | support | norm
  deriving DecidableEq

def contribution (f : Binary64) (plane : Plane A) (a : Cell A) : Word :=
  let re := plane.promote a.1
  let im := plane.promote a.2
  f.add (f.mul re re) (f.mul im im)

def bins (f : Binary64) (plane : Plane A) (state : State A) (targets : List Nat)
    (count : Nat) : List Word :=
  let updated := state.foldl (fun table p i =>
    if Measurement.pack p.1 targets = i
      then f.add (table i) (contribution f plane p.2)
      else table i) (fun _ => (0 : Word))
  (List.range count).map updated

def event (f : Binary64) (threshold weight : Word) : Option Bool × Word :=
  if f.lt (0#64) weight && f.lt threshold weight
    then (some true, threshold)
    else ((if f.lt (0#64) weight then some false else none), f.sub threshold weight)

theorem emitted_event_is_strict (f : Binary64) (threshold weight : Word) :
    emittedEvent f threshold weight = event f threshold weight := by
  by_cases positive : f.lt (0#64) weight = true <;> simp [emittedEvent, event, positive]

def weightedTotal (f : Binary64) (weights : List Word) : Word :=
  finish f (weights.foldl (update f) (0, 0))

-- In the compiled selector the rejection and add are interleaved. Only
-- the temporary accumulator is changed before a failed bin; the seed and
-- published result have not been touched.
def checkedFold (f : Binary64) (old : Word × Word) :
    List Word → Except Fault (Word × Word)
  | [] => .ok old
  | w :: ws =>
    if binRejected f w then .error .bin else checkedFold f (update f old w) ws

theorem checkedFold_refines (f : Binary64) (old : Word × Word) (weights : List Word) :
    checkedFold f old weights =
      if weights.any (binRejected f) then .error .bin else .ok (weights.foldl (update f) old) := by
  induction weights generalizing old with
  | nil => rfl
  | cons w ws ih =>
    cases invalid : binRejected f w <;> simp [checkedFold, invalid, ih]

def selector (f : Binary64) (weights : List Word) (seed : Cursor) :
    Except Fault Nat × Cursor :=
  match checkedFold f (0, 0) weights with
  | .error why => (.error why, seed)
  | .ok acc =>
    let total := finish f acc
    if totalRejected f total then (.error .total, seed)
    else
      let threshold := f.mul (draw f seed) total
      let result := (SourceScan.visit (event f) threshold 0 none weights).1
      (result.elim (.error .support) Except.ok, sourceAdvance seed)

theorem selector_checked (f : Binary64) (weights : List Word) (seed : Cursor) :
    selector f weights seed =
      if weights.any (binRejected f) then (.error .bin, seed)
      else
        let total := weightedTotal f weights
        if totalRejected f total then (.error .total, seed)
        else
          let threshold := f.mul (draw f seed) total
          let result := (SourceScan.visit (event f) threshold 0 none weights).1
          (result.elim (.error .support) Except.ok, sourceAdvance seed) := by
  unfold selector
  rw [checkedFold_refines]
  cases weights.any (binRejected f) <;> rfl

def sample (f : Binary64) (plane : Plane A) (state : State A)
    (targets : List Nat) (scratch : Nat) (seed : Cursor) : Except Fault Nat × Cursor :=
  if targets.length ≥ 64 then (.error .outcomeWidth, seed)
  else if scratch < 2^targets.length then (.error .scratch, seed)
  else selector f (bins f plane state targets (2^targets.length)) seed

def collapse (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (targets : List Nat) (chosen : Nat) : Except Fault (State A) :=
  let selected := fun p : Nat × Cell A => Measurement.pack p.1 targets == chosen
  let kept := state.filter selected
  let norm := finish f (kept.foldl (fun total p => update f total (contribution f plane p.2)) (0, 0))
  if normRejected f norm then .error .norm
  else
    let scale := sourceScale f wide norm
    let apply := fun a => plane.store (f.mul (plane.promote a) scale)
    .ok (state.map fun p =>
      (p.1, if selected p then (apply p.2.1, apply p.2.2) else (plane.zero, plane.zero)))

theorem sample_checks_width_before_scratch (f : Binary64) (plane : Plane A)
    (state : State A) (targets : List Nat) (scratch : Nat) (seed : Cursor)
    (width : 64 ≤ targets.length) :
    sample f plane state targets scratch seed = (.error .outcomeWidth, seed) := by
  simp [sample, width]

theorem sample_checks_scratch_before_bins (f : Binary64) (plane : Plane A)
    (state : State A) (targets : List Nat) (scratch : Nat) (seed : Cursor)
    (width : targets.length < 64) (short : scratch < 2^targets.length) :
    sample f plane state targets scratch seed = (.error .scratch, seed) := by
  simp [sample, width.not_ge, short]

theorem selector_rejects_bad_bin (f : Binary64) (weights : List Word) (seed : Cursor)
    (bad : weights.any (binRejected f) = true) :
    selector f weights seed = (.error .bin, seed) := by
  simp [selector_checked, bad]

theorem selector_rejects_bad_total (f : Binary64) (weights : List Word) (seed : Cursor)
    (binsValid : weights.any (binRejected f) = false)
    (bad : totalRejected f (weightedTotal f weights) = true) :
    selector f weights seed = (.error .total, seed) := by
  simp [selector_checked, binsValid, bad]

theorem selector_drawn_once (f : Binary64) (weights : List Word) (seed : Cursor) (i : Nat)
    (ok : (selector f weights seed).1 = .ok i) :
    (selector f weights seed).2 = sourceAdvance seed := by
  by_cases bad : weights.any (binRejected f) = true
  · simp [selector_checked, bad] at ok
  · by_cases total : totalRejected f (weightedTotal f weights) = true
    · have invalid : (selector f weights seed).1 = .error .total := by
        simp [selector_checked, bad, total]
      rw [invalid] at ok
      contradiction
    · simp [selector_checked, bad, total]

open Aeneas Aeneas.Std QulombScan.simulator.cpu.measurement in
theorem actual_scan_matches_selector
    (f : Binary64) (inst : core.ops.function.FnMut Word Word (Option Bool))
    (boundClosure : ∀ s w, inst.call_mut s w = .ok (emittedEvent f s w))
    (weights : Slice Word) (seed : Cursor)
    (binsValid : weights.val.any (binRejected f) = false)
    (totalValid : totalRejected f (weightedTotal f weights.val) = false) :
    scan_distribution inst weights
      (f.mul (draw f seed) (weightedTotal f weights.val))
      ⦃ out => ((out.1.map (fun (u : Usize) => u.val)).elim (.error .support) Except.ok,
          sourceAdvance seed) = selector f weights.val seed ⦄ := by
  have leaf : ∀ s w, inst.call_mut s w = .ok (event f s w) := by
    intro s w
    rw [boundClosure, emitted_event_is_strict]
  apply WP.spec_mono (SourceScan.generated_scan inst (event f) leaf weights _)
  rintro out h
  rw [selector_checked]
  simp only [binsValid, totalValid, Bool.false_eq_true, ↓reduceIte]
  have equal : out.1.map (fun (u : Usize) => u.val) = _ := congrArg Prod.fst h
  rw [equal]

-- For any successful collapse, no amplitude outside the selected
-- subspace survives. This does not assert that an underflowed component
-- or an invalid incoming norm is repaired.
theorem collapse_zeroes_unselected (f : Binary64) (plane : Plane A) (wide : Bool)
    (state result : State A) (targets : List Nat) (chosen basis : Nat) (a : Cell A)
    (ok : collapse f plane wide state targets chosen = .ok result)
    (off : Measurement.pack basis targets ≠ chosen) (present : (basis, a) ∈ result) :
    a = (plane.zero, plane.zero) := by
  unfold collapse at ok
  dsimp only at ok
  split at ok
  · contradiction
  · cases ok
    obtain ⟨⟨other, z⟩, _, eq⟩ := List.mem_map.mp present
    have h := congrArg Prod.fst eq
    change other = basis at h
    subst other
    simpa [off] using (congrArg Prod.snd eq).symm


def selectedNorm (f : Binary64) (plane : Plane A) (state : State A)
    (targets : List Nat) (chosen : Nat) : Word :=
  weightedTotal f ((state.filter fun p => Measurement.pack p.1 targets == chosen).map
    fun p => contribution f plane p.2)

theorem norm_is_ordered_fold (f : Binary64) (plane : Plane A)
    (state : State A) (targets : List Nat) (chosen : Nat) :
    selectedNorm f plane state targets chosen =
    finish f ((state.filter fun p => Measurement.pack p.1 targets == chosen).foldl
      (fun total p => update f total (contribution f plane p.2)) (0, 0)) := by
  simp [selectedNorm, weightedTotal, List.foldl_map]

theorem collapse_rejects_bad_norm (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (targets : List Nat) (chosen : Nat)
    (bad : normRejected f (selectedNorm f plane state targets chosen) = true) :
    collapse f plane wide state targets chosen = .error .norm := by
  rw [norm_is_ordered_fold] at bad
  unfold collapse
  dsimp only
  rw [bad]
  rfl

-- Reuse run/commands, including the real generated gate loop and sparse
-- count fold. Their floating callbacks are supplied here from the
-- represented operations, not taken as a trace premise.
def represented (base : Ops G (State A) E) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (error : Fault → E) : Ops G (State A) E :=
  { base with
    select := fun s targets seed =>
      let (result, cursor) := sample f plane s targets scratch seed
      match result with
      | .ok i => .ok (i, cursor)
      | .error why => .error (error why)
    collapse := fun s targets i =>
      match collapse f plane wide s targets i with
      | .ok result => .ok result
      | .error why => .error (error why) }

theorem rejected_bin_stops_before_writer (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (error : Fault → E)
    (state : State A) (key : Key) (seed : Cursor) (targets cbits : List Nat)
    (tail : List (Command G)) (arity : targets.length < 64) (room : 2^targets.length ≤ scratch)
    (bad : (bins f plane state targets (2^targets.length)).any (binRejected f) = true) :
    commands (represented base f plane wide scratch error) state key seed
      (.measure targets cbits :: tail) = .error (error .bin) := by
  simp [commands, represented, sample, arity.not_ge, room.not_gt, Except.bind,
    selector_rejects_bad_bin f _ seed bad]

theorem rejected_collapse_stops_before_writer (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (error : Fault → E)
    (state : State A) (key : Key) (seed : Cursor) (targets cbits : List Nat)
    (tail : List (Command G)) (chosen : Nat) (cursor : Cursor)
    (drawn : sample f plane state targets scratch seed = (.ok chosen, cursor))
    (bad : normRejected f (selectedNorm f plane state targets chosen) = true) :
    commands (represented base f plane wide scratch error) state key seed
      (.measure targets cbits :: tail) = .error (error .norm) := by
  simp [commands, represented, drawn, Except.bind,
    collapse_rejects_bad_norm f plane wide state targets chosen bad]

theorem accepted_callback_writes_exact_choice (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (error : Fault → E)
    (state : State A) (key : Key) (seed : Cursor) (targets cbits : List Nat)
    (tail : List (Command G)) (chosen : Nat) (cursor : Cursor) (out : State A)
    (drawn : sample f plane state targets scratch seed = (.ok chosen, cursor))
    (projected : collapse f plane wide state targets chosen = .ok out) :
    commands (represented base f plane wide scratch error) state key seed
      (.measure targets cbits :: tail) =
      (base.write key cbits chosen).bind fun changed =>
        commands (represented base f plane wide scratch error) out changed cursor tail := by
  simp [commands, represented, drawn, projected, Except.bind]

-- The normalized arguments already passed the public bool/index/range
-- rules. On this target PyO3 uses u64 conversion and a checked usize cast.
def argument (bound n : Nat) : Option Word :=
  if n ≤ bound ∧ n < 2^64 then some (BitVec.ofNat 64 n) else none

theorem arguments_keep_exact_values (shots : Nat) (seed : Option Nat)
    (validShots : shots < 2^63) (validSeed : ∀ n ∈ seed, n < 2^64) :
    (argument (2^63 - 1) shots).map BitVec.toNat = some shots ∧
    seed.map (fun n => (argument (2^64 - 1) n).map BitVec.toNat) = seed.map some := by
  have room : shots < 2^64 := by omega
  constructor
  · have admitted : shots ≤ 2^63 - 1 ∧ shots < 2^64 := ⟨by omega, room⟩
    simp only [argument, ite_eq_left admitted, Option.map_some, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt room]
  · cases seed with
    | none => rfl
    | some n =>
      have fits := validSeed n (by simp)
      have admitted : n ≤ 2^64 - 1 ∧ n < 2^64 := ⟨by omega, fits⟩
      simp only [argument, ite_eq_left admitted, Option.map_some, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt fits]

def abiRow (row : Key × Nat) : Key × Nat :=
  ((row.1.map (BitVec.ofNat 64)).map BitVec.toNat, (BitVec.ofNat 64 row.2).toNat)

theorem abi_row_is_lossless (row : Key × Nat)
    (wordFits : ∀ w ∈ row.1, w < 2^64) (countFits : row.2 < 2^64) :
    abiRow row = row := by
  obtain ⟨key, count⟩ := row
  dsimp only at *
  simp only [abiRow, List.map_map, BitVec.toNat_ofNat, Nat.mod_eq_of_lt countFits,
    Prod.mk.injEq, and_true]
  conv_rhs => rw [← List.map_id key]
  exact List.map_congr_left (fun w h => Nat.mod_eq_of_lt (wordFits w h))

def publish (tag : E → P) (native : Except E Rows) : Except P (List (Nat × Nat)) :=
  match native with
  | .error why => .error (tag why)
  | .ok rows => .ok ((rows.map abiRow).map ActualHistogram.encodeRow)

-- The native Rust size overflow and callback execution variants have
-- different public codes. Metadata installation/raising and successful
-- integer, tuple, and list calls are explicit CPython dependencies.
inductive PublicFault where
  | invalidCircuit | execution
  deriving DecidableEq

def publicFault : Fault → PublicFault
  | .outcomeWidth => .invalidCircuit
  | _ => .execution

theorem callback_error_publishes_nothing
    (base : Ops G (State A) E) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (error : Fault → E) (tag : E → P)
    (gates : List (Command G)) (seed final : Cursor) (keys : List Key) (later : Nat)
    (exec : Complete (represented base f plane wide scratch error) gates [] seed keys final)
    (why : Fault)
    (stopped : next (represented base f plane wide scratch error) gates final = .error (error why)) :
    publish tag (run (represented base f plane wide scratch error) gates
      (keys.length + (later+1)) [] seed) = .error (tag (error why)) := by
  rw [first_failure_after_prefix exec later (error why) ⟨final, [], Or.inl stopped⟩]
  rfl

theorem width_error_publishes_as_invalid_circuit (gates : List (Command G))
    (base : Ops G (State A) Fault) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (seed final : Cursor) (keys : List Key) (later : Nat)
    (exec : Complete (represented base f plane wide scratch id) gates [] seed keys final)
    (stopped : next (represented base f plane wide scratch id) gates final = .error .outcomeWidth) :
    publish publicFault (run (represented base f plane wide scratch id) gates
      (keys.length + (later+1)) [] seed) = .error .invalidCircuit := by
  exact callback_error_publishes_nothing base f plane wide scratch id publicFault gates
    seed final keys later exec .outcomeWidth stopped

theorem collapse_error_publishes_as_execution_error (gates : List (Command G))
    (base : Ops G (State A) Fault) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (seed final : Cursor) (keys : List Key) (later : Nat)
    (exec : Complete (represented base f plane wide scratch id) gates [] seed keys final)
    (stopped : next (represented base f plane wide scratch id) gates final = .error .norm) :
    publish publicFault (run (represented base f plane wide scratch id) gates
      (keys.length + (later+1)) [] seed) = .error .execution := by
  exact callback_error_publishes_nothing base f plane wide scratch id publicFault gates
    seed final keys later exec .norm stopped

private theorem successful_run_has_trace (ops : Ops G A E) (gates : List (Command G))
    (shots : Nat) (rows result : Rows) (seed : Cursor)
    (success : run ops gates shots rows seed = .ok result) :
    ∃ keys final, keys.length = shots ∧ Complete ops gates rows seed keys final ∧
      keys.foldl (fun before k => ShotHistogram.record k before) rows = result := by
  induction shots generalizing rows seed with
  | zero =>
    unfold run at success
    cases h : ops.validate rows <;> simp [h, Except.map] at success
    subst result
    exact ⟨[], seed, rfl, .done, rfl⟩
  | succ n ih =>
    unfold run at success
    cases first : next ops gates seed with
    | error e => simp [first, Except.bind] at success
    | ok item =>
      obtain ⟨key, cursor⟩ := item
      cases commit : ops.commit rows key with
      | error e => simp [first, commit, Except.bind] at success
      | ok _ =>
        simp only [first, commit, Except.bind] at success
        obtain ⟨keys, final, length, completed, result⟩ := ih _ _ success
        exact ⟨key :: keys, final, by simp [length], .step first commit completed, result⟩

-- Inspection of the selected u64/usize PyO3 and CPython path supplies
-- abiRow; this checks preservation of all limbs and counts for any
-- successful represented execution, not just the finite high-bit test.
theorem represented_success_publishes_counts
    (base : Ops G (State A) E) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (error : Fault → E) (tag : E → P)
    (gates : List (Command G)) (seed : Cursor) (shots width : Nat) (native : Rows)
    (limit : shots < 2^64)
    (shape : ∀ cursor key nextRng,
      next (represented base f plane wide scratch error) gates cursor = .ok (key, nextRng) →
      key.length = width ∧ ∀ w ∈ key, w < 2^64)
    (success : run (represented base f plane wide scratch error) gates shots [] seed = .ok native) :
    ∃ (keys : List Key) (final : Cursor), keys.length = shots ∧
      Complete (represented base f plane wide scratch error) gates [] seed keys final ∧
      publish tag (.ok native) = .ok (ShotHistogram.aggregate (keys.map positional)) := by
  obtain ⟨keys, final, length, exec, returned⟩ := successful_run_has_trace _ _ _ _ _ _ success
  have allShaped {rows : Rows} {cursor last : Cursor} {seen : List Key}
      (completed : Complete (represented base f plane wide scratch error) gates rows cursor seen last) :
      ∀ k ∈ seen, k.length = width ∧ ∀ w ∈ k, w < 2^64 := by
    induction completed with
    | done => simp
    | step first _ _ ih =>
      intro k mem
      rcases List.mem_cons.mp mem with rfl | tail
      · exact shape _ _ _ first
      · exact ih k tail
  have shapeKeys := allShaped exec
  have actual : ShotHistogram.aggregate keys = native := returned
  have total := (ShotHistogram.all_shots keys).trans length
  have fit row (mem : row ∈ ShotHistogram.aggregate keys) : row.2 < 2^64 := by
    have h : row.2 ≤ ((ShotHistogram.aggregate keys).map Prod.snd).sum :=
      List.single_le_sum (fun _ _ => Nat.zero_le _) row.2 (List.mem_map_of_mem mem)
    omega
  have words row (mem : row ∈ ShotHistogram.aggregate keys) : ∀ w ∈ row.1, w < 2^64 := by
    exact ShotHistogram.aggregate_valid_keys (fun key => ∀ w ∈ key, w < 2^64) keys
      (fun k hk => (shapeKeys k hk).2) row.1 (List.mem_map_of_mem mem)
  refine ⟨keys, final, length, exec, ?_⟩
  rw [← actual, publish]
  have same : (ShotHistogram.aggregate keys).map abiRow = ShotHistogram.aggregate keys := by
    conv_rhs => rw [← List.map_id (ShotHistogram.aggregate keys)]
    exact List.map_congr_left (fun row mem => abi_row_is_lossless row (words row mem) (fit row mem))
  have positionalKeys : keys.map (sourceKey 0 0) = keys.map positional :=
    List.map_congr_left (fun key mem => python_count_key_eq_positional key (shapeKeys key mem).2)
  rw [same, ActualHistogram.encoded_counts width keys shapeKeys, positionalKeys]

#print axioms emitted_event_is_strict
#print axioms actual_scan_matches_selector
#print axioms rejected_bin_stops_before_writer
#print axioms rejected_collapse_stops_before_writer
#print axioms accepted_callback_writes_exact_choice
#print axioms callback_error_publishes_nothing

end CpuMeasurementCallback
