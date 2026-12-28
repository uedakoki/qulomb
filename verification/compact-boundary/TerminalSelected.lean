import ProducerSource
import CompactCounts

/-! Current source-level terminal dataflow, given the chosen basis for each
active invocation. Driver coverage, atomic linearization, dispatch visibility,
layout and allocation are explicit premises, not new device evidence. -/
namespace CompactProducer
open FrameRows CompactBoundary

-- Independent static data-flow expectation: producer q-register planes, a
-- single zeroed bank, its consumer, then both written buffers in the fence.
-- The names are source identities, not proof of actual device addresses.
theorem terminal_bindings : sourceTerminalBindings =
    [["counts_handle"], ["counts_handle", "rows_handle", "metadata_handle"],
      ["counts_handle", "rows_handle", "metadata_handle"],
      ["re_handle", "im_handle", "counts_handle", "shots", "seed", "len"],
      ["re_handle:len", "im_handle:len", "counts_handle:len", "shots", "seed", "len"],
      ["counts_handle", "rows_handle", "metadata_handle", "len", "row_capacity"],
      ["counts_handle:len", "rows_handle:row_elements", "metadata_handle:COMPACT_SAMPLE_METADATA_WORDS",
        "len", "row_capacity"], ["metadata_handle", "rows_handle"], ["metadata_handle"], ["rows_handle"],
      ["circuit.n_qubits()", "Precision::F32", "shots", "entries"]] := rfl

def terminalCounters (width : Nat) (history : List Nat) : List Nat :=
  history.foldr (fun key counts => counts.modify key sourceTerminalIncrement)
    (List.replicate width 0)

theorem terminal_counters_histogram (width : Nat) (history : List Nat)
    (valid : ∀ key ∈ history, key < width) (limit : history.length < 2^32) :
    terminalCounters width history = TerminalHistogram.counts width history := by
  induction history with
  | nil =>
    apply List.ext_getElem
    · simp [terminalCounters, TerminalHistogram.counts]
    · intros
      simp [terminalCounters, TerminalHistogram.counts]
  | cons key tail ih =>
    have validTail : ∀ k ∈ tail, k < width := fun k hk => valid k (by simp [hk])
    have limitedTail : tail.length < 2^32 := by simp at limit; omega
    have fits : key < (TerminalHistogram.counts width tail).length := by
      rw [TerminalHistogram.counts_length]
      exact valid key (by simp)
    have addFits : tail.count key + 1 < 2^32 := by
      have := List.count_le_length (a := key) (l := tail)
      simpa only [List.length_cons, Nat.succ_eq_add_one] using
        (show tail.count key + 1 < 2^32 by simp at limit; omega)
    change (terminalCounters width tail).modify key sourceTerminalIncrement = _
    rw [ih validTail limitedTail, List.modify_eq_set, List.getElem?_eq_getElem fits,
      TerminalHistogram.one_more]
    simp [TerminalHistogram.counts, sourceTerminalIncrement, Nat.mod_eq_of_lt addFits]

theorem terminal_active_history (width shots : Nat) (schedule : List Nat)
    (choose : Nat → Nat)
    (covered : (schedule.filter fun s => sourceTerminalActive s shots).Perm (List.range shots))
    (valid : ∀ s < shots, choose s < width) (limit : shots < 2^32) :
    terminalCounters width ((schedule.filter fun s => sourceTerminalActive s shots).map choose) =
      TerminalHistogram.counts width ((List.range shots).map choose) := by
  let issued := (schedule.filter fun s => sourceTerminalActive s shots).map choose
  have perm : issued.Perm ((List.range shots).map choose) := covered.map choose
  have length : issued.length = shots := by simpa using perm.length_eq
  have inRange : ∀ key ∈ issued, key < width := by
    intro key member
    obtain ⟨s, work, same⟩ := List.mem_map.mp (perm.mem_iff.mp member)
    exact same ▸ valid s (List.mem_range.mp work)
  change terminalCounters width issued = _
  rw [terminal_counters_histogram _ _ inRange (length ▸ limit)]
  unfold TerminalHistogram.counts
  congr
  funext i
  exact perm.count_eq i.val

private def numbered (start : Nat) : List Nat → List (Nat × Nat)
  | [] => []
  | c :: cs => (start, c) :: numbered (start+1) cs

private theorem numbered_keys (start : Nat) (counts : List Nat) (finish : start + counts.length ≤ 2^32) :
    ∀ row ∈ numbered start counts, row.1 < 2^32 := by
  induction counts generalizing start with
  | nil => simp [numbered]
  | cons v rest ih =>
    intro row member
    simp only [numbered, List.mem_cons] at member
    rcases member with rfl | later
    · simp at finish
      exact Nat.lt_of_lt_of_le (Nat.lt_add_of_pos_right (by omega)) finish
    · apply ih (start+1) (by simp at finish; omega) row later

private theorem numbered_positive (start : Nat) (counts : List Nat) :
    (numbered start counts).filter (fun row => !decide (row.2 = 0)) =
      (denseRows start counts).map (fun row => (row.key, row.count)) := by
  induction counts generalizing start with
  | nil => rfl
  | cons v rest ih =>
    by_cases zero : v = 0 <;>
      simp [numbered, denseRows, zero, ih]

private theorem terminal_scan (rows : List (Nat × Nat)) (cap used : Nat)
    (keys : ∀ r ∈ rows, r.1 < 2^32) :
    CompactCounts.scan sourceTerminalKeep sourceTerminalFull sourceTerminalPack rows used cap =
      CompactCounts.compact rows used cap := by
  induction rows generalizing used with
  | nil => rfl
  | cons r rs ih =>
    have key := keys r (by simp)
    have tail : ∀ q ∈ rs, q.1 < 2^32 := fun q qmem => keys q (by simp [qmem])
    rcases r with ⟨k, c⟩
    simp only [CompactCounts.compact, CompactCounts.scan, sourceTerminalKeep, sourceTerminalFull]
    by_cases live : c ≠ 0
    · by_cases full : used ≥ cap
      · simp [live, full]
      · simp [live, full, sourceTerminalPack, Nat.mod_eq_of_lt key, ih (used+1) tail,
          CompactCounts.compact]
    · simp [live, ih used tail, CompactCounts.compact]

def terminalPacked (counts : List Nat) (capacity : Nat) : List (Nat × Nat) × Bool :=
  CompactCounts.scan sourceTerminalKeep sourceTerminalFull sourceTerminalPack
    (numbered 0 counts) 0 capacity

theorem terminal_pack_ordered (counts : List Nat) (capacity : Nat) (length : counts.length ≤ 2^32) :
    let rows := denseRows 0 counts
    terminalPacked counts capacity =
      ((rows.map fun row => (row.key,row.count)).take capacity, decide (capacity < rows.length)) := by
  have keys := numbered_keys 0 counts (by simpa using length)
  unfold terminalPacked
  rw [terminal_scan _ _ _ keys, CompactCounts.metal_capacity]
  simp only [decide_not, numbered_positive, Nat.sub_zero, List.length_map]

theorem live_bounds (counts : List Nat) (start : Nat) :
    (denseRows start counts).length ≤ counts.length ∧
      (denseRows start counts).length ≤ counts.sum := by
  induction counts generalizing start with
  | nil => simp [denseRows]
  | cons v rest ih =>
    obtain ⟨length, mass⟩ := ih (start+1)
    by_cases gone : v = 0
    · simp [denseRows, gone]
      omega
    · simp [denseRows, gone]
      omega

inductive TerminalMetadataError where
  | entryCountLimit (entryCount maximum : Nat)
  | inconsistent
deriving DecidableEq

-- This is the host interpretation of the four words returned by the
-- source-modeled compactor; arbitrary corrupted bytes use the existing guard.
def terminalMetadataReply (capacity maxRows shots : Nat) (words : List Nat) :
    Except TerminalMetadataError Nat :=
  match words with
  | [0, low, high, 0] =>
    let used := low + high * 2^32
    if used ≤ capacity ∧ used ≤ shots ∧ used ≤ maxRows ∧ (shots = 0 ∨ 0 < used) then
      .ok used
    else .error .inconsistent
  | [1, _, _, _] =>
    if capacity = maxRows then .error (.entryCountLimit (maxRows+1) maxRows)
    else .error .inconsistent
  | _ => .error .inconsistent

/-- The source-modeled compactor supplies exactly the canonical prefix.
    The launch/atomic premise is coverage of active shots in linearization
    order, not the correctness of the resulting histogram. -/
theorem terminal_packed_history (width shots capacity : Nat) (schedule : List Nat)
    (choose : Nat → Nat)
    (coverage : (schedule.filter fun s => sourceTerminalActive s shots).Perm (List.range shots))
    (valid : ∀ s < shots, choose s < width)
    (limit : shots < 2^32) (widthFits : width ≤ 2^32) :
    let chosen := (List.range shots).map choose
    let rows := denseRows 0 (TerminalHistogram.counts width chosen)
    terminalPacked (terminalCounters width
      ((schedule.filter fun s => sourceTerminalActive s shots).map choose)) capacity =
      ((rows.map fun r => (r.key, r.count)).take capacity, decide (capacity < rows.length)) := by
  dsimp only
  rw [terminal_active_history _ _ _ _ coverage valid limit,
    terminal_pack_ordered _ _ (by simpa only [TerminalHistogram.counts_length] using widthFits)]

def terminalRows (packed : List (Nat × Nat) × Bool) : List Row :=
  packed.1.map fun row => sourceMetalRow row.1 row.2

def terminalObserved (checksum : Checksum) (request : Metadata) (rows : List Row) : List Row :=
  readRows (atByte (encodeFrame checksum (sourceFrameFields request rows))) rows.length
    (columnWidth rows .index) (columnWidth rows .count)

theorem terminal_selected_to_public (checksum : Checksum) (request : Metadata)
    (schedule : List Nat) (choose : Nat → Nat)
    (coverage : (schedule.filter fun s => sourceTerminalActive s request.shots).Perm
      (List.range request.shots))
    (valid : ∀ s < request.shots, choose s < 2^request.qubits)
    (limit : request.shots < 2^32)
    (width : request.qubits ≤ 32) :
    let chosen := (List.range request.shots).map choose
    let expected := denseRows 0 (TerminalHistogram.counts (2^request.qubits) chosen)
    let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
    let packed := terminalPacked (terminalCounters (2^request.qubits)
      ((schedule.filter fun s => sourceTerminalActive s request.shots).map choose)) cap
    expected.length ≤ cap →
      let rows := terminalRows packed
      let observed := terminalObserved checksum request rows
      (dense (2^request.qubits) observed).sum = request.shots ∧
        ∀ key, publicCount (2^request.qubits) observed key =
          if chosen.count key = 0 then none else some (chosen.count key) := by
  dsimp only
  intro fits
  have stateWidth : 2^request.qubits ≤ 2^32 := Nat.pow_le_pow_right (by decide) width
  rw [terminal_packed_history _ _ _ _ _ coverage valid limit stateWidth]
  let chosen := (List.range request.shots).map choose
  let expected := denseRows 0 (TerminalHistogram.counts (2^request.qubits) chosen)
  let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
  have takeAll : ((expected.map fun r => (r.key, r.count)).take cap) =
      expected.map (fun r => (r.key, r.count)) := by
    apply List.take_of_length_le
    simpa only [List.length_map] using fits
  have packedRows : terminalRows
      ((expected.map fun r => (r.key, r.count)).take cap, decide (cap < expected.length)) =
        expected := by
    rw [takeAll]
    simp only [terminalRows, List.map_map, Function.comp_def, source_metal_rows]
  rw [packedRows]
  unfold terminalObserved
  have sortedInput : ∀ key ∈ chosen, key < 2^request.qubits := by
    intro key hk
    obtain ⟨s, active, rfl⟩ := List.mem_map.mp hk
    exact valid s (List.mem_range.mp active)
  exact source_metal_histogram_public checksum request chosen sortedInput
    (by simp [chosen]) limit (by omega)

theorem terminal_metadata_success (counters : List Nat) (shots maxRows : Nat)
    (mass_matches : counters.sum = shots) (positive : 0 < shots) (shotsFits : shots < 2^32)
    (width : counters.length ≤ 2^32) (fits : (denseRows 0 counters).length ≤ maxRows) :
    let cap := sourceTerminalCap counters.length shots maxRows
    let packed := terminalPacked counters cap
    terminalMetadataReply cap maxRows shots (sourceTerminalMetadata packed.2 packed.1.length) =
      .ok (denseRows 0 counters).length := by
  let rows := denseRows 0 counters
  let cap := sourceTerminalCap counters.length shots maxRows
  obtain ⟨length, massBound⟩ := live_bounds counters 0
  rw [mass_matches] at massBound
  have capOk : rows.length ≤ cap := by
    dsimp only [rows, cap, sourceTerminalCap]
    omega
  have nonempty : 0 < rows.length := by
    cases h : rows with
    | cons r rs => simp
    | nil =>
      have m := dense_rows_mass 0 counters
      change mass rows = counters.sum at m
      rw [h, mass_matches] at m
      simp [FrameRows.mass] at m
      omega
  have takeAll : ((rows.map fun row => (row.key, row.count)).take cap) =
      rows.map (fun row => (row.key, row.count)) := by
    apply List.take_of_length_le
    simpa only [List.length_map] using capOk
  have flag : decide (cap < rows.length) = false :=
    decide_eq_false (Nat.not_lt.mpr capOk)
  have bounded : rows.length < 2^32 := Nat.lt_of_le_of_lt massBound shotsFits
  dsimp only
  rw [terminal_pack_ordered _ _ width]
  change terminalMetadataReply cap maxRows shots
    (sourceTerminalMetadata (decide (cap < rows.length))
      ((rows.map fun row => (row.key, row.count)).take cap).length) = .ok rows.length
  rw [takeAll, List.length_map, flag]
  simp only [sourceTerminalMetadata, Bool.false_eq_true, ↓reduceIte, Nat.mod_eq_of_lt bounded]
  change (if rows.length ≤ cap ∧ rows.length ≤ shots ∧ rows.length ≤ maxRows ∧
      (shots = 0 ∨ 0 < rows.length) then Except.ok rows.length
      else Except.error TerminalMetadataError.inconsistent) = _
  rw [ite_eq_left ⟨capOk, massBound, fits, Or.inr nonempty⟩]

-- An overfull positive table in this source model can only exceed the
-- common global limit: distinct positives already fit length and shots.
theorem terminal_over_limit (counters : List Nat) (shots maxRows : Nat)
    (mass_matches : counters.sum = shots) (width : counters.length ≤ 2^32)
    (overflow : maxRows < (denseRows 0 counters).length) :
    let cap := sourceTerminalCap counters.length shots maxRows
    let packed := terminalPacked counters cap
    terminalMetadataReply cap maxRows shots (sourceTerminalMetadata packed.2 packed.1.length) =
      .error (.entryCountLimit (maxRows+1) maxRows) := by
  obtain ⟨range, count⟩ := live_bounds counters 0
  rw [mass_matches] at count
  have shrunk : sourceTerminalCap counters.length shots maxRows = maxRows := by
    simp only [sourceTerminalCap]
    omega
  dsimp only
  rw [shrunk]
  have flag : (terminalPacked counters maxRows).2 = true := by
    rw [terminal_pack_ordered _ _ width]
    exact decide_eq_true overflow
  rw [flag]
  simp only [sourceTerminalMetadata, ite_true]
  have h : ∀ used : Nat,
      terminalMetadataReply maxRows maxRows shots [1, used, 0, 0] =
        .error (.entryCountLimit (maxRows+1) maxRows) := by
    intro used
    change (if maxRows = maxRows then (Except.error (.entryCountLimit (maxRows+1) maxRows) : Except TerminalMetadataError Nat)
      else .error .inconsistent) = _
    rw [ite_eq_left rfl]
  exact h _

-- The single result is driven by the same counter bank, not an arbitrary
-- successful metadata result or independently stipulated canonical rows.
theorem terminal_selected_result (checksum : Checksum) (request : Metadata)
    (schedule : List Nat) (choose : Nat → Nat)
    (coverage : (schedule.filter fun s => sourceTerminalActive s request.shots).Perm
      (List.range request.shots))
    (valid : ∀ s < request.shots, choose s < 2^request.qubits)
    (positive : 0 < request.shots) (limit : request.shots < 2^32) (width : request.qubits ≤ 32) :
    let chosen := (List.range request.shots).map choose
    let counts := terminalCounters (2^request.qubits)
      ((schedule.filter fun s => sourceTerminalActive s request.shots).map choose)
    let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap sourceEntryLimit request.shots
      (sourceTerminalMetadata packed.2 packed.1.length)
    let canonical := denseRows 0 (TerminalHistogram.counts (2^request.qubits) chosen)
    if canonical.length ≤ sourceEntryLimit then
      reply = .ok canonical.length ∧
        let observed := terminalObserved checksum request (terminalRows packed)
        (dense (2^request.qubits) observed).sum = request.shots ∧
          ∀ key, publicCount (2^request.qubits) observed key =
            if chosen.count key = 0 then none else some (chosen.count key)
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) := by
  dsimp only
  rw [terminal_active_history _ _ _ _ coverage valid limit]
  let chosen := (List.range request.shots).map choose
  let counts := TerminalHistogram.counts (2^request.qubits) chosen
  let canonical := denseRows 0 counts
  have countLength : counts.length = 2^request.qubits := TerminalHistogram.counts_length _ _
  have stateWidth : counts.length ≤ 2^32 := by
    rw [countLength]
    exact Nat.pow_le_pow_right (by decide) width
  have inRange : ∀ k ∈ chosen, k < 2^request.qubits := by
    intro k hk
    obtain ⟨s, active, rfl⟩ := List.mem_map.mp hk
    exact valid s (List.mem_range.mp active)
  have mass : counts.sum = request.shots :=
    (TerminalHistogram.preserves_shots _ _ inRange).trans (by simp [chosen])
  by_cases fits : canonical.length ≤ sourceEntryLimit
  · rw [ite_eq_left fits]
    refine ⟨?_, ?_⟩
    · simpa only [countLength] using
        terminal_metadata_success counts request.shots sourceEntryLimit mass positive limit stateWidth fits
    · have room : canonical.length ≤ sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit := by
        obtain ⟨length, count⟩ := live_bounds counts 0
        rw [countLength] at length
        rw [mass] at count
        dsimp only [sourceTerminalCap]
        exact Nat.le_min.mpr ⟨Nat.le_min.mpr ⟨length, count⟩, fits⟩
      have observed := terminal_selected_to_public checksum request schedule choose
        coverage valid limit width room
      rw [terminal_active_history _ _ _ _ coverage valid limit] at observed
      exact observed
  · rw [ite_eq_right fits]
    simpa only [countLength] using
      terminal_over_limit counts request.shots sourceEntryLimit mass stateWidth (Nat.lt_of_not_ge fits)

-- The typed overflowing metadata cannot advance past the decoding step
-- when the preceding effects succeeded and the actual decoder reports it.
theorem terminal_overflow_stops_publication (good : Gate → Bool)
    (passed : ∀ g ∈ [.sampleDispatch, .compactDispatch, .deviceSync, .metadataRead,
        .metadataView], good g = true)
    (reply : Except TerminalMetadataError Nat) (maxRows : Nat)
    (overflow : reply = .error (.entryCountLimit (maxRows+1) maxRows))
    (decodeGate : good .metadataDecode = (match reply with | .ok _ => true | .error _ => false)) :
    let route := sourceMetalEffects ++ sourceExtension.drop 2
    firstFailure good route = some .metadataDecode ∧
      Gate.rowsRead ∉ completed good route ∧ Gate.array ∉ completed good route := by
  subst reply
  obtain ⟨first, prior, stopped⟩ := source_bad_metadata_precedes_row_read good passed decodeGate
  exact ⟨first, by rw [prior]; decide, stopped⟩

-- At the 32-qubit terminal boundary (64-bit length), the final basis key
-- still fits the selected hash/row word.
example (i : Nat) (inside : i < 2^32) :
    sourceTerminalPack (i, 1) = (i, 1) := by
  simp [sourceTerminalPack, Nat.mod_eq_of_lt inside]

example : terminalPacked [0, 0, 0, 7] 4 = ([(3, 7)], false) ∧
    ¬ terminalPacked [0, 0, 0, 7] 4 = ([(2, 7)], false) := by
  have h := terminal_pack_ordered [0, 0, 0, 7] 4 (by change 4 ≤ 2^32; omega)
  rw [h]
  simp [denseRows]

#print axioms terminal_bindings
#print axioms terminal_selected_result
#print axioms terminal_selected_to_public
#print axioms terminal_metadata_success
#print axioms terminal_over_limit
#print axioms terminal_overflow_stops_publication
end CompactProducer
