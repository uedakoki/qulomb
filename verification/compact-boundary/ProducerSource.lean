import ActualCompactProducer
import Source
import TerminalHistogram

namespace CompactProducer
open FrameRows

def sourceFrameFields (request : Metadata) (rows : List Row) : List (Nat × Nat) :=
  (sourceHeader.map fun field => (headerFieldWidths field, headerValue request rows field)) ++
    rows.flatMap fun row =>
      sourceTable.map fun (value, width) => (columnWidth rows width, columnValue value row)

theorem source_frame_fields (request : Metadata) (rows : List Row) :
    sourceFrameFields request rows = frameFields request rows := rfl

theorem source_envelope_constants :
    sourceWireTags = [0x434e4c51, 1, 1, 2, 1] ∧
      sourceHeaderSize = 32 ∧ sourceChecksumSize = 4 ∧
      sourceSmallWidth = 4 ∧ sourceLargeWidth = 8 := by decide

-- Each metadata/row view is a live u32 slice on the reviewed host
-- path. These two source values select logical columns, not their wire widths.
def sourceMetalRow (key count : Nat) : Row :=
  let lanes := [key, count]
  ⟨lanes[sourceMetalColumns.1]?.getD 0, lanes[sourceMetalColumns.2]?.getD 0⟩

theorem source_metal_row (key count : Nat) : sourceMetalRow key count = ⟨key, count⟩ := rfl

theorem source_metal_rows (rows : List Row) :
    rows.map (fun row => sourceMetalRow row.key row.count) = rows := by
  have point (r : Row) : sourceMetalRow r.key r.count = r := by
    cases r
    exact source_metal_row _ _
  simp [point]

theorem source_metal_prefix (capacity rows : Nat) (valid : rows ≤ capacity) :
    sourceRowWords * 4 * rows + sourceRowWords * 4 * (capacity - rows) =
      sourceRowWords * 4 * capacity ∧
    sourceMetadataWords * 4 + sourceRowWords * 4 * rows ≤
      sourceMetadataWords * 4 + sourceRowWords * 4 * capacity := by
  simpa [sourceRowWords, sourceMetadataWords] using metal_readback_prefix capacity rows valid

-- Both producers route the checked logical rows to the same encoder. The Metal
-- hypothesis is that its checked prefix contains the ordered [key,count] rows
-- supplied by the existing device compaction theorem. The CPU leg's original
-- basis index property is dense_member in Producer.lean.
theorem source_same_canonical_bytes (checksum : Checksum) (request : Metadata) (rows : List Row) :
    encodeFrame checksum (sourceFrameFields request (rows.map fun r => sourceMetalRow r.key r.count)) =
      encodeFrame checksum (frameFields request rows) := by
  rw [source_metal_rows, source_frame_fields]

theorem source_v1_decodes (checksum : Checksum) (request : Metadata) (rows : List Row)
    (precision : request.precision = 1 ∨ request.precision = 2)
    (qubits : request.qubits ≤ 63) (rowsAdmitted : rows.length ≤ CompactBoundary.sourceEntryLimit)
    (shots : request.shots < 2^64)
    (fits : ∀ row ∈ rows, row.key < 2^64 ∧ row.count < 2^64) :
    let fields := sourceFrameFields request rows
    decodeFrame checksum (fields.map Prod.fst) (encodeFrame checksum fields) = some fields := by
  rw [source_frame_fields]
  rw [CompactBoundary.entry_limit_matches_v1] at rowsAdmitted
  exact v1_producer_decodes _ _ _ precision qubits rowsAdmitted shots fits

theorem source_public (checksum : Checksum) (request : Metadata) (rows : List Row)
    (valid : legal (2^request.qubits) none rows) (total : mass rows = request.shots)
    (native : request.shots < 2^32) (qubits : request.qubits ≤ 63) :
    let raw := encodeFrame checksum (sourceFrameFields request rows)
    let observed := CompactBoundary.readRows (atByte raw) rows.length
      (columnWidth rows .index) (columnWidth rows .count)
    (CompactBoundary.dense (2^request.qubits) observed).sum = request.shots ∧
      (∀ key, CompactBoundary.publicCount (2^request.qubits) observed key =
        (rows.find? (fun row => row.key == key)).map Row.count) ∧
      (∀ row ∈ observed, row.count < 2^32) := by
  rw [source_frame_fields]
  exact canonical_public _ _ _ valid total native qubits

-- The straight-line positive path begins after plan/initial execution succeeds.
-- The opaque effects report success or a typed error; no driver model is assumed.
open CompactBoundary

theorem source_metal_effect_order :
    sourceMetalEffects =
      [.sampleDispatch, .compactDispatch, .deviceSync, .metadataRead, .metadataView,
       .metadataDecode, .rowPrefix, .rowsRead, .rowsView, .rowsDecode, .frameEncode] := rfl

-- Reuse the actual extension's decode/translation/array tail. On a producer
-- error the array is never built, so the public adapter receives no partial rows.
theorem source_metal_first_failure (good : Gate → Bool) (before after : List Gate)
    (failed : Gate) (split : sourceMetalEffects = before ++ failed :: after)
    (earlier : ∀ g ∈ before, good g = true) (bad : good failed = false) :
    let route := sourceMetalEffects ++ sourceExtension.drop 2
    firstFailure good route = some failed ∧ completed good route = before ∧
      Gate.array ∉ completed good route := by
  have result := first_failed_gate good before (after ++ sourceExtension.drop 2) failed earlier bad
  have agrees : sourceMetalEffects ++ sourceExtension.drop 2 =
      before ++ failed :: (after ++ sourceExtension.drop 2) := by
    rw [split, List.append_assoc, List.cons_append]
  have notBefore : Gate.array ∉ before := fun member => by
    have absent : Gate.array ∉ sourceMetalEffects := by decide
    apply absent
    rw [split]
    exact List.mem_append_left _ member
  dsimp only
  rw [agrees]
  exact ⟨result.1, result.2, by rw [result.2]; exact notBefore⟩

theorem source_failed_sync_precedes_readback (good : Gate → Bool)
    (draw : good .sampleDispatch = true) (compact : good .compactDispatch = true)
    (failed : good .deviceSync = false) :
    firstFailure good (sourceMetalEffects ++ sourceExtension.drop 2) = some .deviceSync ∧
      completed good (sourceMetalEffects ++ sourceExtension.drop 2) =
        [.sampleDispatch, .compactDispatch] ∧
      Gate.array ∉ completed good (sourceMetalEffects ++ sourceExtension.drop 2) :=
  source_metal_first_failure good [.sampleDispatch, .compactDispatch]
    (sourceMetalEffects.drop 3) .deviceSync rfl (by simp [draw, compact]) failed

theorem source_bad_metadata_precedes_row_read (good : Gate → Bool)
    (earlier : ∀ g ∈ [.sampleDispatch, .compactDispatch, .deviceSync, .metadataRead,
      .metadataView], good g = true) (failed : good .metadataDecode = false) :
    firstFailure good (sourceMetalEffects ++ sourceExtension.drop 2) = some .metadataDecode ∧
      completed good (sourceMetalEffects ++ sourceExtension.drop 2) =
        [.sampleDispatch, .compactDispatch, .deviceSync, .metadataRead, .metadataView] ∧
      Gate.array ∉ completed good (sourceMetalEffects ++ sourceExtension.drop 2) :=
  source_metal_first_failure good _ (sourceMetalEffects.drop 6) .metadataDecode rfl earlier failed

-- BackendExecutionFailed and CompactNativeCounts use a structured runtime
-- error, not the capability discriminator which permits same-device fallback.
theorem source_metal_runtime_failure_not_retried (shots : Nat)
    (positive : 0 < shots) (width : shots ≤ 2^32 - 1) :
    TerminalRoutes.Action.multinomial ∉ TerminalRoutes.sourceStandard "metal" false shots .other :=
  rejected_frame_not_retried "metal" false shots (by simp) (by simp) positive width

-- Successful Metal compaction supplies these rows when it sees the histogram
-- of the in-range selected basis sequence. This does not assert how the GPU
-- chooses that sequence, or that capacity/fences/readback always succeed.
theorem source_metal_histogram_public (checksum : Checksum) (request : Metadata)
    (chosen : List Nat) (valid : ∀ key ∈ chosen, key < 2^request.qubits)
    (total : chosen.length = request.shots) (native : request.shots < 2^32)
    (qubits : request.qubits ≤ 63) :
    let rows := denseRows 0 (TerminalHistogram.counts (2^request.qubits) chosen)
    let raw := encodeFrame checksum (sourceFrameFields request rows)
    let observed := readRows (atByte raw) rows.length
      (columnWidth rows .index) (columnWidth rows .count)
    (dense (2^request.qubits) observed).sum = request.shots ∧
      ∀ key, publicCount (2^request.qubits) observed key =
        if chosen.count key = 0 then none else some (chosen.count key) := by
  let states := 2^request.qubits
  let counts := TerminalHistogram.counts states chosen
  let rows := denseRows 0 counts
  have members (row : Row) : row ∈ rows ↔
      row.key < states ∧ row.count = chosen.count row.key ∧ row.count ≠ 0 := by
    change row ∈ denseRows 0 counts ↔ _
    rw [dense_member]
    constructor
    · rintro ⟨j, found, key, positive⟩
      simp only [Nat.zero_add] at key
      subst j
      change (TerminalHistogram.counts states chosen)[row.key]? = some row.count at found
      simp only [TerminalHistogram.counts, List.getElem?_ofFn] at found
      split at found
      · rename_i fits
        exact ⟨fits, (Option.some.inj found).symm, positive⟩
      · contradiction
    · rintro ⟨fits, count, positive⟩
      exact ⟨row.key, by simp [counts, TerminalHistogram.counts, fits, count], by simp, positive⟩
  have legalRows : legal states none rows := by
    refine ⟨?_, dense_rows_sorted _ _⟩
    intro row member
    obtain ⟨fits, _, positive⟩ := (members row).mp member
    exact ⟨by omega, fits, by simp [acceptedAfter]⟩
  have totalRows : mass rows = request.shots :=
    (dense_rows_mass 0 counts).trans ((TerminalHistogram.preserves_shots states chosen valid).trans total)
  obtain ⟨massEq, outcome, _⟩ := source_public checksum request rows legalRows totalRows native qubits
  dsimp only at outcome ⊢
  refine ⟨massEq, fun key => ?_⟩
  rw [outcome]
  cases find : rows.find? (fun row => row.key == key) with
  | none =>
    by_cases zero : chosen.count key = 0
    · simp [zero]
    · have inside := valid key (List.count_pos_iff.mp (by omega))
      have has := (members ⟨key, chosen.count key⟩).mpr ⟨inside, rfl, zero⟩
      exact False.elim ((List.find?_eq_none.mp find) _ has (by simp))
  | some row =>
    have has := List.mem_of_find?_eq_some find
    have same : row.key = key := by simpa using List.find?_some find
    obtain ⟨_, matched, positive⟩ := (members row).mp has
    rw [same] at matched
    simp [← matched, positive]

#print axioms source_metal_histogram_public

#print axioms source_metal_first_failure
#print axioms source_failed_sync_precedes_readback
#print axioms source_bad_metadata_precedes_row_read
#print axioms source_metal_runtime_failure_not_retried

#print axioms source_same_canonical_bytes
#print axioms source_metal_row
#print axioms source_v1_decodes
#print axioms source_public
end CompactProducer
