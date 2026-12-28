#!/usr/bin/env bash
set -euo pipefail
if (($# < 1 || $# > 2)) || { (($# == 2)) && [[ "$2" != --metal-race ]]; }; then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY [--metal-race]" >&2
    exit 2
fi
if [[ "$#" == 2 ]]; then
    mathlib="${LEAN_PATH:?set the pinned Mathlib LEAN_PATH for --metal-race}"
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
mkdir -- "$1"
cd -- "$1"
export LEAN_PATH="$PWD"
version=$(lean --version)
[[ "$version" == "Lean (version 4.36.0,"* ]]
git -C "$root" log -1 --format='%H %T %P' >source.txt
cp "$here/"{FrameRows,Boundary,Source,Producer,ProducerSource,CompactCounts,TerminalSelected,Consumer}.lean .
cp "$root/verification/measurement-source/"{TerminalRoutes,TerminalHistogram}.lean .
python3 -B "$here/check_source.py" "$root" >ActualCompactBoundary.lean
python3 -B "$root/verification/measurement-source/extract_terminal_routes.py" \
    "$root/python/qulomb_quri" "$root/crates/qulomb-core/src/simulator/cpu/sampling.rs" \
    >TerminalRouteSource.lean
python3 -B "$here/check_producer.py" "$root" >ActualCompactProducer.lean
for leaf in FrameRows Boundary ActualCompactBoundary TerminalRouteSource TerminalRoutes Source \
    Producer ActualCompactProducer TerminalHistogram ProducerSource CompactCounts TerminalSelected Consumer; do
    lean -DwarningAsError=true -o "$leaf.olean" "$leaf.lean"
done

# Consume the actual conclusions, not just their declaration names.
lean -DwarningAsError=true --stdin <<'LEAN'
import TerminalSelected
import Consumer
import Lean.Elab.Command
import Lean.Util.CollectAxioms
open CompactBoundary CompactProducer FrameRows

-- Allocation roles and the actual completed pair, not only the caller's
-- spelling of the fields. This is nominal source identity, not driver ABI.
example : sourceTerminalPlaneRoles =
    [["state_re", "state_im"], ["re_handle", "state_re", "im_handle", "state_im"],
     ["re_handle", "im_handle"], ["re_handle", "im_handle"], ["re_handle", "im_handle"],
     ["re_handle", "im_handle"], ["re_handle:len", "im_handle:len"]] := rfl

example (good : Gate → Bool) (draw : good .sampleDispatch = true)
    (compact : good .compactDispatch = true) (failed : good .deviceSync = false) :
    Gate.metadataRead ∉ completed good (sourceMetalEffects ++ sourceExtension.drop 2) := by
  rw [(source_failed_sync_precedes_readback good draw compact failed).2.1]
  decide

example (checksum : Checksum) (request : Metadata) (chosen : List Nat)
    (valid : ∀ key ∈ chosen, key < 2^request.qubits)
    (total : chosen.length = request.shots) (native : request.shots < 2^32)
    (qubits : request.qubits ≤ 63) :
    let rows := denseRows 0 (TerminalHistogram.counts (2^request.qubits) chosen)
    let raw := encodeFrame checksum (sourceFrameFields request rows)
    let observed := readRows (atByte raw) rows.length
      (columnWidth rows .index) (columnWidth rows .count)
    (dense (2^request.qubits) observed).sum = request.shots ∧
      ∀ key, publicCount (2^request.qubits) observed key =
        if chosen.count key = 0 then none else some (chosen.count key) :=
  source_metal_histogram_public checksum request chosen valid total native qubits

example (checksum : Checksum) (request : Metadata) (schedule : List Nat) (choose : Nat → Nat)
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
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) :=
  terminal_selected_result checksum request schedule choose coverage valid positive limit width

example (good : Gate → Bool)
    (passed : ∀ g ∈ [.sampleDispatch, .compactDispatch, .deviceSync, .metadataRead,
        .metadataView], good g = true)
    (counts : List Nat) (shots maxRows : Nat)
    (mass_matches : counts.sum = shots) (width : counts.length ≤ 2^32)
    (over : maxRows < (denseRows 0 counts).length) :
    let cap := sourceTerminalCap counts.length shots maxRows
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap maxRows shots (sourceTerminalMetadata packed.2 packed.1.length)
    let route := sourceMetalEffects ++ sourceExtension.drop 2
    good .metadataDecode = (match reply with | .ok _ => true | .error _ => false) →
      firstFailure good route = some .metadataDecode ∧
        Gate.rowsRead ∉ completed good route ∧ Gate.array ∉ completed good route := by
  dsimp only
  intro decoded
  have status := terminal_over_limit counts shots maxRows mass_matches width over
  dsimp only at status
  rw [status] at decoded
  exact terminal_overflow_stops_publication good passed (.error (.entryCountLimit (maxRows+1) maxRows))
    maxRows rfl decoded

-- This type is independent of the values extracted from the Rust reader.
example : CompactConsumer.actual = CompactConsumer.v1 := CompactConsumer.source_wire

example (checksum : Checksum) (raw : List Nat) (request : Metadata)
    (l : CompactConsumer.Layout)
    (header : CompactConsumer.readLayout CompactConsumer.actual raw = .ok l)
    (validated : CompactConsumer.validate CompactConsumer.actual checksum raw l = .ok ())
    (agreed : CompactConsumer.agrees l.metadata request) :
    CompactConsumer.consume CompactConsumer.actual checksum raw request true true =
      .ok (dense (2^request.qubits) (CompactConsumer.rowsOf raw l),
        publicCount (2^request.qubits) (CompactConsumer.rowsOf raw l)) :=
  CompactConsumer.publish_exact CompactConsumer.actual checksum raw request l header validated agreed

-- Require the same accepted frame in both forms of the bridge: dense counts
-- and the public map, not just a matching total or a successful phase name.
example (checksum : Checksum) (raw : List Nat) (request : Metadata)
    (l : CompactConsumer.Layout) (result : CompactConsumer.Public)
    (header : CompactConsumer.readLayout CompactConsumer.actual raw = .ok l)
    (shots : request.shots < 2^32)
    (accepted : CompactConsumer.consume CompactConsumer.actual checksum raw request true true =
      .ok result) :
    result.1.sum = request.shots ∧
    (∀ key, result.2 key =
      ((CompactConsumer.rowsOf raw l).find? (fun row => row.key == key)).map Row.count) ∧
    ∀ row ∈ CompactConsumer.rowsOf raw l, row.count < 2^32 :=
  (CompactConsumer.successful_frame CompactConsumer.actual checksum raw request l result
    header shots accepted).2.2

example (checksum : Checksum) (raw : List Nat) (request : Metadata)
    (l : CompactConsumer.Layout) (sparseOk denseOk : Bool) :
    (∀ why, CompactConsumer.decode CompactConsumer.actual checksum raw sparseOk = .error why →
      CompactConsumer.consume CompactConsumer.actual checksum raw request sparseOk denseOk =
        .error (.codec why)) ∧
    (∀ rows, CompactConsumer.decode CompactConsumer.actual checksum raw sparseOk = .ok (l,rows) →
      ¬ CompactConsumer.agrees l.metadata request →
      CompactConsumer.consume CompactConsumer.actual checksum raw request sparseOk denseOk =
        .error .requestMismatch) :=
  ⟨CompactConsumer.first_codec_failure CompactConsumer.actual checksum raw request sparseOk denseOk,
   fun rows => CompactConsumer.first_request_mismatch CompactConsumer.actual checksum raw request l
    rows sparseOk denseOk⟩

-- A valid layout is not yet validated metadata. Even if the qubit
-- count is also wrong, the checksum mismatch is the first codec failure.
example (checksum : Checksum) (raw : List Nat) (request : Metadata)
    (l : CompactConsumer.Layout) (sparseOk denseOk : Bool)
    (header : CompactConsumer.readLayout CompactConsumer.actual raw = .ok l)
    (bad : raw.drop (raw.length-4) ≠ checksumBytes checksum (raw.take (raw.length-4))) :
    CompactConsumer.consume CompactConsumer.actual checksum raw request sparseOk denseOk =
      .error (.codec .checksum) := by
  apply CompactConsumer.first_codec_failure
  exact CompactConsumer.crc_first CompactConsumer.actual checksum raw l header bad

example (checksum : Checksum) (raw : List Nat) (request : Metadata)
    (sparseOk denseOk f64 : Bool) (device : String) (fault : CompactConsumer.Fault)
    (native : device = "cpu" ∨ device = "metal") (mode : ¬ (device = "cpu" ∧ f64))
    (positive : 0 < request.shots) (width : request.shots ≤ 2^32-1)
    (failed : CompactConsumer.consume CompactConsumer.actual checksum raw request sparseOk denseOk =
      .error fault) :
    sourceFrameErrorCode = "backend_execution_failed" ∧ sourceFrameErrorCategory = "runtime" ∧
    TerminalRoutes.sourceStandard device f64 request.shots (CompactConsumer.routeReply fault) =
      [.convert, .nextNativeSeed, .nativeCount, .propagate] :=
  (CompactConsumer.source_failure_no_retry checksum raw request sparseOk denseOk f64 device fault
    native mode positive width failed).2

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``CompactConsumer.source_wire, ``CompactConsumer.publish_exact,
      ``CompactConsumer.successful_frame, ``CompactConsumer.first_codec_failure,
      ``CompactConsumer.first_request_mismatch, ``CompactConsumer.crc_first,
      ``CompactConsumer.source_failure_no_retry] do
    let extra := (← Lean.collectAxioms name).filter (fun use => !allowed.contains use)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {name}: {extra.toList}"
  Lean.logInfo "compact consumer endpoints: foundation axiom allowlist checked"

LEAN

# Independent source drift checks, preserving the original checkout.
mkdir bad
git -C "$root" ls-files -z -- crates python verification |
    tar -C "$root" -cf - --null -T - | tar -x -C bad
python3 -B "$here/check_source.py" bad | cmp - ActualCompactBoundary.lean
python3 -B "$here/check_producer.py" bad | cmp - ActualCompactProducer.lean
reject() {
    local relative=$1 mutation=$2 checker=${3:-check_source.py}
    sed "$mutation" "$root/$relative" >"bad/$relative"
    if cmp -s "$root/$relative" "bad/$relative"; then
        echo "mutation did not change $relative"
        return 1
    fi
    if python3 -B "$here/$checker" bad >bad.log 2>&1; then
        echo "incorrectly accepted $relative: $mutation"
        return 1
    fi
    grep -E "unreviewed compact boundary:|unreviewed producer:" bad.log
    cp "$root/$relative" "bad/$relative"
}
reject crates/qulomb-core/src/compact_counts.rs \
    's/read_width(bytes, start + usize::from(index_width), count_width)/read_width(bytes, start, count_width)/'
reject python/qulomb_quri/_sampling_backend.py \
    's/np\.flatnonzero(payload)/np.flatnonzero(payload >= 0)/'
reject python/qulomb_quri/sampler.py \
    's/from ._sampling_backend import validated_sample_counts as _validated_sample_counts/from ._sampling_backend import validated_ideal_counts as _validated_sample_counts/'

# The public Python package can rebind Simulator after its original import.
reject python/qulomb/__init__.py '/^]$/a\
class Simulator(Simulator):\
    def _sample_compact_counts(self, *args, **kwargs):\
        counts, entries, size = super()._sample_compact_counts(*args, **kwargs)\
        return counts[::-1].copy(), entries, size'

# Changing the live bound must invalidate the independent v1 theorem.
codec=crates/qulomb-core/src/compact_counts.rs
sed 's/^const MAX_QUBITS: u16 = 63;$/const MAX_QUBITS: u16 = 64;/' "$root/$codec" >"bad/$codec"
python3 -B "$here/check_source.py" bad >bad/ActualCompactBoundary.lean
grep -Fx 'def sourceMaxQubits : Nat := 64' bad/ActualCompactBoundary.lean
lean -DwarningAsError=true -o bad/ActualCompactBoundary.olean bad/ActualCompactBoundary.lean
if LEAN_PATH="$PWD/bad:$LEAN_PATH" lean -DwarningAsError=true Source.lean >bad-width.log 2>&1; then
    echo "incorrectly admitted width 64"
    exit 1
fi
grep -F 'omega could not prove the goal' bad-width.log


# The reviewed row reader still compiles and emits with swapped columns:
# the source-derived Lean function, not the fingerprint, must reject it.
cp "$root/$codec" "bad/$codec"
# Setting a tiny cap must not produce the same admitted two-row model.
mkdir bad-cap
sed 's/^pub const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = 1 << 24;$/pub const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = 1;/' \
    "$root/$codec" >"bad/$codec"
python3 -B "$here/check_source.py" bad >bad-cap/ActualCompactBoundary.lean
grep -Fx 'def sourceEntryLimit : Nat := 1' bad-cap/ActualCompactBoundary.lean
lean -DwarningAsError=true -o bad-cap/ActualCompactBoundary.olean \
    bad-cap/ActualCompactBoundary.lean
if LEAN_PATH="$PWD/bad-cap:$LEAN_PATH" lean -DwarningAsError=true Source.lean >bad-cap.log 2>&1; then
    echo "incorrectly admitted a codec limit that rejects a legal two-row table"
    exit 1
fi
grep -F 'sourceEntryLimit = 2 ^ 24' bad-cap.log
cp "$root/$codec" "bad/$codec"

# Keep a well-formed precision-tag grammar and identical payload bytes.
# Swapping the two decode arms alone is not the producer or a CRC failure.
mkdir bad-precision
sed -e 's/1 => Ok(Self::F32),/2 => Ok(Self::F32),/' \
    -e 's/2 => Ok(Self::F64),/1 => Ok(Self::F64),/' "$root/$codec" >"bad/$codec"
python3 -B "$here/check_source.py" bad >bad-precision/ActualCompactBoundary.lean
grep -F 'if tag = 2 then some 1 else if tag = 1 then some 2' \
    bad-precision/ActualCompactBoundary.lean
lean -DwarningAsError=true -o bad-precision/ActualCompactBoundary.olean \
    bad-precision/ActualCompactBoundary.lean
# Source.olean carries the original imported projection; rebuild it on
# this changed finite model before testing the current Consumer proof.
cp Source.lean Consumer.lean bad-precision/
(
    cd bad-precision
    LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o Source.olean Source.lean >source.log
    if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true Consumer.lean >consumer.log 2>&1; then
        echo "incorrectly admitted swapped precision tags"
        exit 1
    fi
    grep -F 'unsolved goals' consumer.log
)
cp "$root/$codec" "bad/$codec"

# Keep the actual synchronization of both buffers, even when the caller
# still appears to validate metadata and only read a checked row prefix.
reject crates/qulomb-core/src/simulator/metal/device.rs \
    's/client.sync_buffers(outputs.iter().copied())/client.sync_buffers(std::iter::empty::<\&cubecl::server::Handle>())/' \
    check_producer.py

# Pin both real handoffs without changing the native source. Neither a
# different device arm nor rewriting legal rows after validation is transparent.
reject crates/qulomb-python/src/simulator/core.rs \
    's/let result = metal::sample_compact_counts_with_options_and_metrics(/let result = cpu::sample_compact_counts_with_options_and_metrics(/'
reject "$codec" \
    '/validate_value(metadata, \&entries)?;/a\        let entries = entries.into_iter().map(|r| CompactNativeCount { state_index: r.state_index ^ 1, ..r }).collect();' \
    check_producer.py

bridge=crates/qulomb-core/src/simulator/compact_counts.rs
reject "$bridge" 's/\.map(|(payload, _)| payload)/.map(|_| Vec::new())/' check_producer.py
reject "$bridge" 's/Ok((payload, entry_count))/Ok((payload, counts.len()))/' check_producer.py
reject crates/qulomb-core/src/simulator/cpu/sampling.rs \
    's/^        payload_entry_count,$/        payload_entry_count: result.counts.len(),/' \
    check_producer.py

# Both Metal helpers must use the actual shared encoder/decoder limit.
reader=crates/qulomb-core/src/simulator/metal/readback.rs
layout=crates/qulomb-core/src/simulator/metal/resource.rs
reject "$layout" \
    '/^    compact_counts::MAX_COMPACT_NATIVE_COUNT_ENTRIES,$/d
/^use super::runtime::backend_panic_error;$/a\const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = 1;' \
    check_producer.py
reject "$reader" \
    's/CompactNativeCount, CompactNativeCountsError, MAX_COMPACT_NATIVE_COUNT_ENTRIES,/CompactNativeCount, CompactNativeCountsError,/
/^pub(super) fn decode_shot_metadata(/i\const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = 1;' \
    check_producer.py

# Both arguments have the same valid Rust type. Neither a different count
# allocation nor dropping one output from the fence is benign.
sampling=crates/qulomb-core/src/simulator/metal/sampling.rs
reject "$sampling" '/lifecycle.map_result(launch_compact_sample_counts(/,/))?;/ s/        \&counts_handle,/        \&rows_handle,/' \
    check_producer.py
reject "$sampling" 's/\[\&metadata_handle, \&rows_handle\]/[\&rows_handle]/' check_producer.py

# Preserving the count and metadata does not preserve the selected basis key.
reject crates/qulomb-core/src/kernels/sampler.rs \
    's/rows\[row\] = index as u32;/rows[row] = (index ^ 1) as u32;/' check_producer.py

# The original sampler.rs can remain byte-identical while a valid module
# path attribute selects a same-signature kernel writing the wrong key.
kernels=crates/qulomb-core/src/kernels
sed 's/rows\[row\] = index as u32;/rows[row] = (index ^ 1) as u32;/' \
    "$root/$kernels/sampler.rs" >"bad/$kernels/standard_review_sampler.rs"
reject "$kernels/mod.rs" '/^pub mod sampler;$/i\#[path = "standard_review_sampler.rs"]' check_producer.py

sed -e 's/state_index: u64::from(row\[0\])/state_index: u64::from(row[1])/' \
    -e 's/count: u64::from(row\[1\])/count: u64::from(row[0])/' "$root/$reader" >"bad/$reader"
mkdir bad-producer
python3 -B "$here/check_producer.py" bad >bad-producer/ActualCompactProducer.lean
grep -Fx 'def sourceMetalColumns : Prod Nat Nat := (1, 0)' bad-producer/ActualCompactProducer.lean
lean -DwarningAsError=true -o bad-producer/ActualCompactProducer.olean \
    bad-producer/ActualCompactProducer.lean
if LEAN_PATH="$PWD/bad-producer:$LEAN_PATH" \
    lean -DwarningAsError=true ProducerSource.lean >bad-producer.log 2>&1; then
    echo "incorrectly admitted switched compact Metal row columns"
    exit 1
fi
grep -F 'sourceMetalRow key count' bad-producer.log
cp "$root/$reader" "bad/$reader"

# Only the validated prefix may be requested from the real buffer.
sed 's/\.checked_sub(row_count)/.checked_sub(row_count + 1)/' "$root/$layout" >"bad/$layout"
if python3 -B "$here/check_producer.py" bad >bad-producer-prefix.log 2>&1; then
    echo "incorrectly admitted an expanded compact Metal readback prefix"
    exit 1
fi
grep -F 'unreviewed producer:' bad-producer-prefix.log
cp "$root/$layout" "bad/$layout"

if (($# == 2)); then
    # The ordinary parent check above authenticated the active sampler and host
    # route. Only the isolated typed negative below bypasses the source receipt.
    stage="$root/verification/measurement-source"
    source="$root/$kernels/sampler.rs"
    export LEAN_PATH="$PWD:$mathlib"
    export PYTHONPATH="$here"
    cp "$stage/"{MetalRaceHash,MetalTerminalScore}.lean .
    python3 -B "$stage/lower_terminal_score.py" "$source" > ActualTerminalScore.lean
    for leaf in MetalRaceHash ActualTerminalScore MetalTerminalScore; do
        lean -DwarningAsError=true -o "$leaf.olean" "$leaf.lean"
    done
    lean -DwarningAsError=true --stdin <<'LEAN'
import MetalTerminalScore
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open CompactBoundary CompactProducer FrameRows MetalTerminalScore ActualTerminalScore

example (seed shot key : Lane) :
    word seed shot key = MetalRaceHash.code (MetalRaceHash.raw seed shot key) := same_word seed shot key

-- The independent hash must receive this loop's shot and key, both in the
-- projected chooser and in the budget indexed by that same chooser.
example (seed : Lane) (shot key : Nat) :
    codeFor seed shot key =
      (MetalRaceHash.code (MetalRaceHash.raw seed (.ofNat 32 shot) (.ofNat 32 key))).toNat := by
  rw [← same_word]
  unfold codeFor
  with_reducible rfl

example (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat) (re im : Nat → ℚ) :
    selected r log seed shot width re im =
      (((List.range width).foldl (fun best key =>
        let p := mass r (re key) (im key)
        let code := MetalRaceHash.code (MetalRaceHash.raw seed (.ofNat 32 shot) (.ofNat 32 key))
        step best key p (score r (clock r log (unit r code.toNat)) p)) none).map Prod.fst).getD
        (width - 1) := by
  simp_rw [← same_word]
  unfold selected
  with_reducible rfl

example (r : ℚ → ℚ) (a p : ℚ) : score r a p = r (a/p) := native_quotient r a p

example (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat) (re im : Nat → ℚ)
    (budget : Nat → Budgets) (w : Nat) (h0 : r 0 = 0)
    (certified : Certified r log seed shot width re im budget w) :
    selected r log seed shot width re im = w :=
  selected_key r log seed shot width re im budget w h0 certified

example (r log : ℚ → ℚ) (seed : Lane) (request : Metadata) (checksum : Checksum)
    (schedule : List Nat) (re im : Nat → ℚ) (budget : Nat → Nat → Budgets) (w : Nat → Nat)
    (h0 : r 0 = 0) (covered : (schedule.filter fun s => sourceTerminalActive s request.shots).Perm
      (List.range request.shots))
    (positive : 0 < request.shots) (limit : request.shots < 2^32) (width : request.qubits ≤ 32)
    (valid : ∀ s < request.shots, Certified r log seed s (2^request.qubits) re im (budget s) (w s)) :
    let counts := terminalCounters (2^request.qubits)
      ((schedule.filter fun s => sourceTerminalActive s request.shots).map
        (fun s => selected r log seed s (2^request.qubits) re im))
    let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap sourceEntryLimit request.shots
      (sourceTerminalMetadata packed.2 packed.1.length)
    let expected := (List.range request.shots).map w
    let canonical := denseRows 0 (TerminalHistogram.counts (2^request.qubits) expected)
    if canonical.length ≤ sourceEntryLimit then
      reply = .ok canonical.length ∧
      let observed := terminalObserved checksum request (terminalRows packed)
      (dense (2^request.qubits) observed).sum = request.shots ∧
      ∀ k, publicCount (2^request.qubits) observed k =
        if expected.count k = 0 then none else some (expected.count k)
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) :=
  public_counts r log seed request checksum schedule re im budget w h0 covered positive limit width valid

-- Request component-wise key correctness, not merely conserved shot counts.
-- The numerical score terms come from the same live planes, seed and shot.
example (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat) (re im : Nat → ℚ) :
    let p := representedMass r re im
    let s := representedScore r log seed shot re im
    let k := selected r log seed shot width re im
    (k < width ∧ 0 < p k ∧ ∀ j < width, 0 < p j →
      s k < s j ∨ (s k = s j ∧ k ≤ j)) ∨
      ((∀ j < width, ¬ 0 < p j) ∧ k = width-1) := by
  simpa only [finiteMinimum, List.mem_range] using represented_selected r log seed shot width re im

example (r log : ℚ → ℚ) (seed : Lane) (shot width : Nat) (re im : Nat → ℚ)
    (nonempty : 0 < width) (empty : ∀ j < width, ¬ 0 < representedMass r re im j) :
    selected r log seed shot width re im = width - 1 ∧ width - 1 < width :=
  raw_fallback r log seed shot width re im nonempty empty

example (r log : ℚ → ℚ) (seed : Lane) (request : Metadata) (checksum : Checksum)
    (schedule : List Nat) (re im : Nat → ℚ) (w : Nat → Nat)
    (covered : (schedule.filter fun s => sourceTerminalActive s request.shots).Perm
      (List.range request.shots))
    (positive : 0 < request.shots) (limit : request.shots < 2^32) (width : request.qubits ≤ 32)
    (valid : ∀ shot < request.shots, let p := representedMass r re im
      let s := representedScore r log seed shot re im
      w shot < 2^request.qubits ∧ 0 < p (w shot) ∧ ∀ j < 2^request.qubits, 0 < p j →
        s (w shot) < s j ∨ (s (w shot) = s j ∧ w shot ≤ j)) :
    let counts := terminalCounters (2^request.qubits)
      ((schedule.filter fun s => sourceTerminalActive s request.shots).map
        (fun s => selected r log seed s (2^request.qubits) re im))
    let cap := sourceTerminalCap (2^request.qubits) request.shots sourceEntryLimit
    let packed := terminalPacked counts cap
    let reply := terminalMetadataReply cap sourceEntryLimit request.shots
      (sourceTerminalMetadata packed.2 packed.1.length)
    let expected := (List.range request.shots).map w
    let canonical := denseRows 0 (TerminalHistogram.counts (2^request.qubits) expected)
    if canonical.length ≤ sourceEntryLimit then
      reply = .ok canonical.length ∧
      let observed := terminalObserved checksum request (terminalRows packed)
      (dense (2^request.qubits) observed).sum = request.shots ∧
      ∀ k, publicCount (2^request.qubits) observed k =
        if expected.count k = 0 then none else some (expected.count k)
    else reply = .error (.entryCountLimit (sourceEntryLimit+1) sourceEntryLimit) :=
  public_finite_counts r log seed request checksum schedule re im w covered positive limit width
    (by simpa only [finiteMinimum, List.mem_range] using valid)

example (good : Gate → Bool) (before after : List Gate) (failed : Gate)
    (split : sourceMetalEffects = before ++ failed :: after)
    (early : ∀ g ∈ before, good g = true) (bad : good failed = false) :
    let route := sourceMetalEffects ++ sourceExtension.drop 2
    firstFailure good route = some failed ∧ completed good route = before ∧
      Gate.array ∉ completed good route :=
  source_metal_first_failure good before after failed split early bad

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``same_word, ``finite_tail, ``native_quotient, ``row_bounds, ``selected_key, ``public_counts,
      ``represented_selected, ``raw_fallback, ``public_finite_counts,
      ``source_metal_first_failure] do
    let extra := (← Lean.collectAxioms name).filter (fun use => !allowed.contains use)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {name}: {extra.toList}"
  Lean.logInfo "Metal terminal score endpoints: foundation axiom allowlist checked"
LEAN
    reject_race() {
        local case=$1 change=$2 projection=$3 diagnostic=$4
        mkdir "$case"
        sed "$change" "$source" >"$case/sampler.rs"
        if cmp -s "$source" "$case/sampler.rs"; then
            echo "Metal terminal mutation did not match: $case" >&2
            exit 1
        fi
        python3 -B "$stage/lower_terminal_score.py" "$case/sampler.rs" >"$case/ActualTerminalScore.lean"
        grep -F "$projection" "$case/ActualTerminalScore.lean"
        (
            cd "$case"
            LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o ActualTerminalScore.olean ActualTerminalScore.lean
            if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true ../MetalTerminalScore.lean >rejected.log 2>&1; then
                echo "Metal terminal semantic mutation still passed: $case" >&2
                exit 1
            fi
            grep -F "$diagnostic" rejected.log
        )
    }
    reject_race wrong-score \
        's/exponential_from_uniform(uniform) \/ probability/exponential_from_uniform(uniform) * probability/' \
        'r (clock * mass)' 'score r a p'
    reject_race wrong-tie 's/score < best_score/score <= best_score/' \
        'if score <= previous.2' 'current = earlier'

fi
