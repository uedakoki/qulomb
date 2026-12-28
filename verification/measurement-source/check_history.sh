#!/usr/bin/env bash
# Focused source replay. No device compilation, network access or dependency installation.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
bash "$here/wide/check_rank.sh" "$out/rank" >"$out/rank.log" 2>&1
bash "$here/../compact-boundary/check.sh" "$out/compact" >"$out/compact.log" 2>&1
cd "$out"
# On case-insensitive filesystems Lean finds the rank directory before Rank.olean.
if [[ -d Rank ]]; then ln -s rank/Rank.olean Rank.olean; fi
export LEAN_PATH="$out:$out/rank:$out/compact"
export PYTHONPATH="$here/../noise-source:$here/../pair-index"
metal="$root/crates/qulomb-core/src/simulator/metal/sampling.rs"
python3 -B "$here/lower_invocation.py" "$metal" > GateSource.lean
python3 -B "$here/lower_seed_origin.py" > SeedOrigin.lean
python3 -B "$here/extract_terminal_payload.py" "$root" --concurrent > TerminalPayloadSource.lean

# Reuse the CPU proof without importing the Aeneas-only loop and Vec operations.
{
    echo 'import ShotCountKey'
    echo 'namespace ActualHistogram'
    sed -n '/^private def validKey /,/^  exact fold keys \[\] valid (by simp)$/p' "$here/ActualHistogram.lean"
    echo 'end ActualHistogram'
} > EncodedCounts.lean
cp "$here/"{JointMeasurement,TerminalPayload,ConcurrentSampler,MeasurementHistory,GpuCall,TerminalHeader,TerminalBatch}.lean .
cp "$here/../quri-sampling/"{Publication,PublishedHistory}.lean .
for name in SeedOrigin EncodedCounts JointMeasurement TerminalPayloadSource TerminalPayload \
    ConcurrentSampler MeasurementHistory Publication PublishedHistory GateSource GpuCall TerminalHeader TerminalBatch; do
    lean -j1 -DwarningAsError=true -o "$name.olean" "$name.lean" > "$name.log" || {
        cat "$name.log" >&2
        exit 1
    }
done
lean -j1 -DwarningAsError=true --stdin <<'LEAN' | tee history.log
import GpuCall
import TerminalBatch
import PublishedHistory
open MeasurementHistory TerminalBatch
run_cmd do
  for decl in [``WideRank.source_collapse_reads_selected, ``GpuCall.published, ``GpuCall.refused,
      ``last_bit, ``traced_row, ``history_counts, ``QuriSampling.published_history, ``ideal_history, ``terminal_born,
      ``terminal_ideal, ``lost_high_bit, ``TerminalRoutes.native_standard_fallback_code,
      ``seed_effects, ``resolved_replay, ``rejected_iff, ``stop_batch, ``chosen_public, ``changed_request] do
    let axioms ← Lean.collectAxioms decl
    let extra := axioms.filter fun a => ![``propext, ``Classical.choice, ``Quot.sound].contains a
    unless extra.isEmpty do Lean.throwError m!"unexpected axioms in {decl}: {extra.toList}"
    Lean.logInfo m!"checked {decl}"
LEAN

# Each alternate must elaborate far enough to break the intended theorem.
reject() {
    local name=$1 file=$2 edit=$3 theorem=$4
    sed "$edit" "$file.lean" > "$name.lean"
    echo "#print axioms $theorem" >> "$name.lean"
    if lean -j1 "$name.lean" > "$name.log" 2>&1; then
        echo "$name unexpectedly accepted" >&2
        exit 1
    fi
    grep -F "$theorem" "$name.log" | grep -F sorryAx
}
reject Oldest MeasurementHistory 's/(basis, d) :: hits/hits ++ [(basis, d)]/' MeasurementHistory.replay
reject Truncated MeasurementHistory 's/publicKey (store (List.replicate words 0) hs)/(publicKey (store (List.replicate words 0) hs)) % 2^32/' MeasurementHistory.last_bit
reject Rewind TerminalBatch 's/(next, consume actual/(cursor, consume actual/' TerminalBatch.stop_batch
reject Mismatch TerminalBatch 's/¬ agrees l.metadata req/l.metadata.shots ≠ req.shots/' TerminalBatch.rejected_iff
reject Marginal MeasurementHistory 's/probability basis (scale e.factor (restrict e v)) rest/probability basis v rest/' MeasurementHistory.product_eq_joint

# Substitute the real plane for the imaginary one at each adapter boundary.
cuda="$root/crates/qulomb-core/src/simulator/runtime/cuda/execution.rs"
reject_plane() (
    local backend=$1 metal_input=$2 cuda_input=$3
    mkdir "$backend"
    cd "$backend"
    python3 -B "$here/lower_invocation.py" "$metal_input" "$cuda_input" > GateSource.lean
    grep -F "def ${backend}Pair " GateSource.lean | grep -F '(p.1, p.1)'
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -j1 -o GateSource.olean GateSource.lean
    if lean -j1 ../GpuCall.lean > alternate.log 2>&1; then exit 1; fi
    grep -F 'GpuCall.published' alternate.log | grep -F sorryAx
)
sed '/^ *launch_gate($/,/^ *)$/s/\&mut state.imag,/\&mut state.real,/' "$metal" > bad-metal.rs
sed 's/imag: s.imag.clone(),/imag: s.real.clone(),/' "$cuda" > bad-cuda.rs
sed '/^ *launch_unitary($/,/^ *)?/s/\&mut state.imag,/\&mut state.real,/' "$metal" > bad-unitary.rs
reject_plane metal "$PWD/bad-metal.rs" "$cuda"
reject_plane metalUnitary "$PWD/bad-unitary.rs" "$cuda"
reject_plane cuda "$metal" "$PWD/bad-cuda.rs"
