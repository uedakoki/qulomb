#!/usr/bin/env bash
# Verify actual shared trajectory terminal source, with an optional compiler capture.
set -euo pipefail
[[ $# == 1 || $# == 2 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib dependencies used by noise-source}"
mkdir "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
export PYTHONPATH="$root/verification/pair-index${PYTHONPATH:+:$PYTHONPATH}"
# The active backend facades, not dormant declarations with the same name,
# must reach the projected trajectory loops. Reuse the reviewed whole rows.
awk '
  $2 == "crates/qulomb-core/src/simulator/metal.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime/cuda.rs" {
    if (seen[$2]++) duplicate = 1
    count++
    print
  }
  END { exit duplicate || count != 3 }
' "$root/verification/raw-gpu-geometry/admission.sha256" > "$out/gpu-facades.sha256"
python3 -B "$root/verification/check_capture_source.py" "$root" "$out/gpu-facades.sha256"
python3 -B "$here/trajectory_terminal_probe.py" "$root" "$out" | tee "$out/rust.log"
export LEAN_PATH="$out:$LEAN_PATH"
lean -DwarningAsError=true -o "$out/ConditionalPath.olean" "$here/ConditionalPath.lean" \
    | tee "$out/conditional.log"
lean -DwarningAsError=true -o "$out/TrajectoryTerminal.olean" "$here/TrajectoryTerminal.lean" \
    | tee "$out/lean.log"
lean -DwarningAsError=true -o "$out/MeasurementSeed.olean" "$root/verification/pair-index/MeasurementSeed.lean" \
    | tee "$out/seed-reference.log"
(cd -- "$out"; lean -DwarningAsError=true -o ActualGpuTrajectorySeed.olean ActualGpuTrajectorySeed.lean)
lean -DwarningAsError=true "$here/GpuTrajectorySeeded.lean" | tee "$out/seed-lean.log"
if [[ $# == 2 ]]; then
    python3 -B "$here/trajectory_terminal_capture.py" "$2" "$out" | tee "$out/capture.log"
    lean -DwarningAsError=true "$out/TrajectoryTerminalCapture.lean" | tee "$out/capture-lean.log"
    if lean -DwarningAsError=true "$out/WrongTrajectoryTerminalCapture.lean" > "$out/mutations.log" 2>&1; then
        echo 'mutated trajectory reduction arithmetic passed' >&2
        exit 1
    fi
    [[ $(grep -c 'error:' "$out/mutations.log") == 2 ]]
    [[ $(grep -c -E 'error: Tactic .rfl. failed' "$out/mutations.log") == 2 ]]
else
    echo 'Source proof only; no compiler capture checked.'
fi
if grep -q sorryAx "$out/lean.log"; then
    echo 'unexpected sorryAx' >&2
    exit 1
fi
