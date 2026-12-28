#!/usr/bin/env bash
# Compile the actual Rust source witnesses and check the exact arithmetic.
set -euo pipefail
[[ $# == 1 || $# == 2 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
out=$1
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib packages used by noise-source}"
mkdir "$out"
out=$(cd -- "$out" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
python3 -B "$here/density_execution_probe.py" "$root" "$out" | tee "$out/rust.log"
if [[ $# == 2 ]]; then
    python3 -B "$here/check_density_execution_capture.py" "$2" "$out" | tee "$out/capture.log"
else
    echo 'Source/Lean only; authentic compiled capture was not checked.'
fi
export LEAN_PATH="$out:$LEAN_PATH"
lean -DwarningAsError=true -o "$out/Kraus.olean" "$here/Kraus.lean" | tee "$out/kraus.log"
lean -DwarningAsError=true -o "$out/GpuDensityExecution.olean" "$here/GpuDensityExecution.lean" \
    | tee "$out/lean.log"
if [[ $# == 2 ]]; then
    lean -DwarningAsError=true "$out/DensityExecutionCapture.lean" | tee "$out/capture-lean.log"
    if lean -DwarningAsError=true "$out/WrongDensityExecutionCapture.lean" > "$out/mutations-lean.log" 2>&1; then
        echo 'mutated density arithmetic passed' >&2
        exit 1
    fi
    [[ $(grep -c 'error:' "$out/mutations-lean.log") == 3 ]]
    [[ $(grep -c -E 'error: (unsolved goals|Tactic .rfl. failed)' "$out/mutations-lean.log") == 3 ]]
fi
if grep -q sorryAx "$out/lean.log"; then
    echo 'unexpected sorryAx' >&2
    exit 1
fi
