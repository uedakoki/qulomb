#!/usr/bin/env bash
set -euo pipefail
umask 077
if (($# != 1)); then
    echo "usage: $0 NEW_PROOF_DIRECTORY" >&2
    exit 2
fi
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$stage/../.." && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
lean --version | tee "$out/lean-version.txt"
grep -q 'Lean (version 4\.36\.0,' "$out/lean-version.txt"
git -C "$root" log -1 --format='%H %T %P' > "$out/source.txt"
lean -DwarningAsError=true --run "$stage/Admission.lean" > "$out/table.tsv"
if grep -q 'sorryAx' "$out/table.tsv"; then
    echo "incomplete admission theorems" >&2
    exit 1
fi
PYTHONPATH="$root/verification/pair-index:$root/verification/noise-source" \
    python3 -B "$stage/check_source.py" "$out"

# Import the existing error carrier, including its live Rust/Python projection.
shots="$root/verification/measurement-source"
python3 -B "$shots/lower_gpu_shot_publication.py" "$root" > "$out/ActualGpuShotPublication.lean"
cp "$shots/GpuShotPublication.lean" "$out/"
export LEAN_PATH="$out"
(
    cd "$out"
    for unit in ActualGpuShotPublication GpuShotPublication; do
        lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
    done
)
export PYTHONPATH="$root/verification/pair-index:$root/verification/noise-source:$root/verification/state-ownership:$shots"
python3 -B "$stage/check_resources.py" "$out"
