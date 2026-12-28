#!/usr/bin/env bash
set -euo pipefail
umask 077
(($# == 2)) || { echo "usage: $0 NEW_PROOF_OUTPUT (COMPILER_OUTPUT|--source-only)" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)

export PYTHONPATH="$root/verification/noise-source:$root/verification/cuda-schedule-source"
python3 -B -c 'from pathlib import Path; import sys; from lower_mixed import active_source; active_source(Path(sys.argv[1]))' "$root"
printf '%s\n' "$(lean --version)" | tee "$out/lean-version.txt"
grep -q 'Lean (version 4.36.0,' "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
python3 -B "$here/check_source.py" "$root" > "$out/NativePauliRotation.lean"
cp "$here/PauliRotation.lean" "$out/"
(
    cd -- "$out"
    LEAN_PATH="$out" lean -DwarningAsError=true -o NativePauliRotation.olean NativePauliRotation.lean
    LEAN_PATH="$out" lean -DwarningAsError=true PauliRotation.lean | tee axioms.log
)
if [[ $2 != --source-only ]]; then
    compiled=$(cd -- "$2" && pwd)
    python3 -B "$here/check_msl.py" "$compiled" | tee "$out/emitted.log"
fi
python3 -B "$here/check_routes.py" "$root" "$out" | tee "$out/routes.log"

# Preserve the Metal wiring negative. On CUDA turn Y into X: the same
# XOR partners and norm now carry a different complex phase.
for backend in metal cuda; do
    bad="$out/wrong-$backend-y-mask"
    python3 -B - "$root" "$bad" "$backend" <<'PY'
import sys
from pathlib import Path

shader = Path("crates/qulomb-core/src/kernels/rotation_run.rs")
target = Path(sys.argv[2]) / shader
target.parent.mkdir(parents=True)
target.write_bytes((Path(sys.argv[1]) / shader).read_bytes())
for backend, file in (
    ("metal", "metal/dispatch.rs"),
    ("cuda", "runtime/cuda/kernels.rs"),
    ("run", "runtime/rotation.rs"),
):
    path = Path("crates/qulomb-core/src/simulator") / file
    source = (Path(sys.argv[1]) / path).read_text()
    dest = Path(sys.argv[2]) / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if backend != sys.argv[3]:
        dest.write_text(source)
        continue
    old = """                flip_mask |= mask;
                y_mask |= mask;"""
    if backend == "cuda":
        old += "\n                y_count_mod_four = (y_count_mod_four + 1) % 4;"
        new = "                flip_mask |= mask;"
    else:
        new = old.replace("y_mask", "z_mask")
    assert source.count(old) == 1
    dest.write_text(source.replace(old, new))
PY
    python3 -B "$here/check_source.py" --mask-only "$bad" > "$bad/NativePauliRotation.lean"
    # Check the two mask theorems on mutants. The stock run checks the full file.
    sed '/^theorem cuda_angles_and_slots /,$d' "$here/PauliRotation.lean" > "$bad/PauliRotation.lean"
    (
        cd -- "$bad"
        LEAN_PATH="$bad" lean -DwarningAsError=true -o NativePauliRotation.olean NativePauliRotation.lean
        if LEAN_PATH="$bad" lean -DwarningAsError=true PauliRotation.lean > reject.log 2>&1; then
            echo "wrong Y mask passed Lean" >&2
            exit 1
        fi
        grep -q 'error: Tactic .decide. proved' reject.log
        grep -x 'is false' reject.log
        if [[ $backend == metal ]]; then
            grep -F 'sourceMaskFlags Axis.y = (true, true, false, true)' reject.log
        else
            grep -F 'cudaMaskFlags Axis.y = sourceMaskFlags Axis.y' reject.log
        fi
    )
done
