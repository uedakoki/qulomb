#!/usr/bin/env bash
set -euo pipefail
umask 077
(($# == 1)) || { echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
version=$(lean --version)
[[ $version == 'Lean (version 4.36.0,'* ]] || { echo "Lean 4.36.0 required" >&2; exit 1; }
out=$1
mkdir -- "$out"
out=$(cd -- "$out" && pwd)
export PYTHONPATH="$root/verification/noise-source"
printf '%s\n' "$version" > "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
python3 -B "$here/lower.py" "$root" > "$out/NativeDiagonal.lean"
cp "$here/DiagonalProof.lean" "$out/"
(
    cd -- "$out"
    LEAN_PATH="$out" lean -DwarningAsError=true -o NativeDiagonal.olean NativeDiagonal.lean
    LEAN_PATH="$out" lean -DwarningAsError=true -o DiagonalProof.olean DiagonalProof.lean
    cat <<'LEAN' > Assumptions.lean
import DiagonalProof
#print axioms DiagonalProof.host_dispatch_exact
#print axioms DiagonalProof.plane_indices
#print axioms DiagonalProof.requested_mask_bit
#print axioms DiagonalProof.lookup_exact
#print axioms DiagonalProof.multiply_projection
#print axioms DiagonalProof.source_run_matches_sequential
#print axioms DiagonalProof.source_state
LEAN
    LEAN_PATH="$out" lean -DwarningAsError=true Assumptions.lean | tee assumptions.txt
)
# Change one live expression in a disposable text copy; the same extractor and
# semantic proofs are used. The hash of everything outside that operand stays pinned.
for kind in offset control stride mask; do
    scratch="$out/wrong-$kind"
    src="$scratch/crates/qulomb-core/src"
    mkdir -p "$src/"{simulator/metal,simulator/fusion,kernels}
    for relative in simulator/metal/{execution,dispatch}.rs simulator/fusion/planner.rs kernels/diagonal.rs statevector.rs; do
        cp "$root/crates/qulomb-core/src/$relative" "$src/$relative"
    done
    python3 -B - "$src" "$kind" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
path, original, changed = {
    "offset": ("simulator/metal/execution.rs", ".checked_add(run.gates().len())", ".checked_add(0)"),
    "control": ("kernels/diagonal.rs", "(index_low & condition_low) == condition_low",
                "(index_low & condition_low) != condition_low"),
    "mask": ("statevector.rs", "Ok(1u64 << qubit)", "Ok(1u64 << (qubit ^ 1))"),
    "stride": ("kernels/diagonal.rs", "let phase = gate * 4 + phase_index",
               "let phase = gate * 5 + phase_index"),
}[sys.argv[2]]
file = root / path
before = file.read_text()
if before.count(original) != 1:
    raise ValueError("missing exact negative-control operand")
file.write_text(before.replace(original, changed))
PY
    python3 -B "$here/lower.py" "$scratch" > "$scratch/NativeDiagonal.lean"
    cp "$here/DiagonalProof.lean" "$scratch/"
    (
        cd -- "$scratch"
        LEAN_PATH="$scratch" lean -DwarningAsError=true -o NativeDiagonal.olean NativeDiagonal.lean
        if LEAN_PATH="$scratch" lean -DwarningAsError=true DiagonalProof.lean > lean.log 2>&1; then
            echo "$kind mutation escaped" >&2; exit 1
        fi
        grep -m 1 -E 'rewrite.*failed|unsolved goals|omega could not prove' lean.log
    )
done
