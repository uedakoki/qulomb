#!/usr/bin/env bash
set -euo pipefail
umask 077
(($# == 1)) || { echo "usage: $0 NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
version=$(lean --version)
[[ $version == 'Lean (version 4.36.0,'* ]] || { echo "Lean 4.36.0 required" >&2; exit 1; }
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
export PYTHONPATH="$root/verification/noise-source"
export LEAN_PATH="$out"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
printf '%s\n' "$version" > "$out/lean-version.txt"
# The normal source check must review the active modules, not a same-name
# kernel/dispatcher behind an alternate module attribute.
awk '
  $2 == "crates/qulomb-core/src/kernels/mod.rs" ||
  $2 == "crates/qulomb-core/src/kernels/multi_controlled.rs" ||
  $2 == "crates/qulomb-core/src/simulator/cpu.rs" ||
  $2 == "crates/qulomb-core/src/simulator/cpu/kernels.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime/cuda.rs" {
    if (seen[$2]++) duplicate = 1
    print
    n++
  }
  END { if (duplicate || n != 6) exit 1 }
' "$root/verification/raw-gpu-geometry/admission.sha256" \
  "$root/verification/heterogeneous-plan-source/host.sha256" > "$out/active-modules.sha256"
(cd -- "$root"; sha256sum --check --strict "$out/active-modules.sha256") > "$out/active-modules.log"
cp "$root/verification/gpu-permutation-source/Permutation.lean" "$here/Controlled.lean" "$out/"

check() (
    cd -- "$1"
    LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o NativeControlled.olean NativeControlled.lean
    LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o Controlled.olean Controlled.lean
)
(cd -- "$out"; lean -DwarningAsError=true -o Permutation.olean Permutation.lean)
python3 -B "$here/lower.py" "$root" > "$out/NativeControlled.lean"
check "$out"
cat <<'LEAN' > "$out/Assumptions.lean"
import Controlled
#print axioms ControlledMatrix.mask_bit
#print axioms ControlledMatrix.mask_in_range
#print axioms ControlledMatrix.subset_is_all
#print axioms ControlledMatrix.unique_pair
#print axioms ControlledMatrix.actual_guard
#print axioms ControlledMatrix.actual_rows
#print axioms ControlledMatrix.cuda_rows
#print axioms ControlledMatrix.source_routes
#print axioms ControlledMatrix.controlled_loop
#print axioms ControlledMatrix.cpu_controlled
LEAN
(cd -- "$out"; lean -DwarningAsError=true Assumptions.lean | tee assumptions.txt)
for kind in predicate coefficient cpu-scalar-order cuda-scalar-order; do
    dir="$out/wrong-$kind"
    mkdir -p -- "$dir/crates/qulomb-core"
    cp -R -- "$root/crates/qulomb-core/src" "$dir/crates/qulomb-core/"
    cp -- "$here/Controlled.lean" "$dir/"
    file="$dir/crates/qulomb-core/src/kernels/multi_controlled.rs"
    if [[ $kind == cuda-scalar-order ]]; then
        file="$dir/crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs"
    elif [[ $kind == cpu-scalar-order ]]; then
        file="$dir/crates/qulomb-core/src/simulator/cpu/kernels.rs"
    fi
    python3 -B - "$file" "$kind" <<'PY'
import sys
from pathlib import Path

p = Path(sys.argv[1])
old, new = {
    "predicate": ("(index & controls) != controls", "(index & controls) != 0"),
    "coefficient": ("m01_re * a1_re", "m10_re * a1_re"),
    "cpu-scalar-order": ("r[1],", "r[2],"),
    "cuda-scalar-order": (
        "            r01,\n            i01,\n            r10,\n            i10,",
        "            r10,\n            i10,\n            r01,\n            i01,",
    ),
}[sys.argv[2]]
source = p.read_text()
if sys.argv[2] in ("cpu-scalar-order", "cuda-scalar-order"):
    marker = (
        "apply_multi_controlled_kernel::launch_unchecked::<F>("
        if sys.argv[2] == "cpu-scalar-order"
        else "fn launch_multi_controlled("
    )
    prefix, start, tail = source.partition(marker)
    function, end, rest = tail.partition("\n}")
    assert start and end and function.count(old) == 1
    p.write_text(prefix + start + function.replace(old, new) + end + rest)
else:
    assert source.count(old) == 1
    p.write_text(source.replace(old, new))
PY
    python3 -B "$here/lower.py" "$dir" > "$dir/NativeControlled.lean"
    (cd -- "$dir"; lean -DwarningAsError=true -o NativeControlled.olean NativeControlled.lean)
    if check "$dir" > "$dir/lean.log" 2>&1; then
        echo "$kind mutation escaped" >&2; exit 1
    fi
    grep -m1 -E 'Not a definitional equality|unsolved goals|grind.*failed|Tactic.*failed' "$dir/lean.log"
done
