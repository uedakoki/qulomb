#!/usr/bin/env bash
# Compile proofs from fresh extracted source and previously emitted nonphysical programs.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 NEW_OUTPUT EMITTED_DIRECTORY" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
emitted=$(cd -- "$2" && pwd)
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib packages used by noise-source}"
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
# Reuse the whole live Metal launch and immediate CUDA dispatch/fence from
# the reviewed non-measurement GPU admission manifest.
awk '
  $2 == "crates/qulomb-core/src/simulator/metal.rs" ||
  $2 == "crates/qulomb-core/src/simulator/metal/runtime.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime/cuda.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime/cuda/execution.rs" {
      if (seen[$2]++) duplicate = 1
      count++
      print
  }
  END { exit duplicate || count != 5 }
' "$root/verification/raw-gpu-geometry/admission.sha256" > "$out/gpu-launch.sha256" || {
    echo 'expected exactly one entry for each live GPU dispatch, facade, and fence' >&2
    exit 1
}
python3 -B "$root/verification/check_capture_source.py" "$root" "$out/gpu-launch.sha256"
python3 -B "$root/verification/check_capture_source.py" "$root" "$here/density_host.sha256"
python3 -B "$here/check_bounded_kraus.py" "$root" > /dev/null
bash "$here/check_gpu_density.sh" "$out/layout"
bash "$here/check_density_observable.sh" "$out/observable" "$emitted"
mkdir "$out/wrong-kraus"
(
    cd -- "$emitted"
    sha256sum density-kraus-U{32,64}.{msl,ptx}
) > "$out/compiler-inputs.sha256"
python3 -B "$here/lower_gpu_density_roundoff.py" "$emitted" "$out"
cp "$root/verification/gate-roundoff/GateRoundoff.lean" "$out/"
cp "$here/"{GpuDensityRoundoff,GpuDensityRoundedSource}.lean "$out/"
cd -- "$out"
export LEAN_PATH="$out:$out/layout:$out/observable:$LEAN_PATH"
for unit in GateRoundoff CurrentKraus GpuDensityRoundoff GpuDensityRoundedSource; do
    lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
done | tee proof.log
if grep -q sorryAx proof.log; then exit 1; fi
cp GpuDensityRoundedSource.lean wrong-kraus/
(
    cd wrong-kraus
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -DwarningAsError=true -o CurrentKraus.olean CurrentKraus.lean
    if lean -DwarningAsError=true GpuDensityRoundedSource.lean > semantic-negative.log 2>&1; then
        echo 'changed emitted Kraus imaginary operand passed' >&2
        exit 1
    fi
    grep -m 1 'error: unsolved goals' semantic-negative.log
    grep -m 1 '^case left' semantic-negative.log
)
