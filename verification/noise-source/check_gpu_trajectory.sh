#!/usr/bin/env bash
# Offline source-level checks for the shared GPU Kraus branch action.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib dependencies}"
out="${1:?Specify a new evidence directory}"
mkdir "$out"
cd "$out"
export LEAN_PATH="$PWD:$LEAN_PATH"
git -C "$root" show -s --format='%H %T %P' > source.txt
kernels="$root/crates/qulomb-core/src/kernels"
python3 -B "$here/lower_gpu_density.py" "$kernels/density.rs" > NativeDensityCell.lean
python3 -B "$here/lower_gpu_trajectory.py" "$kernels/trajectory.rs" > NativeTrajectory.lean
cp "$here/"{TrajectoryBits,GpuDensityLayout,Kraus,GpuTrajectoryAction,GpuTrajectoryProtocol}.lean .
for module in NativeDensityCell NativeTrajectory Kraus GpuDensityLayout TrajectoryBits GpuTrajectoryAction; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done
lean -DwarningAsError=true GpuTrajectoryProtocol.lean

for variant in positive early wrong-norm stale-metal-norm; do
    python3 -B "$here/trajectory_host_probe.py" "$root" "$variant" \
        > "$variant.rs"
    rustc --edition 2021 -o "$variant" "$variant.rs"
    if [[ "$variant" == positive ]]; then
        "./$variant" | tee "$variant.log"
    else
        if "./$variant" > "$variant.log" 2>&1; then
            echo "GPU trajectory host negative passed: $variant" >&2
            exit 1
        fi
        grep -m1 'assertion.*failed' "$variant.log"
        if [[ "$variant" == stale-metal-norm ]]; then
            grep -m1 'Metal normalization uses the fresh weight' "$variant.log"
        fi
    fi
done

mkdir wrong-imaginary
sed 's/coefficient_re \* amplitude_im + coefficient_im/coefficient_re * amplitude_im - coefficient_im/' \
    "$kernels/trajectory.rs" > wrong-imaginary/trajectory.rs
python3 -B "$here/lower_gpu_trajectory.py" wrong-imaginary/trajectory.rs > wrong-imaginary/NativeTrajectory.lean
cp GpuTrajectoryAction.lean wrong-imaginary/
cd wrong-imaginary
export LEAN_PATH="$PWD:$LEAN_PATH"
lean -DwarningAsError=true -o NativeTrajectory.olean NativeTrajectory.lean
if lean -DwarningAsError=true GpuTrajectoryAction.lean > lean.log 2>&1; then
    echo "GPU Kraus imaginary sign negative was not detected" >&2
    exit 1
fi
grep -m1 -E '^GpuTrajectoryAction.lean:[0-9]+:[0-9]+: error: unsolved goals' lean.log
