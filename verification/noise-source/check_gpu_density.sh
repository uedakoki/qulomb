#!/usr/bin/env bash
# Optional offline source proof. A second argument adds the private pre-driver slices.
set -euo pipefail
[[ $# == 1 || $# == 2 ]]
if [[ $# == 2 ]]; then
    captures=$(cd -- "$2" && pwd)
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib dependencies (same as noise-source)}"
out="${1:?Specify a new evidence directory}"
mkdir "$out"
out=$(cd "$out" && pwd)
echo "Evidence directory: $out"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
python3 -B "$here/lower_gpu_density.py" "$root/crates/qulomb-core/src/kernels/density.rs" \
    > "$out/NativeDensityCell.lean"
python3 -B "$here/lower_gpu_density_host.py" "$root" > "$out/NativeDensityHost.lean"

cd "$out"
proof_path="$out:$LEAN_PATH"
cp "$here/"{Kraus,GpuDensityLayout,GpuDensityWidth,GpuDensityExact}.lean .
for f in Kraus NativeDensityCell NativeDensityHost GpuDensityLayout; do
    LEAN_PATH="$proof_path" lean -DwarningAsError=true -o "$f.olean" "$f.lean"
done
LEAN_PATH="$proof_path" lean -DwarningAsError=true -o GpuDensityWidth.olean GpuDensityWidth.lean
LEAN_PATH="$proof_path" lean -DwarningAsError=true -o GpuDensityExact.olean GpuDensityExact.lean

mkdir wrong-adjoint
python3 -B "$here/negative_gpu_density.py" "$root" wrong-adjoint/NativeDensityCell.lean
cp "$here/"{GpuDensityLayout,GpuDensityExact}.lean wrong-adjoint/
(
    cd wrong-adjoint
    negative_path="$PWD:$proof_path"
    for f in NativeDensityCell GpuDensityLayout; do
        LEAN_PATH="$negative_path" lean -DwarningAsError=true -o "$f.olean" "$f.lean"
    done
    if LEAN_PATH="$negative_path" lean -DwarningAsError=true GpuDensityExact.lean > lean.log 2>&1; then
        echo "Wrong GPU Kraus adjoint passed" >&2
        exit 1
    fi
    grep -m 1 -E 'GpuDensityExact.lean:[0-9]+:[0-9]+: error: unsolved goals' lean.log
)

if [[ $# == 2 ]]; then
    python3 -B "$root/verification/check_capture_source.py" "$root" "$here/density_host.sha256"
    mkdir wrong-capture
    python3 -B "$here/lower_density_capture.py" "$captures" "$out"
    cp "$here/DensityCapture.lean" .
    LEAN_PATH="$proof_path" lean -DwarningAsError=true -o CapturedDensity.olean CapturedDensity.lean
    LEAN_PATH="$proof_path" lean -DwarningAsError=true DensityCapture.lean

    cp DensityCapture.lean wrong-capture/
    cd wrong-capture
    negative_path="$PWD:$proof_path"
    LEAN_PATH="$negative_path" lean -DwarningAsError=true -o CapturedDensity.olean CapturedDensity.lean
    if LEAN_PATH="$negative_path" lean DensityCapture.lean > lean.log 2>&1; then
        echo "Wrong captured density slices passed" >&2
        exit 1
    fi
    # Three independent equalities, both backend branches of each must fail.
    [[ $(grep -c 'error: unsolved goals' lean.log) == 3 ]]
    [[ $(grep -c '^case metal' lean.log) == 3 ]]
    [[ $(grep -c '^case cuda' lean.log) == 3 ]]
    echo "Lean rejected both captured update, load and diagonal mutations"
fi
