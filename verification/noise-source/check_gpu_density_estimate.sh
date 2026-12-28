#!/usr/bin/env bash
# Focused host projection only. No compiler captures or device service.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
[[ $# == 1 ]]
bash "$here/check_density_sampler.sh" "$1" --factory-only
out=$(cd "$1" && pwd)
python3 -B "$here/lower_gpu_density_estimate.py" "$root" > "$out/ActualGpuEstimate.lean"
cp "$here/GpuDensityEstimate.lean" "$out/"
cd "$out"
export LEAN_PATH="$out:$LEAN_PATH"
for module in DensityFactory ActualGpuEstimate; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done
echo 'GPU density projection compiled'
lean -DwarningAsError=true GpuDensityEstimate.lean | tee estimate.log
# Check the unmodified function receipts only after the semantic obligation.
echo 'Checking density observable source custody'
python3 -B "$here/lower_gpu_density_estimate.py" "$root" --custody
