#!/usr/bin/env bash
# Rebuild the prepared GPU sampler path from ordinary source inputs only.
set -euo pipefail
[[ $# == 1 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
bash "$here/check_density_sampler.sh" "$1" --factory-only
out=$(cd "$1" && pwd)
cd "$root"
python3 -B "$here/extract.py" python/qulomb_quri/_density_noise.py > "$out/Schedule.lean"
python3 -B "$here/lower_gpu_density.py" crates/qulomb-core/src/kernels/density.rs \
    > "$out/NativeDensityCell.lean"
python3 -B "$here/lower_gpu_sampler.py" > "$out/ActualGpuSampler.lean"
cp "$here"/{Kraus,GpuDensityLayout,GpuDensityExact,GpuDensityExecution,DensitySampler,GpuDensitySampler}.lean "$out/"
(
    cd "$out"
    export LEAN_PATH="$out:$LEAN_PATH"
    for module in DensityFactory Schedule Kraus NativeDensityCell GpuDensityLayout GpuDensityExact \
        GpuDensityExecution DensitySampler ActualGpuSampler; do
        lean -j1 -DwarningAsError=true -o "$module.olean" "$module.lean"
    done
    echo 'GPU sampler projection compiled'
    lean -j1 -DwarningAsError=true GpuDensitySampler.lean | tee sampler.log
)
echo 'Checking GPU sampler source custody'
python3 -B "$here/lower_gpu_sampler.py" --custody
