#!/usr/bin/env bash
# Use the reviewed CPU dependencies once for all five entries.
set -euo pipefail
umask 077
[[ $# == 4 ]] || {
    echo "usage: $0 NEW_OUTPUT NOISE_OUTPUT DENSE_OUTPUT WEIGHTED_OUTPUT" >&2
    exit 2
}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
dense=$(cd "$3" && pwd)
mkdir "$1"
out=$(cd "$1" && pwd)
export TMPDIR="$out"
bash "$here/check_cpu_density_estimate.sh" "$out/estimate" "${@:2}"
cd "$root"
python3 -B "$here/lower_cpu_sampler.py" crates/qulomb-core/src/simulator/density/cube.rs "$out" --channel
python3 -B "$here/lower_gpu_density.py" crates/qulomb-core/src/kernels/density.rs > "$out/NativeDensityCell.lean"
unitary=verification/gpu-unitary-source
PYTHONPATH="$here" python3 -B "$unitary/lower_unitary.py" \
    crates/qulomb-core/src/kernels/unitary.rs > "$out/NativeUnitary.lean"
cp "$unitary/UnitaryProof.lean" "$out/"
{
    echo 'import ActualRetainedCpu'
    cat verification/pauli-egress/{PreparedGpuPauli,PreparedGpuZ,PreparedGpuAction}.lean
} > "$out/DensityMasks.lean"
python3 -B "$here/lower_gpu_sampler.py" > "$out/ActualGpuSampler.lean"
python3 -B "$here/lower_gpu_density_estimate.py" "$root" > "$out/ActualGpuEstimate.lean"
python3 -B "$here/density_sampler_probe.py" "$root" "$out"
python3 -B "$here/density_execution_probe.py" "$root" "$out"
cp "$out/public-payload/"{ActualDensityPayload,DensityPayload}.lean \
    verification/pair-index/Measurement.lean "$out/stock/ActualSampler.lean" \
    "$here"/{GpuDensityLayout,GpuDensityExact,CpuDensitySampler,GpuDensitySampler,GpuDensityEstimate,DensityJoin,DensityCpuLink,DensityExamples,DensityPhase}.lean "$out/"
cd "$out"
base="$out/estimate"
export LEAN_PATH="$out:$base:$base/factory:$base/bounded:$base/bounded/cpython:$dense:$dense/admission:$dense/admission/ordered-unitary:$LEAN_PATH"
for module in Measurement ActualDensityPayload DensityPayload NativeDensityCell GpuDensityLayout \
    NativeUnitary UnitaryProof DensityMasks GpuDensityExact ActualGpuEstimate GpuDensityEstimate ActualGpuSampler GpuDensitySampler \
    ActualSampler CpuDensitySampler DensityCpuSource DensityJoin DensityCpuLink; do
    lean -j1 -DwarningAsError=true -o "$module.olean" "$module.lean"
done
lean -j1 -DwarningAsError=true DensityExamples.lean
(
    cd wrong-target
    LEAN_PATH="$PWD:$LEAN_PATH" lean -j1 -DwarningAsError=true -o DensityCpuSource.olean DensityCpuSource.lean
    status=0
    LEAN_PATH="$PWD:$LEAN_PATH" lean -j1 -DwarningAsError=true ../DensityCpuLink.lean > refusal.log 2>&1 || status=$?
    [[ $status == 1 ]]
    grep -m1 -F 'qs.reverse' refusal.log
)
(cd "$root" && python3 -B "$here/lower_gpu_sampler.py" --custody)
python3 -B "$here/lower_gpu_density_estimate.py" "$root" --custody
mkdir wrong-adjoint
python3 -B "$here/negative_gpu_density.py" "$root" wrong-adjoint/NativeDensityCell.lean
lean -DwarningAsError=true DensityPhase.lean
(
    cd wrong-adjoint
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -DwarningAsError=true -o NativeDensityCell.olean NativeDensityCell.lean
    status=0
    lean -DwarningAsError=true ../DensityPhase.lean > phase.log 2>&1 || status=$?
    [[ $status == 1 && $(grep -c 'error:' phase.log) == 1 ]]
    grep -Fx 0 phase.log
    grep -F 'y = 1' phase.log
)
