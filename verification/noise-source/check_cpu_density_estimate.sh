#!/usr/bin/env bash
# Focused offline check. Recompile the reviewed Aeneas scheduler sources,
# never import a caller-supplied Control, factory or estimator proof.
set -euo pipefail
umask 077
[[ $# == 4 || $# == 7 ]] || {
    echo "usage: $0 NEW_OUTPUT NOISE_OUTPUT DENSE_OUTPUT (WEIGHTED_OUTPUT | CPYTHON_SOURCES PY312 PY313 PY314)" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
noise=$(cd -- "$2" && pwd)
dense=$(cd -- "$3" && pwd)
export LEAN_NUM_THREADS=1
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib/Aeneas build}"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
mkdir "$out/Noise"
cp "$noise"/Noise/{Types,Funs}.lean "$out/Noise/"
# Only try_schedule and its type are used. The corresponding Rust loop and
# Scheduled enum are unchanged from the saved translation.
(cd "$out" && sha256sum --strict -c - <<'SUMS'
8ffeb190ec59ccfa320bbe32e209c32f6157b2af054b88a9b801a7c0e720d165  Noise/Types.lean
b8ce0370a30990e0526770e5de141815b1064b0f7b7818d0d0966d0502c00455  Noise/Funs.lean
SUMS
)
python3 -B "$here/lower_cpu_density_estimate.py" "$root" "$out"
python3 -B "$here/extract.py" "$root/python/qulomb_quri/_density_noise.py" > "$out/Schedule.lean"
bash "$here/check_density_sampler.sh" "$out/factory" --factory-only > "$out/factory.log"
bash "$here/verify-bounded-kraus.sh" "$out/bounded" "$dense" "${@:4}" > "$out/bounded.log"
cp "$here"/{Control,Kraus,GpuDensityExecution,DensityFactory,CpuDensityEstimateRun}.lean "$out/"
cd "$out"
export LEAN_PATH="$out:$out/factory:$out/bounded:$out/bounded/cpython:$dense:$dense/admission:$dense/admission/ordered-unitary:$LEAN_PATH"
for module in Noise/Types Noise/Funs Schedule Kraus Control GpuDensityExecution DensityFactory; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done > dependencies.log

check() (
    cd "$1"
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -DwarningAsError=true -o ActualEstimate.olean ActualEstimate.lean
    local status=0
    local args=()
    if [[ $1 == . ]]; then args=(-o CpuDensityEstimateRun.olean); fi
    lean -DwarningAsError=true "${args[@]}" CpuDensityEstimateRun.lean > proof.log 2>&1 || status=$?
    echo "$status" > proof.status
    if [[ $# == 1 ]]; then
        [[ $status == 0 ]]
        grep -F 'CPU density estimate: public endpoints checked' proof.log
    else
        [[ $status == 1 ]]
        grep -F "$2" proof.log
        grep -F 'public_estimate: unexpected axioms [sorryAx]' proof.log
    fi
)
check .
for variant in adjoint failure; do
    cp CpuDensityEstimateRun.lean "$variant/"
done
check adjoint 'ActualEstimate.store'
check failure 'ActualEstimate.error'
mkdir restored
cp ActualEstimate.lean CpuDensityEstimateRun.lean restored/
check restored
